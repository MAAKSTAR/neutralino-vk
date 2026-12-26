#include "engine_forward.hpp"
#include "stage_profiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace neutralino {
namespace {

inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) & ~(a - 1); }
inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

void mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkAccessFlags src_acc,
                 VkPipelineStageFlags dst_stage, VkAccessFlags dst_acc) {
    VkMemoryBarrier mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_acc;
    mb.dstAccessMask = dst_acc;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

inline void barrier_c2c(VkCommandBuffer cmd) {
    mem_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
inline void barrier_c2t(VkCommandBuffer cmd) {
    mem_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}
inline void barrier_t2c(VkCommandBuffer cmd) {
    mem_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

template <typename PC>
void dispatch_pc(VkCommandBuffer cmd, const VkComputePipelineHandle& pipe, VkDescriptorSet ds,
                 const PC& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    vkCmdDispatch(cmd, gx, gy, gz);
}

void copy_slice(VkCommandBuffer cmd, const BufferSlice& src, const BufferSlice& dst,
                VkDeviceSize nbytes, VkDeviceSize src_off = 0, VkDeviceSize dst_off = 0) {
    VkBufferCopy c { src.offset + src_off, dst.offset + dst_off, nbytes };
    vkCmdCopyBuffer(cmd, src.buffer, dst.buffer, 1, &c);
}

inline BufferSlice sub(const BufferSlice& b, VkDeviceSize off, VkDeviceSize len) {
    return { b.buffer, b.offset + off, len, b.slab_idx };
}

} // namespace

ForwardRunner::~ForwardRunner() { shutdown(); }

BufferSlice ForwardRunner::alloc_scratch(VkDeviceSize nbytes) {
    const VkDeviceSize align = ew_->offset_align;
    const VkDeviceSize off = align_up(scratch_used_, align);
    const VkDeviceSize range = align_up(nbytes, 4);
    if (off + range > scratch_buf_.size) throw std::runtime_error("ForwardRunner scratch buffer overflow");
    scratch_used_ = off + range;
    return { scratch_buf_.buffer, off, range, 0 };
}

VkDescriptorSet ForwardRunner::bind_set(VkDescriptorSetLayout layout, const std::vector<BufferSlice>& slices) {
    VkDescriptorSetAllocateInfo ai {};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(vk_->device(), &ai, &set) != VK_SUCCESS) {
        throw std::runtime_error("vkAllocateDescriptorSets failed in ForwardRunner");
    }
    std::vector<VkDescriptorBufferInfo> infos(slices.size());
    std::vector<VkWriteDescriptorSet> writes(slices.size());
    for (size_t i = 0; i < slices.size(); ++i) {
        infos[i] = { slices[i].buffer, slices[i].offset, slices[i].range };
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(vk_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return set;
}

void ForwardRunner::init(VkContext& vk, const Inkling2Arch& arch, const EngineWeights& weights, const EnginePipelines& pipes) {
    vk_ = &vk;
    arch_ = arch;
    ew_ = &weights;
    pipes_ = &pipes;
    schedule_ = build_48_pass_schedule(arch_);

    kv_pass_bufs_.resize(arch_.eff_layers);
    kv_slots_.resize(arch_.eff_layers);
    kv_total_bytes_ = 0;
    for (const auto& st : schedule_) {
        const bool is_local = ew_->layers[st.phys_layer].is_local;
        const uint32_t ring_cap = is_local ? std::min(arch_.sliding_window, arch_.max_seq_cap) : arch_.max_seq_cap;
        const VkDeviceSize q_bytes = align_up(static_cast<VkDeviceSize>(ring_cap) * arch_.kv_dim, ew_->offset_align);
        const VkDeviceSize sc_bytes = align_up(static_cast<VkDeviceSize>(ring_cap) * arch_.num_kv_heads * 4u * 2u, ew_->offset_align);
        const VkDeviceSize total = q_bytes * 2u + sc_bytes * 2u;
        // Host-visible = false for best speed on discrete GPUs, true works seamlessly on unified APU memory
        kv_pass_bufs_[st.eff_idx] = vk.create_buffer(total, nullptr, !vk.has_unified_memory());
        VkBuffer buf = kv_pass_bufs_[st.eff_idx].buffer;
        kv_slots_[st.eff_idx] = {
            { buf, 0, q_bytes, 0 },
            { buf, q_bytes * 2u, sc_bytes, 0 },
            { buf, q_bytes, q_bytes, 0 },
            { buf, q_bytes * 2u + sc_bytes, sc_bytes, 0 },
            ring_cap
        };
        kv_total_bytes_ += total;
    }

    const VkDeviceSize sconv_per_pass = (arch_.kv_dim * 2u + arch_.hidden * 2u) * 3u * sizeof(float);
    sconv_buf_ = vk.create_buffer(align_up(sconv_per_pass, ew_->offset_align) * arch_.eff_layers, nullptr, true);

    scratch_buf_ = vk.create_buffer(16ULL << 20, nullptr, true);
    scratch_used_ = 0;

    const VkDeviceSize H = arch_.hidden * 4, Q = arch_.q_dim * 4, KV = arch_.kv_dim * 4;
    const VkDeviceSize I = arch_.inter_size * 4, K = arch_.top_k;
    h_ = alloc_scratch(H); block_res_ = alloc_scratch(H); pre_loop_h_ = alloc_scratch(H);
    h_norm_ = alloc_scratch(H); h_norm_k_ = alloc_scratch(H); h_norm_v_ = alloc_scratch(H);
    h_rot_ = alloc_scratch(H); h_rot_k_ = alloc_scratch(H); h_rot_v_ = alloc_scratch(H);
    h_ar_ = alloc_scratch(H); h_ar_k_ = alloc_scratch(H); h_ar_v_ = alloc_scratch(H);
    q_buf_ = alloc_scratch(Q); k_buf_ = alloc_scratch(KV); v_buf_ = alloc_scratch(KV);
    k_conv_ = alloc_scratch(KV); v_conv_ = alloc_scratch(KV); og_buf_ = alloc_scratch(Q);
    attn_out_ = alloc_scratch(Q); attn_rot_ = alloc_scratch(Q); o_out_ = alloc_scratch(H); o_conv_ = alloc_scratch(H);
    k_dyn_w_ = alloc_scratch(arch_.num_kv_heads * arch_.sconv_k * 4u);
    v_dyn_w_ = alloc_scratch(arch_.num_kv_heads * arch_.sconv_k * 4u);
    rel_feat_ = alloc_scratch(arch_.rel_dim * 4); rel_bias_ = alloc_scratch(arch_.num_q_heads * arch_.rel_extent * 4);
    sink_buf_ = alloc_scratch(arch_.num_q_heads * 4);
    moe_top_idx_ = alloc_scratch(K * 4); moe_top_wt_ = alloc_scratch(K * 4);
    eora_mid_ = alloc_scratch(64 * 4); router_logits_ = alloc_scratch(arch_.n_experts * 4);
    moe_gu_ = alloc_scratch(K * H); moe_mid_ = alloc_scratch(K * I); moe_mid_rot_ = alloc_scratch(K * I);
    moe_gu_xi8_ = alloc_scratch(145u * 16u); moe_dn_xi8_ = alloc_scratch(K * 145u * 16u);
    moe_dn_ = alloc_scratch(K * H); moe_out_ = alloc_scratch(H); moe_conv_ = alloc_scratch(H);
    prev_msg_blocks_ = alloc_scratch(2u * H);
    for (uint32_t s = 0; s < 3; ++s) {
        msg_cur_[s] = alloc_scratch(H);
        msg_concat_[s] = alloc_scratch(2u * H);
        msg_mid_[s] = alloc_scratch(arch_.gate_rank * 4);
        msg_fg_[s] = alloc_scratch(H);
        msg_mg_[s] = alloc_scratch(H);
    }
    for (uint32_t g = 0; g < 4; ++g) msg_out_[g] = alloc_scratch(H);
    ar_blocks_ = alloc_scratch(arch_.max_attn_res_blocks * H);
    logits_ = alloc_scratch(arch_.unpadded_vocab * 4);
    argmax_out_ = alloc_scratch(16);
    tap_dump_ = alloc_scratch(8u * H);

    desc_pool_ = vk.create_descriptor_pool(6144, 32768);
    build_global_sets();
    pass_sets_.resize(schedule_.size());
    for (const auto& st : schedule_) build_pass_sets(st);
    reset_state();
}

void ForwardRunner::shutdown() {
    if (!vk_ || vk_->device() == VK_NULL_HANDLE) return;
    if (desc_pool_ != VK_NULL_HANDLE) { vkDestroyDescriptorPool(vk_->device(), desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
    vk_->destroy_buffer(scratch_buf_);
    vk_->destroy_buffer(sconv_buf_);
    for (auto& b : kv_pass_bufs_) vk_->destroy_buffer(b);
    kv_pass_bufs_.clear();
    kv_slots_.clear();
    pass_sets_.clear();
}

void ForwardRunner::reset_state() {
    if (sconv_buf_.mapped) std::memset(sconv_buf_.mapped, 0, static_cast<size_t>(sconv_buf_.size));
    if (scratch_buf_.mapped) std::memset(scratch_buf_.mapped, 0, static_cast<size_t>(scratch_buf_.size));
}

const float* ForwardRunner::logits_ptr() const {
    return static_cast<const float*>(scratch_buf_.mapped) + (logits_.offset / sizeof(float));
}

uint32_t ForwardRunner::last_argmax_id() const {
    return *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + argmax_out_.offset);
}

float ForwardRunner::last_argmax_val() const {
    return *reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + argmax_out_.offset + 4);
}

void ForwardRunner::dump_debug_state() const {
    auto stat = [&](const char* name, const BufferSlice& s, uint32_t n) {
        const float* p = scratch_slice_ptr(s);
        double sq = 0.0;
        float mn = 1e30f, mx = -1e30f;
        uint32_t bad = 0;
        for (uint32_t i = 0; i < n; ++i) {
            float v = p[i];
            if (!std::isfinite(v)) { ++bad; continue; }
            sq += double(v) * double(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        std::printf("[DBG] %-12s norm=%.4f min=%.4f max=%.4f bad=%u first4=[%.4f %.4f %.4f %.4f]\n",
                    name, std::sqrt(sq), mn, mx, bad, p[0], p[1], p[2], p[3]);
    };
    stat("h_", h_, arch_.hidden);
    stat("block_res_", block_res_, arch_.hidden);
    stat("h_ar_", h_ar_, arch_.hidden);
    stat("h_norm_", h_norm_, arch_.hidden);
    stat("h_rot_", h_rot_, arch_.hidden);
    stat("q_buf_", q_buf_, arch_.q_dim);
    stat("k_conv_", k_conv_, arch_.kv_dim);
    stat("v_conv_", v_conv_, arch_.kv_dim);
    stat("o_conv_", o_conv_, arch_.hidden);
    stat("moe_out_", moe_out_, arch_.hidden);
    stat("moe_conv_", moe_conv_, arch_.hidden);
    const float* mg = scratch_slice_ptr(moe_gu_);
    const float* mn = scratch_slice_ptr(moe_dn_);
    std::printf("[DBG] moe_gu[0..2]=[%.4f %.4f %.4f] up[0]=%.4f | moe_dn[0..2]=[%.4f %.4f %.4f]\n",
                mg[0], mg[1], mg[2], mg[1152], mn[0], mn[1], mn[2]);
    const uint32_t* ti = reinterpret_cast<const uint32_t*>(scratch_slice_ptr(moe_top_idx_));
    const float* tw = scratch_slice_ptr(moe_top_wt_);
    std::printf("[DBG] router top_idx=[%u %u %u %u %u %u %u %u] top_wt=[%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f]\n",
                ti[0], ti[1], ti[2], ti[3], ti[4], ti[5], ti[6], ti[7],
                tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6], tw[7]);
    if (const char* dp = std::getenv("NEUTRALINO_DUMP_HNORM")) {
        if (FILE* f = std::fopen(dp, "wb")) {
            std::fwrite(scratch_slice_ptr(h_norm_), sizeof(float), arch_.hidden, f);
            std::fwrite(scratch_slice_ptr(h_ar_), sizeof(float), arch_.hidden, f);
            std::fclose(f);
        }
    }
}

void ForwardRunner::build_global_sets() {
    const auto& ew = *ew_;
    const auto& p = *pipes_;
    ds_embed_ = bind_set(p.embed_tier_lookup.desc_layout, {
        ew.embed_tier_of_tok, ew.embed_row_of_tok, ew.embed_t0_w,
        ew.embed_q4_q, ew.embed_q4_sc, ew.embed_q3_q, ew.embed_q3_sc,
        ew.embed_tail_p, ew.embed_tail_al, ew.vocab_lut_i8, h_
    });
    ds_embed_rot_ = bind_set(p.hadamard_rot.desc_layout, { h_, ew.embed_sg, ew.embed_q, h_rot_, ew.dummy_zero });
    ds_embed_norm_ = bind_set(p.rmsnorm.desc_layout, { h_rot_, ew.embed_norm_w, h_ });
    ds_embed_norm_raw_ = bind_set(p.rmsnorm.desc_layout, { h_, ew.embed_norm_w, h_rot_ });
    ds_final_ar_ = bind_set(p.attn_res_mix.desc_layout, { ar_blocks_, ew.final_input_q, h_ar_ });
    ds_final_norm_ = bind_set(p.rmsnorm.desc_layout, { h_ar_, ew.final_norm_w, h_norm_ });
    ds_head_rot_ = bind_set(p.hadamard_rot.desc_layout, { h_norm_, ew.head_sg, ew.head_q, h_rot_, ew.dummy_zero });
    ds_head_tiers_[0] = bind_set(p.lm_head_tiered.desc_layout, { ew.head_t1_pay, ew.head_t1_sc, ew.vocab_lut_i8, ew.head_inv_perm, h_rot_, logits_ });
    ds_head_tiers_[1] = bind_set(p.lm_head_tiered.desc_layout, { ew.head_t2_pay, ew.head_t2_sc, ew.vocab_lut_i8, ew.head_inv_perm, h_rot_, logits_ });
    ds_head_tiers_[2] = bind_set(p.lm_head_tiered.desc_layout, { ew.head_t3_pay, ew.head_t3_al, ew.vocab_lut_i8, ew.head_inv_perm, h_rot_, logits_ });
    // Tier 0 (fp16 special tokens) is stored raw unrotated -> reads h_norm_ directly
    ds_head_tiers_[3] = bind_set(p.lm_head_tiered.desc_layout, { ew.head_t0_w, ew.dummy_zero, ew.vocab_lut_i8, ew.head_inv_perm, h_norm_, logits_ });
    ds_cp_h_bres_ = bind_set(p.copy_f32.desc_layout, { h_, block_res_ });
    ds_cp_h_ar_ = bind_set(p.copy_f32.desc_layout, { h_, ar_blocks_ });
    ds_cp_bres_ar_ = bind_set(p.copy_f32.desc_layout, { block_res_, ar_blocks_ });
    ds_cp_oconv_h_ = bind_set(p.copy_f32.desc_layout, { o_conv_, h_ });
    ds_cp_h_preloop_ = bind_set(p.copy_f32.desc_layout, { h_, pre_loop_h_ });
    ds_argmax_ = bind_set(p.argmax_f32.desc_layout, { logits_, argmax_out_ });
}

void ForwardRunner::build_pass_sets(const ForwardPassStep& st) {
    const auto& ew = *ew_;
    const auto& p = *pipes_;
    const auto& lw = ew.layers[st.phys_layer];
    auto& ps = pass_sets_[st.eff_idx];
    const bool is_gated = st.is_core && (st.loop_pass >= 1u);
    const bool separate_kv = (!lw.is_local) || is_gated;

    const auto& kvs = kv_slots_[st.eff_idx];

    const VkDeviceSize sconv_k_sz = arch_.kv_dim * 3u * 4u, sconv_h_sz = arch_.hidden * 3u * 4u;
    const VkDeviceSize sconv_stride = align_up(sconv_k_sz * 2u + sconv_h_sz * 2u, ew.offset_align);
    const VkDeviceSize sb = sconv_stride * st.eff_idx;
    const BufferSlice sc_k = { sconv_buf_.buffer, sb, sconv_k_sz, 0 };
    const BufferSlice sc_v = { sconv_buf_.buffer, sb + sconv_k_sz, sconv_k_sz, 0 };
    const BufferSlice sc_pa = { sconv_buf_.buffer, sb + sconv_k_sz * 2u, sconv_h_sz, 0 };
    const BufferSlice sc_pm = { sconv_buf_.buffer, sb + sconv_k_sz * 2u + sconv_h_sz, sconv_h_sz, 0 };

    if (lw.has_attn_res_q) {
        if (lw.attn_res_q_is_triple) {
            ps.ar_attn[0] = bind_set(p.attn_res_mix.desc_layout, { ar_blocks_, lw.attn_res_q[0], h_ar_ });
            ps.ar_attn[1] = bind_set(p.attn_res_mix.desc_layout, { ar_blocks_, lw.attn_res_q[1], h_ar_k_ });
            ps.ar_attn[2] = bind_set(p.attn_res_mix.desc_layout, { ar_blocks_, lw.attn_res_q[2], h_ar_v_ });
            ps.ar_attn_norm[0] = bind_set(p.attn_res_norm.desc_layout, { ar_blocks_, lw.attn_res_q[0], h_, lw.q_input_norm, h_norm_ });
            ps.ar_attn_norm[1] = bind_set(p.attn_res_norm.desc_layout, { ar_blocks_, lw.attn_res_q[1], h_, lw.k_input_norm, h_norm_k_ });
            ps.ar_attn_norm[2] = bind_set(p.attn_res_norm.desc_layout, { ar_blocks_, lw.attn_res_q[2], h_, lw.v_input_norm, h_norm_v_ });
            ps.norm_attn[0] = bind_set(p.rmsnorm.desc_layout, { h_ar_, lw.q_input_norm, h_norm_ });
            ps.norm_attn[1] = bind_set(p.rmsnorm.desc_layout, { h_ar_k_, lw.k_input_norm, h_norm_k_ });
            ps.norm_attn[2] = bind_set(p.rmsnorm.desc_layout, { h_ar_v_, lw.v_input_norm, h_norm_v_ });
        } else {
            ps.ar_attn[0] = bind_set(p.attn_res_mix.desc_layout, { ar_blocks_, lw.attn_res_q[0], h_ar_ });
            ps.ar_attn_norm[0] = bind_set(p.attn_res_norm.desc_layout, { ar_blocks_, lw.attn_res_q[0], h_, lw.input_norm, h_norm_ });
            ps.norm_attn[0] = bind_set(p.rmsnorm.desc_layout, { h_ar_, lw.input_norm, h_norm_ });
        }
    } else {
        ps.norm_attn[0] = bind_set(p.rmsnorm.desc_layout, { h_, lw.input_norm, h_norm_ });
    }

    if (is_gated) {
        const BufferSlice targets[4] = {
            h_ar_, lw.is_local ? h_ar_ : h_ar_k_, lw.is_local ? h_ar_ : h_ar_v_, h_ar_
        };
        const BufferSlice lns[4] = {
            lw.is_local ? lw.input_norm : lw.q_input_norm,
            lw.is_local ? lw.input_norm : lw.k_input_norm,
            lw.is_local ? lw.input_norm : lw.v_input_norm,
            lw.post_attn_norm
        };
        const BufferSlice norm_outs[4] = { h_norm_, h_norm_k_, h_norm_v_, h_norm_ };
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t s = (g < 3u) ? g : 0u;
            auto& mg = ps.msg_gates[g];
            mg.ar         = bind_set(p.attn_res_mix.desc_layout, { prev_msg_blocks_, lw.msg_input_q[g], msg_cur_[s] });
            mg.ar_prep    = bind_set(p.msg_ar_prep.desc_layout, { prev_msg_blocks_, lw.msg_input_q[g], targets[g], msg_cur_[s], msg_concat_[s] });
            mg.prep       = bind_set(p.msg_gate_prep.desc_layout, { targets[g], msg_cur_[s], msg_concat_[s] });
            mg.down       = bind_set(p.fp16_gemv.desc_layout, { lw.msg_gates[g].down_proj, ew.dummy_zero, msg_concat_[s], msg_mid_[s] });
            mg.forget     = bind_set(p.fp16_gemv.desc_layout, { lw.msg_gates[g].forget_gate_proj, ew.dummy_zero, msg_mid_[s], msg_fg_[s] });
            mg.msg        = bind_set(p.fp16_gemv.desc_layout, { lw.msg_gates[g].message_gate_proj, ew.dummy_zero, msg_mid_[s], msg_mg_[s] });
            mg.blend_norm = bind_set(p.msg_gate_blend_norm.desc_layout, { targets[g], msg_fg_[s], msg_mg_[s], msg_cur_[s], lns[g], norm_outs[g] });
        }
    }

    const auto& kp = (lw.k_bits == 5) ? p.attn_q5_gemv : p.attn_q4_gemv;
    const auto& vp = (lw.v_bits == 5) ? p.attn_q5_gemv : p.attn_q4_gemv;
    ps.rot_attn_in = bind_set(p.hadamard_rot.desc_layout, { h_norm_, lw.sg_attn_in, lw.q_attn_in, h_rot_, ew.dummy_zero });
    if (separate_kv) {
        ps.rot_k_in = bind_set(p.hadamard_rot.desc_layout, { h_norm_k_, lw.sg_attn_in, lw.q_attn_in, h_rot_k_, ew.dummy_zero });
        ps.rot_v_in = bind_set(p.hadamard_rot.desc_layout, { h_norm_v_, lw.sg_attn_in, lw.q_attn_in, h_rot_v_, ew.dummy_zero });
    }
    ps.q_proj = bind_set(p.attn_q4_gemv.desc_layout, { lw.q_pay, lw.q_sc, h_rot_, q_buf_ });
    ps.k_proj = bind_set(kp.desc_layout, { lw.k_pay, lw.k_sc, separate_kv ? h_rot_k_ : h_rot_, k_buf_ });
    ps.v_proj = bind_set(vp.desc_layout, { lw.v_pay, lw.v_sc, separate_kv ? h_rot_v_ : h_rot_, v_buf_ });
    ps.og_proj = bind_set(p.attn_q4_gemv.desc_layout, { lw.og_pay, lw.og_sc, h_rot_, og_buf_ });
    ps.rel_proj_w = bind_set(p.attn_q4_gemv.desc_layout, { lw.rel_pay, lw.rel_sc, h_rot_, rel_feat_ });
    if (lw.has_eora) {
        ps.eora_q = bind_set(p.eora_add.desc_layout, { lw.q_eora_a, lw.q_eora_b, h_norm_, q_buf_, eora_mid_ });
        ps.eora_o = bind_set(p.eora_add.desc_layout, { lw.o_eora_a, lw.o_eora_b, attn_out_, o_out_, eora_mid_ });
    }
    if (!lw.is_local) {
        ps.k_sconv_wproj = bind_set(p.fp16_gemv.desc_layout, { ew.dummy_zero, lw.k_sconv_wproj, h_norm_k_, k_dyn_w_ });
        ps.v_sconv_wproj = bind_set(p.fp16_gemv.desc_layout, { ew.dummy_zero, lw.v_sconv_wproj, h_norm_v_, v_dyn_w_ });
    }
    ps.k_sconv = bind_set(p.sconv_k4.desc_layout, { k_buf_, lw.k_sconv_w, sc_k, k_conv_, lw.is_local ? ew.dummy_zero : k_dyn_w_ });
    ps.v_sconv = bind_set(p.sconv_k4.desc_layout, { v_buf_, lw.v_sconv_w, sc_v, v_conv_, lw.is_local ? ew.dummy_zero : v_dyn_w_ });
    ps.k_sconv_kv = bind_set(p.sconv_norm_kv_q8.desc_layout, { k_buf_, lw.k_sconv_w, sc_k, lw.is_local ? ew.dummy_zero : k_dyn_w_, kvs.k_q, kvs.k_sc });
    ps.v_sconv_kv = bind_set(p.sconv_norm_kv_q8.desc_layout, { v_buf_, lw.v_sconv_w, sc_v, lw.is_local ? ew.dummy_zero : v_dyn_w_, kvs.v_q, kvs.v_sc });
    // Norm AFTER sconv for K and V (matching Inkling2LoopKeyValueProjection)
    ps.q_norm = bind_set(p.head_norm_clip.desc_layout, { q_buf_, lw.q_norm_scale, q_buf_ });
    ps.k_norm = bind_set(p.head_norm_clip.desc_layout, { k_conv_, ew.dummy_zero, k_conv_ });
    ps.v_norm = bind_set(p.head_norm_clip.desc_layout, { v_conv_, ew.dummy_zero, v_conv_ });
    ps.rel_norm = bind_set(p.head_norm_clip.desc_layout, { rel_feat_, lw.rel_norm_scale, rel_feat_ });
    ps.sink = bind_set(p.fp16_gemv.desc_layout, { ew.dummy_zero, lw.sink_proj, h_norm_, sink_buf_ });
    ps.rel_bias_h[0] = bind_set(p.rel_bias_batch.desc_layout, { lw.rel_proj_t, rel_feat_, rel_bias_ });
    ps.attn = bind_set(p.attention_swa_gqa_q8.desc_layout, { q_buf_, kvs.k_q, kvs.k_sc, kvs.v_q, kvs.v_sc, sink_buf_, rel_bias_, attn_out_ });
    ps.og_mul = bind_set(p.vec_ops.desc_layout, { attn_out_, og_buf_, ew.dummy_zero, ew.dummy_zero, attn_out_ });
    ps.rot_o_in = bind_set(p.hadamard_rot.desc_layout, { attn_out_, lw.sg_o_in, lw.q_o_in, attn_rot_, ew.dummy_zero });
    ps.o_proj = bind_set(p.attn_q4_gemv.desc_layout, { lw.o_pay, lw.o_sc, attn_rot_, o_out_ });
    ps.post_attn_conv = bind_set(p.sconv_k4.desc_layout, { o_out_, lw.post_attn_conv, sc_pa, o_conv_, ew.dummy_zero });
    ps.post_attn_conv_res = bind_set(p.sconv_k4_res.desc_layout, { o_out_, lw.post_attn_conv, sc_pa, h_ });
    ps.res_add_attn = bind_set(p.vec_ops.desc_layout, { h_, o_conv_, ew.dummy_zero, ew.dummy_zero, h_ });

    ps.ar_mlp = bind_set(p.attn_res_mix.desc_layout, { ar_blocks_, lw.mlp_input_q, h_ar_ });
    ps.ar_mlp_norm = bind_set(p.attn_res_norm.desc_layout, { ar_blocks_, lw.mlp_input_q, h_, lw.post_attn_norm, h_norm_ });
    ps.norm_mlp = bind_set(p.rmsnorm.desc_layout, { h_ar_, lw.post_attn_norm, h_norm_ });
    ps.rot_gu = bind_set(p.hadamard_rot.desc_layout, { h_norm_, lw.sg_gu, lw.q_gu, h_rot_, moe_gu_xi8_ });
    ps.router = bind_set(p.moe_route_topk8.desc_layout, { lw.router_w, lw.router_bias, h_norm_, moe_top_idx_, moe_top_wt_, router_logits_ });
    ps.moe_gu = bind_set(p.moe_vq_batched_gemv.desc_layout, { lw.moe_gu_pay, lw.moe_gu_al, lw.moe_meta, moe_top_idx_, ew.exp_lut_i8, moe_gu_xi8_, moe_gu_ });
    ps.swiglu = bind_set(p.moe_swiglu_softcap.desc_layout, { moe_gu_, moe_mid_ });
    ps.rot_dn[0] = bind_set(p.hadamard_rot.desc_layout, { moe_mid_, lw.sg_dn, lw.q_dn, moe_mid_rot_, moe_dn_xi8_ });
    ps.moe_dn = bind_set(p.moe_vq_batched_gemv.desc_layout, { lw.moe_dn_pay, lw.moe_dn_al, lw.moe_meta, moe_top_idx_, ew.exp_lut_i8, moe_dn_xi8_, moe_dn_ });
    // (copy_k_kv / copy_v_kv superseded by fused sconv_norm_kv_q8)
    ps.moe_sum = bind_set(p.moe_weighted_sum.desc_layout, { moe_dn_, moe_top_wt_, moe_out_ });
    ps.post_mlp_conv = bind_set(p.sconv_k4.desc_layout, { moe_out_, lw.post_mlp_conv, sc_pm, moe_conv_, ew.dummy_zero });
    ps.moe_sum_conv_res = bind_set(p.moe_sum_conv_res.desc_layout, { moe_dn_, moe_top_wt_, lw.post_mlp_conv, sc_pm, h_ });
    ps.res_add_mlp = bind_set(p.vec_ops.desc_layout, { h_, moe_conv_, ew.dummy_zero, ew.dummy_zero, h_ });
}

void ForwardRunner::record_msg_gate(VkCommandBuffer cmd, const ForwardPassStep& st, uint32_t g) {
    const auto& p = *pipes_;
    const auto& mg = pass_sets_[st.eff_idx].msg_gates[g];
    dispatch_pc(cmd, p.msg_ar_prep, mg.ar_prep, MsgPrepPC { arch_.hidden, arch_.rms_norm_eps }, 1);
    barrier_c2c(cmd);
    dispatch_pc(cmd, p.fp16_gemv, mg.down, Fp16GemvPC { arch_.gate_rank, arch_.hidden * 2u, 0u, 0u }, arch_.gate_rank);
    barrier_c2c(cmd);
    dispatch_pc(cmd, p.fp16_gemv, mg.forget, Fp16GemvPC { arch_.hidden, arch_.gate_rank, 0u, 3u }, div_ceil(arch_.hidden, 32));
    dispatch_pc(cmd, p.fp16_gemv, mg.msg, Fp16GemvPC { arch_.hidden, arch_.gate_rank, 0u, 3u }, div_ceil(arch_.hidden, 32));
    barrier_c2c(cmd);
    dispatch_pc(cmd, p.msg_gate_blend_norm, mg.blend_norm, MsgPrepPC { arch_.hidden, arch_.rms_norm_eps }, 1);
}

void ForwardRunner::record_msg_gates_qkv(VkCommandBuffer cmd, const ForwardPassStep& st) {
    const auto& p = *pipes_;
    const auto& mgs = pass_sets_[st.eff_idx].msg_gates;
    for (uint32_t g = 0; g < 3u; ++g)
        dispatch_pc(cmd, p.msg_ar_prep, mgs[g].ar_prep, MsgPrepPC { arch_.hidden, arch_.rms_norm_eps }, 1);
    barrier_c2c(cmd);
    for (uint32_t g = 0; g < 3u; ++g)
        dispatch_pc(cmd, p.fp16_gemv, mgs[g].down, Fp16GemvPC { arch_.gate_rank, arch_.hidden * 2u, 0u, 0u }, arch_.gate_rank);
    barrier_c2c(cmd);
    for (uint32_t g = 0; g < 3u; ++g) {
        dispatch_pc(cmd, p.fp16_gemv, mgs[g].forget, Fp16GemvPC { arch_.hidden, arch_.gate_rank, 0u, 3u }, div_ceil(arch_.hidden, 32));
        dispatch_pc(cmd, p.fp16_gemv, mgs[g].msg, Fp16GemvPC { arch_.hidden, arch_.gate_rank, 0u, 3u }, div_ceil(arch_.hidden, 32));
    }
    barrier_c2c(cmd);
    for (uint32_t g = 0; g < 3u; ++g)
        dispatch_pc(cmd, p.msg_gate_blend_norm, mgs[g].blend_norm, MsgPrepPC { arch_.hidden, arch_.rms_norm_eps }, 1);
}

void ForwardRunner::record_forward_token(VkCommandBuffer cmd, uint32_t token_id, uint32_t pos, bool compute_logits) {
    if (pos >= arch_.max_seq_cap) throw std::runtime_error("Position exceeds max_seq_cap");
    const uint32_t seq_len = pos + 1u;
    const auto& p = *pipes_;
    StageProfiler* sp = prof_active_;
    auto pmark = [&](ProfCat c) { if (sp) sp->mark(cmd, c); };
    const VkDeviceSize H = arch_.hidden * 4u;
    const uint32_t H4 = arch_.hidden >> 2;
    const float log_scale = (seq_len > arch_.log_scaling_n_floor)
        ? (1.0f + arch_.log_scaling_alpha * std::log(float(seq_len) / float(arch_.log_scaling_n_floor)))
        : 1.0f;
    const float attn_scale = 1.0f / std::sqrt(float(arch_.head_dim));

    // 1. Tiered embedding -> inverse Hadamard (ONLY for rotated tiers 0,1,2; tier 3 fp32 is raw!) -> embed_norm
    const bool tok_is_raw = (token_id < ew_->embed_tiers_host.size()) && (ew_->embed_tiers_host[token_id] == 3u);
    dispatch_pc(cmd, p.embed_tier_lookup, ds_embed_, EmbedPC { token_id, arch_.hidden }, 1);
    barrier_c2c(cmd);
    if (tok_is_raw) {
        dispatch_pc(cmd, p.rmsnorm, ds_embed_norm_raw_, RmsNormPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
        barrier_c2t(cmd);
        copy_slice(cmd, h_rot_, h_, H);
        barrier_t2c(cmd);
    } else {
        dispatch_pc(cmd, p.hadamard_rot, ds_embed_rot_, HadamardPC { arch_.hidden, 9, 256, 1u, 0u }, 1);
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.rmsnorm, ds_embed_norm_, RmsNormPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
        barrier_c2c(cmd);
    }

    uint32_t completed_blocks = 0u; // Inkling2Loop starts with EMPTY block_states!
    uint32_t pre_loop_nblk = 0u;
    static const bool dump_taps = []() {
        const char* e = std::getenv("NEUTRALINO_DUMP_TAPS");
        return e && e[0] != '\0';
    }();
    if (dump_taps) {
        barrier_c2t(cmd);
        copy_slice(cmd, h_, tap_dump_, H, 0, 7u * H);
        barrier_t2c(cmd);
    }

    // 2. All 48 passes: L00..L05 -> 3 x (L06..L17) -> L18..L23
    const int stop_after = []() {
        const char* e = std::getenv("NEUTRALINO_STOP_PASS");
        return e ? std::atoi(e) : -1;
    }();
    for (const auto& st : schedule_) {
        const auto& lw = ew_->layers[st.phys_layer];
        const auto& ps = pass_sets_[st.eff_idx];
        const bool is_gated = st.is_core && (st.loop_pass >= 1u);
        const bool separate_kv = (!lw.is_local) || is_gated;

        // Loop pass boundary transitions (exact match to Inkling2LoopTextModel.forward)
        if (st.eff_idx == arch_.core_start) {
            dispatch_pc(cmd, p.copy_f32, ds_cp_h_preloop_, CopyF32PC { 0u, 0u, H4 }, div_ceil(H4, 256));
            barrier_c2c(cmd);
            pre_loop_nblk = completed_blocks; // 1 (holds x_in_L00)
        } else if (is_gated && st.phys_layer == arch_.core_start) {
            // previous_block_states = block_states[pre_loop_nblk + 1 :] -> slot 2 (x_in_L12)
            barrier_c2t(cmd);
            copy_slice(cmd, ar_blocks_, prev_msg_blocks_, H, static_cast<VkDeviceSize>(pre_loop_nblk + 1u) * H, 0);
            copy_slice(cmd, h_, prev_msg_blocks_, H, 0, H);
            copy_slice(cmd, pre_loop_h_, h_, H);
            barrier_t2c(cmd);
            completed_blocks = pre_loop_nblk;
        }

        // Snapshot block_residual only when this layer is a block boundary (needed to store block_res_ -> ar_blocks_ after attn!)
        if (st.is_block_end) {
            dispatch_pc(cmd, p.copy_f32, ds_cp_h_bres_, CopyF32PC { 0u, 0u, H4 }, div_ceil(H4, 256));
            barrier_c2c(cmd);
        }
        const uint32_t n_blk_attn = completed_blocks + 1u;

        // Pre-attention AttnRes + RMSNorm (fused with zero copy_f32 when !is_gated!)
        pmark(PROF_MISC);
        if (is_gated) {
            if (lw.has_attn_res_q) {
                dispatch_pc(cmd, p.copy_f32, ds_cp_h_ar_, CopyF32PC { 0u, completed_blocks * H4, H4 }, div_ceil(H4, 256));
                barrier_c2c(cmd);
                const uint32_t nq = lw.attn_res_q_is_triple ? 3u : 1u;
                for (uint32_t i = 0; i < nq; ++i)
                    dispatch_pc(cmd, p.attn_res_mix, ps.ar_attn[i], AttnResPC { n_blk_attn, arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
                barrier_c2c(cmd);
            }
            record_msg_gates_qkv(cmd, st);
            pmark(PROF_MSG_GATE);
        } else if (lw.has_attn_res_q) {
            const uint32_t nq = lw.attn_res_q_is_triple ? 3u : 1u;
            for (uint32_t i = 0; i < nq; ++i)
                dispatch_pc(cmd, p.attn_res_norm, ps.ar_attn_norm[i], AttnResNormPC { n_blk_attn, arch_.hidden, arch_.rms_norm_eps, 1u, 1u, 1u }, 1);
        } else {
            dispatch_pc(cmd, p.rmsnorm, ps.norm_attn[0], RmsNormPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
        }
        barrier_c2c(cmd);

        // Hadamard-rotate attention inputs (separate K/V rotations on global or gated loop passes)
        pmark(PROF_MISC);
        dispatch_pc(cmd, p.hadamard_rot, ps.rot_attn_in, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1);
        if (separate_kv) {
            dispatch_pc(cmd, p.hadamard_rot, ps.rot_k_in, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1);
            dispatch_pc(cmd, p.hadamard_rot, ps.rot_v_in, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1);
        }
        barrier_c2c(cmd);
        pmark(PROF_HADAMARD);

        const auto& kp = (lw.k_bits == 5) ? p.attn_q5_gemv : p.attn_q4_gemv;
        const auto& vp = (lw.v_bits == 5) ? p.attn_q5_gemv : p.attn_q4_gemv;
        const uint32_t kvg = (lw.k_bits == 5) ? 64u : 128u;
        dispatch_pc(cmd, p.attn_q4_gemv, ps.q_proj, AttnGemvPC { arch_.q_dim, arch_.hidden, 128 }, div_ceil(arch_.q_dim, 32));
        dispatch_pc(cmd, kp, ps.k_proj, AttnGemvPC { arch_.kv_dim, arch_.hidden, kvg }, div_ceil(arch_.kv_dim, 32));
        dispatch_pc(cmd, vp, ps.v_proj, AttnGemvPC { arch_.kv_dim, arch_.hidden, kvg }, div_ceil(arch_.kv_dim, 32));
        dispatch_pc(cmd, p.attn_q4_gemv, ps.og_proj, AttnGemvPC { arch_.q_dim, arch_.hidden, 128 }, div_ceil(arch_.q_dim, 32));
        dispatch_pc(cmd, p.attn_q4_gemv, ps.rel_proj_w, AttnGemvPC { arch_.rel_dim, arch_.hidden, 128 }, div_ceil(arch_.rel_dim, 32));
        dispatch_pc(cmd, p.fp16_gemv, ps.sink, Fp16GemvPC { arch_.num_q_heads, arch_.hidden, 1u, 0u }, div_ceil(arch_.num_q_heads, 4));
        if (!lw.is_local) {
            const uint32_t dw = arch_.num_kv_heads * arch_.sconv_k;
            dispatch_pc(cmd, p.fp16_gemv, ps.k_sconv_wproj, Fp16GemvPC { dw, arch_.hidden, 1u, 0u }, div_ceil(dw, 4));
            dispatch_pc(cmd, p.fp16_gemv, ps.v_sconv_wproj, Fp16GemvPC { dw, arch_.hidden, 1u, 0u }, div_ceil(dw, 4));
        }
        if (lw.has_eora) {
            // stage 0 (B @ h_norm_) runs in parallel with Q/K/V/OG/Rel projections!
            dispatch_pc(cmd, p.eora_add, ps.eora_q, EoraPC { arch_.q_dim, arch_.hidden, arch_.eora_rank, 0u }, div_ceil(arch_.eora_rank, 4));
        }
        barrier_c2c(cmd);
        pmark(PROF_ATTN_PROJ);

        if (lw.has_eora) {
            dispatch_pc(cmd, p.eora_add, ps.eora_q, EoraPC { arch_.q_dim, arch_.hidden, arch_.eora_rank, 1u }, div_ceil(arch_.q_dim, 32));
            barrier_c2c(cmd);
            pmark(PROF_EORA);
        }

        // K/V causal k=4 sconv + per-head norm/L2-clip + direct KV-cache write (1 fused dispatch each!)
        const uint32_t dyn = lw.is_local ? 0u : 1u;
        const uint32_t rcap = kv_slots_[st.eff_idx].ring_cap;
        const float q_extra = lw.is_local ? 1.0f : log_scale;
        dispatch_pc(cmd, p.sconv_norm_kv_q8, ps.k_sconv_kv, SconvNormKvQ8PC { arch_.kv_dim, dyn, arch_.head_dim, 2u, arch_.rms_norm_eps, arch_.qk_l2_clip, pos, rcap }, arch_.num_kv_heads);
        dispatch_pc(cmd, p.sconv_norm_kv_q8, ps.v_sconv_kv, SconvNormKvQ8PC { arch_.kv_dim, dyn, arch_.head_dim, 0u, arch_.rms_norm_eps, 0.0f, pos, rcap }, arch_.num_kv_heads);
        dispatch_pc(cmd, p.head_norm_clip, ps.q_norm, HeadNormPC { arch_.num_q_heads, arch_.head_dim, arch_.rms_norm_eps, 1u, arch_.qk_l2_clip, q_extra }, arch_.num_q_heads);
        dispatch_pc(cmd, p.head_norm_clip, ps.rel_norm, HeadNormPC { arch_.num_q_heads, arch_.d_rel, arch_.rms_norm_eps, 1u, arch_.rel_l2_clip, q_extra }, arch_.num_q_heads);
        barrier_c2c(cmd);

        const uint32_t num_dist = std::min(seq_len, arch_.rel_extent);
        dispatch_pc(cmd, p.rel_bias_batch, ps.rel_bias_h[0], RelBiasPC { num_dist, arch_.d_rel, arch_.rel_extent }, div_ceil(num_dist, 64), arch_.num_q_heads);
        barrier_c2c(cmd);

        // Sliding-window (1024) or global GQA attention + attention sink + rel bias (Q8_0 ring KV!)
        const uint32_t win = lw.is_local ? arch_.sliding_window : seq_len;
        dispatch_pc(cmd, p.attention_swa_gqa_q8, ps.attn,
                    SwagqaQ8PC { seq_len, win, arch_.num_q_heads, arch_.num_kv_heads, arch_.head_dim, arch_.rel_extent, attn_scale, rcap },
                    arch_.num_kv_heads);
        barrier_c2c(cmd);
        pmark(PROF_ATTN_CORE);

        // Output gate * attn -> Hadamard o_in -> O proj (+ EoRA) -> post_attention_convolution (NO post_attn_norm here!)
        dispatch_pc(cmd, p.vec_ops, ps.og_mul, VecOpsPC { arch_.q_dim, 1u, 0.0f, 0.0f }, div_ceil(arch_.q_dim, 256));
        barrier_c2c(cmd);
        pmark(PROF_MISC);
        dispatch_pc(cmd, p.hadamard_rot, ps.rot_o_in, HadamardPC { arch_.q_dim, 3, 1024, 0u, 0u }, 1);
        barrier_c2c(cmd);
        pmark(PROF_HADAMARD);
        dispatch_pc(cmd, p.attn_q4_gemv, ps.o_proj, AttnGemvPC { arch_.hidden, arch_.q_dim, 128 }, div_ceil(arch_.hidden, 32));
        if (lw.has_eora) {
            dispatch_pc(cmd, p.eora_add, ps.eora_o, EoraPC { arch_.hidden, arch_.q_dim, arch_.eora_rank, 0u }, div_ceil(arch_.eora_rank, 4));
        }
        barrier_c2c(cmd);
        pmark(PROF_ATTN_PROJ);
        if (lw.has_eora) {
            dispatch_pc(cmd, p.eora_add, ps.eora_o, EoraPC { arch_.hidden, arch_.q_dim, arch_.eora_rank, 1u }, div_ceil(arch_.hidden, 32));
            barrier_c2c(cmd);
            pmark(PROF_EORA);
        }
        // Block boundary layers (physical 0, 6, 12, 18): push block_residual to block_states, residual = o_conv
        if (st.is_block_end) {
            dispatch_pc(cmd, p.sconv_k4, ps.post_attn_conv, SconvPC { arch_.hidden, 0u, 1u }, div_ceil(arch_.hidden, 256));
            barrier_c2c(cmd);
            dispatch_pc(cmd, p.copy_f32, ds_cp_bres_ar_, CopyF32PC { 0u, completed_blocks * H4, H4 }, div_ceil(H4, 256));
            dispatch_pc(cmd, p.copy_f32, ds_cp_oconv_h_, CopyF32PC { 0u, 0u, H4 }, div_ceil(H4, 256));
            barrier_c2c(cmd);
            completed_blocks++;
        } else {
            dispatch_pc(cmd, p.sconv_k4_res, ps.post_attn_conv_res, SconvResPC { arch_.hidden }, div_ceil(arch_.hidden, 256));
            barrier_c2c(cmd);
        }

        // Post-attn AttnRes + RMSNorm (fused when !is_gated; zero copy_f32!)
        const uint32_t n_blk_mlp = completed_blocks + 1u;
        if (is_gated) {
            dispatch_pc(cmd, p.copy_f32, ds_cp_h_ar_, CopyF32PC { 0u, completed_blocks * H4, H4 }, div_ceil(H4, 256));
            barrier_c2c(cmd);
            dispatch_pc(cmd, p.attn_res_mix, ps.ar_mlp, AttnResPC { n_blk_mlp, arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
            barrier_c2c(cmd);
            pmark(PROF_MISC);
            record_msg_gate(cmd, st, 3);
            pmark(PROF_MSG_GATE);
        } else {
            dispatch_pc(cmd, p.attn_res_norm, ps.ar_mlp_norm, AttnResNormPC { n_blk_mlp, arch_.hidden, arch_.rms_norm_eps, 1u, 1u, 1u }, 1);
        }
        barrier_c2c(cmd);
        pmark(PROF_MISC);

        // MoE: Hadamard+quant_i8(gu) + router stage 0 (parallel!) -> router stage 1 -> 5x specialized VQ gu -> SiTU-GLU -> Hadamard+quant_i8(dn) -> 5x specialized VQ dn
        dispatch_pc(cmd, p.hadamard_rot, ps.rot_gu, HadamardPC { arch_.hidden, 9, 256, 0u, 1u }, 1);
        dispatch_pc(cmd, p.moe_route_topk8, ps.router, RouterPC { arch_.n_experts, arch_.hidden, arch_.top_k, arch_.route_scale, 0u }, div_ceil(arch_.n_experts, 4));
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.moe_route_topk8, ps.router, RouterPC { arch_.n_experts, arch_.hidden, arch_.top_k, arch_.route_scale, 1u }, 1);
        barrier_c2c(cmd);
        pmark(PROF_ROUTER);
        dispatch_pc(cmd, p.moe_vq_batched_gemv, ps.moe_gu, MoeBatchPC { arch_.hidden, arch_.hidden, 0, 0, arch_.hidden }, div_ceil(arch_.hidden, 256), arch_.top_k);
        barrier_c2c(cmd);
        pmark(PROF_MOE_GU);
        dispatch_pc(cmd, p.moe_swiglu_softcap, ps.swiglu, SwigluPC { arch_.inter_size, arch_.mlp_gate_softcap, arch_.mlp_up_softcap }, div_ceil(arch_.inter_size, 256), arch_.top_k);
        barrier_c2c(cmd);
        pmark(PROF_MISC);
        dispatch_pc(cmd, p.hadamard_rot, ps.rot_dn[0], HadamardPC { arch_.inter_size, 9, 128, 0u, 1u }, 1, arch_.top_k);
        barrier_c2c(cmd);
        pmark(PROF_HADAMARD);
        dispatch_pc(cmd, p.moe_vq_batched_gemv, ps.moe_dn, MoeBatchPC { arch_.hidden, arch_.inter_size, 1, 1, arch_.hidden }, div_ceil(arch_.hidden, 256), arch_.top_k);
        barrier_c2c(cmd);
        pmark(PROF_MOE_DN);
        dispatch_pc(cmd, p.moe_sum_conv_res, ps.moe_sum_conv_res, MoeSumPC { arch_.hidden, arch_.top_k }, div_ceil(arch_.hidden, 256));
        barrier_c2c(cmd);
        pmark(PROF_MISC);

        if (dump_taps || capture_taps_) {
            int slot = -1;
            switch (st.eff_idx) {
                case 16u: slot = dump_taps ? 0 : -1; break;
                case 17u: slot = 1; break;
                case 28u: slot = dump_taps ? 2 : -1; break;
                case 29u: slot = 3; break;
                case 40u: slot = dump_taps ? 4 : -1; break;
                case 41u: slot = 5; break;
                case 47u: slot = dump_taps ? 6 : -1; break;
                default: break;
            }
            if (slot >= 0) {
                barrier_c2t(cmd);
                copy_slice(cmd, h_, tap_dump_, H, 0, static_cast<VkDeviceSize>(slot) * H);
                barrier_t2c(cmd);
            }
        }
        if (stop_after >= 0 && static_cast<int>(st.eff_idx) == stop_after) return;
    }

    if (!compute_logits) return;

    // 3. Final AttnRes ([L00, L06_p2, L12_p2, L18, out_L23] = 5 slots) -> Final RMSNorm -> Head Hadamard -> 4-tier LM head
    dispatch_pc(cmd, p.copy_f32, ds_cp_h_ar_, CopyF32PC { 0u, completed_blocks * H4, H4 }, div_ceil(H4, 256));
    barrier_c2c(cmd);
    const uint32_t final_nblk = std::min(completed_blocks + 1u, arch_.max_attn_res_blocks);
    dispatch_pc(cmd, p.attn_res_mix, ds_final_ar_, AttnResPC { final_nblk, arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
    barrier_c2c(cmd);
    dispatch_pc(cmd, p.rmsnorm, ds_final_norm_, RmsNormPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1);
    barrier_c2c(cmd);
    dispatch_pc(cmd, p.hadamard_rot, ds_head_rot_, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1);
    barrier_c2c(cmd);

    const uint32_t off_t2 = arch_.head_n4;
    const uint32_t off_t3 = off_t2 + arch_.head_n3;
    const uint32_t off_t0 = off_t3 + arch_.head_nt;
    dispatch_pc(cmd, p.lm_head_t12,    ds_head_tiers_[0], LmHeadPC { arch_.head_n4, arch_.hidden, 1, 0, arch_.final_logit_softcap }, div_ceil(arch_.head_n4, 256));
    dispatch_pc(cmd, p.lm_head_t12,    ds_head_tiers_[1], LmHeadPC { arch_.head_n3, arch_.hidden, 2, off_t2, arch_.final_logit_softcap }, div_ceil(arch_.head_n3, 256));
    dispatch_pc(cmd, p.lm_head_tiered, ds_head_tiers_[2], LmHeadPC { arch_.head_nt, arch_.hidden, 3, off_t3, arch_.final_logit_softcap }, div_ceil(arch_.head_nt, 256));
    dispatch_pc(cmd, p.lm_head_t12,    ds_head_tiers_[3], LmHeadPC { arch_.head_n0, arch_.hidden, 0, off_t0, arch_.final_logit_softcap }, div_ceil(arch_.head_n0, 256));
    barrier_c2c(cmd);
    dispatch_pc(cmd, p.argmax_f32, ds_argmax_, ArgmaxPC { arch_.unpadded_vocab }, 1);
    pmark(PROF_LM_HEAD);
}

double ForwardRunner::run_forward_token(uint32_t token_id, uint32_t pos, bool compute_logits) {
    static bool prof_once = true;
    const bool do_prof = StageProfiler::env_enabled() && compute_logits && pos >= 45 && prof_once;
    StageProfiler sp;
    if (do_prof) { sp.init(*vk_, 1024); prof_active_ = &sp; prof_once = false; }
    const char* dt_path = std::getenv("NEUTRALINO_DUMP_TAPS");
    if (dt_path && dt_path[0]) {
        static FILE* df = std::fopen(dt_path, "wb");
        VkCommandBuffer cmd = vk_->begin_one_shot();
        record_forward_token(cmd, token_id, pos, compute_logits);
        double dt = vk_->end_one_shot_timed_ms(cmd);
        if (df) {
            const uint32_t hdr[2] = { token_id, pos };
            std::fwrite(hdr, 4, 2, df);
            // 8 slices: eff 16, 17, 28, 29, 40, 41, 47, post-embed_norm h_
            std::fwrite(scratch_slice_ptr(tap_dump_), 4, 8u * arch_.hidden, df);
            // final_ar (pre-final_norm), final_norm, argmax
            std::fwrite(scratch_slice_ptr(h_ar_), 4, arch_.hidden, df);
            std::fwrite(scratch_slice_ptr(h_norm_), 4, arch_.hidden, df);
            const uint32_t am = last_argmax_id();
            std::fwrite(&am, 4, 1, df);
            std::fflush(df);
        }
        return dt;
    }
    VkCommandBuffer cmd = vk_->begin_one_shot();
    if (do_prof) sp.begin(cmd);
    record_forward_token(cmd, token_id, pos, compute_logits);
    double ms = vk_->end_one_shot_timed_ms(cmd);
    if (do_prof) { sp.dump(); sp.destroy(); prof_active_ = nullptr; }
    return ms;
}

double ForwardRunner::run_forward_prefill(const std::vector<uint32_t>& token_ids, uint32_t start_pos) {
    if (token_ids.empty()) return 0.0;
    VkCommandBuffer cmd = vk_->begin_one_shot();
    for (size_t i = 0; i < token_ids.size(); ++i) {
        if (i > 0) barrier_c2c(cmd);
        record_forward_token(cmd, token_ids[i], start_pos + static_cast<uint32_t>(i), i + 1 == token_ids.size());
    }
    return vk_->end_one_shot_timed_ms(cmd);
}

} // namespace neutralino
