#include "draft_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace neutralino {
namespace {

inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1u) & ~(a - 1u); }
inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

inline void barrier_c2c(VkCommandBuffer cmd) {
    VkMemoryBarrier mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}
inline void barrier_c2t(VkCommandBuffer cmd) {
    VkMemoryBarrier mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}
inline void barrier_t2c(VkCommandBuffer cmd) {
    VkMemoryBarrier mb {};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

template <typename PC>
void dispatch_pc(VkCommandBuffer cmd, const VkComputePipelineHandle& pipe, VkDescriptorSet ds,
                 const PC& pc, uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    vkCmdDispatch(cmd, gx, gy, gz);
}

inline BufferSlice sub(const BufferSlice& s, VkDeviceSize off, VkDeviceSize len) {
    return { s.buffer, s.offset + off, len, s.slab_idx };
}

struct FusePC { uint32_t hidden; float eps; };
struct GateRecPC { uint32_t hidden, mode, use_sb; float eps; };
struct RopeKvPC { uint32_t num_heads, head_dim, pos, ring_cap, write_f16; float eps, rope_theta; };
struct DualAttnPC { uint32_t self_len, ctx_len, window_size, num_q_heads, num_kv_heads, head_dim, ring_cap; float scale; };
struct SwigluDraftPC { uint32_t n; };
struct SubHeadPC { uint32_t count, hidden, tier; float softcap; };

} // namespace

DraftRunner::~DraftRunner() { shutdown(); }

BufferSlice DraftRunner::alloc_scratch(VkDeviceSize nbytes) {
    const VkDeviceSize align = std::max<VkDeviceSize>(256u, tew_->offset_align);
    const VkDeviceSize off = align_up(scratch_used_, align);
    const VkDeviceSize range = align_up(nbytes, 4);
    if (off + range > scratch_buf_.size) throw std::runtime_error("DraftRunner scratch overflow");
    scratch_used_ = off + range;
    return { scratch_buf_.buffer, off, range, 0 };
}

VkDescriptorSet DraftRunner::bind_set(VkDescriptorSetLayout layout, const std::vector<BufferSlice>& slices) {
    VkDescriptorSetAllocateInfo ai {};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(vk_->device(), &ai, &set) != VK_SUCCESS)
        throw std::runtime_error("vkAllocateDescriptorSets failed in DraftRunner");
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

void DraftRunner::build_pipes(const std::string& spv_dir) {
    auto spv = [&](const char* name) { return spv_dir + "/" + name + ".comp.spv"; };
    pipe_fuse_      = vk_->create_pipeline(spv("draft_fuse"), 8, sizeof(FusePC));
    pipe_gate_rec_  = vk_->create_pipeline(spv("draft_gate_rec"), 8, sizeof(GateRecPC));
    pipe_rope_kv_   = vk_->create_pipeline(spv("draft_rope_norm_kv"), 4, sizeof(RopeKvPC));
    pipe_attn_dual_ = vk_->create_pipeline(spv("draft_attn_dual"), 6, sizeof(DualAttnPC));
    pipe_swiglu_    = vk_->create_pipeline(spv("draft_swiglu"), 3, sizeof(SwigluDraftPC));
    pipe_sub_head_  = vk_->create_pipeline(spv("draft_sub_lm_head"), 7, sizeof(SubHeadPC));
    pipe_argmax_prob_ = vk_->create_pipeline(spv("draft_argmax_prob"), 2, sizeof(ArgmaxPC));
}

void DraftRunner::init(VkContext& vk, const Inkling2Arch& target_arch,
                       const EngineWeights& target_ew, const EnginePipelines& target_pipes,
                       const DraftWeights& dw, const std::string& spv_dir) {
    vk_ = &vk;
    tarch_ = target_arch;
    tew_ = &target_ew;
    tpipes_ = &target_pipes;
    dw_ = &dw;
    cfg_ = dw.cfg;

    build_pipes(spv_dir);

    // Fixed sliding-window f16 dual-KV buffers: [1024, 8192, 1024] -> ~48 MB total regardless of ctx!
    for (uint32_t li = 0; li < 3u; ++li) {
        const VkDeviceSize cap = cfg_.layer_windows[li];
        const VkDeviceSize one = align_up(cap * cfg_.kv_dim * sizeof(uint16_t), std::max<VkDeviceSize>(256u, tew_->offset_align));
        kv_bufs_[li] = vk.create_buffer(one * 4u, nullptr, true);
        VkBuffer b = kv_bufs_[li].buffer;
        self_k_[li] = { b, one * 0u, one, 0 };
        self_v_[li] = { b, one * 1u, one, 0 };
        ctx_k_[li]  = { b, one * 2u, one, 0 };
        ctx_v_[li]  = { b, one * 3u, one, 0 };
    }

    scratch_buf_ = vk.create_buffer(8ULL << 20, nullptr, true);
    scratch_used_ = 0;

    const VkDeviceSize H = cfg_.hidden * 4u, Q = cfg_.q_dim * 4u, KV = cfg_.kv_dim * 4u, I = cfg_.inter * 4u;
    for (int i = 0; i < 4; ++i) tap_in_[i] = alloc_scratch(H);
    streams_all_ = alloc_scratch(4u * H);
    h_prev_out_ = alloc_scratch(H);
    tok_emb_ = alloc_scratch(H); tok_emb_rot_ = alloc_scratch(H);
    x_ = alloc_scratch(H); h_norm_ = alloc_scratch(H);
    q_buf_ = alloc_scratch(Q); k_buf_ = alloc_scratch(KV); v_buf_ = alloc_scratch(KV);
    kc_buf_ = alloc_scratch(KV); vc_buf_ = alloc_scratch(KV);
    attn_out_ = alloc_scratch(Q); o_out_ = alloc_scratch(H);
    gate_buf_ = alloc_scratch(I); up_buf_ = alloc_scratch(I); mid_buf_ = alloc_scratch(I); mlp_out_ = alloc_scratch(H);
    h_final_ = alloc_scratch(H); h_final_rot_ = alloc_scratch(H);
    sub_logits_ = alloc_scratch(cfg_.sub_vocab * 4u);
    argmax_out_ = alloc_scratch(16);
    dummy_zero_ = alloc_scratch(256);

    desc_pool_ = vk.create_descriptor_pool(256, 2048);
    build_sets();
    reset_state();
}

void DraftRunner::build_sets() {
    const auto& p = *tpipes_;
    const auto& tew = *tew_;
    const auto& dw = *dw_;
    const VkDeviceSize H = cfg_.hidden * 4u;

    ds_fuse_ = bind_set(pipe_fuse_.desc_layout, {
        tap_in_[0], tap_in_[1], tap_in_[2], tap_in_[3],
        dw.tap_norm_all, dw.fuse_ch_weight, dw.out_norm_all, streams_all_
    });
    ds_gate_step0_ = bind_set(pipe_gate_rec_.desc_layout, {
        sub(streams_all_, 0, H), tok_emb_, dw.gate_tgt, dw.gate_rec, dw.rec_norm, dw.step_bias, dw.input_dflare_norm, x_
    });
    ds_gate_stepk_ = bind_set(pipe_gate_rec_.desc_layout, {
        h_prev_out_, tok_emb_, dw.gate_tgt, dw.gate_rec, dw.rec_norm, dw.step_bias, dw.input_dflare_norm, x_
    });

    ds_embed_ = bind_set(p.embed_tier_lookup.desc_layout, {
        tew.embed_tier_of_tok, tew.embed_row_of_tok, tew.embed_t0_w,
        tew.embed_q4_q, tew.embed_q4_sc, tew.embed_q3_q, tew.embed_q3_sc,
        tew.embed_tail_p, tew.embed_tail_al, tew.vocab_lut_i8, tok_emb_
    });
    ds_embed_rot_ = bind_set(p.hadamard_rot.desc_layout, { tok_emb_, tew.embed_sg, tew.embed_q, tok_emb_rot_, tew.dummy_zero });
    ds_embed_norm_ = bind_set(p.rmsnorm.desc_layout, { tok_emb_rot_, tew.embed_norm_w, tok_emb_ });
    ds_embed_norm_raw_ = bind_set(p.rmsnorm.desc_layout, { tok_emb_, tew.embed_norm_w, tok_emb_rot_ });
    ds_final_norm_ = bind_set(p.rmsnorm.desc_layout, { x_, dw.final_norm_w, h_final_ });
    ds_head_rot_ = bind_set(p.hadamard_rot.desc_layout, { h_final_, tew.head_sg, tew.head_q, h_final_rot_, tew.dummy_zero });

    ds_sub_head_[1] = bind_set(pipe_sub_head_.desc_layout, { tew.head_t1_pay, tew.head_t1_sc, tew.vocab_lut_i8, dw.tier_rows[1], dw.tier_subs[1], h_final_rot_, sub_logits_ });
    ds_sub_head_[2] = bind_set(pipe_sub_head_.desc_layout, { tew.head_t2_pay, tew.head_t2_sc, tew.vocab_lut_i8, dw.tier_rows[2], dw.tier_subs[2], h_final_rot_, sub_logits_ });
    ds_sub_head_[3] = bind_set(pipe_sub_head_.desc_layout, { tew.head_t3_pay, tew.head_t3_al, tew.vocab_lut_i8, dw.tier_rows[3], dw.tier_subs[3], h_final_rot_, sub_logits_ });
    ds_sub_head_[0] = bind_set(pipe_sub_head_.desc_layout, { tew.head_t0_w, tew.dummy_zero, tew.vocab_lut_i8, dw.tier_rows[0], dw.tier_subs[0], h_final_, sub_logits_ });
    ds_argmax_ = bind_set(pipe_argmax_prob_.desc_layout, { sub_logits_, argmax_out_ });

    for (uint32_t li = 0; li < 3u; ++li) {
        const auto& L = dw.layers[li];
        auto& ls = lsets_[li];
        BufferSlice ctx_stream = sub(streams_all_, static_cast<VkDeviceSize>(li + 1u) * H, H);
        ls.in_norm   = bind_set(p.rmsnorm.desc_layout, { x_, L.in_norm, h_norm_ });
        ls.post_norm = bind_set(p.rmsnorm.desc_layout, { x_, L.post_norm, h_norm_ });
        ls.q_proj    = bind_set(p.attn_q4_gemv.desc_layout, { L.q_pay, L.q_sc, h_norm_, q_buf_ });
        ls.k_proj    = bind_set(p.attn_q4_gemv.desc_layout, { L.k_pay, L.k_sc, h_norm_, k_buf_ });
        ls.v_proj    = bind_set(p.attn_q4_gemv.desc_layout, { L.v_pay, L.v_sc, h_norm_, v_buf_ });
        ls.kc_proj   = bind_set(p.attn_q4_gemv.desc_layout, { L.kc_pay, L.kc_sc, ctx_stream, kc_buf_ });
        ls.vc_proj   = bind_set(p.attn_q4_gemv.desc_layout, { L.vc_pay, L.vc_sc, ctx_stream, vc_buf_ });
        ls.o_proj    = bind_set(p.attn_q4_gemv.desc_layout, { L.o_pay, L.o_sc, attn_out_, o_out_ });
        ls.q_rope    = bind_set(pipe_rope_kv_.desc_layout, { q_buf_, L.q_norm, q_buf_, self_k_[li] });
        ls.k_rope    = bind_set(pipe_rope_kv_.desc_layout, { k_buf_, L.k_norm, k_buf_, self_k_[li] });
        ls.v_copy    = bind_set(pipe_rope_kv_.desc_layout, { v_buf_, L.k_norm, k_buf_, self_v_[li] });
        ls.kc_rope   = bind_set(pipe_rope_kv_.desc_layout, { kc_buf_, L.k_norm_ctx, kc_buf_, ctx_k_[li] });
        ls.vc_copy   = bind_set(pipe_rope_kv_.desc_layout, { vc_buf_, L.k_norm_ctx, kc_buf_, ctx_v_[li] });
        ls.attn      = bind_set(pipe_attn_dual_.desc_layout, { q_buf_, self_k_[li], self_v_[li], ctx_k_[li], ctx_v_[li], attn_out_ });
        ls.res_attn  = bind_set(p.vec_ops.desc_layout, { x_, o_out_, dummy_zero_, dummy_zero_, x_ });
        ls.gate_proj = bind_set(p.attn_q4_gemv.desc_layout, { L.gate_pay, L.gate_sc, h_norm_, gate_buf_ });
        ls.up_proj   = bind_set(p.attn_q4_gemv.desc_layout, { L.up_pay, L.up_sc, h_norm_, up_buf_ });
        ls.swiglu    = bind_set(pipe_swiglu_.desc_layout, { gate_buf_, up_buf_, mid_buf_ });
        ls.down_proj = bind_set(p.attn_q4_gemv.desc_layout, { L.down_pay, L.down_sc, mid_buf_, mlp_out_ });
        ls.res_mlp   = bind_set(p.vec_ops.desc_layout, { x_, mlp_out_, dummy_zero_, dummy_zero_, x_ });
    }
}

void DraftRunner::shutdown() {
    if (!vk_ || vk_->device() == VK_NULL_HANDLE) return;
    auto dp = [&](VkComputePipelineHandle& h) { vk_->destroy_pipeline(h); };
    dp(pipe_fuse_); dp(pipe_gate_rec_); dp(pipe_rope_kv_); dp(pipe_attn_dual_); dp(pipe_swiglu_); dp(pipe_sub_head_); dp(pipe_argmax_prob_);
    if (desc_pool_ != VK_NULL_HANDLE) { vkDestroyDescriptorPool(vk_->device(), desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
    for (auto& b : kv_bufs_) vk_->destroy_buffer(b);
    vk_->destroy_buffer(scratch_buf_);
}

void DraftRunner::reset_state() {
    for (auto& b : kv_bufs_) if (b.mapped) std::memset(b.mapped, 0, static_cast<size_t>(b.size));
    if (scratch_buf_.mapped) std::memset(scratch_buf_.mapped, 0, static_cast<size_t>(scratch_buf_.size));
}

float* DraftRunner::tap_input_ptr(uint32_t idx) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_buf_.mapped) + tap_in_[idx].offset);
}

const float* DraftRunner::debug_buf_ptr(const char* name) const {
    auto p = [&](const BufferSlice& s) {
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + s.offset);
    };
    std::string n(name);
    if (n == "streams") return p(streams_all_);
    if (n == "emb") return p(tok_emb_);
    if (n == "x") return p(x_);
    if (n == "h_final") return p(h_final_);
    if (n == "attn_out") return p(attn_out_);
    if (n == "q") return p(q_buf_);
    if (n == "kc") return p(kc_buf_);
    return nullptr;
}

uint32_t DraftRunner::last_argmax_id() const {
    return *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + argmax_out_.offset);
}

float DraftRunner::last_argmax_val() const {
    return *reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + argmax_out_.offset + 4u);
}

float DraftRunner::last_argmax_prob() const {
    return *reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + argmax_out_.offset + 8u);
}

float DraftRunner::last_argmax_margin() const {
    return *reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf_.mapped) + argmax_out_.offset + 12u);
}

double DraftRunner::ingest_target_taps(const float* t17, const float* t29, const float* t41, const float* t48, uint32_t pos) {
    const size_t nbytes = cfg_.hidden * sizeof(float);
    if (t17) std::memcpy(tap_input_ptr(0), t17, nbytes);
    if (t29) std::memcpy(tap_input_ptr(1), t29, nbytes);
    if (t41) std::memcpy(tap_input_ptr(2), t41, nbytes);
    if (t48) std::memcpy(tap_input_ptr(3), t48, nbytes);

    const auto& p = *tpipes_;
    VkCommandBuffer cmd = vk_->begin_one_shot();
    dispatch_pc(cmd, pipe_fuse_, ds_fuse_, FusePC { cfg_.hidden, cfg_.rms_norm_eps }, 4u);
    barrier_c2c(cmd);
    for (uint32_t li = 0; li < 3u; ++li) {
        const auto& ls = lsets_[li];
        const uint32_t cap = cfg_.layer_windows[li];
        dispatch_pc(cmd, p.attn_q4_gemv, ls.kc_proj, AttnGemvPC { cfg_.kv_dim, cfg_.hidden, 128u }, div_ceil(cfg_.kv_dim, 32u));
        dispatch_pc(cmd, p.attn_q4_gemv, ls.vc_proj, AttnGemvPC { cfg_.kv_dim, cfg_.hidden, 128u }, div_ceil(cfg_.kv_dim, 32u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, pipe_rope_kv_, ls.kc_rope, RopeKvPC { cfg_.n_kv_heads, cfg_.head_dim, pos, cap, 1u, cfg_.rms_norm_eps, cfg_.rope_theta }, cfg_.n_kv_heads);
        dispatch_pc(cmd, pipe_rope_kv_, ls.vc_copy, RopeKvPC { cfg_.n_kv_heads, cfg_.head_dim, pos, cap, 2u, cfg_.rms_norm_eps, cfg_.rope_theta }, cfg_.n_kv_heads);
        if (li + 1u < 3u) barrier_c2c(cmd);
    }
    return vk_->end_one_shot_timed_ms(cmd);
}

uint32_t DraftRunner::step_draft(uint32_t tok_id, uint32_t pos, uint32_t ctx_end, bool is_step0,
                                 bool compute_logits, uint32_t gate_mode, double* out_ms) {
    const auto& p = *tpipes_;
    const auto& tew = *tew_;
    const auto& dw = *dw_;
    const bool tok_is_raw = (tok_id < tew.embed_tiers_host.size()) && (tew.embed_tiers_host[tok_id] == 3u);
    const float attn_scale = 1.0f / std::sqrt(float(cfg_.head_dim));
    const VkDeviceSize H = cfg_.hidden * 4u;

    VkCommandBuffer cmd = vk_->begin_one_shot();
    dispatch_pc(cmd, p.embed_tier_lookup, ds_embed_, EmbedPC { tok_id, cfg_.hidden }, 1u);
    barrier_c2c(cmd);
    if (tok_is_raw) {
        dispatch_pc(cmd, p.rmsnorm, ds_embed_norm_raw_, RmsNormPC { cfg_.hidden, cfg_.rms_norm_eps, 1u }, 1u);
        barrier_c2t(cmd);
        VkBufferCopy c { tok_emb_rot_.offset, tok_emb_.offset, H };
        vkCmdCopyBuffer(cmd, scratch_buf_.buffer, scratch_buf_.buffer, 1, &c);
        barrier_t2c(cmd);
    } else {
        dispatch_pc(cmd, p.hadamard_rot, ds_embed_rot_, HadamardPC { cfg_.hidden, 9, 256, 1u, 0u }, 1u);
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.rmsnorm, ds_embed_norm_, RmsNormPC { cfg_.hidden, cfg_.rms_norm_eps, 1u }, 1u);
        barrier_c2c(cmd);
    }

    dispatch_pc(cmd, pipe_gate_rec_, is_step0 ? ds_gate_step0_ : ds_gate_stepk_,
                GateRecPC { cfg_.hidden, gate_mode, 1u, cfg_.rms_norm_eps }, 1u);
    barrier_c2c(cmd);

    for (uint32_t li = 0; li < 3u; ++li) {
        const auto& ls = lsets_[li];
        const uint32_t cap = cfg_.layer_windows[li];
        dispatch_pc(cmd, p.rmsnorm, ls.in_norm, RmsNormPC { cfg_.hidden, cfg_.rms_norm_eps, 1u }, 1u);
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.attn_q4_gemv, ls.q_proj, AttnGemvPC { cfg_.q_dim, cfg_.hidden, 128u }, div_ceil(cfg_.q_dim, 32u));
        dispatch_pc(cmd, p.attn_q4_gemv, ls.k_proj, AttnGemvPC { cfg_.kv_dim, cfg_.hidden, 128u }, div_ceil(cfg_.kv_dim, 32u));
        dispatch_pc(cmd, p.attn_q4_gemv, ls.v_proj, AttnGemvPC { cfg_.kv_dim, cfg_.hidden, 128u }, div_ceil(cfg_.kv_dim, 32u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, pipe_rope_kv_, ls.q_rope, RopeKvPC { cfg_.n_q_heads, cfg_.head_dim, pos, cap, 0u, cfg_.rms_norm_eps, cfg_.rope_theta }, cfg_.n_q_heads);
        dispatch_pc(cmd, pipe_rope_kv_, ls.k_rope, RopeKvPC { cfg_.n_kv_heads, cfg_.head_dim, pos, cap, 1u, cfg_.rms_norm_eps, cfg_.rope_theta }, cfg_.n_kv_heads);
        dispatch_pc(cmd, pipe_rope_kv_, ls.v_copy, RopeKvPC { cfg_.n_kv_heads, cfg_.head_dim, pos, cap, 2u, cfg_.rms_norm_eps, cfg_.rope_theta }, cfg_.n_kv_heads);
        barrier_c2c(cmd);
        dispatch_pc(cmd, pipe_attn_dual_, ls.attn, DualAttnPC { pos + 1u, ctx_end, cap, cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.head_dim, cap, attn_scale }, cfg_.n_kv_heads);
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.attn_q4_gemv, ls.o_proj, AttnGemvPC { cfg_.hidden, cfg_.q_dim, 128u }, div_ceil(cfg_.hidden, 32u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.vec_ops, ls.res_attn, VecOpsPC { cfg_.hidden, 0u, 0.0f, 0.0f }, div_ceil(cfg_.hidden, 256u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.rmsnorm, ls.post_norm, RmsNormPC { cfg_.hidden, cfg_.rms_norm_eps, 1u }, 1u);
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.attn_q4_gemv, ls.gate_proj, AttnGemvPC { cfg_.inter, cfg_.hidden, 128u }, div_ceil(cfg_.inter, 32u));
        dispatch_pc(cmd, p.attn_q4_gemv, ls.up_proj, AttnGemvPC { cfg_.inter, cfg_.hidden, 128u }, div_ceil(cfg_.inter, 32u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, pipe_swiglu_, ls.swiglu, SwigluDraftPC { cfg_.inter }, div_ceil(cfg_.inter, 256u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.attn_q4_gemv, ls.down_proj, AttnGemvPC { cfg_.hidden, cfg_.inter, 128u }, div_ceil(cfg_.hidden, 32u));
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.vec_ops, ls.res_mlp, VecOpsPC { cfg_.hidden, 0u, 0.0f, 0.0f }, div_ceil(cfg_.hidden, 256u));
        barrier_c2c(cmd);
    }

    // Save raw x_out for recurrence step k+1
    barrier_c2t(cmd);
    VkBufferCopy cp { x_.offset, h_prev_out_.offset, H };
    vkCmdCopyBuffer(cmd, scratch_buf_.buffer, scratch_buf_.buffer, 1, &cp);
    barrier_t2c(cmd);

    if (compute_logits) {
        dispatch_pc(cmd, p.rmsnorm, ds_final_norm_, RmsNormPC { cfg_.hidden, cfg_.rms_norm_eps, 1u }, 1u);
        barrier_c2c(cmd);
        dispatch_pc(cmd, p.hadamard_rot, ds_head_rot_, HadamardPC { cfg_.hidden, 9, 256, 0u, 0u }, 1u);
        barrier_c2c(cmd);
        for (int t = 0; t < 4; ++t) {
            if (dw.tier_counts[t] == 0u) continue;
            dispatch_pc(cmd, pipe_sub_head_, ds_sub_head_[t],
                        SubHeadPC { dw.tier_counts[t], cfg_.hidden, static_cast<uint32_t>(t), cfg_.softcap },
                        div_ceil(dw.tier_counts[t], 256u));
        }
        barrier_c2c(cmd);
        dispatch_pc(cmd, pipe_argmax_prob_, ds_argmax_, ArgmaxPC { cfg_.sub_vocab }, 1u);
    }

    double ms = vk_->end_one_shot_timed_ms(cmd);
    if (out_ms) *out_ms += ms;
    last_tok_id_ = tok_id;
    if (!compute_logits) return 0u;
    const uint32_t sub_id = last_argmax_id();
    return (sub_id < dw.vocab_ids_host.size()) ? static_cast<uint32_t>(dw.vocab_ids_host[sub_id]) : 0u;
}

double DraftRunner::advance_verified(const float* t17, const float* t29, const float* t41, const float* t48,
                                     uint32_t tok_pos, uint32_t next_tok_id, uint32_t gate_mode) {
    double ms = ingest_target_taps(t17, t29, t41, t48, tok_pos);
    step_draft(next_tok_id, tok_pos, tok_pos + 1u, true, false, gate_mode, &ms);
    return ms;
}

} // namespace neutralino
