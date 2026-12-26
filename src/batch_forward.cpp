#include "batch_forward.hpp"
#include "stage_profiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace neutralino {
namespace {

inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) & ~(a - 1); }
inline uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline BufferSlice sub(const BufferSlice& b, VkDeviceSize off, VkDeviceSize len) {
    return { b.buffer, b.offset + off, len, b.slab_idx };
}

void mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags s, VkAccessFlags sa,
                 VkPipelineStageFlags d, VkAccessFlags da) {
    VkMemoryBarrier mb { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da };
    vkCmdPipelineBarrier(cmd, s, d, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
inline void b_c2c(VkCommandBuffer c) {
    mem_barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
inline void b_c2i(VkCommandBuffer c) {
    mem_barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
}
inline void b_c2t(VkCommandBuffer c) {
    mem_barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}
inline void b_t2c(VkCommandBuffer c) {
    mem_barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

template <typename PC>
void disp(VkCommandBuffer c, const VkComputePipelineHandle& p, VkDescriptorSet ds,
          const PC& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(c, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    vkCmdDispatch(c, gx, gy, gz);
}

struct GemmQPC       { uint32_t rows, cols, T, group_size; };
struct Fp16GemmPC    { uint32_t rows, cols, T, is_fp32, act_mode; };
struct LmHeadB4PC    { uint32_t rows, hidden, tier, perm_offset, T, vocab_stride; float softcap; };
struct SconvRbPC     { uint32_t hidden, kv_dim, top_k, max_t, n_keep, stride_f32; };
struct MoeGrpPC      { uint32_t T, top_k, is_down, gx_rows; };
struct BSconvKvPC    { uint32_t dim, is_dynamic, head_dim, norm_mode; float eps, l2_clip; uint32_t start_pos, T, ring_cap, phase; };
struct BSconvResPC   { uint32_t dim, T, is_block_end, ar_slot, max_blk, phase; };
struct BMoeSumPC     { uint32_t hidden, top_k, T, phase; };
struct BRouterTopkPC { uint32_t num_experts, top_k; float route_scale; };
struct BAttnResPC    { uint32_t num_blocks, hidden; float eps; uint32_t max_blk, use_cur_h, use_ln; };
struct BMsgOpsPC     { uint32_t hidden; float eps; uint32_t mode; };
struct BAttnSwaPC    { uint32_t start_pos, is_local, window_size, num_q_heads, num_kv_heads, head_dim, d_rel, rel_extent; float attn_scale; uint32_t T, ring_cap; };

} // namespace

BatchRunner::~BatchRunner() { shutdown(); }

BufferSlice BatchRunner::alloc_b(VkDeviceSize nbytes) {
    const VkDeviceSize align = std::max<VkDeviceSize>(ew_->offset_align, 16);
    const VkDeviceSize off = align_up(batch_used_, align);
    const VkDeviceSize range = align_up(nbytes, 4);
    if (off + range > batch_buf_.size) throw std::runtime_error("BatchRunner buffer overflow");
    batch_used_ = off + range;
    return { batch_buf_.buffer, off, range, 0 };
}

VkDescriptorSet BatchRunner::bind_set(VkDescriptorSetLayout layout, const std::vector<BufferSlice>& slices) {
    VkDescriptorSetAllocateInfo ai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, desc_pool_, 1, &layout };
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(vk_->device(), &ai, &set) != VK_SUCCESS)
        throw std::runtime_error("vkAllocateDescriptorSets failed in BatchRunner");
    std::vector<VkDescriptorBufferInfo> infos(slices.size());
    std::vector<VkWriteDescriptorSet> writes(slices.size());
    for (size_t i = 0; i < slices.size(); ++i) {
        infos[i] = { slices[i].buffer, slices[i].offset, slices[i].range };
        writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, uint32_t(i), 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
    }
    vkUpdateDescriptorSets(vk_->device(), uint32_t(writes.size()), writes.data(), 0, nullptr);
    return set;
}

void BatchRunner::load_pipelines(const std::string& spv_dir) {
    auto p = [&](const char* n) { return spv_dir + "/" + n; };
    const bool wmma = vk_->use_wmma_16x16();
    bp_.attn_q4_gemm      = vk_->create_pipeline(p(wmma ? "attn_q4_gemm.comp.spv"   : "attn_q4_gemm_nowmma.comp.spv"),   4, sizeof(GemmQPC));
    bp_.attn_q4_gemm_s    = vk_->create_pipeline(p(wmma ? "attn_q4_gemm_s.comp.spv" : "attn_q4_gemm_nowmma_s.comp.spv"), 4, sizeof(GemmQPC));
    bp_.attn_q5_gemm      = vk_->create_pipeline(p(wmma ? "attn_q5_gemm.comp.spv"   : "attn_q5_gemm_nowmma.comp.spv"),   4, sizeof(GemmQPC));
    bp_.attn_q5_gemm_s    = vk_->create_pipeline(p(wmma ? "attn_q5_gemm_s.comp.spv" : "attn_q5_gemm_nowmma_s.comp.spv"), 4, sizeof(GemmQPC));
    bp_.attn_q4_b4        = vk_->create_pipeline(p("attn_q4_b4_fast.comp.spv"),   4, sizeof(GemmQPC));
    bp_.attn_q5_b4        = vk_->create_pipeline(p("attn_q5_b4_fast.comp.spv"),   4, sizeof(GemmQPC));
    bp_.fp16_gemm         = vk_->create_pipeline(p(wmma ? "fp16_gemm.comp.spv"      : "fp16_gemm_nowmma.comp.spv"),      4, sizeof(Fp16GemmPC));
    bp_.fp16_b4           = vk_->create_pipeline(p("fp16_b4.comp.spv"),           4, sizeof(Fp16GemmPC));
    bp_.lm_head_b4        = vk_->create_pipeline(p("lm_head_b4.comp.spv"),        6, sizeof(LmHeadB4PC));
    bp_.sconv_rollback    = vk_->create_pipeline(p("sconv_rollback.comp.spv"),    7, sizeof(SconvRbPC));
    bp_.batch_f32_to_f16  = vk_->create_pipeline(p("batch_f32_to_f16.comp.spv"),  2, sizeof(uint32_t));
    bp_.moe_group_build   = vk_->create_pipeline(p("moe_group_build.comp.spv"),   5, sizeof(MoeGrpPC));
    for (int i = 0; i < 5; ++i) {
        char buf[48];
        std::snprintf(buf, sizeof(buf), wmma ? "moe_vq_gemm_r%d.comp.spv" : "moe_vq_gemm_nowmma_r%d.comp.spv", 4 + i);
        bp_.moe_vq_gemm_r[i] = vk_->create_pipeline(p(buf), 8, sizeof(MoeBatchPC));
        std::snprintf(buf, sizeof(buf), "moe_vq_b4_r%d.comp.spv", 4 + i);
        bp_.moe_vq_b4_r[i] = vk_->create_pipeline(p(buf), 8, sizeof(MoeBatchPC));
    }
    bp_.batch_sconv_kv      = vk_->create_pipeline(p("batch_sconv_kv_q8.comp.spv"),   6, sizeof(BSconvKvPC));
    bp_.batch_sconv_res     = vk_->create_pipeline(p("batch_sconv_res.comp.spv"),     5, sizeof(BSconvResPC));
    bp_.batch_moe_sum_res   = vk_->create_pipeline(p("batch_moe_sum_res.comp.spv"),   5, sizeof(BMoeSumPC));
    bp_.batch_rmsnorm       = vk_->create_pipeline(p("batch_rmsnorm.comp.spv"),       3, sizeof(RmsNormPC));
    bp_.batch_router_topk8  = vk_->create_pipeline(p("batch_router_topk8.comp.spv"),  4, sizeof(BRouterTopkPC));
    bp_.batch_attn_res      = vk_->create_pipeline(p("batch_attn_res.comp.spv"),      5, sizeof(BAttnResPC));
    bp_.batch_msg_ops       = vk_->create_pipeline(p("batch_msg_ops.comp.spv"),       6, sizeof(BMsgOpsPC));
    bp_.batch_attn_swa      = vk_->create_pipeline(p(wmma ? "batch_attn_swa_q8.comp.spv" : "batch_attn_swa_q8_nowmma.comp.spv"), 9, sizeof(BAttnSwaPC));
    bp_.batch_eora_add      = vk_->create_pipeline(p("batch_eora_add.comp.spv"),      5, sizeof(EoraPC));
}

void BatchRunner::destroy_pipelines() {
    vk_->destroy_pipeline(bp_.attn_q4_gemm);
    vk_->destroy_pipeline(bp_.attn_q4_gemm_s);
    vk_->destroy_pipeline(bp_.attn_q5_gemm);
    vk_->destroy_pipeline(bp_.attn_q5_gemm_s);
    vk_->destroy_pipeline(bp_.attn_q4_b4);
    vk_->destroy_pipeline(bp_.attn_q5_b4);
    vk_->destroy_pipeline(bp_.fp16_gemm);
    vk_->destroy_pipeline(bp_.fp16_b4);
    vk_->destroy_pipeline(bp_.lm_head_b4);
    vk_->destroy_pipeline(bp_.sconv_rollback);
    vk_->destroy_pipeline(bp_.batch_f32_to_f16);
    vk_->destroy_pipeline(bp_.moe_group_build);
    for (int i = 0; i < 5; ++i) {
        vk_->destroy_pipeline(bp_.moe_vq_gemm_r[i]);
        vk_->destroy_pipeline(bp_.moe_vq_b4_r[i]);
    }
    vk_->destroy_pipeline(bp_.batch_sconv_kv);
    vk_->destroy_pipeline(bp_.batch_sconv_res);
    vk_->destroy_pipeline(bp_.batch_moe_sum_res);
    vk_->destroy_pipeline(bp_.batch_rmsnorm);
    vk_->destroy_pipeline(bp_.batch_router_topk8);
    vk_->destroy_pipeline(bp_.batch_attn_res);
    vk_->destroy_pipeline(bp_.batch_msg_ops);
    vk_->destroy_pipeline(bp_.batch_attn_swa);
    vk_->destroy_pipeline(bp_.batch_eora_add);
}

void BatchRunner::init(VkContext& vk, const Inkling2Arch& arch, const EngineWeights& weights,
                       const EnginePipelines& pipes, ForwardRunner& single_runner,
                       const std::string& spv_dir, uint32_t max_batch) {
    vk_ = &vk; arch_ = arch; ew_ = &weights; pipes_ = &pipes; single_ = &single_runner;
    max_batch_ = max_batch;
    schedule_ = build_48_pass_schedule(arch_);
    load_pipelines(spv_dir);

    const VkDeviceSize B = max_batch_;
    const VkDeviceSize H = arch_.hidden * 4u, Q = arch_.q_dim * 4u, KV = arch_.kv_dim * 4u;
    const VkDeviceSize I = arch_.inter_size * 4u, K = arch_.top_k;
    // Dynamically scale batch scratch buffer with max_batch (~900 KB/tok + 32 MB fixed/sconv-hist headroom).
    const VkDeviceSize scratch_bytes = std::max<VkDeviceSize>(96ULL << 20, (static_cast<VkDeviceSize>(max_batch) * 900ULL * 1024ULL) + (32ULL << 20));
    batch_buf_ = vk.create_buffer(scratch_bytes, nullptr, true);
    sconv_snap_ = vk.create_buffer(single_->sconv_buffer().size, nullptr, true);
    batch_used_ = 0;

    b_h_ = alloc_b(B * H); b_pre_loop_h_ = alloc_b(B * H);
    b_h_norm_ = alloc_b(B * H); b_h_norm_k_ = alloc_b(B * H); b_h_norm_v_ = alloc_b(B * H);
    b_h_rot_ = alloc_b(B * H); b_h_rot_k_ = alloc_b(B * H); b_h_rot_v_ = alloc_b(B * H);
    b_h_rot_f16_ = alloc_b(B * (H / 2u)); b_h_rot_k_f16_ = alloc_b(B * (H / 2u)); b_h_rot_v_f16_ = alloc_b(B * (H / 2u));
    b_attn_rot_f16_ = alloc_b(B * (Q / 2u));
    b_h_ar_ = alloc_b(B * H); b_h_ar_k_ = alloc_b(B * H); b_h_ar_v_ = alloc_b(B * H);
    b_ar_blocks_ = alloc_b(B * arch_.max_attn_res_blocks * H);
    b_prev_msg_ = alloc_b(B * 2u * H);
    b_q_ = alloc_b(B * Q); b_k_ = alloc_b(B * KV); b_v_ = alloc_b(B * KV);
    b_og_ = alloc_b(B * Q); b_rel_ = alloc_b(B * arch_.rel_dim * 4u);
    b_attn_out_ = alloc_b(B * Q); b_attn_rot_ = alloc_b(B * Q); b_o_out_ = alloc_b(B * H);
    b_k_dyn_w_ = alloc_b(B * arch_.num_kv_heads * arch_.sconv_k * 4u);
    b_v_dyn_w_ = alloc_b(B * arch_.num_kv_heads * arch_.sconv_k * 4u);
    b_sink_ = alloc_b(B * arch_.num_q_heads * 4u);
    b_eora_mid_ = alloc_b(B * 64u * 4u);
    b_router_logits_ = alloc_b(B * arch_.n_experts * 4u);
    b_top_idx_ = alloc_b(B * K * 4u); b_top_wt_ = alloc_b(B * K * 4u);
    b_gu_xi8_ = alloc_b(B * 145u * 16u); b_dn_xi8_ = alloc_b(B * K * 145u * 16u);
    b_moe_gu_ = alloc_b(B * K * H); b_moe_mid_ = alloc_b(B * K * I);
    b_moe_mid_rot_ = alloc_b(B * K * I); b_moe_dn_ = alloc_b(B * K * H);
    b_grp_hdr_gu_ = alloc_b(5u * 128u * 16u); b_pairs_gu_ = alloc_b(B * K * 4u); b_ind_gu_ = alloc_b(5u * 12u);
    b_grp_hdr_dn_ = alloc_b(5u * 128u * 16u); b_pairs_dn_ = alloc_b(B * K * 4u); b_ind_dn_ = alloc_b(5u * 12u);
    for (uint32_t s = 0; s < 3; ++s) {
        b_msg_cur_[s] = alloc_b(B * H);
        b_msg_concat_[s] = alloc_b(B * 2u * H);
        b_msg_mid_[s] = alloc_b(B * arch_.gate_rank * 4u);
        b_msg_fg_[s] = alloc_b(B * H);
        b_msg_mg_[s] = alloc_b(B * H);
    }
    b_logits_ = alloc_b(kMaxLogitBatch * arch_.unpadded_vocab * 4u);
    b_argmax_ = alloc_b(kMaxLogitBatch * 16u);
    for (int i = 0; i < 4; ++i) b_taps_[i] = alloc_b(kTapCap * H);
    // Tiny per-pass history for instant <1 ms speculative sconv rollback (48 * 4 * (2*KV + H + K*H) * 4 ≈ 20 MB)
    b_sconv_k_hist_ = alloc_b(arch_.eff_layers * kMaxLogitBatch * KV);
    b_sconv_v_hist_ = alloc_b(arch_.eff_layers * kMaxLogitBatch * KV);
    b_sconv_o_hist_ = alloc_b(arch_.eff_layers * kMaxLogitBatch * H);
    b_sconv_m_hist_ = alloc_b(arch_.eff_layers * kMaxLogitBatch * K * H);
    b_sconv_wt_hist_ = alloc_b(arch_.eff_layers * kMaxLogitBatch * K * 4u);

    desc_pool_ = vk.create_descriptor_pool(6144, 32768);
    const auto& p = *pipes_;
    ds_embed_tok_.resize(max_batch_);
    for (uint32_t t = 0; t < max_batch_; ++t) {
        ds_embed_tok_[t] = bind_set(p.embed_tier_lookup.desc_layout, {
            ew_->embed_tier_of_tok, ew_->embed_row_of_tok, ew_->embed_t0_w,
            ew_->embed_q4_q, ew_->embed_q4_sc, ew_->embed_q3_q, ew_->embed_q3_sc,
            ew_->embed_tail_p, ew_->embed_tail_al, ew_->vocab_lut_i8, sub(b_h_rot_, t * H, H)
        });
    }
    ds_embed_rot_  = bind_set(p.hadamard_rot.desc_layout, { b_h_rot_, ew_->embed_sg, ew_->embed_q, b_h_, ew_->dummy_zero });
    ds_embed_norm_ = bind_set(bp_.batch_rmsnorm.desc_layout, { b_h_, ew_->embed_norm_w, b_h_ });
    ds_final_ar_   = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, ew_->final_input_q, b_h_, ew_->final_norm_w, b_h_norm_ });
    ds_final_ar_raw_ = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, ew_->final_input_q, b_h_, ew_->final_norm_w, b_h_ar_ });
    ds_final_norm_ = bind_set(bp_.batch_rmsnorm.desc_layout, { b_h_ar_, ew_->final_norm_w, b_h_norm_ });
    ds_head_rot_   = bind_set(p.hadamard_rot.desc_layout, { b_h_norm_, ew_->head_sg, ew_->head_q, b_h_rot_, ew_->dummy_zero });
    const VkDeviceSize VBYTES = arch_.unpadded_vocab * 4u;
    for (uint32_t l = 0; l < kMaxLogitBatch; ++l) {
        BufferSlice lg = sub(b_logits_, l * VBYTES, VBYTES);
        ds_head_tiers_[l][0] = bind_set(p.lm_head_t12.desc_layout,    { ew_->head_t1_pay, ew_->head_t1_sc, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_rot_, lg });
        ds_head_tiers_[l][1] = bind_set(p.lm_head_t12.desc_layout,    { ew_->head_t2_pay, ew_->head_t2_sc, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_rot_, lg });
        ds_head_tiers_[l][2] = bind_set(p.lm_head_tiered.desc_layout, { ew_->head_t3_pay, ew_->head_t3_al, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_rot_, lg });
        ds_head_tiers_[l][3] = bind_set(p.lm_head_t12.desc_layout,    { ew_->head_t0_w, ew_->dummy_zero, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_norm_, lg });
        ds_argmax_[l] = bind_set(p.argmax_f32.desc_layout, { lg, sub(b_argmax_, l * 16u, 16u) });
    }
    ds_head_b4_[0] = bind_set(bp_.lm_head_b4.desc_layout, { ew_->head_t1_pay, ew_->head_t1_sc, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_rot_, b_logits_ });
    ds_head_b4_[1] = bind_set(bp_.lm_head_b4.desc_layout, { ew_->head_t2_pay, ew_->head_t2_sc, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_rot_, b_logits_ });
    ds_head_b4_[2] = bind_set(bp_.lm_head_b4.desc_layout, { ew_->head_t3_pay, ew_->head_t3_al, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_rot_, b_logits_ });
    ds_head_b4_[3] = bind_set(bp_.lm_head_b4.desc_layout, { ew_->head_t0_w, ew_->dummy_zero, ew_->vocab_lut_i8, ew_->head_inv_perm, b_h_norm_, b_logits_ });
    ds_sconv_rb_   = bind_set(bp_.sconv_rollback.desc_layout, {
        { sconv_snap_.buffer, 0, sconv_snap_.size, 0 },
        b_sconv_k_hist_, b_sconv_v_hist_, b_sconv_o_hist_, b_sconv_m_hist_, b_sconv_wt_hist_,
        { single_->sconv_buffer().buffer, 0, single_->sconv_buffer().size, 0 }
    });

    pass_sets_.resize(schedule_.size());
    for (const auto& st : schedule_) build_pass_sets(st);
}

void BatchRunner::shutdown() {
    if (!vk_ || vk_->device() == VK_NULL_HANDLE) return;
    destroy_pipelines();
    if (desc_pool_ != VK_NULL_HANDLE) { vkDestroyDescriptorPool(vk_->device(), desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
    vk_->destroy_buffer(sconv_snap_);
    vk_->destroy_buffer(batch_buf_);
    pass_sets_.clear();
}

void BatchRunner::snapshot_sconv() {
    VkCommandBuffer c = vk_->begin_one_shot();
    VkBufferCopy cp { 0, 0, sconv_snap_.size };
    vkCmdCopyBuffer(c, single_->sconv_buffer().buffer, sconv_snap_.buffer, 1, &cp);
    vk_->end_one_shot_timed_ms(c);
}

void BatchRunner::restore_sconv() {
    VkCommandBuffer c = vk_->begin_one_shot();
    VkBufferCopy cp { 0, 0, sconv_snap_.size };
    vkCmdCopyBuffer(c, sconv_snap_.buffer, single_->sconv_buffer().buffer, 1, &cp);
    vk_->end_one_shot_timed_ms(c);
}

void BatchRunner::restore_sconv_partial(uint32_t n_keep) {
    // Ultra-fast GPU partial sconv rollback (~0.05 ms vs ~50 ms CPU WC-read stall!).
    if (n_keep == 0u) { restore_sconv(); return; }
    if (n_keep >= last_batch_T_) return;
    const VkDeviceSize sk_sz = arch_.kv_dim * 3u * 4u, sh_sz = arch_.hidden * 3u * 4u;
    const uint32_t stride_f32 = static_cast<uint32_t>(align_up(sk_sz * 2u + sh_sz * 2u, ew_->offset_align) / 4u);
    VkCommandBuffer c = vk_->begin_one_shot();
    disp(c, bp_.sconv_rollback, ds_sconv_rb_,
         SconvRbPC { arch_.hidden, arch_.kv_dim, arch_.top_k, kMaxLogitBatch, n_keep, stride_f32 },
         div_ceil(arch_.hidden, 256u), arch_.eff_layers);
    vk_->end_one_shot_timed_ms(c);
}

uint32_t BatchRunner::argmax_id(uint32_t logit_idx) const {
    return *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(batch_buf_.mapped) + b_argmax_.offset + logit_idx * 16u);
}

float BatchRunner::argmax_val(uint32_t logit_idx) const {
    return *reinterpret_cast<const float*>(static_cast<const uint8_t*>(batch_buf_.mapped) + b_argmax_.offset + logit_idx * 16u + 4u);
}

const float* BatchRunner::logits_ptr(uint32_t logit_idx) const {
    return static_cast<const float*>(batch_buf_.mapped) + (b_logits_.offset / 4u) + logit_idx * arch_.unpadded_vocab;
}

const float* BatchRunner::tap_ptr(uint32_t tap_idx, uint32_t tok_slot) const {
    return static_cast<const float*>(batch_buf_.mapped) + (b_taps_[tap_idx].offset / 4u) + tok_slot * arch_.hidden;
}

void BatchRunner::build_pass_sets(const ForwardPassStep& st) {
    const auto& lw = ew_->layers[st.phys_layer];
    const auto& p = *pipes_;
    auto& ps = pass_sets_[st.eff_idx];
    const bool is_gated = st.is_core && (st.loop_pass >= 1u);
    const bool sep_kv = (!lw.is_local) || is_gated;

    BufferSlice kq = single_->kv_q_slice(st.eff_idx, true);
    BufferSlice ksc = single_->kv_sc_slice(st.eff_idx, true);
    BufferSlice vq = single_->kv_q_slice(st.eff_idx, false);
    BufferSlice vsc = single_->kv_sc_slice(st.eff_idx, false);

    const VkDeviceSize sc_pass = align_up((arch_.kv_dim * 2u + arch_.hidden * 2u) * 3u * 4u, ew_->offset_align);
    const VkDeviceSize sc_base = sc_pass * st.eff_idx;
    const VkDeviceSize sc_kv = arch_.kv_dim * 3u * 4u, sc_h = arch_.hidden * 3u * 4u;
    BufferSlice sc_k { single_->sconv_buffer().buffer, sc_base, sc_kv, 0 };
    BufferSlice sc_v { single_->sconv_buffer().buffer, sc_base + sc_kv, sc_kv, 0 };
    BufferSlice sc_pa { single_->sconv_buffer().buffer, sc_base + 2u * sc_kv, sc_h, 0 };
    BufferSlice sc_pm { single_->sconv_buffer().buffer, sc_base + 2u * sc_kv + sc_h, sc_h, 0 };

    if (lw.has_attn_res_q) {
        if (lw.attn_res_q_is_triple) {
            ps.ar_attn_mix[0]  = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[0], b_h_, lw.q_input_norm, b_h_ar_ });
            ps.ar_attn_mix[1]  = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[1], b_h_, lw.k_input_norm, b_h_ar_k_ });
            ps.ar_attn_mix[2]  = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[2], b_h_, lw.v_input_norm, b_h_ar_v_ });
            ps.ar_attn_norm[0] = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[0], b_h_, lw.q_input_norm, b_h_norm_ });
            ps.ar_attn_norm[1] = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[1], b_h_, lw.k_input_norm, b_h_norm_k_ });
            ps.ar_attn_norm[2] = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[2], b_h_, lw.v_input_norm, b_h_norm_v_ });
        } else {
            ps.ar_attn_mix[0]  = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[0], b_h_, lw.input_norm, b_h_ar_ });
            ps.ar_attn_norm[0] = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.attn_res_q[0], b_h_, lw.input_norm, b_h_norm_ });
        }
    } else {
        ps.norm_attn = bind_set(bp_.batch_rmsnorm.desc_layout, { b_h_, lw.input_norm, b_h_norm_ });
    }

    if (is_gated) {
        const BufferSlice tgts[4] = { b_h_ar_, lw.is_local ? b_h_ar_ : b_h_ar_k_, lw.is_local ? b_h_ar_ : b_h_ar_v_, b_h_ar_ };
        const BufferSlice lns[4] = {
            lw.is_local ? lw.input_norm : lw.q_input_norm,
            lw.is_local ? lw.input_norm : lw.k_input_norm,
            lw.is_local ? lw.input_norm : lw.v_input_norm,
            lw.post_attn_norm
        };
        const BufferSlice outs[4] = { b_h_norm_, b_h_norm_k_, b_h_norm_v_, b_h_norm_ };
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t s = (g < 3u) ? g : 0u;
            auto& mg = ps.msg_gates[g];
            mg.ar_prep    = bind_set(bp_.batch_msg_ops.desc_layout, { b_prev_msg_, lw.msg_input_q[g], tgts[g], b_msg_cur_[s], ew_->dummy_zero, b_msg_concat_[s] });
            mg.down       = bind_set(bp_.fp16_gemm.desc_layout,    { lw.msg_gates[g].down_proj, ew_->dummy_zero, b_msg_concat_[s], b_msg_mid_[s] });
            mg.forget     = bind_set(bp_.fp16_gemm.desc_layout,    { lw.msg_gates[g].forget_gate_proj, ew_->dummy_zero, b_msg_mid_[s], b_msg_fg_[s] });
            mg.msg        = bind_set(bp_.fp16_gemm.desc_layout,    { lw.msg_gates[g].message_gate_proj, ew_->dummy_zero, b_msg_mid_[s], b_msg_mg_[s] });
            mg.blend_norm = bind_set(bp_.batch_msg_ops.desc_layout, { tgts[g], b_msg_fg_[s], b_msg_mg_[s], b_msg_cur_[s], lns[g], outs[g] });
        }
    }

    const auto& kp = (lw.k_bits == 5) ? bp_.attn_q5_gemm : bp_.attn_q4_gemm;
    const auto& vp = (lw.v_bits == 5) ? bp_.attn_q5_gemm : bp_.attn_q4_gemm;
    ps.rot_attn_in = bind_set(p.hadamard_rot.desc_layout, { b_h_norm_, lw.sg_attn_in, lw.q_attn_in, b_h_rot_, ew_->dummy_zero });
    ps.f16_attn_in = bind_set(bp_.batch_f32_to_f16.desc_layout, { b_h_rot_, b_h_rot_f16_ });
    ps.f16_o_in    = bind_set(bp_.batch_f32_to_f16.desc_layout, { b_attn_rot_, b_attn_rot_f16_ });
    if (sep_kv) {
        ps.rot_k_in = bind_set(p.hadamard_rot.desc_layout, { b_h_norm_k_, lw.sg_attn_in, lw.q_attn_in, b_h_rot_k_, ew_->dummy_zero });
        ps.rot_v_in = bind_set(p.hadamard_rot.desc_layout, { b_h_norm_v_, lw.sg_attn_in, lw.q_attn_in, b_h_rot_v_, ew_->dummy_zero });
        ps.f16_k_in = bind_set(bp_.batch_f32_to_f16.desc_layout, { b_h_rot_k_, b_h_rot_k_f16_ });
        ps.f16_v_in = bind_set(bp_.batch_f32_to_f16.desc_layout, { b_h_rot_v_, b_h_rot_v_f16_ });
    }
    ps.q_proj     = bind_set(bp_.attn_q4_gemm.desc_layout, { lw.q_pay, lw.q_sc, b_h_rot_f16_, b_q_ });
    ps.k_proj     = bind_set(kp.desc_layout,               { lw.k_pay, lw.k_sc, sep_kv ? b_h_rot_k_f16_ : b_h_rot_f16_, b_k_ });
    ps.v_proj     = bind_set(vp.desc_layout,               { lw.v_pay, lw.v_sc, sep_kv ? b_h_rot_v_f16_ : b_h_rot_f16_, b_v_ });
    ps.og_proj    = bind_set(bp_.attn_q4_gemm.desc_layout, { lw.og_pay, lw.og_sc, b_h_rot_f16_, b_og_ });
    ps.rel_proj_w = bind_set(bp_.attn_q4_gemm.desc_layout, { lw.rel_pay, lw.rel_sc, b_h_rot_f16_, b_rel_ });
    ps.q_proj_b4  = bind_set(bp_.attn_q4_b4.desc_layout,   { lw.q_pay, lw.q_sc, b_h_rot_, b_q_ });
    ps.k_proj_b4  = bind_set(((lw.k_bits == 5) ? bp_.attn_q5_b4 : bp_.attn_q4_b4).desc_layout, { lw.k_pay, lw.k_sc, sep_kv ? b_h_rot_k_ : b_h_rot_, b_k_ });
    ps.v_proj_b4  = bind_set(((lw.v_bits == 5) ? bp_.attn_q5_b4 : bp_.attn_q4_b4).desc_layout, { lw.v_pay, lw.v_sc, sep_kv ? b_h_rot_v_ : b_h_rot_, b_v_ });
    ps.og_proj_b4 = bind_set(bp_.attn_q4_b4.desc_layout,   { lw.og_pay, lw.og_sc, b_h_rot_, b_og_ });
    ps.rel_proj_b4= bind_set(bp_.attn_q4_b4.desc_layout,   { lw.rel_pay, lw.rel_sc, b_h_rot_, b_rel_ });
    ps.sink       = bind_set(bp_.fp16_gemm.desc_layout,    { ew_->dummy_zero, lw.sink_proj, b_h_norm_, b_sink_ });
    if (!lw.is_local) {
        ps.k_sconv_wproj = bind_set(bp_.fp16_gemm.desc_layout, { ew_->dummy_zero, lw.k_sconv_wproj, b_h_norm_k_, b_k_dyn_w_ });
        ps.v_sconv_wproj = bind_set(bp_.fp16_gemm.desc_layout, { ew_->dummy_zero, lw.v_sconv_wproj, b_h_norm_v_, b_v_dyn_w_ });
    }
    if (lw.has_eora) {
        ps.eora_q = bind_set(bp_.batch_eora_add.desc_layout, { lw.q_eora_a, lw.q_eora_b, b_h_norm_, b_q_, b_eora_mid_ });
        ps.eora_o = bind_set(bp_.batch_eora_add.desc_layout, { lw.o_eora_a, lw.o_eora_b, b_attn_out_, b_o_out_, b_eora_mid_ });
    }
    ps.k_sconv_kv    = bind_set(bp_.batch_sconv_kv.desc_layout, { b_k_, lw.k_sconv_w, sc_k, lw.is_local ? ew_->dummy_zero : b_k_dyn_w_, kq, ksc });
    ps.v_sconv_kv    = bind_set(bp_.batch_sconv_kv.desc_layout, { b_v_, lw.v_sconv_w, sc_v, lw.is_local ? ew_->dummy_zero : b_v_dyn_w_, vq, vsc });
    ps.q_norm        = bind_set(p.head_norm_clip.desc_layout,   { b_q_, lw.q_norm_scale, b_q_ });
    ps.rel_norm      = bind_set(p.head_norm_clip.desc_layout,   { b_rel_, lw.rel_norm_scale, b_rel_ });
    ps.attn_swa      = bind_set(bp_.batch_attn_swa.desc_layout, { b_q_, kq, ksc, vq, vsc, b_sink_, lw.rel_proj_t, b_rel_, b_attn_out_ });
    ps.og_mul        = bind_set(p.vec_ops.desc_layout,          { b_attn_out_, b_og_, ew_->dummy_zero, ew_->dummy_zero, b_attn_out_ });
    ps.rot_o_in      = bind_set(p.hadamard_rot.desc_layout,     { b_attn_out_, lw.sg_o_in, lw.q_o_in, b_attn_rot_, ew_->dummy_zero });
    ps.o_proj        = bind_set(bp_.attn_q4_gemm.desc_layout,   { lw.o_pay, lw.o_sc, b_attn_rot_f16_, b_o_out_ });
    ps.o_proj_b4     = bind_set(bp_.attn_q4_b4.desc_layout,     { lw.o_pay, lw.o_sc, b_attn_rot_, b_o_out_ });
    ps.post_attn_res = bind_set(bp_.batch_sconv_res.desc_layout,{ b_o_out_, lw.post_attn_conv, sc_pa, b_h_, b_ar_blocks_ });
    ps.ar_mlp_mix    = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.mlp_input_q, b_h_, lw.post_attn_norm, b_h_ar_ });
    ps.ar_mlp_norm   = bind_set(bp_.batch_attn_res.desc_layout, { b_ar_blocks_, lw.mlp_input_q, b_h_, lw.post_attn_norm, b_h_norm_ });
    ps.rot_gu        = bind_set(p.hadamard_rot.desc_layout,     { b_h_norm_, lw.sg_gu, lw.q_gu, b_h_rot_, b_gu_xi8_ });
    ps.router_gemm   = bind_set(bp_.fp16_gemm.desc_layout,      { lw.router_w, ew_->dummy_zero, b_h_norm_, b_router_logits_ });
    ps.router_topk   = bind_set(bp_.batch_router_topk8.desc_layout, { lw.router_bias, b_router_logits_, b_top_idx_, b_top_wt_ });
    ps.moe_grp_gu    = bind_set(bp_.moe_group_build.desc_layout,{ lw.moe_meta, b_top_idx_, b_grp_hdr_gu_, b_pairs_gu_, b_ind_gu_ });
    ps.moe_gu        = bind_set(bp_.moe_vq_gemm_r[0].desc_layout, { lw.moe_gu_pay, lw.moe_gu_al, lw.moe_meta, b_grp_hdr_gu_, ew_->exp_lut_i8, b_gu_xi8_, b_moe_gu_, b_pairs_gu_ });
    ps.swiglu        = bind_set(p.moe_swiglu_softcap.desc_layout, { b_moe_gu_, b_moe_mid_ });
    ps.rot_dn        = bind_set(p.hadamard_rot.desc_layout,     { b_moe_mid_, lw.sg_dn, lw.q_dn, b_moe_mid_rot_, b_dn_xi8_ });
    ps.moe_grp_dn    = bind_set(bp_.moe_group_build.desc_layout,{ lw.moe_meta, b_top_idx_, b_grp_hdr_dn_, b_pairs_dn_, b_ind_dn_ });
    ps.moe_dn        = bind_set(bp_.moe_vq_gemm_r[0].desc_layout, { lw.moe_dn_pay, lw.moe_dn_al, lw.moe_meta, b_grp_hdr_dn_, ew_->exp_lut_i8, b_dn_xi8_, b_moe_dn_, b_pairs_dn_ });
    ps.moe_sum_res   = bind_set(bp_.batch_moe_sum_res.desc_layout, { b_moe_dn_, b_top_wt_, lw.post_mlp_conv, sc_pm, b_h_ });
}

void BatchRunner::record_msg_gates_qkv(VkCommandBuffer c, const ForwardPassStep& st, uint32_t T) {
    const auto& mgs = pass_sets_[st.eff_idx].msg_gates;
    const bool use_b4 = (T <= 4u);
    const uint32_t gy = div_ceil(T, 64u);
    for (uint32_t g = 0; g < 3u; ++g) disp(c, bp_.batch_msg_ops, mgs[g].ar_prep, BMsgOpsPC { arch_.hidden, arch_.rms_norm_eps, 0u }, 1, T);
    b_c2c(c);
    if (use_b4) {
        for (uint32_t g = 0; g < 3u; ++g) disp(c, bp_.fp16_b4, mgs[g].down, Fp16GemmPC { arch_.gate_rank, arch_.hidden * 2u, T, 0u, 0u }, div_ceil(arch_.gate_rank, 4u));
        b_c2c(c);
        for (uint32_t g = 0; g < 3u; ++g) {
            disp(c, bp_.fp16_b4, mgs[g].forget, Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 4u));
            disp(c, bp_.fp16_b4, mgs[g].msg,    Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 4u));
        }
    } else {
        for (uint32_t g = 0; g < 3u; ++g) disp(c, bp_.fp16_gemm, mgs[g].down, Fp16GemmPC { arch_.gate_rank, arch_.hidden * 2u, T, 0u, 0u }, div_ceil(arch_.gate_rank, 32u), gy);
        b_c2c(c);
        for (uint32_t g = 0; g < 3u; ++g) {
            disp(c, bp_.fp16_gemm, mgs[g].forget, Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 32u), gy);
            disp(c, bp_.fp16_gemm, mgs[g].msg,    Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 32u), gy);
        }
    }
    b_c2c(c);
    for (uint32_t g = 0; g < 3u; ++g) disp(c, bp_.batch_msg_ops, mgs[g].blend_norm, BMsgOpsPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1, T);
}

void BatchRunner::record_msg_gate(VkCommandBuffer c, const ForwardPassStep& st, uint32_t g, uint32_t T) {
    const auto& mg = pass_sets_[st.eff_idx].msg_gates[g];
    const bool use_b4 = (T <= 4u);
    const uint32_t gy = div_ceil(T, 64u);
    disp(c, bp_.batch_msg_ops, mg.ar_prep, BMsgOpsPC { arch_.hidden, arch_.rms_norm_eps, 0u }, 1, T);
    b_c2c(c);
    if (use_b4) {
        disp(c, bp_.fp16_b4, mg.down, Fp16GemmPC { arch_.gate_rank, arch_.hidden * 2u, T, 0u, 0u }, div_ceil(arch_.gate_rank, 4u));
        b_c2c(c);
        disp(c, bp_.fp16_b4, mg.forget, Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 4u));
        disp(c, bp_.fp16_b4, mg.msg,    Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 4u));
    } else {
        disp(c, bp_.fp16_gemm, mg.down, Fp16GemmPC { arch_.gate_rank, arch_.hidden * 2u, T, 0u, 0u }, div_ceil(arch_.gate_rank, 32u), gy);
        b_c2c(c);
        disp(c, bp_.fp16_gemm, mg.forget, Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 32u), gy);
        disp(c, bp_.fp16_gemm, mg.msg,    Fp16GemmPC { arch_.hidden, arch_.gate_rank, T, 0u, 3u }, div_ceil(arch_.hidden, 32u), gy);
    }
    b_c2c(c);
    disp(c, bp_.batch_msg_ops, mg.blend_norm, BMsgOpsPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1, T);
}

double BatchRunner::run_batch(const uint32_t* token_ids, uint32_t T, uint32_t start_pos, uint32_t num_logits) {
    if (T == 0 || T > max_batch_) throw std::runtime_error("BatchRunner::run_batch invalid T");
    if (num_logits > kMaxLogitBatch || num_logits > T) throw std::runtime_error("BatchRunner::run_batch invalid num_logits");
    last_batch_T_ = T;
    const bool save_sconv_hist = capture_taps_ && (num_logits > 1u) && (T <= kMaxLogitBatch);
    if (start_pos + T > arch_.max_seq_cap) throw std::runtime_error("BatchRunner position exceeds max_seq_cap");

    const auto& p = *pipes_;
    const VkDeviceSize H = arch_.hidden * 4u;
    const VkDeviceSize MB_STRIDE = static_cast<VkDeviceSize>(arch_.max_attn_res_blocks) * H;
    const uint32_t gy8 = div_ceil(T, 64u);
    const uint32_t end_len = start_pos + T;
    const float attn_scale = 1.0f / std::sqrt(float(arch_.head_dim));
    const float log_scale = (end_len > arch_.log_scaling_n_floor)
        ? (1.0f + arch_.log_scaling_alpha * std::log(float(end_len) / float(arch_.log_scaling_n_floor))) : 1.0f;

    double total_ms = 0.0;
    const bool do_bprof = (StageProfiler::env_enabled() && (T >= 256u)) ||
                          (std::getenv("NEUTRALINO_PROFILE_B4") != nullptr && T <= 4u && T >= 2u);
    static bool bprof_once = true;
    bool prof_this = do_bprof && bprof_once;
    if (prof_this) bprof_once = false;
    StageProfiler bp;
    if (prof_this) bp.init(*vk_, 1024);
    auto bmark = [&](VkCommandBuffer cmd, ProfCat cat) { if (prof_this) bp.mark(cmd, cat); };
    VkCommandBuffer c = vk_->begin_one_shot();
    if (prof_this) bp.begin(c);
    // 1. Embeddings (tier lookup per tok -> inverse Hadamard for non-raw tiers -> batch RMSNorm)
    bool any_raw = false;
    for (uint32_t t = 0; t < T; ++t) {
        disp(c, p.embed_tier_lookup, ds_embed_tok_[t], EmbedPC { token_ids[t], arch_.hidden }, 1);
        if (token_ids[t] < ew_->embed_tiers_host.size() && ew_->embed_tiers_host[token_ids[t]] == 3u) any_raw = true;
    }
    b_c2c(c);
    disp(c, p.hadamard_rot, ds_embed_rot_, HadamardPC { arch_.hidden, 9, 256, 1u, 0u }, 1, T);
    if (any_raw) {
        b_c2t(c);
        std::vector<VkBufferCopy> rcps;
        for (uint32_t t = 0; t < T; ++t) {
            if (token_ids[t] < ew_->embed_tiers_host.size() && ew_->embed_tiers_host[token_ids[t]] == 3u) {
                rcps.push_back({ b_h_rot_.offset + t * H, b_h_.offset + t * H, H });
            }
        }
        vkCmdCopyBuffer(c, b_h_rot_.buffer, b_h_.buffer, uint32_t(rcps.size()), rcps.data());
        b_t2c(c);
    } else {
        b_c2c(c);
    }
    disp(c, bp_.batch_rmsnorm, ds_embed_norm_, RmsNormPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1, T);
    b_c2c(c);
    bmark(c, PROF_MISC);

    uint32_t completed_blocks = 0u, pre_loop_nblk = 0u;
    for (const auto& st : schedule_) {
        const auto& lw = ew_->layers[st.phys_layer];
        const auto& ps = pass_sets_[st.eff_idx];
        const bool is_gated = st.is_core && (st.loop_pass >= 1u);
        const bool sep_kv = (!lw.is_local) || is_gated;

        if (st.eff_idx == arch_.core_start) {
            b_c2t(c);
            VkBufferCopy cp { b_h_.offset, b_pre_loop_h_.offset, T * H };
            vkCmdCopyBuffer(c, b_h_.buffer, b_pre_loop_h_.buffer, 1, &cp);
            b_t2c(c);
            pre_loop_nblk = completed_blocks;
        } else if (is_gated && st.phys_layer == arch_.core_start) {
            b_c2t(c);
            std::vector<VkBufferCopy> cps1, cps2;
            cps1.reserve(T * 2u);
            cps2.reserve(T);
            for (uint32_t t = 0; t < T; ++t) {
                cps1.push_back({ b_ar_blocks_.offset + t * MB_STRIDE + VkDeviceSize(pre_loop_nblk + 1u) * H, b_prev_msg_.offset + t * 2u * H, H });
                cps1.push_back({ b_h_.offset + t * H, b_prev_msg_.offset + t * 2u * H + H, H });
                cps2.push_back({ b_pre_loop_h_.offset + t * H, b_h_.offset + t * H, H });
            }
            vkCmdCopyBuffer(c, b_h_.buffer, b_h_.buffer, uint32_t(cps1.size()), cps1.data());
            mem_barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyBuffer(c, b_pre_loop_h_.buffer, b_h_.buffer, uint32_t(cps2.size()), cps2.data());
            b_t2c(c);
            completed_blocks = pre_loop_nblk;
        }

        const uint32_t n_blk_attn = completed_blocks + 1u;
        // Wait for sconv/ar/norm/msg_ops — also check batch_msg_ops!
        if (is_gated) {
            if (lw.has_attn_res_q) {
                const uint32_t nq = lw.attn_res_q_is_triple ? 3u : 1u;
                for (uint32_t i = 0; i < nq; ++i)
                    disp(c, bp_.batch_attn_res, ps.ar_attn_mix[i], BAttnResPC { n_blk_attn, arch_.hidden, arch_.rms_norm_eps, arch_.max_attn_res_blocks, 1u, 0u }, 1, T);
                b_c2c(c);
            }
            record_msg_gates_qkv(c, st, T);
        } else if (lw.has_attn_res_q) {
            const uint32_t nq = lw.attn_res_q_is_triple ? 3u : 1u;
            for (uint32_t i = 0; i < nq; ++i)
                disp(c, bp_.batch_attn_res, ps.ar_attn_norm[i], BAttnResPC { n_blk_attn, arch_.hidden, arch_.rms_norm_eps, arch_.max_attn_res_blocks, 1u, 1u }, 1, T);
        } else {
            disp(c, bp_.batch_rmsnorm, ps.norm_attn, RmsNormPC { arch_.hidden, arch_.rms_norm_eps, 1u }, 1, T);
        }
        b_c2c(c);

        disp(c, p.hadamard_rot, ps.rot_attn_in, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1, T);
        if (sep_kv) {
            disp(c, p.hadamard_rot, ps.rot_k_in, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1, T);
            disp(c, p.hadamard_rot, ps.rot_v_in, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1, T);
        }
        b_c2c(c);
        const bool use_b4 = (T <= 4u);
        if (!use_b4) {
            const uint32_t hn4 = (T * arch_.hidden) >> 2u;
            disp(c, bp_.batch_f32_to_f16, ps.f16_attn_in, hn4, div_ceil(hn4, 256u));
            if (sep_kv) {
                disp(c, bp_.batch_f32_to_f16, ps.f16_k_in, hn4, div_ceil(hn4, 256u));
                disp(c, bp_.batch_f32_to_f16, ps.f16_v_in, hn4, div_ceil(hn4, 256u));
            }
            b_c2c(c);
        }

        const bool use_small_q = (T <= 96u) || !vk_->use_wmma_16x16();
        const uint32_t qbm = use_small_q ? 64u : 128u;
        const uint32_t qgy = div_ceil(T, use_small_q ? 64u : 256u);
        const uint32_t kvg = (lw.k_bits == 5) ? 64u : 128u;
        if (use_b4) {
            const auto& kb4 = (lw.k_bits == 5) ? bp_.attn_q5_b4 : bp_.attn_q4_b4;
            const auto& vb4 = (lw.v_bits == 5) ? bp_.attn_q5_b4 : bp_.attn_q4_b4;
            disp(c, bp_.attn_q4_b4, ps.q_proj_b4,   GemmQPC { arch_.q_dim, arch_.hidden, T, 128 }, div_ceil(arch_.q_dim, 32));
            disp(c, kb4,            ps.k_proj_b4,   GemmQPC { arch_.kv_dim, arch_.hidden, T, kvg }, div_ceil(arch_.kv_dim, 32));
            disp(c, vb4,            ps.v_proj_b4,   GemmQPC { arch_.kv_dim, arch_.hidden, T, kvg }, div_ceil(arch_.kv_dim, 32));
            disp(c, bp_.attn_q4_b4, ps.og_proj_b4,  GemmQPC { arch_.q_dim, arch_.hidden, T, 128 }, div_ceil(arch_.q_dim, 32));
            disp(c, bp_.attn_q4_b4, ps.rel_proj_b4, GemmQPC { arch_.rel_dim, arch_.hidden, T, 128 }, div_ceil(arch_.rel_dim, 32));
        } else {
            const auto& q4p = use_small_q ? bp_.attn_q4_gemm_s : bp_.attn_q4_gemm;
            const auto& q5p = use_small_q ? bp_.attn_q5_gemm_s : bp_.attn_q5_gemm;
            const auto& kp = (lw.k_bits == 5) ? q5p : q4p;
            const auto& vp = (lw.v_bits == 5) ? q5p : q4p;
            disp(c, q4p, ps.q_proj,     GemmQPC { arch_.q_dim, arch_.hidden, T, 128 }, div_ceil(arch_.q_dim, qbm), qgy);
            disp(c, kp,  ps.k_proj,     GemmQPC { arch_.kv_dim, arch_.hidden, T, kvg }, div_ceil(arch_.kv_dim, qbm), qgy);
            disp(c, vp,  ps.v_proj,     GemmQPC { arch_.kv_dim, arch_.hidden, T, kvg }, div_ceil(arch_.kv_dim, qbm), qgy);
            disp(c, q4p, ps.og_proj,    GemmQPC { arch_.q_dim, arch_.hidden, T, 128 }, div_ceil(arch_.q_dim, qbm), qgy);
            disp(c, q4p, ps.rel_proj_w, GemmQPC { arch_.rel_dim, arch_.hidden, T, 128 }, div_ceil(arch_.rel_dim, qbm), qgy);
        }
        if (use_b4) {
            disp(c, bp_.fp16_b4, ps.sink, Fp16GemmPC { arch_.num_q_heads, arch_.hidden, T, 1u, 0u }, div_ceil(arch_.num_q_heads, 4));
            if (!lw.is_local) {
                const uint32_t dw = arch_.num_kv_heads * arch_.sconv_k;
                disp(c, bp_.fp16_b4, ps.k_sconv_wproj, Fp16GemmPC { dw, arch_.hidden, T, 1u, 0u }, div_ceil(dw, 4));
                disp(c, bp_.fp16_b4, ps.v_sconv_wproj, Fp16GemmPC { dw, arch_.hidden, T, 1u, 0u }, div_ceil(dw, 4));
            }
        } else {
            disp(c, bp_.fp16_gemm, ps.sink, Fp16GemmPC { arch_.num_q_heads, arch_.hidden, T, 1u, 0u }, div_ceil(arch_.num_q_heads, 32), gy8);
            if (!lw.is_local) {
                const uint32_t dw = arch_.num_kv_heads * arch_.sconv_k;
                disp(c, bp_.fp16_gemm, ps.k_sconv_wproj, Fp16GemmPC { dw, arch_.hidden, T, 1u, 0u }, div_ceil(dw, 32), gy8);
                disp(c, bp_.fp16_gemm, ps.v_sconv_wproj, Fp16GemmPC { dw, arch_.hidden, T, 1u, 0u }, div_ceil(dw, 32), gy8);
            }
        }
        if (lw.has_eora) disp(c, bp_.batch_eora_add, ps.eora_q, EoraPC { arch_.q_dim, arch_.hidden, arch_.eora_rank, use_b4 ? (T << 1u) : 0u }, div_ceil(arch_.eora_rank, 4), use_b4 ? 1u : T);
        b_c2c(c);
        if (lw.has_eora) {
            disp(c, bp_.batch_eora_add, ps.eora_q, EoraPC { arch_.q_dim, arch_.hidden, arch_.eora_rank, use_b4 ? (1u | (T << 1u)) : 1u }, div_ceil(arch_.q_dim, 32), use_b4 ? 1u : T);
            b_c2c(c);
        }
        bmark(c, PROF_ATTN_PROJ);

        const uint32_t dyn = lw.is_local ? 0u : 1u;
        const uint32_t rcap = single_->kv_ring_cap(st.eff_idx);
        const float q_extra = lw.is_local ? 1.0f : log_scale;
        if (save_sconv_hist) {
            const VkDeviceSize KV = arch_.kv_dim * 4u;
            b_c2t(c);
            VkBufferCopy ck { b_k_.offset, b_sconv_k_hist_.offset + static_cast<VkDeviceSize>(st.eff_idx) * kMaxLogitBatch * KV, static_cast<VkDeviceSize>(T) * KV };
            VkBufferCopy cv { b_v_.offset, b_sconv_v_hist_.offset + static_cast<VkDeviceSize>(st.eff_idx) * kMaxLogitBatch * KV, static_cast<VkDeviceSize>(T) * KV };
            vkCmdCopyBuffer(c, b_k_.buffer, b_sconv_k_hist_.buffer, 1, &ck);
            vkCmdCopyBuffer(c, b_v_.buffer, b_sconv_v_hist_.buffer, 1, &cv);
            b_t2c(c);
        }
        disp(c, bp_.batch_sconv_kv, ps.k_sconv_kv, BSconvKvPC { arch_.kv_dim, dyn, arch_.head_dim, 2u, arch_.rms_norm_eps, arch_.qk_l2_clip, start_pos, T, rcap, 0u }, arch_.num_kv_heads, T);
        disp(c, bp_.batch_sconv_kv, ps.v_sconv_kv, BSconvKvPC { arch_.kv_dim, dyn, arch_.head_dim, 0u, arch_.rms_norm_eps, 0.0f, start_pos, T, rcap, 0u }, arch_.num_kv_heads, T);
        disp(c, p.head_norm_clip, ps.q_norm, HeadNormPC { arch_.num_q_heads, arch_.head_dim, arch_.rms_norm_eps, 1u, arch_.qk_l2_clip, q_extra }, arch_.num_q_heads, T);
        disp(c, p.head_norm_clip, ps.rel_norm, HeadNormPC { arch_.num_q_heads, arch_.d_rel, arch_.rms_norm_eps, 1u, arch_.rel_l2_clip, q_extra }, arch_.num_q_heads, T);
        b_c2c(c);
        disp(c, bp_.batch_sconv_kv, ps.k_sconv_kv, BSconvKvPC { arch_.kv_dim, dyn, arch_.head_dim, 2u, arch_.rms_norm_eps, arch_.qk_l2_clip, start_pos, T, rcap, 1u }, arch_.num_kv_heads);
        disp(c, bp_.batch_sconv_kv, ps.v_sconv_kv, BSconvKvPC { arch_.kv_dim, dyn, arch_.head_dim, 0u, arch_.rms_norm_eps, 0.0f, start_pos, T, rcap, 1u }, arch_.num_kv_heads);

        disp(c, bp_.batch_attn_swa, ps.attn_swa, BAttnSwaPC { start_pos, lw.is_local ? 1u : 0u, arch_.sliding_window, arch_.num_q_heads, arch_.num_kv_heads, arch_.head_dim, arch_.d_rel, arch_.rel_extent, attn_scale, T, rcap }, arch_.num_kv_heads, div_ceil(T, 16u));
        b_c2c(c);
        bmark(c, PROF_ATTN_CORE);
        disp(c, p.vec_ops, ps.og_mul, VecOpsPC { T * arch_.q_dim, 1u, 0.0f, 0.0f }, div_ceil(T * arch_.q_dim, 256));
        b_c2c(c);
        disp(c, p.hadamard_rot, ps.rot_o_in, HadamardPC { arch_.q_dim, 3, 1024, 0u, 0u }, 1, T);
        b_c2c(c);
        if (use_b4) {
            disp(c, bp_.attn_q4_b4, ps.o_proj_b4, GemmQPC { arch_.hidden, arch_.q_dim, T, 128 }, div_ceil(arch_.hidden, 32));
        } else {
            const uint32_t qn4 = (T * arch_.q_dim) >> 2u;
            disp(c, bp_.batch_f32_to_f16, ps.f16_o_in, qn4, div_ceil(qn4, 256u));
            b_c2c(c);
            const auto& q4o = use_small_q ? bp_.attn_q4_gemm_s : bp_.attn_q4_gemm;
            disp(c, q4o, ps.o_proj, GemmQPC { arch_.hidden, arch_.q_dim, T, 128 }, div_ceil(arch_.hidden, qbm), qgy);
        }
        if (lw.has_eora) disp(c, bp_.batch_eora_add, ps.eora_o, EoraPC { arch_.hidden, arch_.q_dim, arch_.eora_rank, use_b4 ? (T << 1u) : 0u }, div_ceil(arch_.eora_rank, 4), use_b4 ? 1u : T);
        b_c2c(c);
        if (lw.has_eora) {
            disp(c, bp_.batch_eora_add, ps.eora_o, EoraPC { arch_.hidden, arch_.q_dim, arch_.eora_rank, use_b4 ? (1u | (T << 1u)) : 1u }, div_ceil(arch_.hidden, 32), use_b4 ? 1u : T);
            b_c2c(c);
        }
        if (save_sconv_hist) {
            b_c2t(c);
            VkBufferCopy co { b_o_out_.offset, b_sconv_o_hist_.offset + static_cast<VkDeviceSize>(st.eff_idx) * kMaxLogitBatch * H, static_cast<VkDeviceSize>(T) * H };
            vkCmdCopyBuffer(c, b_o_out_.buffer, b_sconv_o_hist_.buffer, 1, &co);
            b_t2c(c);
        }
        disp(c, bp_.batch_sconv_res, ps.post_attn_res, BSconvResPC { arch_.hidden, T, st.is_block_end ? 1u : 0u, completed_blocks, arch_.max_attn_res_blocks, 0u }, div_ceil(arch_.hidden, 256), div_ceil(T, 8u));
        b_c2c(c);
        disp(c, bp_.batch_sconv_res, ps.post_attn_res, BSconvResPC { arch_.hidden, T, st.is_block_end ? 1u : 0u, completed_blocks, arch_.max_attn_res_blocks, 1u }, div_ceil(arch_.hidden, 256));
        b_c2c(c);
        bmark(c, PROF_EORA);
        if (st.is_block_end) ++completed_blocks;

        const uint32_t n_blk_mlp = completed_blocks + 1u;
        if (is_gated) {
            disp(c, bp_.batch_attn_res, ps.ar_mlp_mix, BAttnResPC { n_blk_mlp, arch_.hidden, arch_.rms_norm_eps, arch_.max_attn_res_blocks, 1u, 0u }, 1, T);
            b_c2c(c);
            record_msg_gate(c, st, 3, T);
        } else {
            disp(c, bp_.batch_attn_res, ps.ar_mlp_norm, BAttnResPC { n_blk_mlp, arch_.hidden, arch_.rms_norm_eps, arch_.max_attn_res_blocks, 1u, 1u }, 1, T);
        }
        b_c2c(c);
        bmark(c, PROF_MSG_GATE);

        disp(c, p.hadamard_rot, ps.rot_gu, HadamardPC { arch_.hidden, 9, 256, 0u, 1u }, 1, T);
        if (use_b4) {
            disp(c, bp_.fp16_b4, ps.router_gemm, Fp16GemmPC { arch_.n_experts, arch_.hidden, T, 0u, 0u }, div_ceil(arch_.n_experts, 4));
        } else {
            disp(c, bp_.fp16_gemm, ps.router_gemm, Fp16GemmPC { arch_.n_experts, arch_.hidden, T, 0u, 0u }, div_ceil(arch_.n_experts, 32), gy8);
        }
        b_c2c(c);
        disp(c, bp_.batch_router_topk8, ps.router_topk, BRouterTopkPC { arch_.n_experts, arch_.top_k, arch_.route_scale }, 1, T);
        b_c2c(c);
        const uint32_t moe_gx = use_b4 ? div_ceil(arch_.hidden, 256) : div_ceil(arch_.hidden, 128);
        disp(c, bp_.moe_group_build, ps.moe_grp_gu, MoeGrpPC { T, arch_.top_k, 0u, moe_gx }, 1);
        b_c2i(c);
        b_c2c(c);
        bmark(c, PROF_ROUTER);
        MoeBatchPC pgu { arch_.hidden, arch_.hidden, 0, 0, arch_.hidden };
        const auto* moe_pipes = use_b4 ? bp_.moe_vq_b4_r : bp_.moe_vq_gemm_r;
        for (int r = 0; r < 5; ++r) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipes[r].pipeline);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipes[r].layout, 0, 1, &ps.moe_gu, 0, nullptr);
            vkCmdPushConstants(c, moe_pipes[r].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pgu), &pgu);
            vkCmdDispatchIndirect(c, b_ind_gu_.buffer, b_ind_gu_.offset + r * 12u);
        }
        b_c2c(c);
        bmark(c, PROF_MOE_GU);
        disp(c, p.moe_swiglu_softcap, ps.swiglu, SwigluPC { arch_.inter_size, arch_.mlp_gate_softcap, arch_.mlp_up_softcap }, div_ceil(arch_.inter_size, 256), T * arch_.top_k);
        b_c2c(c);
        disp(c, p.hadamard_rot, ps.rot_dn, HadamardPC { arch_.inter_size, 9, 128, 0u, 1u }, 1, T * arch_.top_k);
        disp(c, bp_.moe_group_build, ps.moe_grp_dn, MoeGrpPC { T, arch_.top_k, 1u, moe_gx }, 1);
        b_c2i(c);
        b_c2c(c);
        bmark(c, PROF_HADAMARD);
        MoeBatchPC pdn { arch_.hidden, arch_.inter_size, 1, 1, arch_.hidden };
        for (int r = 0; r < 5; ++r) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipes[r].pipeline);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, moe_pipes[r].layout, 0, 1, &ps.moe_dn, 0, nullptr);
            vkCmdPushConstants(c, moe_pipes[r].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pdn), &pdn);
            vkCmdDispatchIndirect(c, b_ind_dn_.buffer, b_ind_dn_.offset + r * 12u);
        }
        b_c2c(c);
        bmark(c, PROF_MOE_DN);
        disp(c, bp_.batch_moe_sum_res, ps.moe_sum_res, BMoeSumPC { arch_.hidden, arch_.top_k, T, 0u }, div_ceil(arch_.hidden, 256), div_ceil(T, 8u));
        b_c2c(c);
        disp(c, bp_.batch_moe_sum_res, ps.moe_sum_res, BMoeSumPC { arch_.hidden, arch_.top_k, T, 1u }, div_ceil(arch_.hidden, 256));
        if (save_sconv_hist) {
            const VkDeviceSize K = arch_.top_k;
            b_c2t(c);
            VkBufferCopy cm { b_moe_dn_.offset, b_sconv_m_hist_.offset + static_cast<VkDeviceSize>(st.eff_idx) * kMaxLogitBatch * K * H, static_cast<VkDeviceSize>(T) * K * H };
            VkBufferCopy cw { b_top_wt_.offset, b_sconv_wt_hist_.offset + static_cast<VkDeviceSize>(st.eff_idx) * kMaxLogitBatch * K * 4u, static_cast<VkDeviceSize>(T) * K * 4u };
            vkCmdCopyBuffer(c, b_moe_dn_.buffer, b_sconv_m_hist_.buffer, 1, &cm);
            vkCmdCopyBuffer(c, b_top_wt_.buffer, b_sconv_wt_hist_.buffer, 1, &cw);
            b_t2c(c);
        }
        b_c2c(c);
        bmark(c, PROF_MISC);
        if (capture_taps_ && (st.eff_idx == 17u || st.eff_idx == 29u || st.eff_idx == 41u)) {
            const uint32_t ti = (st.eff_idx == 17u) ? 0u : ((st.eff_idx == 29u) ? 1u : 2u);
            const uint32_t keep = std::min<uint32_t>(T, kTapCap);
            const uint32_t src_t0 = T - keep;
            b_c2t(c);
            VkBufferCopy cp { b_h_.offset + static_cast<VkDeviceSize>(src_t0) * H, b_taps_[ti].offset, static_cast<VkDeviceSize>(keep) * H };
            vkCmdCopyBuffer(c, b_h_.buffer, b_taps_[ti].buffer, 1, &cp);
            b_t2c(c);
        }
        // Submit every 8 passes only for large T>4 batches; T<=4 fits cleanly in 1 submit!
        if (T > 4u && ((st.eff_idx + 1u) % 8u) == 0u && (st.eff_idx + 1u) < schedule_.size()) {
            total_ms += vk_->end_one_shot_timed_ms(c);
            if (prof_this) { bp.dump(); bp.destroy(); prof_this = false; }
            c = vk_->begin_one_shot();
        }
    }

    if (num_logits > 0) {
        const uint32_t final_nblk = std::min(completed_blocks + 1u, arch_.max_attn_res_blocks);
        const uint32_t off_t2 = arch_.head_n4, off_t3 = off_t2 + arch_.head_n3, off_t0 = off_t3 + arch_.head_nt;
        if (capture_taps_) {
            // Capture raw final_ar (pre-final_norm) via b_h_ar_ (full B*H) then copy last min(T, kTapCap) into b_taps_[3]
            disp(c, bp_.batch_attn_res, ds_final_ar_raw_, BAttnResPC { final_nblk, arch_.hidden, arch_.rms_norm_eps, arch_.max_attn_res_blocks, 1u, 0u }, 1, T);
            const uint32_t keep = std::min<uint32_t>(T, kTapCap);
            b_c2t(c);
            VkBufferCopy cp { b_h_ar_.offset + static_cast<VkDeviceSize>(T - keep) * H, b_taps_[3].offset, static_cast<VkDeviceSize>(keep) * H };
            vkCmdCopyBuffer(c, b_h_ar_.buffer, b_taps_[3].buffer, 1, &cp);
            b_t2c(c);
        }
        // Final AttnRes + norm + Hadamard only for the last `num_logits` tokens via per-slot copy into b_h_norm_/b_h_rot_
        disp(c, bp_.batch_attn_res, ds_final_ar_, BAttnResPC { final_nblk, arch_.hidden, arch_.rms_norm_eps, arch_.max_attn_res_blocks, 1u, 1u }, 1, T);
        b_c2c(c);
        disp(c, p.hadamard_rot, ds_head_rot_, HadamardPC { arch_.hidden, 9, 256, 0u, 0u }, 1, T);
        b_c2c(c);
        // Copy requested token slices into slot 0..num_logits-1 if T > num_logits, then run LM head
        for (uint32_t l = 0; l < num_logits; ++l) {
            const uint32_t src_t = T - num_logits + l;
            BufferSlice hr_l = sub(b_h_rot_, src_t * H, H);
            BufferSlice hn_l = sub(b_h_norm_, src_t * H, H);
            // Update descriptor set binding 4 cleanly using vkCmdCopyBuffer into dedicated head input?
            // Simpler: run lm_head directly on slot 0 after copying into [0] when num_logits==1,
            // or for num_logits<=4 we copy into a temp! (Done below via b_c2t/b_t2c only when needed.)
            (void)hr_l; (void)hn_l;
            if (l > 0 || src_t > 0) {
                b_c2t(c);
                VkBufferCopy cr { b_h_rot_.offset + src_t * H, b_h_rot_.offset + l * H, H };
                VkBufferCopy cn { b_h_norm_.offset + src_t * H, b_h_norm_.offset + l * H, H };
                if (src_t != l) {
                    vkCmdCopyBuffer(c, b_h_rot_.buffer, b_h_rot_.buffer, 1, &cr);
                    vkCmdCopyBuffer(c, b_h_norm_.buffer, b_h_norm_.buffer, 1, &cn);
                }
                b_t2c(c);
            }
        }
        // Single-read B<=4 LM head when num_logits > 1 (reads head weights ONCE across all tokens -> ~3x faster!)
        if (num_logits > 1u && num_logits <= kMaxLogitBatch) {
            disp(c, bp_.lm_head_b4, ds_head_b4_[0], LmHeadB4PC { arch_.head_n4, arch_.hidden, 1u, 0u,     num_logits, arch_.unpadded_vocab, arch_.final_logit_softcap }, div_ceil(arch_.head_n4, 256));
            disp(c, bp_.lm_head_b4, ds_head_b4_[1], LmHeadB4PC { arch_.head_n3, arch_.hidden, 2u, off_t2, num_logits, arch_.unpadded_vocab, arch_.final_logit_softcap }, div_ceil(arch_.head_n3, 256));
            disp(c, bp_.lm_head_b4, ds_head_b4_[2], LmHeadB4PC { arch_.head_nt, arch_.hidden, 3u, off_t3, num_logits, arch_.unpadded_vocab, arch_.final_logit_softcap }, div_ceil(arch_.head_nt, 256));
            disp(c, bp_.lm_head_b4, ds_head_b4_[3], LmHeadB4PC { arch_.head_n0, arch_.hidden, 0u, off_t0, num_logits, arch_.unpadded_vocab, arch_.final_logit_softcap }, div_ceil(arch_.head_n0, 256));
            b_c2c(c);
            for (uint32_t l = 0; l < num_logits; ++l) {
                disp(c, p.argmax_f32, ds_argmax_[l], ArgmaxPC { arch_.unpadded_vocab }, 1);
            }
        } else {
            disp(c, p.lm_head_t12,    ds_head_tiers_[0][0], LmHeadPC { arch_.head_n4, arch_.hidden, 1, 0, arch_.final_logit_softcap }, div_ceil(arch_.head_n4, 256));
            disp(c, p.lm_head_t12,    ds_head_tiers_[0][1], LmHeadPC { arch_.head_n3, arch_.hidden, 2, off_t2, arch_.final_logit_softcap }, div_ceil(arch_.head_n3, 256));
            disp(c, p.lm_head_tiered, ds_head_tiers_[0][2], LmHeadPC { arch_.head_nt, arch_.hidden, 3, off_t3, arch_.final_logit_softcap }, div_ceil(arch_.head_nt, 256));
            disp(c, p.lm_head_t12,    ds_head_tiers_[0][3], LmHeadPC { arch_.head_n0, arch_.hidden, 0, off_t0, arch_.final_logit_softcap }, div_ceil(arch_.head_n0, 256));
            b_c2c(c);
            disp(c, p.argmax_f32, ds_argmax_[0], ArgmaxPC { arch_.unpadded_vocab }, 1);
        }
    }

    double fin = total_ms + vk_->end_one_shot_timed_ms(c);
    if (prof_this) { bp.dump(); bp.destroy(); prof_this = false; }
    return fin;
}

} // namespace neutralino
