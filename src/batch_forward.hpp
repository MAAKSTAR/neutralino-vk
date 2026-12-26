#pragma once

#include "engine_forward.hpp"
#include "engine_pipelines.hpp"
#include "engine_types.hpp"

#include <cstdint>
#include <vector>

namespace neutralino {

struct BatchPipelines {
    VkComputePipelineHandle attn_q4_gemm;
    VkComputePipelineHandle attn_q4_gemm_s;
    VkComputePipelineHandle attn_q5_gemm;
    VkComputePipelineHandle attn_q5_gemm_s;
    VkComputePipelineHandle attn_q4_b4;
    VkComputePipelineHandle attn_q5_b4;
    VkComputePipelineHandle fp16_gemm;
    VkComputePipelineHandle fp16_b4;
    VkComputePipelineHandle lm_head_b4;
    VkComputePipelineHandle sconv_rollback;
    VkComputePipelineHandle batch_f32_to_f16;
    VkComputePipelineHandle moe_group_build;
    VkComputePipelineHandle moe_vq_gemm_r[5];
    VkComputePipelineHandle moe_vq_b4_r[5];
    VkComputePipelineHandle batch_sconv_kv;
    VkComputePipelineHandle batch_sconv_res;
    VkComputePipelineHandle batch_moe_sum_res;
    VkComputePipelineHandle batch_rmsnorm;
    VkComputePipelineHandle batch_router_topk8;
    VkComputePipelineHandle batch_attn_res;
    VkComputePipelineHandle batch_msg_ops;
    VkComputePipelineHandle batch_attn_swa;
    VkComputePipelineHandle batch_eora_add;
};

struct BatchMsgSets {
    VkDescriptorSet ar_prep = VK_NULL_HANDLE;
    VkDescriptorSet down = VK_NULL_HANDLE;
    VkDescriptorSet forget = VK_NULL_HANDLE;
    VkDescriptorSet msg = VK_NULL_HANDLE;
    VkDescriptorSet blend_norm = VK_NULL_HANDLE;
};

struct BatchPassSets {
    VkDescriptorSet ar_attn_mix[3] {};
    VkDescriptorSet ar_attn_norm[3] {};
    VkDescriptorSet norm_attn = VK_NULL_HANDLE;
    VkDescriptorSet rot_attn_in = VK_NULL_HANDLE;
    VkDescriptorSet rot_k_in = VK_NULL_HANDLE;
    VkDescriptorSet rot_v_in = VK_NULL_HANDLE;
    VkDescriptorSet f16_attn_in = VK_NULL_HANDLE;
    VkDescriptorSet f16_k_in = VK_NULL_HANDLE;
    VkDescriptorSet f16_v_in = VK_NULL_HANDLE;
    VkDescriptorSet f16_o_in = VK_NULL_HANDLE;
    VkDescriptorSet q_proj = VK_NULL_HANDLE;
    VkDescriptorSet k_proj = VK_NULL_HANDLE;
    VkDescriptorSet v_proj = VK_NULL_HANDLE;
    VkDescriptorSet og_proj = VK_NULL_HANDLE;
    VkDescriptorSet rel_proj_w = VK_NULL_HANDLE;
    VkDescriptorSet q_proj_b4 = VK_NULL_HANDLE;
    VkDescriptorSet k_proj_b4 = VK_NULL_HANDLE;
    VkDescriptorSet v_proj_b4 = VK_NULL_HANDLE;
    VkDescriptorSet og_proj_b4 = VK_NULL_HANDLE;
    VkDescriptorSet rel_proj_b4 = VK_NULL_HANDLE;
    VkDescriptorSet eora_q = VK_NULL_HANDLE;
    VkDescriptorSet k_sconv_wproj = VK_NULL_HANDLE;
    VkDescriptorSet v_sconv_wproj = VK_NULL_HANDLE;
    VkDescriptorSet k_sconv_kv = VK_NULL_HANDLE;
    VkDescriptorSet v_sconv_kv = VK_NULL_HANDLE;
    VkDescriptorSet q_norm = VK_NULL_HANDLE;
    VkDescriptorSet rel_norm = VK_NULL_HANDLE;
    VkDescriptorSet sink = VK_NULL_HANDLE;
    VkDescriptorSet attn_swa = VK_NULL_HANDLE;
    VkDescriptorSet og_mul = VK_NULL_HANDLE;
    VkDescriptorSet rot_o_in = VK_NULL_HANDLE;
    VkDescriptorSet o_proj = VK_NULL_HANDLE;
    VkDescriptorSet o_proj_b4 = VK_NULL_HANDLE;
    VkDescriptorSet eora_o = VK_NULL_HANDLE;
    VkDescriptorSet post_attn_res = VK_NULL_HANDLE;
    VkDescriptorSet ar_mlp_mix = VK_NULL_HANDLE;
    VkDescriptorSet ar_mlp_norm = VK_NULL_HANDLE;
    VkDescriptorSet rot_gu = VK_NULL_HANDLE;
    VkDescriptorSet router_gemm = VK_NULL_HANDLE;
    VkDescriptorSet router_topk = VK_NULL_HANDLE;
    VkDescriptorSet moe_grp_gu = VK_NULL_HANDLE;
    VkDescriptorSet moe_gu = VK_NULL_HANDLE;
    VkDescriptorSet swiglu = VK_NULL_HANDLE;
    VkDescriptorSet rot_dn = VK_NULL_HANDLE;
    VkDescriptorSet moe_grp_dn = VK_NULL_HANDLE;
    VkDescriptorSet moe_dn = VK_NULL_HANDLE;
    VkDescriptorSet moe_sum_res = VK_NULL_HANDLE;
    BatchMsgSets msg_gates[4] {};
};

/**
 * Chunked batched forward runner (1 <= T <= max_batch, default 64).
 * Shares KV cache & sconv ring buffers with ForwardRunner so batched prefill
 * and prompt-lookup verification transition seamlessly to B=1 decode!
 */
class BatchRunner {
public:
    static constexpr uint32_t kDefaultMaxBatch = 512;
    static constexpr uint32_t kMaxLogitBatch = 4;
    static constexpr uint32_t kTapCap = 128;

    BatchRunner() = default;
    ~BatchRunner();

    BatchRunner(const BatchRunner&) = delete;
    BatchRunner& operator=(const BatchRunner&) = delete;

    void init(VkContext& vk, const Inkling2Arch& arch, const EngineWeights& weights,
              const EnginePipelines& pipes, ForwardRunner& single_runner,
              const std::string& spv_dir, uint32_t max_batch = kDefaultMaxBatch);
    void shutdown();

    // Runs T tokens starting at `start_pos`.
    // Computes logits/argmax for the last `num_logits` tokens (0..kMaxLogitBatch).
    // Returns GPU elapsed milliseconds.
    double run_batch(const uint32_t* token_ids, uint32_t T, uint32_t start_pos, uint32_t num_logits = 1);

    // Snapshot & restore sconv ring buffer for lossless speculative rollback!
    void snapshot_sconv();
    void restore_sconv();
    // Instant zero-re-run sconv rollback to `n_keep` tokens (1..T_last) after run_batch(T_last <= 4)!
    void restore_sconv_partial(uint32_t n_keep);

    uint32_t argmax_id(uint32_t logit_idx = 0) const;
    float argmax_val(uint32_t logit_idx = 0) const;
    const float* logits_ptr(uint32_t logit_idx = 0) const;
    void set_capture_taps(bool on) { capture_taps_ = on; }
    const float* tap_ptr(uint32_t tap_idx, uint32_t tok_slot = 0) const;
    BufferSlice logits_slice(uint32_t logit_idx = 0) const {
        return { b_logits_.buffer, b_logits_.offset + VkDeviceSize(logit_idx) * arch_.unpadded_vocab * 4u,
                 VkDeviceSize(arch_.unpadded_vocab) * 4u, 0 };
    }
    uint32_t max_batch() const { return max_batch_; }

private:
    BufferSlice alloc_b(VkDeviceSize nbytes);
    VkDescriptorSet bind_set(VkDescriptorSetLayout layout, const std::vector<BufferSlice>& slices);
    void load_pipelines(const std::string& spv_dir);
    void destroy_pipelines();
    void build_pass_sets(const ForwardPassStep& st);
    void record_msg_gates_qkv(VkCommandBuffer cmd, const ForwardPassStep& st, uint32_t T);
    void record_msg_gate(VkCommandBuffer cmd, const ForwardPassStep& st, uint32_t g, uint32_t T);

    VkContext* vk_ = nullptr;
    Inkling2Arch arch_ {};
    const EngineWeights* ew_ = nullptr;
    const EnginePipelines* pipes_ = nullptr;
    ForwardRunner* single_ = nullptr;
    BatchPipelines bp_ {};
    std::vector<ForwardPassStep> schedule_;
    uint32_t max_batch_ = kDefaultMaxBatch;

    VkBufferHandle batch_buf_ {};
    VkBufferHandle sconv_snap_ {};
    VkDeviceSize batch_used_ = 0;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    BufferSlice b_h_, b_pre_loop_h_, b_h_norm_, b_h_norm_k_, b_h_norm_v_;
    BufferSlice b_h_rot_, b_h_rot_k_, b_h_rot_v_, b_h_ar_, b_h_ar_k_, b_h_ar_v_, b_ar_blocks_, b_prev_msg_;
    BufferSlice b_h_rot_f16_, b_h_rot_k_f16_, b_h_rot_v_f16_, b_attn_rot_f16_;
    BufferSlice b_q_, b_k_, b_v_, b_og_, b_rel_, b_attn_out_, b_attn_rot_, b_o_out_;
    BufferSlice b_k_dyn_w_, b_v_dyn_w_, b_sink_, b_eora_mid_;
    BufferSlice b_router_logits_, b_top_idx_, b_top_wt_;
    BufferSlice b_gu_xi8_, b_dn_xi8_, b_moe_gu_, b_moe_mid_, b_moe_mid_rot_, b_moe_dn_;
    BufferSlice b_grp_hdr_gu_, b_pairs_gu_, b_ind_gu_;
    BufferSlice b_grp_hdr_dn_, b_pairs_dn_, b_ind_dn_;
    BufferSlice b_msg_cur_[3], b_msg_concat_[3], b_msg_mid_[3], b_msg_fg_[3], b_msg_mg_[3];
    BufferSlice b_logits_, b_argmax_;
    BufferSlice b_taps_[4]; // 0=eff17, 1=eff29, 2=eff41, 3=final_ar (kTapCap tokens)
    BufferSlice b_sconv_k_hist_, b_sconv_v_hist_, b_sconv_o_hist_, b_sconv_m_hist_, b_sconv_wt_hist_; // 48 passes * 4 toks
    bool capture_taps_ = false;
    uint32_t last_batch_T_ = 0;

    std::vector<BatchPassSets> pass_sets_;
    VkDescriptorSet ds_embed_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_rot_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_ar_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_ar_raw_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_rot_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_tiers_[kMaxLogitBatch][4] {};
    VkDescriptorSet ds_head_b4_[4] {};
    VkDescriptorSet ds_sconv_rb_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_argmax_[kMaxLogitBatch] {};
    VkDescriptorSet ds_cp_h_preloop_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds_embed_tok_; // reused dynamically via single_ runner? No, per-token!
};

} // namespace neutralino
