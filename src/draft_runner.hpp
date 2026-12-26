#pragma once

#include "draft_loader.hpp"
#include "engine_pipelines.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace neutralino {

/**
 * Clean-room Vulkan 1.3 runner for the 3-layer EAGLE-3 v2 / DFlare draft head.
 * Reuses target's attn_q4_gemv, rmsnorm, vec_ops, embed_tier_lookup, hadamard_rot, and argmax_f32.
 * Uses fixed sliding-window dual-KV ring caches ([1024, 8192, 1024]) -> ~40 MB VRAM regardless of ctx_size!
 */
class DraftRunner {
public:
    DraftRunner() = default;
    ~DraftRunner();

    DraftRunner(const DraftRunner&) = delete;
    DraftRunner& operator=(const DraftRunner&) = delete;

    void init(VkContext& vk,
              const Inkling2Arch& target_arch,
              const EngineWeights& target_ew,
              const EnginePipelines& target_pipes,
              const DraftWeights& dw,
              const std::string& spv_dir);
    void shutdown();

    void reset_state();

    // Fuse 4 target taps [eff17, eff29, eff41, final_ar] and write ctx K/V for all 3 layers at `pos`.
    // Does not advance self K/V (call step_draft afterwards).
    double ingest_target_taps(const float* t17, const float* t29, const float* t41, const float* t48, uint32_t pos);

    // Run one draft step at `pos` with input `tok_id` and context ending at `ctx_end` (exclusive).
    // If `is_step0` is true, h_prev comes from last ingested target stream[0]; otherwise previous draft x_out.
    // If `compute_logits` is true, runs norm.weight + head_rot + indirect sub-vocab LM head + argmax.
    // Returns drafted token id (or 0 if !compute_logits).
    uint32_t step_draft(uint32_t tok_id, uint32_t pos, uint32_t ctx_end, bool is_step0,
                        bool compute_logits, uint32_t gate_mode, double* out_ms = nullptr);

    // Advance ctx KV + self KV for a verified target step (no LM head).
    double advance_verified(const float* t17, const float* t29, const float* t41, const float* t48,
                            uint32_t tok_pos, uint32_t next_tok_id, uint32_t gate_mode);

    uint32_t sub_vocab() const { return cfg_.sub_vocab; }
    uint32_t last_argmax_id() const;
    float last_argmax_val() const;
    float last_argmax_prob() const;
    float last_argmax_margin() const;

    // Host-mapped tap input slices for direct zero-copy GPU updates from ForwardRunner/BatchRunner.
    float* tap_input_ptr(uint32_t idx);
    const float* debug_buf_ptr(const char* name) const;

private:
    BufferSlice alloc_scratch(VkDeviceSize nbytes);
    VkDescriptorSet bind_set(VkDescriptorSetLayout layout, const std::vector<BufferSlice>& slices);
    void build_pipes(const std::string& spv_dir);
    void build_sets();

    VkContext* vk_ = nullptr;
    Inkling2Arch tarch_ {};
    const EngineWeights* tew_ = nullptr;
    const EnginePipelines* tpipes_ = nullptr;
    const DraftWeights* dw_ = nullptr;
    DraftConfig cfg_ {};

    VkComputePipelineHandle pipe_fuse_ {};
    VkComputePipelineHandle pipe_gate_rec_ {};
    VkComputePipelineHandle pipe_rope_kv_ {};
    VkComputePipelineHandle pipe_attn_dual_ {};
    VkComputePipelineHandle pipe_swiglu_ {};
    VkComputePipelineHandle pipe_sub_head_ {};
    VkComputePipelineHandle pipe_argmax_prob_ {};

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkBufferHandle scratch_buf_ {};
    VkDeviceSize scratch_used_ = 0;

    std::array<VkBufferHandle, 3> kv_bufs_ {};
    std::array<BufferSlice, 3> self_k_, self_v_, ctx_k_, ctx_v_;

    BufferSlice tap_in_[4];
    BufferSlice streams_all_; // 4 * H
    BufferSlice h_prev_out_;  // saved x_out from last step
    BufferSlice tok_emb_, tok_emb_rot_, x_, h_norm_, q_buf_, k_buf_, v_buf_;
    BufferSlice kc_buf_, vc_buf_, attn_out_, o_out_, gate_buf_, up_buf_, mid_buf_, mlp_out_;
    BufferSlice h_final_, h_final_rot_, sub_logits_, argmax_out_;
    BufferSlice dummy_zero_;

    VkDescriptorSet ds_fuse_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_gate_step0_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_gate_stepk_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_rot_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_norm_raw_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_rot_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_sub_head_[4] {};
    VkDescriptorSet ds_argmax_ = VK_NULL_HANDLE;

    struct LayerSets {
        VkDescriptorSet in_norm, post_norm;
        VkDescriptorSet q_proj, k_proj, v_proj, kc_proj, vc_proj, o_proj;
        VkDescriptorSet q_rope, k_rope, v_copy, kc_rope, vc_copy;
        VkDescriptorSet attn, res_attn;
        VkDescriptorSet gate_proj, up_proj, swiglu, down_proj, res_mlp;
    };
    std::array<LayerSets, 3> lsets_ {};
    uint32_t last_tok_id_ = 0;
};

} // namespace neutralino
