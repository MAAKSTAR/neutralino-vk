#pragma once

#include "engine_pipelines.hpp"
#include "engine_types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace neutralino {

struct MsgGateSets {
    VkDescriptorSet ar = VK_NULL_HANDLE;
    VkDescriptorSet ar_prep = VK_NULL_HANDLE;
    VkDescriptorSet norm_x = VK_NULL_HANDLE;
    VkDescriptorSet norm_m = VK_NULL_HANDLE;
    VkDescriptorSet prep = VK_NULL_HANDLE;
    VkDescriptorSet down = VK_NULL_HANDLE;
    VkDescriptorSet forget = VK_NULL_HANDLE;
    VkDescriptorSet msg = VK_NULL_HANDLE;
    VkDescriptorSet blend = VK_NULL_HANDLE;
    VkDescriptorSet blend_norm = VK_NULL_HANDLE;
};

struct PassDescSets {
    VkDescriptorSet ar_attn[3] {};
    VkDescriptorSet ar_attn_norm[3] {};
    VkDescriptorSet norm_attn[3] {};
    VkDescriptorSet norm_attn_gated[3] {};
    VkDescriptorSet rot_attn_in = VK_NULL_HANDLE;
    VkDescriptorSet rot_k_in = VK_NULL_HANDLE;
    VkDescriptorSet rot_v_in = VK_NULL_HANDLE;
    VkDescriptorSet q_proj = VK_NULL_HANDLE;
    VkDescriptorSet k_proj = VK_NULL_HANDLE;
    VkDescriptorSet v_proj = VK_NULL_HANDLE;
    VkDescriptorSet og_proj = VK_NULL_HANDLE;
    VkDescriptorSet rel_proj_w = VK_NULL_HANDLE;
    VkDescriptorSet eora_q = VK_NULL_HANDLE;
    VkDescriptorSet q_norm = VK_NULL_HANDLE;
    VkDescriptorSet k_norm = VK_NULL_HANDLE;
    VkDescriptorSet v_norm = VK_NULL_HANDLE;
    VkDescriptorSet rel_norm = VK_NULL_HANDLE;
    VkDescriptorSet sink = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 24> rel_bias_h {};
    VkDescriptorSet k_sconv_wproj = VK_NULL_HANDLE;
    VkDescriptorSet v_sconv_wproj = VK_NULL_HANDLE;
    VkDescriptorSet k_sconv = VK_NULL_HANDLE;
    VkDescriptorSet v_sconv = VK_NULL_HANDLE;
    VkDescriptorSet k_sconv_kv = VK_NULL_HANDLE;
    VkDescriptorSet v_sconv_kv = VK_NULL_HANDLE;
    VkDescriptorSet attn = VK_NULL_HANDLE;
    VkDescriptorSet og_mul = VK_NULL_HANDLE;
    VkDescriptorSet rot_o_in = VK_NULL_HANDLE;
    VkDescriptorSet o_proj = VK_NULL_HANDLE;
    VkDescriptorSet eora_o = VK_NULL_HANDLE;
    VkDescriptorSet post_attn_conv = VK_NULL_HANDLE;
    VkDescriptorSet post_attn_conv_res = VK_NULL_HANDLE;
    VkDescriptorSet res_add_attn = VK_NULL_HANDLE;
    VkDescriptorSet ar_mlp = VK_NULL_HANDLE;
    VkDescriptorSet ar_mlp_norm = VK_NULL_HANDLE;
    VkDescriptorSet norm_mlp = VK_NULL_HANDLE;
    VkDescriptorSet norm_mlp_gated = VK_NULL_HANDLE;
    VkDescriptorSet rot_gu = VK_NULL_HANDLE;
    VkDescriptorSet router = VK_NULL_HANDLE;
    VkDescriptorSet moe_gu = VK_NULL_HANDLE;
    VkDescriptorSet quant_gu = VK_NULL_HANDLE;
    VkDescriptorSet swiglu = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> rot_dn {};
    VkDescriptorSet quant_dn = VK_NULL_HANDLE;
    VkDescriptorSet moe_dn = VK_NULL_HANDLE;
    VkDescriptorSet copy_k_kv = VK_NULL_HANDLE;
    VkDescriptorSet copy_v_kv = VK_NULL_HANDLE;
    VkDescriptorSet moe_sum = VK_NULL_HANDLE;
    VkDescriptorSet post_mlp_conv = VK_NULL_HANDLE;
    VkDescriptorSet moe_sum_conv_res = VK_NULL_HANDLE;
    VkDescriptorSet res_add_mlp = VK_NULL_HANDLE;
    MsgGateSets msg_gates[4] {}; // 0=q, 1=k, 2=v, 3=mlp
};

/**
 * Single-command-buffer 48-pass Inkling2Loop Vulkan forward runner.
 * Pre-allocates KV cache, sconv ring buffers, AttnRes & loop message states,
 * scratch activations, and all descriptor sets once at init time.
 */
class ForwardRunner {
public:
    ForwardRunner() = default;
    ~ForwardRunner();

    ForwardRunner(const ForwardRunner&) = delete;
    ForwardRunner& operator=(const ForwardRunner&) = delete;

    void init(VkContext& vk, const Inkling2Arch& arch, const EngineWeights& weights, const EnginePipelines& pipes);
    void shutdown();

    void reset_state();

    void record_forward_token(VkCommandBuffer cmd, uint32_t token_id, uint32_t pos, bool compute_logits = true);
    double run_forward_token(uint32_t token_id, uint32_t pos, bool compute_logits = true);
    double run_forward_prefill(const std::vector<uint32_t>& token_ids, uint32_t start_pos = 0);

    uint32_t last_argmax_id() const;
    float last_argmax_val() const;
    void set_capture_taps(bool en) { capture_taps_ = en; }
    const float* tap_ptr(uint32_t idx) const {
        if (idx == 0u) return scratch_slice_ptr(tap_dump_) + 1u * arch_.hidden;
        if (idx == 1u) return scratch_slice_ptr(tap_dump_) + 3u * arch_.hidden;
        if (idx == 2u) return scratch_slice_ptr(tap_dump_) + 5u * arch_.hidden;
        return scratch_slice_ptr(h_ar_);
    }
    const float* logits_ptr() const;
    const float* scratch_slice_ptr(const BufferSlice& s) const {
        return static_cast<const float*>(scratch_buf_.mapped) + (s.offset / sizeof(float));
    }
    void dump_debug_state() const;
    uint32_t unpadded_vocab() const { return arch_.unpadded_vocab; }
    uint32_t max_seq_cap() const { return arch_.max_seq_cap; }
    size_t state_bytes() const { return kv_total_bytes_ + sconv_buf_.size + scratch_buf_.size; }
    uint32_t eff_layers() const { return arch_.eff_layers; }
    uint32_t sliding_window() const { return arch_.sliding_window; }
    VkBufferHandle& sconv_buffer() { return sconv_buf_; }
    const VkBufferHandle& kv_pass_buf(uint32_t eff_idx) const { return kv_pass_bufs_[eff_idx]; }
    bool is_local_kv_pass(uint32_t eff_idx) const { return kv_slots_[eff_idx].ring_cap <= arch_.sliding_window; }
    BufferSlice kv_q_slice(uint32_t eff_idx, bool is_k) const { return is_k ? kv_slots_[eff_idx].k_q : kv_slots_[eff_idx].v_q; }
    BufferSlice kv_sc_slice(uint32_t eff_idx, bool is_k) const { return is_k ? kv_slots_[eff_idx].k_sc : kv_slots_[eff_idx].v_sc; }
    uint32_t kv_ring_cap(uint32_t eff_idx) const { return kv_slots_[eff_idx].ring_cap; }
    BufferSlice logits_slice() const { return logits_; }

private:
    BufferSlice alloc_scratch(VkDeviceSize nbytes);
    VkDescriptorSet bind_set(VkDescriptorSetLayout layout, const std::vector<BufferSlice>& slices);
    void build_global_sets();
    void build_pass_sets(const ForwardPassStep& st);
    void record_msg_gate(VkCommandBuffer cmd, const ForwardPassStep& st, uint32_t gate_idx);
    void record_msg_gates_qkv(VkCommandBuffer cmd, const ForwardPassStep& st);

    VkContext* vk_ = nullptr;
    Inkling2Arch arch_ {};
    const EngineWeights* ew_ = nullptr;
    const EnginePipelines* pipes_ = nullptr;
    std::vector<ForwardPassStep> schedule_;

    struct KvPassSlot {
        BufferSlice k_q, k_sc, v_q, v_sc;
        uint32_t ring_cap = 0;
    };
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    std::vector<VkBufferHandle> kv_pass_bufs_;
    std::vector<KvPassSlot> kv_slots_;
    size_t kv_total_bytes_ = 0;
    VkBufferHandle sconv_buf_;
    VkBufferHandle scratch_buf_;
    VkDeviceSize scratch_used_ = 0;

    // Persistent activation & state slices (inside scratch_buf_)
    BufferSlice h_, block_res_, pre_loop_h_;
    BufferSlice h_norm_, h_norm_k_, h_norm_v_;
    BufferSlice h_rot_, h_rot_k_, h_rot_v_;
    BufferSlice h_ar_, h_ar_k_, h_ar_v_;
    BufferSlice q_buf_, k_buf_, v_buf_, k_conv_, v_conv_, og_buf_, attn_out_, attn_rot_, o_out_, o_conv_;
    BufferSlice k_dyn_w_, v_dyn_w_;
    BufferSlice rel_feat_, rel_bias_, sink_buf_;
    BufferSlice moe_top_idx_, moe_top_wt_, moe_gu_, moe_mid_, moe_mid_rot_, moe_dn_, moe_out_, moe_conv_;
    BufferSlice moe_gu_xi8_, moe_dn_xi8_;
    BufferSlice eora_mid_, router_logits_;
    BufferSlice prev_msg_blocks_, msg_cur_[3], msg_concat_[3], msg_mid_[3], msg_fg_[3], msg_mg_[3], msg_out_[4];
    BufferSlice ar_blocks_, logits_, argmax_out_, tap_dump_;

    // Global & per-pass pre-bound descriptor sets
    VkDescriptorSet ds_embed_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_rot_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_embed_norm_raw_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_ar_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_rot_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_head_tiers_[4] {};
    VkDescriptorSet ds_cp_h_bres_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_cp_h_ar_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_cp_bres_ar_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_cp_oconv_h_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_cp_h_preloop_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_argmax_ = VK_NULL_HANDLE;
    std::vector<PassDescSets> pass_sets_;
    class StageProfiler* prof_active_ = nullptr;
    bool capture_taps_ = false;
};

} // namespace neutralino
