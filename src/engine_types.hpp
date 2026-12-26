#pragma once

#include "fv51_loader.hpp"
#include "vk_context.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace neutralino {

struct BufferSlice {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    uint32_t slab_idx = 0;
    bool valid() const { return buffer != VK_NULL_HANDLE && range > 0; }
};

struct WeightSlab {
    VkBufferHandle handle;
    VkDeviceSize used = 0;
};

struct Inkling2Arch {
    uint32_t hidden = 2304;
    uint32_t num_layers = 24;
    uint32_t core_start = 6;
    uint32_t core_end = 18;
    uint32_t num_passes = 3;
    uint32_t eff_layers = 48; // 6 + 3*12 + 6
    uint32_t vocab_size = 201024;
    uint32_t unpadded_vocab = 200058;
    uint32_t num_q_heads = 24;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t q_dim = 3072;   // 24 * 128
    uint32_t kv_dim = 1024;  // 8 * 128
    uint32_t d_rel = 16;
    uint32_t rel_dim = 384;  // 24 * 16
    uint32_t rel_extent = 1024;
    uint32_t sliding_window = 1024;
    uint32_t sconv_k = 4;
    uint32_t n_experts = 128;
    uint32_t top_k = 8;
    uint32_t inter_size = 1152;
    uint32_t gate_rank = 64;
    uint32_t eora_rank = 32;
    uint32_t attn_res_block_size = 6;
    uint32_t max_attn_res_blocks = 16;
    uint32_t log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip = 22.627416997969522f;
    float rel_l2_clip = 8.0f;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    float final_logit_softcap = 30.0f;
    uint32_t head_n0 = 58;
    uint32_t head_n4 = 32768;
    uint32_t head_n3 = 65536;
    uint32_t head_nt = 101696;
    std::array<bool, 24> is_local {};
    std::array<uint32_t, 24> k_bits {};
    std::array<uint32_t, 24> v_bits {};
    uint32_t max_seq_cap = 2048;

    static Inkling2Arch from_config(const Inkling2Config& c, const Fv51Weights& w, uint32_t seq_cap = 2048) {
        Inkling2Arch a;
        a.hidden = static_cast<uint32_t>(c.hidden_size);
        a.num_layers = static_cast<uint32_t>(c.num_hidden_layers);
        a.core_start = static_cast<uint32_t>(c.core_start);
        a.core_end = static_cast<uint32_t>(c.core_end);
        a.num_passes = static_cast<uint32_t>(c.num_passes);
        const uint32_t core_len = a.core_end - a.core_start;
        a.eff_layers = a.core_start + a.num_passes * core_len + (a.num_layers - a.core_end);
        a.vocab_size = static_cast<uint32_t>(c.vocab_size);
        a.unpadded_vocab = static_cast<uint32_t>(c.unpadded_vocab_size);
        a.num_q_heads = static_cast<uint32_t>(c.num_attention_heads);
        a.num_kv_heads = static_cast<uint32_t>(c.num_key_value_heads);
        a.head_dim = static_cast<uint32_t>(c.head_dim);
        a.q_dim = a.num_q_heads * a.head_dim;
        a.kv_dim = a.num_kv_heads * a.head_dim;
        a.d_rel = static_cast<uint32_t>(c.d_rel);
        a.rel_dim = a.num_q_heads * a.d_rel;
        a.rel_extent = static_cast<uint32_t>(c.rel_extent);
        a.sliding_window = static_cast<uint32_t>(c.sliding_window_size);
        a.sconv_k = static_cast<uint32_t>(c.sconv_kernel_size);
        a.n_experts = static_cast<uint32_t>(c.n_routed_experts);
        a.top_k = static_cast<uint32_t>(c.num_experts_per_tok);
        a.inter_size = static_cast<uint32_t>(c.intermediate_size);
        a.rms_norm_eps = c.rms_norm_eps;
        a.mlp_gate_softcap = c.mlp_gate_softcap;
        a.mlp_up_softcap = c.mlp_up_softcap;
        a.route_scale = c.route_scale;
        a.final_logit_softcap = c.final_logit_softcapping;
        a.max_seq_cap = seq_cap;
        for (uint32_t l = 0; l < 24; ++l) {
            // Global layers in Inkling-2-Mini FV51 are 5, 11, 17, 23
            a.is_local[l] = (l % 6 != 5);
            char kb[16], vb[16];
            std::snprintf(kb, sizeof(kb), "L%02u.k", l);
            std::snprintf(vb, sizeof(vb), "L%02u.v", l);
            a.k_bits[l] = static_cast<uint32_t>(w.attn_bits(kb));
            a.v_bits[l] = static_cast<uint32_t>(w.attn_bits(vb));
        }
        return a;
    }
};

struct ForwardPassStep {
    uint32_t eff_idx = 0;
    uint32_t phys_layer = 0;
    uint32_t loop_pass = 0; // 0 for non-core, 0..2 for core
    bool is_core = false;
    bool is_local = true;
    bool is_block_end = false;
};

inline std::vector<ForwardPassStep> build_48_pass_schedule(const Inkling2Arch& a) {
    std::vector<ForwardPassStep> steps;
    steps.reserve(a.eff_layers);
    auto push = [&](uint32_t l, uint32_t pass, bool is_core) {
        ForwardPassStep s;
        s.eff_idx = static_cast<uint32_t>(steps.size());
        s.phys_layer = l;
        s.loop_pass = pass;
        s.is_core = is_core;
        s.is_local = a.is_local[l];
        s.is_block_end = (l % a.attn_res_block_size == 0u); // block boundary = physical layers 0, 6, 12, 18
        steps.push_back(s);
    };
    for (uint32_t l = 0; l < a.core_start; ++l) push(l, 0, false);
    for (uint32_t p = 0; p < a.num_passes; ++p)
        for (uint32_t l = a.core_start; l < a.core_end; ++l) push(l, p, true);
    for (uint32_t l = a.core_end; l < a.num_layers; ++l) push(l, 0, false);
    return steps;
}

struct MessageGateWeights {
    BufferSlice down_proj;         // [64, 4608] fp16
    BufferSlice forget_gate_proj;  // [2304, 64] fp16
    BufferSlice message_gate_proj; // [2304, 64] fp16
};

struct LayerWeightBindings {
    // Hadamard/orthogonal rotations
    BufferSlice sg_attn_in, q_attn_in;
    BufferSlice sg_o_in, q_o_in;
    BufferSlice sg_gu, q_gu;
    BufferSlice sg_dn, q_dn;
    // MoE quantized payloads & router
    BufferSlice moe_gu_pay, moe_gu_al;
    BufferSlice moe_dn_pay, moe_dn_al;
    BufferSlice moe_meta;
    BufferSlice router_w;    // [128, 2304] fp16
    BufferSlice router_bias; // [128] fp32
    // Attention quantized projections
    BufferSlice q_pay, q_sc, q_eora_a, q_eora_b;
    BufferSlice k_pay, k_sc;
    BufferSlice v_pay, v_sc;
    BufferSlice o_pay, o_sc, o_eora_a, o_eora_b;
    BufferSlice og_pay, og_sc;
    BufferSlice rel_pay, rel_sc;
    bool has_eora = false;
    bool is_local = true;
    uint32_t k_bits = 4;
    uint32_t v_bits = 4;
    // Side norms, AttnRes queries, sconv, sink, rel
    BufferSlice input_norm; // local layers
    BufferSlice q_input_norm, k_input_norm, v_input_norm; // global layers
    BufferSlice attn_res_q[3];
    bool has_attn_res_q = false;
    bool attn_res_q_is_triple = false;
    BufferSlice mlp_input_q;
    BufferSlice post_attn_norm;
    BufferSlice post_attn_conv; // [2304, 4] fp32
    BufferSlice post_mlp_conv;  // [2304, 4] fp32
    BufferSlice k_sconv_w;      // [1024, 4] fp32 (transposed static_weight on global)
    BufferSlice v_sconv_w;      // [1024, 4] fp32
    BufferSlice k_sconv_wproj;  // [32, 2304] fp32 (global layers only, dynamic kernel)
    BufferSlice v_sconv_wproj;  // [32, 2304] fp32 (global layers only, dynamic kernel)
    BufferSlice q_norm_scale;   // [24, 128] fp32
    BufferSlice rel_norm_scale; // [24, 16] fp32
    BufferSlice rel_proj_t;     // [1024, 16] fp32 (transposed from [16, 1024])
    BufferSlice sink_proj;      // [24, 2304] fp32
    // Looped core message gates (L06..L17)
    bool is_core = false;
    MessageGateWeights msg_gates[4]; // 0=q, 1=k, 2=v, 3=mlp
    BufferSlice msg_input_q[4];      // [2304] fp32 each
};

struct EngineWeights {
    std::vector<WeightSlab> slabs;
    VkDeviceSize offset_align = 64;
    uint64_t total_uploaded_bytes = 0;

    BufferSlice embed_sg, embed_q;
    BufferSlice head_sg, head_q;
    BufferSlice embed_tier_of_tok, embed_row_of_tok;
    BufferSlice embed_t0_w;
    BufferSlice embed_q4_q, embed_q4_sc;
    BufferSlice embed_q3_q, embed_q3_sc;
    BufferSlice embed_tail_p, embed_tail_al;
    BufferSlice head_t0_w, head_t1_pay, head_t1_sc;
    BufferSlice head_t2_pay, head_t2_sc;
    BufferSlice head_t3_pay, head_t3_al;
    BufferSlice head_inv_perm;
    BufferSlice embed_norm_w;
    BufferSlice final_input_q;
    BufferSlice final_norm_w;
    BufferSlice exp_lut_i8, exp_cb128k;
    BufferSlice vocab_lut_i8, vocab_cb128k;
    BufferSlice dummy_zero; // 3072 floats = 12 KB zero sentinel for unused bindings
    std::vector<uint8_t> embed_tiers_host; // [unpadded_vocab] host copy to skip Hadamard for raw tier-3 tokens
    std::array<LayerWeightBindings, 24> layers {};
};

struct EnginePipelines {
    VkComputePipelineHandle embed_tier_lookup;
    VkComputePipelineHandle rmsnorm;
    VkComputePipelineHandle hadamard_rot;
    VkComputePipelineHandle attn_q4_gemv;
    VkComputePipelineHandle attn_q5_gemv;
    VkComputePipelineHandle eora_add;
    VkComputePipelineHandle head_norm_clip;
    VkComputePipelineHandle fp16_gemv;
    VkComputePipelineHandle rel_bias_batch;
    VkComputePipelineHandle sconv_k4;
    VkComputePipelineHandle attention_swa_gqa;
    VkComputePipelineHandle attention_swa_gqa_q8;
    VkComputePipelineHandle attn_res_mix;
    VkComputePipelineHandle attn_res_norm;
    VkComputePipelineHandle sconv_norm_kv;
    VkComputePipelineHandle sconv_norm_kv_q8;
    VkComputePipelineHandle moe_route_topk8;
    VkComputePipelineHandle moe_vq_gemv;
    VkComputePipelineHandle moe_vq_batched_gemv;
    VkComputePipelineHandle moe_vq_r[5]; // specialized 4,5,6,7,8-bit MoE kernels
    VkComputePipelineHandle moe_swiglu_softcap;
    VkComputePipelineHandle moe_weighted_sum;
    VkComputePipelineHandle moe_sum_conv_res;
    VkComputePipelineHandle sconv_k4_res;
    VkComputePipelineHandle vec_ops;
    VkComputePipelineHandle lm_head_tiered;
    VkComputePipelineHandle lm_head_t12;
    VkComputePipelineHandle copy_f32;
    VkComputePipelineHandle quant_x_i8;
    VkComputePipelineHandle msg_gate_prep;
    VkComputePipelineHandle msg_ar_prep;
    VkComputePipelineHandle msg_gate_blend_norm;
    VkComputePipelineHandle argmax_f32;
};

// Push-constant structs matching every shaders/*.comp byte-for-byte
struct EmbedPC      { uint32_t token_id, hidden; };
struct RmsNormPC    { uint32_t n; float eps; uint32_t use_gamma; };
struct HadamardPC   { uint32_t n, K, B, inverse_q, write_i8; };
struct AttnGemvPC   { uint32_t rows, cols, group_size; };
struct EoraPC       { uint32_t rows, cols, rank, stage; };
struct HeadNormPC   { uint32_t num_heads, head_dim; float eps; uint32_t norm_mode; float l2_clip, extra_scale; };
struct Fp16GemvPC   { uint32_t rows, cols, is_fp32, act_mode; };
struct RelBiasPC    { uint32_t num_dist, d_rel, rel_extent; };
struct SconvPC      { uint32_t dim, is_dynamic, head_dim; };
struct SwagqaPC     { uint32_t seq_len, window_size, num_q_heads, num_kv_heads, head_dim, rel_extent; float attn_scale; };
struct SwagqaQ8PC   { uint32_t seq_len, window_size, num_q_heads, num_kv_heads, head_dim, rel_extent; float attn_scale; uint32_t ring_cap; };
struct AttnResPC    { uint32_t num_blocks, hidden; float eps; uint32_t norm_vals; };
struct AttnResNormPC{ uint32_t num_blocks, hidden; float eps; uint32_t norm_vals, use_cur_h, use_ln; };
struct SconvNormKvPC{ uint32_t dim, is_dynamic, head_dim, norm_mode; float eps, l2_clip; uint32_t pos; };
struct SconvNormKvQ8PC{ uint32_t dim, is_dynamic, head_dim, norm_mode; float eps, l2_clip; uint32_t pos, ring_cap; };
struct RouterPC     { uint32_t num_experts, hidden, top_k; float route_scale; uint32_t stage; };
struct MoeVqPC      { uint32_t pay_word_offset, scale_offset, rows, cols, bits; };
struct MoeBatchPC   { uint32_t rows, cols, is_down, x_per_slot, scale_stride; };
struct SwigluPC     { uint32_t inter; float gate_cap, up_cap; };
struct MoeSumPC     { uint32_t hidden, top_k; };
struct SconvResPC   { uint32_t dim; };
struct VecOpsPC     { uint32_t n, mode; float param0, param1; };
struct LmHeadPC     { uint32_t rows, hidden, tier, perm_offset; float softcap; };
struct CopyF32PC    { uint32_t src_off4, dst_off4, count4; };
struct QuantXi8PC   { uint32_t cols; };
struct MsgPrepPC    { uint32_t hidden; float eps; };
struct ArgmaxPC     { uint32_t n; };

static_assert(sizeof(EmbedPC) == 8 && sizeof(RmsNormPC) == 12 && sizeof(HadamardPC) == 20);
static_assert(sizeof(AttnGemvPC) == 12 && sizeof(EoraPC) == 16 && sizeof(HeadNormPC) == 24);
static_assert(sizeof(Fp16GemvPC) == 16 && sizeof(SconvPC) == 12 && sizeof(SwagqaPC) == 28);
static_assert(sizeof(AttnResPC) == 16 && sizeof(RouterPC) == 20 && sizeof(MoeVqPC) == 20);
static_assert(sizeof(MoeBatchPC) == 20 && sizeof(SwigluPC) == 12 && sizeof(MoeSumPC) == 8);
static_assert(sizeof(VecOpsPC) == 16 && sizeof(LmHeadPC) == 20);

} // namespace neutralino
