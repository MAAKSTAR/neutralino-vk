#pragma once

#include "engine_types.hpp"
#include "fv51_loader.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace neutralino {

struct DraftConfig {
    uint32_t hidden = 2304;
    uint32_t inter = 9216;
    uint32_t n_layers = 3;
    uint32_t n_q_heads = 24;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t q_dim = 3072;
    uint32_t kv_dim = 1024;
    uint32_t sub_vocab = 32826;
    uint32_t unpadded_vocab = 200058;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1e6f;
    float softcap = 30.0f;
    std::array<uint32_t, 3> layer_windows = { 1024u, 8192u, 1024u };
    std::array<uint32_t, 4> target_taps = { 17u, 29u, 41u, 48u };
};

struct DraftLayerWeights {
    BufferSlice dflare_norm, in_norm, post_norm;
    BufferSlice q_norm, k_norm, k_norm_ctx;
    BufferSlice q_pay, q_sc;
    BufferSlice k_pay, k_sc;
    BufferSlice v_pay, v_sc;
    BufferSlice kc_pay, kc_sc;
    BufferSlice vc_pay, vc_sc;
    BufferSlice o_pay, o_sc;
    BufferSlice gate_pay, gate_sc;
    BufferSlice up_pay, up_sc;
    BufferSlice down_pay, down_sc;
};

struct DraftWeights {
    DraftConfig cfg;
    std::vector<VkBufferHandle> slabs;
    std::vector<int32_t> vocab_ids_host;

    BufferSlice tap_norm_all;   // 4 * H packed contiguous
    BufferSlice fuse_ch_weight; // 4 * 4 * H
    BufferSlice out_norm_all;   // 4 * H packed (input_dflare_norm, E0..E2.dflare_norm)
    BufferSlice input_dflare_norm;
    BufferSlice rec_norm;
    BufferSlice gate_tgt, gate_rec, step_bias;
    BufferSlice final_norm_w;

    // Indirect sub-vocabulary lists grouped by target LM-head tier (0=fp16, 1=q4, 2=q3, 3=VQ)
    BufferSlice tier_rows[4];
    BufferSlice tier_subs[4];
    uint32_t tier_counts[4] {};

    std::array<DraftLayerWeights, 3> layers {};

    void destroy(VkContext& vk);
};

// Loads a clean-room FEAG3M01 draft weights file and builds tier-grouped sub-vocab lists
// against the target model's head.inv_perm (tok_id -> head_row).
bool load_draft_weights(const std::string& path,
                        const Fv51Weights& target_fv51,
                        const Inkling2Arch& target_arch,
                        VkContext& vk,
                        DraftWeights& out,
                        std::string& err);

} // namespace neutralino
