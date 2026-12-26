#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace neutralino {

struct HeadMeta {
    int n4 = 0;
    int n3 = 0;
    int nt = 0;
    int n0 = 0;
};

struct EmbedMeta {
    int tail_r = 0;
    int q4_g = 0;
    int q3_g = 0;
};

struct LoopConfig {
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;
    bool is_varloop = false;
};

/**
 * Full FV51 / Inkling2 model configuration parsed from the FV51MAC1
 * header JSON (text_config, attn_bits, head_meta, embed_meta, n_side).
 */
struct ModelConfig {
    std::string format;
    std::string source_fv51;
    int eos_token_id = 200006;

    // text_config fields
    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int model_max_length = 1048576;
    int vocab_size = 200058;          // unpadded_vocab_size (tokenizer vocab)
    int padded_vocab_size = 201024;   // text_config.vocab_size
    int unpadded_vocab_size = 200058; // text_config.unpadded_vocab_size

    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int swa_head_dim = 128;
    int swa_num_attention_heads = 24;
    int swa_num_key_value_heads = 8;

    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int sconv_kernel_size = 4;
    int n_layers_per_attn_res_block = 6;

    bool q_bias = false;
    bool o_bias = false;
    bool use_value_norm_no_gamma = true;
    bool attn_res_normalize_values = true;
    bool use_gate_bias = true;

    int log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627417f;
    float rel_l2_clip_threshold = 8.0f;

    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int n_shared_experts = 0;
    int intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    float final_logit_softcapping = 30.0f;

    std::vector<int> local_layer_ids;
    LoopConfig loop_config;

    // Top-level FV51 quantization / side-network metadata
    HeadMeta head_meta;
    EmbedMeta embed_meta;
    int n_side = 0;
    std::unordered_map<std::string, int> attn_bits;

    int get_attn_bits(const std::string& key, int default_bits = 4) const;
    bool is_local_layer(int layer_idx) const;

    bool load_from_fv51_json(std::string_view header_json, std::string* err = nullptr);
    bool load_from_fv51(const std::string& weights_path, std::string* err = nullptr);
    bool apply_config_json(const std::string& config_json_path, std::string* err = nullptr);

    static ModelConfig from_fv51(const std::string& weights_path);
};

} // namespace neutralino
