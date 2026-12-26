#include "model_config.hpp"
#include "mini_json.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace neutralino {

namespace {

void read_int(const mini_json::Value& obj, const char* key, int& dst) {
    if (obj.contains(key) && !obj.at(key).is_null()) {
        dst = static_cast<int>(obj.at(key).as_i64());
    }
}

void read_float(const mini_json::Value& obj, const char* key, float& dst) {
    if (obj.contains(key) && !obj.at(key).is_null()) {
        dst = static_cast<float>(obj.at(key).as_double());
    }
}

void read_bool(const mini_json::Value& obj, const char* key, bool& dst) {
    if (obj.contains(key) && !obj.at(key).is_null()) {
        const auto& v = obj.at(key);
        if (const auto* b = std::get_if<bool>(&v.data)) {
            dst = *b;
        }
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    return std::string((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
}

} // namespace

int ModelConfig::get_attn_bits(const std::string& key, int default_bits) const {
    auto it = attn_bits.find(key);
    return it == attn_bits.end() ? default_bits : it->second;
}

bool ModelConfig::is_local_layer(int layer_idx) const {
    return std::find(local_layer_ids.begin(), local_layer_ids.end(), layer_idx)
           != local_layer_ids.end();
}

bool ModelConfig::load_from_fv51_json(std::string_view header_json, std::string* err) {
    try {
        mini_json::Value root = mini_json::parse(header_json);
        if (!root.is_object()) {
            throw std::runtime_error("FV51 header JSON root is not an object");
        }

        if (root.contains("format") && root.at("format").is_string()) {
            format = root.at("format").as_string();
        }
        if (root.contains("source_fv51") && root.at("source_fv51").is_string()) {
            source_fv51 = root.at("source_fv51").as_string();
        }

        read_int(root, "n_side", n_side);

        if (root.contains("head_meta") && root.at("head_meta").is_object()) {
            const auto& hm = root.at("head_meta");
            read_int(hm, "n4", head_meta.n4);
            read_int(hm, "n3", head_meta.n3);
            read_int(hm, "nt", head_meta.nt);
            read_int(hm, "n0", head_meta.n0);
        }

        if (root.contains("embed_meta") && root.at("embed_meta").is_object()) {
            const auto& em = root.at("embed_meta");
            read_int(em, "tail_r", embed_meta.tail_r);
            read_int(em, "q4_g", embed_meta.q4_g);
            read_int(em, "q3_g", embed_meta.q3_g);
        }

        attn_bits.clear();
        if (root.contains("attn_bits") && root.at("attn_bits").is_object()) {
            for (const auto& [k, v] : root.at("attn_bits").as_object()) {
                attn_bits[k] = static_cast<int>(v.as_i64());
            }
        }

        if (root.contains("config") && root.at("config").is_object()) {
            const auto& cfg = root.at("config");
            read_int(cfg, "eos_token_id", eos_token_id);

            if (cfg.contains("text_config") && cfg.at("text_config").is_object()) {
                const auto& tc = cfg.at("text_config");
                read_int(tc, "hidden_size", hidden_size);
                read_int(tc, "num_hidden_layers", num_hidden_layers);
                read_int(tc, "model_max_length", model_max_length);
                read_int(tc, "vocab_size", padded_vocab_size);
                read_int(tc, "unpadded_vocab_size", unpadded_vocab_size);
                vocab_size = (unpadded_vocab_size > 0) ? unpadded_vocab_size : padded_vocab_size;

                read_int(tc, "num_attention_heads", num_attention_heads);
                read_int(tc, "num_key_value_heads", num_key_value_heads);
                read_int(tc, "head_dim", head_dim);
                read_int(tc, "swa_head_dim", swa_head_dim);
                read_int(tc, "swa_num_attention_heads", swa_num_attention_heads);
                read_int(tc, "swa_num_key_value_heads", swa_num_key_value_heads);

                read_int(tc, "d_rel", d_rel);
                read_int(tc, "rel_extent", rel_extent);
                read_int(tc, "sliding_window_size", sliding_window_size);
                read_int(tc, "sconv_kernel_size", sconv_kernel_size);
                read_int(tc, "n_layers_per_attn_res_block", n_layers_per_attn_res_block);

                read_bool(tc, "q_bias", q_bias);
                read_bool(tc, "o_bias", o_bias);
                read_bool(tc, "use_value_norm_no_gamma", use_value_norm_no_gamma);
                read_bool(tc, "attn_res_normalize_values", attn_res_normalize_values);
                read_bool(tc, "use_gate_bias", use_gate_bias);

                read_int(tc, "log_scaling_n_floor", log_scaling_n_floor);
                read_float(tc, "log_scaling_alpha", log_scaling_alpha);
                read_float(tc, "rms_norm_eps", rms_norm_eps);
                read_float(tc, "qk_l2_clip_threshold", qk_l2_clip_threshold);
                read_float(tc, "rel_l2_clip_threshold", rel_l2_clip_threshold);

                read_int(tc, "n_routed_experts", n_routed_experts);
                read_int(tc, "num_experts_per_tok", num_experts_per_tok);
                read_int(tc, "n_shared_experts", n_shared_experts);
                read_int(tc, "intermediate_size", intermediate_size);
                read_float(tc, "mlp_gate_softcap", mlp_gate_softcap);
                read_float(tc, "mlp_up_softcap", mlp_up_softcap);
                read_float(tc, "route_scale", route_scale);
                read_float(tc, "final_logit_softcapping", final_logit_softcapping);

                local_layer_ids.clear();
                if (tc.contains("local_layer_ids") && tc.at("local_layer_ids").is_array()) {
                    for (const auto& item : tc.at("local_layer_ids").as_array()) {
                        local_layer_ids.push_back(static_cast<int>(item.as_i64()));
                    }
                }

                if (tc.contains("loop_config") && tc.at("loop_config").is_object()) {
                    const auto& lc = tc.at("loop_config");
                    read_int(lc, "core_start", loop_config.core_start);
                    read_int(lc, "core_end", loop_config.core_end);
                    read_int(lc, "num_passes", loop_config.num_passes);
                    read_int(lc, "gate_rank", loop_config.gate_rank);
                    read_bool(lc, "is_varloop", loop_config.is_varloop);
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

bool ModelConfig::load_from_fv51(const std::string& weights_path, std::string* err) {
    try {
        std::ifstream ifs(weights_path, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Failed to open weights file: " + weights_path);
        }
        char header_prefix[16];
        ifs.read(header_prefix, sizeof(header_prefix));
        if (ifs.gcount() != sizeof(header_prefix)) {
            throw std::runtime_error("Truncated FV51MAC1 prefix: " + weights_path);
        }
        if (std::memcmp(header_prefix, "FV51MAC1", 8) != 0) {
            throw std::runtime_error("Invalid FV51 magic bytes in: " + weights_path);
        }
        uint64_t header_len = 0;
        std::memcpy(&header_len, header_prefix + 8, sizeof(uint64_t));
        if (header_len == 0 || header_len > (64ULL << 20)) {
            throw std::runtime_error("Unreasonable FV51 header length");
        }
        std::string hdr_json(static_cast<size_t>(header_len), '\0');
        ifs.read(hdr_json.data(), static_cast<std::streamsize>(header_len));
        if (static_cast<uint64_t>(ifs.gcount()) != header_len) {
            throw std::runtime_error("Truncated FV51MAC1 header JSON");
        }
        return load_from_fv51_json(hdr_json, err);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

bool ModelConfig::apply_config_json(const std::string& config_json_path, std::string* err) {
    try {
        std::string txt = read_text_file(config_json_path);
        mini_json::Value root = mini_json::parse(txt);
        read_int(root, "eos_token_id", eos_token_id);
        read_int(root, "vocab_size", vocab_size);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

ModelConfig ModelConfig::from_fv51(const std::string& weights_path) {
    ModelConfig cfg;
    std::string err;
    if (!cfg.load_from_fv51(weights_path, &err)) {
        throw std::runtime_error(err);
    }
    return cfg;
}

} // namespace neutralino
