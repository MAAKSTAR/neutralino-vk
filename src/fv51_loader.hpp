#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace neutralino {

struct Fv51Tensor {
    std::string name;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

struct Inkling2Config {
    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int sconv_kernel_size = 4;
    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int intermediate_size = 1152;
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    float rms_norm_eps = 1e-6f;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    float final_logit_softcapping = 30.0f;
    int eos_token_id = 200006;
};

/**
 * Zero-copy mmap loader for FV51 FV51MAC1 weights files.
 * Parses the plaintext JSON header and exposes raw byte slices directly from mmap.
 */
class Fv51Weights {
public:
    Fv51Weights() = default;
    ~Fv51Weights();

    Fv51Weights(const Fv51Weights&) = delete;
    Fv51Weights& operator=(const Fv51Weights&) = delete;

    void open(const std::string& path);
    void close();

    bool is_open() const { return mapped_ != nullptr; }
    size_t file_size() const { return file_size_; }
    const uint8_t* raw_data() const { return mapped_; }
    const Inkling2Config& config() const { return config_; }
    const std::string& format() const { return format_; }
    const std::vector<Fv51Tensor>& tensors() const { return tensors_; }

    const Fv51Tensor* find(const std::string& name) const;
    const uint8_t* tensor_bytes(const std::string& name) const;
    const uint8_t* tensor_bytes(const Fv51Tensor& t) const;
    int attn_bits(const std::string& key) const;

private:
    int fd_ = -1;
    uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    std::string format_;
    Inkling2Config config_;
    std::vector<Fv51Tensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::unordered_map<std::string, int> attn_bits_;
};

} // namespace neutralino
