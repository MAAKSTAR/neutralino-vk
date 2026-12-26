#include "fv51_loader.hpp"
#include "mini_json.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace neutralino {

Fv51Weights::~Fv51Weights() {
    close();
}

void Fv51Weights::close() {
    if (mapped_ && file_size_ > 0) {
        munmap(mapped_, file_size_);
    }
    mapped_ = nullptr;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();
    index_.clear();
    attn_bits_.clear();
}

void Fv51Weights::open(const std::string& path) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("Failed to open weights file: " + path);
    }

    struct stat st {};
    if (fstat(fd_, &st) != 0 || st.st_size < 16) {
        close();
        throw std::runtime_error("Invalid weights file size: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);

    void* ptr = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        close();
        throw std::runtime_error("mmap failed for weights file: " + path);
    }
    mapped_ = static_cast<uint8_t*>(ptr);

    if (std::memcmp(mapped_, "FV51MAC1", 8) != 0) {
        close();
        throw std::runtime_error("Invalid magic bytes: expected FV51MAC1");
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_ + 8, sizeof(uint64_t));
    if (16 + header_len > file_size_) {
        close();
        throw std::runtime_error("Truncated FV51MAC1 header");
    }

    std::string_view hdr_json(reinterpret_cast<const char*>(mapped_ + 16), static_cast<size_t>(header_len));
    mini_json::Value root = mini_json::parse(hdr_json);

    if (root.contains("format")) {
        format_ = root.at("format").as_string();
    }

    if (root.contains("config")) {
        const auto& cfg = root.at("config");
        if (cfg.contains("eos_token_id")) config_.eos_token_id = static_cast<int>(cfg.at("eos_token_id").as_i64());
        if (cfg.contains("text_config")) {
            const auto& tc = cfg.at("text_config");
            auto read_int = [&](const char* k, int& dst) {
                if (tc.contains(k)) dst = static_cast<int>(tc.at(k).as_i64());
            };
            auto read_flt = [&](const char* k, float& dst) {
                if (tc.contains(k)) dst = static_cast<float>(tc.at(k).as_double());
            };
            read_int("hidden_size", config_.hidden_size);
            read_int("num_hidden_layers", config_.num_hidden_layers);
            read_int("vocab_size", config_.vocab_size);
            read_int("unpadded_vocab_size", config_.unpadded_vocab_size);
            read_int("num_attention_heads", config_.num_attention_heads);
            read_int("num_key_value_heads", config_.num_key_value_heads);
            read_int("head_dim", config_.head_dim);
            read_int("d_rel", config_.d_rel);
            read_int("rel_extent", config_.rel_extent);
            read_int("sliding_window_size", config_.sliding_window_size);
            read_int("sconv_kernel_size", config_.sconv_kernel_size);
            read_int("n_routed_experts", config_.n_routed_experts);
            read_int("num_experts_per_tok", config_.num_experts_per_tok);
            read_int("intermediate_size", config_.intermediate_size);
            read_flt("rms_norm_eps", config_.rms_norm_eps);
            read_flt("mlp_gate_softcap", config_.mlp_gate_softcap);
            read_flt("mlp_up_softcap", config_.mlp_up_softcap);
            read_flt("route_scale", config_.route_scale);
            read_flt("final_logit_softcapping", config_.final_logit_softcapping);
            if (tc.contains("loop_config")) {
                const auto& lc = tc.at("loop_config");
                if (lc.contains("core_start")) config_.core_start = static_cast<int>(lc.at("core_start").as_i64());
                if (lc.contains("core_end")) config_.core_end = static_cast<int>(lc.at("core_end").as_i64());
                if (lc.contains("num_passes")) config_.num_passes = static_cast<int>(lc.at("num_passes").as_i64());
            }
        }
    }

    if (root.contains("attn_bits") && root.at("attn_bits").is_object()) {
        for (const auto& [k, v] : root.at("attn_bits").as_object()) {
            attn_bits_[k] = static_cast<int>(v.as_i64());
        }
    }

    const auto& entries = root.at("entries").as_array();
    tensors_.reserve(entries.size());
    for (const auto& item : entries) {
        Fv51Tensor t;
        t.name = item.at("name").as_string();
        t.offset = item.at("offset").as_u64();
        t.nbytes = item.at("nbytes").as_u64();
        t.dtype = item.at("dtype").as_string();
        if (item.contains("shape") && item.at("shape").is_array()) {
            for (const auto& dim : item.at("shape").as_array()) {
                t.shape.push_back(dim.as_i64());
            }
        }
        if (t.offset + t.nbytes > file_size_) {
            close();
            throw std::runtime_error("Tensor exceeds file size: " + t.name);
        }
        index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }
}

const Fv51Tensor* Fv51Weights::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* Fv51Weights::tensor_bytes(const std::string& name) const {
    const auto* t = find(name);
    return t ? tensor_bytes(*t) : nullptr;
}

const uint8_t* Fv51Weights::tensor_bytes(const Fv51Tensor& t) const {
    return mapped_ ? mapped_ + t.offset : nullptr;
}

int Fv51Weights::attn_bits(const std::string& key) const {
    auto it = attn_bits_.find(key);
    return it == attn_bits_.end() ? 4 : it->second;
}

} // namespace neutralino
