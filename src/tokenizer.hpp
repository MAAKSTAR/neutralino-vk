#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace neutralino {

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
    bool normalized = false;
};

/**
 * Zero-dependency C++17 ByteLevel BPE tokenizer for FV51 tokenizer.json.
 * Uses a streaming JSON loader and flat open-addressing merge table for fast startup.
 */
class Tokenizer {
public:
    Tokenizer() = default;

    bool load(const std::string& tokenizer_json_path, std::string* err = nullptr);
    bool is_loaded() const { return loaded_; }

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    size_t vocab_size() const { return id_to_bytes_.size(); }
    size_t base_vocab_size() const { return base_vocab_size_; }
    size_t added_token_count() const { return added_tokens_.size(); }
    size_t merge_count() const { return merge_count_; }

    int32_t eos_token_id() const { return eos_token_id_; }
    int32_t bos_token_id() const { return bos_token_id_; }
    int32_t token_id(std::string_view text) const;
    bool is_special_token(int32_t id) const;

private:
    struct FlatMergeMap {
        struct Slot {
            uint64_t key = 0; // (left_id << 32) | right_id
            uint32_t rank = UINT32_MAX;
            uint32_t merged_id = 0;
        };
        std::vector<Slot> slots;
        size_t mask = 0;

        void init(size_t expected_entries);
        void insert(uint32_t left, uint32_t right, uint32_t rank, uint32_t merged);
        bool find(uint32_t left, uint32_t right, uint32_t& out_rank, uint32_t& out_merged) const;
    };

    void bpe_encode_piece(std::string_view raw, std::vector<int32_t>& out) const;
    void pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const;
    size_t match_added_token(std::string_view text, size_t pos, int32_t& out_id) const;

    bool loaded_ = false;
    bool ignore_merges_ = true;
    size_t base_vocab_size_ = 0;
    size_t merge_count_ = 0;
    int32_t eos_token_id_ = 200006;
    int32_t bos_token_id_ = 200028;

    uint32_t byte_to_token_id_[256] = {};
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t> id_is_special_;
    std::unordered_map<std::string, uint32_t> raw_to_id_;
    std::unordered_map<std::string, int32_t> added_to_id_;
    std::vector<AddedToken> added_tokens_;
    std::vector<size_t> added_by_first_byte_[256];
    FlatMergeMap merges_;
};

} // namespace neutralino
