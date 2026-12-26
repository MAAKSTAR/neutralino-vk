#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace neutralino {
namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) { out.push_back(static_cast<char>(cp)); return; }
    if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); }
    else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    }
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
}

uint32_t decode_utf8(std::string_view s, size_t pos, size_t& len) {
    const uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80) { len = 1; return c0; }
    size_t n = (c0 & 0xE0) == 0xC0 ? 2 : (c0 & 0xF0) == 0xE0 ? 3 : (c0 & 0xF8) == 0xF0 ? 4 : 0;
    if (n && pos + n <= s.size()) {
        uint32_t cp = c0 & (0x7Fu >> n);
        bool ok = true;
        for (size_t i = 1; i < n; ++i) {
            uint8_t ci = static_cast<uint8_t>(s[pos + i]);
            if ((ci & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (ci & 0x3Fu);
        }
        if (ok) { len = n; return cp; }
    }
    len = 1;
    return 0xFFFD;
}

std::string bytelevel_to_raw(std::string_view bl) {
    static const auto u2b = []() {
        std::vector<int16_t> t(512, -1);
        bool used[256] = {};
        auto mark = [&](int b) { used[b] = true; t[b] = static_cast<int16_t>(b); };
        for (int b = '!'; b <= '~'; ++b) mark(b);
        for (int b = 0xA1; b <= 0xAC; ++b) mark(b);
        for (int b = 0xAE; b <= 0xFF; ++b) mark(b);
        int extra = 256;
        for (int b = 0; b < 256; ++b) if (!used[b]) t[extra++] = static_cast<int16_t>(b);
        return t;
    }();
    std::string out;
    out.reserve(bl.size());
    for (size_t i = 0, clen = 0; i < bl.size(); i += clen) {
        uint32_t cp = decode_utf8(bl, i, clen);
        if (cp < 512 && u2b[cp] >= 0) out.push_back(static_cast<char>(u2b[cp]));
        else out.append(bl.data() + i, clen);
    }
    return out;
}

enum CharCat : uint8_t { CAT_OTHER = 0, CAT_WS, CAT_NUM, CAT_UPPER, CAT_LOWER, CAT_BOTH };
inline bool is_upper(CharCat c) { return c == CAT_UPPER || c == CAT_BOTH; }
inline bool is_lower(CharCat c) { return c == CAT_LOWER || c == CAT_BOTH; }
inline bool is_letter(CharCat c) { return c >= CAT_UPPER; }

CharCat classify_cp(uint32_t cp) {
    if (cp < 128) {
        if (cp >= 'A' && cp <= 'Z') return CAT_UPPER;
        if (cp >= 'a' && cp <= 'z') return CAT_LOWER;
        if (cp >= '0' && cp <= '9') return CAT_NUM;
        return (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f')
               ? CAT_WS : CAT_OTHER;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return CAT_WS;
    if ((cp >= 0x300 && cp <= 0x36F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE20 && cp <= 0xFE2F)) return CAT_BOTH;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE) ||
        (cp >= 0x660 && cp <= 0x669) || (cp >= 0x6F0 && cp <= 0x6F9) ||
        (cp >= 0x966 && cp <= 0x96F) || (cp >= 0xFF10 && cp <= 0xFF19)) return CAT_NUM;
    if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE) ||
        (cp >= 0x391 && cp <= 0x3A9) || (cp >= 0x400 && cp <= 0x42F)) return CAT_UPPER;
    if (cp == 0xB5 || (cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF) ||
        (cp >= 0x3B1 && cp <= 0x3C9) || (cp >= 0x430 && cp <= 0x45F)) return CAT_LOWER;
    if (cp >= 0x100 && cp <= 0x24F) return (cp & 1) ? CAT_LOWER : CAT_UPPER;
    if ((cp >= 0x590 && cp <= 0x6FF) || (cp >= 0x900 && cp <= 0xEFF) ||
        (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x20000 && cp <= 0x2CEAF)) return CAT_BOTH;
    return CAT_OTHER;
}

size_t match_contraction(std::string_view s, size_t pos) {
    if (pos + 2 > s.size() || s[pos] != '\'') return 0;
    auto low = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
    char c1 = low(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 3 <= s.size()) {
        char c2 = low(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

class FastJson {
    std::string_view s_;
    size_t pos_ = 0;
public:
    explicit FastJson(std::string_view s) : s_(s) {}
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    char get() {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF in tokenizer.json");
        return s_[pos_++];
    }
    void expect(char c) {
        skip_ws();
        if (get() != c) throw std::runtime_error(std::string("Expected '") + c + "' in tokenizer.json");
    }
    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v = (v << 4) | static_cast<uint32_t>(
                c <= '9' ? c - '0' : (c <= 'F' ? c - 'A' + 10 : c - 'a' + 10));
        }
        return v;
    }
    void read_string(std::string& out) {
        out.clear(); expect('"');
        size_t run = pos_;
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == '"') { out.append(s_.data() + run, pos_ - run); ++pos_; return; }
            if (c != '\\') { ++pos_; continue; }
            out.append(s_.data() + run, pos_ - run);
            char e = (++pos_, get());
            if (e == 'u') {
                uint32_t cp = parse_hex4();
                if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                    pos_ += 2;
                    uint32_t lo = parse_hex4();
                    if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                }
                append_utf8(out, cp);
            } else {
                out.push_back(e == 'b' ? '\b' : e == 'f' ? '\f' : e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : e);
            }
            run = pos_;
        }
        throw std::runtime_error("Unterminated string in tokenizer.json");
    }
    int64_t read_int() {
        skip_ws();
        bool neg = (peek() == '-') && (++pos_, true);
        int64_t v = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') v = v * 10 + (s_[pos_++] - '0');
        return neg ? -v : v;
    }
    bool read_bool() {
        skip_ws();
        if (s_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
        if (s_.substr(pos_, 5) == "false") { pos_ += 5; return false; }
        throw std::runtime_error("Expected boolean in tokenizer.json");
    }
    template <typename Fn> void for_each_object(std::string& key, Fn&& fn) {
        expect('{'); skip_ws(); if (peek() == '}') { ++pos_; return; }
        for (;;) { read_string(key); expect(':'); fn(key); skip_ws(); char d = get(); if (d == '}') return; if (d != ',') throw std::runtime_error("Expected ','"); }
    }
    template <typename Fn> void for_each_array(Fn&& fn) {
        expect('['); skip_ws(); if (peek() == ']') { ++pos_; return; }
        for (;;) { fn(); skip_ws(); char d = get(); if (d == ']') return; if (d != ',') throw std::runtime_error("Expected ','"); }
    }
    void skip_value() {
        skip_ws(); char c = peek();
        if (c == '"') { for (++pos_; pos_ < s_.size();) { char ch = s_[pos_++]; if (ch == '\\' && pos_ < s_.size()) ++pos_; else if (ch == '"') return; } }
        else if (c == '{' || c == '[') {
            char close = (c == '{') ? '}' : ']'; ++pos_; skip_ws(); if (peek() == close) { ++pos_; return; }
            for (;;) { if (c == '{') { skip_value(); expect(':'); } skip_value(); skip_ws(); char d = get(); if (d == close) return; if (d != ',') throw std::runtime_error("Expected ','"); }
        } else while (pos_ < s_.size() && std::strchr(",}] \t\n\r", s_[pos_]) == nullptr) ++pos_;
    }
};

inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    return k ^ (k >> 33);
}

} // namespace

void Tokenizer::FlatMergeMap::init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2) cap <<= 1;
    slots.assign(cap, Slot{});
    mask = cap - 1;
}

void Tokenizer::FlatMergeMap::insert(uint32_t l, uint32_t r, uint32_t rank, uint32_t merged) {
    uint64_t key = (static_cast<uint64_t>(l) << 32) | r;
    size_t idx = static_cast<size_t>(mix64(key)) & mask;
    while (slots[idx].rank != UINT32_MAX) {
        if (slots[idx].key == key) return;
        idx = (idx + 1) & mask;
    }
    slots[idx] = Slot{key, rank, merged};
}

bool Tokenizer::FlatMergeMap::find(uint32_t l, uint32_t r, uint32_t& rank, uint32_t& merged) const {
    if (slots.empty()) return false;
    uint64_t key = (static_cast<uint64_t>(l) << 32) | r;
    size_t idx = static_cast<size_t>(mix64(key)) & mask;
    while (slots[idx].rank != UINT32_MAX) {
        if (slots[idx].key == key) { rank = slots[idx].rank; merged = slots[idx].merged_id; return true; }
        idx = (idx + 1) & mask;
    }
    return false;
}

bool Tokenizer::load(const std::string& path, std::string* err) {
    try {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open tokenizer: " + path);
        std::streamsize sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::string buf(static_cast<size_t>(sz), '\0');
        if (!ifs.read(buf.data(), sz)) throw std::runtime_error("Failed to read tokenizer: " + path);

        loaded_ = false;
        added_tokens_.clear(); added_to_id_.clear(); raw_to_id_.clear();
        id_to_bytes_.clear(); id_is_special_.clear();
        for (auto& b : added_by_first_byte_) b.clear();
        std::fill(std::begin(byte_to_token_id_), std::end(byte_to_token_id_), 0u);
        merge_count_ = 0; base_vocab_size_ = 0;

        std::unordered_map<std::string, uint32_t> bl_to_id;
        bl_to_id.reserve(262144);
        std::vector<std::pair<std::string, std::string>> pending_merges;
        pending_merges.reserve(450000);

        FastJson js(buf);
        std::string k0, k1, k2, a, b;
        auto parse_added = [&]() {
            AddedToken at;
            js.for_each_object(k1, [&](const std::string& f) {
                if (f == "id") at.id = static_cast<int32_t>(js.read_int());
                else if (f == "content") js.read_string(at.content);
                else if (f == "special") at.special = js.read_bool();
                else if (f == "lstrip") at.lstrip = js.read_bool();
                else if (f == "rstrip") at.rstrip = js.read_bool();
                else if (f == "single_word") at.single_word = js.read_bool();
                else if (f == "normalized") at.normalized = js.read_bool();
                else js.skip_value();
            });
            added_tokens_.push_back(std::move(at));
        };
        auto parse_merge = [&]() {
            js.skip_ws();
            if (js.peek() == '[') { js.get(); js.read_string(a); js.expect(','); js.read_string(b); js.expect(']'); }
            else { js.read_string(a); size_t sp = a.find(' '); b = (sp != std::string::npos) ? a.substr(sp + 1) : ""; if (sp != std::string::npos) a.resize(sp); }
            pending_merges.emplace_back(std::move(a), std::move(b));
        };
        js.for_each_object(k0, [&](const std::string& top) {
            if (top == "added_tokens") js.for_each_array(parse_added);
            else if (top == "model") js.for_each_object(k1, [&](const std::string& mf) {
                if (mf == "ignore_merges") ignore_merges_ = js.read_bool();
                else if (mf == "vocab") js.for_each_object(k2, [&](const std::string& tok) {
                    uint32_t id = static_cast<uint32_t>(js.read_int());
                    bl_to_id.emplace(tok, id);
                    if (id + 1 > base_vocab_size_) base_vocab_size_ = id + 1;
                });
                else if (mf == "merges") js.for_each_array(parse_merge);
                else js.skip_value();
            });
            else js.skip_value();
        });

        size_t total = base_vocab_size_;
        for (const auto& at : added_tokens_)
            if (at.id >= 0 && static_cast<size_t>(at.id) + 1 > total) total = static_cast<size_t>(at.id) + 1;
        id_to_bytes_.resize(total);
        id_is_special_.assign(total, 0);
        raw_to_id_.reserve(base_vocab_size_ * 2);

        for (const auto& [bl, id] : bl_to_id) {
            std::string raw = bytelevel_to_raw(bl);
            if (raw.size() == 1) byte_to_token_id_[static_cast<uint8_t>(raw[0])] = id;
            raw_to_id_.emplace(raw, id);
            id_to_bytes_[id] = std::move(raw);
        }

        merges_.init(pending_merges.size());
        std::string merged;
        merged.reserve(64);
        for (uint32_t rank = 0; rank < static_cast<uint32_t>(pending_merges.size()); ++rank) {
            const auto& [la, rb] = pending_merges[rank];
            auto ia = bl_to_id.find(la), ib = bl_to_id.find(rb);
            if (ia == bl_to_id.end() || ib == bl_to_id.end()) continue;
            merged.assign(la).append(rb);
            auto im = bl_to_id.find(merged);
            if (im == bl_to_id.end()) continue;
            merges_.insert(ia->second, ib->second, rank, im->second);
            ++merge_count_;
        }

        for (size_t i = 0; i < added_tokens_.size(); ++i) {
            const auto& at = added_tokens_[i];
            if (at.id < 0) continue;
            id_to_bytes_[static_cast<size_t>(at.id)] = at.content;
            id_is_special_[static_cast<size_t>(at.id)] = at.special ? 1 : 0;
            added_to_id_[at.content] = at.id;
            if (!at.content.empty()) added_by_first_byte_[static_cast<uint8_t>(at.content[0])].push_back(i);
        }
        for (auto& bucket : added_by_first_byte_)
            std::sort(bucket.begin(), bucket.end(), [&](size_t x, size_t y) {
                return added_tokens_[x].content.size() > added_tokens_[y].content.size();
            });
        if (auto it = added_to_id_.find("<|content_model_end_sampling|>"); it != added_to_id_.end()) eos_token_id_ = it->second;
        if (auto it = added_to_id_.find("<|begin_of_text|>"); it != added_to_id_.end()) bos_token_id_ = it->second;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

size_t Tokenizer::match_added_token(std::string_view text, size_t pos, int32_t& out_id) const {
    for (size_t idx : added_by_first_byte_[static_cast<uint8_t>(text[pos])]) {
        const auto& t = added_tokens_[idx];
        if (pos + t.content.size() <= text.size() &&
            std::memcmp(text.data() + pos, t.content.data(), t.content.size()) == 0) {
            out_id = t.id;
            return t.content.size();
        }
    }
    return 0;
}

void Tokenizer::bpe_encode_piece(std::string_view raw, std::vector<int32_t>& out) const {
    if (raw.empty()) return;
    if (raw.size() == 1) { out.push_back(static_cast<int32_t>(byte_to_token_id_[static_cast<uint8_t>(raw[0])])); return; }
    if (ignore_merges_) {
        if (auto it = raw_to_id_.find(std::string(raw)); it != raw_to_id_.end()) {
            out.push_back(static_cast<int32_t>(it->second)); return;
        }
    }
    const size_t n = raw.size();
    struct Node { uint32_t id; int32_t prev, next; bool alive; };
    struct Cand {
        uint32_t rank, merged; int32_t l, r; uint32_t lid, rid;
        bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : l > o.l; }
    };
    std::vector<Node> nodes(n);
    for (size_t i = 0; i < n; ++i)
        nodes[i] = Node{byte_to_token_id_[static_cast<uint8_t>(raw[i])],
                        static_cast<int32_t>(i) - 1, (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1, true};
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    auto push = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        uint32_t rank = 0, merged = 0;
        if (merges_.find(nodes[l].id, nodes[r].id, rank, merged))
            pq.push(Cand{rank, merged, l, r, nodes[l].id, nodes[r].id});
    };
    for (size_t i = 0; i + 1 < n; ++i) push(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
    while (!pq.empty()) {
        Cand c = pq.top(); pq.pop();
        if (!nodes[c.l].alive || !nodes[c.r].alive || nodes[c.l].next != c.r ||
            nodes[c.l].id != c.lid || nodes[c.r].id != c.rid) continue;
        nodes[c.l].id = c.merged; nodes[c.r].alive = false;
        int32_t nr = nodes[c.r].next;
        nodes[c.l].next = nr;
        if (nr >= 0) nodes[nr].prev = c.l;
        push(nodes[c.l].prev, c.l); push(c.l, nr);
    }
    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) out.push_back(static_cast<int32_t>(nodes[cur].id));
}

void Tokenizer::pretokenize_and_encode(std::string_view s, std::vector<int32_t>& out) const {
    const size_t n = s.size();
    auto cat_at = [&](size_t p, size_t& len) { return classify_cp(decode_utf8(s, p, len)); };
    for (size_t pos = 0; pos < n;) {
        size_t l0 = 0, l = 0, end = 0;
        uint32_t cp0 = decode_utf8(s, pos, l0);
        CharCat c0 = classify_cp(cp0);
        auto try_word = [&](bool alt1) -> size_t {
            size_t p = pos;
            if (cp0 != '\r' && cp0 != '\n' && !is_letter(c0) && c0 != CAT_NUM) p += l0;
            if (p >= n) return 0;
            if (alt1) {
                size_t q = p;
                while (q < n && is_upper(cat_at(q, l))) q += l;
                while (true) {
                    size_t r = q;
                    while (r < n && is_lower(cat_at(r, l))) r += l;
                    if (r > q) return r + match_contraction(s, r);
                    if (q == p) return 0;
                    for (--q; q > p && (static_cast<uint8_t>(s[q]) & 0xC0) == 0x80; --q) {}
                }
            }
            size_t st = p;
            while (p < n && is_upper(cat_at(p, l))) p += l;
            if (p == st) return 0;
            while (p < n && is_lower(cat_at(p, l))) p += l;
            return p + match_contraction(s, p);
        };
        if ((end = try_word(true)) > pos || (end = try_word(false)) > pos) {
            bpe_encode_piece(s.substr(pos, end - pos), out); pos = end; continue;
        }
        if (c0 == CAT_NUM) {
            size_t p = pos + l0;
            for (int k = 1; k < 3 && p < n && cat_at(p, l) == CAT_NUM; ++k) p += l;
            bpe_encode_piece(s.substr(pos, p - pos), out); pos = p; continue;
        }
        size_t p = (cp0 == ' ') ? pos + 1 : pos, ps = p;
        while (p < n) { CharCat cc = cat_at(p, l); if (cc == CAT_WS || is_letter(cc) || cc == CAT_NUM) break; p += l; }
        if (p > ps) { while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p; bpe_encode_piece(s.substr(pos, p - pos), out); pos = p; continue; }
        if (c0 == CAT_WS) {
            size_t q = pos, last_nl = 0;
            while (q < n) { uint32_t cp = decode_utf8(s, q, l); if (classify_cp(cp) != CAT_WS) break; q += l; if (cp == '\r' || cp == '\n') last_nl = q; }
            if (last_nl > pos) end = last_nl;
            else if (q < n) { size_t prev = q - 1; while (prev > pos && (static_cast<uint8_t>(s[prev]) & 0xC0) == 0x80) --prev; end = (prev > pos) ? prev : q; }
            else end = q;
            bpe_encode_piece(s.substr(pos, end - pos), out); pos = end; continue;
        }
        bpe_encode_piece(s.substr(pos, l0), out); pos += l0;
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;
    out.reserve(text.size() / 3 + 4);
    if (!parse_special) { pretokenize_and_encode(text, out); return out; }
    size_t pos = 0, seg = 0;
    while (pos < text.size()) {
        int32_t sp_id = -1;
        size_t mlen = match_added_token(text, pos, sp_id);
        if (mlen > 0) {
            if (pos > seg) pretokenize_and_encode(text.substr(seg, pos - seg), out);
            out.push_back(sp_id); pos += mlen; seg = pos;
        } else ++pos;
    }
    if (text.size() > seg) pretokenize_and_encode(text.substr(seg), out);
    return out;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return {};
    return (skip_special_tokens && id_is_special_[static_cast<size_t>(id)]) ? std::string{} : id_to_bytes_[static_cast<size_t>(id)];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int32_t id : ids) out.append(decode_token(id, skip_special_tokens));
    return out;
}

int32_t Tokenizer::token_id(std::string_view text) const {
    std::string s(text);
    if (auto it = added_to_id_.find(s); it != added_to_id_.end()) return it->second;
    if (auto it = raw_to_id_.find(s); it != raw_to_id_.end()) return static_cast<int32_t>(it->second);
    return -1;
}

bool Tokenizer::is_special_token(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < id_is_special_.size() &&
           id_is_special_[static_cast<size_t>(id)] != 0;
}

} // namespace neutralino
