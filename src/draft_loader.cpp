#include "draft_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

namespace neutralino {
namespace {

inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    return (v + a - 1u) & ~(a - 1u);
}

// Minimal JSON helpers for FEAG3M01 header parsing (no external dependency).
std::string json_str(const std::string& s, size_t pos, size_t end, const char* key) {
    std::string pat = std::string("\"") + key + "\"";
    size_t k = s.find(pat, pos);
    if (k == std::string::npos || k >= end) return {};
    k = s.find(':', k + pat.size());
    if (k == std::string::npos || k >= end) return {};
    size_t q0 = s.find('"', k + 1);
    if (q0 == std::string::npos || q0 >= end) return {};
    size_t q1 = s.find('"', q0 + 1);
    if (q1 == std::string::npos || q1 > end) return {};
    return s.substr(q0 + 1, q1 - q0 - 1);
}

uint64_t json_u64(const std::string& s, size_t pos, size_t end, const char* key, uint64_t def = 0) {
    std::string pat = std::string("\"") + key + "\"";
    size_t k = s.find(pat, pos);
    if (k == std::string::npos || k >= end) return def;
    k = s.find(':', k + pat.size());
    if (k == std::string::npos || k >= end) return def;
    ++k;
    while (k < end && (s[k] == ' ' || s[k] == '\t')) ++k;
    return std::strtoull(s.c_str() + k, nullptr, 10);
}

double json_f64(const std::string& s, size_t pos, size_t end, const char* key, double def = 0.0) {
    std::string pat = std::string("\"") + key + "\"";
    size_t k = s.find(pat, pos);
    if (k == std::string::npos || k >= end) return def;
    k = s.find(':', k + pat.size());
    if (k == std::string::npos || k >= end) return def;
    ++k;
    while (k < end && (s[k] == ' ' || s[k] == '\t')) ++k;
    return std::strtod(s.c_str() + k, nullptr);
}

std::vector<uint32_t> json_u32_arr(const std::string& s, size_t pos, size_t end, const char* key) {
    std::vector<uint32_t> out;
    std::string pat = std::string("\"") + key + "\"";
    size_t k = s.find(pat, pos);
    if (k == std::string::npos || k >= end) return out;
    size_t b0 = s.find('[', k + pat.size());
    if (b0 == std::string::npos || b0 >= end) return out;
    size_t b1 = s.find(']', b0);
    if (b1 == std::string::npos || b1 > end) return out;
    const char* p = s.c_str() + b0 + 1;
    const char* pe = s.c_str() + b1;
    while (p < pe) {
        while (p < pe && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\n')) ++p;
        if (p >= pe) break;
        char* nx = nullptr;
        unsigned long v = std::strtoul(p, &nx, 10);
        if (nx == p) break;
        out.push_back(static_cast<uint32_t>(v));
        p = nx;
    }
    return out;
}

struct EntryInfo {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct SlabUploader {
    VkContext& vk;
    VkDeviceSize align;
    std::vector<VkBufferHandle>& slabs;
    std::vector<uint8_t> cur;

    BufferSlice alloc_copy(const void* data, size_t nbytes) {
        const VkDeviceSize off = align_up(cur.size(), align);
        const VkDeviceSize range = align_up(nbytes, 4);
        cur.resize(static_cast<size_t>(off + range), 0);
        if (nbytes > 0) std::memcpy(cur.data() + off, data, nbytes);
        return { VK_NULL_HANDLE, off, range, 0 };
    }

    void finalize() {
        VkBufferHandle buf = vk.create_device_buffer(cur.size(), cur.data());
        slabs.push_back(buf);
    }
};

} // namespace

void DraftWeights::destroy(VkContext& vk) {
    for (auto& b : slabs) vk.destroy_buffer(b);
    slabs.clear();
}

bool load_draft_weights(const std::string& path,
                        const Fv51Weights& target_fv51,
                        const Inkling2Arch& target_arch,
                        VkContext& vk,
                        DraftWeights& out,
                        std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "Failed to open draft weights: " + path;
        return false;
    }
    char magic[8] {};
    uint64_t hdr_len = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || std::memcmp(magic, "FEAG3M01", 8) != 0 || hdr_len == 0 || hdr_len > (1u << 22)) {
        err = "Invalid FEAG3M01 header in draft weights: " + path;
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) {
        err = "Truncated FEAG3M01 header";
        return false;
    }

    // Parse config block
    size_t cfg_pos = hdr.find("\"config\"");
    size_t ent_pos = hdr.find("\"entries\"");
    if (cfg_pos == std::string::npos || ent_pos == std::string::npos) {
        err = "Missing config/entries in FEAG3M01 header";
        return false;
    }
    DraftConfig cfg;
    cfg.hidden = static_cast<uint32_t>(json_u64(hdr, cfg_pos, ent_pos, "hidden_size", 2304));
    cfg.inter = static_cast<uint32_t>(json_u64(hdr, cfg_pos, ent_pos, "intermediate_size", 9216));
    cfg.n_layers = static_cast<uint32_t>(json_u64(hdr, cfg_pos, ent_pos, "num_hidden_layers", 3));
    cfg.n_q_heads = static_cast<uint32_t>(json_u64(hdr, cfg_pos, ent_pos, "num_attention_heads", 24));
    cfg.n_kv_heads = static_cast<uint32_t>(json_u64(hdr, cfg_pos, ent_pos, "num_key_value_heads", 8));
    cfg.head_dim = static_cast<uint32_t>(json_u64(hdr, cfg_pos, ent_pos, "head_dim", 128));
    cfg.q_dim = cfg.n_q_heads * cfg.head_dim;
    cfg.kv_dim = cfg.n_kv_heads * cfg.head_dim;
    cfg.rms_norm_eps = static_cast<float>(json_f64(hdr, cfg_pos, ent_pos, "rms_norm_eps", 1e-6));
    cfg.rope_theta = static_cast<float>(json_f64(hdr, cfg_pos, ent_pos, "rope_theta", 1e6));
    cfg.softcap = static_cast<float>(json_f64(hdr, cfg_pos, ent_pos, "final_logit_softcapping", 30.0));
    auto lw_arr = json_u32_arr(hdr, cfg_pos, ent_pos, "layer_windows");
    for (size_t i = 0; i < 3 && i < lw_arr.size(); ++i) cfg.layer_windows[i] = lw_arr[i];
    if (cfg.n_layers != 3 || cfg.hidden != target_arch.hidden) {
        err = "Draft config mismatch with target model";
        return false;
    }

    // Parse entries map
    std::map<std::string, EntryInfo> entries;
    size_t p = hdr.find('[', ent_pos);
    while (p != std::string::npos) {
        size_t o0 = hdr.find('{', p);
        if (o0 == std::string::npos) break;
        size_t o1 = hdr.find('}', o0);
        if (o1 == std::string::npos) break;
        std::string name = json_str(hdr, o0, o1, "name");
        if (!name.empty()) {
            entries[name] = { json_u64(hdr, o0, o1, "offset"), json_u64(hdr, o0, o1, "nbytes") };
        }
        p = o1 + 1;
    }

    auto read_raw = [&](const std::string& name) -> std::vector<uint8_t> {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing draft tensor: " + name);
        std::vector<uint8_t> buf(static_cast<size_t>(it->second.nbytes));
        ifs.seekg(static_cast<std::streamoff>(it->second.offset));
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!ifs) throw std::runtime_error("Short read on draft tensor: " + name);
        return buf;
    };

    try {
        out.cfg = cfg;
        const VkDeviceSize align = 256u;
        std::vector<BufferSlice*> fixups;
        SlabUploader up { vk, align, out.slabs, {} };
        up.cur.reserve(140ULL << 20);
        auto add_slice = [&](const void* data, size_t nbytes, BufferSlice& dst) {
            dst = up.alloc_copy(data, nbytes);
            fixups.push_back(&dst);
        };
        auto upload = [&](const std::string& name, BufferSlice& dst) {
            auto b = read_raw(name);
            add_slice(b.data(), b.size(), dst);
        };

        // Load vocab_ids and build tier-grouped sub-vocab lists against target head.inv_perm.
        auto vids_b = read_raw("vocab_ids");
        const size_t n_sub = vids_b.size() / sizeof(int32_t);
        out.cfg.sub_vocab = static_cast<uint32_t>(n_sub);
        out.vocab_ids_host.resize(n_sub);
        std::memcpy(out.vocab_ids_host.data(), vids_b.data(), n_sub * sizeof(int32_t));

        const Fv51Tensor* ip = target_fv51.find("head.inv_perm");
        if (!ip) { err = "Target model missing head.inv_perm"; return false; }
        const uint32_t* tok_to_row = reinterpret_cast<const uint32_t*>(target_fv51.tensor_bytes(*ip));
        const uint32_t n1 = target_arch.head_n4;
        const uint32_t n2 = n1 + target_arch.head_n3;
        const uint32_t n3 = n2 + target_arch.head_nt;

        std::vector<uint32_t> trows[4], tsubs[4];
        for (size_t s = 0; s < n_sub; ++s) {
            const uint32_t tok = static_cast<uint32_t>(out.vocab_ids_host[s]);
            if (tok >= target_arch.unpadded_vocab) continue;
            const uint32_t r = tok_to_row[tok];
            if (r < n1)      { trows[1].push_back(r);      tsubs[1].push_back(static_cast<uint32_t>(s)); }
            else if (r < n2) { trows[2].push_back(r - n1); tsubs[2].push_back(static_cast<uint32_t>(s)); }
            else if (r < n3) { trows[3].push_back(r - n2); tsubs[3].push_back(static_cast<uint32_t>(s)); }
            else             { trows[0].push_back(r - n3); tsubs[0].push_back(static_cast<uint32_t>(s)); }
        }
        for (int t = 0; t < 4; ++t) {
            out.tier_counts[t] = static_cast<uint32_t>(trows[t].size());
            uint32_t z = 0;
            add_slice(trows[t].empty() ? &z : trows[t].data(), std::max<size_t>(1, trows[t].size()) * 4u, out.tier_rows[t]);
            add_slice(tsubs[t].empty() ? &z : tsubs[t].data(), std::max<size_t>(1, tsubs[t].size()) * 4u, out.tier_subs[t]);
        }

        // Pack tap_norm[0..3] and out_norm[in_df, E0..E2] contiguously for draft_fuse.comp.
        std::vector<uint8_t> tap_all, out_all;
        for (int i = 0; i < 4; ++i) {
            auto b = read_raw("tap_norm." + std::to_string(i));
            tap_all.insert(tap_all.end(), b.begin(), b.end());
        }
        add_slice(tap_all.data(), tap_all.size(), out.tap_norm_all);
        {
            auto b = read_raw("input_dflare_norm");
            add_slice(b.data(), b.size(), out.input_dflare_norm);
            out_all.insert(out_all.end(), b.begin(), b.end());
        }
        for (int li = 0; li < 3; ++li) {
            auto b = read_raw("E" + std::to_string(li) + ".dflare_norm");
            out_all.insert(out_all.end(), b.begin(), b.end());
        }
        add_slice(out_all.data(), out_all.size(), out.out_norm_all);

        upload("fuse_ch_weight", out.fuse_ch_weight);
        upload("rec_norm", out.rec_norm);
        upload("gate_tgt", out.gate_tgt);
        upload("gate_rec", out.gate_rec);
        upload("step_bias", out.step_bias);
        upload("norm.weight", out.final_norm_w);

        for (int li = 0; li < 3; ++li) {
            const std::string pfx = "E" + std::to_string(li) + ".";
            auto& L = out.layers[li];
            upload(pfx + "dflare_norm", L.dflare_norm);
            upload(pfx + "in_norm", L.in_norm);
            upload(pfx + "post_norm", L.post_norm);
            upload(pfx + "q_norm", L.q_norm);
            upload(pfx + "k_norm", L.k_norm);
            upload(pfx + "k_norm_ctx", L.k_norm_ctx);
            upload(pfx + "attn.q_proj.pay", L.q_pay);       upload(pfx + "attn.q_proj.sc", L.q_sc);
            upload(pfx + "attn.k_proj.pay", L.k_pay);       upload(pfx + "attn.k_proj.sc", L.k_sc);
            upload(pfx + "attn.v_proj.pay", L.v_pay);       upload(pfx + "attn.v_proj.sc", L.v_sc);
            upload(pfx + "attn.k_proj_ctx.pay", L.kc_pay);  upload(pfx + "attn.k_proj_ctx.sc", L.kc_sc);
            upload(pfx + "attn.v_proj_ctx.pay", L.vc_pay);  upload(pfx + "attn.v_proj_ctx.sc", L.vc_sc);
            upload(pfx + "attn.o_proj.pay", L.o_pay);       upload(pfx + "attn.o_proj.sc", L.o_sc);
            upload(pfx + "mlp.gate_proj.pay", L.gate_pay);  upload(pfx + "mlp.gate_proj.sc", L.gate_sc);
            upload(pfx + "mlp.up_proj.pay", L.up_pay);      upload(pfx + "mlp.up_proj.sc", L.up_sc);
            upload(pfx + "mlp.down_proj.pay", L.down_pay);  upload(pfx + "mlp.down_proj.sc", L.down_sc);
        }

        up.finalize();
        VkBuffer buf = out.slabs.back().buffer;
        for (BufferSlice* s : fixups) s->buffer = buf;

        std::printf("[DRAFT] Loaded FEAG3M01: %.1f MB | sub_vocab=%u (t0=%u t1=%u t2=%u t3=%u) | windows=[%u,%u,%u]\n",
                    double(out.slabs.back().size) / (1024.0 * 1024.0),
                    out.cfg.sub_vocab, out.tier_counts[0], out.tier_counts[1], out.tier_counts[2], out.tier_counts[3],
                    cfg.layer_windows[0], cfg.layer_windows[1], cfg.layer_windows[2]);
        return true;
    } catch (const std::exception& e) {
        out.destroy(vk);
        err = e.what();
        return false;
    }
}

} // namespace neutralino
