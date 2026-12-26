#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace neutralino {

inline std::string escape_json(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.95f;
    int32_t top_k = 40;
    float min_p = 0.0f;
    float typical_p = 1.0f;
    float dynatemp_range = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int32_t repeat_last_n = 64;
};

inline uint32_t sample_from_topk64(
    const uint32_t* packed_pairs, // 64 x (floatBitsToUint(val), id)
    uint32_t n_pairs,
    const SamplingParams& sp,
    std::mt19937& rng,
    const uint32_t* recent_ids = nullptr,
    size_t recent_count = 0) {
    if (n_pairs == 0) return 0;
    uint32_t k = (sp.top_k > 0 && static_cast<uint32_t>(sp.top_k) < n_pairs)
        ? static_cast<uint32_t>(sp.top_k) : n_pairs;
    auto val_at = [&](uint32_t i) -> float {
        float v = 0.0f;
        std::memcpy(&v, packed_pairs + i * 2u, sizeof(float));
        return v;
    };

    float vals[64];
    uint32_t ids[64];
    for (uint32_t i = 0; i < k; ++i) {
        vals[i] = val_at(i);
        ids[i] = packed_pairs[i * 2u + 1u];
    }
    const bool has_pen = (sp.repeat_penalty > 1.0f + 1e-4f) ||
                         (std::fabs(sp.presence_penalty) > 1e-4f) ||
                         (std::fabs(sp.frequency_penalty) > 1e-4f);
    if (has_pen && recent_ids && recent_count > 0 && sp.repeat_last_n != 0) {
        const size_t win = (sp.repeat_last_n > 0)
            ? std::min<size_t>(recent_count, static_cast<size_t>(sp.repeat_last_n))
            : recent_count;
        const size_t start = recent_count - win;
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t cnt = 0;
            for (size_t j = start; j < recent_count; ++j) {
                if (recent_ids[j] == ids[i]) ++cnt;
            }
            if (cnt > 0) {
                if (sp.repeat_penalty > 1.0f + 1e-4f) {
                    vals[i] = (vals[i] > 0.0f) ? (vals[i] / sp.repeat_penalty) : (vals[i] * sp.repeat_penalty);
                }
                vals[i] -= sp.presence_penalty + sp.frequency_penalty * float(cnt);
            }
        }
        for (uint32_t i = 0; i + 1 < k; ++i) {
            for (uint32_t j = i + 1; j < k; ++j) {
                if (vals[j] > vals[i]) {
                    std::swap(vals[i], vals[j]);
                    std::swap(ids[i], ids[j]);
                }
            }
        }
    }
    if (sp.temperature <= 1e-5f) return ids[0];

    float eff_temp = sp.temperature;
    const float max_l = vals[0];
    float probs[64];
    if (sp.dynatemp_range > 1e-4f && k > 1) {
        float s0 = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            probs[i] = std::isfinite(vals[i]) ? std::exp(vals[i] - max_l) : 0.0f;
            s0 += probs[i];
        }
        if (s0 > 0.0f) {
            float ent = 0.0f;
            for (uint32_t i = 0; i < k; ++i) {
                float p = probs[i] / s0;
                if (p > 1e-12f) ent -= p * std::log(p);
            }
            const float norm_ent = std::clamp(ent / std::log(float(k)), 0.0f, 1.0f);
            eff_temp = std::max(1e-4f, sp.temperature + sp.dynatemp_range * (norm_ent * 2.0f - 1.0f));
        }
    }

    const float inv_t = 1.0f / eff_temp;
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        float p = std::isfinite(vals[i]) ? std::exp((vals[i] - max_l) * inv_t) : 0.0f;
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f) return ids[0];
    for (uint32_t i = 0; i < k; ++i) probs[i] /= sum;

    if (sp.typical_p > 0.0f && sp.typical_p < 1.0f && k > 1) {
        float ent = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            if (probs[i] > 1e-12f) ent -= probs[i] * std::log(probs[i]);
        }
        uint32_t order[64];
        float diff[64];
        for (uint32_t i = 0; i < k; ++i) {
            order[i] = i;
            diff[i] = std::fabs((probs[i] > 1e-12f ? -std::log(probs[i]) : 1e6f) - ent);
        }
        std::sort(order, order + k, [&](uint32_t a, uint32_t b) { return diff[a] < diff[b]; });
        float cum = 0.0f;
        uint32_t keep = 0;
        float t_probs[64]; uint32_t t_ids[64];
        for (uint32_t i = 0; i < k; ++i) {
            uint32_t idx = order[i];
            t_probs[i] = probs[idx]; t_ids[i] = ids[idx];
            cum += probs[idx]; keep = i + 1;
            if (cum >= sp.typical_p) break;
        }
        k = keep;
        for (uint32_t i = 0; i < k; ++i) { probs[i] = t_probs[i] / cum; ids[i] = t_ids[i]; }
    }

    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const float thresh = probs[0] * sp.min_p;
        float s_mp = 0.0f;
        uint32_t keep = 0;
        for (uint32_t i = 0; i < k; ++i) {
            if (i == 0 || probs[i] >= thresh) { s_mp += probs[i]; keep = i + 1; }
            else break;
        }
        k = keep;
        if (s_mp > 0.0f) for (uint32_t i = 0; i < k; ++i) probs[i] /= s_mp;
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        uint32_t keep = 0;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        k = keep;
        float s2 = 0.0f;
        for (uint32_t i = 0; i < k; ++i) s2 += probs[i];
        if (s2 > 0.0f) for (uint32_t i = 0; i < k; ++i) probs[i] /= s2;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        acc += probs[i];
        if (r <= acc) return ids[i];
    }
    return ids[k - 1u];
}

inline uint32_t sample_token(
    const float* logits,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    int32_t top_k,
    std::mt19937& rng) {
    if (temperature <= 1e-5f) {
        uint32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    uint32_t k = (top_k > 0 && static_cast<uint32_t>(top_k) < vocab_size)
        ? static_cast<uint32_t>(top_k) : std::min<uint32_t>(vocab_size, 64u);
    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        float v = logits[i];
        if (std::isfinite(v)) cand.emplace_back(v, i);
    }
    if (cand.empty()) return 0;
    if (k > cand.size()) k = static_cast<uint32_t>(cand.size());
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);

    const float max_l = cand[0].first;
    const float inv_t = 1.0f / temperature;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        float p = std::exp((cand[i].first - max_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f) return cand[0].second;
    for (float& p : probs) p /= sum;

    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        uint32_t keep = 0;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        probs.resize(keep);
        float s2 = 0.0f;
        for (float p : probs) s2 += p;
        for (float& p : probs) p /= s2;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float acc = 0.0f;
    for (uint32_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return cand[i].second;
    }
    return cand[probs.size() - 1].second;
}

} // namespace neutralino
