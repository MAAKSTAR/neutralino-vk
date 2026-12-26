#pragma once

#include "batch_forward.hpp"
#include "draft_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <vector>

namespace neutralino {

struct DraftSpecStats {
    uint64_t cycles = 0;
    uint64_t fallbacks = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double ingest_ms = 0.0;
};

// Single lossless speculative verify step using the EAGLE-3 v2 / DFlare draft head
// and the fast B<=4 target batch path. Only enabled for greedy decoding (exact output!).
// If p0_min > 0 and draft step-0 top-1 softmax probability < p0_min, returns false so the
// caller runs the fast B=1 target path (~26.9 ms) instead of wasting a 47-66 ms verify.
inline bool try_draft_verify_step(
    BatchRunner& batch,
    DraftRunner& draft,
    uint32_t cur_tok,
    uint32_t& pos,
    uint32_t max_remaining,
    uint32_t max_seq_cap,
    uint32_t max_draft,
    uint32_t gate_mode,
    float p0_min,
    std::vector<uint32_t>& out_tokens,
    double& dec_ms,
    DraftSpecStats* stats,
    const std::function<bool(uint32_t)>& is_stop_fn) {
    out_tokens.clear();
    if (max_remaining <= 1u || pos + 2u >= max_seq_cap || max_draft == 0u) return false;
    const uint32_t m_take = std::min<uint32_t>(
        std::min<uint32_t>(max_draft, BatchRunner::kMaxLogitBatch - 1u),
        std::min<uint32_t>(max_remaining - 1u, max_seq_cap - pos - 2u));
    if (m_take == 0u) return false;

    static const float env_p0 = []() {
        const char* e = std::getenv("NEUTRALINO_DRAFT_P0");
        return (e && e[0]) ? std::strtof(e, nullptr) : -1.0f;
    }();
    static const float env_pk = []() {
        const char* e = std::getenv("NEUTRALINO_DRAFT_PK");
        return (e && e[0]) ? std::strtof(e, nullptr) : -1.0f;
    }();
    static const int env_skip_adv = []() {
        const char* e = std::getenv("NEUTRALINO_DRAFT_SKIP_ADV");
        if (!e || !e[0]) return -1;
        return (e[0] == '1') ? 1 : 0;
    }();
    const bool skip_adv = (env_skip_adv >= 0) ? (env_skip_adv == 1) : (gate_mode == 1u);
    const float eff_p0 = (env_p0 >= 0.0f) ? env_p0 : p0_min;
    const float eff_pk = (env_pk >= 0.0f) ? env_pk : (eff_p0 > 0.0f ? 0.45f : 0.0f);

    const uint32_t ctx_end = pos; // target taps up to pos-1 are already ingested!
    std::vector<uint32_t> proposed;
    proposed.reserve(m_take);
    double d_ms = 0.0;
    uint32_t in_tok = cur_tok;
    for (uint32_t k = 0; k < m_take; ++k) {
        const uint32_t d = draft.step_draft(in_tok, (pos - 1u) + k, ctx_end, k == 0u, true, gate_mode, &d_ms);
        const float p1 = draft.last_argmax_prob();
        if (k == 0u && eff_p0 > 0.0f && p1 < eff_p0) {
            dec_ms += d_ms;
            if (stats) {
                stats->fallbacks++;
                stats->draft_ms += d_ms;
            }
            return false; // fall back to B=1!
        }
        if (k > 0u && eff_pk > 0.0f && p1 < eff_pk) {
            break; // stop before adding low-confidence token (shrinks verify batch!)
        }
        proposed.push_back(d);
        in_tok = d;
        if (is_stop_fn(d)) break;
    }
    dec_ms += d_ms;

    const uint32_t T_ver = 1u + static_cast<uint32_t>(proposed.size());
    std::vector<uint32_t> ver_ids;
    ver_ids.reserve(T_ver);
    ver_ids.push_back(cur_tok);
    ver_ids.insert(ver_ids.end(), proposed.begin(), proposed.end());

    batch.snapshot_sconv();
    const double v_ms = batch.run_batch(ver_ids.data(), T_ver, pos, T_ver);
    dec_ms += v_ms;

    uint32_t accepted = 0;
    bool hit_stop = false;
    for (uint32_t k = 0; k < proposed.size(); ++k) {
        const uint32_t pred = batch.argmax_id(k);
        if (pred == proposed[k]) {
            out_tokens.push_back(pred);
            ++accepted;
            if (is_stop_fn(pred)) { hit_stop = true; break; }
        } else {
            out_tokens.push_back(pred);
            if (is_stop_fn(pred)) hit_stop = true;
            break;
        }
    }
    if (!hit_stop && accepted == proposed.size()) {
        out_tokens.push_back(batch.argmax_id(static_cast<uint32_t>(proposed.size())));
    }

    // Instant <1 ms partial sconv rollback instead of re-running 48 layers (~60 ms)!
    const uint32_t n_adv = 1u + accepted;
    if (accepted < proposed.size()) {
        batch.restore_sconv_partial(n_adv);
    }
    // Always ingest the taps captured during the verify pass for slots 0..n_adv-1!
    double ing_ms = 0.0;
    for (uint32_t k = 0; k < n_adv; ++k) {
        const float* t17 = batch.tap_ptr(0, k);
        const float* t29 = batch.tap_ptr(1, k);
        const float* t41 = batch.tap_ptr(2, k);
        const float* t48 = batch.tap_ptr(3, k);
        if (!skip_adv && k + 1u < n_adv) {
            ing_ms += draft.advance_verified(t17, t29, t41, t48, pos + k, ver_ids[k + 1u], gate_mode);
        } else {
            ing_ms += draft.ingest_target_taps(t17, t29, t41, t48, pos + k);
        }
    }
    dec_ms += ing_ms;
    pos += n_adv;

    if (stats) {
        stats->cycles++;
        stats->drafted += proposed.size();
        stats->accepted += accepted;
        stats->draft_ms += d_ms;
        stats->verify_ms += v_ms;
        stats->ingest_ms += ing_ms;
    }
    return true;
}

} // namespace neutralino
