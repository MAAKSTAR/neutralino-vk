#pragma once

#include "batch_forward.hpp"
#include "prompt_lookup.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace neutralino {

// Single lossless speculative verify step using PromptLookupDrafter + fast B<=4 batch path.
// Only used when greedy (temperature <= 1e-5, no penalties) so outputs are 100% exact.
// Returns emitted tokens (1..1+draft.size()), advances `pos` and `dec_ms`.
inline bool try_ngram_verify_step(
    BatchRunner& batch,
    const PromptLookupDrafter& drafter,
    const std::vector<uint32_t>& history,
    uint32_t cur_tok,
    uint32_t& pos,
    uint32_t max_remaining,
    uint32_t max_seq_cap,
    uint32_t stop_eos_check_max,
    std::vector<uint32_t>& out_tokens,
    double& dec_ms,
    const std::function<bool(uint32_t)>& is_stop_fn) {
    out_tokens.clear();
    if (max_remaining <= 1u || pos + 2u >= max_seq_cap) return false;
    std::vector<uint32_t> draft = drafter.propose(history);
    const uint32_t max_take = std::min<uint32_t>(
        BatchRunner::kMaxLogitBatch - 1u,
        std::min<uint32_t>(max_remaining - 1u, max_seq_cap - pos - 2u));
    if (draft.size() > max_take) draft.resize(max_take);
    if (draft.empty()) return false;

    const uint32_t T_ver = 1u + static_cast<uint32_t>(draft.size());
    std::vector<uint32_t> ver_ids;
    ver_ids.reserve(T_ver);
    ver_ids.push_back(cur_tok);
    ver_ids.insert(ver_ids.end(), draft.begin(), draft.end());

    batch.snapshot_sconv();
    dec_ms += batch.run_batch(ver_ids.data(), T_ver, pos, T_ver);

    uint32_t accepted = 0;
    bool hit_stop = false;
    for (uint32_t k = 0; k < draft.size(); ++k) {
        const uint32_t pred = batch.argmax_id(k);
        if (pred == draft[k]) {
            out_tokens.push_back(pred);
            ++accepted;
            if (is_stop_fn(pred)) { hit_stop = true; break; }
        } else {
            out_tokens.push_back(pred);
            if (is_stop_fn(pred)) hit_stop = true;
            break;
        }
    }
    if (!hit_stop && accepted == draft.size()) {
        out_tokens.push_back(batch.argmax_id(static_cast<uint32_t>(draft.size())));
    }
    if (accepted < draft.size()) {
        batch.restore_sconv();
        dec_ms += batch.run_batch(ver_ids.data(), 1u + accepted, pos, 0u);
    }
    pos += 1u + accepted;
    (void)stop_eos_check_max;
    return true;
}

} // namespace neutralino
