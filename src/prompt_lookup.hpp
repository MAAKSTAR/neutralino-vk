#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace neutralino {

/**
 * Lossless n-gram Prompt-Lookup self-speculative drafter.
 * Requires ZERO external draft weights: searches recent history for matching
 * 3-gram (falling back to 2-gram) suffixes and proposes up to `max_draft` tokens.
 */
struct PromptLookupDrafter {
    uint32_t max_draft = 3; // total verify batch B = 1 + max_draft <= 4
    uint32_t min_ngram = 2;
    uint32_t max_ngram = 3;

    // Propose continuation tokens following the end of `history`.
    // Returns 0..max_draft candidate token IDs.
    std::vector<uint32_t> propose(const std::vector<uint32_t>& history) const {
        std::vector<uint32_t> out;
        if (history.size() < min_ngram + 1 || max_draft == 0) return out;
        const size_t n_hist = history.size();
        const size_t search_end = n_hist - 1; // must have at least 1 continuation token

        for (uint32_t ng = std::min<uint32_t>(max_ngram, static_cast<uint32_t>(n_hist - 1));
             ng >= min_ngram; --ng) {
            const size_t pat_start = n_hist - ng;
            // Search backwards for the most recent exact match (recency wins!)
            const size_t max_scan = 2048;
            const size_t scan_lo = (search_end > max_scan) ? (search_end - max_scan) : 0;
            for (size_t pos = search_end; pos >= scan_lo + ng; --pos) {
                const size_t cand_start = pos - ng;
                if (cand_start >= pat_start) continue;
                bool match = true;
                for (uint32_t k = 0; k < ng; ++k) {
                    if (history[cand_start + k] != history[pat_start + k]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const size_t avail = (n_hist - 1) - pos;
                    const size_t take = std::min<size_t>(max_draft, avail);
                    out.reserve(take);
                    for (size_t k = 0; k < take; ++k) {
                        out.push_back(history[pos + k]);
                    }
                    return out;
                }
            }
            if (ng == 0) break;
        }
        return out;
    }
};

} // namespace neutralino
