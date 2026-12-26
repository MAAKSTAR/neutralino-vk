#pragma once

#include <atomic>
#include <cstdint>
#include <sstream>
#include <string>

namespace neutralino {

struct ServerMetrics {
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> cache_tokens_total{0};
    std::atomic<uint64_t> predicted_tokens_total{0};
    std::atomic<uint64_t> prompt_ms_total{0};
    std::atomic<uint64_t> predicted_ms_total{0};
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> cache_hits_total{0};

    void record(uint32_t prompt_total, uint32_t cached, uint32_t generated,
                double prompt_ms, double pred_ms) {
        const uint32_t eval_n = (prompt_total >= cached) ? (prompt_total - cached) : prompt_total;
        prompt_tokens_total.fetch_add(eval_n, std::memory_order_relaxed);
        cache_tokens_total.fetch_add(cached, std::memory_order_relaxed);
        predicted_tokens_total.fetch_add(generated, std::memory_order_relaxed);
        prompt_ms_total.fetch_add(static_cast<uint64_t>(prompt_ms > 0 ? prompt_ms : 0), std::memory_order_relaxed);
        predicted_ms_total.fetch_add(static_cast<uint64_t>(pred_ms > 0 ? pred_ms : 0), std::memory_order_relaxed);
        requests_total.fetch_add(1, std::memory_order_relaxed);
        if (cached > 0) cache_hits_total.fetch_add(1, std::memory_order_relaxed);
    }

    std::string render_prometheus(uint32_t n_ctx, bool busy) const {
        std::ostringstream o;
        o << "# HELP llamacpp:prompt_tokens_total Number of uncached prompt tokens processed.\n"
          << "# TYPE llamacpp:prompt_tokens_total counter\n"
          << "llamacpp:prompt_tokens_total " << prompt_tokens_total.load() << "\n"
          << "# HELP llamacpp:tokens_predicted_total Number of generation tokens processed.\n"
          << "# TYPE llamacpp:tokens_predicted_total counter\n"
          << "llamacpp:tokens_predicted_total " << predicted_tokens_total.load() << "\n"
          << "# HELP llamacpp:prompt_seconds_total Prompt processing time in seconds.\n"
          << "# TYPE llamacpp:prompt_seconds_total counter\n"
          << "llamacpp:prompt_seconds_total " << (double(prompt_ms_total.load()) / 1000.0) << "\n"
          << "# HELP llamacpp:tokens_predicted_seconds_total Generation time in seconds.\n"
          << "# TYPE llamacpp:tokens_predicted_seconds_total counter\n"
          << "llamacpp:tokens_predicted_seconds_total " << (double(predicted_ms_total.load()) / 1000.0) << "\n"
          << "# HELP llamacpp:requests_processing Number of requests currently processing.\n"
          << "# TYPE llamacpp:requests_processing gauge\n"
          << "llamacpp:requests_processing " << (busy ? 1 : 0) << "\n"
          << "# HELP llamacpp:n_ctx Configured context size.\n"
          << "# TYPE llamacpp:n_ctx gauge\n"
          << "llamacpp:n_ctx " << n_ctx << "\n"
          << "# HELP neutralino_prefix_cache_tokens_total Total prompt tokens served from prefix cache.\n"
          << "# TYPE neutralino_prefix_cache_tokens_total counter\n"
          << "neutralino_prefix_cache_tokens_total " << cache_tokens_total.load() << "\n"
          << "# HELP neutralino_prefix_cache_hits_total Requests that reused prefix cache.\n"
          << "# TYPE neutralino_prefix_cache_hits_total counter\n"
          << "neutralino_prefix_cache_hits_total " << cache_hits_total.load() << "\n"
          << "# HELP neutralino_requests_total Total completed requests.\n"
          << "# TYPE neutralino_requests_total counter\n"
          << "neutralino_requests_total " << requests_total.load() << "\n";
        return o.str();
    }
};

} // namespace neutralino
