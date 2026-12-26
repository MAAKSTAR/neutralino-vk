#pragma once

#include "engine_forward.hpp"
#include "vk_context.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace neutralino {

/**
 * Lossless prefix cache for FV51 hybrid global/SWA-ring KV + sconv state.
 *
 * - Global attention KV caches are append-only, so positions [0, snap_len) remain
 *   intact regardless of how many tokens are generated afterward.
 * - Local SWA attention KV caches are ring buffers (<= sliding_window) that wrap
 *   and overwrite older slots during generation, so we snapshot all local ring
 *   buffers (~85 MB) + sconv ring state (~3.8 MB) + prompt-end logits (~800 KB)
 *   right after prompt prefill.
 *
 * This gives:
 *   1. ExactRetry: same prompt again -> restore snapshot + logits (<2 ms, 0 prefill).
 *   2. LiveContinue: new prompt starts with full live_ids_ (including generated tokens)
 *      -> zero restore, prefill only the new delta tokens.
 *   3. SnapContinue: new prompt starts with snap_ids_ (e.g. client stripped <think>
 *      or reformatted tool_calls) -> restore snapshot, prefill only the new delta tokens.
 */
class PrefixCache {
public:
    enum class Action { Miss, ExactRetry, LiveContinue, SnapContinue };

    void init(VkContext& vk, ForwardRunner& runner) {
        vk_ = &vk;
        runner_ = &runner;
        local_entries_.clear();
        VkDeviceSize total = 0;
        for (uint32_t e = 0; e < runner.eff_layers(); ++e) {
            if (!runner.is_local_kv_pass(e)) continue;
            VkDeviceSize sz = runner.kv_pass_buf(e).size;
            local_entries_.push_back({ e, total, sz });
            total += sz;
        }
        if (total > 0) {
            local_kv_snap_ = vk.create_buffer(total, nullptr, true);
        }
        sconv_snap_.resize(static_cast<size_t>(runner.sconv_buffer().size));
        clear();
    }

    void shutdown() {
        if (vk_) vk_->destroy_buffer(local_kv_snap_);
        local_entries_.clear();
        sconv_snap_.clear();
        logits_snap_.clear();
        snap_ids_.clear();
        live_ids_.clear();
        has_snap_ = false;
        vk_ = nullptr;
        runner_ = nullptr;
    }

    void clear() {
        snap_ids_.clear();
        live_ids_.clear();
        has_snap_ = false;
    }

    // Decide how to handle `prompt_ids`. Performs any required sconv/KV restore.
    // Returns the number of cached prompt tokens (0 on Miss).
    Action prepare(const std::vector<uint32_t>& prompt_ids, uint32_t& out_prefix, double* out_ms = nullptr) {
        out_prefix = 0;
        if (!vk_ || !runner_) return Action::Miss;

        const bool match_snap = has_snap_ && !snap_ids_.empty() &&
            prompt_ids.size() >= snap_ids_.size() &&
            std::memcmp(prompt_ids.data(), snap_ids_.data(), snap_ids_.size() * sizeof(uint32_t)) == 0;

        // 1. Exact retry of the previous prompt: instant restore (<2 ms, 0 prefill).
        if (match_snap && prompt_ids.size() == snap_ids_.size()) {
            double ms = restore_snapshot();
            if (out_ms) *out_ms += ms;
            live_ids_ = prompt_ids;
            out_prefix = static_cast<uint32_t>(snap_ids_.size());
            return Action::ExactRetry;
        }

        // 2. Live continuation: prompt extends all previously processed + generated tokens.
        const bool match_live = !live_ids_.empty() &&
            prompt_ids.size() > live_ids_.size() &&
            std::memcmp(prompt_ids.data(), live_ids_.data(), live_ids_.size() * sizeof(uint32_t)) == 0;
        if (match_live) {
            out_prefix = static_cast<uint32_t>(live_ids_.size());
            return Action::LiveContinue;
        }

        // 3. Snapshot continuation: prompt extends the previous prompt (e.g. <think> stripped).
        if (match_snap) {
            double ms = restore_snapshot();
            if (out_ms) *out_ms += ms;
            live_ids_ = snap_ids_;
            out_prefix = static_cast<uint32_t>(snap_ids_.size());
            return Action::SnapContinue;
        }

        // 4. Miss: clear live sconv state for a clean full prefill.
        if (runner_->sconv_buffer().mapped) {
            std::memset(runner_->sconv_buffer().mapped, 0, static_cast<size_t>(runner_->sconv_buffer().size));
        }
        live_ids_.clear();
        has_snap_ = false;
        snap_ids_.clear();
        return Action::Miss;
    }

    // Save snapshot right after prompt prefill finishes (before sampling/generation).
    void save_after_prefill(const std::vector<uint32_t>& prompt_ids,
                            const float* logits_ptr,
                            uint32_t argmax_id,
                            double* out_ms = nullptr) {
        if (!vk_ || !runner_) return;
        if (runner_->sconv_buffer().mapped && !sconv_snap_.empty()) {
            std::memcpy(sconv_snap_.data(), runner_->sconv_buffer().mapped, sconv_snap_.size());
        }
        double ms = copy_local_kv(true);
        if (out_ms) *out_ms += ms;

        const uint32_t v = runner_->unpadded_vocab();
        logits_snap_.assign(logits_ptr, logits_ptr + v);
        snap_argmax_id_ = argmax_id;
        snap_ids_ = prompt_ids;
        live_ids_ = prompt_ids;
        has_snap_ = true;
    }

    void append_generated(uint32_t token_id) { live_ids_.push_back(token_id); }

    void restore_logits_to_runner() const {
        if (!runner_ || logits_snap_.empty()) return;
        std::memcpy(const_cast<float*>(runner_->logits_ptr()),
                    logits_snap_.data(), logits_snap_.size() * sizeof(float));
    }

    uint32_t snap_argmax_id() const { return snap_argmax_id_; }

private:
    struct LocalEntry {
        uint32_t eff_idx;
        VkDeviceSize snap_off;
        VkDeviceSize size;
    };

    double copy_local_kv(bool save) {
        if (local_entries_.empty() || local_kv_snap_.buffer == VK_NULL_HANDLE) return 0.0;
        VkCommandBuffer cmd = vk_->begin_one_shot();
        for (const auto& le : local_entries_) {
            VkBuffer kv_buf = runner_->kv_pass_buf(le.eff_idx).buffer;
            VkBufferCopy region {};
            region.size = le.size;
            if (save) {
                region.srcOffset = 0;
                region.dstOffset = le.snap_off;
                vkCmdCopyBuffer(cmd, kv_buf, local_kv_snap_.buffer, 1, &region);
            } else {
                region.srcOffset = le.snap_off;
                region.dstOffset = 0;
                vkCmdCopyBuffer(cmd, local_kv_snap_.buffer, kv_buf, 1, &region);
            }
        }
        return vk_->end_one_shot_timed_ms(cmd);
    }

    double restore_snapshot() {
        if (runner_->sconv_buffer().mapped && !sconv_snap_.empty()) {
            std::memcpy(runner_->sconv_buffer().mapped, sconv_snap_.data(), sconv_snap_.size());
        }
        return copy_local_kv(false);
    }

    VkContext* vk_ = nullptr;
    ForwardRunner* runner_ = nullptr;
    std::vector<LocalEntry> local_entries_;
    VkBufferHandle local_kv_snap_ {};
    std::vector<uint8_t> sconv_snap_;
    std::vector<float> logits_snap_;
    uint32_t snap_argmax_id_ = 0;
    std::vector<uint32_t> snap_ids_;
    std::vector<uint32_t> live_ids_;
    bool has_snap_ = false;
};

} // namespace neutralino
