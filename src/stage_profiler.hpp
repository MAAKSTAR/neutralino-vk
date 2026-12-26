#pragma once

#include "vk_context.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace neutralino {

enum ProfCat : uint32_t {
    PROF_MISC = 0,
    PROF_MSG_GATE,
    PROF_HADAMARD,
    PROF_ATTN_PROJ,
    PROF_ATTN_CORE,
    PROF_EORA,
    PROF_ROUTER,
    PROF_MOE_GU,
    PROF_MOE_DN,
    PROF_LM_HEAD,
    PROF_COUNT
};

inline const char* prof_cat_name(uint32_t c) {
    static const char* kNames[PROF_COUNT] = {
        "misc/norm/ar/copy",
        "msg_gates (24x4)",
        "hadamard_rot",
        "attn_proj(qkvogo)",
        "attn_swa+rel+sconv",
        "eora_add(q+o)",
        "moe_router",
        "moe_gu (48x8)",
        "moe_dn (48x8)",
        "lm_head(t0..t3)"
    };
    return (c < PROF_COUNT) ? kNames[c] : "?";
}

class StageProfiler {
public:
    static bool env_enabled() {
        const char* e = std::getenv("NEUTRALINO_STAGE_PROF");
        return e && e[0] == '1';
    }

    void init(VkContext& vk, uint32_t max_segments = 2048) {
        vk_ = &vk;
        max_seg_ = max_segments;
        VkQueryPoolCreateInfo ci {};
        ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        ci.queryCount = max_seg_ + 1u;
        vkCreateQueryPool(vk.device(), &ci, nullptr, &pool_);
    }

    void destroy() {
        if (vk_ && pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(vk_->device(), pool_, nullptr);
            pool_ = VK_NULL_HANDLE;
        }
    }

    void begin(VkCommandBuffer cmd) {
        cats_.clear();
        vkCmdResetQueryPool(cmd, pool_, 0, max_seg_ + 1u);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, 0);
    }

    void mark(VkCommandBuffer cmd, ProfCat cat) {
        if (cats_.size() >= max_seg_) return;
        cats_.push_back(cat);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, static_cast<uint32_t>(cats_.size()));
    }

    void dump() const {
        if (!vk_ || cats_.empty()) return;
        const uint32_t n = static_cast<uint32_t>(cats_.size()) + 1u;
        std::vector<uint64_t> ts(n, 0);
        vkGetQueryPoolResults(vk_->device(), pool_, 0, n, n * sizeof(uint64_t), ts.data(),
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        const double ns_to_ms = static_cast<double>(vk_->timestamp_period_ns()) * 1e-6;
        std::array<double, PROF_COUNT> sum_ms {};
        std::array<uint32_t, PROF_COUNT> cnt {};
        double total = 0.0;
        for (size_t i = 0; i < cats_.size(); ++i) {
            const double dt = static_cast<double>(ts[i + 1] - ts[i]) * ns_to_ms;
            sum_ms[cats_[i]] += dt;
            cnt[cats_[i]] += 1u;
            total += dt;
        }
        std::printf("\n[STAGE_PROF] Total GPU = %.3f ms (%.2f tok/s) | %zu marks\n",
                    total, total > 0.0 ? (1000.0 / total) : 0.0, cats_.size());
        for (uint32_t c = 0; c < PROF_COUNT; ++c) {
            std::printf("  %-20s : %7.3f ms (%5.1f%%) [%u segs]\n",
                        prof_cat_name(c), sum_ms[c], total > 0.0 ? (100.0 * sum_ms[c] / total) : 0.0, cnt[c]);
        }
    }

private:
    VkContext* vk_ = nullptr;
    VkQueryPool pool_ = VK_NULL_HANDLE;
    uint32_t max_seg_ = 0;
    std::vector<ProfCat> cats_;
};

} // namespace neutralino
