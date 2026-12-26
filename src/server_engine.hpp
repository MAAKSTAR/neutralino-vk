#pragma once

#include "batch_forward.hpp"
#include "chat_format.hpp"
#include "cli_args.hpp"
#include "draft_loader.hpp"
#include "draft_runner.hpp"
#include "engine_forward.hpp"
#include "engine_pipelines.hpp"
#include "engine_weights.hpp"
#include "fv51_loader.hpp"
#include "model_config.hpp"
#include "stream_parser.hpp"
#include "prefix_cache.hpp"
#include "server_metrics.hpp"
#include "tokenizer.hpp"
#include "vk_context.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace neutralino {

struct GenerateParams {
    std::vector<ChatMessage> messages;
    std::string tools_json;
    uint32_t max_tokens = 0; // 0 = use server default
    float temperature = -1.0f; // <0 = use server default
    float top_p = -1.0f;
    int32_t top_k = -1;
    float min_p = -1.0f;
    float typical_p = -1.0f;
    float dynatemp_range = -1.0f;
    float repeat_penalty = -1.0f;
    float presence_penalty = -999.0f;
    float frequency_penalty = -999.0f;
    int32_t repeat_last_n = -999;
    int64_t seed = -1;
    std::string raw_prompt; // non-empty for /v1/completions
    std::string reasoning_effort = "";
    bool effort_explicit = false;
    bool enable_thinking = false;
    std::vector<std::string> stop;
};

struct GenerateStats {
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t completion_tokens = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    std::string finish_reason = "stop";
};

class ServerEngine {
public:
    ServerEngine() = default;
    ~ServerEngine();

    void init(const std::string& weights_path,
              const std::string& model_dir,
              const std::string& spv_dir,
              uint32_t ctx_size = 4096,
              const std::string& default_effort = "medium");
    void init(const CliOptions& opts);
    void shutdown();

    // Streams decoded text & tool_call events via callback; return false to abort early.
    GenerateStats generate(const GenerateParams& params,
                           const std::function<bool(const StreamEvent& ev)>& on_event);

    uint32_t ctx_size() const { return arch_.max_seq_cap; }
    const std::string& model_id() const { return model_id_; }
    const CliOptions& options() const { return opts_; }
    bool is_busy() const { return busy_; }
    const ServerMetrics& metrics() const { return metrics_; }
    std::vector<int32_t> tokenize(const std::string& text, bool add_special = false) const;
    std::string detokenize(const std::vector<int32_t>& ids) const;

private:
    bool is_stop_id(uint32_t id) const;
    uint32_t sample_gpu(bool from_batch, const GenerateParams& params,
                        const std::vector<uint32_t>& recent_ids, double* extra_gpu_ms = nullptr);

    VkContext vk_;
    Fv51Weights weights_;
    Inkling2Arch arch_ {};
    EngineWeights ew_ {};
    EnginePipelines pipes_ {};
    ForwardRunner runner_;
    BatchRunner batch_;
    DraftWeights draft_weights_;
    DraftRunner draft_runner_;
    bool has_draft_ = false;
    Tokenizer tok_;
    VkComputePipelineHandle topk_pipe_ {};
    VkBufferHandle topk_buf_ {};
    VkDescriptorPool topk_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_topk_single_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_topk_batch_ = VK_NULL_HANDLE;
    std::string model_id_ = "model";
    std::string default_effort_ = "medium";
    CliOptions opts_ {};
    bool initialized_ = false;
    bool has_batch_ = false;
    bool busy_ = false;

    PrefixCache prefix_cache_;
    ServerMetrics metrics_;
    std::vector<int32_t> stop_token_ids_;
    std::mt19937 rng_{std::random_device{}()};
    std::mutex mu_;
};

} // namespace neutralino
