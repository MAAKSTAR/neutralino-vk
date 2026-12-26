#pragma once

#include <cstdint>
#include <string>

namespace neutralino {

struct CliOptions {
    // Mode flags
    bool show_help = false;
    bool show_version = false;
    bool serve = false;
    bool verify = false;
    bool bench = false;
    bool profile = false;
    bool verbose = false;

    // Model & paths (resolved dynamically — zero hardcoded machine paths)
    std::string model_path;
    std::string model_dir;
    std::string spv_dir;
    std::string alias;
    std::string chat_template_path;
    std::string system_prompt;

    // CLI prompt
    std::string prompt;
    std::string prompt_file;

    // Context, batching & KV cache
    uint32_t ctx_size = 131072;        // 0 = native model max (131072)
    uint32_t batch_size = 1024;        // -b / --batch-size (logical prompt chunk)
    uint32_t ubatch_size = 1024;       // -ub / --ubatch-size (GPU microbatch, 16..1024)
    uint32_t parallel = 1;             // -np / --parallel (single-slot engine)
    int32_t n_gpu_layers = -1;         // -ngl (accepted for llama.cpp parity; always full GPU)
    uint32_t threads = 0;              // -t (accepted for llama.cpp parity)
    std::string cache_type_k = "q8_0"; // -ctk
    std::string cache_type_v = "q8_0"; // -ctv
    std::string flash_attn = "on";     // -fa / --flash-attn [on|off|auto]
    bool prefix_cache = true;          // --prefix-cache / --no-prefix-cache
    bool context_shift = true;         // --context-shift / --no-context-shift
    uint32_t keep_tokens = 2048;       // --keep N (preserve leading tokens on shift)

    // Speculative drafting
    std::string spec_type = "none";    // none|ngram-simple|draft
    std::string model_draft;           // -md / --model-draft <FEAG3M01 path>
    uint32_t draft_max = 3;
    uint32_t draft_min = 0;
    float draft_p_min = 0.85f;         // --draft-p-min F (0 = fixed draft_max; default 0.85 adaptive gate)
    uint32_t draft_mode = 1;           // 0=gate_rec_tgt, 1=emb_only_sb, 2=emb+gt*h, 4=in_df(h)+emb

    // Sampling defaults (overridable per HTTP request)
    int32_t max_tokens = -1;           // -n / --predict (-1 = auto: 1024 server, 128 cli)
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
    int64_t seed = -1;                 // -1 = random

    // Reasoning & tool parsing
    std::string reasoning_effort = "medium"; // none|minimal|low|medium|high|xhigh|max
    std::string reasoning_format = "auto";   // auto|deepseek|none
    int32_t reasoning_budget = -1;           // -1 = unlimited
    bool parse_tool_calls = true;
    bool thinking_explicit = false;
    bool enable_thinking = true;

    // HTTP server
    std::string host = "127.0.0.1";
    uint16_t port = 47995;
    std::string api_key;
    std::string api_key_file;
    std::string cors_origin = "*";
    std::string log_file;
    uint32_t timeout_sec = 0;          // 0 = no socket timeout
    bool enable_metrics = false;
    bool enable_slots = true;
};

// Parse CLI flags matching llama.cpp (llama-server / llama-cli) conventions.
// Returns false with `err` populated on invalid input.
bool parse_cli_args(int argc, char** argv, CliOptions& opts, std::string& err);

// Auto-resolve `model_dir` and `spv_dir` from env vars, executable path, and model path.
void resolve_default_paths(CliOptions& opts, const char* argv0, const char* compiled_spv_dir);

void print_cli_help(const char* argv0);
void print_cli_version();

} // namespace neutralino
