#include "cli_args.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

namespace neutralino {
namespace {

constexpr const char* kVersion = "0.2.0";

bool require_val(int& i, int argc, char** argv, const std::string& flag, std::string& out, std::string& err) {
    if (i + 1 >= argc) {
        err = "Missing value for flag: " + flag;
        return false;
    }
    out = argv[++i];
    return true;
}

std::string exe_directory(const char* argv0) {
    std::error_code ec;
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !p.empty()) return p.parent_path().string();
    if (argv0 && argv0[0]) {
        fs::path a = fs::absolute(argv0, ec);
        if (!ec && !a.empty()) return a.parent_path().string();
    }
    return ".";
}

bool parse_bool_str(const std::string& s, bool& out) {
    if (s == "on" || s == "1" || s == "true" || s == "yes") { out = true; return true; }
    if (s == "off" || s == "0" || s == "false" || s == "no") { out = false; return true; }
    return false;
}

} // namespace

void print_cli_version() {
    std::cout << "neutralino-vk " << kVersion << " (Vulkan 1.3 clean-room FV51/Inkling2Loop runtime)\n";
}

void print_cli_help(const char* argv0) {
    print_cli_version();
    std::cout << "\nUsage: " << (argv0 ? argv0 : "neutralino-vk") << " -m <model.weights> [options]\n"
              << "\nModel & Paths:\n"
              << "  -m, --model PATH             Path to FV51 .weights file (also accepted positionally)\n"
              << "  --model-dir DIR              Directory with tokenizer.json/config.json (auto-detected if omitted)\n"
              << "  --spv-dir DIR                SPIR-V shader directory (env: NEUTRALINO_SPV_DIR, or <exe_dir>/spv)\n"
              << "  -a, --alias NAME             Model ID exposed by /v1/models (default: file stem)\n"
              << "  --chat-template PATH         Optional chat template file path\n"
              << "  -sys, --system-prompt TEXT   Default system prompt prepended when absent\n"
              << "\nContext, Batching & KV Cache:\n"
              << "  -c, --ctx-size N             Context window (0 = native 131072, rounded up to pow2 >= 1024)\n"
              << "  -b, --batch-size N           Logical prompt batch size (default: 1024)\n"
              << "  -ub, --ubatch-size N         GPU microbatch size 16..1024 (default: 1024)\n"
              << "  -ctk, --cache-type-k TYPE    K cache type: q8_0 (default)\n"
              << "  -ctv, --cache-type-v TYPE    V cache type: q8_0 (default)\n"
              << "  -fa, --flash-attn [on|off]   Flash-Attention toggle (default: on)\n"
              << "  -np, --parallel N            Parallel slots (currently single-slot: 1)\n"
              << "  -ngl, --gpu-layers N         Accepted for llama.cpp parity (always full GPU offload)\n"
              << "  -t, --threads N              Accepted for llama.cpp parity\n"
              << "  --prefix-cache               Enable lossless SWA+sconv prefix caching (default)\n"
              << "  --no-prefix-cache            Disable prefix caching\n"
              << "  --keep N                     Preserve N leading tokens on context shift (default: 2048)\n"
              << "  --context-shift              Truncate middle when prompt > ctx-size (default)\n"
              << "  --no-context-shift           Reject oversized prompts with HTTP 400\n"
              << "\nSpeculative Drafting:\n"
              << "  --spec-type TYPE             none (default) | ngram-simple | draft\n"
              << "  -md, --model-draft PATH      Path to FEAG3M01 draft weights file\n"
              << "  --draft-max N                Max draft tokens (default: 3)\n"
              << "  --draft-min N                Min draft tokens (default: 0)\n"
              << "  --draft-p-min F              Adaptive stop min top-1 prob (0 = off/fixed; default: 0.85)\n"
              << "  --draft-mode N               Draft input mode (0=gate, 1=emb+sb, 2=emb+gt*h, default: 1)\n"
              << "\nSampling Defaults (overridable per HTTP request):\n"
              << "  -n, --predict, --max-tokens  Max generated tokens (default: 1024 serve, 128 cli)\n"
              << "  --temp, --temperature F      Sampling temperature (default: 0.7)\n"
              << "  --top-p F                    Nucleus sampling top-p (default: 0.95)\n"
              << "  --top-k N                    Top-k sampling (default: 40, max 64 on GPU topk)\n"
              << "  --min-p F                    Min-p relative probability filter (default: 0.0)\n"
              << "  --typ-p, --typical-p F       Locally-typical sampling threshold (default: 1.0)\n"
              << "  --dynatemp-range F           Dynamic temperature range (default: 0.0)\n"
              << "  --repeat-penalty F           Repetition penalty (default: 1.0)\n"
              << "  --presence-penalty F         OpenAI presence penalty (default: 0.0)\n"
              << "  --frequency-penalty F        OpenAI frequency penalty (default: 0.0)\n"
              << "  --repeat-last-n N            Tokens considered for penalties (-1 = all, default: 64)\n"
              << "  -s, --seed N                 RNG seed (-1 = random)\n"
              << "\nReasoning & Tools:\n"
              << "  --reasoning-effort, --effort none|minimal|low|medium|high|xhigh|max (default: medium)\n"
              << "  --reasoning-format FMT       auto (default) | deepseek | none (strips <think>)\n"
              << "  --reasoning-budget N         Max thinking tokens (-1 = unlimited)\n"
              << "  --thinking / --no-thinking   Enable or disable thinking by default\n"
              << "  --parse-tool-calls           Parse tool calls (default)\n"
              << "  --no-parse-tool-calls        Return raw text without tool_calls parsing\n"
              << "\nOpenAI-Compatible Server:\n"
              << "  --serve                      Start HTTP server (/health, /props, /slots, /metrics, /tokenize, /detokenize, /v1/*)\n"
              << "  --host ADDR                  Bind address (default: 127.0.0.1)\n"
              << "  --port PORT                  Listen port (default: 47995)\n"
              << "  --api-key KEY                Require Bearer KEY on /v1/* endpoints\n"
              << "  --api-key-file PATH          Read Bearer API key from file\n"
              << "  --cors-origin ORIGIN         Access-Control-Allow-Origin header (default: *)\n"
              << "  --timeout SEC                Socket read/write timeout in seconds (0 = none)\n"
              << "  --log-file PATH              Append server logs to PATH\n"
              << "  --metrics                    Enable Prometheus GET /metrics endpoint\n"
              << "  --slots / --no-slots         Enable or disable GET /slots endpoint (default: on)\n"
              << "\nModes & Diagnostics:\n"
              << "  -p, --prompt TEXT            Run single-shot CLI inference\n"
              << "  -f, --file PATH              Read single-shot prompt from file\n"
              << "  --verify                     Run reference shader verification suite\n"
              << "  --bench                      Run isolated kernel benchmark\n"
              << "  --profile                    Dump per-stage GPU timestamp breakdown\n"
              << "  -v, --verbose                Verbose logging\n"
              << "  --version                    Print version and exit\n"
              << "  -h, --help                   Show this help and exit\n";
}

bool parse_cli_args(int argc, char** argv, CliOptions& opts, std::string& err) {
    auto next_u32 = [&](int& i, const std::string& f, uint32_t& dst) -> bool {
        std::string v;
        if (!require_val(i, argc, argv, f, v, err)) return false;
        try { dst = static_cast<uint32_t>(std::stoul(v)); }
        catch (...) { err = "Invalid integer for " + f + ": " + v; return false; }
        return true;
    };
    auto next_i32 = [&](int& i, const std::string& f, int32_t& dst) -> bool {
        std::string v;
        if (!require_val(i, argc, argv, f, v, err)) return false;
        try { dst = static_cast<int32_t>(std::stol(v)); }
        catch (...) { err = "Invalid integer for " + f + ": " + v; return false; }
        return true;
    };
    auto next_f32 = [&](int& i, const std::string& f, float& dst) -> bool {
        std::string v;
        if (!require_val(i, argc, argv, f, v, err)) return false;
        try { dst = std::stof(v); }
        catch (...) { err = "Invalid float for " + f + ": " + v; return false; }
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string eq_val;
        bool has_eq = false;
        if (a.size() > 2 && a[0] == '-' && a[1] == '-') {
            size_t eq = a.find('=');
            if (eq != std::string::npos) {
                eq_val = a.substr(eq + 1);
                a.resize(eq);
                has_eq = true;
            }
        }
        auto get_str = [&](std::string& dst) -> bool {
            if (has_eq) { dst = eq_val; return true; }
            return require_val(i, argc, argv, a, dst, err);
        };

        if (a == "-h" || a == "--help") { opts.show_help = true; return true; }
        else if (a == "--version") { opts.show_version = true; return true; }
        else if (a == "--serve") opts.serve = true;
        else if (a == "--verify") opts.verify = true;
        else if (a == "--bench") opts.bench = true;
        else if (a == "--profile") opts.profile = true;
        else if (a == "-v" || a == "--verbose") opts.verbose = true;
        else if (a == "--metrics") opts.enable_metrics = true;
        else if (a == "--slots") opts.enable_slots = true;
        else if (a == "--no-slots") opts.enable_slots = false;
        else if (a == "--prefix-cache") opts.prefix_cache = true;
        else if (a == "--no-prefix-cache") opts.prefix_cache = false;
        else if (a == "--context-shift") opts.context_shift = true;
        else if (a == "--no-context-shift") opts.context_shift = false;
        else if (a == "--parse-tool-calls") opts.parse_tool_calls = true;
        else if (a == "--no-parse-tool-calls") opts.parse_tool_calls = false;
        else if (a == "--thinking") { opts.enable_thinking = true; opts.thinking_explicit = true; }
        else if (a == "--no-thinking") { opts.enable_thinking = false; opts.thinking_explicit = true; }
        else if (a == "-m" || a == "--model") { if (!get_str(opts.model_path)) return false; }
        else if (a == "--model-dir") { if (!get_str(opts.model_dir)) return false; }
        else if (a == "--spv-dir") { if (!get_str(opts.spv_dir)) return false; }
        else if (a == "-a" || a == "--alias") { if (!get_str(opts.alias)) return false; }
        else if (a == "--chat-template" || a == "--chat-template-file") { if (!get_str(opts.chat_template_path)) return false; }
        else if (a == "-sys" || a == "--system-prompt") { if (!get_str(opts.system_prompt)) return false; }
        else if (a == "-p" || a == "--prompt") { if (!get_str(opts.prompt)) return false; }
        else if (a == "-f" || a == "--file") { if (!get_str(opts.prompt_file)) return false; }
        else if (a == "--host") { if (!get_str(opts.host)) return false; }
        else if (a == "--api-key") { if (!get_str(opts.api_key)) return false; }
        else if (a == "--api-key-file") { if (!get_str(opts.api_key_file)) return false; }
        else if (a == "--cors-origin") { if (!get_str(opts.cors_origin)) return false; }
        else if (a == "--log-file") { if (!get_str(opts.log_file)) return false; }
        else if (a == "-ctk" || a == "--cache-type-k") { if (!get_str(opts.cache_type_k)) return false; }
        else if (a == "-ctv" || a == "--cache-type-v") { if (!get_str(opts.cache_type_v)) return false; }
        else if (a == "--spec-type") { if (!get_str(opts.spec_type)) return false; }
        else if (a == "-md" || a == "--model-draft") { if (!get_str(opts.model_draft)) return false; }
        else if (a == "--draft-mode") {
            if (has_eq) opts.draft_mode = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.draft_mode)) return false;
        }
        else if (a == "--reasoning-effort" || a == "--effort") { if (!get_str(opts.reasoning_effort)) return false; }
        else if (a == "--reasoning-format") { if (!get_str(opts.reasoning_format)) return false; }
        else if (a == "--keep") {
            if (has_eq) opts.keep_tokens = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.keep_tokens)) return false;
        }
        else if (a == "--draft-max") {
            if (has_eq) opts.draft_max = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.draft_max)) return false;
        }
        else if (a == "--draft-min") {
            if (has_eq) opts.draft_min = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.draft_min)) return false;
        }
        else if (a == "--draft-p-min") {
            if (has_eq) opts.draft_p_min = std::stof(eq_val);
            else if (!next_f32(i, a, opts.draft_p_min)) return false;
        }
        else if (a == "--timeout") {
            if (has_eq) opts.timeout_sec = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.timeout_sec)) return false;
        }
        else if (a == "--reasoning-budget") {
            if (has_eq) opts.reasoning_budget = static_cast<int32_t>(std::stol(eq_val));
            else if (!next_i32(i, a, opts.reasoning_budget)) return false;
        }
        else if (a == "--typ-p" || a == "--typical-p") {
            if (has_eq) opts.typical_p = std::stof(eq_val);
            else if (!next_f32(i, a, opts.typical_p)) return false;
        }
        else if (a == "--dynatemp-range") {
            if (has_eq) opts.dynatemp_range = std::stof(eq_val);
            else if (!next_f32(i, a, opts.dynatemp_range)) return false;
        }
        else if (a == "--presence-penalty") {
            if (has_eq) opts.presence_penalty = std::stof(eq_val);
            else if (!next_f32(i, a, opts.presence_penalty)) return false;
        }
        else if (a == "--frequency-penalty") {
            if (has_eq) opts.frequency_penalty = std::stof(eq_val);
            else if (!next_f32(i, a, opts.frequency_penalty)) return false;
        }
        else if (a == "--repeat-last-n") {
            if (has_eq) opts.repeat_last_n = static_cast<int32_t>(std::stol(eq_val));
            else if (!next_i32(i, a, opts.repeat_last_n)) return false;
        }
        else if (a == "-fa" || a == "--flash-attn") {
            if (has_eq) opts.flash_attn = eq_val;
            else if (i + 1 < argc && argv[i + 1][0] != '-') opts.flash_attn = argv[++i];
            else opts.flash_attn = "on";
            bool dummy = true;
            if (opts.flash_attn != "auto" && !parse_bool_str(opts.flash_attn, dummy)) {
                err = "Invalid value for --flash-attn (expected on|off|auto): " + opts.flash_attn;
                return false;
            }
        }
        else if (a == "--port") {
            uint32_t p = 0;
            if (has_eq) { try { p = static_cast<uint32_t>(std::stoul(eq_val)); } catch (...) { err = "Invalid port: " + eq_val; return false; } }
            else if (!next_u32(i, a, p)) return false;
            if (p == 0 || p > 65535) { err = "Port out of range: " + std::to_string(p); return false; }
            opts.port = static_cast<uint16_t>(p);
        }
        else if (a == "-c" || a == "--ctx-size") {
            if (has_eq) { try { opts.ctx_size = static_cast<uint32_t>(std::stoul(eq_val)); } catch (...) { err = "Invalid ctx-size"; return false; } }
            else if (!next_u32(i, a, opts.ctx_size)) return false;
        }
        else if (a == "-b" || a == "--batch-size") {
            if (has_eq) { try { opts.batch_size = static_cast<uint32_t>(std::stoul(eq_val)); } catch (...) { err = "Invalid batch-size"; return false; } }
            else if (!next_u32(i, a, opts.batch_size)) return false;
        }
        else if (a == "-ub" || a == "--ubatch-size") {
            if (has_eq) { try { opts.ubatch_size = static_cast<uint32_t>(std::stoul(eq_val)); } catch (...) { err = "Invalid ubatch-size"; return false; } }
            else if (!next_u32(i, a, opts.ubatch_size)) return false;
        }
        else if (a == "-np" || a == "--parallel") {
            if (has_eq) opts.parallel = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.parallel)) return false;
        }
        else if (a == "-ngl" || a == "--gpu-layers" || a == "--n-gpu-layers") {
            if (has_eq) opts.n_gpu_layers = static_cast<int32_t>(std::stol(eq_val));
            else if (!next_i32(i, a, opts.n_gpu_layers)) return false;
        }
        else if (a == "-t" || a == "--threads") {
            if (has_eq) opts.threads = static_cast<uint32_t>(std::stoul(eq_val));
            else if (!next_u32(i, a, opts.threads)) return false;
        }
        else if (a == "-n" || a == "--predict" || a == "--max-tokens") {
            if (has_eq) opts.max_tokens = static_cast<int32_t>(std::stol(eq_val));
            else if (!next_i32(i, a, opts.max_tokens)) return false;
        }
        else if (a == "--temp" || a == "--temperature") {
            if (has_eq) opts.temperature = std::stof(eq_val);
            else if (!next_f32(i, a, opts.temperature)) return false;
        }
        else if (a == "--top-p") {
            if (has_eq) opts.top_p = std::stof(eq_val);
            else if (!next_f32(i, a, opts.top_p)) return false;
        }
        else if (a == "--top-k") {
            if (has_eq) opts.top_k = static_cast<int32_t>(std::stol(eq_val));
            else if (!next_i32(i, a, opts.top_k)) return false;
        }
        else if (a == "--min-p") {
            if (has_eq) opts.min_p = std::stof(eq_val);
            else if (!next_f32(i, a, opts.min_p)) return false;
        }
        else if (a == "--repeat-penalty") {
            if (has_eq) opts.repeat_penalty = std::stof(eq_val);
            else if (!next_f32(i, a, opts.repeat_penalty)) return false;
        }
        else if (a == "-s" || a == "--seed") {
            std::string v;
            if (!get_str(v)) return false;
            try { opts.seed = std::stoll(v); } catch (...) { err = "Invalid seed: " + v; return false; }
        }
        else if (!a.empty() && a[0] != '-') {
            opts.model_path = a;
        }
        else {
            err = "Unknown flag: " + a + " (use --help for usage)";
            return false;
        }
    }

    if (!opts.prompt_file.empty()) {
        std::ifstream ifs(opts.prompt_file);
        if (!ifs) { err = "Failed to open prompt file: " + opts.prompt_file; return false; }
        std::ostringstream oss; oss << ifs.rdbuf();
        opts.prompt = oss.str();
    }
    if (opts.ctx_size == 0) opts.ctx_size = 131072u;
    opts.ubatch_size = std::clamp(opts.ubatch_size, 16u, 1024u);
    opts.batch_size = std::clamp(opts.batch_size, 16u, 4096u);
    if (opts.cache_type_k != "q8_0" && opts.cache_type_k != "Q8_0") {
        std::cerr << "[WARN] Only q8_0 KV cache is currently supported; using q8_0 (requested -ctk " << opts.cache_type_k << ")\n";
        opts.cache_type_k = "q8_0";
    }
    if (opts.cache_type_v != "q8_0" && opts.cache_type_v != "Q8_0") {
        std::cerr << "[WARN] Only q8_0 KV cache is currently supported; using q8_0 (requested -ctv " << opts.cache_type_v << ")\n";
        opts.cache_type_v = "q8_0";
    }
    if (opts.parallel > 1) {
        std::cerr << "[WARN] Single-slot engine active; ignoring --parallel " << opts.parallel << "\n";
        opts.parallel = 1;
    }
    if (opts.api_key.empty() && !opts.api_key_file.empty()) {
        std::ifstream kf(opts.api_key_file);
        if (!kf) { err = "Failed to open --api-key-file: " + opts.api_key_file; return false; }
        std::getline(kf, opts.api_key);
        while (!opts.api_key.empty() && (opts.api_key.back() == '\r' || opts.api_key.back() == '\n' || opts.api_key.back() == ' '))
            opts.api_key.pop_back();
    }
    if (opts.api_key.empty()) {
        if (const char* ek = std::getenv("NEUTRALINO_API_KEY")) opts.api_key = ek;
    }
    if (opts.spec_type != "none" && opts.spec_type != "ngram-simple" && opts.spec_type != "draft" && !opts.spec_type.empty()) {
        std::cerr << "[WARN] Unsupported --spec-type '" << opts.spec_type
                  << "' (supported: none, ngram-simple, draft); using none.\n";
        opts.spec_type = "none";
    }
    if (!opts.chat_template_path.empty()) {
        std::error_code ec;
        if (!fs::is_regular_file(opts.chat_template_path, ec)) {
            err = "Chat template file not found: " + opts.chat_template_path;
            return false;
        }
    }
    if (opts.flash_attn == "off") {
        std::cerr << "[WARN] Q8 ring KV always uses Flash-Attention kernels; ignoring -fa off.\n";
    }
    return true;
}

void resolve_default_paths(CliOptions& opts, const char* argv0, const char* compiled_spv_dir) {
    if (opts.model_path.empty()) {
        if (const char* em = std::getenv("NEUTRALINO_MODEL")) opts.model_path = em;
    }
    if (opts.spv_dir.empty()) {
        if (const char* es = std::getenv("NEUTRALINO_SPV_DIR")) {
            opts.spv_dir = es;
        } else {
            fs::path local_spv = fs::path(exe_directory(argv0)) / "spv";
            std::error_code ec;
            if (fs::is_directory(local_spv, ec)) opts.spv_dir = local_spv.string();
            else if (compiled_spv_dir && compiled_spv_dir[0]) opts.spv_dir = compiled_spv_dir;
        }
    }
    if (opts.model_dir.empty()) {
        if (const char* ed = std::getenv("NEUTRALINO_MODEL_DIR")) {
            opts.model_dir = ed;
        } else if (!opts.model_path.empty()) {
            fs::path mp(opts.model_path);
            fs::path parent = mp.parent_path();
            std::error_code ec;
            if (!parent.empty() && fs::is_regular_file(parent / "tokenizer.json", ec)) {
                opts.model_dir = parent.string();
            } else if (!parent.empty() && fs::is_regular_file(parent.parent_path() / "model" / "tokenizer.json", ec)) {
                opts.model_dir = (parent.parent_path() / "model").string();
            } else if (!parent.empty()) {
                opts.model_dir = parent.string();
            }
        }
    }
    if (opts.alias.empty() && !opts.model_path.empty()) {
        opts.alias = fs::path(opts.model_path).stem().string();
    }
    if (opts.alias.empty()) opts.alias = "model";
}

} // namespace neutralino
