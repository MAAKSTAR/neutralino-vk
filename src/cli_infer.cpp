#include "cli_infer.hpp"
#include "batch_forward.hpp"
#include "chat_format.hpp"
#include "engine_forward.hpp"
#include "engine_pipelines.hpp"
#include "engine_weights.hpp"
#include "model_config.hpp"
#include "prompt_lookup.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

namespace neutralino {

int run_cli_inference(
    VkContext& vk,
    const Fv51Weights& weights,
    const std::string& model_dir,
    const std::string& prompt,
    uint32_t max_new_tokens,
    const std::string& reasoning_effort) {
    Tokenizer tok;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!tok.load(model_dir + "/tokenizer.json", &err)) {
        std::cerr << "[TOK] Failed: " << err << "\n";
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "[TOK] Loaded " << tok.vocab_size() << " tokens in "
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";

    std::vector<ChatMessage> msgs;
    msgs.push_back({ "user", prompt, "", "", "", {} });
    bool enable_thinking = (reasoning_effort != "none");
    std::string formatted = format_chat(msgs, reasoning_effort, enable_thinking, true);
    auto prompt_ids_i32 = tok.encode(formatted, true);
    std::vector<uint32_t> prompt_ids(prompt_ids_i32.begin(), prompt_ids_i32.end());
    std::cout << "[CHAT] Prompt tokens: " << prompt_ids.size() << "\n";

    Inkling2Arch arch = Inkling2Arch::from_config(weights.config(), weights, 2048);
    EngineWeights ew = upload_engine_weights(vk, weights, arch);
    EnginePipelines pipes = load_engine_pipelines(vk, NEUTRALINO_SPV_DIR);

    ForwardRunner runner;
    runner.init(vk, arch, ew, pipes);

    if (const char* sp = std::getenv("NEUTRALINO_STOP_PASS")) {
        int stop = std::atoi(sp);
        if (stop == -2) {
            runner.run_forward_token(1775u, 0u, false);
        } else {
            runner.run_forward_token(1775u, 0u, true);
        }
        runner.dump_debug_state();
        if (stop < 0) {
            const float* lg = runner.logits_ptr();
            std::vector<std::pair<float, uint32_t>> v;
            v.reserve(runner.unpadded_vocab());
            for (uint32_t i = 0; i < runner.unpadded_vocab(); ++i) v.push_back({ lg[i], i });
            std::partial_sort(v.begin(), v.begin() + 10, v.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::cout << "[DBG] top10 after tok=1775 (\"What\"):\n";
            for (int k = 0; k < 10; ++k)
                std::cout << "  " << k << ": id=" << v[k].second << " logit=" << v[k].first
                          << " txt=" << tok.decode_token(int32_t(v[k].second), false) << "\n";
        }
        runner.shutdown();
        destroy_engine_pipelines(vk, pipes);
        destroy_engine_weights(vk, ew);
        return 0;
    }

    double pf_ms = 0.0;
    uint32_t next_tok = 0u;
    float top_logit = 0.0f;
    const bool use_batch_prefill = (std::getenv("NEUTRALINO_NO_BATCH") == nullptr);
    const bool use_lookup = (std::getenv("NEUTRALINO_LOOKUP") != nullptr) && use_batch_prefill;
    BatchRunner batch;
    if (use_batch_prefill) {
        batch.init(vk, arch, ew, pipes, runner, NEUTRALINO_SPV_DIR, BatchRunner::kDefaultMaxBatch);
        uint32_t pos_p = 0;
        while (pos_p < prompt_ids.size()) {
            const uint32_t rem = uint32_t(prompt_ids.size()) - pos_p;
            const uint32_t chunk = std::min(rem, batch.max_batch());
            const bool is_last_chunk = (pos_p + chunk == prompt_ids.size());
            pf_ms += batch.run_batch(prompt_ids.data() + pos_p, chunk, pos_p, is_last_chunk ? 1u : 0u);
            pos_p += chunk;
        }
        next_tok = batch.argmax_id(0);
        top_logit = batch.argmax_val(0);
    } else {
        for (uint32_t i = 0; i < prompt_ids.size(); ++i) {
            bool is_last = (i + 1 == prompt_ids.size());
            pf_ms += runner.run_forward_token(prompt_ids[i], i, is_last);
        }
        next_tok = runner.last_argmax_id();
        top_logit = runner.last_argmax_val();
    }
    std::cout << "[PREFILL] " << prompt_ids.size() << " tok in " << pf_ms << " ms ("
              << (prompt_ids.size() * 1000.0 / std::max(0.01, pf_ms)) << " tok/s) | first_tok="
              << next_tok << " (logit=" << top_logit << ")"
              << (use_batch_prefill ? " [batched]" : " [seq]") << "\n";

    // Print top-5 logits after prefill for instant sanity check
    std::vector<std::pair<float, uint32_t>> top5;
    const float* lg = use_batch_prefill ? batch.logits_ptr(0) : runner.logits_ptr();
    uint32_t n_nan = 0;
    for (uint32_t i = 0; i < runner.unpadded_vocab(); ++i) {
        if (!std::isfinite(lg[i])) ++n_nan;
    }
    std::cout << "[LOGITS] nan/inf=" << n_nan << " | token0=" << tok.decode_token(int32_t(next_tok), false) << "\n---\n";
    if (std::getenv("NEUTRALINO_DUMP_TOP")) {
        std::cout << "[PROMPT_IDS]";
        for (auto id : prompt_ids) std::cout << " " << id;
        std::cout << "\n[TOP15]\n";
        std::vector<std::pair<float, uint32_t>> vv;
        vv.reserve(runner.unpadded_vocab());
        for (uint32_t i = 0; i < runner.unpadded_vocab(); ++i) vv.push_back({ lg[i], i });
        std::partial_sort(vv.begin(), vv.begin() + 15, vv.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (int k = 0; k < 15; ++k)
            std::cout << "  " << k << ": id=" << vv[k].second << " logit=" << vv[k].first << " txt=" << tok.decode_token(int32_t(vv[k].second), false) << "\n";
        std::cout << "  PARIS(3967)=" << lg[3967] << " _PARIS(152717)=" << lg[152717] << " 4(19)=" << lg[19] << " _4(150583)=" << lg[150583] << "\n";
    }
    std::cout << tok.decode_token(int32_t(next_tok), false) << std::flush;

    std::vector<uint32_t> history = prompt_ids;
    history.push_back(next_tok);
    PromptLookupDrafter drafter;
    uint32_t pos = uint32_t(prompt_ids.size());
    uint32_t gen_count = 1;
    uint32_t lookup_steps = 0, lookup_accepted = 0, lookup_drafted = 0;
    double dec_ms_total = 0.0;
    while (gen_count < max_new_tokens && next_tok != uint32_t(tok.eos_token_id()) && pos + 1 < runner.max_seq_cap()) {
        std::vector<uint32_t> draft;
        if (use_lookup && (gen_count + 1 < max_new_tokens)) {
            draft = drafter.propose(history);
            const uint32_t max_take = std::min<uint32_t>(
                BatchRunner::kMaxLogitBatch - 1u,
                std::min<uint32_t>(max_new_tokens - gen_count - 1u, runner.max_seq_cap() - pos - 2u));
            if (draft.size() > max_take) draft.resize(max_take);
        }
        if (!draft.empty()) {
            const uint32_t T_ver = 1u + uint32_t(draft.size());
            std::vector<uint32_t> ver_ids;
            ver_ids.reserve(T_ver);
            ver_ids.push_back(next_tok);
            ver_ids.insert(ver_ids.end(), draft.begin(), draft.end());

            batch.snapshot_sconv();
            dec_ms_total += batch.run_batch(ver_ids.data(), T_ver, pos, T_ver);
            ++lookup_steps;
            lookup_drafted += uint32_t(draft.size());

            uint32_t accepted = 0;
            uint32_t emit_tok = 0;
            for (uint32_t k = 0; k < draft.size(); ++k) {
                const uint32_t pred = batch.argmax_id(k);
                if (pred == draft[k]) {
                    std::cout << tok.decode_token(int32_t(pred), false) << std::flush;
                    history.push_back(pred);
                    ++gen_count;
                    ++accepted;
                    ++lookup_accepted;
                    if (pred == uint32_t(tok.eos_token_id())) { next_tok = pred; break; }
                } else {
                    emit_tok = pred;
                    break;
                }
            }
            if (next_tok == uint32_t(tok.eos_token_id())) break;
            if (accepted == draft.size()) {
                // All drafts accepted! Bonus token from last verified logit.
                emit_tok = batch.argmax_id(uint32_t(draft.size()));
            }
            std::cout << tok.decode_token(int32_t(emit_tok), false) << std::flush;
            history.push_back(emit_tok);
            ++gen_count;
            next_tok = emit_tok;
            if (accepted < draft.size()) {
                // Rewind sconv & replay only the accepted tokens so sconv state matches exact B=1 decode!
                batch.restore_sconv();
                const uint32_t replay_n = 1u + accepted;
                dec_ms_total += batch.run_batch(ver_ids.data(), replay_n, pos, 0u);
            }
            pos += 1u + accepted;
        } else {
            double dt = runner.run_forward_token(next_tok, pos, true);
            dec_ms_total += dt;
            ++pos;
            next_tok = runner.last_argmax_id();
            std::cout << tok.decode_token(int32_t(next_tok), false) << std::flush;
            history.push_back(next_tok);
            ++gen_count;
        }
    }
    std::cout << "\n---\n";
    if (gen_count > 1) {
        double tps = double(gen_count - 1) * 1000.0 / std::max(0.01, dec_ms_total);
        std::cout << "[DECODE] " << (gen_count - 1) << " tok in " << dec_ms_total << " ms (" << tps << " tok/s)";
        if (lookup_steps > 0) {
            std::cout << " [lookup: " << lookup_accepted << "/" << lookup_drafted << " accepted over " << lookup_steps << " steps]";
        }
        std::cout << "\n";
    }
    if (use_batch_prefill) batch.shutdown();
    runner.shutdown();
    destroy_engine_pipelines(vk, pipes);
    destroy_engine_weights(vk, ew);
    return 0;
}

} // namespace neutralino
