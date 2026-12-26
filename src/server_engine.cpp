#include "server_engine.hpp"
#include "sampling.hpp"
#include "spec_draft.hpp"
#include "spec_verify.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace neutralino {

ServerEngine::~ServerEngine() { shutdown(); }

void ServerEngine::init(const CliOptions& opts) {
    opts_ = opts;
    if (!opts_.alias.empty()) model_id_ = opts_.alias;
    if (opts_.seed >= 0) rng_.seed(static_cast<uint32_t>(opts_.seed));
    init(opts_.model_path, opts_.model_dir, opts_.spv_dir, opts_.ctx_size, opts_.reasoning_effort);
}

void ServerEngine::init(const std::string& weights_path,
                        const std::string& model_dir,
                        const std::string& spv_dir,
                        uint32_t ctx_size,
                        const std::string& default_effort) {
    default_effort_ = default_effort;
    if (opts_.model_path.empty()) {
        opts_.model_path = weights_path;
        opts_.model_dir = model_dir;
        opts_.spv_dir = spv_dir;
        opts_.ctx_size = ctx_size;
        opts_.reasoning_effort = default_effort;
    }
    vk_.init();
    std::cout << "[SERVER] Device: " << vk_.device_name()
              << " | Unified: " << (vk_.has_unified_memory() ? "YES" : "NO")
              << " | Heap: " << (vk_.device_local_bytes() / (1024 * 1024)) << " MB\n";

    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!tok_.load(model_dir + "/tokenizer.json", &err)) {
        throw std::runtime_error("Tokenizer load failed: " + err);
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "[SERVER] Loaded tokenizer (" << tok_.vocab_size() << " tok) in "
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";

    // Note: Do NOT stop on <|end_message|>! FV51 uses <|end_message|> between
    // assistant text, thinking, and tool calls; <|content_model_end_sampling|> ends the turn.
    for (const char* s : { "<|content_model_end_sampling|>", "<|endoftext|>" }) {
        int32_t id = tok_.token_id(s);
        if (id >= 0) stop_token_ids_.push_back(id);
    }
    if (tok_.eos_token_id() >= 0) stop_token_ids_.push_back(tok_.eos_token_id());

    weights_.open(weights_path);
    // Ensure max_seq_cap is a power of 2 when using ring mask
    uint32_t eff_ctx = ctx_size;
    if (eff_ctx < 1024u) eff_ctx = 1024u;
    if ((eff_ctx & (eff_ctx - 1u)) != 0u) {
        uint32_t p2 = 1024u;
        while (p2 < eff_ctx && p2 < (1u << 20)) p2 <<= 1u;
        eff_ctx = p2;
    }
    arch_ = Inkling2Arch::from_config(weights_.config(), weights_, eff_ctx);
    ew_ = upload_engine_weights(vk_, weights_, arch_);
    pipes_ = load_engine_pipelines(vk_, spv_dir);
    runner_.init(vk_, arch_, ew_, pipes_);
    if (std::getenv("NEUTRALINO_NO_BATCH") == nullptr) {
        const uint32_t max_b = std::clamp(opts_.ubatch_size > 0 ? opts_.ubatch_size : BatchRunner::kDefaultMaxBatch, 16u, 1024u);
        batch_.init(vk_, arch_, ew_, pipes_, runner_, spv_dir, max_b);
        has_batch_ = true;
    }
    topk_pipe_ = vk_.create_pipeline(spv_dir + "/topk64_f32.comp.spv", 2, sizeof(uint32_t));
    topk_buf_ = vk_.create_buffer(64u * 8u, nullptr, true);
    topk_pool_ = vk_.create_descriptor_pool(2, 4);
    auto bind_topk = [&](const BufferSlice& lg) {
        VkDescriptorSetAllocateInfo ai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, topk_pool_, 1, &topk_pipe_.desc_layout };
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(vk_.device(), &ai, &ds);
        VkDescriptorBufferInfo bi[2] {
            { lg.buffer, lg.offset, lg.range },
            { topk_buf_.buffer, 0, topk_buf_.size }
        };
        VkWriteDescriptorSet ws[2] {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0], nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1], nullptr }
        };
        vkUpdateDescriptorSets(vk_.device(), 2, ws, 0, nullptr);
        return ds;
    };
    ds_topk_single_ = bind_topk(runner_.logits_slice());
    if (has_batch_) ds_topk_batch_ = bind_topk(batch_.logits_slice(0));
    prefix_cache_.init(vk_, runner_);
    if (has_batch_ && opts_.spec_type == "draft" && !opts_.model_draft.empty()) {
        std::string derr;
        if (!load_draft_weights(opts_.model_draft, weights_, arch_, vk_, draft_weights_, derr)) {
            throw std::runtime_error("Failed to load draft model: " + derr);
        }
        draft_runner_.init(vk_, arch_, ew_, pipes_, draft_weights_, spv_dir);
        batch_.set_capture_taps(true);
        runner_.set_capture_taps(true);
        has_draft_ = true;
    }
    initialized_ = true;
    std::cout << "[SERVER] Ready! model=" << model_id_
              << " | ctx_size=" << arch_.max_seq_cap
              << " | kv_q8_ring=" << (runner_.state_bytes() / (1024 * 1024)) << " MB"
              << " | ubatch=" << (has_batch_ ? batch_.max_batch() : 1u)
              << " | prefix_cache=" << (opts_.prefix_cache ? "ON" : "OFF")
              << " | effort=" << default_effort_
              << " | draft=" << (has_draft_ ? "ON" : "OFF")
              << " | batched_wmma=" << (has_batch_ ? "ON" : "OFF") << "\n" << std::flush;
}

void ServerEngine::shutdown() {
    if (!initialized_) return;
    if (has_draft_) {
        draft_runner_.shutdown();
        draft_weights_.destroy(vk_);
        has_draft_ = false;
    }
    prefix_cache_.shutdown();
    if (topk_pool_ != VK_NULL_HANDLE) { vkDestroyDescriptorPool(vk_.device(), topk_pool_, nullptr); topk_pool_ = VK_NULL_HANDLE; }
    vk_.destroy_buffer(topk_buf_);
    vk_.destroy_pipeline(topk_pipe_);
    if (has_batch_) { batch_.shutdown(); has_batch_ = false; }
    runner_.shutdown();
    destroy_engine_pipelines(vk_, pipes_);
    destroy_engine_weights(vk_, ew_);
    initialized_ = false;
}

std::vector<int32_t> ServerEngine::tokenize(const std::string& text, bool add_special) const {
    return tok_.encode(text, add_special);
}

std::string ServerEngine::detokenize(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += tok_.decode_token(id, false);
    return out;
}

uint32_t ServerEngine::sample_gpu(bool from_batch, const GenerateParams& params,
                                  const std::vector<uint32_t>& recent_ids, double* extra_gpu_ms) {
    SamplingParams sp;
    sp.temperature = (params.temperature >= 0.0f) ? params.temperature : opts_.temperature;
    sp.top_p = (params.top_p >= 0.0f) ? params.top_p : opts_.top_p;
    sp.top_k = (params.top_k >= 0) ? params.top_k : opts_.top_k;
    sp.min_p = (params.min_p >= 0.0f) ? params.min_p : opts_.min_p;
    sp.typical_p = (params.typical_p >= 0.0f) ? params.typical_p : opts_.typical_p;
    sp.dynatemp_range = (params.dynatemp_range >= 0.0f) ? params.dynatemp_range : opts_.dynatemp_range;
    sp.repeat_penalty = (params.repeat_penalty > 0.0f) ? params.repeat_penalty : opts_.repeat_penalty;
    sp.presence_penalty = (params.presence_penalty > -900.0f) ? params.presence_penalty : opts_.presence_penalty;
    sp.frequency_penalty = (params.frequency_penalty > -900.0f) ? params.frequency_penalty : opts_.frequency_penalty;
    sp.repeat_last_n = (params.repeat_last_n > -900) ? params.repeat_last_n : opts_.repeat_last_n;
    const bool has_pen = (sp.repeat_penalty > 1.0f + 1e-4f) ||
                         (std::fabs(sp.presence_penalty) > 1e-4f) ||
                         (std::fabs(sp.frequency_penalty) > 1e-4f);
    if (sp.temperature <= 1e-5f && !has_pen) {
        return from_batch ? batch_.argmax_id(0) : runner_.last_argmax_id();
    }
    VkDescriptorSet ds = (from_batch && ds_topk_batch_ != VK_NULL_HANDLE) ? ds_topk_batch_ : ds_topk_single_;
    uint32_t n = runner_.unpadded_vocab();
    VkCommandBuffer cmd = vk_.begin_one_shot();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, topk_pipe_.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, topk_pipe_.layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, topk_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &n);
    vkCmdDispatch(cmd, 1, 1, 1);
    double ms = vk_.end_one_shot_timed_ms(cmd);
    if (extra_gpu_ms) *extra_gpu_ms += ms;
    const size_t max_win = (sp.repeat_last_n > 0) ? static_cast<size_t>(sp.repeat_last_n) : recent_ids.size();
    const size_t rc = std::min<size_t>(recent_ids.size(), max_win);
    const uint32_t* rp = rc ? (recent_ids.data() + (recent_ids.size() - rc)) : nullptr;
    return sample_from_topk64(static_cast<const uint32_t*>(topk_buf_.mapped), 64u, sp, rng_, rp, rc);
}

bool ServerEngine::is_stop_id(uint32_t id) const {
    return std::find(stop_token_ids_.begin(), stop_token_ids_.end(), static_cast<int32_t>(id))
           != stop_token_ids_.end();
}

GenerateStats ServerEngine::generate(
    const GenerateParams& params,
    const std::function<bool(const StreamEvent& ev)>& on_event) {
    std::lock_guard<std::mutex> lock(mu_);
    busy_ = true;
    struct BusyGuard { bool& f; ~BusyGuard() { f = false; } } bg { busy_ };
    GenerateStats st;

    std::vector<ChatMessage> eff_msgs = params.messages;
    if (!opts_.system_prompt.empty()) {
        bool has_sys = !eff_msgs.empty() && eff_msgs[0].role == "system";
        if (!has_sys) {
            ChatMessage sys;
            sys.role = "system";
            sys.content = opts_.system_prompt;
            eff_msgs.insert(eff_msgs.begin(), std::move(sys));
        }
    }
    std::vector<uint32_t> recent_ids;

    // Auto-enable configured reasoning effort on agent/tool turns unless caller explicitly overrides it.
    std::string effort = params.reasoning_effort;
    bool enable_thinking = params.enable_thinking;
    if (!params.effort_explicit) {
        if (!params.tools_json.empty()) {
            effort = (default_effort_ == "none" || default_effort_ == "off") ? "medium" : default_effort_;
            enable_thinking = opts_.thinking_explicit ? opts_.enable_thinking : true;
        } else {
            effort = default_effort_;
            enable_thinking = opts_.thinking_explicit ? opts_.enable_thinking : (effort != "none" && effort != "off");
        }
    } else if (effort.empty()) {
        effort = default_effort_;
        enable_thinking = (effort != "none" && effort != "off");
    }
    enable_thinking = enable_thinking && (effort != "none" && effort != "off");
    const bool is_raw_completion = !params.raw_prompt.empty();
    std::string formatted = is_raw_completion
        ? params.raw_prompt
        : format_chat(eff_msgs, effort, enable_thinking, true, params.tools_json);
    auto ids_i32 = tok_.encode(formatted, true);
    std::vector<uint32_t> prompt_ids(ids_i32.begin(), ids_i32.end());
    if (prompt_ids.empty()) {
        prompt_ids.push_back(static_cast<uint32_t>(std::max(0, tok_.bos_token_id())));
    }

    // Reserve room for generation; honor --context-shift / --keep flags
    const uint32_t max_prompt = (arch_.max_seq_cap > 256) ? (arch_.max_seq_cap - 256) : arch_.max_seq_cap;
    if (prompt_ids.size() > max_prompt) {
        if (!opts_.context_shift) {
            throw std::invalid_argument("Prompt length (" + std::to_string(prompt_ids.size())
                + ") exceeds ctx_size limit (" + std::to_string(max_prompt) + ") with --no-context-shift");
        }
        const size_t keep_head = std::min<size_t>(opts_.keep_tokens, max_prompt / 3);
        const size_t drop = prompt_ids.size() - max_prompt;
        prompt_ids.erase(prompt_ids.begin() + keep_head, prompt_ids.begin() + keep_head + drop);
        prefix_cache_.clear();
    }

    st.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

    double pf_ms = 0.0;
    uint32_t prefix = 0;
    PrefixCache::Action cache_act = PrefixCache::Action::Miss;
    if (opts_.prefix_cache) {
        cache_act = prefix_cache_.prepare(prompt_ids, prefix, &pf_ms);
    } else if (runner_.sconv_buffer().mapped) {
        std::memset(runner_.sconv_buffer().mapped, 0, static_cast<size_t>(runner_.sconv_buffer().size));
    }
    st.cached_tokens = prefix;

    const float eff_temp = (params.temperature >= 0.0f) ? params.temperature : opts_.temperature;
    const float eff_rep = (params.repeat_penalty > 0.0f) ? params.repeat_penalty : opts_.repeat_penalty;
    uint32_t next_tok = 0;
    if (cache_act == PrefixCache::Action::ExactRetry) {
        if (eff_temp <= 1e-5f && eff_rep <= 1.0f + 1e-4f) {
            next_tok = prefix_cache_.snap_argmax_id();
        } else {
            prefix_cache_.restore_logits_to_runner();
            next_tok = sample_gpu(false, params, recent_ids, &pf_ms);
        }
    } else {
        const uint32_t new_n = static_cast<uint32_t>(prompt_ids.size()) - prefix;
        bool from_batch = false;
        if (has_batch_ && new_n >= 4u) {
            const uint32_t step = std::min(batch_.max_batch(), opts_.batch_size > 0 ? opts_.batch_size : batch_.max_batch());
            uint32_t pos = prefix;
            while (pos < prompt_ids.size()) {
                const uint32_t rem = static_cast<uint32_t>(prompt_ids.size()) - pos;
                const uint32_t chunk = std::min(rem, step);
                const bool is_last = (pos + chunk == prompt_ids.size());
                pf_ms += batch_.run_batch(prompt_ids.data() + pos, chunk, pos, is_last ? 1u : 0u);
                pos += chunk;
            }
            from_batch = true;
        } else {
            for (uint32_t i = prefix; i < prompt_ids.size(); ++i) {
                const bool is_last = (i + 1 == prompt_ids.size());
                pf_ms += runner_.run_forward_token(prompt_ids[i], i, is_last);
            }
        }
        if (opts_.prefix_cache) {
            const float* lg_ptr = from_batch ? batch_.logits_ptr(0) : runner_.logits_ptr();
            const uint32_t argmax_id = from_batch ? batch_.argmax_id(0) : runner_.last_argmax_id();
            prefix_cache_.save_after_prefill(prompt_ids, lg_ptr, argmax_id, &pf_ms);
        }
        if (has_draft_ && from_batch && !prompt_ids.empty()) {
            const uint32_t last_chunk = std::min<uint32_t>(
                new_n, std::min(batch_.max_batch(), opts_.batch_size > 0 ? opts_.batch_size : batch_.max_batch()));
            const uint32_t keep = std::min<uint32_t>(last_chunk, BatchRunner::kTapCap);
            const uint32_t p_start = static_cast<uint32_t>(prompt_ids.size()) - keep;
            draft_runner_.reset_state();
            for (uint32_t k = 0; k < keep; ++k) {
                const float* t17 = batch_.tap_ptr(0, k);
                const float* t29 = batch_.tap_ptr(1, k);
                const float* t41 = batch_.tap_ptr(2, k);
                const float* t48 = batch_.tap_ptr(3, k);
                if (k + 1u < keep) {
                    draft_runner_.advance_verified(t17, t29, t41, t48, p_start + k, prompt_ids[p_start + k + 1u], opts_.draft_mode);
                } else {
                    draft_runner_.ingest_target_taps(t17, t29, t41, t48, p_start + k);
                }
            }
        }
        next_tok = sample_gpu(from_batch, params, recent_ids, &pf_ms);
    }
    st.prompt_ms = pf_ms;

    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t def_max = (opts_.max_tokens > 0) ? static_cast<uint32_t>(opts_.max_tokens) : 1024u;
    const uint32_t max_new = std::min<uint32_t>(
        params.max_tokens > 0 ? params.max_tokens : def_max,
        (arch_.max_seq_cap > pos + 1u) ? (arch_.max_seq_cap - pos - 1u) : 1u);

    st.finish_reason = "length";
    const bool start_in_text = is_raw_completion || (!enable_thinking);
    NeutralinoStreamParser parser(start_in_text);

    // Honor --reasoning-format none (strip <think>...</think>) and --no-parse-tool-calls
    const bool strip_think = (opts_.reasoning_format == "none");
    bool in_think_strip = false;
    std::string strip_buf;
    // Optional user-supplied custom stop strings (applied only to emitted text)
    std::string text_hold;
    bool hit_user_stop = false;
    auto forward_event = [&](const StreamEvent& ev) -> bool {
        if (ev.kind == StreamEvent::Kind::ToolCall) {
            if (!opts_.parse_tool_calls) return true;
            return on_event(ev);
        }
        std::string txt = ev.text;
        if (strip_think && !txt.empty()) {
            strip_buf += txt;
            txt.clear();
            while (!strip_buf.empty()) {
                if (in_think_strip) {
                    size_t end_p = strip_buf.find("</think>");
                    if (end_p == std::string::npos) { strip_buf.clear(); break; }
                    strip_buf.erase(0, end_p + 8);
                    in_think_strip = false;
                } else {
                    size_t st_p = strip_buf.find("<think>");
                    if (st_p == std::string::npos) { txt += strip_buf; strip_buf.clear(); break; }
                    txt += strip_buf.substr(0, st_p);
                    strip_buf.erase(0, st_p + 7);
                    in_think_strip = true;
                }
            }
            if (txt.empty()) return true;
        }
        if (params.stop.empty()) {
            return on_event({ StreamEvent::Kind::Text, txt, "", "" });
        }
        text_hold += txt;
        for (const auto& sp : params.stop) {
            if (sp.empty()) continue;
            size_t found = text_hold.find(sp);
            if (found != std::string::npos) {
                if (found > 0) on_event({ StreamEvent::Kind::Text, text_hold.substr(0, found), "", "" });
                text_hold.clear();
                hit_user_stop = true;
                st.finish_reason = "stop";
                return false;
            }
        }
        size_t hold = 0;
        for (const auto& sp : params.stop) {
            size_t max_l = std::min(text_hold.size(), sp.size() - 1);
            for (size_t l = max_l; l > hold; --l) {
                if (text_hold.compare(text_hold.size() - l, l, sp, 0, l) == 0) {
                    hold = l;
                    break;
                }
            }
        }
        if (text_hold.size() > hold) {
            size_t safe = text_hold.size() - hold;
            std::string chunk = text_hold.substr(0, safe);
            text_hold.erase(0, safe);
            return on_event({ StreamEvent::Kind::Text, chunk, "", "" });
        }
        return true;
    };

    double dec_ms = 0.0;
    int32_t think_toks = 0;
    bool saw_think_end = !enable_thinking;
    const bool greedy_nopen = (((params.temperature >= 0.0f) ? params.temperature : opts_.temperature) <= 1e-5f) &&
                              (((params.repeat_penalty > 0.0f) ? params.repeat_penalty : opts_.repeat_penalty) <= 1.0f + 1e-4f) &&
                              (std::fabs((params.presence_penalty > -900.0f) ? params.presence_penalty : opts_.presence_penalty) <= 1e-4f) &&
                              (std::fabs((params.frequency_penalty > -900.0f) ? params.frequency_penalty : opts_.frequency_penalty) <= 1e-4f);
    const bool allow_ngram = has_batch_ && (opts_.spec_type == "ngram-simple") && (opts_.draft_max > 0) && greedy_nopen;
    const bool allow_draft = has_draft_ && (opts_.draft_max > 0) && greedy_nopen && (cache_act != PrefixCache::Action::ExactRetry);
    DraftSpecStats dstats;
    PromptLookupDrafter drafter;
    drafter.max_draft = std::min<uint32_t>(opts_.draft_max, BatchRunner::kMaxLogitBatch - 1u);
    std::vector<uint32_t> history = prompt_ids;
    std::vector<uint32_t> verified_batch;

    auto emit_one = [&](uint32_t tok_id, bool& stop_out) -> bool {
        if (is_stop_id(tok_id)) { st.finish_reason = "stop"; stop_out = true; return false; }
        ++st.completion_tokens;
        std::string piece = tok_.decode_token(static_cast<int32_t>(tok_id), false);
        if (!saw_think_end) {
            if (piece.find("</think>") != std::string::npos) saw_think_end = true;
            else ++think_toks;
        }
        if (!parser.push(piece, forward_event)) {
            if (!parser.aborted() && !hit_user_stop) st.finish_reason = "stop";
            stop_out = true;
            return false;
        }
        if (opts_.reasoning_budget >= 0 && !saw_think_end && think_toks >= opts_.reasoning_budget) {
            parser.push("</think>", forward_event);
            saw_think_end = true;
        }
        if (opts_.prefix_cache) prefix_cache_.append_generated(tok_id);
        recent_ids.push_back(tok_id);
        if (allow_ngram) history.push_back(tok_id);
        return true;
    };

    for (uint32_t g = 0; g < max_new; ) {
        bool stop_now = false;
        if (!emit_one(next_tok, stop_now)) break;
        ++g;
        if (g >= max_new || pos + 1u >= arch_.max_seq_cap) break;

        if (allow_draft && try_draft_verify_step(
                batch_, draft_runner_, next_tok, pos, max_new - g, arch_.max_seq_cap,
                opts_.draft_max, opts_.draft_mode, opts_.draft_p_min, verified_batch, dec_ms, &dstats,
                [&](uint32_t id) { return is_stop_id(id); })) {
            for (size_t vi = 0; vi + 1 < verified_batch.size(); ++vi) {
                if (!emit_one(verified_batch[vi], stop_now)) break;
                ++g;
            }
            if (stop_now) break;
            next_tok = verified_batch.back();
            continue;
        }
        if (allow_ngram && try_ngram_verify_step(
                batch_, drafter, history, next_tok, pos, max_new - g, arch_.max_seq_cap, 0u,
                verified_batch, dec_ms, [&](uint32_t id) { return is_stop_id(id); })) {
            for (size_t vi = 0; vi + 1 < verified_batch.size(); ++vi) {
                if (!emit_one(verified_batch[vi], stop_now)) break;
                ++g;
            }
            if (stop_now) break;
            next_tok = verified_batch.back();
            continue;
        }

        dec_ms += runner_.run_forward_token(next_tok, pos, true);
        if (allow_draft) {
            dec_ms += draft_runner_.ingest_target_taps(
                runner_.tap_ptr(0), runner_.tap_ptr(1), runner_.tap_ptr(2), runner_.tap_ptr(3), pos);
        }
        ++pos;
        next_tok = sample_gpu(false, params, recent_ids, &dec_ms);
    }

    if (!parser.aborted() && !hit_user_stop) {
        parser.finish(forward_event);
        if (!text_hold.empty()) on_event({ StreamEvent::Kind::Text, text_hold, "", "" });
    }
    if (parser.had_tool_call() && opts_.parse_tool_calls) {
        st.finish_reason = "tool_calls";
    }
    if (allow_draft && (dstats.cycles > 0 || dstats.fallbacks > 0)) {
        const uint64_t total_steps = dstats.cycles + dstats.fallbacks;
        std::cout << "[DRAFT] mode=" << opts_.draft_mode
                  << " p_min=" << opts_.draft_p_min
                  << " cycles=" << dstats.cycles
                  << " fb=" << dstats.fallbacks
                  << " avg_k=" << (dstats.cycles ? (double(dstats.drafted) / double(dstats.cycles)) : 0.0)
                  << " accepted=" << dstats.accepted << "/" << dstats.drafted
                  << " (" << (dstats.drafted ? (100.0 * double(dstats.accepted) / double(dstats.drafted)) : 0.0) << "%)"
                  << " avg_draft_ms=" << (total_steps ? (dstats.draft_ms / double(total_steps)) : 0.0)
                  << " avg_ver_ms=" << (dstats.cycles ? (dstats.verify_ms / double(dstats.cycles)) : 0.0)
                  << " avg_ing_ms=" << (dstats.cycles ? (dstats.ingest_ms / double(dstats.cycles)) : 0.0)
                  << " tot_dec_ms=" << dec_ms << "\n" << std::flush;
    }
    st.predicted_ms = dec_ms;
    metrics_.record(st.prompt_tokens, st.cached_tokens, st.completion_tokens, st.prompt_ms, st.predicted_ms);
    return st;
}

} // namespace neutralino
