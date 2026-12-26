#pragma once

#include "mini_json.hpp"
#include "sampling.hpp"
#include "server_engine.hpp"

#include <ctime>
#include <functional>
#include <string>
#include <vector>

namespace neutralino::http_extra {

using SendFn = std::function<void(int fd, int status, const char* text, const std::string& body, const char* content_type)>;
using SendAllFn = std::function<bool(int fd, const std::string& data)>;
using TimingsFn = std::function<std::string(const GenerateStats& st)>;

inline void handle_tokenize(int fd, ServerEngine& engine, const std::string& body, const SendFn& send_resp) {
    try {
        mini_json::Value root = mini_json::Parser(body).parse();
        std::string content;
        if (root.is_object() && root.contains("content") && root.at("content").is_string()) {
            content = root.at("content").as_string();
        } else if (root.is_object() && root.contains("text") && root.at("text").is_string()) {
            content = root.at("text").as_string();
        }
        bool add_special = false;
        if (root.is_object() && root.contains("add_special") && std::holds_alternative<bool>(root.at("add_special").data)) {
            add_special = std::get<bool>(root.at("add_special").data);
        }
        auto ids = engine.tokenize(content, add_special);
        std::string out = "{\"tokens\":[";
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) out.push_back(',');
            out += std::to_string(ids[i]);
        }
        out += "]}";
        send_resp(fd, 200, "OK", out, "application/json");
    } catch (const std::exception& e) {
        send_resp(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + escape_json(e.what()) + "\"}}", "application/json");
    }
}

inline void handle_detokenize(int fd, ServerEngine& engine, const std::string& body, const SendFn& send_resp) {
    try {
        mini_json::Value root = mini_json::Parser(body).parse();
        std::vector<int32_t> ids;
        if (root.is_object() && root.contains("tokens") && root.at("tokens").is_array()) {
            for (const auto& v : root.at("tokens").as_array()) {
                ids.push_back(static_cast<int32_t>(v.as_i64()));
            }
        }
        std::string text = engine.detokenize(ids);
        send_resp(fd, 200, "OK", "{\"content\":\"" + escape_json(text) + "\"}", "application/json");
    } catch (const std::exception& e) {
        send_resp(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + escape_json(e.what()) + "\"}}", "application/json");
    }
}

inline void handle_metrics(int fd, ServerEngine& engine, const SendFn& send_resp) {
    std::string body = engine.metrics().render_prometheus(engine.ctx_size(), engine.is_busy());
    send_resp(fd, 200, "OK", body, "text/plain; version=0.0.4; charset=utf-8");
}

inline void handle_completions(int fd, ServerEngine& engine, const std::string& body,
                               const std::string& cors_origin, const SendFn& send_resp,
                               const SendAllFn& send_all_fn, const TimingsFn& timings_fn) {
    GenerateParams params;
    bool stream = false;
    try {
        mini_json::Value root = mini_json::Parser(body).parse();
        if (!root.is_object() || !root.contains("prompt") || !root.at("prompt").is_string()) {
            send_resp(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Expected string prompt\"}}", "application/json");
            return;
        }
        params.raw_prompt = root.at("prompt").as_string();
        if (root.contains("stream") && std::holds_alternative<bool>(root.at("stream").data))
            stream = std::get<bool>(root.at("stream").data);
        if (root.contains("max_tokens") && !root.at("max_tokens").is_null())
            params.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, root.at("max_tokens").as_i64()));
        if (root.contains("temperature") && !root.at("temperature").is_null())
            params.temperature = static_cast<float>(root.at("temperature").as_double());
        if (root.contains("top_p") && !root.at("top_p").is_null())
            params.top_p = static_cast<float>(root.at("top_p").as_double());
        if (root.contains("top_k") && !root.at("top_k").is_null())
            params.top_k = static_cast<int32_t>(root.at("top_k").as_i64());
        if (root.contains("min_p") && !root.at("min_p").is_null())
            params.min_p = static_cast<float>(root.at("min_p").as_double());
        if (root.contains("typical_p") && !root.at("typical_p").is_null())
            params.typical_p = static_cast<float>(root.at("typical_p").as_double());
        if (root.contains("dynatemp_range") && !root.at("dynatemp_range").is_null())
            params.dynatemp_range = static_cast<float>(root.at("dynatemp_range").as_double());
        if (root.contains("repeat_penalty") && !root.at("repeat_penalty").is_null())
            params.repeat_penalty = static_cast<float>(root.at("repeat_penalty").as_double());
        if (root.contains("presence_penalty") && !root.at("presence_penalty").is_null())
            params.presence_penalty = static_cast<float>(root.at("presence_penalty").as_double());
        if (root.contains("frequency_penalty") && !root.at("frequency_penalty").is_null())
            params.frequency_penalty = static_cast<float>(root.at("frequency_penalty").as_double());
        if (root.contains("repeat_last_n") && !root.at("repeat_last_n").is_null())
            params.repeat_last_n = static_cast<int32_t>(root.at("repeat_last_n").as_i64());
        if (root.contains("stop")) {
            const auto& sv = root.at("stop");
            if (sv.is_string()) params.stop.push_back(sv.as_string());
            else if (sv.is_array())
                for (const auto& item : sv.as_array())
                    if (item.is_string()) params.stop.push_back(item.as_string());
        }
    } catch (const std::exception& e) {
        send_resp(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + escape_json(e.what()) + "\"}}", "application/json");
        return;
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const std::string cid = "cmpl-neutralino-" + std::to_string(created);
    const std::string mid = escape_json(engine.model_id());
    try {
        if (stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                              "Access-Control-Allow-Origin: " + cors_origin + "\r\nConnection: close\r\n\r\n";
            if (!send_all_fn(fd, hdr)) return;
            GenerateStats st = engine.generate(params, [&](const StreamEvent& ev) -> bool {
                if (ev.kind != StreamEvent::Kind::Text) return true;
                return send_all_fn(fd, "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + mid
                    + "\",\"choices\":[{\"index\":0,\"text\":\"" + escape_json(ev.text) + "\",\"finish_reason\":null}]}\n\n");
            });
            send_all_fn(fd, "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":"
                + std::to_string(created) + ",\"model\":\"" + mid
                + "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + st.finish_reason
                + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt_tokens)
                + ",\"completion_tokens\":" + std::to_string(st.completion_tokens)
                + ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.completion_tokens)
                + "},\"timings\":" + timings_fn(st) + "}\n\ndata: [DONE]\n\n");
        } else {
            std::string full;
            GenerateStats st = engine.generate(params, [&](const StreamEvent& ev) -> bool {
                if (ev.kind == StreamEvent::Kind::Text) full += ev.text;
                return true;
            });
            send_resp(fd, 200, "OK", "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":"
                + std::to_string(created) + ",\"model\":\"" + mid
                + "\",\"choices\":[{\"index\":0,\"text\":\"" + escape_json(full) + "\",\"finish_reason\":\"" + st.finish_reason
                + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt_tokens)
                + ",\"completion_tokens\":" + std::to_string(st.completion_tokens)
                + ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.completion_tokens)
                + "},\"timings\":" + timings_fn(st) + "}", "application/json");
        }
    } catch (const std::invalid_argument& e) {
        send_resp(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + escape_json(e.what()) + "\"}}", "application/json");
    }
}

} // namespace neutralino::http_extra
