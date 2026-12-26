#include "http_server.hpp"
#include "http_extra.hpp"
#include "mini_json.hpp"
#include "sampling.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <map>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

namespace neutralino {
namespace {

volatile sig_atomic_t g_stop = 0;
std::string g_cors_origin = "*";
void handle_sig(int) { g_stop = 1; }

void dump_canonical(std::string& out, const mini_json::Value& v) {
    if (v.is_null()) { out += "null"; return; }
    if (auto b = std::get_if<bool>(&v.data)) { out += (*b ? "true" : "false"); return; }
    if (auto i = std::get_if<int64_t>(&v.data)) { out += std::to_string(*i); return; }
    if (auto d = std::get_if<double>(&v.data)) {
        std::ostringstream oss; oss << *d; out += oss.str(); return;
    }
    if (auto s = std::get_if<std::string>(&v.data)) {
        out.push_back('"'); out += escape_json(*s); out.push_back('"'); return;
    }
    if (auto arr = std::get_if<mini_json::Array>(&v.data)) {
        out.push_back('[');
        for (size_t k = 0; k < arr->size(); ++k) {
            if (k) out.push_back(',');
            dump_canonical(out, (*arr)[k]);
        }
        out.push_back(']');
        return;
    }
    if (auto obj = std::get_if<mini_json::Object>(&v.data)) {
        std::map<std::string, const mini_json::Value*> sorted;
        for (const auto& kv : *obj) sorted[kv.first] = &kv.second;
        out.push_back('{');
        bool first = true;
        for (const auto& kv : sorted) {
            if (!first) out.push_back(',');
            first = false;
            out.push_back('"'); out += escape_json(kv.first); out += "\":";
            dump_canonical(out, *kv.second);
        }
        out.push_back('}');
    }
}

std::string build_tools_spec_json(const mini_json::Value& tools_val) {
    if (!tools_val.is_array() || tools_val.as_array().empty()) return "";
    std::string out = "[";
    bool first = true;
    for (const auto& t : tools_val.as_array()) {
        if (!t.is_object()) continue;
        const mini_json::Value& fn = t.contains("function") && t.at("function").is_object()
            ? t.at("function") : t;
        if (!fn.contains("name") || !fn.at("name").is_string()) continue;
        if (!first) out.push_back(',');
        first = false;
        std::string desc = (fn.contains("description") && fn.at("description").is_string())
            ? fn.at("description").as_string() : "";
        std::string type = (t.contains("type") && t.at("type").is_string())
            ? t.at("type").as_string() : "function";
        out += "{\"description\":\""; out += escape_json(desc);
        out += "\",\"name\":\""; out += escape_json(fn.at("name").as_string());
        out += "\",\"parameters\":";
        if (fn.contains("parameters") && fn.at("parameters").is_object()) {
            dump_canonical(out, fn.at("parameters"));
        } else {
            out += "{}";
        }
        out += ",\"type\":\""; out += escape_json(type); out += "\"}";
    }
    out.push_back(']');
    return first ? "" : out;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

void send_response(int fd, int status, const char* status_text, const std::string& body, const char* content_type) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Access-Control-Allow-Origin: " << g_cors_origin << "\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n" << body;
    send_all(fd, oss.str());
}

void send_json(int fd, int status, const char* status_text, const std::string& body) {
    send_response(fd, status, status_text, body, "application/json");
}

void send_cors(int fd) {
    send_all(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: " + g_cors_origin + "\r\n"
                 "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                 "Content-Length: 0\r\nConnection: close\r\n\r\n");
}

std::string decode_chunked(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos) break;
        size_t sz = std::strtoul(raw.substr(pos, nl - pos).c_str(), nullptr, 16);
        pos = nl + 2;
        if (sz == 0 || pos + sz > raw.size()) break;
        out.append(raw, pos, sz);
        pos += sz + 2;
    }
    return out;
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& auth_hdr, std::string& body) {
    std::string buf; buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (16u << 20)) return false;
    }
    std::string hdr = buf.substr(0, hdr_end);
    body = buf.substr(hdr_end + 4);
    std::istringstream rl(hdr.substr(0, hdr.find("\r\n")));
    rl >> method >> path;
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);
    std::string low_hdr = hdr;
    for (char& c : low_hdr) if (c >= 'A' && c <= 'Z') c = char(c + 32);
    auth_hdr.clear();
    size_t ap = low_hdr.find("authorization:");
    if (ap != std::string::npos) {
        size_t vs = ap + 14;
        while (vs < hdr.size() && (hdr[vs] == ' ' || hdr[vs] == '\t')) ++vs;
        size_t ve = hdr.find("\r\n", vs);
        auth_hdr = hdr.substr(vs, ve == std::string::npos ? std::string::npos : ve - vs);
    }
    bool is_chunked = (low_hdr.find("transfer-encoding:") != std::string::npos &&
                       low_hdr.find("chunked") != std::string::npos);
    size_t content_len = 0;
    size_t cl_pos = low_hdr.find("content-length:");
    if (cl_pos != std::string::npos) {
        size_t vs = cl_pos + 15;
        while (vs < low_hdr.size() && (low_hdr[vs] == ' ' || low_hdr[vs] == '\t')) ++vs;
        content_len = std::strtoul(low_hdr.c_str() + vs, nullptr, 10);
    }
    if (is_chunked) {
        while (body.find("0\r\n\r\n") == std::string::npos) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, static_cast<size_t>(n));
            if (body.size() > (16u << 20)) return false;
        }
        body = decode_chunked(body);
    } else {
        while (body.size() < content_len) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, static_cast<size_t>(n));
            if (body.size() > (16u << 20)) return false;
        }
        if (body.size() > content_len) body.resize(content_len);
    }
    return true;
}

std::string extract_content_text(const mini_json::Value& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_array()) {
        std::string out;
        for (const auto& item : v.as_array()) {
            if (item.is_object() && item.contains("text") && item.at("text").is_string()) {
                if (!out.empty()) out.push_back('\n');
                out += item.at("text").as_string();
            }
        }
        return out;
    }
    return "";
}

std::string timings_json(const GenerateStats& st) {
    // Match llama.cpp contract: prompt_n is the number of UNCAHCHED prompt tokens evaluated.
    uint32_t eval_n = (st.prompt_tokens >= st.cached_tokens) ? (st.prompt_tokens - st.cached_tokens) : st.prompt_tokens;
    double p_tps = (st.prompt_ms > 0.01 && eval_n > 0) ? (eval_n * 1000.0 / st.prompt_ms) : 0.0;
    double d_tps = (st.predicted_ms > 0.01 && st.completion_tokens > 1)
        ? ((st.completion_tokens - 1) * 1000.0 / st.predicted_ms) : 0.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
        "{\"prompt_n\":%u,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
        "\"cache_n\":%u,\"predicted_n\":%u,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f}",
        eval_n, st.prompt_ms, p_tps,
        st.cached_tokens, st.completion_tokens, st.predicted_ms, d_tps);
    return std::string(buf);
}

void handle_chat_completions(int fd, ServerEngine& engine, const std::string& body) {
    GenerateParams params;
    bool stream = false;
    uint32_t tool_count = 0;
    try {
        mini_json::Value root = mini_json::Parser(body).parse();
        if (!root.is_object()) {
            send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Expected JSON object\"}}");
            return;
        }
        if (root.contains("stream") && std::holds_alternative<bool>(root.at("stream").data))
            stream = std::get<bool>(root.at("stream").data);
        if (root.contains("max_tokens") && !root.at("max_tokens").is_null())
            params.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, root.at("max_tokens").as_i64()));
        else if (root.contains("max_completion_tokens") && !root.at("max_completion_tokens").is_null())
            params.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, root.at("max_completion_tokens").as_i64()));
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
        if (root.contains("seed") && !root.at("seed").is_null())
            params.seed = root.at("seed").as_i64();
        if (root.contains("reasoning_effort") && root.at("reasoning_effort").is_string()) {
            params.reasoning_effort = root.at("reasoning_effort").as_string();
            params.effort_explicit = true;
            params.enable_thinking = (params.reasoning_effort != "none" && params.reasoning_effort != "off");
        }
        if (root.contains("tools") && root.at("tools").is_array()) {
            tool_count = static_cast<uint32_t>(root.at("tools").as_array().size());
            params.tools_json = build_tools_spec_json(root.at("tools"));
        }
        if (root.contains("stop")) {
            const auto& sv = root.at("stop");
            if (sv.is_string()) params.stop.push_back(sv.as_string());
            else if (sv.is_array())
                for (const auto& item : sv.as_array())
                    if (item.is_string()) params.stop.push_back(item.as_string());
        }
        if (root.contains("messages") && root.at("messages").is_array()) {
            for (const auto& mv : root.at("messages").as_array()) {
                if (!mv.is_object()) continue;
                ChatMessage cm;
                cm.role = mv.contains("role") && mv.at("role").is_string() ? mv.at("role").as_string() : "user";
                if (mv.contains("content")) cm.content = extract_content_text(mv.at("content"));
                if (mv.contains("name") && mv.at("name").is_string()) cm.name = mv.at("name").as_string();
                if (mv.contains("tool_call_id") && mv.at("tool_call_id").is_string())
                    cm.tool_call_id = mv.at("tool_call_id").as_string();
                if (mv.contains("reasoning_content") && mv.at("reasoning_content").is_string())
                    cm.reasoning_content = mv.at("reasoning_content").as_string();
                if (mv.contains("tool_calls") && mv.at("tool_calls").is_array()) {
                    for (const auto& tcv : mv.at("tool_calls").as_array()) {
                        if (!tcv.is_object()) continue;
                        ToolCall tc;
                        if (tcv.contains("id") && tcv.at("id").is_string()) tc.id = tcv.at("id").as_string();
                        const mini_json::Value& fn = tcv.contains("function") && tcv.at("function").is_object()
                            ? tcv.at("function") : tcv;
                        if (fn.contains("name") && fn.at("name").is_string()) tc.name = fn.at("name").as_string();
                        if (fn.contains("arguments")) {
                            if (fn.at("arguments").is_string()) tc.arguments_json = fn.at("arguments").as_string();
                            else if (fn.at("arguments").is_object()) {
                                tc.arguments_json.clear();
                                dump_canonical(tc.arguments_json, fn.at("arguments"));
                            }
                        }
                        if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                    }
                }
                params.messages.push_back(std::move(cm));
            }
        }
    } catch (const std::exception& e) {
        send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + escape_json(e.what()) + "\"}}");
        return;
    }
    if (params.messages.empty()) {
        send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"messages array is empty\"}}");
        return;
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const std::string cid = "chatcmpl-neutralino-" + std::to_string(created);
    const std::string mid = escape_json(engine.model_id());
    std::cout << "[IN] msgs=" << params.messages.size() << " tools=" << tool_count
              << " stream=" << stream << " max_tok=" << params.max_tokens << "\n" << std::flush;

    uint32_t tc_idx = 0;
    if (stream) {
        const std::string hdr =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: " + g_cors_origin + "\r\nConnection: close\r\n\r\n";
        if (!send_all(fd, hdr)) return;
        send_all(fd, "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
            + std::to_string(created) + ",\"model\":\"" + mid
            + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");

        GenerateStats st = engine.generate(params, [&](const StreamEvent& ev) -> bool {
            if (ev.kind == StreamEvent::Kind::ToolCall) {
                std::string tcid = "call_n2_" + std::to_string(created) + "_" + std::to_string(tc_idx);
                std::string tev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    + std::to_string(created) + ",\"model\":\"" + mid
                    + "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(tc_idx)
                    + ",\"id\":\"" + tcid + "\",\"type\":\"function\",\"function\":{\"name\":\""
                    + escape_json(ev.tool_name) + "\",\"arguments\":\"" + escape_json(ev.tool_args_json)
                    + "\"}}]},\"finish_reason\":null}]}\n\n";
                ++tc_idx;
                return send_all(fd, tev);
            }
            std::string tev = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                + std::to_string(created) + ",\"model\":\"" + mid
                + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + escape_json(ev.text)
                + "\"},\"finish_reason\":null}]}\n\n";
            return send_all(fd, tev);
        });

        send_all(fd, "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
            + std::to_string(created) + ",\"model\":\"" + mid
            + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + st.finish_reason
            + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt_tokens)
            + ",\"completion_tokens\":" + std::to_string(st.completion_tokens)
            + ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.completion_tokens)
            + "},\"timings\":" + timings_json(st) + "}\n\ndata: [DONE]\n\n");
        std::cout << "[REQ] prompt=" << st.prompt_tokens << " (cached=" << st.cached_tokens << ") "
                  << st.prompt_ms << "ms | gen=" << st.completion_tokens << " " << st.predicted_ms
                  << "ms | tc=" << tc_idx << " | fin=" << st.finish_reason << " ("
                  << (st.predicted_ms > 0.01 && st.completion_tokens > 1 ? ((st.completion_tokens - 1) * 1000.0 / st.predicted_ms) : 0.0)
                  << " tok/s)\n" << std::flush;
    } else {
        std::string full, tcs_json;
        GenerateStats st = engine.generate(params, [&](const StreamEvent& ev) -> bool {
            if (ev.kind == StreamEvent::Kind::ToolCall) {
                if (!tcs_json.empty()) tcs_json.push_back(',');
                std::string tcid = "call_n2_" + std::to_string(created) + "_" + std::to_string(tc_idx++);
                tcs_json += "{\"id\":\"" + tcid + "\",\"type\":\"function\",\"function\":{\"name\":\""
                    + escape_json(ev.tool_name) + "\",\"arguments\":\"" + escape_json(ev.tool_args_json) + "\"}}";
            } else {
                full += ev.text;
            }
            return true;
        });
        std::string msg = "{\"role\":\"assistant\",\"content\":\"" + escape_json(full) + "\"";
        if (!tcs_json.empty()) msg += ",\"tool_calls\":[" + tcs_json + "]";
        msg += "}";
        send_json(fd, 200, "OK", "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":"
            + std::to_string(created) + ",\"model\":\"" + mid
            + "\",\"choices\":[{\"index\":0,\"message\":" + msg + ",\"finish_reason\":\"" + st.finish_reason
            + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt_tokens)
            + ",\"completion_tokens\":" + std::to_string(st.completion_tokens)
            + ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.completion_tokens)
            + "},\"timings\":" + timings_json(st) + "}");
    }
}

} // namespace

int run_http_server(ServerEngine& engine, const std::string& host, uint16_t port) {
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGPIPE, SIG_IGN);
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return 1;
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) { ::close(srv); return 1; }
    if (::listen(srv, 16) < 0) { ::close(srv); return 1; }
    const auto& opts = engine.options();
    g_cors_origin = opts.cors_origin.empty() ? "*" : opts.cors_origin;
    std::cout << "[HTTP] Listening on http://" << host << ":" << port << "/v1"
              << (opts.api_key.empty() ? "" : " (auth=Bearer)")
              << (opts.enable_metrics ? " (metrics=ON)" : "") << "\n" << std::flush;
    while (!g_stop) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) { if (errno == EINTR) continue; break; }
        if (opts.timeout_sec > 0) {
            timeval tv { static_cast<time_t>(opts.timeout_sec), 0 };
            ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        }
        std::string method, path, auth_hdr, body;
        if (read_http_request(cli, method, path, auth_hdr, body)) {
            if (method == "OPTIONS") {
                send_cors(cli);
            } else if (!opts.api_key.empty() && path != "/health" && path != "/v1/health" &&
                       auth_hdr != ("Bearer " + opts.api_key)) {
                send_json(cli, 401, "Unauthorized", "{\"error\":{\"message\":\"Invalid or missing API key\"}}");
            } else if (method == "GET" && (path == "/health" || path == "/v1/health")) {
                send_json(cli, 200, "OK", "{\"status\":\"ok\",\"model\":\"" + escape_json(engine.model_id()) + "\",\"ctx_size\":" + std::to_string(engine.ctx_size()) + "}");
            } else if (method == "GET" && path == "/metrics" && opts.enable_metrics) {
                http_extra::handle_metrics(cli, engine, send_response);
            } else if (method == "POST" && (path == "/tokenize" || path == "/v1/tokenize")) {
                http_extra::handle_tokenize(cli, engine, body, send_response);
            } else if (method == "POST" && (path == "/detokenize" || path == "/v1/detokenize")) {
                http_extra::handle_detokenize(cli, engine, body, send_response);
            } else if (method == "GET" && path == "/props") {
                std::ostringstream oss;
                oss << "{\"default_generation_settings\":{\"n_ctx\":" << engine.ctx_size()
                    << ",\"params\":{\"temperature\":" << opts.temperature
                    << ",\"top_p\":" << opts.top_p
                    << ",\"top_k\":" << opts.top_k
                    << ",\"min_p\":" << opts.min_p
                    << ",\"typical_p\":" << opts.typical_p
                    << ",\"dynatemp_range\":" << opts.dynatemp_range
                    << ",\"repeat_penalty\":" << opts.repeat_penalty
                    << ",\"presence_penalty\":" << opts.presence_penalty
                    << ",\"frequency_penalty\":" << opts.frequency_penalty
                    << ",\"repeat_last_n\":" << opts.repeat_last_n
                    << ",\"n_predict\":" << (opts.max_tokens > 0 ? opts.max_tokens : 1024)
                    << "}},\"total_slots\":1,\"model_alias\":\"" << escape_json(engine.model_id())
                    << "\",\"cache_type_k\":\"q8_0\",\"cache_type_v\":\"q8_0\""
                    << ",\"reasoning_effort\":\"" << escape_json(opts.reasoning_effort)
                    << "\",\"reasoning_format\":\"" << escape_json(opts.reasoning_format) << "\"}";
                send_json(cli, 200, "OK", oss.str());
            } else if (method == "GET" && path == "/slots" && opts.enable_slots) {
                send_json(cli, 200, "OK", "[{\"id\":0,\"n_ctx\":" + std::to_string(engine.ctx_size())
                    + ",\"is_processing\":" + (engine.is_busy() ? "true" : "false") + "}]");
            } else if (method == "GET" && path == "/v1/models") {
                send_json(cli, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"" + escape_json(engine.model_id())
                    + "\",\"object\":\"model\",\"owned_by\":\"neutralino-vk\",\"max_context_length\":" + std::to_string(engine.ctx_size())
                    + ",\"meta\":{\"n_ctx\":" + std::to_string(engine.ctx_size()) + ",\"cache_type_k\":\"q8_0\",\"cache_type_v\":\"q8_0\"}}]}");
            } else if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
                http_extra::handle_completions(cli, engine, body, g_cors_origin, send_response,
                    [](int sfd, const std::string& d) { return send_all(sfd, d); }, timings_json);
            } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
                handle_chat_completions(cli, engine, body);
            } else {
                send_json(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
            }
        }
        ::close(cli);
    }
    ::close(srv);
    return 0;
}

} // namespace neutralino
