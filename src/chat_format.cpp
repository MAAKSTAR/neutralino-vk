#include "chat_format.hpp"
#include "mini_json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace neutralino {

namespace {

constexpr const char* kDefaultIdentity =
    "You are FV51, an AI assistant by Fermion Research.";

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string format_effort_num(double num) {
    if (num == 0.0) return "0";
    std::ostringstream oss;
    oss << std::setprecision(15) << num;
    return oss.str();
}

double parse_effort(const std::string& effort_str, bool enable_thinking) {
    if (!enable_thinking) return 0.0;
    std::string key = to_lower(trim(effort_str));
    if (key.empty()) return 0.45;
    static const std::unordered_map<std::string, double> kEffortMap = {
        {"none", 0.0},
        {"minimal", 0.1},
        {"low", 0.2},
        {"medium", 0.45},
        {"high", 0.8},
        {"xhigh", 0.95},
        {"max", 0.95},
    };
    auto it = kEffortMap.find(key);
    if (it != kEffortMap.end()) return it->second;

    size_t idx = 0;
    double val = 0.0;
    try {
        val = std::stod(key, &idx);
    } catch (...) {
        throw std::invalid_argument("Unknown reasoning_effort: " + effort_str);
    }
    if (idx != key.size()) {
        throw std::invalid_argument("Unknown reasoning_effort: " + effort_str);
    }
    return val;
}

void write_json_string(std::string& out, const std::string& s) {
    static constexpr const char* kHex = "0123456789abcdef";
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '<': out += "\\u003c"; break;
            case '>': out += "\\u003e"; break;
            case '&': out += "\\u0026"; break;
            case '\'': out += "\\u0027"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0x0F]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void write_canonical_json(std::string& out, const mini_json::Value& v, bool sort_keys) {
    if (v.is_null()) { out += "null"; return; }
    if (const auto* b = std::get_if<bool>(&v.data)) { out += (*b ? "true" : "false"); return; }
    if (const auto* i = std::get_if<int64_t>(&v.data)) { out += std::to_string(*i); return; }
    if (const auto* d = std::get_if<double>(&v.data)) {
        std::ostringstream oss;
        oss << std::setprecision(15) << *d;
        out += oss.str();
        return;
    }
    if (v.is_string()) { write_json_string(out, v.as_string()); return; }
    if (v.is_array()) {
        out.push_back('[');
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            write_canonical_json(out, arr[i], sort_keys);
        }
        out.push_back(']');
        return;
    }
    if (v.is_object()) {
        out.push_back('{');
        const auto& obj = v.as_object();
        if (sort_keys) {
            std::map<std::string, const mini_json::Value*> sorted;
            for (const auto& [k, val] : obj) sorted[k] = &val;
            bool first = true;
            for (const auto& [k, val] : sorted) {
                if (!first) out.push_back(',');
                first = false;
                write_json_string(out, k);
                out.push_back(':');
                write_canonical_json(out, *val, sort_keys);
            }
        }
        out.push_back('}');
    }
}

std::string role_to_token(const std::string& role) {
    if (role == "user") return "<|message_user|>";
    if (role == "assistant") return "<|message_model|>";
    if (role == "system" || role == "developer") return "<|message_system|>";
    if (role == "tool") return "<|message_tool|>";
    throw std::invalid_argument("Unknown message role: " + role);
}

std::string format_chat_impl(
    const std::vector<ChatMessage>& messages,
    double effort_num,
    bool enable_thinking,
    bool add_generation_prompt,
    const std::string& tools_json = "") {

    const double num = enable_thinking ? effort_num : 0.0;
    if (std::isnan(num) || num < 0.0 || num > 0.99) {
        throw std::invalid_argument("reasoning_effort must be in [0.0, 0.99]");
    }
    const bool suppress_thinking = (!enable_thinking) || (num == 0.0);

    auto emit_thinking_effort = [&]() -> std::string {
        return "<|message_system|><|content_text|>Thinking effort level: "
               + format_effort_num(num) + "<|end_message|>";
    };

    std::string out;
    if (!tools_json.empty()) {
        out += "<|message_system|>tool_declare<|content_xml|>";
        out += tools_json;
        out += "<|end_message|>";
    }
    bool has_sys = false;
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            has_sys = true;
            break;
        }
    }
    if (!has_sys) {
        out += "<|message_system|><|content_text|>";
        out += kDefaultIdentity;
        out += "<|end_message|>";
    }

    bool effort_emitted = false;
    bool sys_id_done = false;

    for (const auto& m : messages) {
        std::string rtok = role_to_token(m.role);
        if (!effort_emitted && m.role != "system" && m.role != "developer") {
            out += emit_thinking_effort();
            effort_emitted = true;
        }

        if (m.role == "tool") {
            if (!m.name.empty()) {
                rtok += m.name;
            } else if (!m.tool_call_id.empty()) {
                for (const auto& prev : messages) {
                    if (prev.role == "assistant") {
                        for (const auto& tc : prev.tool_calls) {
                            if (!tc.id.empty() && tc.id == m.tool_call_id && !tc.name.empty()) {
                                rtok += tc.name;
                            }
                        }
                    }
                }
            }
        } else if (m.role == "assistant" && !m.name.empty()) {
            rtok += m.name;
        }

        if (m.role == "assistant" && !m.reasoning_content.empty()) {
            out += rtok;
            out += "<|content_thinking|>";
            out += m.reasoning_content;
            out += "<|end_message|>";
        }

        const bool emit_content =
            !m.content.empty() ||
            !(m.role == "assistant" && (!m.tool_calls.empty() || !m.reasoning_content.empty()));

        if (emit_content) {
            out += rtok;
            out += "<|content_text|>";
            if ((m.role == "system" || m.role == "developer") && !sys_id_done) {
                sys_id_done = true;
                std::string c_trim = trim(m.content);
                std::string c_low = to_lower(c_trim);
                if (c_trim.empty()) {
                    out += kDefaultIdentity;
                } else if (c_low.find("neutrino") == std::string::npos) {
                    out += kDefaultIdentity;
                    out += "\n\n";
                    out += m.content;
                } else {
                    out += m.content;
                }
            } else {
                out += m.content;
            }
            out += "<|end_message|>";
        }

        if (m.role == "assistant" && !m.tool_calls.empty()) {
            for (const auto& tc : m.tool_calls) {
                if (tc.name.empty()) {
                    throw std::invalid_argument("tool call function name must be a string");
                }
                if (!m.name.empty() && m.name != tc.name) {
                    throw std::invalid_argument(
                        "assistant name " + m.name + " does not match its tool call " + tc.name);
                }
                mini_json::Value args = mini_json::parse(
                    tc.arguments_json.empty() ? "{}" : tc.arguments_json);
                if (!args.is_object()) {
                    throw std::invalid_argument("tool call arguments must be an object");
                }
                out += "<|message_model|>";
                out += tc.name;
                out += "<|content_invoke_tool_json|>{\"name\":";
                write_json_string(out, tc.name);
                out += ",\"args\":";
                write_canonical_json(out, args, true);
                out += "}<|end_message|>";
            }
        }

        if (m.role == "assistant") {
            out += "<|content_model_end_sampling|>";
        }
    }

    if (!effort_emitted) {
        out += emit_thinking_effort();
    }
    if (add_generation_prompt && suppress_thinking &&
        (messages.empty() || messages.back().role != "assistant")) {
        out += "<|message_model|><|content_text|>";
    }
    return out;
}

} // namespace

std::string format_chat(
    const std::vector<ChatMessage>& messages,
    const std::string& reasoning_effort,
    bool enable_thinking,
    bool add_generation_prompt,
    const std::string& tools_json) {
    double num = parse_effort(reasoning_effort, enable_thinking);
    return format_chat_impl(messages, num, enable_thinking, add_generation_prompt, tools_json);
}

std::string format_chat(
    const std::vector<ChatMessage>& messages,
    std::optional<double> reasoning_effort,
    bool enable_thinking,
    bool add_generation_prompt) {
    double num = reasoning_effort.value_or(0.45);
    return format_chat_impl(messages, num, enable_thinking, add_generation_prompt);
}

} // namespace neutralino
