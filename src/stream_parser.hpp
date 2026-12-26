#pragma once

#include "mini_json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace neutralino {

struct StreamEvent {
    enum class Kind { Text, ToolCall };
    Kind kind = Kind::Text;
    std::string text;
    std::string tool_name;
    std::string tool_args_json;
};

/**
 * Stateful parser for FV51 native output tags:
 *   <|content_text|>...<|end_message|>
 *   <|content_thinking|>...<|end_message|>
 *   <|message_model|><tool_name><|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>
 *   <|content_model_end_sampling|>
 *
 * Converts thinking blocks to <think>...</think> and tool invocations to
 * structured OpenAI tool_call events for Astrolabe IDE.
 */
class NeutralinoStreamParser {
public:
    using EmitFn = std::function<bool(const StreamEvent&)>;

    explicit NeutralinoStreamParser(bool start_in_text = true)
        : mode_(start_in_text ? Mode::Text : Mode::Idle) {}

    bool had_tool_call() const { return had_tool_call_; }
    bool aborted() const { return aborted_; }

    bool push(const std::string& piece, const EmitFn& emit) {
        if (aborted_) return false;
        buf_ += piece;
        return drain(false, emit);
    }

    bool finish(const EmitFn& emit) {
        if (aborted_) return false;
        return drain(true, emit);
    }

private:
    enum class Mode { Idle, Text, Thinking, ToolJson, Header };

    static void dump_json(std::string& out, const mini_json::Value& v) {
        if (v.is_null()) { out += "null"; return; }
        if (auto b = std::get_if<bool>(&v.data)) { out += (*b ? "true" : "false"); return; }
        if (auto i = std::get_if<int64_t>(&v.data)) { out += std::to_string(*i); return; }
        if (auto d = std::get_if<double>(&v.data)) { out += std::to_string(*d); return; }
        if (auto s = std::get_if<std::string>(&v.data)) {
            out.push_back('"');
            for (unsigned char c : *s) {
                switch (c) {
                    case '"':  out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\b': out += "\\b"; break;
                    case '\f': out += "\\f"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    default:
                        if (c < 0x20) {
                            char tmp[8];
                            std::snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                            out += tmp;
                        } else {
                            out.push_back(static_cast<char>(c));
                        }
                }
            }
            out.push_back('"');
            return;
        }
        if (auto arr = std::get_if<mini_json::Array>(&v.data)) {
            out.push_back('[');
            for (size_t k = 0; k < arr->size(); ++k) {
                if (k) out.push_back(',');
                dump_json(out, (*arr)[k]);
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
                dump_json(out, mini_json::Value{kv.first});
                out.push_back(':');
                dump_json(out, *kv.second);
            }
            out.push_back('}');
        }
    }

    static size_t safe_utf8_len(const std::string& s) {
        size_t n = s.size();
        if (n == 0) return 0;
        size_t i = n;
        while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) --i;
        if (i == 0) return 0;
        unsigned char lead = static_cast<unsigned char>(s[i - 1]);
        size_t expected = 1;
        if ((lead & 0xE0u) == 0xC0u) expected = 2;
        else if ((lead & 0xF0u) == 0xE0u) expected = 3;
        else if ((lead & 0xF8u) == 0xF0u) expected = 4;
        return (n - (i - 1) < expected) ? (i - 1) : n;
    }

    bool emit_text(const std::string& t, const EmitFn& emit) {
        if (t.empty()) return true;
        if (!emit({ StreamEvent::Kind::Text, t, "", "" })) {
            aborted_ = true;
            return false;
        }
        return true;
    }

    bool emit_tool_json(const std::string& raw, const EmitFn& emit) {
        try {
            mini_json::Value root = mini_json::Parser(raw).parse();
            if (!root.is_object()) return true;
            std::string name = header_name_;
            if (root.contains("name") && root.at("name").is_string()) {
                name = root.at("name").as_string();
            }
            if (name.empty()) return true;
            std::string args_str = "{}";
            if (root.contains("args")) {
                args_str.clear();
                dump_json(args_str, root.at("args"));
            } else if (root.contains("arguments")) {
                args_str.clear();
                dump_json(args_str, root.at("arguments"));
            }
            had_tool_call_ = true;
            if (!emit({ StreamEvent::Kind::ToolCall, "", name, args_str })) {
                aborted_ = true;
                return false;
            }
        } catch (...) {
            // Fall back to emitting raw text only if completely malformed
        }
        return true;
    }

    bool drain(bool eof, const EmitFn& emit) {
        while (!buf_.empty()) {
            size_t tag_pos = buf_.find("<|");
            if (tag_pos == std::string::npos) {
                if (mode_ == Mode::Text || mode_ == Mode::Thinking) {
                    size_t hold = (!eof && buf_.back() == '<') ? 1 : 0;
                    size_t avail = buf_.size() - hold;
                    size_t ok = eof ? avail : safe_utf8_len(buf_.substr(0, avail));
                    if (ok > 0) {
                        std::string chunk = buf_.substr(0, ok);
                        buf_.erase(0, ok);
                        if (!emit_text(chunk, emit)) return false;
                    }
                    break;
                }
                if (eof && mode_ == Mode::ToolJson) {
                    emit_tool_json(buf_, emit);
                    buf_.clear();
                }
                break;
            }

            if (tag_pos > 0) {
                std::string before = buf_.substr(0, tag_pos);
                buf_.erase(0, tag_pos);
                if (mode_ == Mode::Text || mode_ == Mode::Thinking) {
                    if (!emit_text(before, emit)) return false;
                } else if (mode_ == Mode::ToolJson) {
                    tool_buf_ += before;
                } else if (mode_ == Mode::Header) {
                    header_name_ += before;
                }
            }

            size_t end_pos = buf_.find("|>");
            if (end_pos == std::string::npos) {
                if (eof) buf_.clear();
                break;
            }

            std::string tag = buf_.substr(0, end_pos + 2);
            buf_.erase(0, end_pos + 2);

            if (tag == "<|content_model_end_sampling|>" || tag == "<|endoftext|>") {
                if (mode_ == Mode::Thinking) {
                    if (!emit_text("</think>", emit)) return false;
                } else if (mode_ == Mode::ToolJson) {
                    if (!emit_tool_json(tool_buf_, emit)) return false;
                    tool_buf_.clear();
                }
                mode_ = Mode::Idle;
                return false;
            } else if (tag == "<|end_message|>") {
                if (mode_ == Mode::Thinking) {
                    if (!emit_text("</think>", emit)) return false;
                } else if (mode_ == Mode::ToolJson) {
                    if (!emit_tool_json(tool_buf_, emit)) return false;
                    tool_buf_.clear();
                }
                header_name_.clear();
                mode_ = Mode::Idle;
            } else if (tag == "<|message_model|>") {
                header_name_.clear();
                mode_ = Mode::Header;
            } else if (tag == "<|content_text|>") {
                mode_ = Mode::Text;
            } else if (tag == "<|content_thinking|>") {
                mode_ = Mode::Thinking;
                if (!emit_text("<think>", emit)) return false;
            } else if (tag == "<|content_invoke_tool_json|>") {
                tool_buf_.clear();
                mode_ = Mode::ToolJson;
            }
            // Ignore any other unknown <|...|> control tags cleanly
        }
        if (eof && mode_ == Mode::Thinking) {
            emit_text("</think>", emit);
            mode_ = Mode::Idle;
        }
        if (eof && mode_ == Mode::ToolJson && !tool_buf_.empty()) {
            emit_tool_json(tool_buf_, emit);
            tool_buf_.clear();
            mode_ = Mode::Idle;
        }
        return true;
    }

    Mode mode_ = Mode::Text;
    std::string buf_;
    std::string header_name_;
    std::string tool_buf_;
    bool had_tool_call_ = false;
    bool aborted_ = false;
};

} // namespace neutralino
