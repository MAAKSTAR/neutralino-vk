#pragma once

#include <optional>
#include <string>
#include <vector>

namespace neutralino {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json = "{}"; // JSON object string
};

struct ChatMessage {
    std::string role;              // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content; // optional assistant thinking block
    std::string name;              // optional tool/assistant name
    std::string tool_call_id;      // optional for role == "tool"
    std::vector<ToolCall> tool_calls;
};

/**
 * Formats chat messages matching the model's chat_template.jinja.
 *
 * reasoning_effort: "none", "minimal", "low", "medium", "high", "xhigh", "max",
 *                   or a numeric string in [0.0, 0.99].
 * enable_thinking:  when false, forces Thinking effort level: 0 and suppresses thinking.
 * add_generation_prompt: when true and thinking is suppressed (and last message is not
 *                        assistant), appends "<|message_model|><|content_text|>".
 */
std::string format_chat(
    const std::vector<ChatMessage>& messages,
    const std::string& reasoning_effort = "medium",
    bool enable_thinking = true,
    bool add_generation_prompt = true,
    const std::string& tools_json = "");

std::string format_chat(
    const std::vector<ChatMessage>& messages,
    std::optional<double> reasoning_effort,
    bool enable_thinking = true,
    bool add_generation_prompt = true);

} // namespace neutralino
