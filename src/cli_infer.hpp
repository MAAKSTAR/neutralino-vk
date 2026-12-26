#pragma once

#include "fv51_loader.hpp"
#include "vk_context.hpp"

#include <cstdint>
#include <string>

namespace neutralino {

int run_cli_inference(
    VkContext& vk,
    const Fv51Weights& weights,
    const std::string& model_dir,
    const std::string& prompt,
    uint32_t max_new_tokens,
    const std::string& reasoning_effort = "none");

} // namespace neutralino
