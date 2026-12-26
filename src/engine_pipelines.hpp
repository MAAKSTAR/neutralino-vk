#pragma once

#include "engine_types.hpp"
#include "vk_context.hpp"

#include <string>

namespace neutralino {

/**
 * Loads all 18 compiled Vulkan compute pipelines from spv_dir with exact
 * descriptor layout counts and push-constant sizes matching the shader sources.
 */
EnginePipelines load_engine_pipelines(VkContext& vk, const std::string& spv_dir);

void destroy_engine_pipelines(VkContext& vk, EnginePipelines& pipes);

} // namespace neutralino
