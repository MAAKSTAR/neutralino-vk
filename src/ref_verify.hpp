#pragma once

#include "fv51_loader.hpp"
#include "vk_context.hpp"

namespace neutralino {

/**
 * Verifies core Vulkan shaders against exact FP32 CPU reference math
 * using real packed tensors from model-fv51.weights.
 * Returns true if every check passes within tolerance.
 */
bool verify_all_shaders(VkContext& vk, const Fv51Weights& weights);

} // namespace neutralino
