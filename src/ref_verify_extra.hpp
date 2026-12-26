#pragma once

#include "fv51_loader.hpp"
#include "vk_context.hpp"

namespace neutralino {

bool verify_extra_shaders(VkContext& vk, const Fv51Weights& weights);

} // namespace neutralino
