#pragma once

#include "engine_types.hpp"
#include "fv51_loader.hpp"
#include "vk_context.hpp"

namespace neutralino {

/**
 * Uploads all FV51MAC1 weights (L00..L23, embed.*, head.*, side.*, router_bias,
 * codebooks) into device-local UMA slabs (<= 1.5 GB each) with zero full-tensor
 * FP16 inflation and properly aligned BufferSlice descriptors.
 */
EngineWeights upload_engine_weights(VkContext& vk, const Fv51Weights& fv51, const Inkling2Arch& arch);

void destroy_engine_weights(VkContext& vk, EngineWeights& ew);

} // namespace neutralino
