#pragma once

#include "server_engine.hpp"

#include <cstdint>
#include <string>

namespace neutralino {

/**
 * Minimal zero-dependency OpenAI-compatible HTTP/1.1 server for Astrolabe IDE.
 * Endpoints:
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/chat/completions  (streaming SSE and non-streaming JSON + timings)
 */
int run_http_server(
    ServerEngine& engine,
    const std::string& host,
    uint16_t port);

} // namespace neutralino
