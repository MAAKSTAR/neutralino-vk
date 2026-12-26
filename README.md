# neutralino-vk

[![Build](https://github.com/MAAKSTAR/neutralino-vk/actions/workflows/build.yml/badge.svg)](https://github.com/MAAKSTAR/neutralino-vk/actions/workflows/build.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Vulkan 1.3](https://img.shields.io/badge/Vulkan-1.3-red.svg)](https://www.vulkan.org/)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux-lightgrey.svg)](#requirements)

Clean-room Vulkan 1.3 compute runtime for **FV51 (`Inkling2Loop`)** and its **EAGLE-3 v2 / DFlare (`FEAG3M01`)** speculative draft head.

Runs quantized weights directly on the GPU without dequantizing to FP16 in memory, with hardware WMMA (`16×16×16`) on RDNA 3/3.5/4 and NVIDIA, plus automatic portable `dp4a` / non-WMMA fallbacks for Intel Arc, Intel iGPUs, and AMD RDNA 2.

> **Clean-room notice:** This repository contains only clean-room runtime code and shaders built from public model weights/headers and published architecture literature. Model weights are **not** included and remain subject to their respective upstream licenses.

---

## Features

- **Direct-quantized Vulkan 1.3 execution**: Q8_0 ring KV cache, 4-bit/5-bit dense projections, INT8 trellis-coded MoE experts, 4-tier LM head, and Hadamard rotations.
- **Batched prefill + Flash-Attention**: Chunked `ubatch` prefill (default `512`, up to `1024`) with GQA-3 Q8_0 Flash-Attention.
- **Adaptive speculative decoding (`--spec-type draft`)**: Clean-room 3-layer EAGLE-3 v2 / DFlare draft runner (`~48 MB` fixed dual-KV rings regardless of context size), GPU argmax + exact softmax confidence gate (`--draft-p-min`), fast `B=1` fallback, and GPU partial `sconv` rollback (`<1 ms`).
- **N-gram self-speculation (`--spec-type ngram-simple`)**: Zero-extra-weights prompt lookup drafting.
- **Portable GPU backend**:
  - Automatic `VK_KHR_cooperative_matrix` (`16×16×16` `fp16→fp32` + `int8→int32`) capability probe with automatic non-WMMA + `dp4a` (`dotPacked4x8EXT`) fallback.
  - Pure `DEVICE_LOCAL` chunked `64 MB` staging upload for discrete GPUs without Resizable BAR (ReBAR/SAM).
  - Slab allocation clamped to `75%` of `maxMemoryAllocationSize`.
  - Safe `subgroupSizeControl` probing (`requiredSubgroupSize = 32` when supported).
- **OpenAI-compatible HTTP server**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/props`, `/slots`, `/metrics`, `/tokenize`, `/detokenize`, SSE streaming, reasoning effort/budget controls, and tool-call parsing.

---

## GPU Compatibility

| GPU Family | Backend Path | Status |
|---|---|---|
| AMD Radeon 700M / 800M / 8050S / 8060S (RDNA 3 / 3.5) | `wmma16=ON`, direct UMA | Runtime-verified (Radeon 760M, Linux RADV) |
| AMD RX 7000 / RX 9000 (RDNA 3 / 4) | `wmma16=ON`, ReBAR or staging | Compatible (Vulkan 1.3 RADV) |
| AMD Radeon 600M / RX 6000 (RDNA 2) | `wmma16=FALLBACK` (`dp4a`) | Fallback path verified via `NEUTRALINO_NO_WMMA=1` |
| Intel Arc (Alchemist / Battlemage) & Core Ultra iGPUs | `wmma16=FALLBACK` (`dp4a`), ReBAR or staging | Spec-aligned for ANV; not yet tested on physical Arc hardware |
| NVIDIA RTX (Vulkan 1.3) | `wmma16=ON` (or fallback) | Spec-aligned; not yet runtime-tested |

> **OS Note:** Currently builds on **Linux** (POSIX sockets and `mmap` in `http_server.cpp` / `fv51_loader.cpp`). See `docs/ARCHITECTURE.md` for Windows porting notes.

---

## Measured Benchmarks

**Hardware:** AMD Ryzen 5 8600G + Radeon 760M iGPU (`gfx1103`, 8 CUs, DDR5 UMA, stock clocks, `-c 2048`, `temp=0`).

### Decode — Adaptive EAGLE-3 v2 / DFlare Draft (`k=3`, `--draft-p-min 0.85`)

| Prompt (220 tok) | `B=1` (`none`) | Fixed `k=3` (`p_min=0`) | Adaptive `k=3` (`0.85`) | Accept (drafted) | vs `B=1` |
|---|---:|---:|---:|---:|---:|
| `code256` | `37.07 tok/s` | `30.72` | **`40.92 tok/s`** | `87.4%` (`97/111`) | **`+10.4%`** |
| `json256` | `36.94 tok/s` | `37.05` | **`41.70 tok/s`** | `82.9%` (`126/152`) | **`+12.9%`** |
| `math256` | `37.06 tok/s` | `34.14` | **`38.72 tok/s`** | `78.1%` (`107/137`) | **`+4.5%`** |
| `copy256` | `36.89 tok/s` | `28.95` | **`37.47 tok/s`** | `85.4%` (`76/89`) | **`+1.6%`** |
| `prose256` | `37.17 tok/s` | `23.68` | **`35.71 tok/s`** | `90.6%` (`29/32`) | **`-3.9%`** |

### Prefill — WMMA vs Portable Fallback (`236` tokens)

| Path | Prefill | Decode |
|---|---:|---:|
| `wmma16=ON` (default on RDNA 3) | **`191.5 tok/s`** | `36.06 tok/s` |
| `wmma16=FALLBACK` (`dp4a` + `small_q`) | `78.2 tok/s` | `36.03 tok/s` |

---

## Requirements

- Linux x86_64 (or compatible POSIX host)
- CMake `>= 3.16` and a C++20 compiler (`g++` or `clang++`)
- Vulkan 1.3 headers & loader (`libvulkan-dev` / `vulkan-icd-loader`)
- `glslc` (from `shaderc >= 2024` / LunarG Vulkan SDK — Ubuntu 24.04 distro `glslc` is too old for `coopmat` optimization)
- Vulkan 1.3 driver with `shaderFloat16`, `shaderInt8`, `storageBuffer8BitAccess`, `storageBuffer16BitAccess`, and `shaderIntegerDotProduct`

---

## Build & Install

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# Optional install (places neutralino-vk in <prefix>/bin and shaders in <prefix>/bin/spv)
cmake --install build --prefix ~/.local/share/neutralino-vk
```

`neutralino-vk` auto-resolves shaders from `NEUTRALINO_SPV_DIR`, `<exe_dir>/spv`, or the build directory.

---

## Quick Start

### OpenAI-compatible server (standard `B=1` decode)
```bash
neutralino-vk \
  -m /path/to/model-fv51.weights \
  --model-dir /path/to/model-dir \
  --serve --host 127.0.0.1 --port 47995 \
  --ctx-size 131072 --effort medium
```

### Server with adaptive draft model (greedy decoding)
```bash
neutralino-vk \
  -m /path/to/model-fv51.weights \
  --model-dir /path/to/model-dir \
  --serve --host 127.0.0.1 --port 47995 \
  --spec-type draft -md /path/to/draft-feag3m01.weights \
  --draft-max 3 --draft-p-min 0.85
```

### Zero-extra-weights n-gram self-speculation
```bash
neutralino-vk \
  -m /path/to/model-fv51.weights \
  --serve --spec-type ngram-simple --draft-max 3
```

### Single-shot CLI & Diagnostics
```bash
# Direct prompt
neutralino-vk -m /path/to/model-fv51.weights -p "Write a binary search in C++20." -n 256 --temp 0

# Read prompt from a file
neutralino-vk -m /path/to/model-fv51.weights -f prompt.txt -n 512

# Verify reference shaders, benchmark kernels, or dump GPU stage timestamps
neutralino-vk -m /path/to/model-fv51.weights --verify
neutralino-vk --bench
neutralino-vk -m /path/to/model-fv51.weights -p "Hello" --profile

# Select a specific GPU or force the portable dp4a non-WMMA fallback
NEUTRALINO_DEVICE=Arc neutralino-vk -m /path/to/model-fv51.weights --serve
NEUTRALINO_NO_WMMA=1 neutralino-vk -m /path/to/model-fv51.weights --serve
```

### Calling the HTTP Server
```bash
# Chat completion
curl http://127.0.0.1:47995/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "model-fv51",
    "messages": [{"role": "user", "content": "Explain Vulkan cooperative matrices in 3 lines."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Raw text completion
curl http://127.0.0.1:47995/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "int main() {", "max_tokens": 64, "temperature": 0.0}'

# Health, props, slots, tokenize, detokenize, and Prometheus metrics (with --metrics)
curl http://127.0.0.1:47995/health
curl http://127.0.0.1:47995/props
curl http://127.0.0.1:47995/slots
curl http://127.0.0.1:47995/v1/models
curl http://127.0.0.1:47995/tokenize -H "Content-Type: application/json" -d '{"content": "hello world"}'
curl http://127.0.0.1:47995/detokenize -H "Content-Type: application/json" -d '{"tokens": [15339, 1917]}'
curl http://127.0.0.1:47995/metrics
```

---

## CLI Flags Reference

`neutralino-vk` follows `llama.cpp`-style conventions (`--flag value` or `--flag=value`).

### Model & Paths
| Flag | Description |
|---|---|
| `-m, --model PATH` | Path to FV51 `.weights` file (also accepted positionally). |
| `--model-dir DIR` | Directory containing `tokenizer.json` / `config.json` (auto-detected if omitted). |
| `--spv-dir DIR` | SPIR-V shader directory (`NEUTRALINO_SPV_DIR`, `<exe_dir>/spv`, or build dir). |
| `-a, --alias NAME` | Model ID exposed by `/v1/models` (default: file stem). |
| `--chat-template PATH` | Optional chat template file path. |
| `-sys, --system-prompt TEXT` | Default system prompt prepended when absent. |

### Context, Batching & KV Cache
| Flag | Description |
|---|---|
| `-c, --ctx-size N` | Context window (`0` = native `131072`; rounded up to power of 2 `>= 1024`). |
| `-b, --batch-size N` | Logical prompt batch size (default: `1024`). |
| `-ub, --ubatch-size N` | GPU microbatch size `16..1024` (default: `1024`). |
| `-ctk, --cache-type-k TYPE` | K cache quantization type: `q8_0` (default). |
| `-ctv, --cache-type-v TYPE` | V cache quantization type: `q8_0` (default). |
| `-fa, --flash-attn [on\|off\|auto]` | Flash-Attention toggle (default: `on`; Q8 ring KV always uses FA kernels). |
| `-np, --parallel N` | Parallel slots (currently single-slot: `1`). |
| `-ngl, --gpu-layers N` | Accepted for `llama.cpp` parity (always full GPU offload). |
| `-t, --threads N` | Accepted for `llama.cpp` parity. |
| `--prefix-cache` / `--no-prefix-cache` | Enable/disable lossless SWA + `sconv` prefix caching (default: on). |
| `--keep N` | Preserve `N` leading tokens on context shift (default: `2048`). |
| `--context-shift` / `--no-context-shift` | Truncate middle when prompt exceeds `ctx-size` (default: on; off returns HTTP 400). |

### Speculative Drafting
| Flag | Description |
|---|---|
| `--spec-type TYPE` | `none` (default) \| `ngram-simple` \| `draft`. |
| `-md, --model-draft PATH` | Path to `FEAG3M01` draft weights file. |
| `--draft-max N` | Max draft tokens per verify step (default: `3`). |
| `--draft-min N` | Min draft tokens (default: `0`). |
| `--draft-p-min F` | Adaptive stop min top-1 softmax probability (`0` = fixed `draft-max`; default: `0.85`). |
| `--draft-mode N` | Draft input mode: `0`=gate, `1`=emb+step_bias (default), `2`=emb+gt*h. |

### Sampling Defaults (overridable per HTTP request)
| Flag | Description |
|---|---|
| `-n, --predict, --max-tokens N` | Max generated tokens (default: `1024` server, `128` CLI). |
| `--temp, --temperature F` | Sampling temperature (default: `0.7`; `0.0` enables greedy speculative decoding). |
| `--top-p F` | Nucleus sampling threshold (default: `0.95`). |
| `--top-k N` | Top-k sampling (default: `40`, max `64` on GPU topk). |
| `--min-p F` | Min-p relative probability filter (default: `0.0`). |
| `--typ-p, --typical-p F` | Locally-typical sampling threshold (default: `1.0`). |
| `--dynatemp-range F` | Dynamic temperature range (default: `0.0`). |
| `--repeat-penalty F` | Repetition penalty (default: `1.0`). |
| `--presence-penalty F` | OpenAI presence penalty (default: `0.0`). |
| `--frequency-penalty F` | OpenAI frequency penalty (default: `0.0`). |
| `--repeat-last-n N` | Tokens considered for penalties (`-1` = all; default: `64`). |
| `-s, --seed N` | RNG seed (`-1` = random). |

### Reasoning & Tools
| Flag | Description |
|---|---|
| `--reasoning-effort, --effort LEVEL` | `none` \| `minimal` \| `low` \| `medium` (default) \| `high` \| `xhigh` \| `max`. |
| `--reasoning-format FMT` | `auto` (default) \| `deepseek` \| `none` (strips `<think>`). |
| `--reasoning-budget N` | Max thinking tokens (`-1` = unlimited). |
| `--thinking` / `--no-thinking` | Enable or disable thinking by default. |
| `--parse-tool-calls` / `--no-parse-tool-calls` | Enable/disable structured `tool_calls` parsing (default: on). |

### OpenAI-Compatible Server
| Flag | Description |
|---|---|
| `--serve` | Start HTTP server. |
| `--host ADDR` | Bind address (default: `127.0.0.1`). |
| `--port PORT` | Listen port (default: `47995`). |
| `--api-key KEY` | Require `Authorization: Bearer KEY` on non-health routes. |
| `--api-key-file PATH` | Read Bearer API key from file. |
| `--cors-origin ORIGIN` | `Access-Control-Allow-Origin` header (default: `*`). |
| `--timeout SEC` | Socket read/write timeout in seconds (`0` = none). |
| `--log-file PATH` | Append server logs to `PATH`. |
| `--metrics` | Enable Prometheus `GET /metrics` endpoint. |
| `--slots` / `--no-slots` | Enable/disable `GET /slots` endpoint (default: on). |

### Modes & Diagnostics
| Flag | Description |
|---|---|
| `-p, --prompt TEXT` | Run single-shot CLI inference. |
| `-f, --file PATH` | Read single-shot prompt from file. |
| `--verify` | Run reference shader verification suite. |
| `--bench` | Run isolated kernel benchmark. |
| `--profile` | Dump per-stage GPU timestamp breakdown. |
| `-v, --verbose` | Verbose logging. |
| `--version` | Print version and exit. |
| `-h, --help` | Show help and exit. |

---

## HTTP Endpoints

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health`, `/v1/health` | Status, model alias, `ctx_size` (never requires API key). |
| `GET` | `/v1/models` | OpenAI-compatible model list & context metadata. |
| `POST` | `/v1/chat/completions`, `/chat/completions` | Streaming (SSE) & non-streaming chat, tools, reasoning, timings. |
| `POST` | `/v1/completions`, `/completions` | Raw text completion (streaming & non-streaming). |
| `POST` | `/tokenize`, `/v1/tokenize` | Tokenize text to token IDs. |
| `POST` | `/detokenize`, `/v1/detokenize` | Detokenize token IDs to text. |
| `GET` | `/props` | Active context size, sampling defaults, KV cache type, reasoning mode. |
| `GET` | `/slots` | Single-slot processing state (toggle with `--no-slots`). |
| `GET` | `/metrics` | Prometheus counters (requires `--metrics`). |

---

## Environment Variables

| Variable | Purpose |
|---|---|
| `NEUTRALINO_DEVICE` | Select GPU by index (`0`) or case-insensitive name substring (`Arc`, `760M`). |
| `NEUTRALINO_MODEL` | Default path to target `.weights` file. |
| `NEUTRALINO_MODEL_DIR` | Default directory containing `tokenizer.json` / `config.json`. |
| `NEUTRALINO_SPV_DIR` | Override directory containing compiled `.comp.spv` shaders. |
| `NEUTRALINO_API_KEY` | Require `Authorization: Bearer <key>` on `/v1/*` routes. |
| `NEUTRALINO_NO_WMMA=1` | Force portable non-WMMA `dp4a` prefill/attention shaders. |
| `NEUTRALINO_NO_BATCH=1` | Disable batched prefill/verify runner. |
| `NEUTRALINO_DRAFT_P0` | Override step-0 adaptive probability threshold (`--draft-p-min`). |
| `NEUTRALINO_DRAFT_PK` | Override step-`k>=1` adaptive continue threshold (default `0.45`). |
| `NEUTRALINO_DRAFT_SKIP_ADV` | `1` skips redundant `advance_verified` in `mode=1` (default on); `0` forces full advance. |
| `NEUTRALINO_STAGE_PROF=1` | Print per-stage GPU timestamp profiling. |

---

## License

MIT — see [LICENSE](LICENSE). Model weights are distributed separately by their respective authors.
