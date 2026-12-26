# Architecture Overview

`neutralino-vk` executes the 48-pass `Inkling2Loop` architecture (`FV51` format) and optional 3-layer `EAGLE-3 v2 / DFlare` draft head (`FEAG3M01` format) directly on Vulkan 1.3 compute queues.

## Pipeline Layout

```
FV51 .weights (mmap) -> engine_weights.cpp (VRAM slabs / 64 MB staging DMA)
                                |
                    +-----------+-----------+
                    |                       |
             ForwardRunner            BatchRunner (1 <= T <= ubatch)
            (B=1 decode)         (prefill + T<=4 speculative verify)
                    |                       |
                    +------- shared KV -----+
                    (Q8_0 ring + sconv state)
                                |
              DraftRunner (FEAG3M01, fixed dual-KV rings ~48 MB)
                                |
                      ServerEngine / HTTP Server
```

## Key Modules (`src/`)

| Module | Responsibility |
|---|---|
| `vk_context.{hpp,cpp}` | Device selection, capability probing (`coopmat` `16×16×16`, `dp4a`, `subgroupSizeControl`), `DEVICE_LOCAL` staging uploads, wrap-safe GPU timestamps. |
| `fv51_loader.{hpp,cpp}` | Memory-mapped `FV51` weight header/tensor index reader. |
| `engine_weights.{hpp,cpp}` | Aligned slab uploader (direct map on UMA/ReBAR, `64 MB` staging DMA on non-ReBAR dGPUs, clamped to `75%` of `maxMemoryAllocationSize`). |
| `engine_forward.{hpp,cpp}` | Single-token 48-pass `Inkling2Loop` runner with Q8_0 ring KV cache, EoRA, dynamic `sconv`, loop message gates, 4-tier LM head, and GPU argmax. |
| `batch_forward.{hpp,cpp}` | Chunked batched prefill + fast `T<=4` speculative verify runner (single command-buffer submit, `attn_q4_b4_fast`, `fp16_b4`, `lm_head_b4`, GPU partial `sconv` rollback). |
| `draft_loader.{hpp,cpp}` | Clean-room `FEAG3M01` loader; groups 32,826 `vocab_ids` against target `head.inv_perm` tiers (`t0`..`t3`). |
| `draft_runner.{hpp,cpp}` | 3-layer DFlare draft runner using fixed sliding-window f16 dual-KV rings (`[1024, 8192, 1024]`) and `draft_argmax_prob.comp`. |
| `spec_draft.hpp` | Adaptive confidence-gated draft/verify loop with fast `B=1` fallback and partial `sconv` rollback. |
| `prefix_cache.hpp` | Lossless SWA + `sconv` prefix cache across turns. |
| `tokenizer.{hpp,cpp}`, `chat_format.{hpp,cpp}` | Native tokenizer and chat template formatting. |
| `http_server.{hpp,cpp}`, `server_engine.{hpp,cpp}` | OpenAI-compatible HTTP/SSE server, sampling, tool-call and reasoning parsing. |
| `cli_args.{hpp,cpp}` | `llama.cpp`-compatible CLI parser and dynamic path resolution. |

## Shader Dual-Path Strategy (`shaders/`)

`BatchRunner` selects compute pipelines at init based on `VkContext::use_wmma_16x16()`:

| Operation | WMMA `16×16×16` Path | Portable Fallback (`dp4a` / non-WMMA) |
|---|---|---|
| Q4 g128 GEMM | `attn_q4_gemm{,_s}.comp` | `attn_q4_gemm_nowmma{,_s}.comp` (forces `64×64` tile) |
| Q5 g64 GEMM | `attn_q5_gemm{,_s}.comp` | `attn_q5_gemm_nowmma{,_s}.comp` (forces `64×64` tile) |
| FP16/FP32 GEMM | `fp16_gemm.comp` | `fp16_gemm_nowmma.comp` |
| MoE VQ GEMM (rates 4–8) | `moe_vq_gemm_r{4..8}.comp` | `moe_vq_gemm_nowmma_r{4..8}.comp` (`dotPacked4x8EXT`) |
| GQA-3 Q8_0 Flash-Attn | `batch_attn_swa_q8.comp` | `batch_attn_swa_q8_nowmma.comp` |

All single-token (`B=1`) decode and `T<=4` verify shaders (`moe_vq_b4`, `attn_q4_b4_fast`, `attn_q5_b4_fast`, `fp16_b4`, `lm_head_b4`, `draft_*`) avoid cooperative matrices entirely and run identically on both paths.

## Windows Porting Notes

Three files currently use POSIX APIs:
1. `src/http_server.cpp` — replace BSD sockets with Winsock2 (`ws2_32`).
2. `src/fv51_loader.cpp` — replace `open`/`mmap` with `CreateFileMapping`/`MapViewOfFile` (or `std::ifstream` fallback).
3. `src/cli_args.cpp` — replace `/proc/self/exe` lookup with `GetModuleFileNameA` on Windows / `_NSGetExecutablePath` on macOS.
