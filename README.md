<p align="center">
  <img src="assets/neonmetal-banner.png" alt="NEONMETAL — Apple Silicon Metal 4 LLM Engine" width="100%" />
</p>

# NeonMetal

[![macOS 26.0+ Apple Silicon](https://img.shields.io/badge/macOS_26.0%2B-Apple_Silicon-1d1d1f?style=flat-square&logo=apple&logoColor=white)](#requirements)
[![Zig 0.17.1](https://img.shields.io/badge/Zig-0.17.1-f7a41d?style=flat-square&logo=zig&logoColor=white)](https://ziglang.org)
[![Metal 4 NAX](https://img.shields.io/badge/Metal_4-NAX_W8A8_%2B_HINT4L-0a84ff?style=flat-square&logo=apple&logoColor=white)](#architecture--engineering)
[![Context 256K+](https://img.shields.io/badge/Context-256K%2B_on_24GB_UMA-30d158?style=flat-square)](#mflash-metal--persistent-ssd-kv-cache)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0969da?style=flat-square)](LICENSE)

![NeonMetal vs llama.cpp Q8_0 on M5 24GB](assets/neonmetal-demo.gif)

> [!WARNING]
> **BETA / Experimental Software**
>
> **This is a beta/experimental project under active testing; bugs may occur.**
>
> NeonMetal is an active research and systems-engineering fork derived from [`CerebralCoding/refract`](https://github.com/CerebralCoding/refract) under the Apache License, Version 2.0, tailored for running frontier-class `35B` MoE models (`256K+` context, Vision, and `DFlash-2` speculative decoding) on **24 GB Apple Silicon Macs** with zero swap pressure. Binary checkpoint layouts (`.rfrt` / `.rfkv`), CLI flags, and Metal 4 kernels may evolve rapidly.

**NeonMetal** is a native **Zig + Metal 4** LLM inference engine for **Apple Silicon** (`macOS 26.0+ arm64`), engineered to break the 24 GB Unified Memory barrier without sacrificing model quality or context length. By combining **HINT8-PC** trunk weights, **HINT4L (NF4_I8 B256)** MoE experts, an NVMe-backed **LRU Expert Store**, **`MFlash-Metal`** (`0-ULP` paged KV cache), and **Persistent SSD KV Cache (`RFKV0002`)**, NeonMetal runs **Qwen4-35B-A3B** at **`256K+` context** in **`~12.59 GiB` VRAM** at **`31–44 tok/s`** on a base **MacBook Pro M5 24 GB**.

---

## Pre-Converted Models (Hugging Face)

Ready-to-serve `.rfrt` checkpoints converted from BF16 with `HINT8-PC` trunk + `HINT4L` MoE + `DFlash-2` + on-demand Vision:

| Model | Hugging Face Repository | Quantization | Target Hardware |
|---|---|---|---|
| **Qwen4-35B-A3B-NeonMetal-HINT4L** | [faelfernandes/Qwen4-35B-A3B-NeonMetal-HINT4L](https://huggingface.co/faelfernandes/Qwen4-35B-A3B-NeonMetal-HINT4L) | `HINT8-PC` trunk + `HINT4L` MoE (`NF4_I8 B256`) | Apple M5 24 GB+ UMA |
| **Qwen4-35B-A3B-Uncensored-NeonMetal-HINT4L** | [faelfernandes/Qwen4-35B-A3B-Uncensored-NeonMetal-HINT4L](https://huggingface.co/faelfernandes/Qwen4-35B-A3B-Uncensored-NeonMetal-HINT4L) | `HINT8-PC` trunk + `HINT4L` MoE (`NF4_I8 B256`) | Apple M5 24 GB+ UMA |

---

## Architecture & Engineering

NeonMetal inherits the clean-room Zig + Metal 4 NAX core from `CerebralCoding/refract` and introduces a complete 24 GB memory & I/O stack:

### 1. Hybrid Quantization: `HINT8-PC` Trunk + `HINT4L` MoE (`NF4_I8 B256`)
- **Pure 8-bit `HINT8-PC` attention & shared trunk:** 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) with per-channel `int8` weights running on native Apple M5 Neural Accelerator (NAX) `W8A8` (`int8 × int8 → int32`) kernels.
- **4-bit `HINT4L` MoE experts (`NF4_I8 B256`):** Block-256 Hadamard-rotated 4-bit NormalFloat experts with INT8 residual scales and deduplicated `M=3..4` Metal kernels (unpack-once `gate`/`up` and 32-lane full-utilization `down`).
- **Native HF `BF16` → `HINT4L` converter:** Direct GPU-accelerated conversion from Hugging Face `BF16` checkpoints (`refract convert-qwen4 --moe-hint4l`) without intermediate MLX round-trips.

### 2. NVMe-Backed LRU Expert Store (`--expert-slots 152`)
- Inspired architecturally by [`RubenTorney/tarkh`](https://github.com/RubenTorney/tarkh), `src/qwen4/expert_cache.zig` keeps `152` of `256` experts per layer resident in `MTLResourceStorageModeShared` GPU memory (`12.59 GiB` total VRAM footprint) and remaps logical expert IDs in-place to slot IDs `0..151` with zero Metal kernel overhead.
- Cache misses stream directly from the `.rfrt` file via parallel NVMe `pread` calls (`92%+` hit rate in real workloads), sustaining **`31–44 tok/s`** with embedded `DFlash-2` + SuffixDecoding cascade.

### 3. Zero-Idle-Footprint Embedding & Vision (`--cpu-embed` & `--vision-on-demand`)
- **`--cpu-embed`:** Maps `embed_tokens` via `MAP_SHARED` CPU mmap (`-508 MiB` GPU VRAM).
- **`--vision-on-demand`:** Keeps the 27-layer Vision tower at **`0 B` VRAM** during text-only inference; weights load and deallocate cleanly per multimodal image request.

### 4. `MFlash-Metal` (`--kv-hot-tokens 16384`, `0-ULP`)
- Implemented in `src/qwen4/mflash_kv.zig` (`Phase 2B`), `MFlash-Metal` maintains an O(1) LRU hot pool of `16,384` `i8` Group-64 KV tokens in unified memory while keeping the native Qwen Sparse Attention (QSA) block indexer (`idx_block_k`) **100% resident in RAM** (with per-layer `idx_raw_k` replaced by tail+scratch and tiled `idx_scores_buf` from `Phase 1`, saving `-1.56 GiB` at `256K`).
- Cold KV blocks spill and reload transparently to APFS via `F_NOCACHE` I/O with **bit-exact `0-ULP` parity**, compressing `256K` KV memory from **`4.36 GiB` → `~390 MiB`** (**`-91.3%`**) and unlocking `512K`/`1M` scaling paths.

### 5. Persistent SSD KV Cache (`--kv-cache-dir`, `RFKV0002`, `0-ULP`)
- Implemented in `src/qwen4/kv_disk_cache.zig` (`Phase 2A` + `DFlash-2` state persistence), sessions above `--kv-cache-min-tokens` (default `4096`) persist deterministically in `RFKV0002` format using `F_NOCACHE` I/O, isolated by `model_fingerprint`, with configurable TTL (`--kv-cache-ttl-days 7`) and bounded LRU eviction (`--kv-cache-max-gib 50`).
- Also persists and restores the `DFlash-2` drafter KV rings across disk cache hits, allowing sessions to resume at **`35–44 tok/s`** without losing speculative decoding, alongside zero re-prefill and `0-ULP` numerical equivalence.

### 6. Zero-Leak Metal 4 OpenAI Server
- Explicit `@autoreleasepool` draining across every hot path in `src/metal/bridge.m`, `gpuWorkerMainQwen4`, and `runQwen4ContinuousBatch`, plus `kv_cap` shrinking on session reset (`62e7b82`) — eliminating Objective-C/Metal memory growth over long-running agent sessions.
- Hardened HTTP/1.1 + SSE server (`src/serve/server.zig`) with `SO_NOSIGPIPE`, SIMD JSON string escaping, burst-coalescing, prefill packing, pure-Zig Hugging Face Jinja2 template rendering, streaming `<think>` separation, and tool calling.

---

## Verified Apple MacBook Pro M5 (24 GB UMA) Benchmarks

Measured on **Apple MacBook Pro M5 (24 GB Unified Memory)** running **Qwen4-35B-A3B (`HINT8-PC` trunk + `HINT4L` MoE)** via `refract serve`:

| Subsystem / Metric | Baseline (`HINT8` / Full Resident KV) | NeonMetal (`HINT4L` + `MFlash-Metal`) | Improvement / Result |
|---|---:|---:|---|
| **GPU VRAM Footprint** (`--expert-slots 152` + `--cpu-embed`) | Exceeds 24 GB UMA | **`12.59 GiB`** | Fits comfortably in 24 GB UMA (`0` swap) |
| **Embedding VRAM (`--cpu-embed`, `MAP_SHARED`)** | `508 MiB` GPU | **`0 B` GPU** | **`-508 MiB` VRAM** |
| **Vision Tower Idle VRAM (`--vision-on-demand`)** | Resident in GPU | **`0 B` GPU** | **`0 B` overhead on text requests** |
| **MoE Expert Cache Hit Rate (`--expert-slots 152`)** | — | **`92%+` hit rate** | Parallel NVMe `pread` streaming |
| **Decode Speed (`DFlash-2` cascade, `--draft-k 3`)** | — | **`31–44 tok/s`** | Interactive speed for 35B MoE on 24 GB |
| **QSA Indexer Memory at `256K` (Phase 1 Fix A+B)** | `~1.95 GiB` | **`~390 MiB` total `256K` KV** | **`-1.56 GiB`** (`0-ULP`) |
| **`256K` Context KV RAM (`MFlash-Metal --kv-hot-tokens 16384`)** | `4.36 GiB` | **`~390 MiB`** | **`-91.3%` RAM** (`0-ULP`, APFS `F_NOCACHE`) |
| **Cold `256K+` Session Resume (`RFKV0002` SSD KV Cache)** | Full re-prefill | **`~1–2 s` (`35–44 tok/s`)** | Instant resume with `DFlash-2` state preserved (`0-ULP`, TTL 7d / 50 GiB LRU) |

---

## Hardware Compatibility & Expected Speeds

> **Requirement:** NeonMetal requires **Apple M5+ (Metal 4 NAX / macOS 26+)**. **M1 / M2 / M3 / M4 (Metal 3)** Macs are **not supported** on the Metal 4 NAX path — on M1–M4, use [`llama.cpp`](https://github.com/ggml-org/llama.cpp) or `oMLX`.

| Apple Silicon | Status | Memory / Bandwidth | Configuration & Notes | Speed (`tok/s`) |
|---|---|---|---|---|
| **M5 24 GB** *(MacBook Pro)* | **Measured (real)** | 24 GB · 153 GB/s (Metal 4 NAX) | `12.59 GiB` VRAM (`--expert-slots 152`), `~390 MiB` KV @ `256K` (`MFlash-Metal`), cold boot `2.3–4.3s`, `0` swap | **`31–44 tok/s`** (`DFlash-2 K=3`) |
| **M5 16 GB** | Estimated | 16 GB · 153 GB/s | Viable by lowering `--expert-slots` (e.g., `64–80`); more SSD expert streaming (tight RAM) | `~12–22 tok/s` |
| **M5 Pro / M5 Max** | Estimated | 32–128 GB · 300–600 GB/s | 100% RAM-resident (`--expert-slots 256`, zero SSD misses) | `~70–140 tok/s` |
| **M5 Ultra** *(Mac Studio)* | Estimated | 64–512 GB · ~1.2 TB/s | 100% RAM-resident (`--expert-slots 256`, zero SSD misses) | `~180–280+ tok/s` |
| **M1 / M2 / M3 / M4** | **Not supported** | Metal 3 | Metal 4 NAX path unavailable — use `llama.cpp` or `oMLX` | N/A |

### Tuning `--expert-slots` (VRAM vs Multitasking)

Each expert slot costs **`~54.7 MiB`** of wired VRAM across all layers, letting you trade hit rate for free unified memory:

| `--expert-slots` | Wired VRAM | Profile |
|---:|---:|---|
| `152` | `12.6 GiB` | Max speed *(default)* |
| `128` | `11.3 GiB` | Balanced |
| `112` | `10.4 GiB` | Comfortable multitasking with browser/IDE |
| `96` | `9.6 GiB` | Heavy multitasking |
| `64` | `7.9 GiB` | 16 GB Mac mode |

---

## What Changed vs Upstream (CerebralCoding/refract) — Bottlenecks & Engineering Solutions

| Area / Bottleneck | Upstream `refract` | Problem Identified | NeonMetal Engineering Solution | Measured Result |
|---|---|---|---|---|
| **24 GB Mac VRAM (`wired_limit = 20 GiB`)** | Pure `HINT8-PC` weights + full GPU resident model/embed/vision | Exceeded the `20 GiB` macOS `wired_limit` on base Apple M5 24 GB | Restored `HINT4L` (`NF4_I8 B256`) **only** on routed MoE experts while keeping 100% of the trunk in `HINT8-PC` + `--cpu-embed` (`-508 MiB`) + `--vision-on-demand` (`0 B` on text) + `--expert-slots 152` (LRU Expert Store with parallel NVMe `pread`) | **`12.59 GiB` VRAM**, **`92%+` hit rate**, zero swap |
| **MoE Verify `M=4` on Base M5 (10-Core GPU)** | Original `down_inject_dedup` & redundant NF4 unpacking | `50%` of SIMD lanes sat idle in `down_inject_dedup` plus redundant NF4 unpack work per pass | Rewrote and optimized Metal 4 MoE verify kernels (32-lane utilization in `qwen4_moe_down_inject_dedup_*` and unpack-once `gate`/`up`) | **`-15.47 ms`** (**`-29%`** latency in MoE verify) |
| **Long-Session Memory Leak** | Unpooled Objective-C/Metal allocations in Zig worker threads; monotonic `kv_cap` / `batch_slots` | Memory grew from **`12.94 GiB → 37 GiB`** (**`25.84 GiB` swap**) over long sessions because Zig worker threads never drained `@autoreleasepool` and `kv_cap` / `batch_slots` never shrank | Added explicit `@autoreleasepool` across all hot paths in `src/metal/bridge.m` + `gpuWorkerMainQwen4` loop + buffer shrinking in `reset()` | Flat RSS across multi-hour agent sessions (`0` swap) |
| **`256K` Context KV Cache RAM** | Full resident KV + un-tiled QSA indexer (`4.36 GiB` at `256K`) | `idx_raw_k` retained the full sequence (`640 MiB`) and `idx_scores_buf` allocated `4096` queries (`1 GiB`) | Phase 1 Fix A+B (`-1.56 GiB`, `0-ULP`) + **`MFlash-Metal`** (`--kv-hot-tokens 16384`, inspired by `RubenTorney/tarkh`, keeping `0-ULP` `i8` Group-64 + native QSA 100% in RAM + `F_NOCACHE` APFS spill/reload) | **`~390 MiB` at `256K`** (**`-91.3%`** KV RAM, `0-ULP`) |
| **Re-Prefill Latency on `256K+` Resume** | Ephemeral in-memory KV only | Restarting the server or switching chats discarded KV state and forced a full `256K+` re-prefill | Built **Persistent SSD KV Cache** (`src/qwen4/kv_disk_cache.zig`, `RFKV0002`, `F_NOCACHE`, `DFlash-2` KV ring persistence, 7d TTL, 50 GiB LRU, isolated by `model_fingerprint`) | **`~1–2 s`** session resume at **`35–44 tok/s`** without losing speculative decoding (`0-ULP`) |
| **4096-Token Truncation (`guest_session`)** | `shouldUseGuestScope` checked prompt length without output budget | `shouldUseGuestScope` omitted `max_new_tokens`, silently clamping responses at `4096` tokens | Updated `shouldUseGuestScope` to include `max_new_tokens` in total context budget checks | Full long-context generation without silent truncation |

---

## Requirements

- **Hardware / OS:** Apple Silicon Mac (`aarch64-macos.26.0`, `macOS 26.0+`; verified on MacBook Pro M5 24 GB)
- **Compiler:** Zig `0.17.1`
- **Metal Toolchain:** Xcode `27.2+` Metal Toolchain (`-std=metal4.0` / AIR 2.8 default for `macOS 26.0+`; `-std=metal4.1` on `macOS 27.0+`)
- **Runtime Dependencies:** Native Apple frameworks only (`Metal`, `Foundation`, `ImageIO`, `CoreGraphics`, `CoreFoundation`, `libobjc`, `libSystem`) — zero Python, PyTorch, MLX, or `llama.cpp` dependencies.

---

## Build & Run (MacBook Pro M5 24 GB)

### 1. Build Release Binary

```sh
zig build -Doptimize=ReleaseFast
```

Optional verification suite & hardware probe:

```sh
zig build test --summary all
./zig-out/bin/refract probe
```

### 2. Serve `Qwen4-35B-A3B-NeonMetal-HINT4L` on 24 GB UMA (`256K` Context)

```sh
./zig-out/bin/refract serve \
  --model /path/to/qwen4-35b-a3b-hint4l.rfrt \
  --tokenizer /path/to/tokenizer.json \
  --chat-template /path/to/chat_template.jinja \
  --host 127.0.0.1 \
  --port 8080 \
  --model-id Qwen4-35B-A3B-NeonMetal-HINT4L \
  --kv-quant i8 \
  --max-context 262144 \
  --kv-cap 2048 \
  --expert-slots 152 \
  --max-concurrency 1 \
  --prefix-cache-entries 1 \
  --cpu-embed \
  --vision-on-demand \
  --kv-hot-tokens 16384 \
  --kv-cache-dir ~/.cache/neonmetal/kv-cache \
  --kv-cache-ttl-days 7 \
  --kv-cache-max-gib 50 \
  --kv-cache-min-tokens 4096 \
  --prefill-chunk 512 \
  --draft-mode cascade \
  --draft-k 3
```

### 3. Convert Hugging Face `BF16` Checkpoint to `HINT8-PC + HINT4L`

```sh
./zig-out/bin/refract convert-qwen4 \
  --source /path/to/Qwen4-35B-A3B-BF16 \
  --dflash2-dir /path/to/Qwen4-35B-A3B-DFlash2 \
  --moe-hint4l \
  --output zig-out/models/qwen4-35b-a3b-hint4l.rfrt
```

---

## Repository Layout

- `src/core/` — Core Tensor ABI (`dtype`, `shape`, `tensor`, `HINT8-PC` / `HINT4L` quant descriptors, `errors`)
- `src/metal/` — Objective-C/C Metal 4 ABI bridge (`bridge.h`, `bridge.m` with `@autoreleasepool` isolation, command queues, residency sets, and chunked `>4 GiB` blits)
- `src/qwen4/` — `Qwen4-35B-A3B` MoE (`qwen4-moe`) runtime:
  - `expert_cache.zig` — Per-layer LRU Expert Store (`--expert-slots`) with parallel NVMe `pread`
  - `mflash_kv.zig` — `MFlash-Metal` (`--kv-hot-tokens`) O(1) LRU KV pool + `F_NOCACHE` APFS spill/reload (`0-ULP`)
  - `kv_disk_cache.zig` — Persistent SSD KV Cache (`RFKV0002` with `DFlash-2` KV ring persistence, TTL/LRU eviction, `0-ULP`)
  - `convert.zig` — Native HF `BF16` & 8-bit MLX → `HINT8-PC` + `HINT4L` converter
  - `session.zig`, `metal_weights.zig`, `metal_kernels.zig` — Continuous batched Metal 4 runtime, `--cpu-embed`, `--vision-on-demand`, tiled QSA indexer
- `src/qwen38/`, `src/photon/` — `Qwen3.8-27B` / `Qwen3.5` Hybrid PHOTON and `photon-hierarchical` engines
- `src/serve/` — OpenAI-compatible HTTP/1.1 + SSE server (`SO_NOSIGPIPE`, SIMD JSON escape, Jinja2 templates, tool calling)
- `kernels/` — Metal 4 (`metal4.0` / `metal4.1`) compute kernels (`qwen4_moe.metal`, `photon_int8.metal`, `photon_ops.metal`, etc.)
- `tests/` — Verification suites covering core ABI, `HINT4L`, `MFlash-Metal`, `RFKV0002`, Metal 4 parity, and serving
- `docs/` — [CHECKPOINT_SCHEMA.md](docs/CHECKPOINT_SCHEMA.md), [TENSOR_ABI.md](docs/TENSOR_ABI.md), [PHOTON_SPEC.md](docs/PHOTON_SPEC.md), [PROVENANCE.md](docs/PROVENANCE.md)

---

## Credits & Inspirations

NeonMetal stands on the shoulders of exceptional open-source engineering:

- **[`CerebralCoding/refract`](https://github.com/CerebralCoding/refract)** (`Copyright 2026 Sebastian Christiansen`, **Apache License 2.0**) — The foundational pure-Zig + Metal 4 inference engine, NAX `W8A8` kernels, `RFRT v1` checkpoint container, Jinja2 chat-template engine, and `Qwen4-35B-A3B` / `Qwen3.8-27B` / `PHOTON` architecture from which NeonMetal is derived.
- **[`RubenTorney/tarkh`](https://github.com/RubenTorney/tarkh)** — Architectural inspiration for the flash/NVMe-backed LRU expert slot pool design that enables large MoE layers to exceed physical GPU memory cleanly.
- **Model & Drafter Authors:**
  - **Qwen Team (Alibaba Cloud)** — Base `Qwen4-35B-A3B` and `Qwen3.8-27B` architectures and weights.
  - **OpenUncensored** — Uncensored/abliterated `Qwen4-35B-A3B-Uncensored` weights.
  - **RadixArk** — `DFlash-2` block-diffusion speculative decoding architecture and weights.
- **Additional Upstream Acknowledgements:** See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions (`Mote`, `MLX-Serve`, `Sushi`, `TurboNAX`, `Nefon`, and contributors).

---

## License

NeonMetal is licensed under the **Apache License, Version 2.0** — preserving the original copyright and attribution of `CerebralCoding/refract` (`Copyright 2026 Sebastian Christiansen`) and derivative modifications by Rafael Fernandes (`@faelsete`). See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
