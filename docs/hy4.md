# Tencent Hy4 Flash (`hived_hy4`)

`hived_hy4` is Eke Hive's native SM120 (`sm_120a`) inference engine for **Tencent Hy4 Flash** (`model_type: "hy_v4_flash"`), a 220B-parameter (11.3B active) multimodal MoE model with 1M-token native context, 4 Engram memory layers, a built-in ViT vision encoder, and a 5-layer DFly2 speculative drafter.

With Eke Hive's **MSE-optimized MXFP4 routed experts** (`3.586 MiB/expert`, `73.5 GiB` total for all 20,992 experts), **FP4 sparse MLA KV compression** (`5.11 GiB` at 1M context), **zero-sync GPU-direct decode**, **13-segment main decode/verify CUDA graphs**, and **SM120 warp-level `FUSED3`**:

- On a **96 GB GPU** (RTX PRO 6000 Blackwell, 450 W), **all 20,992/20,992 experts fit 100.0% in VRAM** simultaneously alongside a **1,048,576-token context** and the vision encoder (`6.75 GiB` startup headroom, `0` evictions, `0%` CPU expert compute, `192 GiB` host RAM).
- On **32 GB** and **16 GB** GPUs (`HIVE_VRAM_GB=32|16`), Eke Hive keeps dense weights, attention state, and the hottest MXFP4 experts in VRAM while streaming cache misses on demand from pinned host RAM over PCIe.

---

## Architecture Summary

| Component | Details |
| --- | --- |
| Total / active parameters | 220B total (155.5B backbone + 63.5B Engram + 0.43B ViT + 0.85B DFly2) / **11.3B active** |
| Backbone | 42 layers (1 dense + 41 LatentMoE), hidden 3,072, 4-stream iHC residual mixing |
| MoE | 512 routed experts per layer (20,992 total, top-16) + 1 shared expert (`moe_hidden = 1,536`) |
| Attention | 12 sparse MLA layers (IndexPool top-2048) + 30 sliding-window layers (`W = 512`) |
| Engram tables | 4 layers (layers 2, 12, 22, 32), loaded from checkpoint safetensors into host RAM (~118 GiB) |
| Speculative drafter | DFly2 (5 layers, CUDA-graphed, `k = 5`, ~67–74% acceptance) |
| Native context | 1,048,576 tokens (1M); sparse KV at 1M = `14.28 GiB` (BF16) / `8.14 GiB` (FP8) / **`5.11 GiB` (FP4)** |
| Checkpoint | Official FP8 (`Hy4-flash-FP8`, ~268 GiB on disk); MXFP4 routed experts are quantized on-the-fly or cached once to NVMe (`74 GiB`) |

---

## Quick Start & Installation

### 1. Download checkpoint & build engine

```bash
git clone https://github.com/yepapa-nest/eke-hive.git && cd eke-hive

# 1. Place the official Hy4 Flash FP8 checkpoint (~268 GB) under /models/Hy4-flash-FP8
export HIVE_CKPT=/models/Hy4-flash-FP8

# 2. Build the container image and engine binaries (includes hived_hy4; no GPU required)
docker build -t eke-hive:latest -f docker/Dockerfile .
scripts/build.sh
```

### 2. Start with a VRAM profile (96 GB / 32 GB / 16 GB)

The launcher detects `"model_type": "hy_v4_flash"` automatically and loads `config/hy4.env` (96 GB MXFP4 + 1M FP4 KV + CUDA Graph + `FUSED3` defaults). You can also select a VRAM tier explicitly via `HIVE_MODEL=hy4 HIVE_VRAM_GB=...`:

```bash
# 96 GB GPU (100% MXFP4 VRAM residency, 1M context, DFly2 + Vision on)
HIVE_MODEL=hy4 HIVE_VRAM_GB=96 \
HIVE_HY4_MXFP4_CACHE=/out/hy4-mxfp4-experts.bin \
scripts/hive-start.sh

# 32 GB GPU (e.g. RTX 5090 — 24% MXFP4 VRAM cache + PCIe RAM offload, 128K ctx, DFly2 on)
HIVE_MODEL=hy4 HIVE_VRAM_GB=32 \
HIVE_HY4_MXFP4_CACHE=/out/hy4-mxfp4-experts.bin \
scripts/hive-start.sh

# 16 GB GPU (e.g. RTX 4080 / 5070 Ti — 5.2% MXFP4 VRAM cache + PCIe RAM offload, 32K ctx, DFly2/Vision off)
HIVE_MODEL=hy4 HIVE_VRAM_GB=16 \
HIVE_HY4_MXFP4_CACHE=/out/hy4-mxfp4-experts.bin \
scripts/hive-start.sh
```

> **Persistent MXFP4 cache (`HIVE_HY4_MXFP4_CACHE`)**: On the first run, `hived_hy4` converts the 20,992 FP8 routed experts to MSE-optimized MXFP4 (`73.5 GiB`, ~60 s on 32 CPU cores) and atomically writes `/out/hy4-mxfp4-experts.bin` (stored inside `HIVE_STATE_DIR`). Subsequent startups reload the cache in **~14.9 s** and upload all 20,992 experts to VRAM in **2.8 s** (~101 s total cold start including Engram tables). To run original FP8 routed experts instead, set `HIVE_HY4_EXPERTS_MXFP4=0` (requires ~265 GiB host RAM; 55% VRAM residency on 96 GB).

### 3. Verify health and run a test request

```bash
tail -f run/logs/hived.log          # ready when "[hived] ready in ..." appears
curl -s http://127.0.0.1:8430/health
curl -s http://127.0.0.1:8430/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hive","messages":[{"role":"user","content":"Hello!"}]}'
```

---

## Measured Performance by VRAM Size (96 GB / 32 GB / 16 GB)

All measurements below were run on one **RTX PRO 6000 Blackwell (96 GB) capped at 450 W** (`-lgc 1800,2600`), Threadripper PRO 3975WX (32 cores, DDR4-2667, PCIe 4.0 x16), with `HIVE_HY4_EXPERTS_MXFP4=1`, `HIVE_HY4_MXFP4_MSE=1`, `HIVE_HY4_KV_COMPRESS=fp4`, `HIVE_HY4_MX_DIRECT=1`, `HIVE_HY4_DECODE_GRAPH=1`, and `HIVE_DECODE_FUSED3=1`. Smaller VRAM sizes use the engine's `HIVE_VRAM_LIMIT_MB` ballast (`32768` / `16384` MiB).

### Greedy chat benchmark (`tools/bench_chat.py`, `effort=none`, `temperature=0`)

| VRAM Tier | VRAM Used | MXFP4 Cache Slots (%) | Decode Cache Hit | Host RAM (`VmRSS`) | c1 (TTFT) | c2 | c4 (total / req) | c8 (total / req) | 4K / 8K / 17K / 42K TTFT | Context & DFly2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **96 GB** | 89.5 GiB | **20,992 / 20,992 (100.0%)** | **100.0%** (`0` evict) | 192–208 GiB | **95.2 tok/s** (Code 115.7 · **0.09 s**) | **129.4** | **175.1** / 45.6 | **247.6** / 31.3 | **0.72 / 1.39 / 2.60 / 8.23 s** | **1M (1,048,576)** · DFly2 ON · Vision ON |
| **32 GB** | 31.2 GiB | **5,047 / 20,992 (24.0%)** | **84.8%** | 192.8 GiB | **40.9 tok/s** (Korean 43.8 · **0.78 s**) | — | **48.5** / 12.9 | — | **2.85 / — / 6.86 / — s** | **128K (131,072)** · DFly2 ON · Vision ON |
| **16 GB** | 15.7 GiB | **1,089 / 20,992 (5.2%)** | **60.9%** | 192.8 GiB | **20.8 tok/s** (Korean 22.0 · **1.03 s**) | — | `max_batch=1` | — | **3.48 / — / 10.71 / — s** | **32K (32,768)** · DFly2 OFF · `--no-vision` |

### Thinking mode on 96 GB (`tools/bench_chat.py`, `effort=high`, `temperature=0.9`, 450 W)

- **c1**: **90.5 tok/s** (Korean 85.8 · English 95.1 · Code **98.2** · TTFT **0.08 s**)
- **c2**: **126.6 tok/s** (64.8 / stream · TTFT 0.17 s)
- **c4**: **174.7 tok/s** (44.4 / stream · TTFT 0.19 s)
- **Long prompts**: 17K **3.28 s** (5,100 tok/s · dec 88.8) · 42K **8.80 s** (4,743 tok/s · dec 90.1) · 54K **8.94 s** (6,048 tok/s · dec 90.5)

### Decode optimization breakdown (`hy4_check`, 8K context, 128 tokens, DFly2 OFF)

All 4 arms produce **128/128 bit-identical tokens**:

| Arm | `MX_DIRECT` | `DECODE_GRAPH` | `FUSED3` | 128-tok time | Decode tok/s | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A (host grouping) | 0 | 0 | 0 | 2,137.3 ms | 59.4 tok/s | baseline |
| B (+zero-sync GPU-direct) | 1 | 0 | 0 | 2,087.7 ms | 60.8 tok/s | +2.4% |
| C (+13-segment CUDA graph) | 1 | 1 | 0 | 2,053.9 ms | 61.8 tok/s | +4.0% |
| **D (+SM120 `FUSED3`)** | **1** | **1** | **1** | **1,829.3 ms** | **69.4 tok/s** | **+16.8%** |

---

## Quality & Correctness Verification (96 GB MXFP4 + 1M FP4 KV + CUDA Graph)

- **Kernel & memory safety**: `test_hy4_kernels` (FP8 + KV codecs + MXFP4 + `test_hy4_mxfp4_direct_graph` bitwise GPU grouping & CUDA graph replay) **ALL PASS**; 4× `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`, `initcheck`) **0 errors / 0 hazards**.
- **Logit parity**: 16K prefill MXFP4 vs FP8 cosine **0.9936** (`top1_match=True`); FP4 KV vs BF16 KV cosine **0.9945** (8/8 greedy tokens identical).
- **Bundled `tools/quality_eval.py --suite all` (165 items, 1M context, FP4 KV + Graph + `FUSED3`)**:
  - **RULER 4K–100K**: **33 / 35 (94.3%)** (`4K: 7/7`, `16K: 6/7`, `32K: 7/7`, `65K: 7/7`, `100K: 6/7`, 100K TTFT 24.3 s)
  - **QA**: 73 / 80 (91.2%) · **Code**: **20 / 20 (100.0%)** · **Tool**: **22 / 22 (100.0%)** · **Ops**: **18 / 18** (`long->short` overlap 0.108 s)
  - **220K Needle test** (219,507 tokens): **PASS** (75.9 s wall, `evictions=0`, `4.58 GiB` VRAM free after test)
- **Standard benchmarks (MXFP4 Thinking, `budget=3072`)**:
  - **HumanEval / HumanEval+ (164)**: **97.6% / 92.1%** (`null=0`, matches FP8)
  - **GSM8K:100 (5-shot)**: **98.0%** flexible / 95.0% strict (3.9 min, matches FP8)
  - **IFEval (541)**: **92.05%** prompt strict / **94.72%** inst strict (beats FP8 91.50% / 94.24%)
  - **LiveCodeBench v6 (all33, FP8 baseline)**: **84.85%** (28 / 33)
- **Multimodal assistant 6-feature benchmark (154 items, native `0..1000` click coordinates, zero client flags)**:
  - **92.37%** (`140 / 154`, beats FP8 91.1% and DeepSeek-V4.1-Flash 81.7%; median 20.67 s/item, TTFT p50 1.01 s, CJK leak 0.0%)
- **CJK answer-span soft penalty (optional mask)**:
  - With `HIVE_HY4_TOKEN_MASK` loaded, engine defaults `HIVE_HANJA_FILTER_DEFAULT=1` and `HIVE_HANJA_PENALTY_DEFAULT=5` cut unintended Hanja leakage on Korean free-form prompts (`120` items) from **11.7% → 2.5%** (and **0.0%** on assistant tasks) without degrading intentional Japanese/Chinese output. Override per request with `"hanja_filter": false`.

---

## Comparison with DeepSeek-V4.1-Flash (96 GB, 450 W)

| Metric | **Hy4 Flash 96 GB (MXFP4 + FP4 KV + Graph)** | **DeepSeek-V4.1-Flash (MXFP4 + RAM offload)** |
| --- | ---: | ---: |
| Expert VRAM residency | **20,992 / 20,992 (100.0%)** · CPU 0% | 4,118 / 15,360 (~26.8%) · CPU AVX2 active |
| Host RAM (`VmRSS`) | **192–208 GiB** | 479 GiB |
| Native context / 1M KV per session | 1,048,576 / 5.11 GiB (FP4 KV) | 1,048,576 / **0.94 GiB** |
| Greedy decode `c1 / c4 / c8` (450 W) | **95.2 / 175.1 / 247.6 tok/s** (TTFT **0.09 s**) | 64.6 / 121.2 / 163.2 tok/s (TTFT 0.22 s) |
| Thinking decode `c1 / c2 / c4` (450 W) | **90.5 / 126.6 / 174.7 tok/s** (TTFT **0.08 s**) | 64.6 / 91.8 / 106.9 tok/s |
| 17K cold prefill TTFT | **2.60 s** (6,438 tok/s) | 4.96 s (3,475 tok/s) |
| Multimodal assistant 6-feature (154) | **92.37%** (140/154) | 81.7% |
| LiveCodeBench v6 / GSM8K:100 | **84.9%** / **98.0%** | 75.8% / 96.0% |
| HumanEval+ / IFEval (prompt strict) | 92.1% / 92.05% | **93.3%** / **93.53%** |
| License | Tencent Hy License | **MIT** |

---

## Key Environment Switches

| Variable | Default (`config/hy4.env`) | Purpose |
| --- | --- | --- |
| `HIVE_HY4_EXPERTS_MXFP4` | `1` | Enable MSE MXFP4 routed experts (`3.586 MiB/expert`); set `0` for original FP8. |
| `HIVE_HY4_MXFP4_MSE` | `1` | Per-block MSE scale optimization during MXFP4 quantization (`0` = RTN). |
| `HIVE_HY4_MXFP4_CACHE` | *(unset)* | Path inside container (e.g. `/out/hy4-mxfp4-experts.bin`) to save/reload quantized MXFP4 experts in ~15 s. |
| `HIVE_HY4_KV_COMPRESS` | `fp4` | Sparse MLA KV format: `fp4` (5.11 GiB @ 1M), `fp8` (8.14 GiB @ 1M), or `off` (14.28 GiB BF16). |
| `HIVE_HY4_MX_DIRECT` | `1` | Zero-sync GPU-direct MXFP4 decode grouping when all experts are VRAM-resident (`M <= 8`). |
| `HIVE_HY4_DECODE_GRAPH` | `1` | 13-segment main decode/verify CUDA graphs (`decode_batch`, `verify`, `verify_batch` for `R <= 8`). |
| `HIVE_DECODE_FUSED3` | `1` | SM120 warp-level MXFP4 fused MoE decode kernel (`H = I = 1,536`). |
| `HIVE_HY4_FLASH_ATTN` | `1` | SM120 dual-MMA FlashAttention for prefill. |
| `HIVE_HY4_PREFILL_TILES` | `4` | Layer-major multi-chunk prefill tiling. |
| `HIVE_HY4_MTP_K` | `5` | DFly2 speculative draft depth (`0` disables DFly2, saving ~1.8 GiB VRAM for 16 GB cards). |
| `HIVE_HY4_TOKEN_MASK` | *(unset)* | Optional binary CJK token mask; activates `HIVE_HANJA_FILTER_DEFAULT=1` (`penalty=5`). |

See also: [hy4-track1-validation.md](hy4-track1-validation.md), [hy4-track2-mxfp4.md](hy4-track2-mxfp4.md), [hy4-track3-kv.md](hy4-track3-kv.md), [hy4-optimization-review.md](hy4-optimization-review.md).
