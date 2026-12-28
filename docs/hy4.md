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

### Hy4.1-flash-INT4 (220B Official INT4 + FP8 + 5-Layer DFly2.1 — R6 SM120 Native, 96 GB @ 450 W)

Measured on **RTX PRO 6000 Blackwell (96 GB @ 450 W)** with the official `Hy4.1-flash-INT4` checkpoint (`155.5B` backbone + `63.5B` Engram + SigLIP2 + 5-layer DFly2.1, **20,992 / 20,992 routed experts 100.0% VRAM-resident** in **`88.9 GiB` VRAM** + **`118.0 GiB`** pinned host UVA Engram, all CUDA kernels `STACK:0 LOCAL:0`, canary KL `4.75e-4`, `0` Hanja/kana leaks with 5-list CJK mask):

- **R6 SM120 Native Optimizations**: double-buffered `cp.async` SM120 native FP8 projections (`mma.m16n8k32.e4m3.e4m3`, eliminating 96 MiB BF16 weight dequantization for `M > 128`) + single-pass Gate+Up input quantization; dynamic warp-split `uint4b8 -> E4M3` Tensor Core grouped MoE prefill (`HIVE_HY4_SM120_MOE=1`); `hy4_fp8_gu_silu_gemv` extended to `M <= 8` (`-94` extra launches/step on `Q=7` DFly2.1 verification); single-CUDA-graph + single-sync Top-64 GPU sampled drafting (`hy4_dfly_sample_draw_k`, replacing 7 sequential `cudaStreamSynchronize` calls under `T > 0`); 512-thread parallel router grouping + `M <= 16` direct router GEMV; 128-row batched verify (`c=16`); and `TemplateCache` + 128-char seam parallel `TokenCache._whole_parallel_seams`.
- **Cold Prefill (`0` cache reuse, forced nonces)**:
  - `1K` (`1,073 tok`): **`179.3 ms` (`6,258.1 tok/s`, `+22.4%` vs R5)** · `4K` (`4,247 tok`): **`669.5 ms` (`6,484.3 tok/s`, `+9.0%`)** · `16K` (`16,913 tok`): **`2.71 s` (`6,308.1 tok/s`, `+7.9%`)** · `32K` (`33,765 tok`): **`5.40 s` (`6,300.2 tok/s`, `+7.5%`)** · `64K` (`67,458 tok`): **`11.00 s` (`6,178.3 tok/s`, `+7.3%`, server prep `219.8 -> 81.1 ms`, `-63.1%`)**.
- **Single-Stream Decode (`c=1`, 512 output tokens)**: 6-workload average **`161.5 tok/s` (`+6.2%`, `2.59 tok/step`, `69.9%` MTP accept)** — Math derivation (`T=0`) **`200.8 tok/s` (`+9.0%`)**, Thinking `high` (`T=0.7`) **`187.0 tok/s` (`+9.5%`)**, JSON schema (`T=0`) **`167.5 tok/s`**, CUDA C++ code (`T=0`) **`159.3 tok/s` (`+9.3%`)**, Korean prose (`T=0`) **`136.8 tok/s`**, Korean sampled chat (`T=0.7`) **`117.4 tok/s` (`+9.2%`)**.
- **Concurrency Scaling (`c=2..16`, 256 tokens/stream)**: `c=2` **`166.8 tok/s`** (`TTFT p50 157.4 ms`), `c=4` **`246.4 tok/s`** (`221.8 ms`), `c=8` **`327.8 tok/s`** (`396.6 ms`, `83.1%` MTP accept), **`c=16` `427.4 tok/s` (`+29.3%`, TTFT p50 `3,094.1 -> 751.2 ms` [`-75.7%`], max `7,435.4 -> 1,534.8 ms` [`4.84x` faster])**. Under simultaneous `16K` cold prefill + `c=2` active decode, prefill wall time drops **`3.31 -> 3.00 s` (`-9.4%`)** while concurrent decoders sustain **`57.9 / 56.2 tok/s` (`+4.8%`)**.
- **R7 Lossless Engine + On-Policy DFly2.1 Update (2026-12-28)**:
  - **118 GiB Engram 2 MB THP (`HIVE_HY4_ENGRAM_THP=1`)**: `MADV_HUGEPAGE` on the 63.5B host-resident UVA Engram tables (`118.02 GiB` / 100% `AnonHugePages`), reducing TLB misses on long-context prefill and high-concurrency decode.
  - **Single-CUDA-Graph + Staged DFly2.1 (`HIVE_MTP_DRAFT_STAGE=3`) & Fused Sampled Head**: unifies `Hy4Dfly::draft` and `draft_batch` into **1 CUDA graph** per step (`17 -> 1` host launches single-stream; `42 -> 5` small memcpys + 1 graph batched), fuses `hy4_int4_out_proj_add_write_max` + `sample_cands_fast_from_max` (removing the extra full-vocab `sc_argmax` read pass), and exposes staged drafting (`draft_stage`) with `HIVE_SUFFIX_DRAFT_SAMPLED=1`.
  - **Measured R7 (450 W, with balanced 4-domain on-policy FP8/BF16 DFly2.1 distillation, target 220B weights untouched, `12/12` QA, `0` Hanja/Kana leaks)**: JSON schema `167.5 -> 193.1 tok/s` (`+15.3%`, `3.31 tok/step`), Korean prose `136.8 -> 144.9 tok/s` (`+5.9%`), Korean sampled chat `117.4 -> 120.3 tok/s` (`+2.5%`, `+11.9%` vs R5), concurrency all-green (`c=2` **`177.1`**, `c=4` **`248.5`**, `c=8` **`333.1`**, **`c=16` `428.4 tok/s`** [`+29.6%` vs R5]), mixed `16K` prefill + `c=2` decode **`2.98 s`** wall (`58.1 / 57.6 tok/s`).
- **R8 Vision Tensor-Core, Zero-Transpose MLA & GPU-Direct FP8-Mid INT4 MoE Update (2026-12-28)**:
  - **ViT BF16 Tensor-Core FlashAttention + Fused QKV + LUT Patchify**: replaces scalar ViT attention (`vit_flash_attn_k`) with register-resident Q / register-packed P BF16 `mma.m16n8k16` FlashAttention (`vit_flash_attn_tc_k`, `HIVE_HY4_VIT_TC=0` escape hatch), fuses 81 separate Q/K/V GEMMs into 27 single QKV projections (`0` extra VRAM), vectorizes ViT LayerNorm (`uint4`), and accelerates Python image preprocessing with a bit-exact `[3, 256]` uint16 BF16 LUT + direct `IMAGE_PAD` token splicing (`32x` faster image-pad tokenization).
  - **Zero-Sync GPU-Direct INT4 MoE Prefill with Pre-Quantized FP8 Input & Fused FP8-Mid (`per-64` scale)**: eliminates all 41 host syncs, D2H/H2D copies, and CPU counting sorts per prefill chunk (`hy4_int4_prefill_group_k`), pre-quantizes latent input `x` once per layer instead of 24x per block, and fuses per-64 FP8 E4M3 quantization into the Gate+Up SwiGLU epilogue so the existing `216 MiB` intermediate buffer holds up to `8,673` tokens in **1 single wave** (`HIVE_MAX_CHUNK=8192`, `0` extra VRAM, `HIVE_HY4_MOE_FP8_MID=0` escape hatch).
  - **Zero-Transpose Absorbed MLA + Single-Quantized SM120 FP8 Prefill + Fast `mla_flash`**: replaces full-tensor transposes in `compute_q_abs` and `compute_o_v` with strided batched cuBLAS (`gemm_bf16_nn_batched_ld` / `gemm_bf16_batched_ld` + `hy4_extract_q_pe`), fuses single-pass SM120 FP8 activation quantization across `(linear_gate, q_a, kv_a)`, `(routed_down, sh_gate, sh_up)`, `sigmoid_gate + o_proj`, and direct `f32 -> FP8` `routed_up`, and removes per-tile SWA barrier overhead + uses `__expf` in `mla_flash`.
  - **Measured R8 (450 W, canary KL `3.44e-4` / resumed tail `7.39e-7`, `12/12` QA, exact 1080p OCR)**: 1080p vision + ~4.8K prompt TTFT **`2,335.5 -> 769.2 ms` (`3.04x` faster, `-67.1%`; 1080p ViT encode `~1,550 -> ~55 ms`, ~28x faster; standalone 1080p OCR `470.1 ms` TTFT)**; cold text prefill `1K` **`6,188 -> 6,686 tok/s` (`+8.1%`)**, `2K` **`6,441 -> 7,010 tok/s` (`+8.8%`)**, `4K` **`6,578 -> 7,164 tok/s` (`+8.9%`)**, `16K` **`6,539 -> 7,129 tok/s` (`+9.0%`)**; greedy decode `c=1` **`127.2 -> 143.2 tok/s` (`+12.6%`)**.
- **R9 Hybrid Graphed Tree Speculation, Zero-Spill Roofline Prefill, Content-Addressed Vision Cache & Branch-Distilled DFly2.1 Update (2026-12-28)**:
  - **Engine-Wide Multi-Branch Suffix Automaton, Vision Embedding Cache & EAGLE-3 Fusion Toolkit**: extends `V5Drafter` with O(1) multi-occurrence/suffix-link branch proposals (`draft_multi`) automatically fused into `DraftTree`, adds a family-agnostic content-addressed host-RAM LRU `VisionEmbedCache` (`HIVE_VISION_CACHE=1`, `256 MiB` host RAM, `0 MiB` permanent VRAM, eliminating `100%` of ViT encode latency on repeated images across sessions), and provides the family-agnostic EAGLE-3 multi-layer feature-fusion & Training-Time Test (`TTT`) drafter interface and distillation toolkit (`hive/eagle3_spec.h`, `tools/distill_eagle3_drafter.py`).
  - **16-Segment L2-Sorted MoE Grouping & Zero-Spill Register-Prefetched `fp8mid` Kernels**: upgrades `hy4_int4_prefill_group_k` to 16-segment L2-locality sorting and adds 2-stage register-prefetched `sm120_moe_int4_tc_gu_fp8mid_k` + weight-prefetched `sm120_moe_int4_tc_down_fp8mid_k` (`128` regs, `0 B` spills, `2 CTAs/SM`).
  - **13-Segment 42-Layer CUDA-Graphed Tree Verification (`RtHasTreeSpec`) + Hybrid Suffix-Tree Dispatch (`HIVE_HY4_TREE_MODE=hybrid`)**: implements zero-pollution tree scratch (`tree_swa_*` / `tree_sp_*`), `hy4_mla_swa_tree_attn_graphed` + `hy4_mla_sparse_tree_attn`, 2-sync GPU-autoregressive confidence-gated `Hy4Dfly::propose_tree`, and `commit_tree`, dispatching up to 24-node CUDA-graphed tree verification on V5 Suffix Automaton bursts and neural + multi-branch suffix continuations while zero-cost falling back to full-vocab `NC=64` online-gated staged linear `DFly2.1` on non-suffix steps.
  - **Branch-Aware On-Policy `DFly2.1` Continual Distillation**: distills `DFly2.1` on fresh 4-domain on-policy rollouts (`401.5K` tokens) while unfreezing INT4 `logit_correction` projections with MSE-optimal `uint4b8` group-128 re-quantization (target 220B weights untouched).
  - **Measured R9 (450 W, `12/12` QA, `0` Hanja/Kana leaks, exact 1080p OCR)**: 8-workload decode average **`201.1 tok/s` (`+7.2%` vs linear `187.6 tok/s`, `+24.5%` vs R6 `161.5 tok/s`)** — code/JSON suffix refactoring **`437.4–446.0 tok/s` (`15.4–16.7 tok/step`, `+40.7–43.7%`)**, Korean legal RAG (`T=0.7`) **`214.9 tok/s` (`4.49 tok/step`, `+17.5%`)**, math derivation **`212.2 tok/s` (`3.66 tok/step`)**, JSON schema **`194.9–207.0 tok/s`**, Korean prose **`148.9–151.1 tok/s`**, Korean sampled chat **`113.8–122.6 tok/s`**; concurrent decode `c=1` **`160.7 tok/s`**, `c=4` **`283.2–285.8 tok/s` (`+15.0%` vs R7)**, `c=8` **`356.0–363.2 tok/s` (`+9.0%` vs R7)**; cold text prefill `1K` **`6,815.9 tok/s`**, `2K` **`7,076.1–7,116.8 tok/s`**, **`4K` `7,289.6–7,341.5 tok/s`**, `16K` **`7,076.2–7,117.5 tok/s`**; `1080p` vision cache hit saves **`64.5 ms` (`842.8 -> 778.3 ms` at `5.6K` prompt tokens)**.

---

All measurements below were run on one **RTX PRO 6000 Blackwell (96 GB) capped at 450 W** (`-lgc 1800,2600`), Threadripper PRO 3975WX (32 cores, DDR4-2667, PCIe 4.0 x16), with `HIVE_HY4_EXPERTS_MXFP4=1`, `HIVE_HY4_MXFP4_MSE=1`, `HIVE_HY4_KV_COMPRESS=fp4`, `HIVE_HY4_MX_DIRECT=1`, `HIVE_HY4_DECODE_GRAPH=1`, and `HIVE_DECODE_FUSED3=1`. Smaller VRAM sizes use the engine's `HIVE_VRAM_LIMIT_MB` ballast (`32768` / `16384` MiB).

### Greedy chat benchmark (`tools/bench_chat.py`, `effort=none`, `temperature=0`)

Measured 2026-12-03, GPU capped at 450 W, no other requests on the server. `c1`–`c8` = total decode tok/s with that many
concurrent requests (per-request tok/s after the slash).

| VRAM Tier | VRAM Used | MXFP4 Cache Slots (%) | Decode Cache Hit | Host RAM (`VmRSS`) | c1 (TTFT) | c2 | c4 (total / req) | c8 (total / req) | 4K / 8K / 17K / 42K TTFT | Context & DFly2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **96 GB** | 89.9 GiB | **20,992 / 20,992 (100.0%)** | **100.0%** (`0` evict) | 193–216 GiB | **103.1 tok/s** (Code 130.9 · **0.09 s**) | **139.4** | **183.8** / 48.7 | **238.0** / 31.2 | **0.71 / 1.37 / 2.45 / 7.11 s** | **1M (1,048,576)** · DFly2 ON · Vision ON |
| **32 GB** | 31.2 GiB | **5,007 / 20,992 (23.9%)** | **85.5%** | 193.1 GiB | **43.6 tok/s** (Korean 46.9 · **0.80 s**) | 47.1 | **50.8** / 13.5 | 52.9 / 13.6 *(4 at a time, the rest queue)* | **2.85 / 5.52 / 4.37 / — s** | **128K (131,072)** · DFly2 ON · Vision ON |
| **16 GB** | 15.7 GiB | **1,089 / 20,992 (5.2%)** | **62.0%** | 192.9 GiB | **21.7 tok/s** (Korean 23.1 · **1.04 s**) | — | `max_batch=1` | — | **3.52 / 6.76 / 7.73 / — s** | **32K (32,768)** · DFly2 OFF · `--no-vision` |

At 32 GB and 16 GB the first long prompt after a start is the slowest: the experts it needs are promoted into the VRAM cache
as they are used (the 17K prompt came back sooner than the 8K prompt before it).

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

### Long prompts and multi-turn reuse (96 GB, 450 W)

Engine-level reads of real text (`hy4_check`, production switches, DFly2 off), before and after the tensor-core indexer
(`HIVE_HY4_INDEXER_TC`):

| Prompt | Reference indexer | Tensor-core indexer | |
| --- | ---: | ---: | ---: |
| 32,768 tokens | 6.36 s (5,152 tok/s) | **5.45 s (6,017 tok/s)** | −14% |
| 131,072 tokens | 34.80 s (3,766 tok/s) | **22.78 s (5,754 tok/s)** | −35% |

The reference kernel scored one (query, group) pair per warp, so the cost of a chunk grew with the depth it was read at; the
tensor-core kernel alone is 10.5× faster (2,048 queries × 32,768 groups, FP4 keys: 30.7 → 2.87 ms). Logits are not bitwise
against the reference kernel (cosine 0.9935 at 32,768 tokens); the same reference kernel moves further when only the prefill
chunk size changes (cosine 0.9919), and an unchanged rerun is bit-identical.

Warm follow-up turns on an existing conversation (`hy4_check --append`, about 8K–45K tokens deep; the times do not depend on
the depth in that range):

| New tokens in the turn | 64 | 256 | 512 | 1,024 | 2,048 | 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill time | 116 ms | 175 ms | 222 ms | 292 ms | 426 ms | 727 ms |

A turn of 64 rows already routes to most of a layer's 512 experts, so it reads nearly every expert's weights once: the routed
experts take 71% of a 64-row turn and 49% of a 2,048-row turn (bucket timers), and that part runs at memory bandwidth.

Returning to a saved state:

| | Before | Now |
| --- | ---: | ---: |
| Follow-up turn of a conversation with pictures, 10K tokens (`tools/image_reuse_check.py`, median) | 2.52 s (whole conversation read again) | **0.33 s** |
| Restoring the prompt-end checkpoint of a reasoning turn at 32,775 tokens (`hy4_check --restore-check 600`) | 73.2 ms (full copy) | **8.3 ms** (rings only) |

Decode without drafts is mostly bound by reading weights (a kernel trace of one 13.0 ms step: FP8 and BF16 projections 37%,
routed experts 16%, attention 7%, iHC mixing 11%). The iHC pre-combine now issues its loads
together: 69.7 → 72.4 tok/s at 8K, same output bytes.

---

## Quality & Correctness Verification (96 GB MXFP4 + 1M FP4 KV + CUDA Graph)

- **Kernel & memory safety**: `test_hy4_kernels` (FP8 + KV codecs + MXFP4 + `test_hy4_mxfp4_direct_graph` bitwise GPU grouping & CUDA graph replay) **ALL PASS**; 4× `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`, `initcheck`) **0 errors / 0 hazards**.
- **Logit parity**: 16K prefill MXFP4 vs FP8 cosine **0.9936** (`top1_match=True`); FP4 KV vs BF16 KV cosine **0.9945** (8/8 greedy tokens identical).
- **Bundled `tools/quality_eval.py --suite all` (165 items, 1M context, FP4 KV + Graph + `FUSED3`)**:
  - **RULER 4K–100K**: **33 / 35 (94.3%)** (`4K: 6/7`, `16K: 6/7`, `32K: 7/7`, `65K: 7/7`, `100K: 7/7`, 100K TTFT 17.8–22.7 s; with the reference indexer `4K: 7/7`, `100K: 6/7`, 100K TTFT 24.3 s)
  - **QA**: 74 / 80 (92.5%) · **Code**: **20 / 20 (100.0%)** · **Tool**: **22 / 22 (100.0%)** · **Ops**: **18 / 18** · whole suite 398 s (473 s with the reference indexer)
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

Both on one RTX PRO 6000 Blackwell 96 GB capped at 450 W, measured with `tools/bench_chat.py`. The DeepSeek-V4.1-Flash speed
figures are the best of its 450 W runs between 2026-11-29 and 2026-12-03.

| Metric | **Hy4 Flash 96 GB (MXFP4 + FP4 KV + Graph)** | **DeepSeek-V4.1-Flash (MXFP4 + RAM offload)** |
| --- | ---: | ---: |
| Expert VRAM residency | **20,992 / 20,992 (100.0%)** · CPU 0% | 4,061 / 15,360 (~26%) · CPU AVX2 active |
| Host RAM (`VmRSS`) | **193–216 GiB** | 480 GiB |
| Native context / 1M KV per session | 1,048,576 / 5.11 GiB (FP4 KV) | 1,048,576 / **0.94 GiB** |
| Greedy decode `c1 / c2 / c4 / c8` (450 W) | **103.1 / 139.4 / 183.8 / 238.0 tok/s** (TTFT **0.09 s**) | 85.7 / 107.9 / 123.0 / 172.2 tok/s (TTFT 0.22 s) |
| Thinking decode `c1 / c2 / c4` (450 W) | **90.5 / 126.6 / 174.7 tok/s** (TTFT **0.08 s**) | 64.6 / 91.8 / 106.9 tok/s |
| 8K / 17K prompt, time to first token | **1.37 / 2.45 s** (6,840 tok/s at 17K) | 2.89 / 4.16 s (4,133 tok/s at 17K) |
| 130K+ prompt read with nothing reused | 22.8 s (131,072 tokens, 5,754 tok/s) | **21.2 s** (145K tokens, 6,839 tok/s) |
| Multimodal assistant 6-feature (154) | **92.37%** (140/154) | 81.7% |
| LiveCodeBench v6 / GSM8K:100 | **84.9%** / **98.0%** | 75.8% / 96.0% |
| HumanEval+ / IFEval (prompt strict) | 92.1% / 92.05% | **93.3%** / **93.53%** |
| License | Tencent Hy License | **MIT** |

The Hy4 thinking figures and the benchmark scores other than `quality_eval` were measured earlier the same day with the same
weights, before the indexer, restore and iHC changes described above.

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
| `HIVE_HY4_INDEXER_TC` | `1` | Tensor-core scores of the compressed indexer (long-context prefill and decode). Scores equal the reference kernel to FP32 rounding; `0` = the reference kernel. |
| `HIVE_HY4_INDEXER_SKIP` | on | Skip the score launch while every complete group fits the selection budget (same output bytes); `0` keeps it. |
| `HIVE_HY4_RESTORE_RINGS` | on | Restore a session image the sequence still holds by copying only the rings and `h_last`; `0` always copies the whole image. |
| `HIVE_HY4_IHC_PIPE` | on | iHC pre-combine issues four iterations' loads together (same output bytes); `0` = one load round trip per iteration. |
| `HIVE_HY4_SAMPLING` | *(unset)* | Sampling defaults for fields a request leaves out are temperature 0.6, top_p 0.95, top_k 20; `model` restores `generation_config.json` (0.9, 1.0, no top_k). |
| `HIVE_IMAGE_CKPT` | `1` | Conversations with pictures reuse their prefix (prompt-end checkpoints and boundary snapshots are taken for image requests too). |
| `HIVE_CKPT_HISTORY` / `HIVE_FIRST_TAIL` | `4` / `1` | Prompt checkpoints kept per session; first-turn boundaries learned for request kinds that resend a long prompt (docs/configuration.md). |
| `HIVE_HY4_PREFILL_TILES` | `4` | Layer-major multi-chunk prefill tiling. |
| `HIVE_HY4_SM120_FP8` | `1` | Native SM120 FP8 Tensor Core (`m16n8k32.e4m3.e4m3`) projections for `M >= 9` without BF16 weight dequantization. |
| `HIVE_HY4_SM120_MOE` | `1` | Native SM120 `uint4b8 -> E4M3` Tensor Core grouped MoE prefill kernels (`Hy4.1-flash-INT4`). |
| `HIVE_HY4_ENGRAM_THP` | `1` | Advise 2 MB Transparent Huge Pages (`MADV_HUGEPAGE`) on the 118 GiB host UVA Engram tables (`0` disables). |
| `HIVE_HY4_MTP_K` | `5` | DFly2 / DFly2.1 speculative draft depth (`7` on `Hy4.1-flash-INT4`; `0` disables DFly, saving ~1.8 GiB VRAM for 16 GB cards). |
| `HIVE_MTP_DRAFT_STAGE` | `3` | Staged single-request DFly2.1 draft chain: draft the first `N` tokens, then extend one at a time while the gate allows more (`0` drafts the full chain at once). |
| `HIVE_SUFFIX_DRAFT_SAMPLED` | `1` | Enable lossless point-mass exact suffix drafting at `temperature > 0` (`hive/spec_sample.h` `dist_point`). |
| `HIVE_HY4_TREE_SPEC` | `1` | Enable 13-segment 42-layer CUDA-graphed lossless tree speculative verification (`RtHasTreeSpec`). |
| `HIVE_HY4_TREE_BUDGET` | `24` | Maximum verification tree nodes for V5 Suffix Automaton bursts and multi-branch suffix fusion (`2..32`). |
| `HIVE_HY4_TREE_MODE` | `hybrid` | `hybrid` dispatches CUDA-graphed tree verification on suffix bursts and neural + multi-branch suffix continuations while zero-cost falling back to full-vocab linear `DFly2.1` on non-suffix steps; `always` runs neural micro-trees on every step. |
| `HIVE_VISION_CACHE` | `1` | Family-agnostic content-addressed host-RAM LRU vision embedding cache (`HIVE_VISION_CACHE_MB=256` default). |
| `HIVE_HY4_TOKEN_MASK` | *(unset)* | Optional binary CJK token mask; activates `HIVE_HANJA_FILTER_DEFAULT=1` (`penalty=5`). |

See also: [hy4-track1-validation.md](hy4-track1-validation.md), [hy4-track2-mxfp4.md](hy4-track2-mxfp4.md), [hy4-track3-kv.md](hy4-track3-kv.md), [hy4-optimization-review.md](hy4-optimization-review.md).
