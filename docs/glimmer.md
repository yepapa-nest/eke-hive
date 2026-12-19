# Muse Glimmer 1.5 (`hived_glimmer`)

`hived_glimmer` is Eke Hive's native SM120 (`sm_120a`) inference engine for **Meta Muse Glimmer 1.5** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`): a **30B multimodal Dense NVFP4** model with a **2-block DFlash-2 speculative drafter**, a **50-layer ViT-G/14 vision encoder**, and **1,048,576 (1M) dynamic paged KV** at just **`13 KB/token`**.

On a single **RTX PRO 6000 Blackwell (96 GB)**, the entire model, DFlash-2 drafter, and ViT-G/14 fit in **`23.4 GiB` VRAM** and **`0.86 GiB` host RAM** (`19.1 s` cold start, `71.6 GiB` VRAM free).

---

## Architecture Summary

| Component | Muse Glimmer 1.5 (30B Dense NVFP4) |
| --- | --- |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (~17 GiB) + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (~1.8 GiB) |
| Backbone | 30B Dense NVFP4, 52 layers (39 sliding-window 2K + 13 global NoPE GQA) |
| Vision & context | 50-layer ViT-G/14 (`eager` mode), **1,048,576 (1M)** dynamic paged KV (`13 KB/tok`) |
| Speculative decoding | 2-block DFlash-2 (`B=32` Hybrid SpecInfer+Sequoia tree verify + batched W4A16 `M<=64` draft) |
| Idle VRAM / Host RAM | **23.4 GiB** VRAM (~71.6 GiB free on 96 GB) / **0.86 GiB** host RAM |
| Cold start to ready | **19.1 s** |

---

## Key SM120 Lossless Optimizations (R1 -> R4)

All optimizations below are verified lossless (`0` regressions on `quality_eval` 177Q `--effort low`: `176/177`, `99.4%`, all 5 suites `McNemar p = 1.0000`) and verified with `cuobjdump -res-usage` at **`STACK:0 LOCAL:0`** (zero register spills across all Glimmer kernels):

1. **R4 SM120 NVFP4 W4A16 `u4_vec` & `cp.async` DB/KS GEMV/GEMM (`HIVE_GLIMMER_FAST_W4A16=1`)**:
   - `M <= 2`: vectorized `nvfp4_w4a16_u4_vec_k<1/2>` reaches **`1,845 GB/s`** (`2.1-2.6x` faster).
   - `M = 3..64`: single pre-converted `bf16_to_f16_pad_k` + `cp.async` double-buffered / split-K `nvfp4_w4a16_cpasync_k` with `ldmatrix.x4` and coalesced `float2`/`bfloat162` stores (`qkvg/o M=16`: `28.1/14.4 us` `1.32-1.50x`; `M=32`: `39.6/22.7 us` `1.32-1.38x`; `lm_head M=32/64`: `839/1,280 us` `1.22-1.35x`, `d=0.0000`).
2. **R4 SM120 NVFP4 W4A4 `nostall16` MLP & `M_pad_gu=64` (`HIVE_GLIMMER_FAST_W4A4=1`)**:
   - `M <= 16`: custom `nvfp4_w4a4_nostall16_k` eliminates K-loop `syncthreads` and scale swizzling (`gate+up 84.3-87.7 us` = **`1,705-1,774 GB/s`**, `1.34-1.40x` vs `cuBLASLt`; `down 46.3-50.0 us` = **`1,495-1,615 GB/s`**, `1.21-1.30x`).
   - `M = 17..48`: padding merged `mlp_gu` to `64` rows selects a faster SM120 `cuBLASLt` tile plan (`117.5 -> 100.1 us`, `1,494 GB/s`), cutting 32-node tree verify from **`21.0 -> 16.1 ms @ 350 W / 14.6 ms @ 450 W`**.
3. **R4 Native `cuBLASLt MXFP8` Prefill & 50-Layer ViT-G/14 (`HIVE_GLIMMER_PREFILL_MXFP8=1`, `HIVE_GLIMMER_VISION_MXFP8=1`)**:
   - On-the-fly NVFP4->MXFP8 conversion inside existing `w_deq` (`0` extra VRAM) for `M > 64` attention `qkvg/o` and DFlash-2 `append()` cuts 4K prefill attention projections **`172.1 -> 98.7 ms` (`1.74x`)**.
   - Pre-swizzled native SM120 MXFP8 ViT-G/14 projections with single Q/K/V quantization, vectorized `uint4` layernorm/bias/gelu/residual, and precomputed `inv_freq_d + __sincosf` cut 50L ViT GPU time **`232.8 -> 180.0 ms` (`1.29x`)** and E2E 896x896 vision TTFT **`355.1 -> 299.4 ms (350 W) / 261.6 ms (450 W)`**.
4. **R4 DFlash-2 Batched W4A16 (`M <= 64`), Log-Odds Gate Fix & Lazy Batch Logits**:
   - Extended DFlash-2 direct W4A16 from `M <= 16` to `M <= 64` with merged `kv_view()`, eliminating `6,951` `nvfp4_dequant_k` calls (`401.4 ms`) during batched drafting and cutting `S=8` draft latency **`16.4 -> 3.6 ms @ 350 W (4.56x) / 3.1 ms @ 450 W (5.29x)`**.
   - Converted DFlash-2 draft confidence probabilities `p` to log-odds `log(p/(1-p))` in `glimmer_runtime.cpp` for `mtpg::bucket()`, added adaptive `batch_draft_k` (`HIVE_GLIMMER_MTP_BATCH_K`, default `S=2:7, S=3..4:4, S>=5:3`), and enabled shared `RtHasBatchLazyRows` (top-256 GPU candidate transfer instead of full-vocab D2H on sampled batches).
5. **R1-R3 Foundations Retained**:
   - DFlash-2 output-layer tap fix (`hidden_states[l+1]`), Hybrid SpecInfer+Sequoia `B=32` tree verification, GQA-16 `KT=64` XOR-swizzled prefill (`STACK:0`), Hybrid GQA-4/16 (`sp=94`) verification, `S=1` SWA split boost (`4->8`), SMEM-cached `add_postnorm_k`, in-place `15 ms` checkpoint restore (`503K: 5,115 -> 15 ms`, `341x`), and 16 MiB pinned double-buffered async checkpoint worker (`100K` RAM restore `237 ms`, `5.6x`).

---

## Measured Benchmarks (Single RTX PRO 6000 Blackwell 96 GB, 350 W & 450 W)

Measured with `tools/bench_chat.py` (12 mixed chat prompts, up to 600 tokens, `max_batch=8`, `--max-sessions 16`) on RTX PRO 6000 Blackwell (96 GB), exclusive GPU:

| Metric | R3 Baseline (350 W) | R4 Extreme (350 W) | Change (350 W) | R4 Extreme (450 W) | Change (450 W vs R3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy `c1` (total · per-stream · TTFT) | `130.0` (`131.2` · `0.06 s`) | **`171.4`** (`187.9` · `0.05 s`) | **+31.8%** | **`191.6`** (`210.2` · `0.05 s`) | **+47.4%** |
| Greedy `c1` (KO / EN / Code / Creative) | `101.6 / 149.2 / 201.5 / 161.2` | **`129.2 / 204.4 / 290.3 / 219.8`** | **+44.1% code** | **`144.2 / 230.9 / 320.7 / 245.5`** | **+59.2% code** |
| Greedy `c2` (total · per-stream) | `168.6` (`85.7`/req) | **`252.2`** (`134.2`/req) | **+49.6%** | **`281.8`** (`133.8`/req) | **+67.1%** |
| Greedy `c4` (total · per-stream) | `274.7` (`80.0`/req) | **`409.4`** (`112.6`/req) | **+49.0%** | **`467.4`** (`138.4`/req) | **+70.1%** |
| Greedy `c8` (total · per-stream) | `380.8` (`50.4`/req) | **`678.3`** (`103.9`/req) | **+78.1%** | **`780.5`** (`116.3`/req) | **+105.0% (2.05x)** |
| Think `high` (`T=1.0`) `c1` (code) | `125.7` (`183.2`) | **`169.0`** (`231.4`) | **+34.4%** | **`190.9`** (`280.5`) | **+51.9%** |
| Think `high` (`T=1.0`) `c2` | `186.9` (`95.8`/req) | **`240.4`** (`119.2`/req) | **+28.6%** | **`290.1`** (`142.4`/req) | **+55.2%** |
| Think `high` (`T=1.0`) `c4` | `301.9` (`77.1`/req) | **`436.0`** (`112.8`/req) | **+44.4%** | **`472.8`** (`123.8`/req) | **+56.6%** |
| Think `high` (`T=1.0`) `c8` | `432.3` (`61.2`/req) | **`717.1`** (`98.0`/req) | **+65.9%** | **`794.7`** (`113.2`/req) | **+83.8%** |
| 32-node tree draft / verify (Greedy) | `4.3 / 21.0 ms` | **`3.0 / 16.1 ms`** | **-24.5% total** | **`2.5 / 14.6 ms`** | **-32.4% total** |
| Batch `S=8` draft / verify | `16.4 / 18.6 ms` | **`3.6 / 16.7 ms`** | **4.56x draft** | **`3.1 / 15.0 ms`** | **5.29x draft** |
| Warm 4K (`4,849 tok`) TTFT | `720.8 ms` (`6.7K/s`) | **`646.9 ms`** (`7.5K/s`) | **-10.3%** | **`588.2 ms`** (`8.2K/s`) | **-18.4%** |
| Vision `896x896` (`1,196 tok`) TTFT | `355.1 ms` | **`299.4 ms`** | **-15.7%** | **`261.6 ms`** | **-26.3%** |
| Cold `4K` / `16K` / `32K` TTFT (dec) | `0.64 / 2.15 / 4.56 s` (`185/154/146`) | **`0.56 / 1.89 / 4.08 s`** (`206/214/193`) | **+12-14% pf** | **`0.50 / 1.61 / 3.47 s`** (`266/253/202`) | **+29-33% pf** |
| Long `64K` / `100K`* TTFT (dec) | `8.20 / 7.73 s` (`160 / 123`) | **`7.64 / 7.40 s`** (`183 / 155`) | **+26% 100K dec** | **`6.48 / 6.34 s`** (`211 / 188`) | **+52% 100K dec** |
| Power / Temp / SM Clock | `350 W · 61.0 C · 2,242 MHz` | `350 W · 61.2 C · 1,852 MHz` | SM-saturated | `450 W · 69.4 C · 2,430 MHz` | `+578 MHz SM` |

\* `4K / 16K / 32K` are 100% cold (`0` cached tokens); in the sequential `bench_chat.py` run `64K` reused `15,360` prefix tokens and `100K` reused `65,024` prefix tokens across all compared builds.

---

## Quality Verification (`tools/quality_eval.py`)

Measured with `--effort low --seed 20261001` on 177 automated tasks (`350 W`), 1:1 R3 Baseline vs R4 Extreme (`quality_compare.py`):

| Suite | R3 Baseline | R4 Extreme | McNemar `p` | Median Latency (R3 -> R4) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Total (`177Q`)** | **176 / 177 (99.4%)** | **176 / 177 (99.4%)** | **1.0000 all** | `349.5 -> 305.1 s` (**-12.7%**) | `0` regressions |
| RULER (`4K-100K`, `35Q`) | **35 / 35 (100.0%)** | **35 / 35 (100.0%)** | `1.0000` | `4.486 -> 4.028 s` (**-10.2%**) | `0/35` differing outputs (`1.48M` prompt tokens) |
| QA (`80Q`, KO/EN) | **79 / 80 (98.8%)** | **79 / 80 (98.8%)** | `1.0000` | `0.483 -> 0.352 s` (**-27.1%**) | `1 p->f / 1 f->p` exact parity |
| Code (`20Q`, Python) | **20 / 20 (100.0%)** | **20 / 20 (100.0%)** | `1.0000` | `0.468 -> 0.368 s` (**-21.4%**) | `100%` pass |
| Tool calling (`22Q`) | **22 / 22 (100.0%)** | **22 / 22 (100.0%)** | `1.0000` | `0.350 -> 0.305 s` (**-12.9%**) | `100%` pass |
| Ops (`20Q`, conc8/multi-turn) | **20 / 20 (100.0%)** | **20 / 20 (100.0%)** | `1.0000` | `1.022 -> 0.929 s` (**-9.1%**) | `conc8 1.1 s`, `0.00%` language mixing |
| Vision (`896x896` 3-case A/B) | 3 / 3 accurate | **3 / 3 accurate** | — | **-13.2% to -18.8%** | OpenAI + Anthropic 4-quadrant & pattern verified |

---

## Key Environment Switches

- **SM120 Kernels (all default `1`, set `0` for fallback)**: `HIVE_GLIMMER_FAST_W4A16`, `HIVE_GLIMMER_FAST_W4A4`, `HIVE_GLIMMER_PREFILL_MXFP8`, `HIVE_GLIMMER_VISION_MXFP8`, `HIVE_GLIMMER_GRAPH`.
- **DFlash-2 & Tree Speculation**: `HIVE_GLIMMER_DFLASH2_DIR`, `HIVE_GLIMMER_DFLASH2_K` (`15`), `HIVE_GLIMMER_MTP_K` (`0` disables), `HIVE_GLIMMER_MTP_BATCH_K` (`0` adaptive `S=2:7 / S=3..4:4 / S>=5:3`), `HIVE_GLIMMER_TREE_SPEC` (`1`), `HIVE_GLIMMER_TREE_BUDGET` (`32`), `HIVE_GLIMMER_TREE_TEMP` / `_BRANCH` / `_MINP`.
- **Checkpointing & Memory**: `HIVE_GLIMMER_CKPT_ASYNC` (`1`), `HIVE_GLIMMER_LOAD_INPLACE` (`1`), `HIVE_GLIMMER_SWA_KEEP` (`4`), `HIVE_GLIMMER_POOL_KEEP_MB` (`256` MiB warm free-page pool cap; excess freed KV pages are returned to CUDA via `cudaFree` for elastic multi-model co-residency), `HIVE_GLIMMER_W4A4_MODE` (`2`), `HIVE_GLIMMER_MLP_W4A16` (`0`), `HIVE_GLIMMER_CANDS` (`256`).

---

## Quick Start

```bash
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4-assistant

HIVE_MODEL=glimmer HIVE_VRAM_GB=96 \
  HIVE_CKPT=/models/Muse-Glimmer-1.5-30B-NVFP4 \
  HIVE_GLIMMER_DFLASH2_DIR=/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  scripts/hive-start.sh
```
