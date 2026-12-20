# Muse Glimmer 1.5 (`hived_glimmer`)

`hived_glimmer` is Eke Hive's native SM120 (`sm_120a`) inference engine for **Meta Muse Glimmer 1.5** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`): a **30B multimodal Dense NVFP4** model with a **2-block DFlash-2 speculative drafter**, a **50-layer ViT-G/14 vision encoder**, and **1,048,576 (1M) dynamic paged KV** at just **`13 KB/token`**.

On a single **RTX PRO 6000 Blackwell (96 GB)**, the entire model, DFlash-2 drafter, and ViT-G/14 fit in **`23.39-23.57 GiB` VRAM** and **`0.86-1.92 GiB` host RAM** (`~19 s` cold start, `>71.4 GiB` VRAM free standalone, or co-resident alongside Mistral 5 Nano on a single 96 GB GPU).

---

## Architecture Summary

| Component | Muse Glimmer 1.5 (30B Dense NVFP4) |
| --- | --- |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (~17 GiB) + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (~1.8 GiB) |
| Backbone | 30B Dense NVFP4, 52 layers (39 sliding-window 2K + 13 global NoPE GQA) |
| Vision & context | 50-layer ViT-G/14 (`eager` mode), **1,048,576 (1M)** 16-page slab-allocated dynamic paged KV (`13 KB/tok`) |
| Speculative decoding | 2-block DFlash-2 (`B=32` Hybrid SpecInfer+Sequoia tree verify + batched W4A16 `M<=64` draft) |
| Idle VRAM / Host RAM | **23.39-23.57 GiB** VRAM (~71.5 GiB free on 96 GB) / **0.86-1.92 GiB** host RAM |
| Cold start to ready | **~19.1 s** (including `cuBLASLt` & steady-state CUDA Graph pre-warming) |

---

## Key SM120 Lossless Optimizations (R1 -> R6)

All optimizations below are verified lossless (`quality_eval` 177Q `--effort low`: **`176 / 177 = 99.4%`**, `RULER 35/35` with `0/35` output differences, `QA 80/80`, `Tool 22/22`, `Ops 20/20`, all 5 suites `McNemar p = 1.0000`, plus bitwise unit tests in `glimmer_check --unit`) and verified with `cuobjdump -res-usage` at **`STACK:0 LOCAL:0`** (zero register spills across all Glimmer kernels):

1. **R4-R6 SM120 NVFP4 W4A16 `u4_vec`, Cold-L2 128B-Coalesced `cp.async` & Fused Padded-FP16 Epilogues (`HIVE_GLIMMER_FAST_W4A16=1`)**:
   - `M <= 2`: vectorized `nvfp4_w4a16_u4_vec_k<1/2>` reaches **`1,849 GB/s`** (`2.1-2.6x` faster).
   - `M = 3..64` (**Cold-L2 128B GDDR7 cache-line dispatch**): `M <= 16` uses `cpasync<1,4,2>` (`REG:40`, `6` CTAs/SM = `75%` occupancy) for `N >= 16384` and `cpasync<1,2,4>` (`REG:48`, `5` CTAs/SM) otherwise; `17 <= M <= 32` uses `cpasync<2,4,2>` (`REG:48`, `5` CTAs/SM) across all shapes including `lm_head` (`711 us`, **`1,380 GB/s`**); `33 <= M <= 64` uses `cpasync<4,4,2>`.
   - **R6 Fused Padded-FP16 Epilogues (`x_f16_ready`)**: fuses padded FP16 output emission directly into `rmsnorm_k`, `mul_sigmoid_gate_strided_vec8_k`, and `add_postnorm_k` (as well as DFlash-2 `df_grouped_conv_vec_k`, `df_attn_reduce_k`, and `df_gather_prop_k`), eliminating **105+ standalone `bf16_to_f16_pad_k` kernel launches and intermediate BF16 round-trips per verify step** (`qkvg + o_proj` cold-L2 `M=24..32`: **`0.062 -> 0.054-0.056 ms/layer`**; 32-node tree verify **`14.20 ms @ 450 W`** = **`202.9 tok/s` pure GPU**).
2. **R4-R6 SM120 NVFP4 W4A4 `nostall16` MLP, `M_pad_gu=64`, Streaming Quant & PostNorm+Quant Fusion (`HIVE_GLIMMER_FAST_W4A4=1`)**:
   - `M <= 16`: custom barrier-free `nvfp4_w4a4_nostall16_k` eliminates K-loop `syncthreads` and scale swizzling (`gate+up 84.3-87.7 us` = **`1,705-1,774 GB/s`**); `M = 17..48` pads merged `mlp_gu` to `64` rows on `cuBLASLt` (`0.098 + 0.034 = 0.132 ms/layer`).
   - **Bit-Identical Fused `add_postnorm_quant_{nvfp4,mxfp8}` & R6 `ld.global.cs.v4.u32` Streaming Loads**: fuses residual addition, post-attention RMSNorm, pre-MLP RMSNorm, and NVFP4/MXFP8 quantization into a single register pass while streaming large (`M >= 256`) prefill activations with cache-streaming hints so 96 MB L2 retains weights (`Short 9.3K` **`11,003 tok/s`**, `Warm 4K` **`470.0 ms`, `10,319 tok/s`**).
3. **R4-R6 Native `cuBLASLt MXFP8` Prefill, 1-Warp/Head Attention Prep & Residual-Fused 50-Layer ViT-G/14**:
   - On-the-fly NVFP4->MXFP8 conversion inside `w_deq` (`+0 B` VRAM) for `M > 64` attention `qkvg/o` and DFlash-2 `append()`, paired with barrier-free 1-warp/head (`4` heads/CTA, `0 B` SMEM) `qk_norm_rope_kv_write_k` and **R6 1-wave Split-K tuning** (`n_seqs == 1 -> 4`, `n_seqs == 2 -> 2` for `eff_k <= 512`).
   - **R5-R6 50-Layer ViT-G/14 QKV Merge & Residual+SMEM `layernorm_quant_mxfp8_swz_k`**: merges 50 layers of ViT `[q; k; v]` into one `[4608, 1536]` MXFP8 GEMM (`+0 B` VRAM) and fuses residual addition + SMEM-cached LayerNorm + MXFP8 quantization (`-99` additional ViT launches/image in R6), cutting E2E `896x896` vision TTFT **`355.1 -> 239.1 ms` (`-32.7%`)** and 3-case OpenAI 4-quadrant latency **`1.362 -> 0.348 s` (`3.91x`)**.
4. **R4-R6 DFlash-2 Batched W4A16, `float4` Warp-Shuffle Top-K, 16-Row Tile-Aware `mtpg::Gate` & 188-SM Candidate Sampling**:
   - Extended DFlash-2 direct W4A16 to `M <= 64`, Split-K (`8/4/2/1` -> 64 CTAs), merged 5-layer `ctx_kv_all`, and **R6 `float4` + warp-shuffle `df_topk16_stage1/2` + `uint4` `capture_slot_k`**, cutting DFlash-2 draft latency to **`2.30-2.40 ms` (`c1..c2`) / `2.70-3.10 ms` (`S=4..8`) @ 450 W**.
   - **R6 16-Row Tensor Core Tile-Boundary Extrapolation (`hive/mtp_gate.h`)**: separates within-tile per-row slope from discrete 16-row Tensor Core MMA tile steps (`1..16`, `17..32`, ...) in `mtpg::Gate::cost`/`vcost`, preventing `16 -> 17` boundary steps from locking `S=8` at `rows <= 16` and lifting `c8` throughput to **`842.5 tok/s` Greedy / `845.7 tok/s` Think @ 450 W (`734.8 tok/s` Think @ 350 W)**.
   - **R6 VRAM-Resident `cand_it_dev_`, Fused 2-Warp `argmax_sumexp` & 188-SM `topk_select_rows_t_ws`**: eliminates PCIe zero-copy mapped host reads across SMs and spreads softcapped (`tanh` at `30.0`) candidate top-K across `32 * M` CTAs on all 188 SMs.
5. **R1-R6 Elastic Slab KV Pool, Canonical Pre-Warmed CUDA Graphs & 1.5 GiB Coalesced Checkpoints**:
   - **R6 Canonical `GraphKey` (`!last_only`, binary `max_q_cls`) & Startup Graph Pre-Warming**: skips throwaway one-shot graph captures on final `M=1` prefill tail chunks (`-11 to -12 ms` TTFT across all prefills), canonicalizes `2 <= max_q <= 16` in `GraphKey` (`5-7x` fewer runtime graph captures), and pre-instantiates common `tree32` and `S=2/4/8` graphs during `HIVE_WARMUP`.
   - **R6 `1,536 MiB` Async Checkpoint Bounce (`>=256 GiB` RAM hosts) & `64 MiB` Coalesced Slab H2D Restore**: keeps `64K-100K` prefix snapshots (`0.76-1.15 GB`) off the engine thread (`-512 ms` on `100K*` prefill) and coalesces contiguous KV slab pages into `64 MiB` double-buffered PCIe Gen5 H2D bursts (`65K` host restore **`390 -> 166 ms`, `2.35x`**; `Long 100K*` TTFT **`7.73 -> 5.98 s`, `17,162 tok/s`**).

---

## Measured Benchmarks (Single RTX PRO 6000 Blackwell 96 GB, 350 W & 450 W)

Measured with `tools/bench_chat.py` (12-16 mixed chat prompts, up to 600 tokens, `max_batch=8`, `--max-sessions 16`) on RTX PRO 6000 Blackwell (96 GB), exclusive GPU:

| Metric | R3 Baseline (350 W) | R5 Extreme (450 W) | R6 Extreme (350 W) | R6 Extreme (450 W) | R6 450 W vs R3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy `c1` (total · per-stream · TTFT) | `130.0` (`131.2` · `0.06 s`) | `193.8` (`205.4` · `0.04 s`) | **`172.6`** (`174.9` · `0.05 s`) | **`198.4`** (`201.3` · `0.04 s`) | **+52.6%** |
| Greedy `c1` (KO / EN / Code / Creative) | `101.6 / 149.2 / 201.5 / 161.2` | `153.8 / 230.8 / 294.6 / 218.3` | **`136.4 / 196.1 / 273.4 / 196.6`** | **`156.7 / 225.5 / 314.0 / 226.0`** | **+54.2% KO / +55.8% Code** |
| Greedy `c2` (total · per-stream) | `168.6` (`85.7`/req) | `289.6` (`147.3`/req) | **`249.3`** (`135.8`/req) | **`295.8`** (`150.8`/req) | **+75.4%** |
| Greedy `c4` (total · per-stream) | `274.7` (`80.0`/req) | `499.3` (`141.9`/req) | **`431.8`** (`127.8`/req) | **`507.6`** (`147.8`/req) | **+84.8%** |
| Greedy `c8` (total · per-stream) | `380.8` (`50.4`/req) | `839.4` (`116.3`/req) | **`726.7`** (`106.6`/req) | **`842.5`** (`119.0`/req) | **+121.2% (2.21x)** |
| Think `high` (`T=1.0`) `c1` | `125.7` (`183.2` code) | `188.9` (`258.7` code) | **`173.3`** (`257.8` code) | **`192.1`** (`285.4` code) | **+52.8%** |
| Think `high` (`T=1.0`) `c2` | `186.9` (`95.8`/req) | `280.2` (`140.6`/req) | **`251.2`** (`130.0`/req) | **`291.2`** (`150.4`/req) | **+55.8%** |
| Think `high` (`T=1.0`) `c4` | `301.9` (`77.1`/req) | `487.7` (`129.0`/req) | **`428.6`** (`113.6`/req) | **`516.1`** (`134.5`/req) | **+71.0%** |
| Think `high` (`T=1.0`) `c8` | `432.3` (`61.2`/req) | `815.2` (`109.6`/req) | **`734.8`** (`98.8`/req) | **`845.7`** (`114.8`/req) | **+95.6% (1.96x)** |
| 32-node tree draft / verify (Greedy) | `4.3 / 21.0 ms` (`25.3`) | `2.5 / 14.3 ms` (`16.8`) | **`2.90 / 16.20 ms`** (`19.1`) | **`2.40 / 14.20 ms`** (`16.6`) | **-34.4% (202.9 tok/s GPU)** |
| Short `2.5K` / `4.8K` / `9.3K` TTFT | `482.8 / 742.9 / 1,266.8 ms` | `306.7 / 472.6 / 848.5 ms` | **`344.8 / 563.1 / 1,047.9 ms`** | **`303.6 / 468.9 / 847.9 ms`** | **-33.1% to -37.1% (11.0K/s)** |
| Warm `4K` (`4,850 tok`) TTFT | `720.8 ms` (`6.7K/s`) | `481.0 ms` (`10.1K/s`) | **`563.5 ms`** (`8.61K/s`) | **`470.0 ms`** (`10.32K/s`) | **-34.8%** |
| Vision `896x896` (`1,197 tok`) TTFT | `355.1 ms` (ViT `233 ms`) | `240.6 ms` (ViT `132 ms`) | **`288.0-290.1 ms`** | **`239.1 ms`** | **-32.7%** |
| Cold `4K` / `16K` / `32K` TTFT | `0.64 / 2.15 / 4.56 s` | `0.42 / 1.54 / 3.15 s` | **`0.49 / 1.83 / 3.78 s`** | **`0.41 / 1.53 / 3.13-3.15 s`** | **-30.9% to -35.9%** |
| Long `64K`* / `100K`* TTFT (dec) | `8.20 / 7.73 s` (`160 / 123`) | `6.17 / 6.34-6.42 s` (`186 / 184`) | **`7.23 / 7.40 s`** (`166 / 189`) | **`6.02 / 5.98 s`** (`200 / 203`) | **-26.6% / -22.6% (17.2K/s)** |
| Power / Temp / SM Clock / VRAM | `350 W · 61.0 C · 2,242 MHz` | `450 W · 70.9 C · 2,400 MHz` | `350 W · 65.2 C · 1,815 MHz` | `450 W · 70.8 C · 2,392 MHz` | `23.39-23.57 GiB VRAM` |

\* `4K / 16K / 32K` are 100% cold (`0` cached tokens); in the sequential `bench_chat.py` run `64K` reused `15,360` prefix tokens and `100K` reused `65,024` prefix tokens across all compared builds.

---

## Quality Verification (`tools/quality_eval.py`)

Measured with `--effort low --seed 20261001` on 177 automated tasks (`350 W`), 1:1 R3 Baseline vs R6 Extreme (`quality_compare.py`):

| Suite | R3 Baseline | R6 Extreme | McNemar `p` | Median Latency (R3 -> R6) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Total (`177Q`)** | **176 / 177 (99.4%)** | **176 / 177 (99.4%)** | **`1.0000` all** | `349.5 -> 295.2 s` (**-15.5%**) | **Exact parity (`176/177`)**, faster than R5 (`300.0 s`) |
| RULER (`4K-100K`, `35Q`) | **35 / 35 (100.0%)** | **35 / 35 (100.0%)** | `1.0000` | `4.486 -> 3.806 s` (**-15.2%**) | **`0/35` differing outputs** (`1.48M` prompt tokens) |
| QA (`80Q`, KO/EN) | **79 / 80 (98.8%)** | **80 / 80 (100.0%)** | `1.0000` | `0.483 -> 0.316 s` (**-34.6%**) | **`100%` pass (`+1` vs R3)** |
| Code (`20Q`, Python) | **20 / 20 (100.0%)** | **19 / 20 (95.0%)** | `1.0000` | `0.468 -> 0.397 s` (**-15.2%**) | `p = 1.0000` (1 `T>0` thinking roll) |
| Tool calling (`22Q`) | **22 / 22 (100.0%)** | **22 / 22 (100.0%)** | `1.0000` | `0.350 -> 0.302 s` (**-13.7%**) | **`100%` pass** |
| Ops (`20Q`, conc8/multi-turn) | **20 / 20 (100.0%)** | **20 / 20 (100.0%)** | `1.0000` | `1.022 -> 0.920 s` (**-10.0%**) | **`100%` pass**, `0.00%` language mixing |
| Vision (`896x896` 3-case A/B) | 3 / 3 accurate | **3 / 3 accurate** | — | **-22.9% to -74.4%** | OpenAI 4-quadrant `1.362 -> 0.348 s` (**3.91x**), Anthropic `0.467 -> 0.360 s` byte-identical |

---

## Key Environment Switches

- **SM120 Kernels (all default `1`, set `0` for fallback)**: `HIVE_GLIMMER_FAST_W4A16`, `HIVE_GLIMMER_FAST_W4A4`, `HIVE_GLIMMER_PREFILL_MXFP8`, `HIVE_GLIMMER_VISION_MXFP8`, `HIVE_GLIMMER_GRAPH`, `HIVE_WARMUP`.
- **DFlash-2 & Tree Speculation**: `HIVE_GLIMMER_DFLASH2_DIR`, `HIVE_GLIMMER_DFLASH2_K` (`15`), `HIVE_GLIMMER_MTP_K` (`0` disables), `HIVE_GLIMMER_MTP_BATCH_K` (`0` adaptive `S=2:7 / S=3..4:4 / S>=5:3`), `HIVE_GLIMMER_TREE_SPEC` (`1`), `HIVE_GLIMMER_TREE_BUDGET` (`32`), `HIVE_GLIMMER_TREE_TEMP` / `_BRANCH` / `_MINP`.
- **Checkpointing & Memory**: `HIVE_GLIMMER_CKPT_ASYNC` (`1`), `HIVE_GLIMMER_CKPT_BOUNCE_MB` (`1536` on >=256 GiB RAM hosts / `512` on >=64 GiB / `96` otherwise), `HIVE_GLIMMER_LOAD_INPLACE` (`1`), `HIVE_GLIMMER_SWA_KEEP` (`4`), `HIVE_GLIMMER_POOL_KEEP_MB` (`256` MiB warm free-slab pool cap; excess 16-page slabs are returned to CUDA via `cudaFree` for elastic multi-model co-residency), `HIVE_GLIMMER_W4A4_MODE` (`2`), `HIVE_GLIMMER_NOSTALL_MAX_M` (`16`), `HIVE_GLIMMER_W4A16_M32_MODE` (`0`), `HIVE_GLIMMER_W4A16_M64_MODE` (`0`), `HIVE_GLIMMER_MLP_W4A16` (`0`), `HIVE_GLIMMER_CANDS` (`256`).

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
