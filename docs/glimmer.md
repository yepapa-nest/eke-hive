# Muse Glimmer 1.5 (`hived_glimmer`)

`hived_glimmer` is Eke Hive's native SM120 (`sm_120a`) inference engine for **Meta Muse Glimmer 1.5** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`): a **30B multimodal Dense NVFP4** model with a **2-block DFlash-2 speculative drafter**, a **50-layer ViT-G/14 vision encoder**, and **1,048,576 (1M) dynamic paged KV** at just **`13 KB/token`**.

On a single **RTX PRO 6000 Blackwell (96 GB)**, the entire model, DFlash-2 drafter, and ViT-G/14 fit in **`23.38 GiB` VRAM** and **`0.86 GiB` host RAM** (`19.1 s` cold start, `71.65 GiB` VRAM free).

---

## Architecture Summary

| Component | Muse Glimmer 1.5 (30B Dense NVFP4) |
| --- | --- |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (~17 GiB) + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (~1.8 GiB) |
| Backbone | 30B Dense NVFP4, 52 layers (39 sliding-window 2K + 13 global NoPE GQA) |
| Vision & context | 50-layer ViT-G/14 (`eager` mode), **1,048,576 (1M)** 16-page slab-allocated dynamic paged KV (`13 KB/tok`) |
| Speculative decoding | 2-block DFlash-2 (`B=32` Hybrid SpecInfer+Sequoia tree verify + batched W4A16 `M<=64` draft) |
| Idle VRAM / Host RAM | **23.38 GiB** VRAM (~71.65 GiB free on 96 GB) / **0.86 GiB** host RAM |
| Cold start to ready | **19.1 s** |

---

## Key SM120 Lossless Optimizations (R1 -> R5)

All optimizations below are verified lossless (`quality_eval` 177Q `--effort low`, `RULER 35/35` with `0/35` output differences, `Code 20/20`, `Tool 22/22`, `Ops 20/20`, `McNemar p >= 0.50`, plus bitwise unit tests in `glimmer_check --unit`) and verified with `cuobjdump -res-usage` at **`STACK:0 LOCAL:0`** (zero register spills across all Glimmer kernels):

1. **R4-R5 SM120 NVFP4 W4A16 `u4_vec` & Cold-L2 128B-Coalesced `cp.async` GEMV/GEMM (`HIVE_GLIMMER_FAST_W4A16=1`)**:
   - `M <= 2`: vectorized `nvfp4_w4a16_u4_vec_k<1/2>` reaches **`1,845 GB/s`** (`2.1-2.6x` faster).
   - `M = 3..64` (**R5 Cold-L2 128B GDDR7 cache-line dispatch**): `M <= 16` uses `cpasync<1,4,2>` for `16384 <= N <= 65536` (`1,114 GB/s`) and `cpasync<1,2,4>` otherwise (`lm_head 665 us`, `1,475 GB/s`); `17 <= M <= 32` uses `cpasync<2,4,2>` across all shapes including `lm_head` (`988 -> 715 us`, **`1,374 GB/s`, `-28%`**); `33 <= M <= 64` uses `cpasync<4,4,2>`. Enforcing `KS >= 2` eliminates 64B half-cache-line GDDR7 thrashing under cold L2, cutting batched verify latency **`S=2: 18.3 -> 10.2 ms`, `S=4: 18.5 -> 10.3 ms`, `S=8: 18.6 -> 11.7 ms` (`@ 450 W`)** and lifting `c8` Greedy throughput to **`839.4 tok/s` (`2.20x` vs R3)**.
2. **R4-R5 SM120 NVFP4 W4A4 `nostall16` MLP, `M_pad_gu=64` & Bit-Identical PostNorm+Quant Fusion (`HIVE_GLIMMER_FAST_W4A4=1`)**:
   - `M <= 16`: custom barrier-free `nvfp4_w4a4_nostall16_k` eliminates K-loop `syncthreads` and scale swizzling (`gate+up 84.3-87.7 us` = **`1,705-1,774 GB/s`**; `down 46.3-50.0 us` = **`1,495-1,615 GB/s`**); `M = 17..48` pads merged `mlp_gu` to `64` rows, cutting 32-node tree verify to **`14.3 ms @ 450 W` (min `12.5 ms`)**.
   - **R5 Bit-Identical Fused `add_postnorm_quant_{nvfp4,mxfp8}`**: fuses residual addition, post-attention RMSNorm, pre-MLP RMSNorm, and NVFP4 (row-major & swizzled) or MXFP8 quantization into a single register pass, removing **52 kernel launches per decode/verify step** and **56-337 GB of intermediate BF16 HBM round-trips** across 16K-100K prefills (`Warm 4K` pure GPU engine **`503.1 -> 342.0 ms`, `10,082 tok/s`**).
3. **R4-R5 Native `cuBLASLt MXFP8` Prefill, 1-Warp/Head Attention Prep & Merged 50-Layer ViT-G/14**:
   - On-the-fly NVFP4->MXFP8 conversion inside `w_deq` (`+0 B` VRAM) for `M > 64` attention `qkvg/o` and DFlash-2 `append()`, paired with **R5 barrier-free 1-warp/head (`4` heads/CTA, `0 B` SMEM) `qk_norm_rope_kv_write_k`**.
   - **R5 50-Layer ViT-G/14 QKV Merge & LN/GELU+MXFP8 Fusion**: merges 50 layers of ViT `[q; k; v]` into one `[4608, 1536]` MXFP8 GEMM (`+0 B` VRAM, reusing `mlp_buf`) + `vision_qkv_bias_rope2d_split_k`, fuses `layernorm_quant_mxfp8_swz_k` and `add_bias_gelu_quant_mxfp8_swz_k`, and tunes `vision_flash_attn_96_k` (`__launch_bounds__(128, 3)`), cutting pure 50L ViT GPU latency **`232.8 -> 180.0 (R4) -> 132.0 ms` (`1.76x`)** and E2E 896x896 vision TTFT **`355.1 -> 240.6 ms` (`-32.2%`)**.
4. **R4-R5 DFlash-2 Batched W4A16 (`M <= 64`), Split-K TC Attention, Merged 5-Layer `ctx_kv_all` & Log-Odds Gate**:
   - Extended DFlash-2 direct W4A16 to `M <= 64` (`S=8` draft **`16.4 -> 3.1 ms`, `5.29x`**), converted probabilities `p` to log-odds `log(p/(1-p))` for `mtpg::bucket()`, added adaptive `batch_draft_k` (`HIVE_GLIMMER_MTP_BATCH_K`), and enabled shared `RtHasBatchLazyRows` + mapped zero-copy `sample_cands_fast`.
   - **R5 DFlash-2 Split-K (`8/4/2/1` for `S=1/2/4/8` -> always 64 CTAs)** + merged 5-layer `ctx_kv_all` (`[10240, 6656]`, `n_segs=10`) + barrier-free `df_head_norm_rope_ring_all5_k` (`15 -> 3` launches) + single-kernel `append_accepted_tree`, reducing idle VRAM by `-60 MiB` (`23.38 GiB`).
5. **R1-R5 Elastic Slab KV Pool & Coalesced 512 MiB Async Checkpoints**:
   - **R5 16-page (`1,024`-token, `13.3 MB`) slab-backed `PagePool`** reduces cold-prefill `cudaMalloc` calls `16x` (`Short 2.5K` **`482.8 -> 306.7 ms`, `-36.5%`**) while `PagePool::trim_free` (`HIVE_GLIMMER_POOL_KEEP_MB=256`) returns excess whole slabs via `cudaFree` for multi-model 96 GB co-residency.
   - **R5 dynamic `512 MiB` pinned bounce buffer (`HIVE_GLIMMER_CKPT_BOUNCE_MB`)** coalesces contiguous slab pages into single multi-megabyte PCIe DMA transfers so 16K-48K prefix snapshots run asynchronously off the engine thread, alongside `15 ms` in-place checkpoint restore (`503K: 5,115 -> 15 ms`, `341x`).

---

## Measured Benchmarks (Single RTX PRO 6000 Blackwell 96 GB, 350 W & 450 W)

Measured with `tools/bench_chat.py` (12 mixed chat prompts, up to 600 tokens, `max_batch=8`, `--max-sessions 16`) on RTX PRO 6000 Blackwell (96 GB), exclusive GPU:

| Metric | R3 Baseline (350 W) | R5 Extreme (350 W) | Change (350 W) | R5 Extreme (450 W) | Change (450 W vs R3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy `c1` (total · per-stream · TTFT) | `130.0` (`131.2` · `0.06 s`) | **`168.4`** (`178.4` · `0.05 s`) | **+29.5%** | **`193.8`** (`205.4` · `0.04 s`) | **+49.1%** |
| Greedy `c1` (KO / EN / Code / Creative) | `101.6 / 149.2 / 201.5 / 161.2` | **`133.7 / 200.4 / 255.8 / 189.6`** | **+31.6% KO** | **`153.8 / 230.8 / 294.6 / 218.3`** | **+51.4% KO** *(peak `413.3`)* |
| Greedy `c2` (total · per-stream) | `168.6` (`85.7`/req) | **`242.7`** (`124.8`/req) | **+43.9%** | **`289.6`** (`147.3`/req) | **+71.8%** |
| Greedy `c4` (total · per-stream) | `274.7` (`80.0`/req) | **`403.3`** (`114.2`/req) | **+46.8%** | **`499.3`** (`141.9`/req) | **+81.8%** |
| Greedy `c8` (total · per-stream) | `380.8` (`50.4`/req) | **`692.1`** (`100.7`/req) | **+81.7%** | **`839.4`** (`116.3`/req) | **+120.4% (2.20x)** |
| Think `high` (`T=1.0`) `c1` (code) | `125.7` (`183.2`) | **`168.2`** (`267.2`) | **+33.8%** | **`188.9`** (`258.7`, KO `161.7`) | **+50.3%** |
| Think `high` (`T=1.0`) `c2` | `186.9` (`95.8`/req) | **`245.7`** (`126.5`/req) | **+31.5%** | **`280.2`** (`140.6`/req) | **+49.9%** |
| Think `high` (`T=1.0`) `c4` | `301.9` (`77.1`/req) | **`427.0`** (`111.7`/req) | **+41.4%** | **`487.7`** (`129.0`/req) | **+61.5%** |
| Think `high` (`T=1.0`) `c8` | `432.3` (`61.2`/req) | **`711.8`** (`97.5`/req) | **+64.7%** | **`815.2`** (`109.6`/req) | **+88.6%** |
| 32-node tree draft / verify (Greedy) | `4.3 / 21.0 ms` | **`3.1 / 16.3 ms`** | **-23.3% total** | **`2.5 / 14.3 ms`** *(min `12.5`)* | **-33.6% total** |
| Batch `S=8` draft / verify (total) | `16.4 / 18.6 ms` (`35.0`) | **`3.8 / 12.9 ms`** (`16.7`) | **2.10x step** | **`3.1 / 11.7 ms`** (`14.8`) | **2.36x step** |
| Short `2.5K` (`2,490 tok`) TTFT | `482.8 ms` (`5.1K/s`) | **`346.4 ms`** (`7.2K/s`) | **-28.3%** | **`306.7 ms`** (`8.1K/s`, GPU `173 ms`) | **-36.5%** |
| Warm `4K` (`4,850 tok`) TTFT | `720.8 ms` (`6.7K/s`) | **`567.7 ms`** (`8.5K/s`) | **-21.2%** | **`481.0 ms`** (`10.1K/s`, GPU `342 ms`) | **-33.3%** |
| Vision `896x896` (`1,197 tok`) TTFT | `355.1 ms` (ViT `233 ms`) | **`291.4 ms`** | **-17.9%** | **`240.6 ms`** (ViT `132 ms`) | **-32.2% (1.76x ViT)** |
| Cold `4K` / `16K` / `32K` TTFT (dec) | `0.64 / 2.15 / 4.56 s` (`185/154/146`) | **`0.48 / 1.83 / 3.79 s`** (`237/192/182`) | **+17-33% pf** | **`0.42 / 1.54 / 3.15 s`** (`246/257/198`) | **+40-53% pf** |
| Long `64K` / `100K`* TTFT (dec) | `8.20 / 7.73 s` (`160 / 123`) | **`7.34 / 7.57 s`** (`166 / 146`) | **+19% 100K dec** | **`6.17 / 6.42 s`** (`186 / 184`) | **+50% 100K dec** |
| Power / Temp / SM Clock / VRAM | `350 W · 61.0 C · 2,242 MHz · 23.41 GiB` | `350 W · 65.8 C · 1,830 MHz · 23.38 GiB` | `-30 MiB VRAM` | `450 W · 70.9 C · 2,400 MHz · 23.38 GiB` | `+570 MHz SM` |

\* `4K / 16K / 32K` are 100% cold (`0` cached tokens); in the sequential `bench_chat.py` run `64K` reused `15,360` prefix tokens and `100K` reused `65,024` prefix tokens across all compared builds.

---

## Quality Verification (`tools/quality_eval.py`)

Measured with `--effort low --seed 20261001` on 177 automated tasks (`350 W`), 1:1 R3 Baseline vs R5 Extreme (`quality_compare.py`):

| Suite | R3 Baseline | R5 Extreme | McNemar `p` | Median Latency (R3 -> R5) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Total (`177Q`)** | **176 / 177 (99.4%)** | **174 / 177 (98.3%)** | **`p >= 0.50` all** | `349.5 -> 300.0 s` (**-14.2%**) | Zero statistically significant change |
| RULER (`4K-100K`, `35Q`) | **35 / 35 (100.0%)** | **35 / 35 (100.0%)** | `1.0000` | `4.486 -> 3.831 s` (**-14.6%**) | **`0/35` differing outputs** (`1.48M` prompt tokens) |
| QA (`80Q`, KO/EN) | **79 / 80 (98.8%)** | **77 / 80 (96.2%)** | `0.5000` | `0.483 -> 0.327 s` (**-32.3%**) | Thinking trajectory variance within noise |
| Code (`20Q`, Python) | **20 / 20 (100.0%)** | **20 / 20 (100.0%)** | `1.0000` | `0.468 -> 0.363 s` (**-22.4%**) | `100%` pass |
| Tool calling (`22Q`) | **22 / 22 (100.0%)** | **22 / 22 (100.0%)** | `1.0000` | `0.350 -> 0.299 s` (**-14.6%**) | `100%` pass |
| Ops (`20Q`, conc8/multi-turn) | **20 / 20 (100.0%)** | **20 / 20 (100.0%)** | `1.0000` | `1.022 -> 0.955 s` (**-6.6%**) | `0.00%` language mixing |
| Vision (`896x896` 3-case A/B) | 3 / 3 accurate | **3 / 3 accurate** | — | **-21.4% to -74.0%** | OpenAI 4-quadrant `1.362 -> 0.354 s`, Anthropic byte-identical |

---

## Key Environment Switches

- **SM120 Kernels (all default `1`, set `0` for fallback)**: `HIVE_GLIMMER_FAST_W4A16`, `HIVE_GLIMMER_FAST_W4A4`, `HIVE_GLIMMER_PREFILL_MXFP8`, `HIVE_GLIMMER_VISION_MXFP8`, `HIVE_GLIMMER_GRAPH`.
- **DFlash-2 & Tree Speculation**: `HIVE_GLIMMER_DFLASH2_DIR`, `HIVE_GLIMMER_DFLASH2_K` (`15`), `HIVE_GLIMMER_MTP_K` (`0` disables), `HIVE_GLIMMER_MTP_BATCH_K` (`0` adaptive `S=2:7 / S=3..4:4 / S>=5:3`), `HIVE_GLIMMER_TREE_SPEC` (`1`), `HIVE_GLIMMER_TREE_BUDGET` (`32`), `HIVE_GLIMMER_TREE_TEMP` / `_BRANCH` / `_MINP`.
- **Checkpointing & Memory**: `HIVE_GLIMMER_CKPT_ASYNC` (`1`), `HIVE_GLIMMER_CKPT_BOUNCE_MB` (`512` on >=64 GiB RAM hosts / `64` otherwise), `HIVE_GLIMMER_LOAD_INPLACE` (`1`), `HIVE_GLIMMER_SWA_KEEP` (`4`), `HIVE_GLIMMER_POOL_KEEP_MB` (`256` MiB warm free-slab pool cap; excess 16-page slabs are returned to CUDA via `cudaFree` for elastic multi-model co-residency), `HIVE_GLIMMER_W4A4_MODE` (`2`), `HIVE_GLIMMER_MLP_W4A16` (`0`), `HIVE_GLIMMER_CANDS` (`256`).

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
