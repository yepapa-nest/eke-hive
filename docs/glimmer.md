# Muse Glimmer 1.5 (`hived_glimmer`)

`hived_glimmer` is Eke Hive's native SM120 (`sm_120a`) inference engine for **Meta Muse Glimmer 1.5** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`): a **30B multimodal Dense NVFP4** model with a **2-block DFlash-2 speculative drafter**, a **50-layer ViT-G/14 vision encoder**, and **1,048,576 (1M) dynamic paged KV** at just **`13 KB/token`**.

On a single **RTX PRO 6000 Blackwell (96 GB)** capped at **350 W**, the entire model, DFlash-2 drafter, and ViT-G/14 fit in **`22.8 GiB` VRAM** and **`0.70 GiB` host RAM** (`19.1 s` cold start, `72+ GiB` VRAM free).

---

## Architecture Summary

| Component | Muse Glimmer 1.5 (30B Dense NVFP4) |
| --- | --- |
| Checkpoint | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (~17 GiB) + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (~1.8 GiB) |
| Backbone | 30B Dense NVFP4, 52 layers (39 sliding-window 2K + 13 global NoPE GQA) |
| Vision & context | 50-layer ViT-G/14 (`eager` mode), **1,048,576 (1M)** dynamic paged KV (`13 KB/tok`) |
| Speculative decoding | 2-block DFlash-2 (`B=16` linear & **Hybrid SpecInfer+Sequoia `B=32` tree verification**) |
| Idle VRAM / Host RAM | **22.8 GiB** VRAM (~72.2 GiB free on 96 GB) / **0.70 GiB** host RAM |
| Cold start to ready | **19.1 s** |

---

## Key SM120 Lossless Optimizations (R1 -> R3)

All optimizations below are mathematically lossless (`0` regressions on `quality_eval` 177Q: `176/177`, `99.4%`):

1. **DFlash-2 Output-Layer Tap Fix & Hybrid SpecInfer+Sequoia Tree Verification (`B=32`)**:
   - Fixed the DFlash-2 hidden-state tap indexing so draft acceptance matches the reference drafter across both single-stream and batched decoding.
   - Replaced flat linear verification with **Hybrid SpecInfer+Sequoia `B=32` tree verification**, resolving pure-Sequoia variance on sampled `T=1.0` reasoning (`110.9 -> 125.3 tok/s`) while accelerating standalone code/reasoning to `203.0` / `261.1 tok/s` (`5.56 tok/step` mean acceptance on English reasoning).
2. **`nvfp4_w4a16_mma32_f16_k` Tensor-Core GEMM & Merged W4A4 `mlp_gu`**:
   - Custom SM120 W4A16 MMA-32 kernel halves HBM weight reads for `M=17..32`, cutting 32-node tree verification from **`24.8 -> 20.9 ms`** (`-3.9 ms`, `-15.7%` — only `+2.8 ms` above `M=16`'s `18.1 ms`) and cutting `lm_head` latency (`1.62 -> 1.24 ms`).
   - Merged `mlp_gu` W4A4 projection and CUDA-graphed target + draft paths minimize per-step launch overhead.
3. **GQA-16 `KT=64` XOR-Swizzled Prefill & Hybrid GQA-4/16 (`sp=94`) Verify**:
   - Eliminates shared-memory bank conflicts during long-context prefill (`400K` chunk latency **`2,856 -> 1,945 ms`**, **`1.47x`**) and switches dynamically between GQA-4 and GQA-16 during speculative verification.
4. **In-Place 15 ms Checkpoint Restore & Async Double-Buffered Worker**:
   - In-place paged-KV restore cuts `503K` session restore from **`5,115 -> 15 ms` (`341x`)** (100% cache hit TTFT: `100K 76 ms`, `503K 148 ms`).
   - 16 MiB pinned double-buffered async checkpoint worker (`HIVE_CKPT_HISTORY=8`, 256 GiB RAM pool) eliminates end-of-turn stalls and speeds up cold RAM restore `5.6x` (`100K: 1,335 -> 237 ms`).

---

## Measured Benchmarks (Single RTX PRO 6000 Blackwell 96 GB, 350 W)

Measured with `tools/bench_chat.py` (12 mixed chat prompts, up to 600 tokens) and fresh-salt long prompts on RTX PRO 6000 Blackwell (96 GB, `350 W`), exclusive GPU:

| Metric | R2 (Before) | R3 (After) | Change | Notes |
| --- | ---: | ---: | ---: | --- |
| Greedy `c1` (total · per-stream) | `110.1` | **`123.1`** (`118.7`/req) | **+11.8%** | TTFT `0.06 s` · Korean `100.3` · English `147.4` · Code `147.2` |
| Greedy `c2` (total · per-stream) | `147.6` | **`168.2`** (`86.1`/req) | **+14.0%** | `nvfp4_w4a16_mma32_f16_k` 2x HBM reduction at `M=17..32` |
| Greedy `c4` (total · per-stream) | `243.8` | **`263.5`** (`69.5`/req) | **+8.1%** | DFlash-2 tap fix lifts batched acceptance |
| Greedy `c8` (total · per-stream) | `408.5` | **`411.5`** (`55.7`/req) | **+0.7%** | Near 350 W power ceiling |
| Think `high` (`T=1.0`) `c1` | `114.3` | **`125.3`** (peak `130.4`) | **+9.6%** | Code `182–206 tok/s` · Hybrid SpecInfer+Sequoia |
| Think `high` (`T=1.0`) `c2` | `160.8` | **`185.8`** (`91.8`/req) | **+15.5%** | Largest concurrency gain |
| Think `high` (`T=1.0`) `c4` | `282.3` | **`310.9`** (`80.4`/req) | **+10.1%** | `mma32` + DFlash-2 v2 combined |
| Think `high` (`T=1.0`) `c8` | `413.7` | **`459.4`** (`64.0`/req) | **+11.0%** | `64.0 tok/s` per stream at 8-way concurrency |
| 32-node tree verify step | `24.8 ms` | **`20.9 ms`** | **-15.7%** | Only `+2.8 ms` above 16-node (`18.1 ms`) |
| Standalone 400-tok (KO / Code / Think) | `114.2` / — / — | **`174.3 / 203.0 / 261.1`** | **KO +52.6%** | English reasoning mean accept `5.56 tok/step` |
| Cold `4K` / `16K` / `32K` (TTFT · dec) | dec `109.1 / 109.5 / 104.8` | **`0.66 / 2.15 / 4.55 s`** · dec **`190.0 / 149.9 / 133.7`** | **+28–74% dec** | Prefill `5.7K–7.4K tok/s` |
| Cold `64K` / `100K` (TTFT · dec) | dec `107.6 / 107.6` | **`8.25 / 16.75 s`** · dec **`156.0 / 135.7`** | **+26–45% dec** | `64K 7.9K tok/s` · `100K 6.1K tok/s` |
| `503K` in-place restore / `100K` RAM restore | `5,115 ms` / `1,335 ms` | **`15 ms` / `237 ms`** | **341x / 5.6x** | 100% cache hit TTFT `76 ms` (`100K`) / `148 ms` (`503K`) |

---

## Quality Verification (`tools/quality_eval.py`)

Measured with `--effort low` on 177 automated tasks (350 W, R3):

| Suite | Score | Median Latency | Notes |
| --- | ---: | ---: | --- |
| **Total (`177Q`)** | **176 / 177 (99.4%)** | `352.3 s` total | Identical to R2 (`0` regressions), QA `-14.7%` latency |
| RULER (`4K–100K`, `35Q`) | **35 / 35 (100.0%)** | `4.62 s` | `7/7` at every context bucket (`4K/16K/32K/64K/100K`) |
| QA (`80Q`, KO/EN math, logic, facts) | **79 / 80 (98.8%)** | `0.469 s` | Down from `0.550 s` in R2 |
| Code (`20Q`, executed Python) | **20 / 20 (100.0%)** | `0.467 s` | Down from `0.500 s` in R2 |
| Tool calling (`22Q`) | **22 / 22 (100.0%)** | `0.349 s` | `100%` schema & multi-turn follow-up |
| Ops (`20Q`, conc8, multi-turn, stream) | **20 / 20 (100.0%)** | `0.99 s` | `conc8 1.2 s`, `0.00%` language mixing |

---

## Quick Start

```bash
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4-assistant

HIVE_MODEL=glimmer HIVE_VRAM_GB=96 \
  HIVE_CKPT=/models/Muse-Glimmer-1.5-30B-NVFP4 \
  HIVE_GLIMMER_DFLASH_DIR=/models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  scripts/hive-start.sh
```
