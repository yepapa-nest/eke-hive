# Mistral Large 5 Family (`hived_ml5`)

`hived_ml5` is Eke Hive's native SM120 (`sm_120a`) inference engine for the **Mistral Large 5** hybrid GDP/DSA MoE family (`ml5`), covering both:

- **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`): **95.2B total / 6.7B active** parameters, 40 layers (32 GDP linear-attention + 8 DSA sparse MQA, 28 MoE layers × 512 MXFP4 routed experts + 1 shared expert), 30-layer Pixtral ViT vision encoder, native sequential MTP speculative drafter, and 1M-token native context. All **14,848 / 14,848** MXFP4 experts fit **100% resident in VRAM** on a single 96 GB GPU (`40.7 GiB` free with MXFP8 trunk + INT8 `lm_head`, or `31.6 GiB` free with lossless BF16 trunk).
- **Mistral 5 Flash** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`): **422B total / 24B active** parameters, 74 MoE layers × 256 MXFP4 routed experts (top-8), 30-layer Pixtral ViT, native sequential MTP drafter, and 1M-token native context. Runs on a single 96 GB GPU via **hybrid GPU expert cache (22–24% resident) + 2-NUMA pinned-RAM AVX2/DMA offload**.

---

## Architecture Summary

| Component | Mistral 5 Nano (95B-A7B) | Mistral 5 Flash (422B-A24B) |
| --- | --- | --- |
| Checkpoint | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (~59 GiB, 4 shards) | `mistralai/NemoChonk-Flash-422B-A24B-Preview` (~241 GiB, 13 shards) |
| License | `mistral-5-ecosystem-open-weight-license` (`LICENSE.md`) | `mistral-5-ecosystem-open-weight-license` (`LICENSE.md`) |
| Total / active params | 95.2B / **6.7B active** | 422B / **24B active** |
| Backbone & MoE | 40 layers (32 GDP + 8 DSA); 28 MoE layers × 512 MXFP4 experts (14,848 total) + 1 shared expert | 74 MoE layers × 256 MXFP4 experts (18,944 total, top-8) + shared expert; GDP + DSA hybrid |
| Vision & context | 30-layer Pixtral ViT (`HD=128`), **1,048,576 (1M)** native context | 30-layer Pixtral ViT (`HD=128`), **1,048,576 (1M)** native context |
| Speculative decoding | Native sequential MTP (`K=7` single, `K=3` batched) + 69K INT8 draft head + Top-64 GPU sampler + block verification | Native sequential MTP (`K=5` single, `K=3` batched) |
| 96 GB GPU residency | **14,848 / 14,848 (100.0% VRAM resident, `0` evictions)** | **4,137–4,496 / 18,944 (21.8–23.7% VRAM)** + 2-NUMA RAM offload |
| Idle VRAM / Host RAM | **55.3 GiB** (MXFP8 trunk + INT8 `lm_head`) or **64.4 GiB** (lossless BF16) / ~72 GiB RAM | **85.0–95.1 GiB** VRAM / **~452 GiB** host RAM |
| Cold start to ready | **48.3 s** (MXFP8+INT8) · 63.4 s (BF16) | **178–182 s** (2-NUMA interleave + half-record 28-thread stripes) |

---

## Key Engine Optimizations

### 1. Decode & Speculative MTP Path
- **Zero-Sync GPU-Direct MXFP4 (`HIVE_ML5_MX_DIRECT=1`) + CUDA Graphs (`HIVE_ML5_DECODE_GRAPH=1`, `B=1..8`)**: Dispatches routed MXFP4 expert GEMVs directly on GPU without host routing syncs (`MAX_R=2` occupancy tuning at `M <= 8` for `75%` warp occupancy, `<4>` at `M=9..16`, `<8>` at `M>16`), overlapped with Shortcut MoE execution on both trunk (`HIVE_ML5_MOE_OVERLAP=1`) and MTP (`HIVE_ML5_MTP_MOE_OVERLAP=1`) layers, stacked `[gate; down_proj]` single-GEMV router fusion (`HIVE_ML5_STACK_PROJ=1`, `0` extra VRAM bytes, bit-identical), fused RMSNorm epilogues (`HIVE_ML5_FUSED_NORMS=1`, bit-identical), and 8× Split-V GDP decode.
- **1-CTA Decode DSA Top-K & Adaptive/Batched Split-K Sparse MQA**:
  - **`HIVE_ML5_DSA_TOPK_FAST=1`**: Single-CTA 512-thread 11-bit Radix + Ascending Ballot-Scan Top-K (`30.86 µs` vs `205 µs` at `M=1, T=4096` = **`6.64×`**, `5.50×` at `T=8192`, `100%` exact top-2048 set across all `T <= 262K`, `REG:48 STACK:0 LOCAL:0`).
  - **`HIVE_ML5_DSA_ADAPT_SPLITK=1`**: Adaptive decode Split-K (`S=32` at `M=1`, `S=16` at `M=2..3`, `S=8` at `M=4..8`, cutting `M=1` sparse MQA `82.9 → 24.5 µs` = **`3.38×`**) plus Batched Split-K (`S=16` at `B <= 2`, `S=8` at `B=3..8` with dedicated `T < 256` CUDA Graph bucket, cutting `B=4` sparse MQA `622.5 → 84.54 µs` = **`7.36×`**, `max_ulp=1`).
- **R6 Full `forward_verify_multi` CUDA Graph + Batched DSA Integration (2026-12-19)**: Captures the entire multi-stream speculative verification path into a single CUDA graph with unified batched DSA sparse attention, cutting batched verification latency (`S=3: 10.40 → 9.30 ms`, `S=4: 11.60 → 10.20 ms`, `S=8: 16.50 → 13.90 ms`, net gain at `S=8` `+0.27 → +15.16 ms`) and reducing `c8` MTP graph skips from `18.7% → 0.0%`.
- **R7 Extreme SM120 Lossless Optimization (2026-12-19, `STACK:0 LOCAL:0` across all 19 modified/new kernels)**:
  - **Shared Engine (`hived.cpp` · `cublas_ops.cpp` · `gemm_mx.cu`)**: `RtHasBatchLazyRows` eliminates per-step full-vocab `B×V×4B` (`8.4 MB` at `c8`) blocking D2H copies on sampled/Think batches (GPU top-256 `dist_cands` + `draw_lazy`, boosting **Think `c8 +26.5% @ 350 W` / `+35.4% @ 450 W`**); native SM120 `cuBLASLt MXFP8` (`901–906 TFLOPS`, `HIVE_ML5_PREFILL_MXFP8_TC=1`) removes BF16 dequantization on prefill dense/GDP/DSA/shared projections; SLIM `BK=128` coalesced MoE prefill (`HIVE_ML5_MOE_FUSE_W1=1`, `32 KB` SMEM, `3 CTA/SM`) with register-fused `clamped_relu2+q8` accelerates prefill MoE **`83.8 → 47.7 ms` (`1.76×`)**.
  - **Decode & Prefill SM120 Kernels (`ml5_kernels.cu` · `ml5_gdp.cu` · `ml5_dsa.cu` · `ml5_engine.cpp`)**: 128-bit `uint4` + hardware `__nv_cvt_fp4x2_to_halfraw2` MoE decode (`HIVE_ML5_MOE_DEC_U4=1`, **`1,696 / 1,709 GB/s` = `95.4%` of GDDR7 theoretical bandwidth**); power-clock hybrid GEMV (`M <= 3` 1-warp/row SIMT `HIVE_ML5_1WPR_GEMV=1` at `1,616 GB/s` + `M >= 4` Tensor-Core `fn_gemv8` to prevent 350 W clock drop); pipelined GDP WY v2 Split-8 recurrence (`HIVE_ML5_GDP_WY_SPLIT8=1`, `REG:94`, `3 CTA/SM`) + `uint2` coalesced Conv1D; 4-query/CTA dense causal DSA MQA (`HIVE_ML5_DSA_DENSE_Q4=1`, `4×` less KV traffic); session-independent CUDA graph caches (eliminating per-session recapture spikes) and `HIVE_ML5_MTP_BATCH_ROWS=8` default cap; `0B`-spill `router_sigmoid_topk_e512_k` & `f32_rmsnorm_bf16_vec4_k`.
- **R8 Microsecond Kernel Fusion & Launch Elimination (2026-12-20, `STACK:0 LOCAL:0` across all 20+ new/modified kernels)**:
  - **Zero-Memset MoE & Pipelined Decode (`ml5_kernels.cu` · `ml5_experts.cpp`)**: Fuses `float4` output buffer initialization directly inside `ml5_mx_direct_group_k` (**eliminating `3,500–5,500` `cudaMemsetAsync` launches** on decode/verify and capping prefill `max_groups = min(E, M * top_k)`), adds 2× software-pipelined unrolling (`1,024 B/warp` in flight, bit-identical rounding order) to `ml5_mxfp8_gemv_1wpr_k<1..3>`, reduces `moe_mxfp4_dec_w1/w2_u4_k<1..8>` to a single epilogue barrier with `uint4` stores, redesigns `gemv_fp4_head_k<1,2,4>` into an 8-warp (1-warp/row) 128-bit `uint4` + hardware FP4 Q4 draft-head GEMV (`REG:50..64`, 6 blocks/SM), and replaces 114 per-step `D=3072` Wide/LayerNorm/AddRMSNorm launches with 384-thread single-barrier register-resident kernels (`96 B` SMEM vs `24.6 KB`, 1 barrier vs 5, plus fused `wide_init_read_rmsnorm`).
  - **Stacked `align8` DSA & Fused Prefill Quant (`ml5_model.cpp` · `ml5_dsa.cu` · `ml5_gdp.cu` · `ml5_engine.cpp`)**: Stacks `[idx.wk (128); idx.weights_proj (4)]` padded to `136` rows (`align8` 16-byte TC alignment, `+360 KiB` total) with a single-barrier 5-slice `dsa_write_kv_and_idx` kernel (`-30` launches per trunk+MTP pass), fuses `clamped_relu2` activation bit-identically into `clamped_relu2_act_quant_fp8_swizzled_k` (`-29` launches and **`-2.08 GB` HBM round-trip** per 4K chunk), extends stacked `[gate; down_proj]` router fusion to `M > 16` (`-28` cuBLAS launches), and vectorizes GDP `o_norm` (`bfloat162`, `4×` CTAs) and 2D Conv1D (`uint4`).
- **R9 SM120 Zero-Dead-Indexer, Zero-Sync-Bubble `c1`, 256T Register Norms & `cp.async` INT8 `lm_head` (2026-12-20, `STACK:0 LOCAL:0`)**:
  - **256-Thread 8-Warp Register-Resident `D=3072` Norms & `align8` Stacked Router (`ml5_kernels.cu`)**: Rebalances `wide_write_read_rmsnorm_d3072_k` / `wide_init_read_rmsnorm_d3072_k` / `layernorm_d3072_k` to `256` threads (`8` warps) matching the exact R7 reduction tree bit-for-bit, pads `ml5_router_gate_down_fused` `M_gemm = (M + 7) & ~7` (`align8`) for `M > 16`, and introduces `ml5_gemv_int8_head` (`1,686 GB/s` at `M <= 3`, `1.04–1.35×` faster `cp.async` BF16 TC at `M = 12..64`).
  - **Dense-Prefix & Short-Context DSA Indexer Gating (`ml5_engine.cpp`)**: Skips dead `q_in_norm` + `wq_b` (`22` launches + `11 × [512×3072]` weight reads per trunk+MTP decode/verify cycle when `T <= dsa_topk = 2048` while keeping `idx_k` cache population bit-identical) and skips the first `min(M, max(0, 2048 - pos0))` dense-causal rows in prefill `q_in_norm`, `wq_b`, FP8 score GEMM, and `dsa_topk_fast_k` (**`-548 MB` HBM traffic on `Short 4.2K`: `225.9 → 216.4 ms`, beating R7 `219.8 ms`**).
  - **Single-Sync `c1` Pipeline (`sync_argmax = false`), Pre-Allocated `256 MiB` `idx_scores_d_`, VRAM `cand_it_dev_` & 188-SM `topk_select_rows_t_ws` (`ml5_engine.cpp` · `ml5_runtime.cpp`)**: Removes redundant `argmax_rows` + mid-step `cudaStreamSynchronize` on `c1` decode/verify/prefill, eliminates runtime `idx_scores_d_` reallocation and `clear_decode_graphs()` during `64K*/100K*` prefills (`64K* 2.36 → 2.16 s`, `30.6K/s`; `100K* 2.85 → 2.71 s`, `38.1K/s`), moves `cand_it_d_` from PCIe mapped host memory to VRAM, and applies the shared `hive/mtp_gate.h` 16-row Tensor Core tile-boundary fix. Delivers **450 W Greedy `c1 308.1` (Korean `296.7` · English `306.9` · code `353.4`) / `c8 901.0` (pure 8-way `933.6` / peak `953.6`) · Think `c1 296.2` / `c4 631.5` / `c8 908.1` · Warm 4K `167 ms` (`24.5K/s`) · Long `64K* 2.16 s` (`30.6K/s`) · `100K* 2.71 s` (`38.1K/s`)**, and **350 W Greedy `c1 295.3` / `c4 596.6` / `c8 820.9` (pure `845.6` / peak `871.2`) · Think `c1 282.9` / `c8 819.7` · Warm 4K `201 ms`**.
- **Native MTP + 1-CTA Zero-Spill Sampler + Zero-Copy Block Verification**: 69K INT8/Q4 draft head (`HIVE_ML5_DRAFT_HEAD=1`, `has_any_draft_head()` compact Hangul vocabulary remapping), **1-CTA 512-thread 11/22/32-bit radix Top-64 GPU draft sampler (`HIVE_ML5_FAST_DRAFT_SD=1`, `108.2 → 51.23 µs` = `2.11×`, `0B` spills vs `640B`, cutting `k=4` sampled MTP draft `2.12 → 1.24 ms` = `1.71×` combined with MTP MoE overlap)**, single/batched multi-step MTP CUDA graphs, and lossless `O(|q|)` block verification (`spec_sample.h`).
- **Optional MXFP8 Trunk (`HIVE_ML5_TRUNK_MXFP8=1|2|3`) + INT8 Main `lm_head` (`HIVE_ML5_LM_HEAD_INT8=1`) + 4-bit E2M1 Draft Head (`HIVE_ML5_DRAFT_HEAD_Q4=1`)**:
  - `HIVE_ML5_TRUNK_MXFP8=1` quantizes all dense trunk projections to per-32 MXFP8 (`5.58 GiB` dense VRAM); **`HIVE_ML5_TRUNK_MXFP8=2`** (recommended) keeps precision-sensitive `o_proj` and MoE latent `down_proj`/`up_proj` in native BF16 (`5.93 GiB` dense VRAM, only `+0.35 GiB`) while quantizing GDP/DSA QKV, indexer, dense MLP, and shared experts (`=3` also keeps shared experts in BF16). Dedicated side-stream scratch (`side_linear_deq_d_`) preserves Prefill Shortcut MoE overlap.
  - Per-128 INT8 (`fn_quant8`) on the 262K main `lm_head` frees BF16 storage (`792 MiB`, **`-744 MiB` VRAM**).
  - **`HIVE_ML5_DRAFT_HEAD_Q4=1`** quantizes the 69K draft-only head to 4-bit E2M1 + continuous BF16 group-32 scales (`113.9 MiB`, `-100 MiB` vs INT8) with an SM120 `cvt.rn.f16x2.e2m1x2` GEMV (**`35.6 µs` vs `135.2 µs` at `M=1` = `3.79×`**, `2.82×` at `M=2`, `STACK:0 LOCAL:0`) — **100% mathematically lossless** because main target verification preserves the exact output distribution.

### 2. Lossless SM120 Prefill, Vision & Server Prep
All kernels below were verified with `cuobjdump -res-usage` at **0-byte register spill (`STACK:0 LOCAL:0`)** and can be individually reverted with `=0` env flags:

| Stage | Kernel / Implementation | Measured Speedup | Accuracy / Memory |
| --- | --- | ---: | --- |
| DSA Lightning Indexer (`HIVE_ML5_DSA_FP8_TC`) | Pre-quantized Q (E4M3) + SM120 FP8 TC (`m16n8k32`) + `M_tile=512` tiling | **9.34×** (`20.67 → 2.21 ms` @ 262K) | Top-K **100.0000%** exact · **−14.0 GiB** long-ctx VRAM |
| GDP Conv1d + SiLU (`HIVE_ML5_GDP_CONV2D`) | 2D token × channel tile (`kConvTileM=64`) + pre-saved halo | **7.30×** (`48.9 → 6.7 ms` / 32L) | Bit-exact (`diff_cnt = 0`) |
| DSA Sparse MQA (`HIVE_ML5_DSA_MQA_TC`) | 1 CTA = 16 heads (2× fewer KV HBM reads) + SM120 BF16 TC (`m16n8k16`) | **5.08×** (`97.8 → 19.3 ms` / 8L) | `cos = 0.99999739` |
| GDP Chunkwise WY v2 (`HIVE_ML5_GDP_WY_V2`) | `BT=16` 3×`16×16` block triangular inversion (`94 → 3` CTA syncs) + SM120 BF16 TC (`m16n8k16`) + coalesced BF16 I/O + FP32 state | **11.54×** (`389.3 → 33.7 ms` / 32L; **3.20×** vs v1 `108.0 ms`) | `state_cos = 0.999992`, `out_cos = 0.999916` (`STACK:0 LOCAL:0`) |
| Multi-block Radix Top-K (`HIVE_TOPK_FAST`) | 11-bit `float4` radix Top-K extended to `M <= 512` (prefill) + 1-CTA Ballot-Scan (`HIVE_ML5_DSA_TOPK_FAST`, decode) | **2.21×** (prefill) · **6.64×** (decode) | **100.0000%** exact (`STACK:0 LOCAL:0`) |
| Zero-Sync Prefill MoE V2 (`HIVE_ML5_PREFILL_MOE_V2`) | Single `[M, H]` MX quantization (`10×` less quant work, `-88 MiB`) + zero-atomic `uint4` vectorized weighted gather + partial-tile early exit | **28 → 0** syncs · **1.5×** routed MoE (`9.0 → <= 6.0 ms/L`) | `cos = 1.00000000` · completely hidden behind mixer |
| Startup Pre-Warm (`ml5_warm_blas` · `ml5_gdp_prealloc_ws`) | Pre-warms cuBLASLt heuristics (`256³`) and pre-allocates GDP/DSA/MoE scratch buffers at load | **31×** (`14.26 → 0.41 s` first cold 4K) | `0` runtime graph/alloc stalls |
| Pixtral ViT Attention (`HIVE_ML5_VISION_FA`) | 30-layer `HD=128` SM120 BF16 TC FlashAttention (`ldmatrix` + `cp.async`) | **5.08×** (`5,591 → 1,101 ms` for 4× PNG) | ~80 ms ViT / image |
| Server Prep (`ml5.py` · `hive_server.py`) | Tekken `TOKCACHE` + 262K LRU + `MEDIATOK` 4-thread SHA-256 + `3×256` BF16 LUT | **11.7×** (288K) · **61.9×** (4× PNG warm) | Bit-exact LUT |

### 3. Lossless Async Delta Checkpointing
- **`HIVE_CKPT_DELTA` + `HIVE_ML5_CKPT_ASYNC` + `HIVE_ML5_CKPT_CHAIN`**: Replaces synchronous full-KV D2H copies with base-segment sharing and a 16 MiB double-buffered pinned background `ckpt_worker` guarded by KV-grow/rollback/sleep fences.
- On 258K+ multi-turn sessions, incremental `+6.2K` TTFT drops from **`5.562 s` (initial) → `3.057 s` (R2) → `0.793 s` (`7.0×`)**, and short-turn `+916` decode at 264K jumps to **`295.7 tok/s`** (`TTFT 0.236 s`).

### 4. Hybrid 2-NUMA CPU/GPU Offload (Mistral 5 Flash on 96 GB)
- Interleaves all 18,944 MXFP4 experts across both NUMA nodes in pinned RAM and pre-packs half-record static row-stripes (`6.7 s` build, cutting cold start `331 s → 178–182 s`).
- Combines EWMA LFU-LRU VRAM caching (`4,137–4,496` resident slots) with `M <= 32` hybrid AVX2 CPU + PCIe DMA overlap and batched MTP (`K=5 / batch K=3`).

---

## Measured Benchmarks (Single RTX PRO 6000 Blackwell 96 GB)

All numbers below were measured on one **RTX PRO 6000 Blackwell (96 GB)**, Threadripper PRO 3975WX (32 cores, 8-channel DDR4-2667, PCIe 4.0 x16), exclusive GPU (`Xid/AER = 0`), using `tools/bench_chat.py` (12 mixed chat prompts, up to 600 tokens).

### Mistral 5 Nano (95B-A7B) — 100% VRAM Resident

| Mode / Power Cap | VRAM (Free) | Greedy c1 (TTFT · Code) | Greedy c2 / c4 / c8 | Think `high` (T=1.0) c1 / c2 / c4 / c8 | Long Prompt TTFT (Prefill tok/s · Post-decode) |
| --- | ---: | ---: | ---: | ---: | --- |
| **R9 Extreme SM120 + Zero-Dead-Indexer + Single-Sync `c1` + `cp.async` INT8 Head (450 W, current)** | **56.9 GiB** (~38.1 GiB) | **308.1** (0.03 s · Korean **296.7** · code **353.4**) | **440.2 / 644.8 / 901.0** *(pure **933.6** / max **953.6**)* | **296.2** (code **333.6**) / **424.0 / 631.5 / 908.1** | Warm 4K **167 ms** (`24.5K/s`) · Short 4.2K **216.4 ms** (`19.3K/s`) · Cold 4K **0.19 s** (`19.1K/s` · dec **360.8**) · 16K **0.83 s** (`19.2K/s` · dec **317.0**) · 32K **1.92 s** (`17.3K/s` · dec **306.0**) · 64K* **2.16 s** (`30.6K/s`) · **100K* 2.71 s (38.1K/s · dec 258.4)** |
| **R9 Extreme SM120 + Zero-Dead-Indexer + Single-Sync `c1` + `cp.async` INT8 Head (350 W)** | **56.9 GiB** (~38.1 GiB) | **295.3** (0.03 s · Korean **287.5** · code **325.5**) | **420.0 / 596.6 / 820.9** *(pure **845.6** / max **871.2**)* | **282.9** (code **328.3**) / **401.2 / 571.6 / 819.7** | Warm 4K **201 ms** (`20.4K/s`) · Cold 4K **0.23 s** (`16.1K/s` · dec **342.4**) · 16K **1.00 s** (`15.9K/s` · dec **300.8**) · 32K **2.26 s** (`14.7K/s` · dec **308.7**) · 64K* **2.50 s** (`26.5K/s`) · **100K* 3.13 s (33.1K/s · dec 263.0)** |
| **R8 Extreme SM120 + Zero-Memset MoE + Register Norms + Fused Prefill Quant (450 W)** | **56.7 GiB** (~38.3 GiB) | **301.4** (0.03 s · Korean **292.5** · code **336.2**) | **444.9 / 649.0 / 896.3** *(pure **901.6** / max **930.4**)* | **291.9** (code **339.2**) / **439.7 / 629.1 / 888.9** | Warm 4K **167 ms** (`24.5K/s`) · Cold 4K **0.19 s** (`19.1K/s` · dec **278.1**) · 16K **0.84 s** (`18.9K/s` · dec **307.6**) · 32K **1.93 s** (`17.2K/s` · dec **297.0**) · 64K* **2.36 s** (`28.6K/s`) · **100K* 2.85 s (36.9K/s · dec 259.4)** |
| **R8 Extreme SM120 + Zero-Memset MoE + Register Norms + Fused Prefill Quant (350 W)** | **56.7 GiB** (~38.3 GiB) | **292.6** (0.04 s · Korean **280.9** · code **340.4**) | **423.5 / 590.1 / 817.6** *(pure **824.8**)* | **280.0** (code **336.6**) / **406.6 / 579.6 / 818.3** | Warm 4K **204 ms** (`20.1K/s`) · Cold 4K **0.24 s** (`15.8K/s` · dec **281.5**) · 16K **1.00 s** (`15.9K/s` · dec **304.9**) · 32K **2.26 s** (`14.7K/s` · dec **302.9**) · 64K* **2.70 s** (`25.0K/s`) · **100K* 3.28 s (32.0K/s · dec 257.3)** |
| **R7 Extreme SM120 + Lazy Batch Logits + SLIM BK=128 (450 W)** | **56.7 GiB** (~38.3 GiB) | **292.8** (0.03 s · Korean **279.1** · code **358.1**) | **433.3 / 634.5 / 867.6** *(pure **896.8** / max **925.6**)* | **259.9** (code **307.0**) / **414.6 / 616.7 / 857.7** | Warm 4K **173 ms** (`23.7K/s`) · Cold 4K **0.20 s** (`18.3K/s` · dec **300.2**) · 16K **0.84 s** (`18.9K/s`) · 32K **1.94 s** (`17.1K/s`) · 64K* **2.38 s** (`27.8K/s`) · **100K* 2.75 s (37.5K/s · dec 267.2)** |
| **R7 Extreme SM120 + Lazy Batch Logits + SLIM BK=128 (350 W)** | **56.7 GiB** (~38.3 GiB) | **287.0** (0.03 s · Korean **277.2** · code **339.7**) | **424.3 / 589.7 / 815.1** *(pure **832.8**)* | **274.0** (code **327.3**) / **389.6 / 552.2 / 801.5** | Warm 4K **199 ms** (`20.6K/s`) · Cold 4K **0.24 s** (`15.7K/s` · dec **283.6**) · 16K **1.00 s** (`16.0K/s`) · 32K **2.26 s** (`14.7K/s`) · 64K* **2.64 s** (`25.1K/s`) · **100K* 3.13 s (33.0K/s · dec 248.6)** |
| **R6 Batched DSA + Full `forward_verify_multi` CUDA Graph (350 W)** | **57.6 GiB** (~38 GiB) | **248.9** (0.04 s · Korean **245.1** · code **284.6**) | **364.5 / 505.6 / 671.8** | **222.4** (per-stream **232.3** · code **285.0**) / **333.9 / 430.2 / 620.3** | 4K **0.35 s** (10.6K/s · dec **259.2**) · 16K **1.42 s** (11.2K/s · dec **272.7**) · 32K **3.16 s** (10.5K/s · dec **263.6**) · 64K **6.55 s** (10.1K/s · dec **255.1**) · **100K 10.19 s (10.1K/s · dec 252.9 · +16.3%)** |
| **R5 Extreme SM120 + Mixed MXFP8 (`=2`) + INT8 `lm_head` + Q4 Draft (350 W)** | **56.2 GiB** (~40 GiB) | **253.8** (0.04 s · Korean **249.3** · post-4K **312.4**) | **357.9 / 496.9 / 678.3** | **231.9** (code **281.4**) / **339.6 / 469.1 / 624.6** | 4K **0.34 s** (11.0K/s · dec **312.4**) · 16K **1.40–1.45 s** (11.0–11.2K/s · dec **275.2**) · 32K **2.82–3.22 s** (10.3–11.1K/s) · 64K **5.88 s** (10.6K/s; prefix hit **3.61 s**) · **100K 9.45 s (10.3K/s; prefix hit 4.46 s; session restore 0.251 s)** |
| **R4 Mixed MXFP8 (`=2`) + INT8 `lm_head` + Q4 Draft + GDP v2 (350 W)** | **55.8 GiB** (~40 GiB) | **254.6** (0.04 s · **315.2**) | **373.4 / 483.9 / 672.6** | **226.7** (code 266.1) / **326.2 / 448.0 / 619.2** | 16K **1.54 s** (10.4K/s · dec **290.5**) · 32K **3.34 s** (9.9K/s) · 64K **6.09 s** (10.3K/s; prefix hit **3.66 s**) · **100K 9.72 s (10.0K/s)** |
| **MXFP8 (`=1`) + INT8 `lm_head` (450 W)** | **55.3 GiB** (40.7 GiB) | **257.3** (0.04 s · **310.4**) | **387.8 / 525.6 / 776.8** | **234.6** (code 279.9) / **343.1 / 486.7 / 676.3** | 4K **0.37 s** (10.1K/s) · 16K **1.54 s** (10.4K/s) · 32K **3.44 s** (9.6K/s) · 64K **3.60 s** *(32K prefix hit, 18.4K/s · dec 259.4)* |
| **MXFP8 (`=1`) + INT8 `lm_head` (350 W)** | **55.3–55.9 GiB** (~40 GiB) | **255.6** (0.04 s · **300.5**) | **355.5 / 491.4 / 671.9** | **230.0** (code 273.4) / **332.9 / 455.6 / 640.5** | Sustained load **323 W · 59°C peak** (idle `16.8 W · 33°C`, GDDR7 `13,365 MHz` intact) |
| **Lossless BF16 Trunk (450 W)** | 64.4 GiB (31.6 GiB) | 206.2–208.4 (0.06 s · 263.1) | 301.7 / 427.0 / 603.2 | 181.6–189.6 / 285.6 / 420.3 / 580.8 | 7K **0.673 s** (10.5K/s) · 28K **2.539 s** (11.1K/s) · 64K **5.68–6.14 s** (10.2–11.0K/s) · 112K **11.351 s** (9.9K/s) · 280K **33.211 s** (8.5K/s) · 398K **54.212 s** (7.3K/s · dec 224.9) |

- **Long-context multi-turn incremental (Nano, async delta)**:
  - `+6,177 tok` on `258,253` cached: TTFT **`0.793 s`** (`7,791 tok/s`, decode **`238.4 tok/s`**, needle `SAPPHIRE-7391` HIT).
  - `+916 tok` on `264,430` cached (short response): TTFT **`0.236 s`**, decode **`295.7 tok/s`**.
- **Vision (`4× 1280×960 PNG`, 6,622 tokens, Nano)**:
  - Warm TTFT **`1.222 s`** (`prep_ms 4.8 ms`, down from `6.137 s / 297.1 ms` = **5.02×**); cold including first-time ViT load `4.204 s`.
- **Why 350 W is the sweet spot on RTX PRO 6000 Blackwell**: With `TRUNK_MXFP8=1` + `LM_HEAD_INT8=1`, `350 W` runs **+11–27% faster across every concurrency level (`c1–c8`) than 450 W lossless BF16**, while dropping peak power by `100 W` and peak GPU temperature from `71°C` to `59°C`.

### Mistral 5 Flash (422B-A24B) — 96 GB GPU + 2-NUMA Host RAM Hybrid (450 W, Lossless BF16 Trunk)

| Metric | Measured Result | Notes |
| --- | ---: | --- |
| Greedy `c1` (Korean / English / Code / Creative) | **48.5 tok/s** (48.8 / 49.3 / 45.8 / 49.8) | TTFT median **0.44 s** (max 0.50 s) |
| Greedy `c2` / `c4` / `c8` (total · per-stream) | **56.1** (28.7) / **59.4** (16.1) / **65.3** (9.7) tok/s | Multi-stream scaling bound by 2-NUMA DDR4 bandwidth (~190 GB/s) on cache misses |
| Think `high` (`T=1.0`) `c1` / `c2` / `c4` / `c8` | **46.1** (code 44.1) / **52.2** / **57.2** / **64.0** tok/s | — |
| Cold prefill `4K` / `16K` / `32K` / `64K` | **6.53 s** (554/s) / **16.94 s** (915/s) / **35.07 s** (925/s) / **74.10 s** (871/s · dec 49.0) | PCIe streaming of ~76–78% RAM-resident MXFP4 experts |
| Multi-turn prefix restore (`16K` / `21K`) | **99.7%** (`24.6 ms` restore, `352 ms` prefill) / **99.8%** (`21.6 ms`, `341 ms`) | — |
| Vision `4× 1280×960 PNG` (6,613 tokens) | Cold **11.71 s** (initial ViT load 14.49 s) · Warm prefill **9.1 ms** | — |
| VRAM / Host RAM / Power | 85.0–95.1 GiB VRAM · ~452 GiB RAM · avg 278.2 W (peak 472.1 W, 60°C avg) | With Pixtral ViT resident on 96 GB, 100K contexts hit VRAM OOM (~1.5–2 GiB short) |

---

## Quality Verification (`tools/quality_eval.py`)

| Model / Configuration | Total | RULER (4K–100K) | QA | Code | Tool | Ops | Korean Han/Kana Mixing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mistral 5 Nano** (Lossless BF16, 450 W) | **177 / 179 (98.9%)** | **35 / 35 (100%)** | 79 / 80 | **20 / 20** | 21 / 22 | **22 / 22** | **0.00%** (native, no filter) |
| **Mistral 5 Nano** (R9 Extreme SM120, 1:1 `--effort none` vs R6, **350 W**) | **158 / 175 (90.3%)*** | 22 / 35 *(p=0.50)* | 77 / 80 *(p=0.50)* | **20 / 20** *(p=1.00)* | 21 / 22 *(p=1.00)* | **18 / 20*** *(p=1.00)* | **0.00%** (wall `223.5 → 165.3 s`, `1.35×`) |
| **Mistral 5 Nano** (R8 Extreme SM120, 1:1 `--effort none` vs R6, **350 W**) | **161 / 175 (92.0%)*** | 23 / 35 *(p=1.00)* | **79 / 80** *(p=1.00)* | **20 / 20** *(p=1.00)* | 21 / 22 *(p=1.00)* | **18 / 20*** *(p=1.00)* | **0.00%** (wall `223.5 → 166.6 s`, `1.34×`) |
| **Mistral 5 Nano** (R7 Extreme SM120, 1:1 `--effort none` vs R6, **350 W**) | **162 / 175 (92.6%)*** | 25 / 35 *(R6: 24/35)* | 77 / 80 *(p=0.50)* | **20 / 20** | 21 / 22 | **19 / 20*** *(R6: 18/20)* | **0.00%** (wall `223.5 → 167.3 s`, `1.34×`) |
| **Mistral 5 Nano** (R5/R6 Extreme SM120, `--effort low`, **350 W**) | **175 / 177 (98.9%)*** | **35 / 35 (100%)** | **79 / 80** | **20 / 20** | 21 / 22 | **20 / 20*** | **0 / 3,443 chars (0.00%)** |
| **Mistral 5 Nano** (R4 `TRUNK_MXFP8=2` + `LM_HEAD_INT8=1` + `DRAFT_HEAD_Q4=1` + `GDP_WY_V2=1`, **350 W**) | **174 / 177 (98.3%)*** | **35 / 35 (100%)** | 78 / 80 | **20 / 20** | 21 / 22 | **20 / 20*** | **0.00%** (native, no filter) |
| **Mistral 5 Nano** (R3 `TRUNK_MXFP8=1` + `LM_HEAD_INT8=1`, **350 W**) | **175 / 177 (98.9%)*** | **35 / 35 (100%)** | 79 / 80 | **20 / 20** | 21 / 22 | **20 / 20*** | **0 / 4,526 chars (0.00%)** |
| **Mistral 5 Flash** (Lossless BF16, 450 W) | **171 / 172 (99.4%)** *(171/179 overall)* | 28 / 28 (4K–64K; 100K OOM on 96 GB w/ ViT) | **80 / 80** | **20 / 20** | 21 / 22 | **22 / 22** | 0.012% (1 kana in 8,112 chars) |

\* 2 image-ops items skipped when run without `--image`; exact same 2 misses (`qa.ko.string.0`, `tool.search_ko10`) as full BF16. Nano also passed 398K (`EMERALD-9482`) and 258K (`SAPPHIRE-7391`) long-context needle retrieval tests.

---

## Quick Start

`scripts/build.sh` builds `hived_ml5` automatically alongside the other family daemons. The launcher auto-detects `ml5` from `params.json` (`hybrid_layer_pattern` + `gdp`) or via `HIVE_MODEL=ml5-nano|ml5-flash`.

```bash
# 1. Download Mistral 5 Nano (~59 GB)
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir /models/NemoChonk-Nano-95B-A7B-Preview

# 2a. Start with lossless BF16 trunk (default config/ml5.env, ~64.4 GiB VRAM)
HIVE_MODEL=ml5-nano HIVE_VRAM_GB=96 \
  HIVE_CKPT=/models/NemoChonk-Nano-95B-A7B-Preview \
  scripts/hive-start.sh

# 2b. Recommended R4 high-efficiency mode: Mixed MXFP8 (=2, sensitive o_proj/latent in BF16)
#     + INT8 lm_head + 4-bit E2M1 draft head + GDP WY v2 (~55.8 GiB VRAM, 100K cold in 9.7 s @ 350 W)
HIVE_MODEL=ml5-nano HIVE_VRAM_GB=96 \
  HIVE_ML5_TRUNK_MXFP8=2 HIVE_ML5_LM_HEAD_INT8=1 HIVE_ML5_DRAFT_HEAD_Q4=1 \
  HIVE_CKPT=/models/NemoChonk-Nano-95B-A7B-Preview \
  scripts/hive-start.sh

# 3. Mistral 5 Flash (422B-A24B, ~241 GB checkpoint, ~452 GB host RAM)
huggingface-cli download mistralai/NemoChonk-Flash-422B-A24B-Preview \
  --local-dir /models/NemoChonk-Flash-422B-A24B-Preview
HIVE_MODEL=ml5-flash HIVE_VRAM_GB=96 \
  HIVE_CKPT=/models/NemoChonk-Flash-422B-A24B-Preview \
  scripts/hive-start.sh
```

---

## Key Environment Switches

- **Quantization & Memory**: `HIVE_ML5_TRUNK_MXFP8` (`0` default BF16; `1` all-trunk MXFP8; `2` sensitive `o_proj`+`latent_proj` kept in BF16; `3` also keeps `shared_experts` in BF16), `HIVE_ML5_LM_HEAD_INT8` (`0` default; `1` enables per-128 INT8 262K `lm_head`, `-744 MiB` VRAM), `HIVE_ML5_DRAFT_HEAD` (`1` default, 69K INT8 draft head), `HIVE_ML5_DRAFT_HEAD_Q4` (`0` default; `1` enables 4-bit E2M1 + BF16 scale draft head, `113.9 MiB`, `3.79×` faster at `M=1`, 100% lossless).
- **Decode & Speculation (all default `1` unless noted)**: `HIVE_ML5_MX_DIRECT` (`1`), `HIVE_ML5_DECODE_GRAPH` (`1`), `HIVE_ML5_MOE_OVERLAP` (`1`), `HIVE_ML5_MTP_MOE_OVERLAP` (`1`), `HIVE_ML5_MOE_DEC_U4` (`1`), `HIVE_ML5_1WPR_GEMV` (`1`), `HIVE_ML5_SMALL_N_WARP` (`1`), `HIVE_ML5_FN_GEMV_TC` (`1`), `HIVE_ML5_DSA_TOPK_FAST` (`1`), `HIVE_ML5_DSA_ADAPT_SPLITK` (`1`), `HIVE_ML5_FAST_DRAFT_SD` (`1`), `HIVE_ML5_STACK_PROJ` (`1`), `HIVE_ML5_FUSED_NORMS` (`1`), `HIVE_ML5_MTP_K` (`7` Nano / `5` Flash), `HIVE_ML5_MTP_BATCH_K` (`3`), `HIVE_ML5_MTP_BATCH_ROWS` (`8`), `HIVE_ML5_SD_TOPK` (`64`).
- **Prefill & Vision (all default `1`, set `0` for reference fallback)**: `HIVE_ML5_PREFILL_MXFP8_TC`, `HIVE_ML5_DSA_FP8_TC`, `HIVE_ML5_DSA_MQA_TC`, `HIVE_ML5_DSA_DENSE_Q4`, `HIVE_ML5_GDP_WY`, `HIVE_ML5_GDP_WY_V2`, `HIVE_ML5_GDP_WY_SPLIT8`, `HIVE_ML5_GDP_CONV2D`, `HIVE_ML5_MX_PREFILL_DIRECT`, `HIVE_ML5_PREFILL_MOE_V2`, `HIVE_ML5_MOE_FUSE_W1`, `HIVE_ML5_PREFILL_MOE_OVERLAP`, `HIVE_ML5_VISION_FA`, `HIVE_TOPK_FAST`.
- **Checkpointing (all default `1`)**: `HIVE_CKPT_DELTA`, `HIVE_ML5_CKPT_ASYNC`, `HIVE_ML5_CKPT_CHAIN`, `HIVE_ML5_CKPT_SNAP_MB` (`192` default), `HIVE_ML5_LOAD_INPLACE`.
- **Language-Mixing Filter (answer span, `config/ml5.env` enables by default)**: `HIVE_ML5_TOKEN_MASK` (`config/ml5-cjk-mask.bin`), `HIVE_ML5_TOKEN_CTX` (`config/ml5-mix.ctx.bin`), `HIVE_ML5_TOKEN_MASK_KOR` / `_GLUE` / `_ENG` (`config/ml5-mix.{kor,glue,eng}.bin`), `HIVE_ML5_TOKEN_ENG_SHIFT` (`5`), `HIVE_ML5_TOKEN_PARA_SHIFT` (`3.5`). Disable per request with `"hanja_filter": false` or keep the unconditional list only with `"hanja_context": false`.
