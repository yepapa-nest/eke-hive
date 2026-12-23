# Muse Glimmer 1.5 (`hived_glimmer`)

`hived_glimmer` is Eke Hive's native SM120 (`sm_120a`) inference engine for **Meta Muse Glimmer 1.5** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`): a **30B multimodal Dense NVFP4** model with a **2-block DFlash-2 speculative drafter**, a **50-layer ViT-G/14 vision encoder**, and **1,048,576 (1M) dynamic paged KV** at just **`13 KB/token`**.

On a single **RTX PRO 6000 Blackwell (96 GB)**, the entire model, DFlash-2 drafter, and ViT-G/14 fit in **`23.39-23.57 GiB` VRAM** (or **`~37.1 GiB`** with the auto-enabled persistent MXFP8 `qkvg+o+lm_head` + DFlash-2 weight caches and `max_batch=64`, leaving `>60.8 GiB` free for 1M KV) and **`0.86-1.92 GiB` host RAM** (`~19-22 s` cold start, standalone or co-resident on a single 96 GB GPU).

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

## Key SM120 Lossless Optimizations (R1 -> R9)

All optimizations below are verified lossless (`quality_eval` 177Q `--effort low`: `RULER 35/35`, `Code 20/20`, `Tool 22/22`, `Ops 20/20` = `100.0%`, `QA 0/80` differing outputs vs baseline, `pass->fail = 0`, all 5 suites `McNemar p = 1.0000`, `226.4 s` @ 450 W, plus unit tests in `test_glimmer_cpu`, `test_mtp_gate_cpu`, `test_tool_mask_cpu`, `test_host_cpu`, and `test_options_cpu`) and verified with `cuobjdump -res-usage` at **`STACK:0 LOCAL:0`** (zero register spills across all Glimmer kernels):

- **R9 Session/Memory Lifecycle Hardening, Sub-1K Shared-Prefix D2D & Sliced DFlash-2 Ring, Multi-Channel Language-Mixing Guard, Cost-Aware `T>0` Tree Pruning & Optional Hybrid Global-FP8 KV**:
  - **Container Timezone Parity (`scripts/hive-start.sh`) & Superseded-Head Orphan Auto-Drop (`server/hive_server.py`, `HIVE_DROP_SUPERSEDED_HEAD=1`)**: forwards host `TZ` and `/etc/localtime` into the container so `strftime_now('%Y-%m-%d')` templates match local calendar day rollovers (eliminating UTC-offset `common with live 40 -> via reset` full re-prefills), and automatically drops superseded head sessions from VRAM, RAM, and SSD whenever a conversation's system prompt changes (preventing multi-session VRAM accumulation across long-lived rooms).
  - **Light-First Idle KV Reclaim & Exact Per-Session `op:"where"` VRAM Accounting (`hived.cpp`, `glimmer_runtime.cpp`, `glimmer_engine.cpp`)**: calls `Runtime::reclaim_light_vram()` (`reclaim_excess_swa()` -> `evict_one_vram_prefix()`) inside `reclaim_stale_idle_kv` before evicting active conversations to host RAM, and decouples `RtHasSeqVramBytes` from `RtHasVramResize` so `/v1/hive/cache` (`op:"where"`) reports exact live per-session VRAM bytes (paged global + SWA + DFlash-2 ring).
  - **Sub-1K Shared-Prefix VRAM D2D Cache (`>= 128` tokens) & Sliced DFlash-2 Ring Checkpoints (`glimmer_engine.cpp`, `glimmer_runtime.cpp`)**: slices DFlash-2 ring saves/restores to `min(capacity, df2.length)` rows when unwrapped (`80 MiB -> ~10-16 MiB` on sub-1K system prompts, 100% backward-compatible with existing snapshots) and lowers the VRAM prefix D2D floor from `1024` to `128` tokens (`1.5 GiB` free-VRAM margin), cutting 877-token shared-prefix restore **`14.43 -> 0.23 ms` (`62.7x`)** and warm prefill **`31.27 -> 16.95 ms` (`1.84x`)**.
  - **List-Block `TemplateCache` (`96`-Message Split Lookback), Multi-Channel `to=commentary` Language-Mixing Filter & CoT-Guided RAG Query Distillation (`hive_server.py`, `token_mask.h`)**: extends `TemplateCache` to `/v1/messages` and OpenAI `[{"type": "text", ...}]` block lists (80-turn + 25-tool warm `template` **`6.8 -> 0.6 ms`, `11.3x`**; `hints` **`4.0 -> 0.7 ms`, `5.7x`**; total `prep_ms` **`12.6 -> 2.8 ms`, `4.5x`**); activates the 5-list language-mixing filter on user-visible `" to=commentary<|message|>"` preambles while exiting immediately on `"<atem:function_calls>"`; and distills multi-line instruction prompts plus CoT uncertainty-window entities for sharp dense-rerank retrieval.
  - **Opt-In Hybrid SWA-BF16 + Global-FP8 Per-32 E4M3 KV (`HIVE_GLIMMER_KV_FP8=0|1`, `STACK:0 LOCAL:0`) & Experimental `T>0` Tree Tile Pruning (`HIVE_GLIMMER_TREE_PRUNE=0`)**: optional `HIVE_GLIMMER_KV_FP8=1` quantizes the 13 global-attention layers to per-32-channel E4M3 FP8 (`144 B/head` vs `256 B`, **`-43.75%` global KV VRAM**, `7.31 KB/tok`, `246K` 4/4 passkey verified, `+9.4%` `123K` greedy decode with `-7.3%` prefill trade-off; kept `0` by default on 96 GB GPUs for lossless BF16 parity and existing session-store compatibility). `HIVE_GLIMMER_TREE_PRUNE` (default `0` = off) provides an opt-in marginal-gain threshold for `T>0` `B=32 -> 16` tile-cliff pruning.

- **R8 High-Concurrency (`max_batch=64`) 1-Pass Batched DFlash-2, Shared MXFP8 `lm_head`, 1-CTA Top-16 & Batched Speculation Gate**:
  - **64-Seat Concurrency & 1,024-Row Batched Verify (`HIVE_MAX_BATCH` up to `64`, `mtpg::kMaxRows=1024`)**: expands `GlimmerDFlash2` (`kMaxBatch=64`, `kMaxDraftRows=1024`) and `GlimmerRuntime` from `8` to `64` concurrent sequences, unlocks `batch_draft_k` to full `k_max=15` across all concurrencies, caps `logits_d` to `256` rows (`256 MiB` fixed VRAM) with zero-bubble multi-chunk verify (`compute_logits_slice` + `cands_slice(..., sync_now)` single end-of-loop sync), and caps `row_graphs` capture to `tot_rows <= 64` to eliminate cold graph-capture stalls on variable high-batch shapes.
  - **Shared Persistent MXFP8 `lm_head` & DFlash-2 MXFP8 Weight Cache (`HIVE_GLIMMER_LMHEAD_MXFP8=1`, `HIVE_GLIMMER_PREFILL_MXFP8_CACHE`)**: replaces the multi-pass `M > 64` `nvfp4_w4a16_gemv` `lm_head` loop (previously re-reading the `756 MiB` matrix up to `16x = 12.1 GB` at `c=64`) with a single `cuBLASLt` MXFP8 FP32-output GEMM shared between target verification and DFlash-2 drafting, alongside a persistent `2.58 GiB` MXFP8 cache for DFlash-2's 5 layers + `fc` + `ctx_kv_all` when solo VRAM headroom `>= 24 GiB`.
  - **1-CTA Exact Top-16 (`df_topk16_single_row_k`, `REG:35 STACK:0`), Shared-RoPE `qk_norm_rope_kv_write_k` (`REG:26 STACK:0`) & Online-Softmax Rescale Skip**: replaces 2-stage DFlash-2 Top-16 with a 1-CTA/row 256-thread register-sorted pass for `M >= 48`; shares the 64 `(cos, sin)` pairs across all 4 warps/CTA in `qk_norm_rope_kv_write_k` (`4x` fewer `__sincosf` calls while keeping 288 CTAs at `B=32`); adds bit-exact `x > m` rescale skip in GQA-4/GQA-16 verify kernels; and fixes the `align_gqa16_tc_splits` bypass (`force_splits > 0`) plus `split_cap_entries / total_rows` protection while preserving 8-split SM occupancy for `<= 32K` tree verification.
  - **Calibrated Batched Speculation Gate (`mtpg::Gate::draft_batched`, `batch_prior_slope=0.008`, `default_mtp_prior`)**: calibrates `gate_b` for full-VRAM dense 1-pass verification and DFlash-2 log-odds probabilities, and fixes `can_profit_batch()` to use total 1-pass batched draft time (`draft_batched=true`) instead of multiplying per-sequence tail timings by `S` (preventing false MTP shutdown at `c=32/64`: `structured c=32` `plain_steps` `194.1 -> 4.2`, aggregate `1,636 -> 3,031 tok/s` at `max_tokens=256` and **`4,291 tok/s`** at `c=64` steady-state).
  - **Measured R8 High-Concurrency Scaling (RTX PRO 6000 96 GB @ 450 W, isolated, `max_batch=8` baseline vs `max_batch=64` R8)**:
    - `max_tokens=256` (`c=64`): Structured **`1,360 -> 3,384 tok/s` (`2.49x`, TTFT p50 `5.33 -> 1.52 s`)**, Code **`1,309 -> 3,374 tok/s` (`2.58x`, TTFT `5.61 -> 1.49 s`)**, Prose **`949 -> 2,316 tok/s` (`2.44x`, TTFT `7.61 -> 1.47 s`)**, Korean Think High `T=1.0` **`883 -> 2,197 tok/s` (`2.49x`, TTFT `8.18 -> 1.53 s`)**.
    - Steady-state `max_tokens=512` (`c=64`): Structured **`4,291.2 tok/s` (`3.16x`)**, Code **`4,209.6 tok/s` (`3.22x`)**, Prose **`2,511.1 tok/s` (`2.65x`)**, Korean Think High `T=1.0` **`2,416.6 tok/s` (`2.74x`)**.
    - Mid-concurrency `c=8` (`max_tokens=256`): Structured **`1,273 -> 1,754 tok/s` (`+37.8%`)**, Code **`1,305 -> 1,965 tok/s` (`+50.6%`)**, Prose **`903 -> 975 tok/s` (`+8.0%`)**; single-stream `c=1`: Structured **`692.5 -> 717.2 tok/s` (`+3.6%`)**, Code **`401.1 -> 468.0 tok/s` (`+16.7%`)**, 4K/32K decode **`+12.4% / +14.0%`**.

0. **R7 Zero-Copy Live Rewind, GPU Shared-Prefix D2D Cache, Double-Buffered/Split-K Prefill, Long-Context GQA-16 Tree Verify & MXFP8 Prefill Cache**:
   - **Zero-Copy Live VRAM Rewind (`Runtime::rewind`, `RtHasRewind = true`)**: preserves turn-generation SWA pages until the next turn's `prefill()`, expands DFlash-2 ring headroom to `kRingExtra = 2048` (`capacity = 4096`) with `valid_lo` safe fallback for arbitrarily long answers, drops useless first-turn generation-suffix hints (`<= 16` tokens before end), and adds a `512`-token floor to `archived_rw` — cutting real multi-turn follow-up TTFT **`3.41x`** (`224.2 -> 65.7 ms`, 1 chunk) and eliminating 94.6% small-incremental chunk splitting.
   - **GPU-Resident LRU Shared-Prefix Cache (`HIVE_GLIMMER_VRAM_PREFIX_CACHE_MB=2048`) & No-Stall Slab Reuse**: restores hot shared prefixes (`>= 1024` tokens) via coalesced `cudaMemcpyDeviceToDevice` in **`~3 ms`** (vs `24-94 ms` host H2D), automatically evicted first inside `kv_reclaim`, cutting shared-prefix TTFT **`3.49x`** (`183.7 -> 52.7 ms`).
   - **2-Stage Double-Buffered `96 KiB` Prefill, Split-K Incremental Prefill & SM-Wave-Aligned Long-Context (`>32K`) GQA-16 Tree Verify (`glimmer_attn.cu`, all `STACK:0 LOCAL:0`)**: cuts prefill barriers in half with `sK[2]+sV[2]` prefetch overlap and bit-exact `x > m_prev` rescale skip; launches `attn_prefill_tc_k<true>` Split-K when `n_seqs * max_mt * Hkv < 188` to saturate 188 SMs on `17..1024`-token incremental prefills (`100K` `+574 tok` **`414 -> 138 ms`**, `257K` `+599 tok` **`759 -> 276 ms`**); switches `attn_verify_tree_paged_bf16` to 16-head/CTA `attn_verify_tree_tc_splitk_k` for `>32K` contexts (`4x` less HBM KV reads) with **`align_gqa16_tc_splits` exact SM-wave alignment** (`47` splits = `188` CTAs = `1.00` wave for `32K..64K`, `94` splits = `376` CTAs = `2.00` waves for `>64K`, eliminating the `64/128`-split tail-wave stall at `1` CTA/SM `96 KiB` SMEM; `46K` decode **`185.8 -> 225.1 tok/s`**).
   - **Pre-Swizzled MXFP8 `qkvg`/`o` Weight Cache (`HIVE_GLIMMER_PREFILL_MXFP8_CACHE`, auto ON when >= 24 GiB free)** & **Clamped SWA `save_plan` + `2.5 GiB` 8-Thread Async Checkpoint**: eliminates per-chunk `qkvg`/`o` dequant launches, trims `144 MiB` of unused SWA from snapshots, and accelerates large eviction copies `8x` (`Greedy c8` **`876.2 tok/s @ 450 W`**, **`745.9 tok/s @ 350 W`**).
   - **Native 5-List Answer-Channel Language-Mixing Filter with 32-Node Tree State Propagation (`token_mask.h`, `glimmer_kernels.cu`, `glimmer_runtime.cpp`, `hived.cpp`, `config/glimmer-*`) & `T>0` Dead Spine Tail Pruning (`tree_spec.h`)**: applies soft logit shifts across 5 lists (`9,234` unconditional + `5,522` Korean-context ideographs + `36,325` other-script + `45,174` Hangul-glued Latin + `50,848` post-Hangul English words, built via `tools/build_cjk_mask.py --family glimmer --context config/glimmer-mix`) strictly inside the user-answer channel `" to=user<|message|>"` .. `"<|eom|>"` (`0` kernel launches inside `to=self` reasoning). `hived.cpp` propagates `tmask::State` topologically (`parent[i] < i`) across all 32 draft-tree nodes so **32-node GPU tree verification remains active at full throughput** (`mask_logits_k`: `REG:16 STACK:0 LOCAL:0`). Paired with `HIVE_GLIMMER_TREE_SPINE_MINP=0.02` (`min_spine_depth=4`, pruning unreachable `<2%` cumulative-probability spine tails under `T>0` sampling and reallocating budget to shallow branches) and `TemplateCache` (`muse_glimmer`, 2-message & 96-message lookback) + 24-chunk parallel `TokenCache`, controlled `T=1.0` Korean prose sustains **`125.5 -> 127.6 tok/s` (`+1.7%`)** and **`137.7 -> 139.0 tok/s` (`+0.9%`)** with `0` simplified-Chinese / Hanja leaks while preserving code blocks, JSON keys, and quoted foreign passages.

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

## Measured Benchmarks (Single RTX PRO 6000 Blackwell 96 GB, 350 W & 450 W — R7 vs R6 Same-Watt)

Measured with `tools/bench_chat.py` (12-16 mixed chat prompts, up to 600 tokens, `max_batch=8`, `--max-sessions 16`) on RTX PRO 6000 Blackwell (96 GB), exclusive GPU:

| Metric | R6 (350 W) | R7 (350 W) | 350 W R7 vs R6 | R6 (450 W) | R7 (450 W) | 450 W R7 vs R6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy `c1` (total · per-stream) | `172.6` (`174.9`) | **`172.7`** (`174.9`) | `+0.1%` | `198.4` (`201.3`) | **`198.1`** (`200.7`) | `-0.2%` |
| Greedy `c2` (total · per-stream) | `249.3` (`135.8`) | **`257.4`** (`139.2`) | **+3.2%** | `295.8` (`150.8`) | `285.5` (`142.4`) | `-3.5%` |
| Greedy `c4` (total · per-stream) | `431.8` (`127.8`) | **`451.2`** (`127.9`) | **+4.5%** | `507.6` (`147.8`) | **`509.6`** (`147.2`) | **+0.4%** |
| Greedy `c8` (total · per-stream) | `726.7` (`106.6`) | **`745.9`** (`109.9`) | **+2.6%** | `842.5` (`119.0`) | **`876.2`** (`127.1`) | **+4.0%** |
| Think `high` (`T=1.0`) `c1` (code) | `173.3` (`257.8`) | `161.2` (`265.0`) | `+2.8%` code | `192.1` (`285.4`) | **`193.1`** (`319.1`) | **+0.5% (+11.8% code)** |
| Think `high` (`T=1.0`) `c4` / `c8` | `428.6` / `734.8` | **`440.3`** / `698.6` | **+2.7% c4** | `516.1` / `845.7` | `501.0` / `805.1` | `TTFT 0.04/0.07 s` |
| Short `2.5K` / `4.8K` / `9.3K` TTFT | `344.8 / 563.1 / 1,047.9 ms` | **`238.2 / 456.9 / 892.1 ms`** | **-30.9% / -18.9% / -14.9%** | `303.6 / 468.9 / 847.9 ms` | **`198.7 / 355.9 / 692.0 ms`** | **-34.6% / -24.1% / -18.4%** |
| Warm `4K` (`4,849 tok`) TTFT | `563.5 ms` (`8.6K/s`) | **`460.4 ms`** (`10.5K/s`) | **-18.3%** | `470.0 ms` (`10.3K/s`) | **`363.8 ms`** (`13.3K/s`) | **-22.6%** |
| Vision `896x896` (`1,196 tok`) TTFT | `288.0 ms` | **`226.6 ms`** | **-21.3%** | `239.1 ms` | **`177.0 ms`** | **-26.0%** |
| Cold `4K` / `16K` / `32K` TTFT | `0.49 / 1.83 / 3.78 s` | **`0.36 / 1.56 / 3.45 s`** | **-26.5% / -14.8% / -8.7%** | `0.41 / 1.53 / 3.13 s` | **`0.29 / 1.27 / 2.81 s`** | **-29.3% / -17.0% / -10.2%** |
| Cold `64K` / `100K` TTFT (100% cold) | — | **`8.04 / 14.00 s`** (`8.3/7.3K/s`) | — | `11.43 s` (102K) | **`6.59 / 11.50 s`** (`10.1/8.9K/s`) | **+8.2% cold 102K** |
| Real-world Shared-Prefix (`13.5K + 235`) | — | — | — | `183.7 ms` | **`52.7 ms`** (`3 ms` D2D) | **-71.3% (3.49x)** |
| Real-world Multi-Turn (`15-17K + 374`) | — | — | — | `224.2 ms` | **`65.7 ms`** (live rewind) | **-70.7% (3.41x)** |
| Real-world `100K` / `257K` Inc (`+580`) | — | — | — | `414.0 / 759.3 ms` | **`138.1 / 276.5 ms`** | **-66.6% / -63.6% (3.0x)** |
| Quality `177Q` (`--effort low`, 350 W) | `176 / 177` (`295.2 s`) | **`177 / 177 (100.0%)`** (`269.4 s`) | **McNemar `p=1.0000`, -8.7% wall** | — | Tool TTFT `142 -> 48 ms` | **-66.2% (2.96x)** |

---

## Quality Verification (`tools/quality_eval.py`)

Measured with `--effort low --seed 20261001` on 177 automated tasks (`350 W`), 1:1 **R6 vs R7** (`quality_compare.py`):

| Suite | R6 (350 W) | R7 (350 W) | McNemar `p` | Median Latency (R6 -> R7) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Total (`177Q`)** | `176 / 177 (99.4%)` | **`177 / 177 (100.0%)`** | **`1.0000` all** | `295.2 -> 269.4 s` (**-8.7%**) | **`0` pass->fail**, `1` fail->pass (`code.rotate_matrix`) |
| RULER (`4K-100K`, `35Q`) | `35 / 35 (100.0%)` | **`35 / 35 (100.0%)`** | `1.0000` | `3.806 -> 3.383 s` (**-11.1%**) | **`0/35` differing outputs**, TTFT `3.687 -> 3.247 s` (**-11.9%**) |
| QA (`80Q`, KO/EN) | `80 / 80 (100.0%)` | **`80 / 80 (100.0%)`** | `1.0000` | `0.316 -> 0.341 s` | **`100%` pass**, TTFT `0.054 -> 0.053 s` |
| Code (`20Q`, Python) | `19 / 20 (95.0%)` | **`20 / 20 (100.0%)`** | `1.0000` | `0.397 -> 0.321 s` (**-19.1%**) | **`100%` pass (`+1` vs R6)** |
| Tool calling (`22Q`) | `22 / 22 (100.0%)` | **`22 / 22 (100.0%)`** | `1.0000` | `0.302 -> 0.237 s` (**-21.5%**) | **TTFT `142 -> 48 ms` (`-66.2%`, `2.96x`)** |
| Ops (`20Q`, conc8/multi-turn) | `20 / 20 (100.0%)` | **`20 / 20 (100.0%)`** | `1.0000` | `0.920 -> 0.772 s` (**-16.1%**) | **TTFT `251 -> 185 ms` (`-26.3%`)**, `0.00%` language mixing |
| Vision (`896x896` 3-case, 450 W) | `3 / 3` accurate | **`3 / 3` accurate** | — | **`0.232-0.745 s`** (`quad 0.258 s`) | `solid_red`, `quad_4color`, `vsplit_bw` 100% PASS |

---

## Key Environment Switches

- **SM120 Kernels (all default `1`, set `0` for fallback)**: `HIVE_GLIMMER_FAST_W4A16`, `HIVE_GLIMMER_FAST_W4A4`, `HIVE_GLIMMER_PREFILL_MXFP8`, `HIVE_GLIMMER_PREFILL_MXFP8_CACHE` (`-1` auto ON when free VRAM >= 24 GiB, caches `qkvg+o+lm_head` and DFlash-2 MXFP8 weights), `HIVE_GLIMMER_LMHEAD_MXFP8` (`1`, shared MXFP8 `lm_head` for `M > 64`), `HIVE_GLIMMER_VISION_MXFP8`, `HIVE_GLIMMER_GRAPH`, `HIVE_WARMUP`.
- **DFlash-2 & Tree Speculation**: `HIVE_GLIMMER_DFLASH2_DIR`, `HIVE_GLIMMER_DFLASH2_K` (`15`), `HIVE_GLIMMER_MTP_K` (`0` disables), `HIVE_GLIMMER_MTP_BATCH_K` (`0` uses full `k_max` gated by `mtpg::Gate`), `HIVE_GLIMMER_TREE_SPEC` (`1`), `HIVE_GLIMMER_TREE_BUDGET` (`32`), `HIVE_GLIMMER_TREE_ADAPTIVE` (`0`, experimental), `HIVE_GLIMMER_TREE_TEMP` / `_BRANCH` / `_MINP`, `HIVE_GLIMMER_TREE_SPINE_MINP` (`0.02` under `T>0` sampling; `0` disables spine tail pruning), `HIVE_GLIMMER_TREE_MIN_SPINE` (`4`), `HIVE_GLIMMER_TREE_PRUNE` (`0` = off; opt-in marginal-gain threshold for `T>0` `B=32 -> 16` tile-cliff pruning when `e16 < 2.8`).
- **Answer-Span Language-Mixing Filter**: `HIVE_GLIMMER_TOKEN_MASK` (`config/glimmer-cjk-mask.bin`), `HIVE_GLIMMER_TOKEN_CTX` (`config/glimmer-mix.ctx.bin`), `HIVE_GLIMMER_TOKEN_MASK_KOR` / `_GLUE` / `_ENG` (`config/glimmer-mix.{kor,glue,eng}.bin`), `HIVE_GLIMMER_TOKEN_ENG_SHIFT` (`5`), `HIVE_GLIMMER_TOKEN_PARA_SHIFT` (`3.5`), server defaults `HIVE_HANJA_FILTER_DEFAULT` / `HIVE_HANJA_PENALTY_DEFAULT` (per-request `"hanja_filter": false` / `"hanja_context": false`, active on `" to=user<|message|>"` and `" to=commentary<|message|>"` spans and exited on `"<atem:function_calls>"` and `"<|eom|>"`).
- **Checkpointing & Memory**: `HIVE_GLIMMER_VRAM_PREFIX_CACHE_MB` (`2048` MiB GPU-resident LRU shared-prefix D2D cache for prefixes `>= 128` tokens with sliced DFlash-2 ring saves, evicted inside `kv_reclaim`), `HIVE_GLIMMER_KV_FP8` (`0` = lossless BF16 default at `13 KB/tok`; `1` = opt-in hybrid SWA-BF16 + Global-FP8 per-32 E4M3 KV at `7.31 KB/tok` global, `-43.75%` global KV VRAM), `HIVE_GLIMMER_CKPT_ASYNC` (`1`), `HIVE_GLIMMER_CKPT_BOUNCE_MB` (`2560` on >=512 GiB RAM hosts / `1536` on >=256 GiB / `512` on >=64 GiB / `96` otherwise, 8-thread parallel copy), `HIVE_GLIMMER_LOAD_INPLACE` (`1`), `HIVE_GLIMMER_SWA_KEEP` (`64`, 4,096-token minimum live rewind headroom, clamped on `save_plan`), `HIVE_GLIMMER_SWA_KEEP_MAX` (`0` = off; extended sliding-window rewind pages held when free VRAM >= `HIVE_CACHE_RESERVE_MB + HIVE_GLIMMER_SWA_KEEP_FREE_MB` and reclaimed first on `kv_reclaim` and idle KV sweeps), `HIVE_GLIMMER_SWA_KEEP_FREE_MB` (`6144` MiB), `HIVE_GLIMMER_POOL_KEEP_MB` (`256` MiB warm free-slab pool cap; excess 16-page slabs are returned to CUDA via `cudaFree`), `HIVE_GLIMMER_W4A4_MODE` (`2`), `HIVE_GLIMMER_NOSTALL_MAX_M` (`16`), `HIVE_GLIMMER_W4A16_M32_MODE` (`0`), `HIVE_GLIMMER_W4A16_M64_MODE` (`0`), `HIVE_GLIMMER_MLP_W4A16` (`0`), `HIVE_GLIMMER_CANDS` (`256`).

---

## Reasoning Strength, Native Logprobs, DeepConf & Confidence-Triggered RAG

- **Continuous `reasoning_strength`**: `server/families/glimmer.py` maps standard presets (`low=1`, `medium=32`, `high=256`, `xhigh=512`) and also accepts continuous integer `reasoning_strength` values (`1..1024`) via request body (`reasoning_strength` / `chat_template_kwargs.reasoning_strength`) or the `X-Hive-Effort` HTTP header (on both `/v1/chat/completions` and `/v1/messages`).
- **Native Top-K `logprobs` & DeepConf Token Confidence (`engine/include/hive/conf_state.h`, `hived.cpp`)**: when `logprobs=true`, `top_logprobs > 0`, `deepconf`, or `rag_assist` is requested, the daemon computes per-token log-probabilities and DeepConf token confidence ($C_i = -\frac{1}{k}\sum_{j=1}^{k} \log P_i(j)$) directly from the existing `hive::sampling::Cands` top-K buffer (with full-logits fallback), tracking sliding-window group confidence, `min_group`, and `bottom10_group` across plain decode, 32-node tree verification, and batched decode. When neither logprobs nor confidence is requested, runtime overhead is zero.
- **Parallel Best-of-N DeepConf (`deepconf` request object)**: `/v1/chat/completions` accepts `"deepconf": {"n": 2..8, "mode": "vote"|"verify"|"synthesize", "conf_k": 20, "conf_window": 256, "early_stop_pct": 0.15, "keep_top_pct": 0.5}`. For `n >= 5`, a two-stage warmup calibrates the confidence threshold and enables online early stopping (`conf_stop`) on low-confidence traces; surviving traces are combined via confidence-weighted voting (`vote`) or a Glimmer self-verifier/synthesizer pass (`verify`/`synthesize`).
- **Hybrid Local RAG (`rag_assist` / `X-Hive-Rag` / `HIVE_LOCAL_RAG_DEFAULT`)**: supports both similarity-gated pre-retrieval (`pre`) and streaming-safe thinking-span confidence-triggered retrieval (`conf`) on `/v1/chat/completions` and `/v1/messages`. In `conf` streaming mode, token confidence is tracked in a 64-token sliding window while inside `to=self` reasoning (before any visible `content` or `tool_calls` are emitted); if confidence drops below `conf_threshold` and retrieval returns relevant passages, pass 1 is cancelled cleanly and pass 2 streams the grounded answer with passages placed in Glimmer's SWA-2048 recency window. Automatically skips warmup probes (`max_tokens <= 4`), tool-result continuations, and short replies, and fails open on timeout.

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
