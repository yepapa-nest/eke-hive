# Changelog

## 2026-12-16 — Qwen4 block verification, replayed reasoning on `/v1/messages`, long-output signatures

- **Block verification of sampled drafts (`HIVE_MTP_BLOCK_VERIFY`, default on; `hive/spec_sample.h`, `hived.cpp`):** a sampled draft chain is verified jointly and the longest surviving prefix is kept (Sun et al., arXiv:2403.10444), on the single and batched paths, for sparse sampling rules. Same output distribution (`tests/test_sampler_cpu.cpp` (8), four header mutants). Measured at high effort and temperature 1.0: single request 2.289 → 2.313 tokens per step and 365.7 → 370.6 tok/s, four concurrent 899.1 → 906.3 tok/s, eight concurrent unchanged.
- **Replayed reasoning on the messages endpoint (`HIVE_ANTHROPIC_KEEP_THINKING`, default on; `server/hive_server.py`):** an assistant turn's `thinking` blocks become its `reasoning_content` instead of being dropped, so a template that keeps history reasoning renders the turn as it was generated and the next prompt continues the session's tokens. A 16-task tool loop used 8,415 output tokens against 14,042, read 5,847 prompt tokens again against 8,689 and took 18.7 s against 32.2 s.
- **Copied continuations on sampled requests (`HIVE_SUFFIX_DRAFT_SAMPLED`, opt-in, on in `config/qwen4.env`):** the exact suffix drafter proposes at temperature > 0 as point-mass drafts. A code-edit workload decoded at 670.9 tok/s against 651.0, with 99.1% of 19,420 copied drafts accepted.
- **Request log:** `done.think_tokens` for uncapped thinking requests, `done.tail` (distinct tokens and repeat period of a long output's last tokens), `done.suffix_draft`, and `hist_reasoning` on the server record. The daily report lists think tokens and the tail signature for the longest outputs. Run-time switches `{"op":"set","block_verify":…}` and `{"op":"set","suffix_sampled":…}`.
- See the [measurements and their limits](docs/performance.md#qwen4-block-verification-and-replayed-reasoning-2026-12-16).


## 2026-12-12 — Qwen4 adaptive decoding and image reuse

- Pack sampled draft transfers, parallelize the 32K draft head and avoid redundant batch verification copies.
- Reuse prefill mappings with sufficient VRAM and reuse vision output on an exact patch match.
- Add opt-in draft controls and candidate-only sampler tests. See the [performance results and limitations](docs/performance.md#qwen4-adaptive-decoding-and-image-reuse-2026-12-12).


## 2026-12-10 — Qwen4-35B-A3B: SM120 Kernels, 32K Draft Vocab, FP8 KV, Batched Sampled MTP, VMM Scratch (-2.82 GiB), Shared PLE, Suffix Draft, and Native `response_format` JSON/Schema

- **Batched `T>0` lossless speculative drafting (`qwen_dflash2.{h,cu}`, `qwen_mtp.cpp`, `qwen_runtime.cpp`, `hived.cpp`):** Added `QwenEngine::mtp_draft_batch_sampled` (`mtpbs` CUDA graph) to sample top-16 filtered drafts per sequence in batched decode (`S <= kDraftRows`) and verify with exact lossless `min(1, p/q)` acceptance. Isolated A/B (`4d5fb52` vs `570f8f5`): Thinking `high (T=1.0)` `c1 377.8 → 394.0 (+4.3%)`, **`c4 717.5 → 791.0 (+10.2%)`**, **`c8 1,015.9 → 1,081.1 (+6.4%)`**; standard `tools/bench_chat.py` Thinking `high` `c1 357.2 → 373.1 (+4.5%, per-stream +6.9%)`, 42K decode `316.2 → 362.1 (+14.5%)`.
- **Dynamic CUDA VMM prefill scratch (`HIVE_QWEN_SCRATCH_VMM`, default on; `qwen_engine.{h,cpp}`):** Converted 13 large prefill scratch buffers (`h_`, `hn_`, `hu_`, `proj_`, `q_`, `idx_`, `attn_out_`, `gdn_out_`, `mlp_out_f32_`, `fh_`, `mtp_hn_`, `mtp_h_`, `pf_ws_`) to fixed-VA `GrowBuf` mapped at `kDecRows` (64) during decode (`24 MiB` vs `2,910 MiB` reserved, zero CUDA graph invalidation) and grown/trimmed around prefill. Saves **`2,886 MiB (2.82 GiB)` VRAM**: on a 32 GB cap (`KEEP_BF16=0`), idle VRAM drops `31,428 → 28,700 MiB` and recovers **`10,240/10,240` (100.0%)** resident experts (vs `10,126/10,240` before), cleanly trimming back after 16K prefill.
- **Multi-GPU POSIX shared-memory PLE table (`HIVE_QWEN_PLE_SHARED=1`, opt-in; `ple.cpp`):** Publishes/attaches the read-only 19.1 GiB RAM PLE table (FP8 and NVFP4) via `/dev/shm` + `flock` + `MADV_HUGEPAGE` with automatic private THP fallback if `/dev/shm` lacks space. Measured on real 160M-row checkpoint: Process 1 publishes in `5.7 s` (`READY 36 s`), Process 2 attaches with **`0 s` copy (`READY 26 s`, −19.1 GiB RAM per extra GPU)**.
- **Hybrid exact suffix drafter (`HIVE_SUFFIX_DRAFT`, default on; `hive/suffix_draft.h`, `hived.cpp`):** Zero-dependency CPU suffix matcher (`9.5 µs` miss on 32K history) on greedy decode skips GPU MTP draft launches during verbatim code edits / repetitive spans (code-edit peak `695.1 tok/s`, 100% SHA-256 bit-exact).
- **Native OpenAI `response_format` (`json_object` / `json_schema`) constrained decoding (`hive/json_mask.h`, `hived.cpp`, `server/hive_server.py`):** Zero-external-dependency C++20 RFC 8259 streaming PDA with top-level schema enforcement (`required`, `additionalProperties: false`, per-property types) active only outside `<think>...</think>` blocks. Strict JSON/Schema suite: **`2/6 (33%) → 6/6 (100%)`** pass rate (including Korean and 5,301-char unconstrained thinking).
- **Qwen4-specific 32K draft vocabulary (`config/qwen4-draft-vocab-32k.bin`, `config/qwen4.env`):** Lossless 128 KB vocabulary covering 98.30% held-out multilingual/code/Hangul tokens; A/B vs legacy `q27-64k`: **`c1 340.6 → 373.4 (+9.6%)`**, **`c4 597.4 → 675.5 tok/s (+13.1%)`** (3/3 SHA-256 identical).
- **QSA FP8 KV cache (`HIVE_QWEN_KV_FP8=1`, opt-in; `qsa.cu`, `qwen_engine.{h,cpp}`, `qwen_runtime.cpp`):** E4M3 + per-64 FP32 scales (`544 B/pos`, K/V `−46.9%`) with automatic BF16↔FP8 snapshot format guard. Measured: 81.8K and 130.1K RULER 4-needle **`5/5` (100%)**, 130.1K VRAM **`−2.16 GiB`**, 32 GB cap `97K×4` `0 OOM` + **`+1,139` expert slots (`+2.0 GiB`)**.
- **32 GB / low-RAM reliability (`qwen_engine.cpp`, `ple.cpp`):** Added `kv_reserve()` retry loop (reclaim idle sessions → shrink expert cache on `GrowBuf::ensure` failure) and multi-file `O_DIRECT` shard reading in `PleSsd` (`19.1 GiB → 62 MiB` RAM on 5-file NVFP4 checkpoints).
- **SM120 lossless kernels & server prep (`gdn.cu`, `qsa.cu`, `fn_moe.cu`, `fn_moe_pf.cu`, `hive_server.py`, `token_mask.h`):** Native `cvt.rn.f16x2.e2m1x2` in `gu4_e4m3tc`/`down4_e4m3tc` (`M=5 −48%`), BF16 tensor-core `qsa_score_dec_kernel` (`256K −45%`, `512K −51%`), coalesced `gdn_recur_kernel` (`−4%`), XOR-swizzled `w16v2_gemm_kernel`, `qwen4_moe` `TemplateCache` (`62K` `4.89 → 0.50 ms`, `9.9×`), VRAM-headroom idle KV reclaim (`HIVE_IDLE_KV_RECLAIM_FREE_MB`), and UTF-8 split-Hangul recovery (`kor_u8`). Full E2E: greedy **`c8 1,194.5 tok/s` (+2.9%)**, thinking `high` **`c4 823.3 (+5.8%)`** / **`c8 1,161.5 tok/s`**, `quality_eval` 150q `145/150` (`McNemar p = 1.0000`).


## 2026-12-09 — Qwen4-35B-A3B: Native MTP `T>0` Sampled Drafting, Conditional `K=4→7` Extension, and 2 MB THP PLE

- **In-graph sampled native MTP (`qwen_mtp.cpp`, `qwen_engine.{h,cpp}`, `qwen_runtime.cpp`, `qwen_dflash2.{h,cu}`):** Added `mtp_draft_sampled` running the full `k`-step chain inside a single CUDA graph (`df2::topk16` + `df2::sample_t1_sparse`) with zero per-step host sync and exact `min(1, p/q)` verification.
- **Conditional high-confidence tail extension (`HIVE_QWEN_MTP_K=7`, `HIVE_QWEN_MTP_BATCH_K=4`, `HIVE_MTP_EXTEND_FROM=4`, `HIVE_MTP_EXTEND_CONF=0.90`):** Extends single-sequence drafts beyond `k=4` up to `k=7` only when all prior drafts exceed `0.90` confidence while capping batched decode at `k=4`.
- **2 MB THP host PLE allocation (`HIVE_QWEN_PLE_THP=1`, default on; `ple.cpp`):** Uses `mmap + MADV_HUGEPAGE` for the 19.1 GiB host PLE table, cutting cold startup by ~28 s.
- **Measured (450 W, 100% VRAM):** Thinking `high` `c1 372.8` (per-stream `381.5`) · `c4 825.4` · `c8 1,148.9 tok/s`; 43.4K long-context decode **`302.4 → 445.1 tok/s (+47.2%)`**; structured code/JSON **`635–679 tok/s`**; tool-call median latency **`0.144 → 0.101 s (−29.9%)`**; 150q `quality_eval` 100% bit-exact (`McNemar p = 1.0000`).


## 2026-12-08 — Qwen4-35B-A3B: Lossless Prefill Kernel Suite (+18.6% 16K Cold Prefill)

- **Multi-row QSA prefill (`qsa.cu`):** Generalized `qsa_union_kernel` / `qsa_attn_mr_kernel` to `QH=16` (`16K` QSA attention `200.2 → 84.2 ms`, `−58%`).
- **Hyper-Connections fusion (`fn_gemv.cu`, `qwen_kernels.cu`, `qwen_engine.cpp`):** Fused prefill `w.up + hc_mix_out` (`fn_hc_up_mix_out_pf`, eliminating `41 GB` `hu_` round-trips) and 512-thread single-pass `hc_combine_norm4_2048_kernel`.
- **Async PLE pre-gather & parallel CPU embed (`ple.cpp`, `qwen_engine.cpp`):** Persistent `PlePool` + async PLE gather overlapping layer 0 GPU execution (`ple 15.4 → 5.2 ms`, `embed 11.0 → 6.8 ms`) + sliding-window `gdn_prep_kernel` (`20.7 → 15.3 ms`).
- **Measured E2E HTTP cold prefill (450 W, 100% VRAM):** `4K 0.190 s (+16.5%)`, **`16K 0.742 s (21.3K tok/s, +18.6%)`**, `32K 1.702 s (+13.3%)`, `64K 3.467 s (+9.9%)`, `42K 2.16 s (+14.5%)`.


## 2026-12-06 — Qwen4-35B-A3B NVFP4 + DFlash2, SM120 FP4→E4M3→F16 TC MoE, Batched DFlash2 Graphs, and Sampled Speculative Verification

- **Native Qwen4 DFlash2 drafter (`engine/include/hive/qwen/qwen_dflash2.h`, `engine/src/qwen/qwen_dflash2.{cpp,cu}`, `qwen_mtp.cpp`):** Added 5-layer causal GQA block-diffusion drafter (`HIVE_QWEN_DFLASH2_DIR`, `RadixArk/Qwen4-35B-A3B-Dflash2`) with dynamic grouped depthwise convs, rank-256 top-16 `CandidateSelector`, fused `qkv_split_norm_rope(_batch)`, GQA shared-memory FlashAttention, fused `kv_norm_rope_cache`, deferred `nk`-only `append()` in `rollback_batch`, and CUDA graph capture for both single (`draft_single_graphed`, `1.10 ms`) and batched (`draft_batch_graphed`) steps. Audited 6 target feature capture modes (`hc_mix`, `hc_mean`, `hc_mix_same`, `hc_mlp_mix`, `hc_mixer`, `hc_stream0`), confirming `hc_mix` (`layer[l+1].hc_attn` output) as the exact training tap.
- **SM120 hardware FP4→E4M3→F16 Tensor-Core MoE (`engine/src/qwen/fn_moe.cu`):** Replaced software-emulated FP4 conversion in decode MoE with `gu4_e4m3tc_kernel` and `down4_e4m3tc_kernel` (zero-shuffle 64B `uint4` streaming, hardware `cvt.rn.f16x2.e4m3x2`, fused gate+up single `x` load, `mma.f16`, `REG:71`, `LOCAL:0` zero spills). Reduced 8-row verify latency from `7.25 → 6.60–6.90 ms` and lifted NVFP4+MTP `c8` by `+95 tok/s` (`1,032 → 1,126.9 tok/s`).
- **In-graph lossless `T>0` speculative sampling (`qwen_dflash2.{h,cpp,cu}`, `qwen_runtime.cpp`, `hived.cpp`):** Implemented `RtHasSampledDraft` for `QwenRuntime` with in-graph `selector_kernel` sampling (`temperature`, `top_p`, `top_k`, `min_p`, top-1 confidence for `gate2`) and extended `HIVE_VERIFY_LAZY_ROWS` to skip full-vocab D2H logit copies when `0 < top_k ≤ n_cands`.
- **Dense GEMV ping-pong & `NWB=16` (`engine/src/qwen/fn_gemv.cu`):** Fixed `gemv8_kernel<2, 3, 16>` dispatch for `M=17..24` (`HIVE_QWEN_GEMV8_NWB=16`), added ping-pong double buffering to `fn_gemv_kernel` (`NT ≥ 3`) and `fn_hc_up_mix_out_kernel` (`STACK:0`, `LOCAL:0`), and replaced slow libm `expf` with `__expf` before BF16 rounding.
- **VMM stream ordering fix for DFlash2 weight quantization (`qwen_dflash2.cpp`, `qwen_engine.cpp`, `qwen_model.cpp`):** Queued DFlash2 BF16 weight H2D copies and `draft_rows_` / `host_tab_` uploads on `stream_` (`cudaStreamNonBlocking`) instead of default stream 0 (plus `cudaDeviceSynchronize()` at model/engine constructor boundaries), eliminating a pageable-H2D vs `fn_quant8` race under `HIVE_SLEEP_VMM=1` (where `devmem::alloc` does not implicitly synchronize stream 0). Verified live production coding peak **`552.7 tok/s`** (`AL=4.18`) and full Level-3 sleep/wake retention (`517.9 tok/s` post-wake).
- **Measured (`RadixArk/Qwen4-35B-A3B-NVFP4` + `Dflash2`, RTX PRO 6000 96 GB, 450 W, unlocked clocks, `31.5–32.9 GiB` VRAM, `10,240/10,240` resident):**
  - Coding peak `c1`: **`544.1–547.3 tok/s`** (`AL=4.22–4.27`); mixed `tools/bench_chat.py` greedy **`c1 344.7`** (code `471.4`) · **`c2 515.1`** · **`c4 717.6`** · **`c8 1,097.6 tok/s`**; thinking `high` (`T=1.0`) **`c1 334.7`** (code `499.1`) · **`c2 520.3`** · **`c4 768.6`** · **`c8 1,065.3 tok/s`**.
  - Cold prefill (`16K / 64K / 128K / 152K`): **`17.2K / 17.3K / 17.2K / 17.2K tok/s`** (`152K` in `8.32 s`, `+16.7%` vs FP8 `14.7K`).
  - Quality & losslessness: `quality_eval.py` QA **`77/80`**, Code **`20/20`**, Tool **`22/22`**, Ops **`20/20`**, RULER 4K–100K **`34/35 (97.1%, 100K 7/7)`**; HumanEval+ `89.0%`, GSM8K:100 `99.0%`, IFEval strict `84.29%/89.57%`, `det.py` DFlash2 vs MTP **`22/22 exact`**.


## 2026-12-05 — Qwen4 runtime: CUDA VMM dynamic VRAM budget (`/admin/vram`) and process-owned VRAM accounting

- **In-place CUDA VMM expert arena (`engine/include/hive/qwen/qwen_fp8_experts.h`, `engine/src/qwen/qwen_fp8_experts.cpp`):** Replaced the fixed `DevBuf` allocation in `QwenFp8Experts` with `GrowBuf` (`HIVE_QWEN_FP8_VMM`, default on; `0` = legacy `cudaMalloc`). Added `resize_vram(target_slots)` and `shrink_cache(bytes)`: shrinking keeps resident prefix slots intact (`0 B` copied) and unmaps tail VMM slabs while redirecting evicted entries to mapped pinned host memory; expanding remaps only missing tail slabs and streams missing experts with async pinned H2D.
- **Pre-pinned host copy (`HIVE_QWEN_FP8_PIN_AHEAD=1`):** Optionally loads FP8 routed experts straight into `cudaHostAllocMapped` at startup so the first shrink pays zero host-pinning delay.
- **Process-owned VRAM accounting (`engine/src/qwen/qwen_engine.cpp`, `engine/src/qwen/qwen_runtime.cpp`):** `QwenEngine::vram_avail()` now tracks process-owned VRAM (`base_vram_bytes_ + fp8_->vram_bytes() + live KV + vision`) against `budget_` and takes `min(device_free, budget - own_used)`, preventing false budget OOM when another GPU workload shares the card. `kv_reserve` and `make_room` also borrow tail VMM slots via `fp8_->shrink_cache` after `kv_reclaim_`.
- **Runtime control API (`engine/src/hived.cpp`, `server/hive_server.py`):** Added `GET /admin/vram` and `POST /admin/vram` (`{"limit_mb": N, "reserve_mb": M, "timeout_s": T}`; `0` = uncapped) and exposed `vram_budget` in `/health` stats. Transitions drain in-flight requests while queueing new ones (zero dropped requests), offload idle session KV via delta images and `kv_trim`, resize the VMM expert cache, and resume serving immediately.
- **Measured (Qwen4-35B-A3B-FP8, RTX PRO 6000 96 GB, `HIVE_QWEN_FP8_PIN_AHEAD=1`):** `64 GiB → 32 GiB` shrink (`10,240 → 4,247` slots) **`108 ms`**, `32 GiB → 64 GiB` restore **`1.05 s`**; co-resident concurrent traffic test (`24 GiB ↔ 16 GiB`, `63.7 ms` / `332.6 ms`): seeded outputs identical, `0` dropped in-flight or queued requests.


## 2026-12-05 — Qwen runtime & server: multi-block candidate extraction (+5.2 % thinking c1, +6.4 % greedy c8), pipelined host-image restore, boundary-hint cache, and paragraph-start language-mixing rules (1.1 → 0.53 / 10K)

- **Multi-block split-V candidate extraction (`HIVE_CANDS_FAST`, default on; `0` = legacy path):** `Runtime::cands_dev` previously ran three sequential single-block-per-row kernels (`argmax_rows`, `row_max_sumexp`, `topk_select_rows`) plus `gather_vals` — up to 10 full vocabulary scans on 1–5 blocks (`~288 µs/step` on Qwen4-35B-A3B). `hive::k::sample_cands_fast` splits the vocabulary across 32 blocks per row with coalesced `float4` loads, computes exact `argmax` + `row_max` + `row_sumexp` + 512-bin relative histogram + compacted bitonic top-K in one workspace (`~6.3 MiB`), with automatic exact fallback for flat/degenerate logits. GPU unit test (8/8 cases including ties, `-inf` masks, and all-equal fallback): bit-identical `argmax`/`row_max`/`cand_idx`/`cand_val`, greedy `42.4 → 5.9 µs` (`7.2×`), sampled `M=3` `287.8 → 66.0 µs` (`4.36×`, `-222 µs/step`).
- **Single-pass top-K collection (`engine/src/kernels/topk_select.cu`):** Fused the `u > thr` and `u == thr` collection scans into one pass (bit-identical; saves a full pass for QSA long-context selection and fallback callers).
- **Pipelined `load_image` H2D & persistent `CopyPool` (`engine/src/qwen/qwen_runtime.cpp`):** Replaced per-segment `cudaStreamSynchronize` inside `load_image` with continuous streaming through the 2 × 16 MiB pinned staging ring (one sync at the end) and a thread-safe persistent up-to-8-thread host copy pool (`~59.5K` token thinking restore `129.0 → 116.4 ms`, `-10 %`).
- **Boundary-hint probe caching (`server/hive_server.py`):** Expanded `TemplateCache` lookup window (`12 → 24` messages) and answered cache-hitting probe renders inline before dispatching remaining misses to `RENDER_POOL`, avoiding full-conversation `memfd` pickling on multi-turn tool loops.
- **Language-mixing filter refinement (`hive/token_mask.h`, `tools/build_cjk_mask.py`, `server/hive_server.py`):**
  - Added `mask_kor_prompt` (user message holds Hangul) with gentle paragraph-start continuation (`HIVE_QWEN_TOKEN_PARA_SHIFT`, default `3.5`) after line breaks inside Korean prose (suppressed inside ```` ``` ```` fenced code blocks, after colons/tables/brackets, or once any ASCII letter/digit starts a line), preventing Korean-heading → English-body paragraph drift.
  - Straight double quotes (`"`) drop `kor_eng` (preserving quoted English) while keeping `kor` active so single ideographs inside Korean dialogue quotes (`"....啥?"`) remain shifted.
  - Added 7-letter capitalized `-ing` words (`Sitting`, `Running`, `Waiting`, …; +104 tokens, excluding proper nouns `Jinping`/`Lansing`/`Rowling`) to `config/qwen-mix.eng.bin` (`51,396 → 51,500`).
- **Measured (Qwen4-35B-A3B FP8, RTX PRO 6000 96 GB, 450 W, same prompts/seeds):**
  - `tools/bench_chat.py` (2-round average): Thinking `high` c1 `282.4 → 297.0 tok/s` (`+5.2 %`, code `350.3`) · c2 `428.1 → 436.1` · c4 `631.0 → 638.0` · c8 `917.6 → 911.6`; Greedy c1 `291.5 → 286.5` (per-stream `293.0`) · c2 `438.4 → 443.4` · c4 `615.8 → 630.4` · c8 `898.2 → 955.9 tok/s` (`+6.4 %`).
  - Language mixing: 400 Korean prompts (`tools/hanja_eval.py`) **`1.1 → 0.53` mixing characters per 10,000** (23 chars across 435K chars; 6 of 400 answers; `0` other-script, `0` glued English); `tools/mix_legit.py` `82 / 94` (unchanged); `tools/mix_tech.py` `125 / 126` expected terms (`14.9 → 10.7` mixing chars/10K); `tools/hanja_intent.py` Japanese `9/10`, Chinese `5/10`, annotation `10/10`. Determinism (same seed, greedy + sampled `T=1.0`): `16 / 16` identical.


## 2026-12-04 — Qwen runtime: language-mixing filter with context rules (Korean answers: 95.8 → 1.1 mixing characters per 10,000)

The answer-span token filter of `hived_qwen` (`hanja_filter`, `hive/token_mask.h`) shifted one fixed list — multi-ideograph and kana
tokens — everywhere in the answer. On Qwen4-35B-A3B that left single ideographs inside Korean words, English words glued to or
following Korean text and other scripts (examples in docs/qwen.md), and it broke requested Japanese / Chinese answers,
whose every token paid the shift. The filter now follows the output and shifts by context (docs/qwen.md "Language-mixing filter"):

- **Three context lists** (`tools/build_cjk_mask.py --context` → `HIVE_QWEN_TOKEN_MASK_KOR` / `_GLUE` / `_ENG`, class bytes
  `HIVE_QWEN_TOKEN_CTX`): single ideographs, ideograph lead bytes and other scripts while the output is in Korean context; Latin word
  pieces without a leading space (also after `- . _ / , ~ ·`) and English words with a leading space while the last letter or digit of
  the output is Hangul. Brackets restore the context they were opened in; a line break, a colon, a table bar, an arrow, a quote or a
  backtick ends the Korean context.
- **Foreign passages**: a passage that begins outside the Korean context pays the unconditional shift once and is then left alone until
  the next Hangul syllable; a request whose last user message holds ideographs or kana and no Hangul starts in one
  (`mask_foreign_start`, set by the server).
- **Soft only**: the context shifts are `min(Δ, 5)` (`HIVE_QWEN_TOKEN_ENG_SHIFT` for the English list) — a request with Δ = ∞ removes
  the unconditional list only. Nothing is replaced after sampling; with MTP every verify row carries the flags of the state after the
  drafts before it, and the host-masked first row follows the same state.
- **Requests / defaults**: `"hanja_context": false` keeps the unconditional list only (`"hanja_filter": false` = off as before);
  `config/qwen4.env` loads the shipped lists (`config/fn-cjk-mask.bin`, `config/qwen-mix.*` — Qwen3.8-Flash-Next and Qwen4-35B-A3B
  share the vocabulary) with the server default Δ 5. `config/qwen.env` is unchanged (opt-in, unconditional list).
- **Measured (Qwen4-35B-A3B FP8, RTX PRO 6000 96 GB, the same prompts and seeds):** 400 Korean prompts, mixing characters per 10,000 —
  filter off `161.4`, unconditional list `95.8`, with the rules `1.1` (answers with any mixing 355 / 281 / 14 of 400); ten 10-turn
  conversations `105.7 → 0.2`; over 710K characters of answers `105.8 → 2.5` (`1.0` without the technical answers). Requested Japanese /
  Chinese answers (of 10): off 9 · 6, list 7–8 · 4, rules 8–9 · 5; English words inside six Japanese / Chinese answers × 6 seeds
  230 / 1,001 / 259. Requests where other text is the right answer (94): 84 / 81 / 82. Technical answers: expected terms 125 / 126 both.
  Verbatim strings 18 / 18, tool-call loops 32 / 32, agent suites (154 × 3) 123 · 125 · 117 → 122 · 126 · 124. Speculative against
  plain decoding with the filter on: 104 of 104 greedy answers identical (one request at a time). Cost: three more list kernels per
  decode / verify head — single-request decode about 1 % slower than with the unconditional list alone (same session, alternating
  daemons: greedy c1 `295.2 → 292.7 tok/s`, thinking low `282.9 → 280.1`).
- **Tools**: `tools/mix_audit.py` (mixing characters per 10,000 and a replay of the engine state that says for every remaining spot
  whether it was shifted), `tools/mix_legit.py`, `tools/mix_tech.py`, `tools/mix_multiturn.py`, `tools/mix_specdet.py`;
  `tools/test_cjk_mask_cpu.py` and `engine/tests/test_token_mask_cpu.cpp` (state, brackets, verify rows, sentence walks).


## 2026-12-04 — Qwen runtime: verify rows on demand and a staged draft chain (same output, single-request decode +7–11 %)

Both changes are in the single-request speculative path of `hived_qwen` (`engine/src/hived.cpp`, `engine/src/qwen/`); requests decoded in a
batch (c2 and above) take the batched path, which is unchanged.

- **Verify rows on demand (`HIVE_VERIFY_LAZY_ROWS`, default on; `0` = copy as before).** A verify step copied rows × vocabulary logits
  (3–5 MB) from the device to the host on every sampled step. The host sampler reads the full row only when its rule can leave the
  device's candidate list (`top_k` ≤ 0 or above the candidate count), under a presence penalty (the Σexp correction reads tokens outside
  the candidates) or with sampled drafts. Otherwise the step now makes no copy at all, and a row a tool-name span needs is read by itself
  (`Runtime::verify_row`). The sampler reads the same numbers: seeded outputs are unchanged.
- **Staged draft chain (`HIVE_MTP_DRAFT_STAGE`, drafts of the first stage; unset / `0` = the whole chain at once; `config/qwen4.env`: `2`).**
  Every step paid a chain of four drafts (0.27 ms each) while the gate verified one or two of them on four steps out of five
  (Qwen4 production trace, 20,027 steps: k = 1 28 %, 2 53 %, 3 17 %, 4 1.5 %). The chain now makes two drafts and goes on one at a time
  only while the gate could still verify more than it has (`mtp_gate.h` `wants_more`: an upper bound on every longer prefix, and
  `choose_k`'s re-measurement of a stale larger verify slot). The drafts are the same tokens (`QwenEngine::mtp_draft` continues the chain
  from the state the previous stage left) and `choose_k` returns the same k as on the whole block (CPU test R6: 12,000 of 12,000 tables,
  re-measurements included). Off under a VRAM cap in `config/profiles/qwen4-{32,16,8}.env` until measured there.
- **Measured (RTX PRO 6000 Blackwell 96 GB, 450 W, `tools/bench_chat.py`, previous build and this build in the same session, two runs each
  unless noted):** greedy c1 `277.8 → 297.0 tok/s` (+6.9 %); no thinking, temperature 0.7, c1 `273.4 → 296.6` (+8.5 %, one run);
  thinking low, temperature 1.0, c1 `259.9 → 282.1` (+8.5 %); thinking high c1 `260.3 → 288.6` (+10.9 %); thinking xhigh c1
  `266.6 → 290.0` (+8.8 %). c2 / c4 / c8 within the run-to-run spread (greedy `432.1 / 610.7 / 918.2 → 436.6 / 620.9 / 917.8`, thinking
  high `427.0 / 635.9 / 888.9 → 432.5 / 639.2 / 899.8`). Per step (`HIVE_PROFILE`, thinking low c1): draft `1.10 → 0.78 ms`, logit copy
  `0.17 → 0 ms`, verify forward `5.78 → 5.40 ms` (rows per verify 3.1 → 2.8), drafts made per step 4 → 2.8. Cold prefill is unchanged
  (4K–177K prompts: 15–18K tok/s on both builds).
- **Same output:** 66 fixed requests (greedy and seeded sampling at temperature 0.7 / 1.0, with and without thinking, presence penalty,
  `top_k` 0, tool calls) return the same content, reasoning and tool calls on both builds (the previous build against itself: 66 of 66
  as well). `qwen_check`: per-layer hidden states and logits bit-identical. Tool-call loops (8 scenarios × 4 modes, streamed and not):
  32 of 32 on both.

## 2026-12-04 — Qwen4-35B-A3B-FP8 support and SM120 Blackwell kernel optimizations

- **Official `Qwen/Qwen4-35B-A3B-FP8` support (`hived_qwen`, `server/families/qwen4.py`, `config/qwen4.env`, `config/profiles/qwen4*.env`).**
  40 layers (30 Gated DeltaNet + 10 full attention with QSA indexer), 256 FP8 128×128 block-wise routed experts per layer (top-8 + 1 shared), layer-1 FP8 PLE n-gram table in host RAM, MTP speculative layer, Qwen4 vision encoder, and native BF16 KV up to 1M context. Added `QwenFp8Experts` (`engine/include/hive/qwen/qwen_fp8_experts.h`, `engine/src/qwen/qwen_fp8_experts.cpp`) and grouped W8A16 decode/prefill expert kernels (`fn_moe.cu`, `fn_moe_pf.cu`), plus CPU family tests (`tools/test_qwen4_family_cpu.py`). Oracle parity against `oracle/qwen4_oracle.py` (CPU PyTorch): all 40 layers `cos 0.999985..0.999998`.
- **SM120 Blackwell decode, verify, and prefill optimizations (`engine/src/qwen/`):**
  - **Fused hyper-connection up-mix (`fn_hc_up_mix_out`):** eliminates 93 kernel launches and 81 intermediate `[M, 8192]` round-trips per MTP step; bit-identical (`cos = 1.00000000, maxdiff = 0.000000`).
  - **Zero-copy `forward_verify_batch_view` + greedy `cands_argmax_only`:** avoids ~40 MB/step host logit copy at `c8` and skips top-k/softmax/D2H copies on greedy steps.
  - **Zero-spill 8-bit GEMV (`gemv8_kernel<FMT, 1, 8, false>`):** eliminated 160 B stack and 852 B/thread local-memory register spills (`0 B stack, 0 B spills` in `ptxas -v`), added `NT=3,5` lean instances and SM-saturated `wt` (`HIVE_QWEN_SM_WT`, default on).
  - **Ping-pong double-buffered `fn_gemv_kernel` (`NT<=2`)**, `NT=3,5,6` schedules, native BF16 cuBLAS GEMM for `M >= 17` (`HIVE_QWEN_BF16_GEMM_ROWS=17`), and vectorized `hc_expand8_kernel`.
  - **SM120 Tensor-Core MTP draft head (`fn_gemv8`) + batched `fn_draft_pick_batch`** replacing scalar FP8 GEMV and serial draft picks at `c8`.
  - **Programmatic Dependent Launch (`HIVE_QWEN_PDL=1` in `config/qwen4.env`)** across GEMV, MoE, GDN, QSA, and HC kernels, plus FP8 MoE `grid.y` capping.
  - **Selective 8-bit dense scope (`HIVE_QWEN_DENSE8_SCOPE=proj`, `HIVE_QWEN_DENSE8_KEEP_BF16=1` in `config/qwen4.env`):** quantizes only the 80 large `lin`/`att` projections plus `lm_head` (`+1.73 GiB` VRAM beside BF16 prefill originals), keeping `hc`, `ple`, `router`, `shared`, and `mtp` native BF16 (40-layer injection vs pure BF16: `mean_cos 0.999904`, `L39 0.999907`, `logits_cos 0.999897`).
- **Measured (RTX PRO 6000 Blackwell 96 GB, 450 W, all 10,240/10,240 FP8 experts resident in VRAM):**
  - Microbenchmarks (`qwen_check`, baseline → optimized): plain decode `5.74 → 4.67 ms` (`174.3 → 214.0 tok/s`, `+22.8 %`), c1 MTP total `9.05 → 7.99 ms` (`−11.7 %`), c8 batched MTP verify `17.82 → 14.73 ms` (`−17.3 %`), 16K prefill `855 ms` (`19,173 tok/s`).
  - End-to-end (`tools/bench_chat.py`): Greedy c1 `269.7` (code `306.5`) · c2 `424.7` · c4 `598.3` · c8 `942.2 tok/s` (TTFT median `0.02 s`); Thinking (`effort=high, temperature=1.0`) c1 `257.9` · c2 `426.2` · c4 `647.9` · c8 `897.7 tok/s`.
  - Cold prefill (`tools/bench_chat.py`, unique salt per length, zero prefix reuse): 4K `0.32 s` (`11.8K tok/s`) · 8K `0.47 s` (`15.4K`) · 17K `1.08 s` (`16.1K`) · 42K `2.57 s` (`16.9K`) · 54K `3.40 s` (`16.7K`) · 100K `6.67 s` (`16.4K`) · 152K `9.55 s` (`15.9K tok/s`).
  - Partial VRAM cache + pinned-RAM PCIe zero-copy offload with dynamic 16-sample LRU hot-expert promotion (`QwenFp8Experts`, `HIVE_QWEN_VRAM_MB`):
    - **32 GB** (`30.1–31.4 GiB` VRAM, `63 GiB` RAM, `6,384/10,240 = 62.3%` VRAM experts, MTP on, 128K ctx, batch 8): c1 `150.3` · c2 `196.4` · c4 `207.2` · c8 `267.1 tok/s`, TTFT `0.26 s`, 4K/8K/17K `1.27 / 1.75 / 4.33 s`.
    - **16 GB** (`15.1–16.1 GiB` VRAM, `62 GiB` RAM, `1,996/10,240 = 19.5%`, MTP on, 32K ctx, batch 4): c1 `53.3` · c2 `46.0` · c4 `40.3` · c8 `39.5 tok/s`, TTFT `0.63 s`, 4K/8K/17K `3.02 / 5.16 / 13.77 s`.
    - **8 GB** (`7.8–8.5 GiB` VRAM, `59 GiB` RAM, `352/10,240 = 3.4%`, MTP off, 32K ctx, batch 1): c1 `23.9 tok/s` (Korean `25.7`), TTFT `0.75 s`, 4K/8K/17K `16.12 / 24.90 / 60.60 s`.
  - Quality & reuse: `quality_eval.py` (6 RULER lengths 4K–100K) QA `77/80`, Code `20/20`, Tool `22/22`, Ops `20/20`, RULER `39/42` (5-length baseline `34/35`), 220K Needle PASS (`13.1 s`); `tools/image_reuse_check.py` PASS (first turn `0.93 s`, reused `0.15 s`, recall `68/68 = 100 %`).


## 2026-12-03 — Hy4 Flash: image conversations reuse their prefix, tensor-core indexer scores, rings-only restores, narrower sampling defaults

- **Conversations with pictures reuse their prefix (`HIVE_IMAGE_CKPT=1` in `config/hy4.env`).** DeepSeek and Qwen had it; the Hy4
  profile did not, so a turn that appended a picture re-read the conversation and a reasoning conversation with pictures re-read
  it on every turn (production log: a 135K-token conversation, 36.7–37.5 s per turn; an agent step that attached a screenshot,
  6.0 s and 6.8 s against 0.25–0.5 s for its other steps). The session image already carried the 3D position history and the
  M-RoPE offset. `tools/image_reuse_check.py` (pictures of four coloured quadrants appended turn by turn, fresh single-turn
  controls): follow-up turns 2.52 s → 0.33 s median at 10K tokens; quadrant answers on reused turns match the fresh controls
  apart from "white" named "gray" in one conversation (also seen in a control).
- **Tensor-core indexer scores (`HIVE_HY4_INDEXER_TC=1`, on in `config/hy4.env`).** The reference kernel spent one warp and 16
  shuffle reductions per (query, group) pair and decoded the group key once per pair, so prefill slowed with depth (production log,
  the same 32,768-row chunk: 6.09 s at 0–32K, 7.79 s at 32–64K, 9.46 s at 64–98K). The new kernel makes one query's 16 heads the
  16 rows of an `m16n8k16` MMA, eight groups its columns, and shares one decoded 128-group key tile between eight queries.
  Scores equal the reference to FP32 rounding (`test_indexer_tc`: worst difference 1e-6 of the score RMS in BF16 / FP8 / FP4,
  identical causal masks, identical selections on 96 × 4,096 random groups). Kernel alone ×10.5 (FP4, 2,048 × 32,768: 30.7 →
  2.87 ms). `hy4_check`, production configuration, real text: 32,768 tokens 6.36 → 5.45 s, 131,072 tokens 34.80 → 22.78 s.
  Logits are not bitwise: cosine 0.9935 against the reference at 32K — less than the same reference kernel moves when only the
  prefill chunk size changes (8,192 → 4,096: cosine 0.9919), while an unchanged rerun is bit-identical.
- **The score launch is skipped while every complete group fits the selection budget** (contexts up to about 2K tokens): the
  selection takes all groups and reads no score. Same output bytes; `HIVE_HY4_INDEXER_SKIP=0` keeps the launch.
- **Rings-only restore of a session image the sequence still holds (`HIVE_HY4_RESTORE_RINGS`, default on).** A reasoning turn
  returns to its prompt-end checkpoint; the full copy cost 98 ms at 45K tokens and 183 ms at 86K (about 5.2 KB per token from
  pageable memory). When the image was saved from or loaded into this very sequence and the position never moved back below it
  (`Hy4Seq::image_stamps` — a stamp, not the token sequence, because another picture can keep the same placeholder tokens), the
  append-only rows are still on the device and only the sliding-window rings, the token-key rings and `h_last` are copied.
  `hy4_check --restore-check N` compares the continuation after a rings-only restore, a full copy and a second rings-only restore:
  at 32,775 tokens 8.3 ms against 73.2 ms, the 600 tokens after each restore identical.
- **Sampling defaults for fields a request leaves out: temperature 0.6, top_p 0.95, top_k 20** (`HIVE_HY4_SAMPLING=model` restores
  the checkpoint's `generation_config.json`: 0.9, 1.0, no top_k). Measured on 120 Korean free-form prompts without the token
  mask: foreign-script words in 13.3 % of the answers at 0.9 / 0.95 / 20, 2.5 % at 0.6 / 0.95 / 20. A client that sends
  temperature 1.0 and top_p 1.0 without `top_k` no longer samples the whole vocabulary.
- **iHC pre-combine issues four iterations' loads together (`HIVE_HY4_IHC_PIPE`, default on).** One block serves a row, so a
  decode step ran its 12 + 3 load round trips one after another: 17 µs per call, 84 calls per token (1.44 ms of a 13.0 ms
  step in a kernel trace). The arithmetic and its order are unchanged: `test_ihc_pre_pipelined` and `hy4_check --ref --bitwise`
  (8,192-token prompt, 128 greedy tokens) give the same bytes; decode without drafts 69.7 → 72.4 tok/s.
- `HIVE_MTP_PRIOR` set to an empty string now means the family's prior, like unset (the options audit rejects switches that
  only test for presence).
- `config/hy4.env` also takes the DeepSeek profile's `HIVE_CKPT_HISTORY=4` and `HIVE_FIRST_TAIL=1`.
- `hy4_check --append n1,n2,...` times warm follow-up prefills on the same sequence; `test_hy4_kernels --indexer | --bench-indexer`.

## 2026-11-28 — SM120 native MXFP8 tensor-core decode GEMV and lossless decode/verify fusions

- **SM120 native MXFP8 tensor-core decode GEMV (`HIVE_DECODE_MXTC`, default on; `0` = off).** Replaces scalar FP8 decode GEMVs on Blackwell (`sm_120a`) with a warp-persistent 4-stage `cp.async` pipeline with bank-conflict-free swizzle (constant 16.5 / 33 KB shared memory, zero register spills) issuing native `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` (`QMMA.SF.16832`) for `M <= 16`. Covers `q_b` (with in-register RoPE) and Engram `E.wkv` for `M >= 1`, and `wo_b`, shared experts (`w1`/`w3`+SwiGLU+`w2`), and MTP `M0.main_proj` for `M >= 2` (keeping existing kernels at `M = 1` where microbenchmarks showed them faster). Measured on RTX PRO 6000 Blackwell (600 W, `test_decode_mxtc`): at `M = 8`, `q_b` 51.2 → 14.4 µs (3.56×), `E.wkv` 49.2 → 16.4 µs (2.99×), shared experts 62.6 → 24.7 µs (2.54×), `wo_b` 50.2 → 20.5 µs (2.45×; `M = 16` 651.9 → 22.6 µs, 28.85×), `M0.main_proj` 56.5 → 30.8 µs (1.84×); `rel_l2` 0.00000–0.00024.
- **Fused attention-output FP8 quantization (`dec_attn3`).** Fuses `rope_last_quant(rd=0)` into the `dec_attn3_kernel` store epilogue via half-warp `__shfl_xor_sync` reductions, eliminating 40 kernel launches and 2.56–20.5 MB of intermediate global traffic per decode step (bit-identical; `test_decode_attn3` all pass).
- **Fused greedy Markov draft head (`markov_add_bias_argmax`) and vectorized activation quantizer (`act_quant_fp8_vec4`).** Single-pass bias-add + argmax with deterministic tie-breaking (`34.3 → 20.5 µs`, 1.68×, bit-identical) and 16-byte `uint4` vectorized FP8 quantization for `M <= 16`.
- **Host/verify path cleanups (bit-identical).** Zero-copy verify logit sampling (`sampler.h`/`presence.h` pointer overloads) with `Runtime::set_verify_logits(bool)` skipping unused `[M, vocab]` D2H copies; `_mm_pause()` in CPU expert pool barriers; batched `rollback_batch` `M0.main_proj`+`wkv` and fused stream synchronization in `forward_batch`; synced `HIVE_DECODE_TOPK2=1` and `HIVE_DECODE_IDXSCORE2=1` into `config/hive.env`.
- **Measured end-to-end (RTX PRO 6000 Blackwell, 600 W, `bench_chat.py`, previous → this build):**
  - Greedy (`reasoning_effort=none`, `temperature=0`): c1 80.3 → 83.1 (+3.5 %), c2 99.2 → 102.8 (+3.6 %), c4 117.0 → 117.3 (per-stream median 31.4 → 32.5, +3.5 %), c8 161.9 → 167.0 (+3.2 %, per-stream +5.1 %, TTFT median 0.56 → 0.44 s), c16 161.8 → 170.6 (+5.4 %).
  - Thinking (`reasoning_effort=low`, `temperature=1.0`): c1 78.9 → 79.9 (+1.3 %, per-stream +2.9 %), c4 109.7 → 111.3 (+1.5 %, per-stream +3.1 %), c8 149.1 → 149.1.
  - Per-step GPU breakdown at `M = 8`: `segA.comp` 12.64 → 10.34 ms (−18.2 %), `segA.index` 3.69 → 3.13 ms (−15.2 %), `segA.engram` 1.23 → 1.02 ms (−17.1 %).
  - Validation: `quality_eval.py` 141/143 (98.6 %: `qa` 79/80, `code` 20/20, `tool` 22/22, `ruler` 4K–32K 20/21); with `HIVE_DECODE_MXTC=0`, `test_decode_attn` 90/90 and `test_verify_decode` 893/893 bit-identical pass.

## 2026-11-21 — Faster long-context server preparation and IPC, deduplicated near-snap disk checkpoints, vision OOM trim, and bounded pack fds on restore

- **Binary token-id IPC (`HIVE_IPC_BIN_IDS`, default on).** The Python server sends prompt token ids to `hived` as a little-endian `int32` prefix inside the existing binary payload (`"ids_n": N`) instead of a JSON integer array, eliminating JSON serialization and parsing of 500K-token arrays on every turn while keeping backward compatibility with JSON `"ids"`. Measured in production at 300K+ context: `send → admit` median dropped from 104.6 ms to 36.6 ms (450K–800K: 146 ms p50 → 22–38 ms).
- **Incremental chat template cache (`HIVE_TEMPLATE_CACHE`, default on; `HIVE_TEMPLATE_CACHE_VERIFY=32`).** For text-only DeepSeek conversations, the server caches the rendered prefix up to a clean message boundary and renders only the new tail messages via `encode_messages(..., context=[anchor], add_default_bos_token=False)`, also skipping `RenderPool` pickling when boundary probes hit the cache. Every 32 hits a background full render verifies byte equality and automatically disables the cache on any mismatch. Measured at 300K+ context: `template` median 84.3 → 5.3 ms, `hints` median 98.2 → 39.9 ms, `prep` total median 228.4 → 104.2 ms, overall TTFT median 1,101 → 843 ms (−23.4 %).
- **Deduplicated near-snap disk checkpoints (`HIVE_STORE_REUSE_NEAR_SNAP`, default on).** When a prompt-end checkpoint is saved within 16 tokens of a generation-boundary snapshot taken in the same request (96.4 % of checkpoints in production), `hived` keeps full prompt-end logits in RAM but reuses the boundary snapshot's already-serialized immutable `Image` for the disk checkpoint (`SessionStore` lazy pack open + `saved_fields_` reuse), writing `0.0 MB new` on disk instead of duplicating 12 MB per turn.
- **Vision encoder CUDA OOM defense.** `Runtime::evict_graphs` and the `ensure_vision` OOM retry path now call `cudaDeviceGraphMemTrim` so destroyed CUDA graph pool memory returns to `cudaMalloc`.
- **Bounded pack file descriptors on session restore (`SessionStore::load_file`).** A long conversation spanning 1,000+ incremental turns references over 1,000 distinct `.pack` files; `load_file` previously opened every pack simultaneously during the field walk, hitting a container's default `RLIMIT_NOFILE=1024` (`EMFILE`) and leaking open descriptors on failure. `load_file` now groups segment reads by pack id so each worker thread opens one pack at a time and closes it immediately (peak ≤ 8 fds regardless of pack count, zero leaked fds), and `hived` raises its soft `RLIMIT_NOFILE` up to 65,536 at startup when the hard limit permits.

## 2026-11-16 — The session store keeps the conversations in use; sampling defaults per model

- The session store dropped the least recently used entry first. A client that sent 631 one-off requests in 75 minutes (474 different heads) wrote 225 GB that was never read again and, on a 120 GB budget, pushed out 30 of the 32 conversations over 30K tokens within two hours — each read its whole prompt again on its next turn (6–15 s). Entries never read since they were written now go first; entries in use (read, reused, continued by the next turn's checkpoint, a request with history, a lead snapshot) go first only above 80 % of the budget. The counts are kept on disk.
- `HIVE_SESSION_STORE_MIN_FREE_GB` (default 32): the store leaves that much free on its filesystem and gives back its own entries first when other files fill the disk.
- `HIVE_PREFIX_LEAD`: a read that passes the end of a conversation's fixed leading block saves a kept snapshot there, so a conversation compacted later resumes from it instead of reading the block again (FN: 31–33K tokens, ~5 s per turn after compaction).
- Qwen3.8-Flash-Next: fields a request leaves out take the model card's values per mode (thinking: temperature 1.0 · top_p 0.95 · top_k 20; non-thinking: 0.7 · 0.8 · 20 · presence 1.5). Before, a request without `top_k` sampled the whole vocabulary: a 5,614-token report at 103K context fell apart into fragments of other scripts. A request's own values still win.

## 2026-11-15 — Control-token spellings in request text are text

- The DeepSeek tokenizer splits every added-token spelling out of the text first, so `<｜User｜>`, `</think>` or `｜DSML｜` written in a message, a tool result (a web page or a file about chat templates), tool-call arguments or a tool definition became the control token itself: a forged user turn, a reasoning end or a tool marker the client never sent. DeepSeek's own encoder (deepseek-recipe) keeps them as text. The server now does the same (`HIVE_PLAIN_SPELLINGS`, default on): such spellings become same-length sentinels before rendering, and the text between the template's own control tokens is tokenized without the added vocabulary. Checked against deepseek-recipe on the checkpoint: 16 of 16 requests (chat and thinking) give identical ids, whole and through the token cache; the 4 without a spelling are unchanged from before, the 12 with one differed before. A conversation whose history holds such text reads again once from that place.

## 2026-11-11 — A value bug in deferred experts, the session store at its budget, the first token under load

Found by reading two days of production records and the whole DeepSeek path (measured on an RTX PRO 6000 at 450 W, side by side with the previous tree in one window).

- **Deferred expert rows were added to the wrong rows (`HIVE_DECODE_DEFER`, M ≥ 2).** `hc_inject_rows` reads the mapped row table when it runs, but the host rewrote that table for the next layer right after issuing it. Measured with `HIVE_DECODE_DEFER_CHECK=1` over c1/c4/c8 chat: the kernel read a rewritten table in 62,836 of 120,000 deferred batches (52.4 %), 84,637 of 210,364 rows (40.2 %) carried another row's number — a CPU expert ranked 3rd or lower was then added to another conversation of the batch or another verify position. There are two sets of the table and output rows now; the same measurement reads 0 of 120,000. Speed unchanged (c1 82.4 → 82.8, c4 117.6 → 117.3 tok/s with the check on). `HIVE_DECODE_DEFER_SETS=1` keeps one set (A/B only).
- **Session store at its budget.** Every write rebuilt the set of referenced packs from all entries under the index lock, once more per evicted entry, and scanned every known segment per dropped pack; the engine thread reads that index at each chunk end and admission. Production (22,107 entries, 960,378 pack references): a write took 70 ms (p50) / 143 ms (p99) before the store filled and 205 ms / 1,855 ms after — 85 minutes a day in which no request advanced, against 6. Pack references are counted as entries come and go, files are removed outside the lock (`tests/test_session_store_evict_cpu.cpp`: 1.06 ms a write at 6,800 entries × 48 references, 16.4 ms before). The budget now drops the least recently *used* entry (a read, or the engine reusing the in-memory copy, refreshes it) — it used to order by write time, so a system block resumed from every minute went first.
- **`HIVE_TAIL_FIRST` (default on).** A turn is read as "the new tokens up to the generation suffix" + "the 3–16 suffix tokens". With decoders running they got their share (0.515 × the chunk's time) between the two, so the first token waited that long for a ~77 ms forward. The tail now runs first, on the single and the batched path (CPU test: 63–66 decoder tokens between the two pieces → 0–1; first token 0.65 → 0.44 s on the fake runtime). A decoder beside a stream of arrivals decodes in a larger batch sooner instead of alone (85K prefill + 4 short arrivals: 14.2 → 12.4 tok/s mean of 3, range 9.9–14.2 vs 12.3–15.3).
- **Arrival order.** With `HIVE_PRIORITY_SHARED` the queue still compared raw priorities (-1 before 0 before 1), in the main loop and at layer yields; both compare classes now. A queued request its client gave up is answered at once and never read (it was swept only while idle), and a prefill stops before its next chunk when the client is gone.
- **Disk snapshot search.** The candidates only share the prompt's token at their position; an unrelated one that was in memory ended the search before the matching one on disk was tried. The key is confirmed first. The in-memory search compares the last token before the whole prefix (8,185 snapshots in production, most sharing a system block of tens of thousands of tokens with any prompt).
- **Device copies of mapped tables (bit-identical; logits and session image of a 65,536-row prefill with decoders at its yields compared off vs on):** `HIVE_ROUTER_MASK_DEV`, `HIVE_VERIFY_TAB_DEV`, `HIVE_PF_POS_DEV`, `HIVE_PF_EMBED_DEV`, `HIVE_PF_ENGRAM_DEV`, `HIVE_PF_CPU_ROWS_DEV` (all default on). Reading 16K–48K new tokens at 0/256K/512K context: 4.2–6.2 % faster in all six cells (48K: 6.82 → 6.42, 7.87 → 7.54, 9.10 → 8.62 s).
- **Token cache.** A message grown in place could reuse the token before a marker that no longer stood there, giving ids that differ from tokenizing the whole prompt (92 of 123 edits on the test tokenizer, 336 of 3,200 on a real one; never seen in production). Reuse now stops at markers that lie wholly inside the common prefix.
- **Tool block head.** `<｜DSML｜` counts as a tool block only at its head position (after a blank line, or first after the reasoning) and as the last piece of the answer; text that mentions the notation goes out as written. Production: some retries had regenerated 7–10K tokens twice for such answers.
- **Server preparation:** the read-ahead plan tokenizes only the tail of a kept prompt (1,382 → 82 ms at 830K tokens when nothing needs reading), the three tail trackers share one prefix hash pass (125 → 34 ms), a new conversation key is compared only with prompts sharing its head; tool arguments that are not a JSON object render as `{}` instead of failing the room (Qwen, GLM); an unread stream's stage entry is removed.
- **Measured (450 W, previous → this tree):** official cell c1 86.5 → 87.0, c4 122.6 → 122.7, c8 172.5 → 174.9, c16 172.1 → 172.4 tok/s; thinking axis (effort low, temperature 1.0) c1 79.0 → 80.9, c4 116.1 → 118.7, c8 152.2 → 158.8 tok/s, c8 TTFT 0.94 → 0.71 s. Decode right after a 32K / 64K prefill, mean of three cells each: 75.8 → 72.2 and 74.2 → 70.3 tok/s with ranges that overlap (70.3–80.1 vs 65.8–79.8); after an 8K prefill 66.6 → 68.4 and 65.0 → 70.8.
- **Qwen3.8-Flash-Next (compiled and CPU-tested; not run on a GPU):** per-forward flags saved across a layer yield and the device route re-checked after it, the draft-chain graph no longer captures an unscored selection at the 2,048 boundary, the PLE row buffer is not overwritten by the next block of a layer-major prefill, a warm start skips keys being promoted, the single-draft graph key has no session pointer, `after_step` builds its victim lists only when they can be read.

## 2026-11-09 — "Queued" only when the engine is full

- `HIVE_STAGE_STATUS`: a request now starts as `queued` only when every seat is taken (`HIVE_MAX_BATCH` requests in flight); otherwise it starts as `prefill` (being handed over). It used to be `queued` whenever any other request was in flight, so clients showed "waiting for an earlier request" while the engine was already serving it beside the others (production, 1,415 requests in a day: arrival → admitted median 0.13 s, p90 0.36 s).

## 2026-11-07 — Long conversations read new tokens up to twice as fast

- The prefill indexer's score kernels read each row's visible count from mapped host memory in every block, a PCIe round trip each, so reading new tokens slowed as a conversation grew. A small kernel now copies the table to device memory once per stage (`HIVE_IDX_VIS_DEV`, default on; decode moved off the mapped table earlier). 48K new tokens after a 512K context: 16.55 → 8.41 s; after 256K: 11.56 → 7.48 s; from an empty context: 8.09 → 6.64 s. Same bits: logits and session images compared at a 1M context.
- The indexer's top-k buffer no longer pins long prompts to 32 rows per launch at a 1M context (`HIVE_IDX_MSUB_MAX`, default 256, about 2 MB).
- `HIVE_LAYER_YIELD_SHARE` 0.2 → 0.3: a decoder beside a long prefill keeps its speed now that the indexer stage is shorter.

## 2026-11-06 — Less reading the same tokens again

- The session store's checkpoint now serves a request whose prompt ends exactly at it. A read-ahead of the same prompt after a restart used to read the tail again (production: 250,960 tokens, 195 s).
- `HIVE_PREFIX_LEARN` also applies past a resume point: a request that resumes somewhere and shares at least 4 units and a quarter of what is left with a snapshot it cannot use keeps a snapshot there.
- `HIVE_FIRST_TAIL`: the server learns which client kinds resend a long prompt with another last block and cuts their first turn at its deepest boundary.
## Unreleased

### Tool calling

- **Broken tool block retry (`HIVE_TOOL_RETRY`, default 2; DeepSeek).** A DSML block the reference parser could not read used to go to the client as the answer's text (seen once in production after a thinking cap closed the reasoning: `invoke name="give me</｜DSML｜ parameter>`). The server now continues the generation again from the end of the content before the block, in the same session, and replaces the block; when every attempt fails the block is dropped. In a stream the block is held until it parses, so the client sees only the repaired call (a call already streamed before the block broke is kept as it was). `tools/test_server_cpu.py` covers stream and non-stream, thinking and chat, repaired / text answer / all attempts failing / off. Since 2026-11-11 a tool block is only DSML that starts like one (after a blank line, or first in the content) and ends the response: an answer that writes `<｜DSML｜` itself (explaining the notation, quoting a template) used to be taken for a broken block, generated again and cut off there; it now goes out as written, and a stream no longer holds it to the end (a block-like snippet is held only until text follows its `</｜DSML｜ calls>`). Content that writes DSML and then calls a tool gets both: the text and the call.
- **`allowed_tools`: per-request tool-name constraint (`HIVE_TOOL_MASK`, default on; DeepSeek).** A client that offers its whole tool list (so the prompt head and
  its cached prefix stay the same) can name the tools the current step may call. While the model writes a tool name inside a DSML block, only tokens that keep the
  text on an allowed name and then close it can be sampled — every spelling the vocabulary allows, not only the canonical one (`hive/tool_mask.h`, `compile_tool_trie`). The output
  is the model's distribution conditioned on those tokens, with or without speculation: a verify row in a name span samples through the constraint and a draft
  survives only when it equals that sample. Text, reasoning, whether to call and the arguments are untouched; a value or a reasoning passage quoting an invoke tag is not a
  name span. The field reaches sampling only: same prompt bytes, token ids, session and boundaries with and without it. `tools/test_tool_mask_cpu.py` runs the real `hived.cpp` on
  the fake runtime (plain, speculative with right and wrong drafts, batched; five mutants detected).
  Measured on the real model (DeepSeek, one GPU): a question the model answers with `web_search` (16 of 16 without the field) called only `shell` under `allowed_tools: ["shell"]` (30 of 30), also
  streamed and with eight concurrent requests; with the model's own choice allowed, a short greedy tool call came out the same with and without the field; a repeated prompt reused all its tokens (694 of 694) and the next turn continued from it
  with another list. Time per token with / without the field: 0.978 and 1.002 at temperature 1 (two groups without the field differ by 1.002 and 1.024), 1.016 at temperature 0, where the field also requires the full logit row.
- **Tool-call format gate (`tools/test_tool_calls_ref.py`).** Against the checkpoint's own tokenizer and encoding, without GPU or weights: the rendered prompts equal a recorded fixture byte and
  token, a rendered call parses back to the same names and arguments (types, Korean, quotes, a value quoting a tag, several calls), the streaming parser fed token by token equals the
  reference parse, and the real token ids replay through the name-span automaton. Run before a build goes into service; skipped when no checkpoint is present.

### Speculative decoding

- **Sampled drafts at temperature > 0 (`HIVE_MTP_SAMPLE_DRAFTS`, measured and left off).** A draft was the draft head's argmax and survived
  only when the target row's sample equalled it, so at temperature T it was accepted with probability p_T(argmax q) — the target's probability
  of that one token (production, DeepSeek 2026-11-01..04: thinking requests at T 1 accepted 73 % of their drafts, chat requests 82 %). Now each
  draft is drawn from the draft head's distribution under the request's rule (temperature → top_k → top_p → min_p, the device candidates plus
  the row on the host, one row after another because the next row's Markov bias takes the drawn token) and verified with the standard rule:
  accepted with probability min(1, p/q), the correction token from norm(max(0, p − q)), the bonus unchanged (`hive/spec_sample.h`). The output
  distribution is the target's for any draft distribution — `tests/test_sampler_cpu.cpp` (6) compares the emitted sequences with autoregressive
  sampling (two negative controls are detected), (7) checks the distribution object against the sampler's definition, and
  `tools/test_sampler_cpu.py` adds six mutants of the new header. Not with `presence_penalty` (greedy rule kept); nothing changes at temperature 0.
  Measured on the thinking-axis cell (effort low, T 1.0; off/on interleaved twice in one daemon through `{"op":"set","sample_drafts"}`): the
  acceptance rose only 66.4 / 65.1 → 69.4 / 68.5 % (the draft head is less peaked than the target, so Σ min(p, q) is about p(argmax q))
  while the draft chain's five row-by-row host round trips cost 3.3 → 4.3 ms per step — c1 80.1 / 78.0 → 77.1 / 76.0 tok/s, c4–c16 within noise. Off in
  `config/hive.env`, kept as a measurement switch (performance.md "Rejected").

### Scheduling

- **A better-priority request no longer waits out another request's priority hold.** While a better-priority request decodes, a layer
  yield holds the paused (worse-priority) prefill until it finishes. A second better-priority request arriving during that hold was admitted
  only if it fit the rows the yield had lent when it began — the decode floor when nothing was queued then — so a conversation turn needing
  136 rows waited 35.3 s for another user's 47 s answer (12.0 s in a second case). Such a request now ends the hold: the prefill runs to its
  next layer point, whose yield lends its rows and admits it (or starts it as a slice). Only for requests a layer point can take
  (`layer_yield_cap()`, new on every runtime); the CPU runtimes, which lend a few decode rows, keep the old behaviour. Admission order only.
  `tools/test_layer_yield_cpu.py` gained the scenario and a negative control.

### Prefix sharing

- **New conversations learn the head they share (`HIVE_PREFIX_LEARN`, default 512 with `HIVE_PREFIX_SHARE`).** The server's boundaries are
  message ends. When new conversations share the start of a block but not its end — a system message with a per-room or per-person tail —
  every kept snapshot lay deeper than the shared part and each new conversation read from token 0 (production: chat rooms shared 27.2–28.0K
  of their 34–38K first prompts, 7–15 s each; an API consumer's requests shared ~1.1K of ~1.7K). A request read from the start that shares
  at least a quarter of its prompt with such a snapshot now cuts one extra chunk at the shared length rounded down to 512 tokens and keeps
  a snapshot there; the next conversation with that head resumes from it. Text requests only. `0` = off. `tools/test_daemon_cpu.py` covers
  learning, the rounding, the resume, the quarter rule and the switch off.

- **A short request no longer waits behind a long prompt it was batched with.** With `HIVE_BATCH_PREFILL`, a short request that opened a
  batch round could take a long, lower-priority prompt from the queue into the same round; with a single long job the round runs that
  forward first, and since the short request was already in the round (not in the queue) no layer yield admitted it — its first token came
  after the whole forward (6.9 s in one production case, 2.6–9.3 s in 14 cases over a month). A long queued request now joins a round only
  when every job in it is long too (they share the batched forward) and its priority class is not worse than the round's best; with layer
  yields on, a short one stays queued and is taken at the next yield. Without layer yields short requests join as before. Admission order
  only: per-request forwards and tokens are unchanged. `tools/test_layer_yield_cpu.py` gained the scenario and a negative control (the old rule is detected).

### Qwen3.8-Flash-Next: the NVIDIA FP4-Local checkpoint, and the family tuned against the vLLM fork

- **`nvidia/Qwen3.8-Flash-Next-FP4-Local` loads** ([docs/qwen.md](docs/qwen.md) "NVIDIA FP4-Local checkpoint"): the routed experts' NVFP4
  block scales come in a compressed form (CSF — a 16-row base of E4M3 bytes, 4-bit differences, and `uint32` exceptions), decoded on load
  into the plain E4M3 planes the expert kernels already read; the dense projections are MXFP8 as stored (E4M3 weights, UE8M0 scales per
  32), the n-gram table is NVFP4 (26.8 GiB pinned instead of 47.7), the MTP layer's experts are NVFP4. `safetensors` `U32` tensors are read.
  The CPU oracle reads the same formats (`qwen_check`), so the GPU dumps are still checked token for token. On one RTX PRO 6000 at 450 W the
  quality suite scores 169/177 (the NVFP4 checkpoint: 168), the coding throughput benchmark C1 / C4 / C8 286.5 / 623.0 / 809.0 tok/s and
  prefill 8.1K / 10.0K / 10.1K tok/s at 4K / 16K / 64K tokens; the checkpoint is 95 GiB on disk. Running it in 68 GiB beside another GPU
  process (`HIVE_QWEN_VRAM_MB`) is measured in the same section.
- **`HIVE_QWEN_DENSE_MX` means one thing** — prefill dense GEMMs on the block-scaled FP8 path reading the checkpoint's MXFP8 matrices as
  stored (lossless against the quality gate on FP4-Local). The former meaning on an NVFP4 checkpoint, re-quantizing the INT8 copies, was
  a double loss (166) and is gone. `HIVE_QWEN_DENSE8_SCOPE=head` keeps only the verify head as an INT8 copy. `HIVE_QWEN_DENSE_MX_ROWS`
  (default: prefill chunks only) can take batched verify rows onto the same GEMM; measured and left at its default (docs/qwen.md
  "Explored and not adopted").
- **Prefill and batched decode** ([docs/qwen.md](docs/qwen.md) "Against the FP4-Local vLLM fork"): second-generation W4A16 grouped
  expert kernels for prefill with the combine fused in; four warps per GDN recurrence block; the batched MTP draft chain captured as a
  CUDA graph; verify graphs reused across part splits (the parts read from device memory); the combine-norm fusion kept inside prefills
  unless a layer yield is due; prefill attention over groups of four rows and W4A4 expert prefill are available behind `HIVE_QWEN_QSA_MR`
  and `HIVE_QWEN_MOE_A4` and stay off (both lose points on the quality gate).
- **Images in Qwen conversations reuse the prompt prefix** like text turns (`HIVE_IMAGE_CKPT`, now on in `config/qwen.env`): the M-RoPE
  offset is part of the saved state and image signatures are compared, so a turn that appends a screenshot no longer re-reads the
  conversation. The thinking cap arms after `<think>\n`. A system message in the middle of a conversation (the template allows one only
  at the start) becomes a `[system]` user note that keeps its image parts; an empty one is dropped.
- **`presence_penalty`** (OpenAI semantics, −2..2) for Qwen3.8-Flash-Next: subtracted from the logit of every token already in the
  response, at verify rows too; a greedy request with the penalty reads the full logit row. **Han / kana leakage in Korean answers**
  (docs/qwen.md): an opt-in answer-span token filter (`HIVE_QWEN_TOKEN_MASK` + `hanja_filter` per request), the measurement tools,
  and the finding that no sampling setting changes the rate — the default stays unfiltered.
- **Tools**: the coding throughput benchmark (`tools/bench_coding.py`, adapted under MIT, unique salts per run), a per-run salt for the
  long prompts of `bench_chat.py`, `bench_fn_gemv32` (dense projection kernels at the batched-verify row counts), `HIVE_DAEMON_WRAP`
  (a profiler in front of the daemon), `QWEN_CHECK_FILL`. The FnMx workspace is a `DevBuf`, released and restored by the level-3 sleep;
  request records say whether the token filter was served (`hanja_filter_served`).
- Reviewed against the public material on the family and not adopted, with the numbers: reusing the QSA block selection across MTP
  draft steps (IndexShare — output identical, no gain, acceptance 2.12 → 1.94), a dynamic request-context draft vocabulary (the static
  64K list already covers 99.5 % of Korean answer tokens), an MXFP8 GEMM for batched verify rows (quality 169, C8 803.6 vs 794.5).
  `engine/tests/test_qwen_qsa` has a stale q / k / iq reference (predates these changes); its selection and attention checks pass.

- **An image request no longer waits for a long prefill when the vision encoder is loaded**: at a layer yield the daemon refused every
  request with an image still to encode, because the encoder (loaded lazily, released after two idle minutes) might need its VRAM in the
  middle of the forward. On a production deployment 456 image requests waited more than half a second for admission over three days
  (3.0 ks together; p90 2.0 s for an agent's screen checks behind a background prefill), and 422 of them came within two
  minutes of another image request — the encoder was still on the device. Such a request is now admitted at a layer yield like a text
  one when the family reports the encoder loaded (`vision_loaded`, DeepSeek); a slice and a family without the member keep the old rule.
- **The token cache keeps conversations by tokens** (`HIVE_TOKEN_CACHE_TOKENS`, default 32M; `HIVE_TOKEN_CACHE_SESSIONS` now caps the
  count only when set): with a count of 64, short requests pushed the long conversations out. On a production deployment 140 of 211
  conversations in four hours were under 8K tokens, and 181 of 234 read-ahead requests at 64K+ tokens tokenized their whole prompt (p50
  705 ms) although most had been tokenized before in the same process.

- **Images the daemon already has are not sent again** (`HIVE_IMAGE_HOLD`, on): a conversation with screenshots sent the patches of every
  image on every turn, although the images inside the reused prefix are never encoded again. On a production deployment that was 50–300 MB
  per turn of an agent conversation: send → admitted p50 298 ms at 50–100 MB and 797 ms at 200–300 MB (312 s over two days of interactive
  turns), half of it the transfer and half the daemon hashing every patch byte. Each image now carries a content key; the daemon records the
  hash of the bytes it receives under that key, and the server leaves out the bytes of images the daemon accepted before and that lie in the
  part shared with the conversation's previous request (`held`). A held image the daemon does not know or would have to encode fails the
  request with `images missing` before anything else, and the server sends it again with every image's bytes. Signatures are the same
  values as before, so stored checkpoints and snapshots keep matching.
- **The daemon reads a request's bytes in one go**: the receiver read 64 KiB per `poll` wakeup, which capped a request with images at about
  400 MB/s; it now reads what the socket holds (up to 16 MiB before the other connections get their turn) straight into the request's
  payload, without the extra copy, and scans a long request line for its end only once.

- **`HIVE_PREFILL_PRIORITY_HOLD` (new, off by default)**: a request that is still prefilling holds the decoders of a worse priority class,
  as a decoding one already did. Between the chunks of a prefill the running decoders got `--decode-share` (34 %) of the wall clock and at
  its layer yields another share, whatever their priority — on a production deployment, conversation turns that prefilled while only
  background jobs decoded lost 368 s in five days (39 % of their prefill time; a 78,747-row re-read computed in 13.8 s answered after
  25.9 s). With the switch on those decoders wait until the prefill ends; decoders of the same class or better keep their share.
- **A prompt that ends in an image keeps its shared boundary**: the generation-suffix hints step one token back when the next turn may
  tokenize the last token differently. When the last message ended in an image, that check re-tokenized the image placeholder's text, never
  found the image token, always stepped back into the image and the hint was moved to the image's start — the deepest boundary, so the extra
  cut went there instead of to the shared leading block. On a production deployment every look at a sign-in screen
  ([system rules] [user: fixed line] [user: question + screenshot]) cached 0 (about 5 s to the first token). An image token never merges with
  text, so there is no step back after it, and a generation-suffix hint moved out of an image far from the prompt's end is dropped.
- **A dropped non-streaming request stops (server)**: the API-key check ran as Starlette's `@app.middleware("http")`, and behind it a
  non-streaming request never saw its client disconnect. On a production deployment a batch client gave up after 15 minutes and its request
  went on to generate 982K tokens over two hours; requests a service client had dropped after 300 s stayed queued for 18–100 minutes and
  were computed anyway, holding decode rows. The check is now a plain ASGI middleware (same rules: `HIVE_API_KEY`, `/health` open), so the
  endpoint's disconnect watch sees the client leave and cancels the request as it already did for streams.
- **Boundaries at every leading user block**: a boundary ended only the first user message of a leading run of user messages (a fixed
  block before the conversation). A client that put a short fixed note before a large per-owner block ([system] [user: note]
  [user: index] [user: item]) got a boundary after the note only, and every item re-read the index (production: prefill median 3.9 → 6.8 s).
  Each block of the run now ends a boundary, up to `HINT_LEAD_BLOCKS` (4); the run's last user message is still the question.
- **Read-ahead only where it saves a re-read** (`HIVE_TURN_PRERENDER`): a conversation of one user message (a background job's tool loop)
  shows no earlier turn, and the read-ahead assumed its client drops this turn's reasoning. A client that sends it back then never sent that
  prompt: on a production deployment 33 such read-aheads in five days read 6.6M tokens in the background and none was used (the next prompt
  left each one at its first tool step), one of them holding the GPU for 727 s in front of two jobs. The keep/drop decision now follows
  what the request's earlier turns show, else what the client's (user-agent's) earlier requests showed, else no read-ahead; a read-ahead is
  skipped when the session already holds all but fewer than 4,096 of its tokens (121 of the 141 read-aheads followed by a request were
  such appends); a conversation whose read-ahead did not match is not read ahead again, and a client habit it relied on is forgotten.
- **Large requests reach the daemon in one write (server)**: the API server wrote a request's payload from the event loop, one socket
  buffer (~256 KiB) per loop iteration. An agent conversation that carries 12 screenshots sends 118 MB per turn (~460 iterations), and on a
  production deployment those turns reached the daemon 12–20 s after the server handed them over (p50 16 s over 150 turns; text requests
  0.05 s). A request of 1 MiB or more is now written by a worker thread with one blocking `sendall`, then read back through asyncio — 12-image
  turns 0.50–0.65 s.
- **`HIVE_LAYER_YIELD_SLICE` (new, off by default): every queued request can start during a long prefill**: a request no yield rule admits
  whole (longer than the short and mid rules allow) starts at a layer yield as a sliced prefill — its chunks of at most N rows (and at most
  the rows the runtime parked) run at the following yields, alternating with the paused prefill, and the one left when either finishes
  continues as the main prefill. Requests of the same priority class take turns of about equal length, a better class gets a slice at every
  yield (also during a priority hold), a worse class is not sliced into a better one. A slice is an ordinary chunk of its request; the
  tail-layer skip (C1) is never used before a slice, and a boundary snapshot that skipped the tail layers is resumed only when the first
  slice is in tail mode. Measured on a production deployment: a 24,639-row conversation turn waited 156 s behind a 174K read-ahead, and two
  background jobs timed out (180 s / 300 s) behind a 300K read-ahead held by a decoding request.
- **`HIVE_PRIORITY_SHARED=N` (new, off by default)**: every priority ≤ N is one class — such requests decode together and do not hold one
  another's decode, admission or prefill; priorities above N keep the strict order. Under the strict order an interactive turn at 0 waited for
  the whole of every turn at −1.
- **Image requests whose images lie inside the reusable prefix are admitted at a layer yield (DeepSeek)**: the yield refused every request
  with an image, also when all of them were already in the prefix the daemon resumes from (nothing to encode). Such a request now counts its
  rows like a text request (image signatures are compared as admission compares them); a request with an image still to encode keeps waiting
  (no encoder load in the middle of a long prefill). Families that copy every image to the device at admission keep refusing them.
- **The graph room destroys the older half**: a destroyed graph instance's memory is not returned as free VRAM — the driver keeps it for the
  next instantiation. Five rooms on a production deployment destroyed every graph ("0 kept") and free VRAM did not move; the fall of free VRAM
  did slow from ~38 to ~6 MiB/h after the first (later captures reused the kept memory). A room now destroys the least recently used half
  instead of waiting for free VRAM to rise. (The 450 MiB the earlier entry attributes to graphs is that kept memory, reused rather than leaked.)

- **Image requests no longer take device memory per image at admission (DeepSeek)**: hived copied every image of a request to its own device
  buffer before the prefill, images inside the reused prefix included. A browser conversation sends its screenshots again on every turn
  (9.4–10.7 MiB each); on a production deployment that gives the expert cache all but the reserve (VRAM 100 %), 146 MiB were free with the
  vision encoder loaded, and every turn of that conversation failed with `cudaMalloc(9.4 MiB) failed: out of memory` from 12:51 on (4 failures
  in 3 h). The patches now stay in the request's payload; the encoder uploads one image at a time into its own buffer (sized for the patch
  budget at load, 13.5 MiB at 9,216 patches) right before encoding it, so images the prefix already holds are never uploaded. Other families
  keep their device copy (their runtimes take device patches).
- **A VRAM floor for decode CUDA graphs**: one graph per (layer, rows, attention bucket) stayed for the process lifetime, and each new
  combination of batch size and context length instantiated more — the same deployment lost 450 MiB of its reserve in 12 h (free VRAM with the
  encoder unloaded 2,464 → 2,012 MiB; right after loading it 498 → 136 MiB). Before a new instance, graphs not launched for the longest time
  are destroyed until free VRAM covers `HIVE_GRAPH_VRAM_FLOOR_MB` (128) plus one encoder load while it is unloaded (measured at its first load);
  a destroyed graph is captured again on later use. When destroying every graph does not reach the floor, it waits for another 64 MiB drop
  before trying again. A failed encoder load destroys the graphs and retries once.
- **`HIVE_STAGE_STATUS`: `queued` only behind other requests**: a request started as `queued` until the daemon admitted it, so a client showed
  "waiting for an earlier request" for the whole hand-over even when it ran alone (15–31 s on a 430–460K-token conversation). With nothing
  else in flight it now starts as `prefill` with nothing read yet. The request record adds `t_send` / `t_admit` (handed to the daemon /
  admitted), `prep_ms.before` (body read and parse) and, for image requests, `images` and `image_bytes`.
- **Sampling without top-p or top-k draws from the GPU candidates first**: the device already sends the top 1024 values with the row maximum and the
  full Σexp under the row's temperature. A token is now drawn in two stages — inside the candidates with their share of that sum, otherwise from
  one host pass over the remaining logits (candidate indices skipped) — so the full logits are read only when the draw falls outside the
  candidates. 0.60 → 0.07–0.28 ms per token at V 129,280 (lower when the candidates hold more mass); a production deployment still spent 2.27 ms
  per verify step sampling its rows after the order-free pass below. With min_p, rows whose smallest candidate is already under min_p stay
  inside the candidates; the rest take the full pass. Same distribution (`test_sampler_cpu`: a flat T 0.7 case and three mutants of the new path).
- **`HIVE_MTP_PRIOR`: a family's own acceptance prior for the speculation gate**: the built-in table (0.06 … 0.90, random-token prompts) sits far
  below real text — first-draft acceptance by confidence bucket on a DeepSeek production deployment was 0.34 · 0.49 · 0.69 · 0.87 · 0.96 · 0.98 ·
  1.00 · 1.00 — and the gate learns a bucket only from drafts it verifies, so buckets the prior calls hopeless were never tried. Eight numbers in
  (0, 1] replace the table (anything else keeps it); `config/hive.env` sets DeepSeek's. `test_mtp_gate_cpu` R5.
- **Sampling without top-p or top-k no longer sorts the vocabulary**: with top_p 1.0 (or unset) and no top_k, the 1024 GPU candidates can
  never hold the full probability mass, so every sampled token fell back to building and fully sorting 129K (probability, token) pairs —
  8.5 ms per token on a 16-thread host CPU, against a 17 ms forward. A production deployment whose client sends temperature 1.0 · top_p 1.0
  paid 6.2–9.1 ms per plain decode step and 7.8–16 ms per verify step on the host (0.05–0.6 ms while it ran greedy). That rule needs no
  ordering: min_p keeps exp((l − max)/T) ≥ min_p and the multinomial draw is order-free, so it is now one pass (0.70 ms per token at V 129,280).
  Same distribution (`test_sampler_cpu` adds three no-truncation cases and three mutants of the new path); the token drawn for a given RNG
  state differs.
- **Speculation cost samples skip the cold steps after a prefill (HIVE_MTP_GATE2, and the batch gate)**: on the same production deployment, with
  the fix below, one 7,861-token answer decoded at 100.7 tok/s (speculation on 92 % of the steps), but most requests there decode 150–800
  tokens right after a prefill and ran at 41–50 tok/s. By decision index after a request's start, 5–6-row verifies took 59–64 ms (1st–6th),
  52–55 (7th–10th), ~48.5 (11th–14th) and 45 ms from the 15th on (2-row verifies 34–47 ms early, 21–28 ms later; 135 requests). Those samples
  kept T(2) at 43–44 ms in the table, above the break-even of mid-confidence steps, and a short request ended before the slot was
  re-measured. When a prefill has run (a new prompt, or a layer-yield run of another request), the next 16 decisions keep using the table
  but do not feed it, and re-measurement windows wait for them; a slot that was never measured still takes its first sample. Lossless.
  `test_mtp_gate_cpu` R4 (the previous gate: 85 of 1,700 warm mid-confidence steps with k = 1 in that world; the new one 1,700 of 1,700).
- **A speculation re-measurement no longer trusts its cold first verify (HIVE_MTP_GATE2)**: after the re-measurement above shipped, the same
  DeepSeek production deployment (21 h, 600 W) still speculated on only 22–28 % of its thinking decode steps. Consecutive k = 1 verifies
  after a run of declines took 29.5 / 21.7 / 22.1 / 21.4 ms (median, 1st..4th) against 22.7 ms inside a speculating run (mean 26.5 ms ·
  ordinary step 16.8 ms · break-even 30.2 ms at the measured acceptance) — only the first verify after a pause is cold, and the
  re-measured T(2) took exactly that value, so 69 % of the re-measurements were declined again at once. A re-measurement is now two
  verifies: the first sample is dropped and the next k = 1 verify within 8 decisions enters the table (the daemon drafts for it even while
  the request's backoff pauses). Loss bound: two 2-row verifies per 512 decisions instead of one. `test_mtp_gate_cpu` R3 (the previous rule
  gives 1 of 384 mid-confidence steps k = 1 in that world; the new one 384 of 384).
- **Speculation no longer locks itself out after a cold start (HIVE_MTP_GATE2)**: the first 2-row verifies after a start run cold
  (29.7–79.8 ms while an ordinary step took 46.9 ms, a DeepSeek production deployment, 2026-10-22) and the measured cost of T(2) settled at 50.5 ms. Warm
  2-row verifies take 22–30 ms against a 16–17 ms ordinary step, but at 50.5 ms the gate never chose k = 1 again, so T(2) was never
  re-measured: high-confidence steps kept a larger verify slot fresh, which keeps the "every verify slot stale" re-measurement from firing,
  and the stale-slot rule only covered slots larger than the chosen k. Thinking traffic at temperature 1 (mid confidence, where k = 1
  decides) speculated on 23–29 % of its decode steps instead of ~97 %, and single-stream decode fell from ~80 to ~50 tok/s. A stale T(2)
  beside a fresh larger slot is now re-measured once per kStale window on a step the table would not speculate on, and the daemon drafts
  for that window even when the stale table says speculation cannot pay. Loss bound as the existing re-measurement: one 2-row verify per
  512 decisions. The gate only decides how many drafts are verified — acceptance and sampling are unchanged (`test_mtp_gate_cpu` R2, with
  the trap reproduced on the previous rule). The shared gate serves every family with `HIVE_MTP_GATE2=1`.
- **`tools/bench_chat.py --effort / --temperature`**: the published numbers stay at thinking off and temperature 0 (the defaults); the
  options measure the thinking traffic a chat client sends (e.g. `--effort low --temperature 1.0`), which the gate lockout above did not
  show at the defaults.
- **Where a conversation's cache is, and reading it back from disk ahead of time**: `GET /v1/hive/cache?key=…` answers, per client
  conversation key, whether its reusable state is in VRAM (a pooled sequence), in RAM (host images: prompt checkpoint, last state, archived
  session) or only in the session store on disk, with the tokens that tier can serve and its size; `POST /v1/hive/cache/load` reads a
  stored prompt checkpoint into RAM as an archived session, so the next turn starts with a host restore instead of a disk read. The daemon
  gains `{"op":"where"}` (answered on the socket thread from a published view — never behind a request) and `{"op":"load"}` (read on a
  loader thread at nice +10 with the request path's reader, attached by the engine thread at the top of its loop, in any power state). The
  server keeps conversation key → session in `conv-sessions.json` next to the daemon socket (hashed keys) so the answer survives a restart.
  Nothing else changes: no field of a generate request or response, and the session store's layout and key are untouched
  (`tools/test_cache_where_cpu.py`, `tools/test_cache_server_cpu.py`).
- **The image placeholder written as text no longer fails the request**: a tool result or message that quoted the DeepSeek image
  placeholder (`<｜deepseek_image｜>`) as text made the reference encoding reject the prompt, and since the text stays in the history every
  later turn of that conversation failed with 400 (2026-10-21, a scheduled-job conversation whose tool output held the chat template
  source). The server now puts a zero-width space after the first character of the placeholder wherever it appears as text — content,
  reasoning, tool arguments (also JSON-escaped ones) — so the tokenizer reads it as ordinary text; image blocks still become image tokens,
  and a request without the placeholder in its text is byte-identical (`tools/test_inert_placeholder_ref.py` on the real checkpoint).
- **Long-context indexer kernels adopted**: `HIVE_DECODE_TOPK2` and `HIVE_DECODE_IDXSCORE2` (both bit-identical) are now recommended
  (`1`) for DeepSeek. The 2026-10-01 "no effect" verdict was measured up to 80K context only; at 524K the full-range indexer layers went
  413 → 97 µs and the candidate-pool layer 909 → 245 µs per step (`test_decode_longctx`, 403 cases byte-identical, 4K–524K), and a
  445K-token conversation's decode steps spent 4.78 → 3.20 ms in the indexer stage. `HIVE_TAIL_MIN_ROWS=1` is recommended with them:
  390–758-token follow-up prefills 1.75–2.39 → 1.45–1.72 s (see docs/configuration.md and docs/validation.md).
- **Requests with images read as fast as text and keep their prefix**: one image anywhere in a request made the daemon decide the chunk
  cap and the tail-layer skip for the whole request — every chunk at `--max-chunk` rows with the tail layers on, each one re-streaming the
  non-resident experts. A 572,678-token conversation with screenshots took 35 chunks of 16,384 rows and 226 s (DeepSeek service,
  2026-10-21) where a text prompt runs 98,304-row passes. The cap and the skip are now decided per chunk: only the chunk holding an image
  span follows the single-chunk rule. And the API server prepared such requests on a separate path — the whole prompt tokenized again on
  every turn (1.3–1.6 s at 580–659K tokens), no boundary hints, no read-ahead matching. `MediaTokens` now tokenizes them through the token
  cache and expands each image placeholder by the reference `prepare_vl_inputs` rule, with token offsets that keep every image span whole,
  so they get boundary hints and the divergence fields like text (byte-identical to the old path on the real checkpoint: 300/300 random
  requests, `tools/test_media_tokens_ref.py`; a 276K-token next turn 835 → 47 ms). 128K prompt with an image on a store-less daemon:
  43.9 s → 9.5 s (the text prefix resumed from a boundary snapshot of the previous request).
- **The request record says which message changed**: `msg_diverge` (first changed message, roles, message counts, prefix hashes — no
  content) per conversation key, also for image requests and across a new session key (a changed head), and `restore_ms` for host image
  restores (before, they were counted as queue time).
- **Smaller fixes**: the lazily loaded vision encoder closes the checkpoint shard it opened (926 MiB of RSS); `/health` reports the sleep
  shadows (`dense_host_copy_mib`) and all pinned memory (`cuda_pinned_mib`, `host_images`, `host_segments`), so pinned RAM is fully
  accounted; MTP verify steps lend the elastic expert slots back (a two-chunk prefill followed only by verify steps kept 21 % of the cache
  reclaimed for the whole answer); a restore loads one image instead of the session's and then a deeper shared snapshot; the snapshot pool
  caches only sizes that recur from one save to the next; the session store index drops expired entries as it writes; `HIVE_TAIL_MIN_ROWS`
  (off by default) and `HIVE_HINT_PARALLEL` (off by default) are opt-in.

- **Session RAM accounting no longer slows decoding as conversations pile up**: the host budget total (`host_total`, also the stats'
  `host_session_bytes`) walked every kept image and put every segment into one set to count shared prefixes once. An image is
  thousands of segments (median 5,994, p90 8,466 on the DeepSeek service), and the walk ran on the engine thread once a second while
  decoding and several times per request. After 39 h (1,649 boundary snapshots, 111 evicted sessions) it took 3.1 s of a 13 s profile:
  ~15 ms of idle engine time per decode step, 13–175-token follow-up prefills taking 3–4 s, single-stream decode down to ~24 tok/s.
  A ledger (`hive/host_ledger.h`) now keeps each image's metadata and each segment's holder count and only reads the images that
  appeared or went away since the last pass — the same total (`tests/test_host_ledger_cpu.cpp` checks it against the full walk), no
  image kept alive longer. 2,000 images / 400K segments: 139 ms per walk → 0.3 ms per pass. Its own RAM follows the live segments
  (~117 MB for 3.85M). After the restart the same short request decoded at 76–81 tok/s instead of 42.6, and a 22-token prefill took
  ~200 ms instead of 666.

- **No absurd time left while a prompt is read** (`HIVE_STAGE_STATUS`): a new 92,706-token read that took 24.7 s was shown about
  222 minutes left at 8,037 tokens (DeepSeek service, 2026-10-19). The kept fit had a negative cost at position 0 (a = -0.00037 s,
  b = 1.37e-8): the old check only looked at the chunks' mid positions, and the slope had been bent by 1–8-row tail chunks (4–32 ms
  per token against 0.2–0.3 for whole chunks), by a slower tail-layer chunk after a long one and by reads resuming 98K–300K tokens deep.
  Now a fit is used and kept only if a > 0, b >= 0 and it predicts its chunks' total time within ±50 % (else the read's own average
  speed with the kept slope); chunks under 1,024 tokens stay out of the fit; a read whose reused prefix is over a quarter of its end
  position does not replace the kept fit; `prefill-rate.json` stores the chunks it came from and is ignored at start unless it passes
  the same check (the old file has no chunks and is dropped); and a time left implying a speed 8x below the slowest (or above the
  fastest) whole chunk measured is reported as null, which clients hide. Replaying that day's reads: 23.2 s left at 8,037 tokens
  (22.3 s really left; the old code gave 12,891 s).

- **Gemma prefill GEMM, K split across a thread-block cluster**: the 17–192-row int4 GEMM was bound by L2 traffic (weights re-read per
  16-token block, activations per 64-row block); the default kernel now gives each of the 8 K-split ranks its own block of a cluster, so
  one staged activation tile feeds 128 rows and the weights are read once, and sums the ranks' partials in rank order — outputs
  unchanged, bit for bit (every variant tested against the decode GEMV at 1–200 rows and the model's shapes). Per sliding layer, cold
  L2: 70 rows 385 → 250 µs, 128 rows 520 → 387, 17 rows 209 → 125, 192 rows 711 → 553 (`tests/test_gemma_w4.cu`, 2026-10-19). The
  former kernel stays selectable (`HIVE_GEMMA_GEMM_V=0 … 5`). On the model (`tests/gemma_tail.cpp`, a conversation turn's tail after
  3,000 tokens, medians of 20): 70 rows 26.7 → 19.4 ms, 128 rows 34.9 → 29.4 ms; with the attention change above, the 70-row tail went
  from 28.9 to 19.4 ms. Two served conversations taking turns: first token 27 → 20 ms.

- **Fewer conversations read again** (measured on the DeepSeek service's request log, 2026-10-16 … 19):
  - A long prefill keeps a snapshot at a chunk end every 32,768 tokens (`HIVE_PREFIX_INTERVAL`, `0` = off): turn-end snapshots only
    cover the turns a request was read in, so after a long re-read a change deep in the history re-read everything again (a 280K
    conversation re-read from 0, then a change at 167,322 re-read all 297,628 tokens, ~100 s). No extra chunk, only the copy.
    After a chunk that skipped the tail layers (every full chunk of a long DeepSeek prefill) the snapshot is flagged like a boundary
    snapshot. Measured on the DeepSeek service (72 GB, 98,304-row chunks), a 199,508-token conversation read from the top and then sent
    with a message at ~164K changed: 0 → 98,304 tokens reused, 43.5 → 23.3 s (twice). The session store also kept its 650 conversations
    across both rebuilds of the day (canary KL 5.7e-6).
  - A client's fixed first user message followed by per-room system notices and then the conversation gets boundaries at the end of
    the block and at the end of the notices (only "followed by another user message" counted before). Measured with the DeepSeek
    template and tokenizer on a chat client's first turns: rooms of one person share 19,827–22,778 tokens and the deepest boundary
    went from the system/tools block (9,224–15,720) to the whole shared head. On the service, three rooms of one person in a row:
    the second and third resume 19,806 of 19,813 and 22,757 of 22,764 tokens (6.0 → 0.4–0.5 s).
  - The session store outlives rebuilds: its layout key no longer names the build; a canary state checked at start-up decides whether
    a new build reads the stored images (five rebuilds in one day had each dropped every stored conversation). Runs of one build are
    not bit-identical (CPU-computed experts), so the canary is prefilled twice and the stored one must agree within four times that
    run's own KL noise — measured across two builds: KL 1.35e-6 against a 1e-3 floor, stored conversations kept.
  - Every text request of a family that cannot rewind (DeepSeek) gets a generation-suffix hint at the end of its last message — one
    token earlier when the further message's separator merges with that token — and the daemon cuts every such hint: a request that
    repeats a prompt with a further message (no answer in between) continues there. A background job's second requests re-read
    23–44K tokens each before (1.63M tokens in three days); measured after: 26,120 of 26,138 tokens reused, 8.0 → 0.8 s. Gemma
    rewinds its live state instead and gets no suffix hints (they only left snapshots).
  - Gemma: the KV pool holds four conversations' sliding windows (it was sized for one max-length context, so two voice conversations
    taking turns evicted each other) and the keep margin follows the measured rewind depth (768; p99.5 600 tokens). A session brought
    back from a host image is rewound like a live one. Short prefills (≤ 128 rows) take the split or 16-row-tile attention: a 70-row
    turn tail 49.6 → 24.2 µs per sliding layer, 156.5 → 95.5 µs per full layer.
  - `/health` reads the device again on the publish that ends a sleep or wake (it showed the mid-wake reserve until the idle sweep).

- **The VRAM reserve survives sleep** (DeepSeek under `HIVE_VRAM_LIMIT_MB`): a buffer taken out of the reserve while serving gives its
  room back even when it is freed asleep, and wake refills the reserve. Before, sleep freed the lazily loaded vision encoder without
  that credit, so one sleep with it loaded shrank the reserve from 2,464 to 640 MiB for good and every later image request was refused
  while the encoder loaded. Measured on the service after the fix: two level-3 sleep/wake cycles with the encoder loaded, and the
  encoder (1,792 MiB) loaded again after each wake.
- **Priority reaches prefill**: a request whose priority beats every request being prefilled is admitted at a layer yield of that
  prefill and decodes to the end before it resumes (DeepSeek: a 6K-token conversation turn 3 s into a 60K-token background prefill
  decoded at 42–45 instead of 13–16 tok/s). With `HIVE_PREFIX_FIRST_TURN=seen` the first-turn cut goes to the deepest boundary another
  conversation already sent, so rooms that share a system block but differ after it share that block.
- **Gemma prefill GEMM**: forwards of 17 to 192 rows (a conversation turn's tail, short prompts) run an int4 tensor-core GEMM that keeps
  the decode GEMV's arithmetic bit for bit but stages the activations in shared memory: a 70-row turn tail after 3,000 tokens 42.7 →
  28.9 ms, 128 rows 70.4 → 36.6 ms; outputs unchanged. Qwen3-ASR lowers the per-thread stack limit after its context is created, as
  Qwen3-TTS does (its kernels use no stack; ~210 MiB of VRAM).

- **Gemma 4 12B reads images** ([docs/gemma.md](docs/gemma.md)): the checkpoint's encoder-free vision embedder (~95 MiB) turns 48 × 48
  pixel blocks straight into soft tokens, and the soft tokens of one image attend to each other both ways (`use_bidirectional_attention:
  "vision"`). The server's preprocessing gives the Hugging Face processor's token ids and positions; teacher-forced against the fp32
  oracle on three images 58 / 59 (one near-tie). Text output is bit-identical to before, apart from the end-of-image / end-of-audio
  markers, which are now suppressed as the reference generation does (`suppress_tokens`). `HIVE_GEMMA_VISION=0` leaves the embedder out.

Four models at four VRAM sizes. Every family is measured with the same harness at 96 / 72 / 48 / 32 GB (`HIVE_MODEL`, `HIVE_VRAM_GB`;
smaller cards reproduced with the engine's VRAM limit) — the table is in the [README](README.md#performance-by-vram-size).

- **Three new families for a real-time voice assistant**, all measured against the servers they replace with those servers' own client
  harnesses on the same card:
  - **Gemma 4 12B** (`hived_gemma`, [docs/gemma.md](docs/gemma.md)) — int4 QAT weights, paged fp8 KV whose sliding-window pages are
    released behind the window (and moved to mapped host memory when the pool is full), the Frozen-KV MTP assistant as the drafter,
    tool calls streamed as they are generated. First token p50 42 ms, first sentence 96 ms, 303 tok/s (the reference server: 69 ms,
    179 ms, 181 tok/s), same tool-call and delegation accuracy.
  - **Qwen3-ASR 1.7B** (`libhive_qasr.so` + `server/speech/asr_server.py`, [docs/qasr.md](docs/qasr.md)) — `/generate` with forced or
    auto-detected language: p50 72 ms, CER 0.0054 (the reference server: 152 ms, 0.0067), 4.8 GB.
  - **Qwen3-TTS 12 Hz 1.7B CustomVoice** (`libhive_qtts.so` + `server/speech/tts_server.py`, [docs/qtts.md](docs/qtts.md)) — streaming
    WebSocket speech: first audio chunk p50 25 ms, real-time factor 0.069 (the reference server: 163 ms, 0.33), 4.0 GB.
  The three run beside DeepSeek at 72 GB on one 96 GB card, each under its own `HIVE_VRAM_LIMIT_MB`.
- **The VRAM limit holds while serving (DeepSeek)**: with `HIVE_VRAM_LIMIT_MB`, the ballast that emulates the smaller card goes back
  to the card at ready and the headroom left inside the limit becomes a reserve; runtime allocations come out of it and are refused past
  it, so the daemon stays at its limit beside another process instead of taking the memory that process frees, and the other process
  keeps room to grow. GLM, Qwen and Q27 keep the ballast as before (they size growth from the device's free memory).
- Fixed: a refused device allocation aborted the daemon and every open conversation with it; it now fails only its request
  (`DeviceOutOfMemory`), for all four families.
- **A thinking cut no longer spreads** (`HIVE_CUT_LEAK_STRIP`, off by default): when the thinking cap cuts a response, the model often
  writes its unfinished reasoning as text in front of the tool call, and once that text is in the history the next answers copy it.
  How the thinking is closed made no difference (exit phrase or none, other phrases, closing at a newline or sentence end, a wrap-up
  phrase before the cap: 47-58 % of the answers began with such a preamble in a Korean DeepSeek-V4.1-Flash agent room); leaving those
  preambles out of what the model sees did (49 % → 2 %). The server keeps a fingerprint of each such content (on disk) and renders it
  as empty on later requests; the client's history is unchanged. The fingerprint ignores whitespace and think tags (a model that
  closes its thinking again in the content leaves a stray `</think>` that clients drop before sending the history back).
- **Conversations survive a restart** (`HIVE_SESSION_STORE`): prompt checkpoints and boundary snapshots are written to disk as they are
  made (increments only, on a writer thread, atomic files with length and hash checks) and read back when a request needs a conversation
  the daemon no longer holds — an engine restart or a model switch no longer means re-reading every long conversation once.
- **The next turn starts where the user writes** (`HIVE_TURN_PRERENDER`): after an answer, the server reads the conversation ahead in the
  form its next request will have (this turn's reasoning removed), so a new user message no longer re-reads the whole last turn.
- **Re-read per conversation** (`tools/reread_report.py`, a section of the daily report): the server records, for each follow-up
  request, the length of the conversation's previous prompt and how much of it the new prompt keeps (`prev_prompt_tokens`,
  `diverge_at`); with the engine's reused prefix this splits every token read a second time into a client rewrite (an earlier
  message changed) or an engine loss (the conversation's state was gone, or no snapshot close to where it changed), per conversation,
  next to what reading ahead cost, how many read-aheads failed and which next turns did not match their read-ahead (and where).
- Fixed: read-ahead tasks were only weakly referenced and about one in five was garbage-collected before it finished (logged as
  `Task was destroyed but it is pending` / `aclose(): asynchronous generator is already running`, no snapshot made); with a client
  filter (`HIVE_REPORT_CLIENTS`) the daily report dropped every read-ahead and showed 0; a turn with both a client rewrite and an
  engine part was counted whole under the engine.
- **GLM keeps earlier reasoning** a client sends back (the official template's `clear_thinking` default; `HIVE_GLM_CLEAR_THINKING=1` = before).
- **Reading progress inside a chunk** (`HIVE_STAGE_PROGRESS_MS`, default 1000): requests that asked for stages now get how much is read
  about once a second while a prefill forward runs its layers, not only after each chunk — a long prompt no longer sits at 0 % for a
  whole chunk (about 25 s on GLM, 20 s on DeepSeek, 9 s on Qwen3.8-Flash-Next). Taken at the layer boundaries the engine already
  visits — on the GPU as what the GPU has executed (an event per layer boundary, queried without waiting), and on Qwen3.8-Flash-Next
  across the sub-forwards a chunk is split into (one clock read and one event record per layer, no GPU synchronization; independent
  of `HIVE_LAYER_YIELD`). Measured on all four models: updates every 1-1.5 s (the longest gap 3.5-5.5 s, at the first layer of a
  chunk), the same read time as before, and the predicted end within -8 % to +5 % once a request has read a few chunks (in-chunk
  points only move the shown progress; the time left is fitted to whole chunks and keeps the last long read's fit until a request's
  own chunks span a quarter of the read).
- **Reading progress with a time left** (`HIVE_STAGE_STATUS`): while a prompt is read, the request stage also gives the measured read
  rate, the seconds left and whether the server already served the conversation, so a client can show "43% · about 1 min 23 s left"
  instead of a bare spinner during a long first read (380K tokens took 138 s on GLM). The estimate is the engine's own: a cost per token that grows with
  the position, fitted to the chunks read (measured on all four models, the predicted end at half read is within 2-8 % of the real one;
  the last chunk's rate alone was 20 % short on the 27B model, whose speed falls ~4x over 227K tokens).
- **The turn after a long re-read resumes** (all families, [docs/performance.md](docs/performance.md) step 33): a conversation re-read
  from the top (its head changed, or the daemon lost the state) now keeps a boundary snapshot — decided in the daemon on its own evidence
  (`"history"` from the server, at least one prefill chunk before the deepest boundary) and flagged by the server's tail tracker — so the
  next user message (reasoning templates drop the last turn's thinking) resumes instead of re-reading everything again. The prompt
  checkpoint shares the snapshot's rows, a reset releases checkpoints the conversation moved away from, Qwen's generation-suffix hint sits
  one token before the end (`<think>\n` merges into `\n\n`), and segmented 27B images load without joining. Next turn after a re-read:
  GLM 54 → 4.8 s, Flash-Next 29 → 1.0 s, 27B 81 → 6.0 s (and 27B after a 62K turn 15.4 → 1.2 s). `tools/reread_check.py` reproduces it.
- **GLM-5.3-Flash at 72 / 48 / 32 GB** ([docs/glm.md](docs/glm.md#smaller-vram-budgets)): the layer-major prefill span is lowered to what
  the expert-cache tail can lend (`GlmEngine::layer_major_span`) instead of failing; `HIVE_GLM_PREFILL_ROWBLOCK` bounds the per-expert
  prefill scratch, so the 64K prompt runs in one pass (64K first token 20.2 / 20.9 / 22.0 / 28.2 → 16.2 / 16.3 / 16.4 / 22.4 s at
  96 / 72 / 48 / 32 GB); `HIVE_GLM_MTP_LEND` lends the NextN layer's 6.75 GiB of experts to the expert cache while several streams decode;
  `HIVE_GLM_CPU_CHUNKS` balances the CPU expert workers. Profiles: `--max-chunk 8192`, `HIVE_GLM_KV_BASE=4096`, reserve 1500 MiB,
  single-stream MTP. c1 / c8 at 48 GB 48.1 / 57.2 → 53.3 / 77.8 tok/s, at 32 GB 34.5 / 36.2 → 34.9 / 50.9.
- **Qwen3.8-Flash-Next with a partial expert cache** ([docs/qwen.md](docs/qwen.md)): decode / verify stay on the device — non-resident
  experts read over PCIe from pinned memory while at least 60 % are resident (`HIVE_QWEN_MAPPED_ROUTE`), below that computed by the CPU
  in CUDA-graph host nodes (`HIVE_QWEN_HYBRID_ROUTE`, `HIVE_QWEN_HYB_PCIE`); captured graphs capped under a budget
  (`HIVE_QWEN_GRAPH_CAP`, `HIVE_QWEN_GRAPH_ROWS`). c1 at 72 / 48 / 32 GB 153.6 / 80.5 / 79.0 → 163.6 / 132.7 / 87.8 tok/s.
- **Qwen3.8-27B under a budget** ([docs/q27.md](docs/q27.md#vram-budget-and-the-kv-tier)): placement counts every device allocation,
  the drafter is placed first, and the KV tier keeps KV in VRAM while the budget lasts and in pinned host memory beyond it (same kernels,
  same values), so 262K context works at 32 GB at the all-GPU decode speed: growable host ranges, pinned ahead of use, and a prefetched
  staging copy for prefill attention (32 GB: 32K / 64K first token 7.2 / 21.0 → 4.6 / 11.8 s). New switches `HIVE_Q27_KV_TIER`,
  `HIVE_Q27_KV_PLAN`, `HIVE_Q27_KV_HOST_*`, `HIVE_Q27_STAGE_PREFETCH`, `HIVE_Q27_DRAFTER_FIRST`, `HIVE_Q27_HEAD_FIRST`,
  `HIVE_Q27_EMB_MAPPED`, `HIVE_Q27_W4_PARTIAL` (off), `HIVE_Q27_KV_TIER_MIN_MB`, `HIVE_Q27_LOAD_SLACK_MB` and diagnostics.
- **CPU expert kernels** (bit-identical): NVFP4 v2 (`HIVE_CPU_NVFP4_V2`, GLM / Flash-Next misses and CPU daemons) and register
  accumulators for the MXFP4 multi-row kernel (`HIVE_CPU_E2M1_REG`, DeepSeek); pool microbenchmarks in `engine/tests/bench_*_pool_cpu.cpp`.
- **Session images** of every family are freed off the engine thread (`hive/image_reaper.h`); `HIVE_HOST_SESSION_MB` is set for
  DeepSeek and the 27B as well and scaled down on hosts with less RAM.
- **1M-token context measured** for DeepSeek-V4.1-Flash and GLM-5.3-Flash at 96 and 48 GB (`HIVE_MAX_CTX=1048576`, no other change):
  short chat unchanged, ~1M-token prompt 335–470 s to the first token, the next turn of a 1M conversation about 4 s with the session
  kept ([README](README.md#reference-1m-token-context-glm-53-flash-deepseek-v41-flash)).
- **Two models on one card**: `HIVE_VRAM_BALLAST_RELEASE=1` frees the VRAM-limit ballast just before ready (startup sizing unchanged), and
  `HIVE_START_WAIT_OTHERS=0` lets `hive-start.sh` start beside another running daemon ([README](README.md#reference-two-models-on-one-card)).
- **Fix (27B):** a repeated long prompt on a reduced-VRAM 27B could crash during session restore — the KV reclaim could pick the session
  being restored. A session is now protected from the reclaim from the moment its sequence is taken until its admission job ends.
- **Fix (GLM):** long conversations could drain the expert cache to 0 slots and then fail a new request with `no VRAM for the KV
  cache` (48 GB, 1M context: 256K, 512K and 128K prompts in distinct conversations). Idle conversations kept the KV their sequence had
  grown (the GLM runtime had neither `trim_seq` nor hived's KV reclaim hook). KV growth now moves the least recently used idle
  conversation that holds KV to a host image before any cache slot is lent, LRU evictions and `/flush_cache` trim GLM sequences, and an
  evicted conversation continues from its image ([docs/glm.md](docs/glm.md#context-and-kv-memory)). hived skips idle sessions whose
  trim would free nothing (`kv_reclaimable`); `tools/test_kv_reclaim_cpu.py` covers the hook on the real hived.cpp.
- **Shared prefix for a leading user block**: clients that send fixed instructions as the first user message, followed by the user's
  turn, now get a boundary at the end of that block too (`boundary_hints`), so new conversations resume the whole shared head instead
  of only the system/tools block. hived logs a reset of a conversation revived from the host archive (it printed nothing) with its
  common prefix, and says why the deepest shared snapshot matching a reset prompt's head was not used.
- **Faster GLM prompt reads** (`HIVE_GLM_PREFILL_BALANCE`, on in `config/glm.env`): the CPU takes prefill experts until its share meets
  the GPU's transfer time instead of only those cheaper than one copy, so fewer experts cross PCIe (−20…−30 %). Time to first token at
  96 GB: 1.9K 3.90 → 3.17 s, 3.6K 4.84 → 4.11, 7.5K 5.98 → 5.37, 16K 7.44 → 6.98 s; decode unchanged.
- **Fix (launcher):** with `HIVE_MODEL` the launcher wrote the size profile's name (e.g. `glm-96`) into `HIVE_PROFILE`, the engines' timing
  switch, so `HIVE_PROFILE=N` never reached a daemon started that way. The name is now `HIVE_PROFILE_NAME`.
- **Fix (DeepSeek CPU daemon):** an empty `HIVE_DS_CPU_TAIL` skipped the daemon's decoder-tail default while the engine ignored the
  empty value; empty now means unset in both places. The CPU suite's option audit is clean again (the GLM / Flash-Next CPU daemons'
  `HIVE_*_MTP_K` test and the 27B `HIVE_Q27_TIMING` interval parse were flagged only by the audit's line matching).
- `tools/bench_chat.py --long-timeout` (cap a long prompt's first token; the VRAM-size table uses 600 s).

New families ([docs/qwen.md](docs/qwen.md), [docs/q27.md](docs/q27.md)): **Qwen3.8-Flash-Next** (`model_type` `qwen4_exp`, NVIDIA NVFP4
checkpoint) as `hived_qwen` — Gated DeltaNet and QSA sparse-attention kernels, gated-residual hyper-connections, the PLE n-gram table in
pinned RAM or read from the SSD (`HIVE_QWEN_PLE`), MTP drafting, the vision encoder, a startup VRAM budget (`HIVE_QWEN_VRAM_MB`), and
device-side expert routing; **Qwen3.8-27B** as `hived_q27` with the DFlash2 drafter; CPU-only daemons for all four families. The GLM
expert store is now built from a model-independent `ExpertSpec` (GLM behaviour unchanged). Server: `server/families/qwen.py`, `server/families/q27.py`; oracles:
`oracle/qwen4_oracle.py`, `oracle/q27_oracle.py`.

Real-chat benchmark (`tools/bench_chat.py`, 2026-10-09, one run each, GPU at 600 W and capped at 300 W; [docs/benchmarks.md](docs/benchmarks.md)):

| | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
| --- | --- | --- |
| Decode, 1 / 2 / 4 / 8 / 16 / 32 streams (total), 600 W | 80.7 / 106.4 / 125.0 / 172.8 / 171.6 / 176.9 tok/s | 68.1 / 86.5 / 103.5 / 129.0 / 127.4 / 128.9 tok/s |
| The same, 300 W cap | 82.9 / 99.9 / 115.8 / 157.9 / 160.8 / 163.1 tok/s | 69.4 / 85.6 / 102.5 / 129.3 / 129.8 / 130.5 tok/s |
| Time to first token, 17K / 42K / 54K prompt, 600 W | 4.90 / 7.49 / 9.59 s | 7.21 / 11.31 / 13.74 s |
| The same, 300 W cap | 6.56 / 11.00 / 13.66 s | 8.17 / 15.25 / 18.90 s |

DeepSeek ([docs/performance.md](docs/performance.md), steps 29–32):
- Intra-layer yields (`HIVE_LAYER_YIELD_INTRA`, on in `config/hive.env`): decode-only yield points inside a layer of a long
  prefill (embedding units, unit / tile fronts, before the expert pass, indexer row batches), with the paused prefill's staging
  records held and its shared buffers parked. Bit-identical prompt logits and state on the GPU check. 85K prompt with a decoder:
  decoder tokens during the prompt 57 → 106–132, longest gap 1.86 → 1.16–1.49 s; the long prompt's first token +8–10 %.
- Batched speculation (`HIVE_MTP_BATCH`) re-measured on the current build and turned on: c2 88 → 100 tok/s (+13 %), first token
  median c2 0.5 → 0.25 s and c4 0.72 → 0.27 s, c4 / c8 throughput unchanged. The daemon op `{"op":"set","mtp_batch":N}` switches it
  at run time (used for the interleaved A/B).
- Short-prefill DMA band (`HIVE_DMA_BAND_SHORT=1.05`): the adaptive CPU / DMA share of short prefills now settles within 5 % instead of
  20 %; `[prefill-prof]` logs the experts sent to the CPU / DMA and the pre-copies used / wasted.
- Fix: a decode step that failed inside a layer yield could leave a deferred expert batch that the next short-path layer of the
  paused prefill would have added to its hidden state; deferred work is flushed before the prefill resumes and dropped after a host error.

Server: boundary-hint probe renders are kept per conversation (`HIVE_HINT_CACHE`) — a turn renders the template 4 times instead of
about 12; 156K-token conversation 29.1 → 12.2 ms per turn (CPU), hints identical.

DeepSeek (steps 22–23):
- Decode kernels: the fused expert kernel loads its activations a stage ahead, and the head reads each vocabulary row once for all
  rows of a step (`HIVE_HEAD_ROWS`) — both bit-identical; interleaved with the previous build c1 83.9 → 86.0 tok/s, c8 171.4 → 173.7.
- Layer yields also admit a request of up to 16K rows when it is at most half of what the paused prefill still has to do
  (`HIVE_LAYER_YIELD_MID`); its own prefill yields once more for decode steps. A 12K request behind an 85K prefill: 14.6 → 4.4 s to
  the first token.
- Rejected after measurement: a lower promotion threshold for the `seq` cache policy (c1 −2.5 to −4 %), and committing paced
  promotions one step head later (c4 and decode after a 54K prompt lower in both runs).
- `[decode-host]` gives the step-head promotion commit wait (`promo wait … ms/step`).

DeepSeek configuration: layer yields every 150 ms with a 0.2 decode share (were 500 ms / 0.05) — a streaming answer during a
background prefill stalled at most 0.42 s instead of 0.74 s; the overlapped prefill pays 349 → 469 ms per 1K tokens.

Server and daemon (both families):
- Fix: with reasoning on, every follow-up DeepSeek turn re-read most of the conversation — the prompt ends in `<think>`
  while the next turn renders the answer as `</think>…`, so the prompt-end checkpoint never matched. The server now sends
  a generation-suffix hint (found by rendering, no template knowledge) and the daemon cuts that tail of a few tokens for
  free. 35–45K-token conversation, effort low: 300-token turns 2.98 → 1.43 s, 1000-token turns 3.57 → 1.96 s.
- Conversation keys: `prompt_cache_key`, `session_id`, `X-Session-ID` or `user` are mixed into the session key, so
  conversations with an identical head (fixed instructions as the first user message) no longer share one session.
- Request priority: vLLM `priority` / OpenAI `service_tier`. Only the best priority among the running requests steps;
  the queue admits by priority. A conversation overlapping a background answer: 8.64 → 5.11 s.
- The token cache reuses the kept prompt with the longest common prefix when a conversation's key is new (154K tokens:
  285 → 8 ms).

- Fix: a boundary hint stopped one token too far when the next message began with the same character as the template's next
  text (for example a context block `<info-msg>` placed before the user's message, against `<｜Assistant｜>`), so the saved
  snapshot never matched the next turn and every follow-up turn prefilled the whole conversation. Hints now stop where the next
  content starts. Measured on DeepSeek (26K-token conversation with such a block): the next turn's first request 0 → 23,287
  tokens reused, prefill 6.9 → 2.2 s.
- `HIVE_PREFIX_ADAPTIVE` also saves a boundary for a conversation with earlier turns seen for the first time (after a restart),
  so its second turn there resumes instead of prefilling everything.

GLM ([docs/glm.md](docs/glm.md), steps 17–21):
- Fix: tool-call arguments typed `string` in the request's schema are kept as written. The parser decoded every argument as
  JSON, so a job id `3e382151` became `inf` (and the arguments `{"job_id": Infinity}`, which is not JSON), `0123` became 123.
  Untyped arguments still decode as JSON, but NaN / Infinity and non-finite numbers stay text; the arguments are always valid JSON.
- The request log records `tool_args_invalid` when a tool call's arguments are not readable JSON (both families; the call is
  sent unchanged) — DeepSeek copies values marked `string="false"` as written.
- Layer yields inside a prefill (short requests served, decoders keep stepping): short request 14.0 → 0.65 s, decoder stall 14.4 → 1.6 s.
- 8 sequences per decode step and batched MTP verify by default: c2 66.6 → 79.5, c8 93.2 → 125.7 tok/s.
- Promotion victims sorted once per step instead of a scan of every slot per used expert (the host held the GPU idle 1.88 ms per
  verify step): c1 67.3 → 70.4, c4 88.1 → 96.6 tok/s.
- CPU-expert chunks sized to the worker count (`HIVE_GLM_CPU_ADAPT`, CPU phase 70 → 81 GB/s); logits into a pinned buffer.
- Early routing on the fast decode path (`HIVE_GLM_EARLY_ROUTE`, the DeepSeek post-and-gate code): output identical; c4 95.3 → 99.4,
  c2 86.7 → 85.2 tok/s.
- Monitoring lines in the DeepSeek formats (`HIVE_TRACE_CACHE`, `HIVE_PROFILE`): `[cache]`, `[profile]`, `[decode-host]` (GPU idle
  by cause, deferral wait) and `[early-route]`, read by `tools/hive_monitor.py`.

Tools: `tests/bench_moe_lowm.cu` (low-row expert launch timing), `tests/test_head_rows.cu` (head kernel bit comparison).

## v0.1.0 (first public release)

Eke Hive runs two mixture-of-experts models on one 96 GB Blackwell GPU, with the routed experts in host RAM:

- **DeepSeek-V4.1-Flash** (original MXFP4/FP8 checkpoint, text and images; optionally the Engram tables on NVMe) — the main model;
- **GLM-5.3-Flash** (NVIDIA NVFP4 checkpoint plus Z.ai's FP8 attention and shared-expert tensors; text, images and video).

One daemon serves one of the two at a time; switching restarts it with the other configuration (`config/hive.env`,
`config/glm.env`). HTTP API (OpenAI chat and Anthropic messages, streaming, tool calls, images, reasoning effort and budget),
sleep/wake, prompt-state reuse across turns, 262,144-token context on both.

Measured on the reference machine with the real-chat benchmark (`tools/bench_chat.py`; [docs/benchmarks.md](docs/benchmarks.md)):

| | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
| --- | --- | --- |
| Decode, 1 / 4 / 8 streams (total) | 76.9 / 124.0 / 173.0 tok/s | 65.2 / 89.3 / 88.8 tok/s |
| Time to first token, 17K / 42K / 54K prompt | 4.9 / 7.5 / 9.6 s | 7.2 / 11.6 / 13.7 s |
| Quality suite (bundled) | 175 / 179 | 158 / 163 |
| Sleep / wake (level 3, a 120K conversation open) | 0.7 s / 3.2 s | 3.8 s / 3.0 s |
| Cold start to ready | 88 s | 95 s |

What is in this release (the DeepSeek optimisation steps are numbered in [docs/performance.md](docs/performance.md); the GLM
path is described in [docs/glm.md](docs/glm.md)):

- Expert placement: VRAM cache of the hottest experts with score-based promotion, CPU experts computed in place,
  PCIe streaming for prefill, elastic cache slots lent to long prefills.
- Routing that knows the cache: cache-aware routing (`HIVE_CACHE_PRIOR`) and expert deferral on both models.
- Decode path: fused kernels, early routing, speculative decoding with each checkpoint's own draft layer (lossless),
  batched decode (8 streams on DeepSeek, 4 on GLM).
- Prefill path: chunked and batched prefill, prompt checkpoints, prefix sharing with boundary snapshots, layer
  yields so that short requests and running decoders are not blocked by a long prefill.
- GLM: KV memory and expert-cache slots that grow with use up to the 262K context, and the checkpoint's vision encoder on the GPU
  for images and video.
- Operations: `/flush_cache`, `/release_memory_occupation` and `/resume_memory_occupation` (sleep/wake), optional API
  key and request-size limit, a log monitor and a daily report, the benchmark drivers, a CPU-only test suite that runs
  without the GPU, and a LiteLLM guide ([docs/litellm.md](docs/litellm.md)).

Known limits are listed in [docs/limitations.md](docs/limitations.md); other models and other GPU families are not supported.
