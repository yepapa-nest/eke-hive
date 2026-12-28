#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
# No GPU, model loading, service launch/restart, or SSH.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Shared, content-hashed object cache for the fake-CUDA builds below (removed on exit).
HIVE_TEST_BUILD_DIR=${HIVE_TEST_BUILD_DIR:-$(mktemp -d -t hive-cpu-objs-XXXXXX)}; export HIVE_TEST_BUILD_DIR
trap 'rm -rf "$HIVE_TEST_BUILD_DIR"' EXIT
python3 tools/test_cache_cpu.py
python3 tools/test_cache_replay_cpu.py
python3 tools/test_session_evict_cpu.py
python3 tools/test_session_drop_cpu.py
python3 tools/test_host_cpu.py
T=$(mktemp -d)/host_ledger; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_host_ledger_cpu.cpp -o "$T" && "$T"  # hived host_total ledger == full deduplicating walk (shared prefixes, repeats, drops, address reuse), no image kept alive, pass cost
T=$(mktemp -d)/store_index; g++ -std=c++20 -O1 -pthread -Iengine/include -Iengine/third_party engine/tests/test_session_store_index_cpu.cpp -o "$T" && "$T" > /dev/null  # session store index: bounded by the live segments under random writes/releases, live entries never dropped
T=$(mktemp -d)/store_evict; g++ -std=c++20 -O1 -pthread -Iengine/include -Iengine/third_party engine/tests/test_session_store_evict_cpu.cpp -o "$T" && "$T"  # session store budget: running pack reference counts == a full recount (reopen), disk == index, least recently used goes first, write time independent of the entry count
T=$(mktemp -d)/grouped_plan; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_grouped_plan_cpu.cpp -o "$T" && "$T"  # grouped prefill plan (slot/release invariants)
T=$(mktemp -d)/prefill_split; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_prefill_split_cpu.cpp -o "$T" && "$T"  # HIVE_PREFILL_SPLIT=balance cost model (cold start, limits, convergence)
T=$(mktemp -d)/decode_split; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_decode_split_cpu.cpp -o "$T" && "$T"  # HIVE_DECODE_SPLIT=balance cost model (table, cold start, verify back-off, exhaustive minimum, synthetic world)
T=$(mktemp -d)/bench_expert_cpu; g++ -std=c++20 -O3 -mavx2 -mfma -mf16c -pthread -Itools/cpu_fake/include -Iengine/include engine/tests/bench_expert_cpu.cpp engine/src/cpu/expert_cpu.cpp -o "$T" && "$T" --quick  # HIVE_CPU_GEMV2 _v2 == _ref bitwise (timing: bench_expert_cpu without arguments; pool: tools/bench_pool_cpu.py)
T=$(mktemp -d)/mtp_gate; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_mtp_gate_cpu.cpp -o "$T" && "$T"  # HIVE_MTP_GATE2 gate (table, interpolation, freshness, exhaustive k, trap reproduction, learning, back-off, synthetic world); batch re-measurement and first-use samples (trap + negative control of the old rule)
T=$(mktemp -d)/verify_rows; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_verify_rows_cpu.cpp -o "$T" && "$T"  # HIVE_MTP_VERIFY2/BATCH verify-row design (table formulas = verify_rows.h, sequential comparison, future independence, continuation after rollback, multi-step batch schedule == sequence alone, 7 negative controls)
T=$(mktemp -d)/short_prefill; g++ -std=c++20 -O1 -Iengine/include engine/tests/test_short_prefill_cpu.cpp -o "$T" && "$T"  # short-prefill decision formulas (TAIL_SHORT, PREFETCH_SCALE, SHORT_ADAPT — off = baseline candidates/kinds) + runtime.cpp text contracts
python3 tools/test_validation_cpu.py
python3 tools/test_server_cpu.py
python3 tools/test_glm_family_cpu.py  # GLM family: effort mapping, unset = high, HIVE_GLM_NOTHINK
python3 tools/test_qwen_family_cpu.py  # Qwen3.8-Flash-Next family: effort mapping, tool-call parsing, stop ids, image/video preprocessing and spans
python3 tools/test_qwen4_family_cpu.py  # Qwen4-35B-A3B family: effort mapping (off/low/high/xhigh), preserve_thinking, tool-call parsing, stop ids
python3 tools/test_qwen_engine_contracts_cpu.py  # Qwen engine text contracts (the engine itself needs CUDA): per-forward members saved across a layer yield, scoring under a graph's context cap, draft graph key without a sequence pointer, PLE block sync in the layer-major prefill
python3 tools/test_glm_experts_step_cpu.py  # GlmExperts (GLM / Qwen expert cache) step bookkeeping sliced from glm_experts.cpp: after_step == its eager definition (random worlds), warm start with promotions in flight, 2 negative controls, text contracts
python3 tools/test_gemma_family_cpu.py  # Gemma 4 family: thinking mapping, template (tool-response branch), tool-call / thought-channel parsing, stop ids, defaults
python3 tools/test_ml5_cpu.py  # Mistral Large 5 family: Tekken v15 tokenizer, chat template, thinking/tool parsing, Pixtral image patchify
python3 tools/test_glimmer_cpu.py  # Muse Glimmer 1.5 family: effort mapping, chat template, atem tool-call parsing, stop ids, ViT-G/14 image grid/patchify, launcher dry-run
T=$(mktemp -d)/hy4_int4; g++ -std=c++20 -O2 -Iengine/include -Iengine/third_party engine/tests/test_hy4_int4_cpu.cpp -o "$T" && "$T"  # Hy4.1-flash-INT4: uint4b8 bit-exact unpack, INT4 layout geometry, DFly2.1 config parsing
python3 tools/test_qasr_frontend_cpu.py  # Qwen3-ASR front end: audio token count, WAV decoding, log-mel vs the reference extractor (when transformers is installed)
python3 tools/test_qtts_server_cpu.py  # Qwen3-TTS server: /ws/speak protocol, barge-in, queueing, /health, voice / language resolution (fake engine)
python3 tools/test_decision_cpu.py  # Gemma 4 NVFP4 System One decision engine: protocol validation, block/branch tokenization, wire framing, image patchify, readout formatting
T=$(mktemp -d)/qwen_ple; g++ -std=c++20 -O1 -Itools/cpu_fake/include -Iengine/include -Iengine/third_party engine/tests/test_qwen_ple_cpu.cpp -DHIVE_SOURCE_DIR_HINT="\"$ROOT/engine\"" -o "$T" && "$T"  # PLE n-gram hash == oracle vectors, split == whole
python3 tools/test_qwen_ple_ssd_cpu.py  # HIVE_QWEN_PLE=ssd: single-file and multi-file FP8 shard reader == RAM byte for byte (head_dim 128/160)
python3 tools/test_qwen_ple_shared_cpu.py  # HIVE_QWEN_PLE_SHARED=1: multi-process shared RAM PLE table publish/attach byte-identical (fp8 + nvfp4)
python3 tools/test_qwen_kv_fp8_cpu.py  # HIVE_QWEN_KV_FP8: QSA E4M3 + per-64 FP32-scale layout, source contracts, and attention numerical fidelity
python3 tools/test_suffix_draft_cpu.py  # HIVE_SUFFIX_DRAFT: exact suffix drafter match/tie-break/latency checks
T=$(mktemp -d)/eagle3_spec; g++ -std=c++20 -O2 -Iengine/include engine/tests/test_eagle3_spec_cpu.cpp -o "$T" && "$T"  # EAGLE-3 multi-layer tap spec, d2t mapping, conditioned tree builder, V5Drafter::draft_multi
python3 tools/distill_eagle3_drafter.py --self-test  # EAGLE-3 TTT distillation CLI metadata & synthetic KL rollout check
python3 tools/test_loop_guard_cpu.py  # HIVE_LOOP_GUARD: exact periodic repetition loop detector, thinking escape, stop, and non-trigger checks
python3 tools/test_json_mask_cpu.py  # response_format json_object / json_schema: RFC 8259 streaming PDA + schema + thinking span checks
T=$(mktemp -d)/ckpt_quant; g++ -std=c++20 -O1 -pthread -Iengine/include -Iengine/third_party engine/tests/test_ckpt_quant_cpu.cpp engine/src/ckpt_quant.cpp engine/src/safetensors.cpp -o "$T" && "$T"  # CSF, MXFP8, NVFP4 and block FP8 expansion
T=$(mktemp -d)/csf32; g++ -std=c++20 -O1 -pthread -Iengine/include -Iengine/third_party engine/tests/test_csf32_cpu.cpp engine/src/ckpt_quant.cpp engine/src/safetensors.cpp -o "$T" && "$T"  # GLM FP4-Local pages, exceptions, odd columns and unaligned streams
if [[ -n "${HIVE_CSF32_REFERENCE:-}" ]]; then python3 tools/test_csf32_reference.py --reference "$HIVE_CSF32_REFERENCE" --binary "$T"; fi
python3 tools/test_mxfp8_split_cpu.py  # exact BF16 activation splitting and fallback coverage; numpy only
T=$(mktemp -d)/token_mask; g++ -std=c++20 -O2 -Iengine/include engine/tests/test_token_mask_cpu.cpp -o "$T" && "$T"  # answer-span token filter: thinking-span state, verify-row flags, masked sampler = renormalized rule (4 configs) + negative control
python3 tools/test_cjk_mask_cpu.py  # answer-span filter lists (tools/build_cjk_mask.py): class byte, other scripts, glue pieces, sentence walks
T=$(mktemp -d)/tool_mask; g++ -std=c++20 -O2 -Iengine/include engine/tests/test_tool_mask_cpu.cpp -o "$T" && "$T"  # allowed_tools: block / parameter / name-span state machine, automaton validation, constrained sampler = renormalized rule
T=$(mktemp -d)/presence; g++ -std=c++20 -O2 -Iengine/include engine/tests/test_presence_cpu.cpp -o "$T" && "$T"  # presence_penalty on the candidate snapshot == the rule over the penalized row (greedy, top-k/p, min_p, order-free, ± penalty) + negative control
T=$(mktemp -d)/qwen_simd; g++ -std=gnu++20 -O3 -mavx2 -mfma -mf16c engine/tests/test_qwen_cpu_simd.cpp -o "$T" && "$T"  # Qwen CPU engine AVX2 element-wise kernels == scalar twins (bit for bit)
python3 tools/test_hive_monitor_cpu.py  # hived.log monitor, daily report, lossless concurrent writes with an external log-rotate script (if present)
# Real CPU expert pool, snapshot/pinned pool/fences, option plumbing, real hived.cpp
# on fake CUDA/runtime, server<->daemon sessions. TSAN variants + negative controls: tools/test_tsan_cpu.sh
python3 tools/test_pool_cpu.py
python3 tools/test_decode_handshake_cpu.py  # HIVE_DECODE_STEP_GRAPH: sort and plan == baseline, dispatcher handshake (real pool)
python3 tools/test_copy_prio_cpu.py  # HIVE_DECODE_COPY_PRIO: paced promotion == immediate promotion (decisions, bytes), resident at t+2, dispatcher pacing
python3 tools/test_cache_fit_cpu.py  # HIVE_CACHE_FIT: deferred slot allocation == baseline (real ExpertStore comparison), real hived startup order (after the session pool), HIVE_ENGRAM_ALIAS text contract
python3 tools/test_decode_ubatch_cpu.py  # HIVE_DECODE_HOST_FAST grouping == baseline, HIVE_DECODE_UBATCH half-pipeline order (fake GPU thread + pool, 5 mutants)
python3 tools/test_pregate_cpu.py  # HIVE_DECODE_PREGATE: owned spans == start_jobs items (exact cover, negative control), prediction cleanup, text contracts (switch, launch, waits, ownership only on decode layers)
python3 tools/test_batch_miss_cpu.py  # batched decode misses: ring tracking safe and complete, classification == baseline (empty ring), prediction, 2 mutants, switch string contract
python3 tools/test_early_route_cpu.py  # HIVE_DECODE_EARLY_ROUTE: post-number wait (Gate), per-layer host order (run_layer) — fake GPU thread + pool, 6 mutants, runtime.cpp text contracts
python3 tools/test_snapshot_cpu.py
python3 tools/test_options_cpu.py
python3 tools/test_daemon_cpu.py
python3 tools/test_kv_reclaim_cpu.py  # hived KV reclaim hook on the real hived.cpp: LRU idle victims holding KV, short / admitting sessions kept, restore from the host image; HIVE_KV_RECLAIM_NEGATIVE=1 = 2 mutants
python3 tools/test_mtp_cpu.py  # real hived.cpp DSpark schedule: oracle tokens (MTP on/off, gate 1/2, wrong drafts, batch), gate 2 active, old gate trap reproduction, switch parsing, first-use samples (negative control = runtime hiding first uses); mutants with HIVE_MTP_NEGATIVE=1
python3 tools/test_server_session_cpu.py
python3 tools/bench_mtp_batch.py --self-test  # GPU-window measurement tool (comparison and log aggregation functions)
python3 -B -c 'import ast,pathlib; files=[p for base in ("server","tools","oracle") for p in pathlib.Path(base).rglob("*.py")]; [ast.parse(p.read_text(),filename=str(p)) for p in files]; print("Python AST:",len(files),"passed")'
for file in tools/*.sh scripts/*.sh; do bash -n "$file"; done
if git rev-parse --git-dir >/dev/null 2>&1; then git diff --check; fi  # a release archive is not a checkout
python3 tools/test_verify_fused_cpu.py
python3 tools/test_cache_elastic_cpu.py
python3 tools/test_prefill_yield_cpu.py
python3 tools/test_layer_yield_cpu.py  # HIVE_LAYER_YIELD: yield at layer boundaries inside a long prefill forward (real hived.cpp, fake layer model, lent-state comparison, 4 mutants, lent-list text contract)
python3 tools/test_layer_yield_slice_cpu.py  # HIVE_LAYER_YIELD_SLICE · HIVE_PRIORITY_SHARED · image requests at a yield: sliced prefills by class, cancel, same session, shared decode, image in the reusable prefix, 2 mutants
python3 tools/test_layer_yield_intra_cpu.py  # HIVE_LAYER_YIELD_INTRA: decode-only intra-layer points (real hived.cpp, real ExpertStore staging hold abort, look-ahead, exceptions), staging-writer and Work-member contracts, mutants
python3 tools/test_stage_progress_cpu.py  # HIVE_STAGE_PROGRESS_MS: read progress inside a prefill forward for stage requests (real hived.cpp, yield on/off, multi-chunk, batch round, off switch, 1 mutant)
python3 tools/test_cache_where_cpu.py  # {"op":"where"} / {"op":"load"} on the real hived.cpp: none / vram / ram / ssd, load into RAM then resume without a disk read, one read for two loads, budget, flush, asleep, during a long prefill
python3 tools/test_cache_server_cpu.py  # GET /v1/hive/cache, POST /v1/hive/cache/load: conversation key -> session table (head change, split requests, persistence), fake daemon socket
python3 tools/test_session_store_cpu.py  # HIVE_SESSION_STORE: checkpoints and boundary snapshots survive SIGKILL + restart (real hived.cpp), increment-only follow-up writes, damaged pack, other build, budget, flush, control
python3 tools/test_admit_order_cpu.py  # admission in arrival order within one HIVE_PRIORITY_SHARED class, a queued cancel answered while the seats are full, no decode share before a generation-suffix tail (HIVE_TAIL_FIRST), a disk-only snapshot found behind an unrelated one in memory (real hived.cpp; each with its fix reverted as the control)
T=$(mktemp -d)/gpu_marks; g++ -std=c++20 -O1 -pthread -Itools/cpu_fake/include -Iengine/include engine/tests/test_gpu_marks_cpu.cpp -o "$T" && "$T"  # hive/gpu_marks.h: reported read progress = what the stream executed (held stream not overtaken), drain, reuse, synchronous
python3 tools/test_quality_eval_cpu.py
python3 tools/test_gap_eval_cpu.py
python3 tools/test_sampler_cpu.py  # hive/sampler.h: sample/sample_cands == definition, lossless speculative acceptance rule (joint distribution), top_p truncation mechanism, request seeds, 4 header mutants
python3 tools/test_tool_mask_cpu.py  # allowed_tools: real hived.cpp (plain, MTP right / wrong drafts, gates, batch, absorption, 5 mutants), server: automaton, field rules, the field changes nothing but sampling
python3 tools/test_tool_calls_ref.py  # tool-call format gate (skipped without a checkpoint: HIVE_CKPT)
python3 tools/test_think_cap_cpu.py  # thinking cap (think_cap): default off unchanged, </think> after exactly N tokens (plain, MTP, wrong drafts, batched MTP), exit phrase (think_exit_ids), absorption, server fields/records, 6 mutants
python3 tools/test_sleep_cpu.py  # sleep/wake: real ExpertStore release, re-allocation, restore (bytes, scores, state, 4 mutants), real hived state machine, server endpoints
python3 tools/test_load_par_cpu.py  # HIVE_LOAD_PAR cold load: bulk_load == pread, real ExpertStore load_bulk == per-layer load (5 variants + failure absorption), real hived absorption path transcript identical, 1 mutant
python3 tools/test_engram_ssd_cpu.py  # HIVE_ENGRAM_SSD: peek == compute, SSD gather == RAM engram_gather bytes (modes, cache, threads, read-ahead, concurrency), failure absorption, real ExpertStore (split shards included), 3 negative controls
echo 'CPU suite passed; GPU numerical/performance verification NOT executed.'
