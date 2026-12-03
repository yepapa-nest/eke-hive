# Eke Hive Hy4 optimization review

Implementation branch: `feat/hy4-astra-opt`, baseline `e45277d47cc2dcc16dd29c5d07c3f664ffb1fe06`.

This change implements P1/P2/P3/P5/P6/P9/P10/P13 and the requested Q4/Q5 checks. GPU execution, full linking, model parity, sanitizer runs, and performance measurements remain reviewer gates. No speedup or GPU parity result is claimed. No GPU jobs, remote commands, commits, or edits to other worktrees were performed.

## Implementation and numerical contracts

- **P5:** two cached RoPE tables use the original FP64 `pow`/`sincos` expressions and FP32 coefficients. The two token tables occupy 4 MiB at 8,192 rows. A separate pooled-group table is about 0.5 MiB. Pooling reads sequence position history, including a group beginning before the chunk and image coordinates. Original rotation and pooling fallbacks remain available.
- **P9:** one 256-byte-aligned descriptor slab holds every layer's KV pointers, positions, and sparse flags. A single H2D upload replaces 138 per-layer uploads. Main and layer-yield workspaces own separate slabs; an event protects host reuse.
- **P10:** unconstrained greedy decode/verify computes only argmax. Sampled, presence-penalty, and tool-constrained requests retain candidates/full logits. Batched verification returns a borrowed view into reusable pinned storage, valid until the next forward. The daemon consumes it before another forward. Other families retain reusable vector storage. The normal vector-returning Hy4 API still works and copies device logits directly into its destination.
- **P3:** two event-protected pinned slots own GPU row/weight lists and compact CPU input/output. Eligible side-stream expert copies start before the compact-input wait. The compact D2H wait remains necessary; the layer-end buffer-lifetime stream wait is removed. Resident experts, streamed experts, and the final CPU accumulation retain their existing order. Completed adaptive timing samples are collected on subsequent calls. An exception path joins CPU work and drains queued side-stream copies before slot reuse.
- **P6:** at most one Engram gather worker per active workspace prepares the next layer. Two pinned slots have H2D completion events. Worker input history is owned by the workspace. Chunks smaller than 64 rows stay synchronous to avoid thread overhead.
- **P13:** fixed-shape DFly embedding/fusion, pre-attention projections, post-attention/MLP, and correction/head regions use CUDA graphs. Keys contain batch size, region, and correction depth. Variable-length attention and request metadata copies remain eager. Device scratch is reserved before capture; changing its address invalidates graphs. First use is eager, second use captures and launches, later uses replay. Actual capture/eager/launch counts are separate from the original 32 post-prefill timing warmup samples; daemon gate exclusion still consults the warmup counter.
- **P1:** a 16-query by 32-key BF16 `mma.sync` SWA kernel computes all 512 latent plus 64 RoPE QK dimensions. PV and online softmax remain FP32, with no BF16 probability conversion. It preserves the learned sink, causal 512-token window, old-ring/current-chunk split, and scale `1/sqrt(qk_head)` (1/16). Dispatch applies to contiguous single-sequence prefill with at least 16 rows. Sparse and batched decode attention remain on their existing kernels.
- **P2:** fused per-expert gate/up/SwiGLU and down/scatter kernels replace nine launches with two for groups larger than eight rows. This is the on-chip conversion alternative, not a cross-expert scheduler. FP8 E4M3 weights use the original FP32 128-by-128 block scales and are rounded to BF16 in shared memory. Activations stay BF16. Gate/up, SwiGLU output, and down output retain the original BF16 rounding boundaries; clamping and weighted expert order are preserved. Staging records remain owned until the down kernel finishes reading them.
- **Q5:** only opted-in answer rows receive finite penalties or negative infinity before argmax/candidates/full-logit extraction. The daemon's existing `tmask::State` and `verify_flags` drive Hy4 row flags. With no active rows, no mask kernel runs. The mask file is separate from Qwen's and must come from the serving Hy4 tokenizer. Opt-in responses report `hanja_filter_served` in non-streaming output or the last SSE chunk; off responses retain their previous shape. The evaluation tool preserves that status.
- **Q4:** image-cache keys include rescaling. `hy4_check --ref` exits nonzero for top-1, maximum-error, cosine, optional bitwise, non-finite, or malformed-reference failures. It supports dump files, token files, chunk sizing, and repeated single/batched DFly graph checks.

P1 and P2 preserve the model operations and dtype boundaries but change floating-point accumulation order. They require numerical and task-level validation, not a blanket bitwise claim. P3's adaptive CPU/GPU assignment can react to timing; use controlled residency and CPU assignment for byte comparisons. `HIVE_CACHE_PRIOR` is unchanged and is a separate routing policy.

## Environment and request switches

All environment switches are read at startup/first use: restart for each A/B configuration.

| Switch | Default | Fallback or meaning |
|---|---|---|
| `HIVE_HY4_ROPE_CACHE` | `1` | `0`: original FP64 trigonometry in each rotation/pooling call |
| `HIVE_HY4_PREFILL_ASYNC` | `1` | `0`: late staging submission and original layer-end synchronization/timing collection |
| `HIVE_HY4_ENGRAM_PREFETCH` | `1` | `0`: synchronous CPU gather |
| `HIVE_HY4_TC_SWA` | `0` | Default OFF after SM120 GPU gate (slower than SIMT SWA: 6,040 vs 5,443 ms at 8K, max_abs=1.36); `1`: opt-in BF16 MMA SWA |
| `HIVE_HY4_GROUPED_PREFILL` | `0` | Default OFF after SM120 GPU gate (slower than cuBLAS path: 5,724 vs 5,443 ms at 8K, max_abs=1.20); `1`: opt-in fused on-chip MMA experts |
| `HIVE_NO_GRAPH` | unset / `0` | Existing global switch, now honored by DFly; `1`: all regions eager |
| `HIVE_HY4_TOKEN_MASK` | unset | Hy4-specific little-endian int32 token-ID file; unset/`0`, empty, missing, or invalid files disable availability |
| Request `hanja_filter` | `false` | Explicit body, template-kwargs, or header opt-in; default penalty is infinity, optional positive `hanja_penalty` is finite |

The mask is a multi-ideograph/kana token guard, not a complete Unicode ban. Single ideographs and incomplete UTF-8 token pieces remain allowed. Loading a mask never enables the request policy by itself.

## Changed-file inventory

| File | Change |
|---|---|
| `engine/include/hive/hy4/hived_family.h` | Mask, argmax-only, pinned verify view, graph and warmup runtime interfaces |
| `engine/include/hive/hy4/hy4_attn.h` | Cached pooled RoPE and tensor-core SWA interfaces |
| `engine/include/hive/hy4/hy4_dfly.h` | Graph ownership, keys, counters, and capture helpers |
| `engine/include/hive/hy4/hy4_engine.h` | Workspace coefficient tables, metadata slab, Engram slots, graph accessors |
| `engine/include/hive/hy4/hy4_experts.h` | Fused prefill interface and revised scratch ownership |
| `engine/include/hive/hy4/hy4_kernels.h` | Coefficient generation, cached rotation, and mask interfaces |
| `engine/include/hive/session_store.h` | Explicit empty member initialization to remove host compiler warnings |
| `engine/include/hive/socket_writer.h` | Split a misleadingly indented statement; behavior unchanged |
| `engine/src/hived.cpp` | Greedy candidate snapshots, borrowed/reusable verify logits, warmup exclusion, conditional-lambda warning annotations |
| `engine/src/hy4/hy4_attn.cu` | Tensor-core SWA and pooled coefficient reuse |
| `engine/src/hy4/hy4_dfly.cpp` | Actual graph capture/replay with stable buffers |
| `engine/src/hy4/hy4_engine.cpp` | RoPE preparation, packed upload, Engram lookahead, SWA dispatch |
| `engine/src/hy4/hy4_experts.cpp` | Event-protected prefill slots, earlier staging, fused expert dispatch |
| `engine/src/hy4/hy4_kernels.cu` | Exact coefficient generation/cached rotation and opt-in masking |
| `engine/src/hy4/hy4_moe_fp8.cu` | Two fused BF16 MMA expert kernels with on-chip FP8 conversion |
| `engine/src/hy4/hy4_mma.cuh` (new) | Internal BF16 warp MMA fragment helper |
| `engine/src/hy4/hy4_runtime.cpp` | Mask loading/application, greedy extraction, pinned verify storage |
| `engine/tests/hy4_check.cpp` | Failing reference gates, dumps/input files, graph parity and counter checks |
| `engine/tests/test_hy4_kernels.cu` | Cached RoPE/pooling byte comparisons, SWA/expert numerical tests, mask tests |
| `engine/tests/test_sampler_cpu.cpp` | Argmax-only empty-candidate contract and RNG preservation |
| `server/families/hy4.py` | Rescale factor in image-cache identity |
| `server/hive_server.py` | Hy4 opt-in and truthful served status |
| `tools/build_cjk_mask.py` | Tokenizer-specific mask generation, family check, provenance sidecar |
| `tools/hanja_eval.py` | Preserve served status; existing prompts escaped without changing their values |
| `tools/test_hy4_family_cpu.py` | Cache-key and streamed/non-streamed filter tests |
| `docs/hy4-optimization-review.md` (new) | This implementation and validation handoff |

No CMake target changes are needed: existing `engine/cmake/family_hy4.cmake` already compiles all changed translation units and links both test executables to `hive_hy4`. The new MMA file is an internal included header. Hy4's runtime declaration lives in `hived_family.h`; there is no separate `hy4_runtime.h`.

## Verification performed here

CUDA 13.0.48 NVCC compiled all four changed CUDA translation units for `sm_120a`: the three production `.cu` files and `test_hy4_kernels.cu`. GCC 13.3.0 checked the modified Hy4 C++ files, `hived.cpp`, and `hy4_check.cpp` with C++20, AVX2/FMA/F16C, `-Wall -Wextra`: zero diagnostics. The checker also passed syntax checking against archived baseline headers. These are object/syntax checks, not a full CMake link or GPU execution.

| New kernel | Registers/thread | Shared memory/CTA | Spills |
|---|---:|---:|---:|
| SWA prefill | 178 | 38,912 B | 0 |
| Expert gate/up | 41 | 10,240 B | 0 |
| Expert down | 30 | 6,144 B | 0 |

CPU verification passed: Hy4 family adapter/server suite; Engram hash reference; token-mask state/distributions; host buffer/writer/exception cleanup; session store (142 checks); full sampler/speculative distributions. The argmax-only addition is checked separately by the sampler's quick mode. Builder/evaluation checks verified exact fixture mask IDs, provenance hashes, family rejection, and all three served-status values. AST comparison confirmed the evaluation prompts are unchanged. Changed Python files parse; `git diff --check` passes; edited files contain no Hangul characters.

Local compiler packages, object files, archived baseline source, and logs are isolated in ignored `engine/build-hy4-review/`. The local compile command is:

```bash
TMPDIR="$PWD/engine/build-hy4-review/tmp" python3 engine/build-hy4-review/compile.py
```

## Reviewer build and CPU checks

From this worktree, set `HY4_BUILD_IMAGE` to the existing CUDA 13.0 / GCC 13.3 development image. This build invocation has no GPU access:

```bash
mkdir -p engine/build-hy4-review/tmp
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  "${HY4_BUILD_IMAGE:?set the CUDA 13.0/GCC 13.3 build image}" bash -lc '
    set -euo pipefail
    nvcc --version
    g++ -dumpfullversion
    cmake -S engine -B engine/build-hy4-cuda13 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
    cmake --build engine/build-hy4-cuda13 -j8 \
      --target hived_hy4 hy4_check test_hy4_kernels test_hy4_engram_cpu
  '

export TMPDIR="$PWD/engine/build-hy4-review/tmp"
export PYTHONDONTWRITEBYTECODE=1
HIVE_REQUEST_LOG='' HIVE_STAGE_STATUS=0 HIVE_TURN_PRERENDER=0 python3 tools/test_hy4_family_cpu.py
python3 tools/test_host_cpu.py
python3 tools/test_session_store_cpu.py
engine/build-hy4-cuda13/test_hy4_engram_cpu
g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include \
  engine/tests/test_token_mask_cpu.cpp -o engine/build-hy4-review/test_token_mask_cpu
engine/build-hy4-review/test_token_mask_cpu
g++ -std=c++20 -O2 -Wall -Wextra -Iengine/include \
  engine/tests/test_sampler_cpu.cpp -o engine/build-hy4-review/test_sampler_cpu
engine/build-hy4-review/test_sampler_cpu
```

For an independent baseline binary, archive source inside this same worktree and use the new checker only as a test driver. Its compatibility branch does not require the new graph accessors:

```bash
mkdir -p engine/build-hy4-review/base-e45277d
git archive e45277d engine | tar -x -C engine/build-hy4-review/base-e45277d
cp engine/tests/hy4_check.cpp engine/build-hy4-review/base-e45277d/engine/tests/hy4_check.cpp
cmake -S engine/build-hy4-review/base-e45277d/engine \
  -B engine/build-hy4-review/base-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build-hy4-review/base-build -j8 --target hy4_check hived_hy4
```

Run the last two commands inside the same CPU-only build container, with this worktree mounted. This does not alter another checkout.

## Reviewer GPU gates (not executed here)

Run these in the reviewer's GPU runtime environment. Set `HY4_CKPT` to the exact serving checkpoint; record its identity and tokenizer hashes. Keep the power limit, clocks, driver, cache budget, CPU affinity, and NUMA settings fixed for comparisons.

```bash
engine/build-hy4-cuda13/test_hy4_kernels
compute-sanitizer --tool memcheck --error-exitcode 99 engine/build-hy4-cuda13/test_hy4_kernels
compute-sanitizer --tool racecheck --error-exitcode 99 engine/build-hy4-cuda13/test_hy4_kernels
compute-sanitizer --tool synccheck --error-exitcode 99 engine/build-hy4-cuda13/test_hy4_kernels
```

The RoPE and pooled-key tests demand identical bytes. SWA compares against the original SIMT kernel across row counts 1/2/4/6/8/9/16/24/25/32, multi-ring chunks, positions around 512/528/2048, 64 heads, and strong/weak sinks: max error <= 0.0078125 and RMS <= 0.0005. Fused experts compare with the original dequantize/gather/GEMM/clamp/GEMM/scatter chain, including real 1536-wide dimensions, non-power-of-two scales, padding, and seeded destinations: relative L2 <= 0.003 for intermediate and output, plus max error <= 0.02 times reference magnitude + 0.002. An identity-weight case must be byte-identical. These are fixed unit gates; passing them alone does not establish end-to-end quality.

Create deterministic tokenized fixtures once, and reuse them in every configuration:

```bash
export HY4_OUT="$PWD/engine/build-hy4-review/results"
mkdir -p "$HY4_OUT"
python3 - <<'PY'
import os
from pathlib import Path
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ['HY4_CKPT'])
unit = tok.encode('Explain memory ordering, numerical accuracy, and software testing. ', add_special_tokens=False)
assert unit
out = Path(os.environ['HY4_OUT'])
for n in (1, 511, 512, 527, 528, 2047, 2048, 2049, 8192, 8193, 17000, 42000, 54000):
    ids = (unit * ((n + len(unit) - 1) // len(unit)))[:n]
    (out / f'ids-{n}.csv').write_text(','.join(map(str, ids)))
PY

export HIVE_CACHE_PRIOR=0 HIVE_HY4_PREFILL_CPU=0 HIVE_HY4_PREFILL_BALANCE=0
export HIVE_HY4_PROMOTE=0 HIVE_HY4_TOKEN_MASK=0 HIVE_NO_GRAPH=1 HIVE_HY4_MTP_K=0
export HIVE_HY4_PROF=0
HY4_CHECK=engine/build-hy4-cuda13/hy4_check
HY4_BASE=engine/build-hy4-review/base-build/hy4_check
for n in 1 511 512 527 528 2047 2048 2049 8192 8193; do
  args=(--ckpt "$HY4_CKPT" --ids-file "$HY4_OUT/ids-$n.csv" --decode 1 --cache-mb 0 --max-chunk 8192)
  HIVE_HY4_TC_SWA=0 HIVE_HY4_GROUPED_PREFILL=0 HIVE_HY4_ROPE_CACHE=0 \
    HIVE_HY4_ENGRAM_PREFETCH=0 HIVE_HY4_PREFILL_ASYNC=0 \
    "$HY4_BASE" "${args[@]}" --dump "$HY4_OUT/base-$n.f32"
  HIVE_HY4_TC_SWA=0 HIVE_HY4_GROUPED_PREFILL=0 HIVE_HY4_ROPE_CACHE=1 \
    HIVE_HY4_ENGRAM_PREFETCH=1 HIVE_HY4_PREFILL_ASYNC=1 \
    "$HY4_CHECK" "${args[@]}" --ref "$HY4_OUT/base-$n.f32" --bitwise
done

# Chunk boundaries that split four-token indexer groups.
args=(--ckpt "$HY4_CKPT" --ids-file "$HY4_OUT/ids-8193.csv" --decode 1 --cache-mb 0 --max-chunk 511)
HIVE_HY4_TC_SWA=0 HIVE_HY4_GROUPED_PREFILL=0 "$HY4_BASE" "${args[@]}" --dump "$HY4_OUT/base-chunk511.f32"
HIVE_HY4_TC_SWA=0 HIVE_HY4_GROUPED_PREFILL=0 "$HY4_CHECK" "${args[@]}" --ref "$HY4_OUT/base-chunk511.f32" --bitwise

# Independent arithmetic A/Bs and the combined path; failure is a release blocker.
args=(--ckpt "$HY4_CKPT" --ids-file "$HY4_OUT/ids-8192.csv" --decode 1 --cache-mb 0 --max-chunk 8192)
for pair in '1 0' '0 1' '1 1'; do
  read -r tc grouped <<< "$pair"
  HIVE_HY4_TC_SWA="$tc" HIVE_HY4_GROUPED_PREFILL="$grouped" \
    "$HY4_CHECK" "${args[@]}" --ref "$HY4_OUT/base-8192.f32" \
    --max-abs 0.05 --min-cos 0.99999 --dump "$HY4_OUT/tc${tc}-group${grouped}.f32"
done
```

Check that reference failures return status 2, independently of the maximum-error and top-1 gates:

```bash
python3 - <<'PY'
import os
from pathlib import Path
import numpy as np
p = Path(os.environ['HY4_OUT'])
r = np.fromfile(p / 'base-1.f32', dtype='<f4')
(r + np.float32(1)).tofile(p / 'bad-error.f32')
bad = r.copy()
bad[int(np.argmin(r))] = np.max(r) + np.float32(100)
bad.tofile(p / 'bad-top1.f32')
PY
args=(--ckpt "$HY4_CKPT" --ids-file "$HY4_OUT/ids-1.csv" --decode 1 --cache-mb 0)
HY4_STATUS=0
"$HY4_CHECK" "${args[@]}" --ref "$HY4_OUT/bad-error.f32" --max-abs 0.05 --min-cos 0 || HY4_STATUS=$?
test "$HY4_STATUS" -eq 2
HY4_STATUS=0
"$HY4_CHECK" "${args[@]}" --ref "$HY4_OUT/bad-top1.f32" --max-abs 1000000 --min-cos 0 || HY4_STATUS=$?
test "$HY4_STATUS" -eq 2
```

Use `--bitwise` only for unchanged-operation comparisons. For P1/P2, investigate the first divergent layer, router/top-k sets, greedy margins, and task outputs if a gate fails; do not silently relax thresholds. Extend reference dumps to a held-out teacher-forced corpus and run the existing `tools/compare_quality.py` with predeclared KL/NLL/argmax thresholds. A smoke KL check of the combined fixture is:

```bash
python3 - <<'PY'
import os
from pathlib import Path
import numpy as np
p = Path(os.environ['HY4_OUT'])
for name in ('base-8192', 'tc1-group1'):
    np.save(p / (name + '.npy'), np.fromfile(p / (name + '.f32'), dtype='<f4')[None, :])
PY
python3 tools/compare_quality.py "$HY4_OUT/base-8192.npy" "$HY4_OUT/tc1-group1.npy" \
  --max-kl 0.00001 --min-argmax 1

# Repeated identical state must match through eager, capture, and replay.
# Batches 4 and 8 exercise 24 and 48 DFly backbone rows.
for batch in 1 2 4 8; do
  for no_graph in 1 0; do
    HIVE_NO_GRAPH="$no_graph" HIVE_HY4_MTP_K=5 \
      "$HY4_CHECK" --ckpt "$HY4_CKPT" --ids-file "$HY4_OUT/ids-2049.csv" \
      --cache-mb 0 --decode 1 --dfly-batch "$batch"
  done
done
```

Also require mixed-context batches, every speculative rejection depth, shrinking/growing verification batches, image prompts, save/restore, cancellation, and layer-yield interleaving under the daemon. The CLI graph check verifies repeated immutable state, not that entire state-transition matrix. Use Nsight Systems to confirm one batch metadata upload, actual graph launches, no prefill layer-end lifetime wait, and the intended expert kernel counts. Leave `HIVE_HY4_PROF=0` for performance verdicts: its existing per-bucket synchronization distorts overlap.

## Opt-in policy and service measurement

Generate a separate file with the exact Hy4 tokenizer, then restart the Hy4 daemon with its path. Requests still default off:

```bash
python3 tools/build_cjk_mask.py "$HY4_CKPT" "$HY4_OUT/hy4-cjk-mask.bin" --family hy4
# Set on the daemon process only when testing the opt-in policy:
export HIVE_HY4_TOKEN_MASK="$HY4_OUT/hy4-cjk-mask.bin"

python3 tools/hanja_eval.py --base "$HY4_BASE_URL" --out "$HY4_OUT/hanja.json" \
  --n 400 --conc 8 --modes off,inf,3,5 --temperature 0.9
python3 tools/hanja_intent.py --base "$HY4_BASE_URL" --out "$HY4_OUT/hanja-intent.json" --modes off,inf,5
python3 tools/quality_eval.py --base "$HY4_BASE_URL" --out "$HY4_OUT/quality.json" --suite all --label hy4-opt
```

Require `hanja_filter_served=true` for successful opt-in evaluations, and false when the daemon lacks a valid mask. Compare absent versus explicit-false requests at identical seeds, with and without the file loaded. Preserve explicit-Hanja, code, English, thinking, and tool-call controls. Quality results must include case-level baseline/candidate comparisons and the reviewer's existing IFEval/assistant-bench gates.

Run the following against separately started baseline and candidate services, setting `HY4_LABEL` and `HY4_BASE_URL` for each. Remove the controlled-parity CPU/cache overrides above and use the same deployment settings for both. Run stock routing (`HIVE_CACHE_PRIOR=0`) and deployment-prior comparisons separately. Keep policy filtering off during performance comparisons.

```bash
for temperature in 0 0.9; do
  python3 tools/bench_chat.py --base "$HY4_BASE_URL" --name "$HY4_LABEL-t$temperature" \
    --out "$HY4_OUT/chat.jsonl" --conc 1,2,4,8 --temperature "$temperature" \
    --long 17000,42000,54000 --long-salt hy4-opt-fixed-fixture
done
python3 tools/bench_mtp_batch.py --base "$HY4_BASE_URL" --label "$HY4_LABEL" \
  --out "$HY4_OUT/mtp.jsonl" --conc 1,2,4,8 --repeat 3 --parity
python3 tools/bench_incr.py --base "$HY4_BASE_URL" --name "$HY4_LABEL" \
  --out "$HY4_OUT/incremental.jsonl" --corpus "$HY4_CORPUS" \
  --ctx 17000,42000,54000 --sizes 300,1000,3000 --reps 3
```

Use the same frozen corpus and working copy of benchmark scripts for both builds. The chat tool's long sizes are approximate; compare actual token counts and newly computed tokens. Run cold cases with empty session state and warm cases with intentional reuse. Archive per-request timing/request logs to calculate median and p95 TTFT/TPOT; the chat tool alone reports median/max, not p95. A kernel speedup is insufficient if paired service latency or quality regresses.
