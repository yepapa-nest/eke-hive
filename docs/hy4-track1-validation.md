# Hy4 Track 1 validation handoff

This change implements bounded grouped BF16 MoE prefill, cache-tail-backed
layer-major panels, absorbed MLA QK/PV tensor-core attention, an FP32 tiled
indexer, and the Hy4 launcher default for a finite Hanja penalty. CUDA
compilation, sanitizer runs, model parity, and speed measurements are pending
the parent coordinator's GPU validation. No GPU jobs, remote commands, commits,
or pushes were performed during implementation.

## Modified files

| Files | Change |
| --- | --- |
| `engine/include/hive/cublas_ops.h`, `engine/src/cublas_ops.cpp` | Row-major grouped BF16 GEMM wrapper with FP32 accumulation. |
| `engine/include/hive/hy4/hy4_experts.h`, `engine/src/hy4/hy4_experts.cpp` | Bounded batch planning, direct free-slot DMA, staging overlap, legacy fallback, and elastic tail loans. |
| `engine/src/hy4/hy4_moe_fp8.cu` | One dequantization launch for all matrices/experts and deterministic ordered scatter. |
| `engine/include/hive/hy4/hy4_engine.h`, `engine/src/hy4/hy4_engine.cpp` | Layer-major panels, reusable pinned routing buffers, image slicing, Engram history, and protected layer yields. |
| `engine/include/hive/hy4/hived_family.h` | Advertise panel capacity to the daemon so its outer chunk limit permits layer-major prefill. |
| `engine/include/hive/hy4/hy4_attn.h`, `engine/src/hy4/hy4_attn.cu`, `engine/src/hy4/hy4_mla_flash.cuh` | Flash dispatch/reference entry points, dual-MMA kernels, and tiled indexer scoring. |
| `engine/tests/test_hy4_kernels.cu` | Mixed-row grouped GEMMs, dequant/scatter determinism, 32K executor/staging wrap, tail contracts, attention parity, and bitwise indexer tests. |
| `server/hive_server.py`, `tools/test_server_cpu.py` | Configurable default penalty and explicit request/header override tests. |
| `engine/src/hy4/hy4_runtime.cpp` | Token-mask load log reflects request/server policy. |
| `config/hy4.env` | Enable the new Hy4 defaults. |
| `docs/hy4-track1-validation.md` | Review notes and verification commands. |

`config/hive.env` and all CMake files are unchanged. No dependencies were added.

## Controls and bounds

| Environment variable | Code default | Behavior |
| --- | --- | --- |
| `HIVE_HY4_BATCH_PREFILL` | `0` | Opt-in (`1` enables grouped BF16 cuBLAS executor; default `0` uses sliding-window resident-first + direct-H2D executor which was faster on FP8 16K prefill). |
| `HIVE_HY4_BATCH_EXPERTS` | `16` | Clamp the request to `[1,32]`, then limit the effective batch by the workspace budget. |
| `HIVE_HY4_PREFILL_CPU` | auto (`T<=1024`) | Unset uses CPU offload only for short prefills (`T<=1024`, override via `HIVE_HY4_PREFILL_CPU_MAX_T`); `0`/`1` disables/enables globally. |
| `HIVE_HY4_PREFILL_TILES` | `4` | Up to four workspace chunks per panel; `<=1` selects legacy chunk order. Requests are clamped to `[1,8]`. |
| `HIVE_HY4_FLASH_ATTN` | `1` | Flash for `M>=16` and head counts divisible by 32; `0` uses the existing SIMT wrappers. |
| `HIVE_HY4_INDEXER_OPT` | `0` | Opt-in (`1` enables 8-query tiled indexer; default `0` uses reference `indexer_score_k` which was faster at 16K). |
| `HIVE_HANJA_FILTER_DEFAULT` | `0` | Hy4 configuration sets `1`; explicit request flags retain their existing precedence. |
| `HIVE_HANJA_PENALTY_DEFAULT` | `5.0` | Hy4 configuration sets `5`; request penalties override it. |

The existing `HIVE_HY4_TC_SWA` and `HIVE_HY4_GROUPED_PREFILL` experiments remain
opt-in. Keep both at `0` for the Track 1 baseline and candidate runs. Explicit
`hanja_filter: true` without a penalty retains the previous hard mask behavior;
the implicit enabled default uses the finite penalty. `hanja_filter: false`
disables it. The penalty has an effect only with the token mask loaded.

At `H=I=1536`, the default batch reserves 216 MiB of BF16 weights and 96 MiB of
activations, plus less than 1 MiB of device batch metadata. Each expert piece
has at most 4096 rows and a batch has at most 8192 rows. A requested batch of
32 is split at 18 experts for this geometry, keeping the workspace below
350 MiB. The existing FP8 staging ring remains separate; its minimum is
`max(16,effective_batch)`, with the existing staging setting otherwise honored.
Staging is released after the last dequantization of a record. Free cache
slots receive H2D directly without a staging-to-cache D2D copy.

A 32768-token production panel uses 1252.5 MiB (186 aligned expert slots).
The engine chooses the largest permitted span while retaining at least 80%
of active cache slots. Small caches fall back to chunked execution. Tail loans
drain compute and copy work, evict both directions of cache mappings, and
prevent tail promotion or cache resizing until return. The panel RAII guard
keeps the loan active across decode yields and synchronizes before returning it.

Flash shared memory is 47232 bytes for 32 heads and 55424 bytes for 64 heads;
the latter explicitly opts in to dynamic shared memory above 48 KiB. Sparse
indices are staged 256 at a time. Both kernels use the caller's attention
scale, including `1/sqrt(c.qk_head)` in the engine. SWA uses the 528-slot ring
only for history preceding the current chunk.

The grouped cuBLAS API takes **device arrays of device matrix pointers**.
Operations, dimensions, leading dimensions, group sizes, and host-mode scalar
arrays are host arrays. The CUDA 13.0 signature has no algorithm parameter.
The wrapper swaps matrix/dimension roles exactly as the existing row-major
`gemm_bf16` does. See the [CUDA 13.0 cuBLAS API reference](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#cublasgemmgroupedbatchedex).

Ordered scatter uses ascending expert order independently of cache residency.
The legacy executor visits resident experts first. Grouped cuBLAS algorithm
selection and flash BF16 probability rounding can also differ numerically from
the reference. Model-level losslessness and speedup are acceptance gates,
not conclusions from the host-only checks.

## Completed local checks

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 HIVE_REQUEST_LOG='' HIVE_STAGE_STATUS=0 HIVE_TURN_PRERENDER=0 python3 tools/test_server_cpu.py
PYTHONDONTWRITEBYTECODE=1 HIVE_REQUEST_LOG='' HIVE_STAGE_STATUS=0 HIVE_TURN_PRERENDER=0 python3 tools/test_hy4_family_cpu.py
g++ -std=c++20 -mavx2 -mfma -mf16c -Iengine/cpu_shim -Iengine/include -Iengine/third_party -fsyntax-only engine/src/hy4/hy4_engine.cpp engine/src/hy4/hy4_runtime.cpp
g++ -std=c++20 -mavx2 -mfma -mf16c -Iengine/cpu_shim -Iengine/include -Iengine/third_party -x c++ -fsyntax-only engine/tests/test_hy4_kernels.cu
git diff --check
```

The server suite passed 134 tests (one skipped); the Hy4 family suite passed.
Host syntax checks passed for the engine, runtime, expert executor, and test
translation unit. The real tail-loan cache methods passed with the repository's
asynchronous CPU CUDA shim (`FAKE_CUDA_ASYNC=1`, `FAKE_CUDA_DELAY_US=100`).
This host has no CUDA toolkit or NUMA development headers; the expert host
check used temporary declarations for the unused NUMA allocation path.
All modified/new files were scanned for Hangul characters.

To reproduce the CPU cache contract on a host with NUMA development headers:

```bash
mkdir -p engine/build-hy4-host
g++ -std=c++20 -O1 -mavx2 -mfma -mf16c -pthread -ffunction-sections -fdata-sections \
  -Iengine/cpu_shim -Iengine/include -Iengine/third_party -x c++ \
  engine/tests/test_hy4_kernels.cu engine/src/hy4/hy4_experts.cpp \
  -Wl,--gc-sections -lnuma -o engine/build-hy4-host/test_hy4_cache_cpu
FAKE_CUDA_ASYNC=1 FAKE_CUDA_DELAY_US=100 engine/build-hy4-host/test_hy4_cache_cpu
```

## Parent coordinator GPU gates (not run locally)

Use CUDA 13.0 and the target SM120 GPU:

```bash
cmake -S engine -B engine/build-hy4-track1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build engine/build-hy4-track1 -j8 --target hived_hy4 hy4_check test_hy4_kernels
engine/build-hy4-track1/test_hy4_kernels
compute-sanitizer --tool memcheck --error-exitcode 1 engine/build-hy4-track1/test_hy4_kernels
compute-sanitizer --tool racecheck --error-exitcode 1 engine/build-hy4-track1/test_hy4_kernels
compute-sanitizer --tool synccheck --error-exitcode 1 engine/build-hy4-track1/test_hy4_kernels
compute-sanitizer --tool initcheck --error-exitcode 1 engine/build-hy4-track1/test_hy4_kernels
```

Attention tests require `max_abs < 0.02` and `cosine > 0.9999`. Indexer scores,
dequantized weights, isolated ordered scatter, and repeated executor outputs
must match bitwise. The mixed-row grouped pipeline also compares against
per-expert BF16 GEMMs. Do not relax these gates to obtain a pass.

For a fixed CSV token fixture, set `HY4_CKPT` and `HY4_IDS` to the coordinator's
checkpoint and fixture paths, then run:

```bash
env HIVE_CACHE_PRIOR=0 HIVE_HY4_TC_SWA=0 HIVE_HY4_GROUPED_PREFILL=0 \
  HIVE_HY4_PREFILL_CPU=0 HIVE_HY4_BATCH_PREFILL=0 HIVE_HY4_PREFILL_TILES=1 \
  HIVE_HY4_FLASH_ATTN=0 HIVE_HY4_INDEXER_OPT=0 \
  engine/build-hy4-track1/hy4_check --ckpt "$HY4_CKPT" --ids-file "$HY4_IDS" \
  --max-chunk 8192 --cache-mb 60000 --decode 0 --dump engine/build-hy4-track1/reference.f32
env HIVE_CACHE_PRIOR=0 HIVE_HY4_TC_SWA=0 HIVE_HY4_GROUPED_PREFILL=0 \
  HIVE_HY4_PREFILL_CPU=0 HIVE_HY4_BATCH_PREFILL=1 HIVE_HY4_BATCH_EXPERTS=16 \
  HIVE_HY4_PREFILL_TILES=4 HIVE_HY4_FLASH_ATTN=1 HIVE_HY4_INDEXER_OPT=1 \
  engine/build-hy4-track1/hy4_check --ckpt "$HY4_CKPT" --ids-file "$HY4_IDS" \
  --max-chunk 8192 --cache-mb 60000 --decode 0 \
  --ref engine/build-hy4-track1/reference.f32 --max-abs 0.05 --min-cos 0.99999
```

Also isolate each toggle against the baseline, test batch sizes 1/16/32,
and repeat at 16K/32K/64K with non-multiple panel lengths. A zero-sized expert
cache cannot exercise tail-backed panels. Validate images spanning chunk/panel
boundaries, nonzero sequence positions, Engram lookback, DFly snapshots, and
concurrent decode layer yields through the daemon. Exercise CPU offload with
`HIVE_HY4_PREFILL_CPU=1` separately. Measure TTFT, kernel/API totals, expert H2D
counts, cache residency, and peak workspace at identical power, cache, and
request settings; report cold and warm cache results separately.
