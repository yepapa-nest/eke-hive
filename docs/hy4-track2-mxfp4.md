# Hy4 Track 2: routed-expert MXFP4

Opt-in conversion covers only the 41 x 512 routed experts, with H=I=1536.
Attention, shared experts, dense L0, router, Engram, vision, DFly2, embeddings,
and lm_head retain their official formats. FP8 remains the default. GPU build,
sanitizers, model quality, and performance are coordinator acceptance gates;
no GPU jobs, remote commands, commits, or pushes were run during implementation.

## Modified files

| Files | Change |
| --- | --- |
| `engine/include/hive/hy4/hy4_mxfp4.h`, `engine/src/hy4/hy4_mxfp4.cpp` (new) | FP32-exact checkpoint dequantization, RTN/MSE quantizer, fingerprint, parallel cache I/O and atomic replacement. |
| `engine/include/hive/hy4/hy4_experts.h`, `engine/src/hy4/hy4_experts.cpp` | Compressed layout, native execution, bounded staging, slot cap, full prewarm, host lifetime and sleep/wake. |
| `engine/include/hive/kernels.h`, `engine/src/kernels/moe_grouped.cu` | Per-executor native MX selection; existing callers retain their default dispatch. |
| `engine/src/hy4/hy4_engine.cpp` | Reserve input scratch/preload decode at initialization; disable layer-major tail borrowing while fully resident. |
| `engine/src/hy4/hy4_runtime.cpp` | Use 32 conversion/I/O workers for MXFP4. |
| `engine/cmake/family_hy4.cmake` | Compile the new host source. |
| `engine/tests/test_hy4_kernels.cu` | Format, numerical, determinism, cache-file and residency tests; optional `--mxfp4` selection. |
| `docs/hy4-track2-mxfp4.md` (new) | Validation handoff. |

`hive_hy4 -> hive_glm -> hive_core` already supplies quantization, MX GEMMs,
fused decode and grouped MoE. `engine/CMakeLists.txt` and launcher defaults
are unchanged; no dependencies were added.

## Controls and storage

| Environment variable | Default | Behavior |
| --- | --- | --- |
| `HIVE_HY4_EXPERTS_MXFP4` | `0` | Exactly `1` enables compressed routed experts. |
| `HIVE_HY4_MXFP4_CACHE` | unset | Optional cache file; invalid/missing files regenerate, unset performs in-memory conversion only. |
| `HIVE_HY4_MXFP4_MSE` | `1` | Compare the ceiling exponent with the preceding exponent; `0` selects RTN. Cache identity includes this policy. |
| `HIVE_HY4_MXFP4_FREE_HOST` | `0` | Exactly `1` releases the pinned arena after full upload. Sleep or VMM shrink first reconstructs it from VRAM, adding allocation/pinning and a full D2H copy. |

Each row has packed E2M1 nibbles (even column low, sign bit 3), with magnitude
grid `{0, .5, 1, 1.5, 2, 3, 4, 6}`. Each 32-element block has a UE8M0 byte
decoded as `ldexp(1.f, code - 127)`. Zero blocks use zero nibbles and code 0.
Nonzero scales clamp to `[1,254]`; nearest rounding uses ties to even. MSE
compares reconstruction error at `e0` and `max(1,e0-1)`, retaining `e0` on ties.
Checkpoint FP8 block-128 scales are applied in FP32 without BF16 rounding.

| Record region | Offset (bytes) | Size (bytes) |
| --- | ---: | ---: |
| Gate weights | 0 | 1,179,648 |
| Up weights | 1,179,648 | 1,179,648 |
| Down weights | 2,359,296 | 1,179,648 |
| Gate scales | 3,538,944 | 73,728 |
| Up scales | 3,612,672 | 73,728 |
| Down scales | 3,686,400 | 73,728 |

Every boundary is 256-byte aligned. Total: **3,760,128 B = 3.5859375 MiB** per
expert; **78,932,606,976 B = 75,276 MiB = 73.51171875 GiB** for 20,992 experts.
Slot allocation caps at 20,992 before narrowing to `int`. A 76.7 GiB expert
budget leaves 3.188 GiB beyond the configured reserve, approximately 6.2 GiB
with a 3 GiB reserve. Actual free memory and VMM rounding must be measured on
the target card; `config/hy4.env` retains its existing 3000 MiB reserve.

The 16,384-row grouped intermediates occupy 241.5 MiB, with about 5.3 MiB of
device tables. The 8192-row activation input adds 12.375 MiB; decode input adds
49.5 KiB. These allocations precede cache sizing, including deferred
`HIVE_CACHE_FIT`. Staging is separate: the default 24 records occupy 86.0625 MiB;
`HIVE_STAGING=2` exercises the minimum ring. Larger input panels grow only their
input quantization buffers. Full residency disables tail borrowing, preserving
the normal chunk size (8192 in the production configuration).

The cache has a 128-byte little-endian header: magic `HY4MXFP4`, version 1,
header size, exact geometry/record/payload sizes, checkpoint fingerprint and
MSE policy. The fingerprint includes config/index contents and sorted shard
names, counts, sizes and modification times. Exact header and file length are
checked before up to 32 `pread` workers fill the final arena. Conversion also
writes directly into that arena from checkpoint mmaps. Writes use a unique
`<path>.tmp.XXXXXX` sibling, file fsync, atomic rename and directory fsync.
There is no second FP8 or compressed host arena. An unwritable optional cache
logs the failure and leaves the in-memory experts usable.

## Execution contracts

Input BF16 is quantized once per layer with `act_quant_fp8`. Decode uses one
`moe_decode_fused` launch after that quantization when M<=8, groups<=128 and
descriptors satisfy the shared alignment/row checks. Preloading occurs on the
engine stream at initialization. Other cases, including M=9..32, use native
`GroupedMoe`; small groups use `mx_grouped_w13/w2`. Process-wide MX dispatch
flags do not change this executor or the default dispatch of other families.

`GroupedMoe::run` does **not** automatically split batches. The existing host
planner splits at 16,384 contribution rows, including hot experts spanning
multiple batches. All segments retain ascending expert order. Fully resident
large-group batches need four compute launches, plus the single layer input
quantization; mixed small groups require additional launches. An 8192-token,
top-16 layer has 131,072 contribution rows and therefore multiple batches.

Both executors **add** to the caller's FP32 accumulator. Gate/up and down
outputs round to BF16; SwiGLU clamps gate above 10 and up to [-10,10], applies
the routing weight, rounds to BF16 and quantizes to FP8 before down projection.
Partial caches stream on the side stream; compute waits on copy events, and
staging reuse waits until both projections finish the expert's last segment.
Full upload establishes identity slot mappings and logs `20992/20992` with
`100.0%`. Full wake/regrowth repeats that upload; the default host arena remains
pinned throughout sleep. Host-memory reporting reflects optional release.

## Validation

Local CPU checks passed: host syntax for the changed C++/test sources,
quantizer/cache tests including ASan/UBSan, the asynchronous CPU CUDA shim's
tail/sleep/wake/shrink/regrow checks, the existing 4000-case grouped planner,
and `tools/test_hy4_family_cpu.py`. The CPU shim does not validate GPU numerics.
The local host lacks CUDA and NUMA development headers; cache control checks
used local NUMA/kernel stubs. CUDA compilation and all GPU gates remain pending.

Coordinator commands from the repository root, with CUDA 13.0 selected:

```bash
cmake -S engine -B engine/build-hy4-track2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
cmake --build engine/build-hy4-track2 -j8 --target hived_hy4 hy4_check test_hy4_kernels test_grouped_prefill test_decode_moe
HIVE_HY4_EXPERTS_MXFP4=0 engine/build-hy4-track2/test_hy4_kernels
HIVE_MX_GEMM=0 engine/build-hy4-track2/test_grouped_prefill
HIVE_MX_GEMM=1 engine/build-hy4-track2/test_grouped_prefill
engine/build-hy4-track2/test_decode_moe
for tool in memcheck racecheck synccheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 engine/build-hy4-track2/test_hy4_kernels --mxfp4 || exit 1
done
```

The default test invocation runs existing FP8 tests and the new MXFP4 tests.
Coverage includes 1536x1536 RTN/MSE matrices and exact basis-GEMM format checks;
M=1/4/8/12/24/32 decode; T=32/256/2048 prefill; full/two/zero-slot caches;
>128 decode groups; a >16K-row hot expert; repeated bitwise output and
residency-independent addition order; invalid cache regeneration; and host
release with sleep/wake and VMM shrink/regrowth. Numerical gates use independent
FP32 dequantization and FP32 cuBLAS, with explicit BF16/FP8 boundaries:
cosine >0.999 and max_abs <0.02*reference_peak+0.002. Keep these gates intact.

Set `HY4_CKPT` and `HY4_IDS` to the checkpoint and CSV token fixture. Run the
following twice, retaining the cache on the second run and comparing logits
with `--ref ... --bitwise` instead of `--dump ...`:

```bash
HIVE_HY4_EXPERTS_MXFP4=1 HIVE_HY4_MXFP4_MSE=1 \
HIVE_HY4_MXFP4_CACHE="$PWD/engine/build-hy4-track2/experts.bin" \
engine/build-hy4-track2/hy4_check --ckpt "$HY4_CKPT" --ids-file "$HY4_IDS" \
  --max-chunk 8192 --cache-mb 80000 --decode 8 --dfly-batch 8 \
  --dump engine/build-hy4-track2/mxfp4.f32
```

Repeat with a small cache and with host release enabled. Check full residency,
zero runtime expert transfers, free VRAM, sleep/wake, and 16K/32K/64K/100K
prefills. Compare `HIVE_HY4_EXPERTS_MXFP4=0` against the Track 1 baseline. Benchmark
both server modes with identical settings, then run the complete quality suite
(MXFP4 is lossy; model-level quality is a separate gate from kernel parity):

```bash
python3 tools/bench_chat.py --base "$HY4_BASE" --name "$HY4_LABEL" --out "engine/build-hy4-track2/$HY4_LABEL-bench.jsonl" --conc 1,4,8 --long 16384,32768,65536,100000
python3 tools/quality_eval.py --base "$HY4_BASE" --suite all --seed 20261001 --label "$HY4_LABEL" --out "engine/build-hy4-track2/$HY4_LABEL-quality.json"
python3 tools/quality_compare.py engine/build-hy4-track2/fp8-quality.json engine/build-hy4-track2/mxfp4-quality.json
```

Use labels `fp8` and `mxfp4` for the corresponding server mode; report cold and
warm startup, TTFT, decode speed, expert H2D counts and peak memory separately.
The requested cache-load/upload timings and quality retention are targets,
not measurements from this implementation host.
