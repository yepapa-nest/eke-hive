# Hy4 Track 3: sparse KV compression and 1M context

`HIVE_HY4_KV_COMPRESS=off|fp8|fp4` selects the sparse cache format at engine
construction. The C++ default remains BF16 (`off`). Accepted aliases:

| Format | Values |
| --- | --- |
| BF16 | unset, empty, `0`, `off`, `bf16` |
| FP8 | `fp8`, `e4m3` |
| FP4 | `fp4`, `nvfp4`, `1` |

Unknown values fail at startup. The runtime log reports the active format and
projected sparse-cache GiB at 1,048,576 tokens. FP8 and FP4 require model-quality
validation on the GPU before changing the default; the codec tests establish
storage and kernel correctness, not long-context model quality.

## Lossless token-key ring

Each sparse layer keeps 32 BF16 token-key rows of 128 elements: 8 KiB per layer,
96 KiB across 12 layers. This replaces the 3 GiB linear token-key cache at 1M,
including in `off` mode. RMSNorm supports in-place input/output, so the current
chunk's normalized keys stay in `WorkBufs::idx_tok_k_d`.

Pooling reads a key from the current chunk when its token position is in that
chunk, and otherwise from `position % 32`. Only after pooling completes does a
stream-ordered kernel write the final `min(M, 32)` rows into the ring. Large
prefill chunks therefore cannot overwrite the previous partial group before
it is read. Both single-sequence and batched paths use this order.

Verify writes at most eight rows. The ring retains the preceding partial
four-token group and all speculative rows (`32 >= 4 + 8`, with 20 slots of
margin). Rollback reduces `pos` and `sp_grp_done` without copying ring data;
continuation overwrites rejected keys and re-pools affected groups. Pooling's
FP32 operation order and BF16 rounding boundaries remain unchanged in `off`.

## Packed row layouts

Every packed row is a multiple of 16 bytes. Low nibbles hold even dimensions.

| Cache | BF16 | FP8 | FP4 |
| --- | ---: | --- | --- |
| Latent, 512 dimensions | 1,024 B | 16 E8M0 scales + 512 E4M3 bytes = 528 B | 32 E4M3 scales + 256 E2M1 bytes = 288 B |
| Group key, 128 dimensions | 256 B | 4 E8M0 scales + 12 zero pad bytes + 128 E4M3 bytes = 144 B | 4 E8M0 scales + 12 zero pad bytes + 64 E2M1 bytes = 80 B |

FP8 uses 32-element blocks and the smallest representable power-of-two scale
with `amax / scale <= 448`. Zero blocks have zero scale and payload bytes.
E4M3 conversion uses finite saturation and nearest-even rounding. Power-of-two
scaling uses `ldexpf` to handle tiny subnormal inputs without reciprocal overflow.

FP4 uses the existing `kvp::COMP_ROW` and `kvp::IDX_ROW` numeric contracts:
`E2M1(nibble) * E4M3(scale)` for 16-element latent blocks, and
`E2M1(nibble) * E8M0(scale)` for 32-element group blocks. Nonzero latent scales
round `amax / 6` to E4M3, with minimum scale `2^-9` and maximum 448. Consequently,
FP4 latent values saturate at magnitude 2,688. Nonzero index scales have a
minimum of `2^-126`. Zero blocks are explicit. Non-finite inputs are sanitized,
and rounding at the BF16 maximum steps toward zero if reconstruction would
overflow. Neither codec emits a NaN scale or non-finite reconstructed key.

Sparse attention, both indexer scorers, and DFly2 dispatch format templates
once per launch. Flash attention unpacks eight BF16 values directly into its
aligned shared tile; rotary keys retain `cp.async`. Per-thread async waits and
CTA barriers publish both kinds of writes, and the final tile barrier protects
buffer reuse. DFly2 draft rows, sparse rotary keys, and all SWA caches remain
BF16.

## Memory at 1,048,576 tokens

GiB below use `2^30` bytes and the full 12 sparse / 30 SWA layer configuration.

| Component | off | fp8 | fp4 |
| --- | ---: | ---: | ---: |
| Sparse latent keys | 12.000000 | 6.187500 | 3.375000 |
| Sparse rotary keys, BF16 | 1.500000 | 1.500000 | 1.500000 |
| Pooled index keys | 0.750000 | 0.421875 | 0.234375 |
| Token-key rings | 0.000092 | 0.000092 | 0.000092 |
| All 528-slot SWA rings | 0.016994 | 0.016994 | 0.016994 |
| Device 3D position history | 0.011719 | 0.011719 | 0.011719 |
| **Total** | **14.278805** | **8.138180** | **5.138180** |

With the supplied 6,526 MiB free after model/runtime startup, FP4 leaves about
0.235 GiB after this cache, a 0.75 GiB vision encoder, and one 256 MiB score
scratch allocation. This is a byte-budget projection for one full sequence;
allocator granularity, additional sequences or work buffers, and runtime peaks
still need measurement. FP8 is the higher-precision fallback; its full 1M
cache exceeds that free-memory budget and needs a shorter context or additional
memory released elsewhere. Neither format changes expert residency policy.

## Bounded scoring and snapshots

The engine allocates at most `64 * 1024 * 1024` FP32 scores per work buffer.
`slice_m = min(M, max_floats / max(1, num_groups))` bounds each launch. Query,
head-weight, position, top-k, and count pointers advance together; score scratch
is reused on the same stream. An 8,192-row chunk runs in one pass through
8,192 groups (32K tokens), and in 256-row slices at 262,144 groups (1M).
Selection and score arithmetic are unchanged by slicing.

Cache row and scratch byte offsets use `size_t`; token positions remain int32
with an explicit context-range check before allocation. Snapshots carry the
format, validate all byte sizes before loading, and always save/load the entire
8 KiB token ring with no delta-prefix sharing. Persisted session identities
include the format and ring layout, preventing reuse across incompatible modes.

## Validation

`test_hy4_kernels --kv` is also included in the default full run. It covers
independent codec byte/round-trip oracles (zeros, subnormals, outliers, signs,
non-finite input), guarded writes, ring/linear parity for chunks 3/5/17/100,
all verify lengths and accepted prefixes, both indexer scorers and selection,
sliced/unsliced parity, sparse SIMT/flash/batched attention, DFly2 with BF16
draft rows, and the last cache row and all 262,144 groups at 1M.

Run on the GPU workstation using its compiled test binary:

```sh
./test_hy4_kernels --kv
HIVE_HY4_INDEXER_OPT=1 ./test_hy4_kernels --kv
compute-sanitizer --tool memcheck --error-exitcode 1 ./test_hy4_kernels --kv
compute-sanitizer --tool racecheck --error-exitcode 1 ./test_hy4_kernels --kv
compute-sanitizer --tool synccheck --error-exitcode 1 ./test_hy4_kernels --kv
```

Local checks can compile the CUDA translation units without a GPU. Numerical
execution, sanitizer results, measured peak VRAM, and model-quality comparisons
must be recorded from the workstation; they have not been established locally.
