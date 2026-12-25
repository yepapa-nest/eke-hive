# Configuration

This page lists every setting Eke Hive reads: the launcher keys, the `hived` command line, the engine
environment switches and the HTTP request fields. For each engine switch it gives the default in the code, the
value in the recommended configuration ([`config/hive.env`](../config/hive.env)) and, where one exists, the
measurement that decided it. The measurements themselves are described in [performance.md](performance.md).

Internal identifiers keep the short name: the daemons are `hived` (DeepSeek-V4.1-Flash), `hived_glm` (GLM-5.3-Flash) and `hived_qwen`
(Qwen3.8-Flash-Next) — the same source built with each family's types —, the CLI is `hive`, variables start with `HIVE_`.

## Model families

The launcher reads the checkpoint's `config.json`: `model_type` `glm5_next` selects GLM-5.3-Flash (`hived_glm`), `qwen4_exp`
Qwen3.8-Flash-Next (`hived_qwen`), `qwen3_5` Qwen3.8-27B (`hived_q27`), anything else DeepSeek-V4.1-Flash (`hived`); `HIVE_MODEL_FAMILY=deepseek|glm|qwen|q27` overrides it. The
configuration file follows the family: [`config/hive.env`](../config/hive.env) for DeepSeek, [`config/glm.env`](../config/glm.env) for GLM,
[`config/qwen.env`](../config/qwen.env) for Qwen3.8-Flash-Next ([qwen.md](qwen.md)), [`config/q27.env`](../config/q27.env) for Qwen3.8-27B
([q27.md](q27.md)), unless `HIVE_CONFIG` names one.

- **Launcher keys, the API server settings and the HTTP request fields** apply to every family (differences are noted).
- **Daemon-level switches** (scheduler, sessions, prefix sharing, the speculative-decoding gate, `HIVE_CACHE_FIT`,
  `HIVE_CACHE_RESERVE_MB`, `HIVE_CACHE_PRIOR`, sleep) are read by the shared `hived.cpp` and apply to both:
  `HIVE_CACHE_FIT`, `HIVE_CACHE_RESERVE_MB`, `HIVE_CACHE_PRIOR`(`_TOPJ`), `HIVE_PREFIX_SHARE`, `HIVE_PREFIX_ADAPTIVE`,
  `HIVE_PREFIX_EXTRA_CHUNKS`, `HIVE_MTP_GATE2`, `HIVE_MTP_GATE3`, `HIVE_MTP_BATCH`, `HIVE_WARM_DEFER`, `HIVE_DEFER_CKPT`,
  `HIVE_CKPT_HISTORY`, `HIVE_IMAGE_CKPT`, `HIVE_BATCH_*`, `HIVE_START_ASLEEP`, `HIVE_SLEEP_VMM`, `HIVE_SLEEP_PREPIN`,
  `HIVE_GRACEFUL_STOP_S`, `HIVE_TRACE_MTP`.
- **Engine switches of the DeepSeek runtime** (`HIVE_DECODE_*`, `HIVE_PREFILL_*`, `HIVE_CPU_*`, `HIVE_ENGRAM_*`, `HIVE_STAGING`,
  `HIVE_PREFETCH*`, the kernel switches, and the `hived` flags `--gpu-share`, `--promote`, `--promote-misses`, `--prefill-tile`,
  `--decoder-tail`, `--decoder-replay`, `--engram`) apply to DeepSeek only.
- **GLM's own switches** (`HIVE_GLM_*`) are listed in [glm.md](glm.md#switches-of-this-family).
- **Qwen3.8-Flash-Next's own switches** (`HIVE_QWEN_*` — VRAM budget, device routing, PLE table placement, MTP) are listed in
  [qwen.md](qwen.md#switches-of-this-family); its expert store is the GLM family's, so the `HIVE_GLM_*` switches of that store apply to it.
- **Qwen3.8-27B's own switches** (`HIVE_Q27_*` — placement under a VRAM budget, the KV tier, DFlash2 drafter, low-precision copies) are
  listed in [q27.md](q27.md).

## How configuration works

All scripts in `scripts/` load their settings through `scripts/lib.sh`:

1. Variables already set in the **environment** win.
2. Then the file named by **`HIVE_LOCAL_ENV`** (your own settings).
3. Then the **configuration file**: `HIVE_CONFIG` if set (a relative path that does not exist from the current directory is
   taken from the repository root), otherwise `config/glm.env` for a GLM checkpoint and `config/hive.env` for DeepSeek — the
   configurations the published numbers were measured with. Do not edit them; override them. A missing file is an error.

Both files are `KEY=value` lines, one per line, taken literally (no quotes, no shell expansion, `#` starts a
comment line). `scripts/hive-start.sh` then passes **every** `HIVE_*` variable into the container by value, so
the daemon and the API server see exactly what you set. Command-line flags of `hive-start.sh` override the
corresponding keys, and any flag it does not know is passed on to `hived`. See [install.md](install.md) for the
step-by-step setup.

Most engine switches are read once when the daemon starts; change them and restart.

### Model and VRAM profile

Instead of picking a configuration file, name the model and the card in two lines (environment or `HIVE_LOCAL_ENV`):

```
HIVE_MODEL=ds          # ds (DeepSeek-V4.1-Flash) · glm (GLM-5.3-Flash) · fn (Qwen3.8-Flash-Next) · 27b (Qwen3.8-27B)
HIVE_VRAM_GB=24        # 96 (default) · 72 · 48 · 32 · 24 · 16 · 12 · 8 · 0 = CPU only
```

`scripts/lib.sh` (`hive_apply_profile`) then derives:

| | derived value |
|---|---|
| checkpoint | `HIVE_CKPT` = the first `<dir>/<name>/config.json` over `HIVE_MODELS_DIR` (colon list, default `/models`), names from `config/profiles/<model>.env` |
| family / daemon | `HIVE_MODEL_FAMILY` from the profile; `HIVE_VRAM_GB=0` sets `HIVE_GPU=none` and starts the family's CPU daemon (`hived_ds_cpu`, `hived_glm_cpu`, `hived_qwen_cpu`, `hived_q27_cpu`) |
| VRAM cap | `HIVE_VRAM_LIMIT_MB` = GB × 1024 below 96; 96 leaves it unset (the whole card) |
| knobs | `config/profiles/<model>-<size>.env`. The measured sizes are 96 / 72 / 48 / 32 GB (the table in the [README](../README.md#performance-by-vram-size)); their files hold the measured overrides, each with its measurement in a comment: GLM — layer-major prefill blocks and row block (`HIVE_GLM_PREFILL_TILES`, `HIVE_GLM_PREFILL_ROWBLOCK`), `--max-chunk 8192` with `HIVE_GLM_KV_BASE=4096` (72 / 48), single-stream MTP with its experts lent to the cache (`HIVE_MTP_BATCH=0`, `HIVE_GLM_MTP_LEND=1`), `HIVE_GLM_CPU_CHUNKS=4` (48), the lean set at 32; FN — `HIVE_QWEN_GRAPH_ROWS=8` (48 / 32) and `HIVE_QWEN_HYB_PCIE=4` (48); 27B — `--max-ctx 262144` (the engine's KV tier keeps every context, [q27.md](q27.md#vram-budget-and-the-kv-tier)); DS — none. Smaller cards (24 / 16 / 12 / 8 GB) start from the lean set of [vram-footprint.md](vram-footprint.md) §2 (`--max-chunk 4096`, `--max-batch 1`, 2 sessions, `--max-ctx 32768`, reserve 1,700 / 500 MiB), then no MTP and no images, then layers on the CPU (§3.2) — estimates (**E**), not measured. They are data files, not code |
| big table | DS Engram (203 GB, `HIVE_ENGRAM_SSD`; CPU only `HIVE_DS_CPU_ENGRAM=mmap`) and FN PLE (47.7 GB, `HIVE_QWEN_PLE=ssd`) stay on disk when installed RAM − 8 GiB is below the profile's RAM-mode need (`HIVE_PROFILE_RAM_GB` vs `HIVE_PROFILE_RAM_GB_SSD`) |
| RAM wait | `HIVE_RAM_WAIT_GB` = the need of the chosen placement |

Precedence is unchanged: the environment, `HIVE_LOCAL_ENV` and an explicitly set `HIVE_CONFIG` win over the profile; the family's shipped
configuration fills whatever the profile leaves open. Without `HIVE_MODEL` nothing of this runs.

Pre-flight (`hive_profile_preflight`, printed as `[profile] …`): MemAvailable below the need and a checkpoint smaller than the full
download (`HIVE_PROFILE_DISK_GB`) are warnings; a disk-resident table on a rotating disk and less than 2 GB free under `HIVE_STATE_DIR` too.
The start stops only when the installed RAM − 8 GiB cannot hold the need even with the table on disk (or with an explicit RAM setting —
the message names the switch to change). `HIVE_DRY_RUN=1 scripts/hive-start.sh` prints the resolved `HIVE_*` settings and the daemon
command line without docker or a GPU; `tools/test_profiles_cpu.sh` dry-runs every combination.

### Value conventions

- **On/off switches** (the large majority): unset, empty or `0` means off; any other value means on. Off is
  always the code path that existed before the switch was added.
- **Numeric switches** are parsed leniently: a value that is out of range or not a number falls back to the
  documented default instead of failing the start.
- A few older switches are parsed as integers (`atoi`): they are on only for a non-zero number, so `true` turns
  them **off**. These are marked *integer* below (`HIVE_IDX_TC`, `HIVE_IDX_F32`, `HIVE_HC_FUSE2`,
  `HIVE_MX_GEMM`, `HIVE_MX_PREFILL`, `HIVE_HC_MIX_ROWS4`, `HIVE_ATTN_FLASH32`, `HIVE_FUSE`, `HIVE_MX`; on GLM also
  `HIVE_GLM_DEFER`, `HIVE_GLM_PREFETCH`, `HIVE_GLM_PROF`, `HIVE_GLM_CPU_BALANCE`, `HIVE_GLM_HC_CUBLAS`, `HIVE_GLM_DEBUG`).
- Engine switches read by hived that are **on by default**: `HIVE_FUSE`, `HIVE_MX`, `HIVE_HEAD_ROWS` (set to `0` to turn off) and
  `HIVE_SLEEP_PREPIN` (only the exact value `0` turns it off). The server's `HIVE_TOOL_STREAM` and the layer-yield
  `HIVE_BATCH_COALESCE_MS` default are on as well (their own tables below).

Verdict column wording: *adopted* = measured and switched on in `config/hive.env`; *adopted, no separate A/B* =
switched on as part of a group (most of them together in step 1, "opt-in features + tuning") without a
standalone measurement on record; *rejected* = measured and
left off; *diagnostic* / *comparison* = exists for measurement or for testing a kernel against its predecessor,
not for production; *experimental* = implemented but never measured as a standalone change. "Step N" refers to
the step table in [performance.md](performance.md#steps-in-order). "c1/c4/c8" are decode throughput at 1, 4
and 8 concurrent streams.

## Launcher keys

Read by the scripts in `scripts/` (and forwarded into the container). The second column is the value in `config/hive.env` /
`config/glm.env`; keys without a value there have no default — `hive-start.sh` stops if they are unset.

| Key | Shipped (DeepSeek / GLM) | Meaning |
| --- | --- | --- |
| `HIVE_CKPT` | (required) | Checkpoint directory on the host (`config.json`, `*.safetensors`, `tokenizer.json`, `encoding/`, `inference/`) |
| `HIVE_CKPT_MOUNT` | `/model` | Where the checkpoint is mounted inside the container (read-only) |
| `HIVE_STATE_DIR` | `<repo>/run` | Host directory mounted at `/out`: logs, daemon socket, Engram constants, warm-start file |
| `HIVE_LOCAL_ENV` | — | Your settings file (see above) |
| `HIVE_CONFIG` | by family | Base configuration file (see [Model families](#model-families)) |
| `HIVE_MODEL_FAMILY` | from `config.json` | `deepseek` or `glm` — overrides the family detected from the checkpoint |
| `HIVE_IMAGE` | `eke-hive:latest` | Docker image |
| `HIVE_CONTAINER` | `hived` | Container name |
| `HIVE_DOCKER_RESTART` | — (unset) | Optional Docker `--restart` policy passed by `hive-start.sh` (`no`, `always`, `unless-stopped`, `on-failure`, `on-failure:N`, e.g. `on-failure:3` for automatic recovery after unexpected software crashes) |
| `HIVE_GPU` | `0` | GPU index |
| `HIVE_PORT` | `8430` | HTTP port of the API server (host network) |
| `HIVE_CACHE_MB` | `68000` / `60000` | VRAM expert cache in MiB → `hived --vram-cache-mb`; ignored while `HIVE_CACHE_FIT=1` (both shipped configurations) |
| `HIVE_MAX_CTX` | `262144` / `262144` | Maximum context length → `--max-ctx` |
| `HIVE_MAX_CHUNK` | `16384` / `16384` | Prefill chunk (rows per sub-chunk) → `--max-chunk` |
| `HIVE_CPU_THREADS` | `16` / `32` | CPU expert worker threads, split over the NUMA nodes → `--cpu-threads` |
| `HIVE_MAX_BATCH` | `8` / `8` | Sequences in one decode batch → `--max-batch` |
| `HIVE_HOST_SESSION_MB` | `98304` / `98304` (also `config/q27.env`) | RAM budget for conversations evicted from the VRAM session pool → `--host-session-mb` (hived default 32768; oldest dropped first). `scripts/lib.sh` caps shipped defaults on smaller hosts to 25 % of (installed RAM − `HIVE_RAM_WAIT_GB` − 8 GiB), or 50 % when `HIVE_QWEN_PLE=ssd`, and up to 60 % when explicitly set by the user (floor 4096). A 145K-token GLM conversation keeps ~3 GB: twelve of them, then the first one again, 37.0 s → 1.6 s to the first token ([performance.md](performance.md#steps-in-order-1) GLM step 27) |
| `HIVE_DAEMON_ARGS` | `--gpu-share 0 --promote 8 --prefill-tile 3 --decoder-replay` / — | Extra `hived` arguments (empty when unset) |
| `HIVE_RAM_WAIT_GB` | `480` / `390` | `hive-start.sh` waits (up to 10 min) until the previous `hived` has exited and this much RAM is available; values above the installed RAM are clamped to MemTotal − 8 GiB. Use ~360 in SSD mode |
| `HIVE_START_WAIT_OTHERS` | `1` | `hive-start.sh` waits for every other GPU daemon (`hived`, `hived_glm`, `hived_qwen`, `hived_q27` and the CPU daemons) to exit before it starts. `0` = wait only for the RAM (`HIVE_RAM_WAIT_GB`): for running a second model beside one that stays up (asleep, or two daemons under VRAM caps — see `HIVE_VRAM_BALLAST_RELEASE`). CPU-only starts (`HIVE_GPU=none`) never wait for GPU daemons |
| `HIVE_BUILD` | `build` | Build directory under `engine/`. `hive-start.sh` ignores a value from the shell on purpose and uses only `--build DIR`; `build.sh` and the test scripts use it |
| `HIVE_START_ASLEEP` | off | Start in the sleeping state (see [Sleep and wake](#sleep-and-wake)); `hive-start.sh` then only requires 14,000 MiB of free VRAM instead of cache + 12,000 MiB (with `HIVE_CACHE_FIT` on: 12,000 MiB + `HIVE_CACHE_RESERVE_MB`; with `HIVE_VRAM_LIMIT_MB` set: that value) |
| `HIVE_SLEEP_LEVEL` | `1` | `hive-sleep.sh sleep`: 1 = free the expert cache · 2 = also move session KV to RAM · 3 = also move dense weights, work buffers and cuBLAS state to host (needs `HIVE_SLEEP_VMM=1` or `HIVE_START_ASLEEP=1`, otherwise the daemon uses 2) |
| `HIVE_SLEEP_TIMEOUT_S` | wait forever | `hive-sleep.sh`: give up sleeping if running requests take longer |
| `HIVE_SLEEP_LOG` | — | `hive-sleep.sh` log file |
| `HIVE_HOOK_BEFORE_SLEEP`, `HIVE_HOOK_SLEEP_FAILED`, `HIVE_HOOK_AFTER_SLEEP`, `HIVE_HOOK_AFTER_WAKE` | — | Shell commands run by `hive-sleep.sh` around sleep/wake (e.g. to stop and resume routing traffic in a front proxy) |

`scripts/hive-start.sh` flags: `--build DIR`, `--vram-cache-mb N`, `--max-ctx N`, `--max-chunk N`, `--port P`,
`--cpu-threads N`, `--max-batch N`; anything else is appended to the `hived` command line.

### Adapting to your machine

The values in `config/hive.env` and `config/glm.env` are the reference machine's (RTX PRO 6000 96 GB, 32-core Threadripper, 1 TB RAM).
The ones that depend on the hardware, and how to set them elsewhere:

| Key | Reference | How to choose |
| --- | --- | --- |
| `HIVE_CPU_THREADS` | 16 / 32 | DeepSeek: physical cores of the NUMA node that holds the GPU; the CPU expert pool is DRAM-bandwidth bound, so more threads than that do not help (8/12/24 measured: no gain). GLM: all physical cores of both nodes (its CPU phase is larger; 24 → 32 measured +3 % c1, 79 → 86 GB/s) |
| `HIVE_CACHE_MB` / `HIVE_CACHE_FIT` | 68000 / on | With `HIVE_CACHE_FIT=1` the cache takes the VRAM left after the dense weights, sessions and `HIVE_CACHE_RESERVE_MB`; `HIVE_CACHE_MB` only matters when FIT is off (VRAM − ~12 GB − reserve). A smaller card means a smaller cache and a higher CPU share, not a failure |
| `HIVE_RAM_WAIT_GB` | 480 / 390 | Below the installed RAM (the start script clamps to MemTotal − 8 GiB); ~360 in SSD mode |
| `HIVE_ENGRAM_SSD` | off | Turn on with less than ~512 GB of RAM (295 GB resident, needs a fast NVMe: ~48 random row reads per token) |
| `HIVE_PREFILL_HOST_MB`, `HIVE_CKPT_PINNED_POOL_MB` | 1920, 4096 | Pinned host buffers for prefill tiles and prompt checkpoints; lower them when RAM is tight (checkpoints then fall back to pageable copies) |
| `HIVE_MAX_CTX`, `HIVE_MAX_BATCH` | 262144, 8 / 262144, 4 | DeepSeek reserves session KV per slot in VRAM (`session pool` line in the log); fewer or shorter sessions free VRAM for the cache. GLM maps KV as conversations grow ([glm.md](glm.md#context-and-kv-memory)). DeepSeek-V4.1-Flash and GLM-5.3-Flash accept up to `1048576` (their checkpoints declare 1,048,576 positions) — measured in the [README](../README.md#reference-1m-token-context-glm-53-flash-deepseek-v41-flash) |

## `hived` command line

Flags marked DeepSeek in [Model families](#model-families) do nothing in `hived_glm` (GLM uses `HIVE_GLM_PROMOTE` and
`HIVE_GLM_PREFILL_TILES` instead). The launcher always passes `--ckpt`, `--engram`, `--sock`, `--vram-cache-mb`, `--cpu-threads`, `--max-ctx`,
`--max-chunk` and `--max-batch`, plus `HIVE_DAEMON_ARGS`.

| Flag | Default in `hived` | Launcher value | Meaning |
| --- | --- | --- | --- |
| `--ckpt DIR` | `$HIVE_CKPT` (error if neither is given) | `/model` | Checkpoint directory |
| `--engram DIR` | — (required when Engram layers are loaded) | `/out/engram` | Engram hash constants written by `scripts/prepare.sh` |
| `--sock PATH` | `/tmp/hive.sock` | `/out/hive.sock` | Unix socket the API server talks to |
| `--vram-cache-mb N` | 70000 | 68000 | VRAM expert cache size; ignored when `HIVE_CACHE_FIT` is on |
| `--max-ctx N` | 262144 | 262144 | Maximum sequence length |
| `--max-chunk N` | 4096 | 16384 | Rows per prefill sub-chunk (and size of the work buffers) |
| `--prefill-tile N` | 1 | 3 | Sub-chunks processed layer-first in one pass, so each layer's experts stream once per tile |
| `--prefill-threshold N` | 1024 | — | Chunks with at least this many rows use the streaming prefill path; shorter ones use the decode-style path. Measured at 512: −11 % follow-up TTFT alone, no gain together with `HIVE_PREFIX_EXTRA_CHUNKS=0` — not adopted |
| `--max-batch N` | 8 | 8 | Sequences in one decode batch |
| `--max-sessions N` | 2 (raised to at least `--max-batch`) | — | Sessions whose KV is pre-allocated in VRAM at start |
| `--host-session-mb MB` | 32768 | — | RAM budget for sessions evicted from the VRAM pool (oldest dropped first) |
| `--ckpt-min-tokens N` | 256 | — | Prompts shorter than this get no prompt checkpoint |
| `--hint-min-tokens N` | = `--ckpt-min-tokens` | — | Boundary hints (`HIVE_PREFIX_SHARE`) shorter than this are not cut into a shared snapshot |
| `--cpu-threads N` | 16 | 16 | CPU expert workers. 8/12/24 measured: no gain |
| `--promote N` | 4 | 8 | Experts promoted into the VRAM cache per token (side stream). 4/16 measured: no gain |
| `--promote-misses N\|auto\|auto:N` | off | — | Instead of score-based promotion, promote up to N of this step's misses (`auto` = up to 32, at most a quarter of the unique misses). Measured: with it on, c4 −14 % (performance.md) — kept off |
| `--gpu-share N` | 1 | 0 | Decode misses per layer copied to the GPU through staging instead of computed on the CPU (the adaptive split below still applies) |
| `--decoder-tail N` | 2688 (= 128 × 21) | — | Prefill computes decoder layers (20+) only for the last N rows; 0 = off |
| `--decoder-replay` | off | on | Decoder tail = attention window (128) and the tail rows do not see window keys before the replayed span — the "bounded replay" deployment recipe from the model's technical report. An approximation by design: not bit-identical to the reference computation |
| `--no-mtp` | MTP on | — | Do not load the MTP (DSpark) draft head; no speculative decoding |
| `--mtp-max K` | 0 = whole draft block | — | Upper bound on drafts verified per step. 2/3 measured: no gain |
| `--mtp-conf F` | −1 | — | Confidence threshold (logit) a draft must reach to be submitted. 0.3 measured: no gain |
| `--cache-state PATH` | `/out/cache-state.bin` | — | Warm-start file: resident expert keys are saved every 60 s and loaded first at start; `""` = off |
| `--no-vision` | vision on | — | Do not load the vision encoder |
| `--vision-eager` | lazy | — | Load the vision encoder at start instead of at the first image (lazy mode also unloads it after 120 s idle) |
| `--vision-max-patches N` | 0 = model maximum | — | Cap on image patches (tests) |
| `--busy-chunk N` | 0 = no split | — | Prefill chunk size while other sequences are decoding |
| `--decode-share F` | 0.34 | — | Wall-clock share given to running decoders between prefill chunks |
| `--start-asleep` | off | — | Same as `HIVE_START_ASLEEP=1` |
| `--max-layer N` | −1 = all | — | Load only layers 0..N (partial checkpoints, tests) |
| `--fake-head` | off | — | Deterministic fake logits; for protocol tests on partial checkpoints |

## Engine switches

Default = behaviour when the variable is unset. "hive.env" = value in `config/hive.env` (— = not set there). The tables below
are the DeepSeek runtime's switches plus the shared daemon-level ones listed in [Model families](#model-families) (those are
read by `hived_glm` too; `config/glm.env` sets `HIVE_CACHE_FIT`, `HIVE_CACHE_RESERVE_MB`, `HIVE_CACHE_PRIOR`, `HIVE_PREFIX_SHARE`,
`HIVE_PREFIX_ADAPTIVE`, `HIVE_PREFIX_EXTRA_CHUNKS`, `HIVE_PREFIX_FIRST_TURN`, `HIVE_MTP_GATE2`, `HIVE_MTP_GATE3` and `HIVE_SLEEP_VMM`). GLM's own switches:
[glm.md](glm.md#switches-of-this-family).

### Loading and start-up

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_LOAD_PAR` | off | `1` | Read all expert layers and both Engram tables in one parallel O_DIRECT pass (aligned chunks → bounce buffer → final place), overlap pinning, pre-read dense tensors. `1`/non-number = 8 threads, N = N (≤ 64). On failure falls back to the per-layer loader | adopted (step 13, with `HIVE_LOAD_PREFAULT`): disk 1.0 → 7.3 GB/s, cold start 484 → 88–90 s, host copies checksum-identical |
| `HIVE_LOAD_PREFAULT` | off | `1` | Allocate the expert arena and Engram memory before the dense load and fault the pages in on N threads (`1` = 16, ≤ 64) while dense weights load | adopted (step 13) |
| `HIVE_LOAD_CHUNK_MB` | 32 | — | Read size for `HIVE_LOAD_PAR` (1–1024 MiB) | — |
| `HIVE_LOAD_BUFFERED` | off | — | Buffered `pread` instead of O_DIRECT (comparison / fallback) | comparison |
| `HIVE_ENGINE_CPU` | GPU's NUMA node | — | Pin the engine thread to this CPU number (default: the CPUs of the GPU's NUMA node) | — |
| `HIVE_GRACEFUL_STOP_S` | 0 = exit at once | — | On SIGTERM/SIGINT finish running requests for up to N s, then cancel them and exit 0. A chunk already running is not interrupted | experimental |

### VRAM expert cache and promotion

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_CACHE_FIT` | off | `1` | Size the expert cache after the session pool is allocated: free VRAM minus `HIVE_CACHE_RESERVE_MB`. `--vram-cache-mb` is then ignored | adopted (step 10): +81 slots |
| `HIVE_CACHE_RESERVE_MB` | 2400 | — | VRAM left free by `HIVE_CACHE_FIT` (lazy vision encoder, image patches, graph growth) | 1800 rejected: image requests ran out of VRAM |
| `HIVE_GRAPH_VRAM_FLOOR_MB` | 128 | — | Free VRAM kept before a new decode CUDA graph is instantiated, plus one vision encoder load while it is unloaded; graphs not launched for the longest time are destroyed to keep it (captured again on later use) | One graph per (layer, rows, attention bucket) stayed for the process lifetime: 12 h of production traffic took 450 MiB of the reserve and left 136 MiB after loading the encoder |
| `HIVE_VRAM_LIMIT_MB` | unset | — | Run as if the card had this many MiB (GPU daemons `hived`, `hived_glm`, `hived_qwen`, `hived_q27`; ignored by the CPU-only daemons). Everything counts: CUDA context (measured with NVML before / after it is created; 984 MiB estimate without NVML), weights (measured after loading), work buffers, sessions, KV, graphs, cuBLAS. After the weights load, a startup plan estimates the rest ([vram-footprint.md](vram-footprint.md) §1.3) and, if it does not fit beside `HIVE_CACHE_RESERVE_MB`, lowers in this order and logs each step (`[hived] VRAM plan:`): DeepSeek host tiles → `--prefill-tile` → `HIVE_STAGING` → `HIVE_MTP_BATCH` → halve `--max-chunk` (≥ 1,024) → halve `--max-batch` with `--max-sessions` capped at it. If the weights alone, or the lowest settings, do not fit: prints the shortfall and the number of layers that would have to leave the GPU, and exits with code 2. Then a ballast (allocated in 32 MiB pieces) holds the rest of the card, so `HIVE_CACHE_FIT`, KV growth, vision and wake all see the smaller card; stats report used / total without it (`vram.limit_ballast_mib`). **DeepSeek (`hived`):** at `[hived] ready` the ballast goes back to the card and the headroom left inside the limit is kept as a reserve for the life of the process: runtime allocations (vision encoder, image buffers, growth buffers) come out of the reserve and are refused past it even when the card has free memory (that memory belongs to other processes), and a refused allocation fails only its request (`DeviceOutOfMemory`) instead of aborting the daemon. Sleep does not refill what it frees; wake takes it back and the cap resumes. A buffer that came out of the reserve and is freed asleep (the vision encoder) gives its room back to the reserve at wake, so sleeping with the encoder loaded does not shrink the reserve. Stats then report the limit (`vram.total_mib` = limit, `free_mib` = reserve, `device_free_mib` = the whole card). GLM, Qwen and Q27 size KV and cache growth at runtime from the device's free memory, so they keep the ballast for the whole run (a refused allocation still fails only its request). `hive-start.sh` then requires exactly this much free VRAM instead of its 12,000 MiB + reserve rule. `HIVE_QWEN_VRAM_MB` (Qwen only) still works; it does not count the context | measured at 96 / 72 / 48 / 32 GB for all four families ([README](../README.md#performance-by-vram-size)) |
| `HIVE_VRAM_BALLAST_RELEASE` | off | — | With `HIVE_VRAM_LIMIT_MB`: the limit is held by a VRAM ballast for the life of the process (DeepSeek: by the reserve it is swapped for at ready, which already gives the rest of the card back). On, the ballast is freed just before `[hived] ready` and nothing caps the process afterwards: every startup decision (layer placement, VRAM plan, session pool, cache fit) is made under the limit exactly as without the switch, then the rest of the card is free for a second daemon (start them one after the other). Growth after start (KV, lent MTP experts, image buffers) then sees the card's real free memory instead of the limit | opt-in: GLM-5.3-Flash at 48 GB + Qwen3.8-27B at 32 GB on one 96 GB card — [README](../README.md#reference-two-models-on-one-card) |
| `HIVE_CACHE_ELASTIC` | off | `1` | Lend the prefill-only work buffers to the expert cache as extra slots while no prefill runs; a chunk larger than S rows takes back only the trailing slots it needs by a table update (no copy): `M <= 4096` reclaims the overlaid mid-chunk work region and leaves the remaining elastic slots resident, `4096 < M <= max_chunk` reclaims the full work region while keeping tile/staging slots, and multi-unit/tiled prefills reclaim all elastic slots. Value S = small-buffer rows (`1` = decode minimum) | adopted (step 10): +638 slots, reclaimed in 3.9 ms; joint A/B c4 +12 %, c8 +13 %; tiered partial reclaim keeps most elastic slots resident across short/mid delta prefills |
| `HIVE_CACHE_POLICY` | score policy | `seq` | `seq` = request-aware residency by expected use count. Tuning form `seq:alpha=8:pre=8:min=0.025:gd=0.999:od=0.99:idle=8`; unknown names fall back to the default policy | adopted (step 3): real-trace replay −5 to −8 % misses on natural language |
| `HIVE_PROMOTE_SCORE` | off | `1` | Score-based victim choice for promoted misses | adopted, no separate A/B |
| `HIVE_PHASE_SCORE` | off | `1` | Prefill observations weigh 1/M in the expert score; decode/verify keep full weight | adopted, no separate A/B |
| `HIVE_MTP_CACHE` | off | `1` | MTP draft misses join the promotion candidates | adopted, no separate A/B |
| `HIVE_PROMOTE_BYTES` | 0 = no cap | — | Byte cap on permanent promotions per step | experimental |
| `HIVE_CACHE_REUSE_STAGE` | off | `1` | Reuse a record already in a staging slot when promoting it (device-to-device copy), with an event so the slot is not overwritten early | adopted, no separate A/B |
| `HIVE_STAGING` | 8 | `96` | Staging slots (18.8 MB each) for DMA'd experts, clamped to 8–256 | adopted (step 1): 96 slots, 42K prefill −6 % |
| `HIVE_DECODE_COPY_PRIO` | off | `1` | Issue promotion copies after each layer's demand DMA (paced, per-layer byte budget) and give demand copies the higher stream priority | adopted (step 3): c8 +5 % |
| `HIVE_PREFILL_PAUSE_PROMOTE` | off | `1` | No promotions from decode steps between the chunks of a multi-chunk prefill (score decay continues) | adopted, no separate A/B |
| `HIVE_ENGRAM_ALIAS` | off | `1` | Place the Engram work buffers inside the attention q/o buffers (1,190 MiB reclaimed, bit-identical) | adopted, no separate A/B |

### Prefill

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_GROUPED_PREFILL` | off | `1` | Prefill MoE as grouped GEMMs (w1‖w3 → SwiGLU + quantisation → w2 → fixed-order accumulation); same kernel bodies, bit-identical per layer | adopted (step 2): MoE layers ×2.8–3.0 |
| `HIVE_TILE_GROUP_GEMM` | off | `1` | Merge the rows of several sub-chunks of a tile into one GEMM per expert | adopted, no separate A/B |
| `HIVE_PREFILL_HOST_TILES` | off | `1` | Sub-chunks beyond the VRAM-resident tiles keep their hidden state in pinned host memory, moved up and down per layer, so a long prompt is one forward pass (experts sent once per layer) | adopted (step 2) |
| `HIVE_PREFILL_HOST_MB` | 2 tiles | `1920` | Pinned budget for host tiles (1920 MiB = 3 tiles at chunk 16384 → 98,304 rows per pass) | adopted (step 6): 100K 19.65 → 17.77 s; 4 tiles left too little VRAM for vision |
| `HIVE_BATCH_PREFILL` | off | `1` | Prefill several waiting requests in one forward, layer-first, sharing the expert transfers; reuse, cancellation and errors stay per request | adopted (step 2): 3 × 16K concurrent 17.7 → 14.9 s |
| `HIVE_DMA_FRAC_PREFILL` | adaptive | `0.7` | Fixed share of streaming-prefill misses copied to the GPU (0 < F ≤ 1); decode is not affected | adopted (step 2): 42K −24 %. 0.9 within noise |
| `HIVE_PREFILL_BATCH_COPY` | off | — | Submit one expert record's host-to-device weight and scale copies as a batch during prefill staging. Requires CUDA 13 or later and driver support for `cudaMemcpyBatchAsync`. Other configurations use individual copies. | rejected (2026-12-02): GPU stream −0.7 % on top of scale packing, but service cold TTFT +1.97 % median (4/14 faster) and c8 128.6 → 105.0 tok/s |
| `HIVE_PREFILL_PACK_SCALES` | off | — | At model load, pack each backbone expert's UE8M0 scale bytes in blocks of 256 into pinned host memory. Prefill staging sends smaller packets and restores the original scale bytes on the GPU. Records that do not shrink use their original scales. Can be combined with `HIVE_PREFILL_BATCH_COPY`. | rejected (2026-12-02): lossless (46,080 backbone scales exact), H2D −4.96 % and GPU stream −5.4 %, but +2.47 GiB pinned RAM, cold TTFT −1.64 % median over 28 prompts (1K/4K −4.28/−3.43 %, 16K/32K +2.08/+0.76 %), and 66-case vision click/read 34 → 31 (p = 0.58) — kept off |
| `HIVE_DMA_FRAC` | adaptive | — | Fixed DMA share for **all** phases including decode | rejected: 0.9 gave decode −28 to −41 % |
| `HIVE_PREFILL_SPLIT` | fixed 0.7 | — | `balance` = per-layer-type cost model for the prefill CPU/DMA split | rejected: prefill 13–37 % slower |
| `HIVE_PREFETCH` | 0 | `96` | Records copied ahead of use during streaming prefill (bounded by the staging slots) | adopted (step 1) |
| `HIVE_PREFETCH_BYTES` | depth limit only | — | Byte cap on prefetch; `0` = no prefetch | experimental |
| `HIVE_PREFETCH_MIN_ROWS` | 32 | — | Only experts with at least this many rows are prefetched | — |
| `HIVE_PREFETCH_SCALE` | off | `1` | Scale the predicted rows by this chunk's size relative to the previous chunk (a short turn after a long one no longer prefetches tiny experts) | in the step-11 configuration; no effect in its A/B (the benchmark does not produce the case) |
| `HIVE_EARLY_STREAM` | off | `1` | Issue the first staging ring of H2D copies before the CPU share is prepared; same slots and order (bit-identical) | adopted, no separate A/B |
| `HIVE_ENGRAM_PAR` | off | `1` | Parallel Engram lookups (layers 1 and 14); sequential below 64 rows | adopted, no separate A/B |
| `HIVE_IDX_MSUB_ACTUAL` | off | `1` | Indexer sub-chunk rows sized from the actual sequence length (within the same scratch) | adopted, no separate A/B |
| `HIVE_IDX_MSUB_MAX` | 256 | — | Rows the indexer's top-k output buffer is sized for, the cap of that sub-chunk at long sequence lengths (2 MB at 256; `0` = the constructor's rows, 32 at a 1M context). Same values for every row count (`test_idx_tc`). Needs `HIVE_IDX_VIS_DEV`: on the mapped table more rows were slower | measured 2026-11-06, see performance.md |
| `HIVE_IDX_VIS_DEV` | on | — | The indexer's row loop reads visible counts from a device copy made by a small kernel, not from mapped pinned memory in every block (`0` = the mapped table) | measured 2026-11-06, see performance.md |
| `HIVE_ROUTER_MASK_DEV` | on | — | With `HIVE_CACHE_PRIOR`: the decode router tail reads the layer's resident-expert mask from a device copy made by a small kernel right before the router, not from pinned host memory for every row (`0` = the host table; also when the routed-expert count is not a multiple of 4) | measured 2026-11-11: logits and session image identical off vs on; 16K–48K reads 4–6 % faster with all six on |
| `HIVE_VERIFY_TAB_DEV` | on | — | With `HIVE_MTP_VERIFY2_FUSED`: the verify front's compressor and ring write read positions, compressor state and ring pointers from the device row table its first kernel fills, not from mapped pinned memory in every thread (`0` = the mapped tables) | measured 2026-11-11: logits and session image identical off vs on; 16K–48K reads 4–6 % faster with all six on |
| `HIVE_PF_POS_DEV` | on | — | Prefill RoPE kernels (q, kv, o, indexer query, compressed latents and keys) read row positions from a device copy made by a small kernel once per layer, not from mapped pinned memory in every thread (`0` = the mapped table; rows ≤ 8 always use it) | measured 2026-11-11: logits and session image identical off vs on; 16K–48K reads 4–6 % faster with all six on |
| `HIVE_PF_EMBED_DEV` | on | — | Prefill chunks send their embedding rows to the device once and expand them there (inside an existing work buffer), instead of the kernel reading mapped pinned memory once per hidden copy (`0` = the mapped rows; rows ≤ 8 always use them) | measured 2026-11-11: logits and session image identical off vs on; 16K–48K reads 4–6 % faster with all six on |
| `HIVE_PF_ENGRAM_DEV` | on | — | Prefill Engram layers send the looked-up rows to the device once (inside existing work buffers) and dequantize there, instead of the kernel reading mapped pinned memory byte by byte (`0` = the mapped rows; rows ≤ 8 always use them) | measured 2026-11-11: logits and session image identical off vs on; 16K–48K reads 4–6 % faster with all six on |
| `HIVE_PF_CPU_ROWS_DEV` | on | — | The prefill CPU share's gather and accumulate kernels read the row map from a device copy made by a small kernel, not from mapped pinned memory in every thread (`0` = the mapped table) | measured 2026-11-11: logits and session image identical off vs on; 16K–48K reads 4–6 % faster with all six on |
| `HIVE_TAIL_SPLIT` | off | `1` | Move the last chunk boundary so the final chunk is large enough for decoder-tail mode (not for image requests) | adopted, no separate A/B |
| `HIVE_PREFILL_TAIL_SHORT` | off | `1` | Decoder-tail layers (rows < threshold) use the short-prefill expert path (DMA cap + CPU) | adopted (step 10): 4K 4.20 → 3.65 s, 15K 5.54 → 5.06 s |
| `HIVE_PREFILL_MULTI_TAIL_SHORT` | off | `1` | Same for the upper layers of multi-unit forwards (host tiles, batched prefill) | adopted (step 10): 80K 14.74 → 14.14 s |
| `HIVE_PREFILL_SHORT_ADAPT` | off | `1` | Streaming layers with ≤ N rows use the adaptive DMA share instead of the fixed prefill share (`1` = 4096) | adopted (step 10): 15K 5.54 → 4.87 s |
| `HIVE_PREFILL_SMALL` | off | `256` | Chunks from N rows up to the prefill threshold (prompts under 1K) use the streaming expert path (ring DMA, prefetch, CPU); floor max(N, max_batch + 1, 9) | adopted (steps 10–11): 1K prompt 6.6 → 3.1 s |
| `HIVE_TAIL_MIN_ROWS` | off | `1` | Decoder-tail mode (with `--decoder-replay`, the bounded-replay approximation) also for `HIVE_PREFILL_SMALL` chunks with at least N rows (`1` or non-numeric = the lowest allowed: max(SMALL floor, decoder tail + 1)); never above the prefill threshold. Changes outputs of 256–1023-row follow-up chunks | adopted (2026-10-21, DeepSeek service at 72 GB): 390–758-token follow-up prefills 1.75–2.39 → 1.45–1.72 s; quality_eval 175 → 174/179, the three flipped items are prompts the switch does not touch (one chunk of ≥ 1,024 rows, or < 256 tokens) — run-to-run spread |
| `HIVE_SHORT_DMA_CAP` | 8 | `32` | DMA records per layer for short prefill (64 rows up to the threshold); decode stays at 8 | adopted (step 12); 64/96 within noise |
| `HIVE_DMA_BAND_SHORT` | 1.2 | `1.05` | Dead band of the adaptive DMA share for the two short-prefill kinds (decode and long streaming keep 1.2); on the short streaming kind pre-copied experts count toward the share | adopted (step 24): the short kinds' share sat at the edge of the ±20 % band — the GPU window ran 15–25 % past the CPU share in every short bucket (715 chunks of a service day) |
| `HIVE_PREFILL_BUDGET_MS` | 0 = off | — | Choose the next chunk length from the observed time of previous chunks (EMA, ≥ 1024 rows, safe boundaries only; not a latency guarantee) | experimental |
| `HIVE_MX_GEMM` | off (*integer*) | `1` | Tiled block-scaled tensor-core GEMM for prefill (fp8 and fp4 weights, K % 64 = 0) | adopted, no separate A/B |
| `HIVE_MX_PREFILL` | off (*integer*) | — | Earlier row-wise block-scaled tensor-core GEMM for fp4 prefill weights (superseded by `HIVE_MX_GEMM`) | comparison |
| `HIVE_IDX_TC` | off (*integer*) | `1` | Indexer scores on e2m1 × e2m1 tensor cores (prefill and decode) | adopted, no separate A/B |
| `HIVE_IDX_F32` | off (*integer*) | — | Indexer scores in fp32 without per-head bf16 rounding; exclusive with `HIVE_IDX_TC` | comparison |

### Decode kernels

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_FUSE` | **on** (*integer*) | — | Fused decode chain kernels (projections, norms, RoPE, router, shared experts, HC tail); bit-identical to the unfused chain. `0` = unfused | default |
| `HIVE_MX` | **on** (*integer*) | — | Block-scaled tensor-core grouped expert kernels; `0` = CUDA-core kernels | default |
| `HIVE_NO_GRAPH` | graphs on | — | Run eagerly instead of replaying per-layer CUDA graphs | diagnostic |
| `HIVE_DECODE_FUSED` | off | `1` | One launch per layer for resident experts: w1‖w3 → SwiGLU → quantise → w2 → accumulate | adopted (step 3): expert launches ×1.25–1.58 |
| `HIVE_DECODE_FUSED2` | off | `1` | Second expert kernel with a multi-stage `cp.async` pipeline | adopted (step 4): ×1.2–1.3 over step-3 kernels |
| `HIVE_DECODE_FUSED2_STAGES` | 4 | `4` | Pipeline depth 3, 4 or 6 | — |
| `HIVE_DECODE_FUSED3` | off | `1` | Third expert kernel (warp-level work, 128-byte contiguous stages per row); takes precedence over F2 | adopted (step 10): kernel ×1.1–1.2, bit-identical |
| `HIVE_DECODE_FUSED3_STAGES` | 4 | — | 3, 4 or 5 stages | 3 rejected |
| `HIVE_DECODE_FUSED3_PACKED_SCALES` | off | — | With `HIVE_DECODE_FUSED=1` and `HIVE_DECODE_FUSED3=1`, use the SM120 matrix instruction's byte selector to read each UE8M0 scale from a packed register. Applies to FUSED3 at 3, 4 or 5 stages with host or device group counts. | rejected (2026-12-02): microbench +0.42–2.82 % on 4-stage host path (72/72 cases identical), no reproducible service gain combined (cold TTFT +1.07 % median, warm c1/c4/c8 unchanged) |
| `HIVE_HEAD_ROWS` | on | — | Head kernel reads each vocabulary row once for all rows of the step (≤ 8; verify rows, MTP draft block); `0` = one pass per row. Bit-identical | adopted (step 22): 4 rows 1,169 → 911 µs, 8 rows 2,170 → 950 µs |
| `HIVE_DECODE_ATTN_FUSED` | off | `1` | Fused decode attention front (q, kv, compressor, indexer, top-k, sparse attention) with fewer launches; same top-k set | adopted (step 3): ×1.12–1.94 |
| `HIVE_DECODE_ATTN2` | off | `1` | Router, shared experts, q_a/q_b and wo_b GEMVs in one wave with a `cp.async` ring and warp-parallel top-k (bit-identical) | adopted (step 7): layer chain ×1.14–1.50; c1 +4 %, c4 +7 %, c8 +12 % |
| `HIVE_DECODE_MXTC` | **on** | — | SM120 native MXFP8 tensor-core (`m16n8k32` block-scaled) decode GEMVs (`M <= 16`) for `q_b`+RoPE / `E.wkv` (`M >= 1`) and `wo_b` / shared experts / `M0.main_proj` (`M >= 2`); `0` = fall back to scalar `attn2`/`gemm_bs` | adopted (step 37, 2026-11-28): at M = 8, `q_b` 3.56×, `E.wkv` 2.99×, shared 2.54×, `wo_b` 2.45× (`M = 16` 28.85×), `M0.main_proj` 1.84×; real-chat 600 W c1 +3.5 %, c2 +3.6 %, c8 +3.2 %, c16 +5.4 % |
| `HIVE_DECODE_ROUTER3` | off | `1` | Router v3 (`cp.async` input, parallel tail) | adopted (step 8) |
| `HIVE_DECODE_SPARSE3` | off | `1` | Sparse attention where G heads share key tiles (split order kept) | adopted (step 8) |
| `HIVE_DECODE_SPARSE3_G` | auto | — | G = 1, 2, 4 or 8; other values = automatic | 2 rejected |
| `HIVE_DECODE_SPARSE3_FP4_PAIR` | off | — | With `HIVE_DECODE_SPARSE3=1`, unpack both E2M1 values in each compressed KV byte together on SM120. Applies to compressed sparse attention in decode and verification at 1–8 rows. The scale multiplication uses FP32 and the result rounds to BF16. | rejected (2026-12-02): kernel −5.64 to −14.21 % across 24 cells (65,536 pairs and 48/48 buffers byte-identical), no reproducible service gain combined (cold TTFT +1.07 % median, warm c1/c4/c8 unchanged) |
| `HIVE_DECODE_QKV3` | off | `1` | q_a/kv weights issued early, per-row warp tail | adopted (step 8) |
| `HIVE_DECODE_HCMIX3` | off | `1` | HC-mix loads issued early | adopted (step 8) — the four v3 kernels together: layer chain ×1.05–1.14, bit-identical |
| `HIVE_HC_FUSE2` | off (*integer*) | `1` | `hc_mix` + `hc_pre_norm` in one launch (bit-identical) | adopted, no separate A/B |
| `HIVE_HC_DECODE_FUSED` | off | — | HC mix kernel also runs the Sinkhorn iterations in its last block (no side stream) | rejected: kernel ×5.5 but hidden behind another stream; c4 −5 % |
| `HIVE_HC_SINKHORN_PAR` | off | — | 16-lane Sinkhorn on the side stream only | rejected (no effect) |
| `HIVE_DECODE_GEMV2` | off | — | Decode dense GEMV / router / HC-mix variants with register preloads (bit-identical) | rejected: 0.5–0.97× |
| `HIVE_DECODE_PDL` | off | — | Programmatic dependent launch for those kernels | rejected (with `HIVE_DECODE_GEMV2`) |
| `HIVE_DECODE_TOPK2` | off | `1` | Decode indexer top-k in per-segment CTAs + merge (bit-identical) | adopted (2026-10-21): the 2026-10-01 "no effect" verdict was measured up to 80K context only. `test_decode_longctx` 403 cases byte-identical, 4K–524K; per layer at 524K: full-range layers 413 → 114 µs, candidate-source layer 909 → 280 µs (with IDXSCORE2: 97 / 245 µs) |
| `HIVE_DECODE_IDXSCORE2` | off | `1` | Indexer score kernel v2 (no bank conflicts, skips invisible blocks; bit-identical) | adopted with TOPK2 (2026-10-21): a 445K-token conversation's decode steps spent 4.78 → 3.20 ms (M = 2) and 5.28 → 3.58 ms (M = 3) in the indexer stage |
| `HIVE_DECODE_IDXSCORE2_KPT` | 2 | — | Keys per thread (1, 2, 4) for that kernel | — |
| `HIVE_DECODE_IDXSCORE_TC` | **on** | — | Extend SM120 FP4 tensor-core (`e2m1 × e2m1`) decode indexer scoring to full-context index-source layers (not only candidate-pool layers) when `HIVE_IDX_TC=1`; `0` = fall back to `HIVE_DECODE_IDXSCORE2` / scalar scoring | adopted (2026-12-15): `test_ds_decode_opts` 56/56 bit-identical to `indexer_scores_tc`; `pack+full_tc` vs `dec_idx_scores2` at 262K: M=1 1.75× cold (2.39× warm), M=4 2.74× (3.72×), M=8 3.33× (4.24×); real-chat 65K/130K decode +6.8 to +8.5 % |
| `HIVE_DECODE_ENGRAM_PREFETCH` | **on** | — | Precompute decode/verify Engram lookups, fused dequant-quant and `E.wkv` projection on a dedicated side stream during the preceding layer's MoE phase, leaving only `engram_gate` on the Engram layer's critical path (bit-identical; disabled under `HIVE_ENGRAM_SSD` or `HIVE_DECODE_STEP_GRAPH`); `0` = inline in `engram_dev` | adopted (2026-12-15): `engram_dequant_quant` 0-byte diff (out-of-place & in-place), M=4096 8.12×, M=16384 8.86×; decode `segA.engram` 1.125 → 0.904 ms (−19.6 %, M≤2 −24.6 %) at 0.88 MiB VRAM (0 cache slots lost) |
| `HIVE_ATTN_SPLITS` | 4 | — | Split-K factor of decode sparse attention when window + top-k > 256 | — |
| `HIVE_DECODE_HOST_FAST` | off | `1` | Reordered host work per decode layer (launch first, only experts in use; same device work) | adopted (step 5): c4 +6 % |
| `HIVE_DECODE_EARLY_ROUTE` | off | `1` | Publish routing right after the router, so host classification and GPU expert launches overlap the shared experts | adopted (step 12, fixed version): 2–8 concurrent ×1.07–1.08, bit-identical. The first version lost c4 −35 % / c8 −38 % |
| `HIVE_DECODE_UBATCH` | off | — | Two half-batch layer pipelines in batched decode | rejected: c8 +2 % (noise) |
| `HIVE_DECODE_STEP_GRAPH` | off | — | Whole decode step (40 layers + head) as one graph; a dispatcher thread serves CPU misses | rejected: engine thread CPU ~0 and −11 to −17 W, but c1 −9 % |
| `HIVE_DECODE_STEP_POLL_US` | 0 = spin | — | Step-graph dispatcher sleep between polls | (with step graph) |
| `HIVE_DECODE_STEP_SPIN_US` | 0 | — | Spin before sleeping when polling is on | (with step graph) |
| `HIVE_DECODE_STEP_TIMEOUT_MS` | 10000 | — | Upper bound for the GPU waiting on CPU results (safety value) | (with step graph) |
| `HIVE_DECODE_BLOCKING_SYNC` | off (spin) | — | Blocking wait instead of spinning on the per-layer routing sync | rejected: −7 W but c4 −6 % |
| `HIVE_DECODE_SYNC_SPIN_US` | 0 | — | Polling before the blocking wait | (with blocking sync) |

These GPU tests compare prefill transport modes, FUSED3 scale selectors and sparse-attention unpack kernels, respectively. The prefill test accepts a DeepSeek checkpoint directory or `-` for synthetic records.

```bash
scripts/hive-run.sh '"./$HIVE_BUILD/test_prefill_transport" "$HIVE_CKPT_MOUNT" 120'
scripts/hive-run.sh '"./$HIVE_BUILD/test_decode_moe" 24 96'
scripts/hive-run.sh '"./$HIVE_BUILD/test_decode_attn3" 12 1 4096,32768,131072 fp4-pair'
```

### CPU experts and the CPU/DMA split

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_CPU_GEMV2` | off | `1` | CPU fp4 GEMV v2: e2m1 straight to fp32, vectorised scales, prefetch (bit-identical) | adopted (step 7): c1 +3 %, 6–9 W lower |
| `HIVE_CPU_UNPACK2` | off | `1` | Vectorised unpacking of the CPU input activations | adopted (step 9): c8 +6.4 % |
| `HIVE_CPU_MULTIROW2` | off | `1` | K-tiled multi-row kernel for jobs with ≥ N rows (2–8; `1` = 5) | adopted (step 9): 1K prefill −7.8 %, c4 +2.8 % |
| `HIVE_CPU_E2M1_REG` | on | — | With `HIVE_CPU_GEMV2`: the e2m1 (MXFP4) multi-row kernel for 2–8 rows keeps its accumulators in registers (the row count is a template constant), whole weight rows; taken before `HIVE_CPU_MULTIROW2`. Bit-identical to the v2 kernel (`bench_expert_cpu` compares the bits); `0` = off | adopted: pool microbenchmark (`engine/tests/bench_e2m1_pool_cpu.cpp`, 3975WX, GB/s) R=2 88–104 → 93–107 · R=4 58–76 → 71–86 · R=8 31–38 → 31–39 |
| `HIVE_CPU_NVFP4_V2` | on | — | NVFP4 CPU expert kernels (GLM-5.3-Flash, Qwen3.8-Flash-Next and their CPU daemons): byte-shuffle unpack, 4 weight rows per pass for one row, register accumulators for 2–8 rows. The same operation chain per output as the reference kernel — bit-identical (`test_nvfp4_cpu` compares every bit); `0` = the reference kernels | adopted: pool microbenchmark (`engine/tests/bench_nvfp4_pool_cpu.cpp`) — numbers in `engine/src/cpu/expert_cpu_nvfp4.cpp` |
| `HIVE_CPU_FINE` | off | — | Finer work items for multi-row jobs | rejected (no effect on the step-9 base) |
| `HIVE_CPU_SPLIT13` | off | — | Split CPU phase 1 into separate w1 and w3 items | rejected: within noise, c1 −3.2 % |
| `HIVE_CPU_P2_PREFETCH` | off | — | Prefetch the w2 rows into L2 while waiting for phase 2 | rejected: CPU benchmark 8–15 % slower |
| `HIVE_CPU_P1`, `HIVE_CPU_P2` | 32, 32 | — | Rows per CPU work item in phase 1 (must be a multiple of 32) and phase 2 | — |
| `HIVE_CPU_SPIN_US` | 0 | — | Worker spin before sleeping | not measured |
| `HIVE_DECODE_CPU_FIRST` | off | `1` | In batched decode, issue demand DMA after the CPU jobs have started | adopted (step 8, with the v3 kernels): c1 +2 %, c8 +6 % |
| `HIVE_DECODE_STAGE_HIT` | off | — | Reuse records still in the staging ring | experimental |
| `HIVE_DECODE_PREFETCH` | off | — | Copy up to N (≤ 4) of the previous step's CPU misses per layer while the link is idle (implies stage hit) | rejected: 2 within noise |
| `HIVE_STAGE_COPY2D` | off | — | 8 instead of 12 H2D calls per record (2D copies, same bytes) | rejected: within noise |
| `HIVE_DECODE_SPLIT` | rule-based | — | `balance` = per-layer cost table for the decode DMA/CPU split | rejected: c4 −3 %, c8 −5 % |
| `HIVE_DECODE_PREGATE` | off | — | Predict each decode layer's experts before attention and prefetch the non-resident ones into the CPU workers' caches during attention (`1` = top 8, ≤ 16) | rejected: c4 −24 %, c8 −29 % (precision 0.20, recall 0.69 in real decode); a score threshold reduced but did not remove the loss |
| `HIVE_DECODE_PREGATE_SPIN_US` | 1000 | — | Worker spin after prefetching (1–100000 µs) | (with pregate) |
| `HIVE_DECODE_PREDICT_EVAL` | off | — | Measurement only: run layer l+1's router on layer l's FFN input and log how often it names the real experts (top k / 2k, among non-resident ones, precision of the first 1/2/4 non-resident candidates) | measurement: recall top-6 72.5 %, first candidate 63.1 % (using it for pre-copies was rejected — performance.md) |
| `HIVE_CACHE_PRIOR` | 0 | `0.1` | Cache-aware routing (decode only): each router's selection scores get λ × the layer's running score range added for experts already in VRAM; the top 2 by the original scores are always kept (`HIVE_CACHE_PRIOR_TOPJ`), and the routing weights stay the model's own. Idea from Skliar et al., TMLR 2025 (arXiv 2412.00099); no code taken | adopted with the deferral below (real-chat benchmark, `tools/bench_chat.py`): c1 53.8 → 76.9 tok/s, c4 81.1 → 124.0, c8 100.2 → 173.0; quality 172 → 175 / 179, long-context items unchanged |
| `HIVE_CACHE_PRIOR_TOPJ` | 2 | — | With `HIVE_CACHE_PRIOR`: how many experts by the original scores are always kept (0–4) | default kept |
| `HIVE_DECODE_DEFER` | off | `1` | Expert deferral (decode, early-route path): CPU misses ranked 3rd or lower in their row run while the next layer starts and are added to the hidden streams one layer later (never on the last layer or for verify rows). Idea from KTransformers (SOSP 2025); no code taken | adopted (same measurement) |
| `HIVE_DECODE_DEFER_SETS` | 2 | — | Sets of the deferred row table and output rows. With one (`1`, A/B only) the injection kernel read the next layer's row numbers in 52 % of the deferred batches (measured 2026-11-11). `HIVE_DECODE_DEFER_CHECK=1` counts that; `HIVE_DECODE_DEFER_SYNC=1` waits for the injection (both validation only) | adopted 2026-11-11 |
| `HIVE_DECODE_SKIP_MISS` | 0 | — | Skip CPU misses ranked 3rd or lower whose routing weight is below f × the row's weight sum | rejected at f 0.1: c1 +8 %, c2–c32 within ±1 %, decode after 17–54K prompts 4–12 % lower, quality 176 / 179 (unchanged, p = 1) |

### Speculative decoding (DSpark / MTP)

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_MTP_GATE2` | off | `1` | Draft only when a measured per-row-count cost table and the online acceptance rate say it pays | adopted (step 9): c1 +2.6 %, c4 +2.4 %, c8 +2.7 % |
| `HIVE_MTP_GATE3` | off | `1` | Drop cost samples taken while a CUDA graph was being captured | adopted (step 12) |
| `HIVE_MTP_DRAFT_STAGE` | off | — (`config/qwen4.env`: `2`) | Qwen runtime, single-request path: make this many drafts first, then one more at a time while the gate could still verify more than it has (the same draft tokens and the same k as the whole chain) | adopted for Qwen4-35B-A3B on 96 GB (2026-12-04): drafts made per step 4 → 2.8, draft 1.10 → 0.78 ms per step; with `HIVE_VERIFY_LAZY_ROWS` c1 +7–11 %, same output |
| `HIVE_QWEN_DRAFT_MIN_PREFIX` | 0 | — | In staged, sampled single requests at temperature 1 or higher, stop extending when the product of estimated acceptance probabilities drops below this value (0 to 1). | Experimental. Does not change the verification rule. |
| `HIVE_QWEN_DRAFT_PRESENCE` | off | — | Apply a positive presence penalty to staged greedy proposals for up to 1,024 distinct history tokens, without frequency penalties or tool and JSON constraints. | Experimental. Target penalties apply independently. |
| `HIVE_QWEN_SCRATCH_REUSE` | on | — | Keep VMM prefill mappings when the device route is ready and the free budget covers KV headroom plus 1.5 GiB for up to 256 MiB extra scratch, or 6 GiB for larger allocations. | Set to 0 to trim after prefill. |
| `HIVE_QWEN_VISION_FA` | on | `0` | Bidirectional BF16 Tensor Core FlashAttention in Qwen ViT (`HD=72`), eliminating global score-tile materialization (`S`/`P`). | `0` falls back to the cuBLAS score-tile path. |
| `HIVE_QWEN_VISION_GRAPH` | off | — | Allow CUDA graph capture on a warm retained vision grid with different pixels. | Exact patch reuse works with capture off. |
| `HIVE_VERIFY_LAZY_ROWS` | on | — | Qwen runtime, single and batched requests: no rows × vocabulary logit copy on verify steps whose sampling rule is decided by the device candidates; a row a tool-name span needs is read by itself (`0` = copy every row as before) | adopted (2026-12-04): 0.17 ms host copy plus the device → host transfer per sampled verify step, same output |
| `HIVE_BATCH_LAZY_ROWS` | on | — | Runtimes implementing `RtHasBatchLazyRows` (`ml5`, `glimmer`): skip full `rows × vocab` device-to-host logit transfers on plain batched decode steps (`forward_batch`) when sampling is decided by device candidates (`top_k <= n_cands`, no host-only constraints), fetching any rare nucleus/min-p tail row lazily via `verify_row(i)` (`0` = copy all rows eagerly) | adopted (2026-12-19): eliminates up to 8.4 MB/step unpinned D2H transfers at `B=8, V=262K` (`ml5` +`glimmer` c8 +20–30 % throughput, identical distribution) |
| `HIVE_MTP_PRIOR` | built-in table | DeepSeek: `0.34,0.49,0.69,0.87,0.95,0.97,0.98,0.98` (`config/hive.env`) | The speculation gate's starting acceptance rate per confidence bucket (8 numbers in (0, 1]); anything else keeps the built-in table. The gate learns a bucket only from drafts it verifies, so a bucket whose prior is below the break-even is never tried — a family-measured prior starts it right | measured on a production deployment: first-draft acceptance by bucket 0.34–1.00 against the built-in 0.06–0.90 |
| `HIVE_MTP_VERIFY2` | off | `1` | Run verify rows through the decode path (decode kernels, grouped experts) | adopted (step 12, with `_FUSED`): two-row verify at 80K 62.9 → 32.0 ms; decode after 80K +6.2 % |
| `HIVE_MTP_VERIFY2_FUSED` | off | `1` | Use the fused attention front for verify rows (needs `HIVE_DECODE_ATTN_FUSED=1`) | adopted (step 12) |
| `HIVE_MTP_VERIFY_ROWIND` | off | — | Make verify rows independent (all misses on CPU, fixed accumulation order) | rejected: same results, row independence not achieved |
| `HIVE_MTP_SAMPLE_DRAFTS` | off | `1` | At temperature > 0, draw every draft from the draft head's distribution under the request's sampling rule (temperature → top_k → top_p → min_p) and accept it with probability min(1, p/q), the correction token from norm(max(0, p − q)) — the standard speculative sampling rule (`hive/spec_sample.h`), instead of accepting the argmax draft only when the target's sample equals it. Same output distribution (`tests/test_sampler_cpu.cpp` (6), mutants in `tools/test_sampler_cpu.py`); not with `presence_penalty`; nothing changes at temperature 0. Run-time switch `{"op":"set","sample_drafts":0|1|-1}` | DeepSeek (2026-11-04): rejected due to host round trips; **Qwen4 DFlash2 (2026-12-06): adopted** (in-graph `selector_kernel` sampling + `HIVE_VERIFY_LAZY_ROWS` on top-k candidates — zero extra D2H, thinking `high` `T=1.0` c1 `334.7 tok/s`, code `499.1`, coding peak `388.6 tok/s`) |
| `HIVE_MTP_BLOCK_VERIFY` | on | `0` = off | With `HIVE_MTP_SAMPLE_DRAFTS`: verify a sampled draft chain jointly (block verification, Sun et al., arXiv:2403.10444 — `hive/spec_sample.h` `block_accept`) and keep the longest surviving prefix, instead of stopping at the first rejected draft. Same output distribution and never fewer drafts kept in expectation (`tests/test_sampler_cpu.cpp` (8), mutants in `tools/test_sampler_cpu.py`). Sparse sampling rules only (`top_k` or a nucleus); a dense row or a `response_format` request keeps the token-wise rule; nothing changes at temperature 0. Run-time switch `{"op":"set","block_verify":0|1|-1}` | see [Qwen4 block verification](performance.md#qwen4-block-verification-and-replayed-reasoning-2026-12-16) |
| `HIVE_SUFFIX_DRAFT_SAMPLED` | off | `1` | The exact suffix drafter (`HIVE_SUFFIX_DRAFT`) also proposes at temperature > 0: a copied continuation is a point-mass draft, accepted with the target's own probability of that token, the correction drawn from the target without it. Same output distribution. Run-time switch `{"op":"set","suffix_sampled":0|1|-1}` | see [Qwen4 block verification](performance.md#qwen4-block-verification-and-replayed-reasoning-2026-12-16) |
| `HIVE_SUFFIX_ADAPTIVE` | on | `0` | Size suffix drafts from each request's own geometric suffix acceptance rate (`D ≈ 0`) and back off to the neural MTP drafter on repeated misses. Same output distribution. Run-time switch `{"op":"set","suffix_adaptive":0|1|-1}` | `0` uses the shared neural MTP gate for suffix drafts. |
| `HIVE_SUFFIX_V5` | on | `0` | Enable `SuffixDrafterV5` incremental Suffix Automaton (SAM, up to 256K window) + cursor lock-on for O(1) full-context suffix lookup in tree speculative decoding. Output distribution unchanged. Run-time switch `{"op":"set","suffix_v5":0|1|-1}` | `0` falls back to the 32K linear suffix scanner. |
| `HIVE_SUFFIX_BURST` | on | `0` | With `HIVE_SUFFIX_V5`: when a strong suffix match (`>= 12` tokens) or locked cursor hits on a single-stream request, bypass the neural drafter and verify a linear suffix chain up to 31 drafts (`M=32`). Output distribution unchanged. Run-time switch `{"op":"set","suffix_burst":0|1|-1}` | `0` merges suffix branches into the DFlash-2 tree instead of bypassing it. |
| `HIVE_TREE_ZE` | off | `1` | Opt-in lossless Zero-Entropy (ZE) speculative tree sampling at temperature > 0 via deterministic Exponential Racing (`hive/spec_ze.h`). Boosts suffix-burst code-edit throughput (`+16–19%` over `SuffixV5` alone) and guarantees seed-reproducible outputs regardless of tree topology, while standard Hybrid SpecInfer + Residual Sequoia remains default for open-ended prose. Run-time switch `{"op":"set","tree_ze":0|1|-1}` | `1` enables ZE best-first tree expansion and exact exponential-race verification. |
| `HIVE_TREE_ZE_BETA` | 0.25 | — | Concentration factor (`0.05..8.0`) scaling ZE draft log-weights `(beta / q) * log(u)` during global best-first tree expansion; proposal-only, target distribution is invariant | — |
| `HIVE_TREE_TRAVERSAL` | off | `1` (`config/glimmer.env`: `1`) | Opt-in lossless Traversal / Block-Spine + Residual Side-Tree verification at temperature > 0 (`hive/tree_spec.h`). Output distribution is mathematically identical. Run-time switch `{"op":"set","tree_traversal":0\|1\|-1}` | `1` enables joint block verification on the primary spine with exact residual side-branch continuation. |
| `HIVE_TREE_OPT` | off | `1` (`config/glimmer.env`: `0`) | Opt-in entropy-adaptive OPT-Tree expansion (`hive/tree_spec.h`). Proposal-only, target distribution unchanged. Run-time switch `{"op":"set","tree_opt":0\|1\|-1}` | `1` relaxes static branch/probability caps (`max_branch=12`, `root_lim=16`, `min_prob=0.002`). |
| `HIVE_TREE_ALLNODE_Q` | off | `1` (`config/glimmer.env`: `1`) | Lossless All-Node Hybrid SpecInfer tree expansion at temperature > 0 (`hive/tree_spec.h`): samples a proposal primary child `ch[0] ~ q_u` and attaches `node_q[u]` on every internal node (both primary spine and side branches), upgrading side-branch continuations from `p(top1)` to full `sum min(p, q)` SpecInfer acceptance. Output distribution is mathematically identical. Run-time switch `{"op":"set","tree_allnode_q":0\|1\|-1}` | `1` enables All-Node Hybrid `node_q` tree expansion. |
| `HIVE_TREE_ADAPT_PROSE` | 16 | `0` (`config/glimmer.env`: `16`) | Adaptive lossless tree budget shrink for high-entropy `T > 0` prose steps (`0` = off, `8..16` = target node count when nodes `17..32` add `< (HIVE_TREE_ADAPT_RATIO - 1)` relative expected tokens and no suffix match is active), taking the single-tile `nostall16` verification fast path while keeping `B=32` on bursts and high-confidence runs. Run-time switch `{"op":"set","tree_adapt_prose":0\|12\|16\|-1}` | `0` keeps static `HIVE_GLIMMER_TREE_BUDGET`. |
| `HIVE_TREE_ADAPT_RATIO` | 1.22 | — | Break-even `etot / e16` ratio (`1.0..3.0`) below which `HIVE_TREE_ADAPT_PROSE` shrinks the `T > 0` verify tree to the single-tile budget. Run-time switch `{"op":"set","tree_adapt_ratio":...}` | — |
| `HIVE_TREE_ADAPT_GREEDY_RATIO` | 0 | `1.15` | Opt-in cost-aware `T == 0` greedy adaptive `B=16` shrink threshold (`0` = off, default keeps full `B=32` for max `T == 0` Korean/prose acceptance): when `>= 1.0`, no suffix match is active, and `etot < e16 * ratio`, shrinks the greedy verify tree from `32` to `16` nodes (`100%` lossless proposal-only) | `0` keeps static `B=32` at `T == 0`. |
| `HIVE_TREE_Q_SCALE` | 1.15 | `1.0` (`config/glimmer.env`: `1.15`) | Proposal temperature multiplier (`0.25..4.0`) applied only to DFlash-2 draft probabilities `q` at `T > 0` (`inv_st = 1 / (T * scale)`), calibrating `unary + pairwise` logit sharpness against target `p`. Target distribution `p` is untouched (100% lossless). Run-time switch `{"op":"set","tree_q_scale":...}` | `1.0` uses unscaled draft temperature. |
| `HIVE_GLIMMER_DF2_W4A4` | 2 | `0` (`config/glimmer.env`: `2`) | Dynamic NVFP4 W4A4 (`nvfp4_w4a4_nostall16` + `SK=4` down + `W4A4_F32_1X8` draft `lm_head`) acceleration for single-stream `M <= 16` DFlash-2 assistant layers (`0` = W4A16 always, `1` = 5-layer MLP `gate+up` & `down` on `T > 0`, `2` = MLP + draft `lm_head` on `T > 0` with exact W4A16 on `T == 0` greedy [default], `3` = force W4A4 on both `T > 0` and `T == 0`). Proposal-only; target verification remains 100% lossless | `0` runs DFlash-2 in W4A16. |
| `HIVE_GLIMMER_R14_SK` | on | `0` | Enable SM120 CTA-level Split-K (`mlp_down SK=4`, `o_proj SK=4/2`, DF2 `down SK=4`, `DFlash-2::fc SK=2`; `qkvg` stays single-launch `SK=1` for `N >= 8192`) with register-fused 448-thread `add_postnorm_reg16` / `add_postnorm_quant_nvfp4_reg16` reduction and fused `attn_decode_reduce_gate_f16_k` (`+0 B` VRAM, reusing dead `mlp_gu_buf`, `STACK:0 LOCAL:0`) | `0` disables Split-K narrow-N projections. |
| `HIVE_LOOP_GUARD` | off | `1` | Detect unbroken exact periodic repetition loops (`period` 1..32 across 512 generated tokens): force `</think>` once inside a thinking span, or stop generation outside thinking. Run-time switch `{"op":"set","loop_guard":0|1|-1}` | Off by default (`done.tail` observation still runs). |
| `HIVE_QWEN_LOAD_INPLACE` | on | `0` | On `QwenRuntime::load_image`, skip re-uploading append-only GPU KV/RoPE/MTP rows that already match the restored image's lineage (`generation` and prefix tokens) in VRAM; only per-step mutable states and unshared suffix rows are copied H2D. Bitwise identical. | `0` copies all buffers H2D unconditionally. |
| `HIVE_QWEN_CKPT_CHAIN` | on | `0` | On `QwenRuntime::save_image`, chain `base->fence` waits onto the async checkpoint worker and copy per-step scratch buffers first so the scratch slot frees before large KV segments finish D2H. Bitwise identical. | `0` waits `base->fence` on the engine thread and holds the scratch slot for the full job. |
| `HIVE_QWEN_VRAM_PREFIX_CACHE_MB` | `2048` | `0` | MiB budget for the GPU-resident LRU shared-prefix D2D cache in `QwenRuntime::load_image`; restores cross-session shared prefixes via GPU D2D instead of PCIe H2D and evicts first under VRAM pressure before live sessions or expert slots. | `0` disables the GPU prefix cache. |
| `HIVE_QWEN_DRAFT_Q4` | off | `1` | Opt-in 4-bit E2M1 + BF16 scale (`gs=32`) hardware-FP4 copy of the draft head (`H % 256 == 0`), halving draft-head HBM traffic. 100% lossless (target `lm_head` verifies all drafts). | Default (`0`) uses the 8-bit INT8/FP8/MXFP8 draft head. |
| `HIVE_QWEN_INT8_HEAD_FAST` | on | `0` | Use specialized SM120 INT8 (`gs=128`) `lm_head` kernels (`1wpr` for `M <= 3`, `cp.async`+`ldmatrix` BF16 TC for `M >= 12`) when `HIVE_QWEN_DENSE8_HEAD=1`. | `0` falls back to generic `fn_gemv8`. |
| `HIVE_QWEN_INT8_HEAD_SIMT_M` | `3` | `0..3` | Maximum row count `M` routed to the 1-warp/row 512B-coalesced INT8 `lm_head` kernel (`fn_gemv8_head`). | Tuning knob. |
| `HIVE_QWEN_INT8_HEAD_TC_M` | `12` | `4..64` | Minimum row count `M` routed to the `cp.async`+`ldmatrix` BF16 Tensor Core INT8 `lm_head` kernel (`fn_gemv8_head`). | Tuning knob. |
| `HIVE_QWEN_FAST_DRAFT_SD` | on | `0` | Use the single-CTA 512-thread radix-select + bitonic-sort sparse draft sampler (`df2::sample_sparse_1cta`) for sampled MTP draft steps (`T > 0`), replacing 3 separate launches. | `0` uses `df2::topk16` + `df2::sample_t1_sparse`. |
| `HIVE_QWEN_RMSNORM_VEC` | on | `0` | Use the 1-pass vectorized `uint4` RMSNorm kernel (`256T × 8 bf16`) for `group == 2048` in Qwen. | `0` uses the scalar 2-pass kernel. |
| `HIVE_QWEN_GDN_CHUNK` | `1` | `0` / `2` | Prefill GDN WY-chunking mode: `1` = Split-8 register-resident v2 kernel (default), `2` = v1 chunk kernel, `0` = scalar recurrent fallback. | Set `0` to fall back to the scalar GDN prefill kernel. |
| `HIVE_MTP_BATCH` | off | `1` | Speculative decoding with ≥ 2 active sequences (total rows ≤ 8) | adopted (step 24, current build, interleaved twice in one run at a 300 W cap): real-chat total c2 88.2/87.9 → 98.7/101.0 tok/s, c4 118.1/118.2 → 117.7/113.9, c8 unchanged; first token median c2 0.5 → 0.25 s, c4 0.72 → 0.27 s. Earlier builds: c2 +0 %, c4 up to −8 % (rejected) · switchable at run time with the daemon op `{"op":"set","mtp_batch":N}` (1 on, 0 off, -1 startup value; needs the verify path allocated at startup — `HIVE_MTP_VERIFY2` or `HIVE_MTP_BATCH`) |

### Prompt checkpoints and prefix reuse

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_CKPT_ASYNC` | off | `1` | Prompt checkpoints copied to pinned memory asynchronously with completion fences | adopted, no separate A/B |
| `HIVE_CKPT_PINNED_POOL_MB` | 0 | `4096` | Pool of reusable pinned buffers for async checkpoints (only with `HIVE_CKPT_ASYNC`) | adopted, no separate A/B |
| `HIVE_GLIMMER_CKPT_BOUNCE_MB` | 512 (≥ 64 GiB RAM) / 64 | — | Pinned device-to-host bounce buffer (16–2048 MiB) for Glimmer async prompt checkpoints and coalesced 16-page KV slab transfers | adopted (2026-12-20): keeps 16K–48K prefix snapshots off the engine thread |
| `HIVE_GLIMMER_VRAM_PREFIX_CACHE_MB` | 2048 | — | GPU-resident LRU shared-prefix cache budget in MiB (`0` = off) for Glimmer; restores hot shared prefixes via D2D `cudaMemcpyAsync` (~0.2 ms vs 24–94 ms host H2D) and evicts first under `kv_reclaim` | adopted (2026-12-20, R7) |
| `HIVE_GLIMMER_PREFILL_MXFP8_CACHE` | auto (on if ≥ 24 GiB free) | — | Pre-convert Glimmer `qkvg` and `o` NVFP4 weights once into persistent swizzled MXFP8 (`0` = off, `1` = on), eliminating per-chunk dequant launches on `M > 64` prefill | adopted (2026-12-20, R7) |
| `HIVE_GLIMMER_SWA_KEEP_MAX` | 0 (disabled) | — | Optional extended sliding-window rewind horizon in 64-token pages (`> HIVE_GLIMMER_SWA_KEEP`) held while free VRAM stays above `HIVE_CACHE_RESERVE_MB + HIVE_GLIMMER_SWA_KEEP_FREE_MB`; reclaimed first inside `kv_reclaim` before evicting prefix cache or sessions, eliminating deep-rewind full prefills | adopted (2026-12-23) |
| `HIVE_GLIMMER_SWA_KEEP_FREE_MB` | 6144 | — | Minimum free VRAM headroom in MiB (above `HIVE_CACHE_RESERVE_MB`) required before Glimmer holds extended sliding-window pages up to `HIVE_GLIMMER_SWA_KEEP_MAX` | adopted (2026-12-23) |
| `HIVE_GLIMMER_HIDRAFT` | on | `0` | Enable lossless HiDraft (`arXiv:2612.14420`) distant-page DFlash-2 KV retrieval at context >= 4096 tokens with async double-buffered prefill capture: selects up to 16 top distant 64-token pages (1,024 tokens) + 1,024 local tokens with contiguous RoPE re-positioning when distant pages beat the local eviction band. Run-time switch `{"op":"set","hidraft":0|1|-1}` | `0` restricts DFlash-2 to its 2048-token sliding ring. |
| `HIVE_GLIMMER_HIDRAFT_MAX_PAGES` | 4096 | — | Maximum number of 64-token HiDraft host pages retained per Glimmer sequence (`64..16384`; 4096 pages = 262K tokens) | — |
| `HIVE_GLIMMER_HIDRAFT_GATE` | 1.08 | `0` | Minimum cosine-similarity ratio (`top4_far / local_evict_band`) required for HiDraft to replace `[1024..2048]` local context with distant pages (`0` = always activate at `>= 4096` tokens) | `0` forces unconditional distant-page staging. |
| `HIVE_GLIMMER_PMI_PATH` | off | `<path>` | Optional path to a binary GPMI v1 n-gram table built by `tools/build_glimmer_pmi.py` for DForkTree (`arXiv:2611.12356`) proposal-only trigram PMI rescoring. Run-time switch `{"op":"set","tree_pmi":0|1|-1}` | Off unless a GPMI file path is set. |
| `HIVE_GLIMMER_PMI_LAMBDA_SPINE` | 0.3 | — | Trigram PMI rescoring weight (`0..2`) along the primary draft spine when `HIVE_GLIMMER_PMI_PATH` is active | — |
| `HIVE_GLIMMER_PMI_LAMBDA_BRANCH` | 0.6 | — | Trigram PMI rescoring weight (`0..2`) along side draft branches when `HIVE_GLIMMER_PMI_PATH` is active | — |
| `HIVE_GLIMMER_TEMPLATE_DATE` | on (`1`) | `0` | Whether Glimmer's `chat_template.jinja` injects `Current date: YYYY-MM-DD.` at token 40 via `strftime_now()`. Set `0` when clients manage dates themselves so long-lived KV prefix caches survive midnight without full re-prefill and `HintProbeCache` stays active | `0` omits `Current date:` from the template system header. |
| `HIVE_SESSIONS_VRAM` | off (`--max-sessions 0` enables) | — | Grow live VRAM sessions dynamically on demand while free VRAM stays above `HIVE_SESSIONS_VRAM_HEADROOM_MB` (up to `HIVE_MAX_SESSIONS_CAP`) instead of evicting idle sessions at a fixed `--max-sessions` count; excess idle sequences are freed back to CUDA on `kv_reclaim` | adopted (2026-12-20): eliminates premature RAM offload when VRAM has ample headroom |
| `HIVE_SESSIONS_VRAM_HEADROOM_MB` | 2048 (min `HIVE_CACHE_RESERVE_MB`) | — | Minimum free VRAM in MiB preserved before admitting an additional VRAM-driven session triggers idle-session eviction | adopted (2026-12-20) |
| `HIVE_MAX_SESSIONS_CAP` | 256 | — | Hard safety upper bound on live sessions in `HIVE_SESSIONS_VRAM` mode | adopted (2026-12-20) |
| `HIVE_EVICT_SMART` | on (`0` = pure LRU) | — | Tiered eviction priority for both admission eviction and `kv_reclaim`: evict short 1-shot sessions (`≤ 4K`, then `≤ 16K`) and small sessions (`≤ 16K`) before long conversations (`> 16K`), oldest `last_used` first within each tier | adopted (2026-12-20): prevents bursts of 1-shot worker requests from evicting long chat sessions |
| `HIVE_CKPT_DELTA` | off | `1` | Share the completed compressed-KV/index prefix between checkpoints of the same generation; copy only the suffix (GLM: the DSA latent / indexer and exact MTP rows — glm.md) | adopted; GLM measured together: [performance.md](performance.md#steps-in-order-1) GLM step 23 |
| `HIVE_CKPT_VERIFY` | off | (monitoring) | GLM: every N-th snapshot with a shared prefix compares that prefix with the device rows and prints `[glm-ckpt] verify … ok` or a mismatch (the monitor reports it as an error) | check, not a behaviour change |
| `HIVE_CKPT_HISTORY` | 1 | `4` | Prompt checkpoints kept per session (≥ 1) | adopted, no separate A/B |
| `HIVE_IMAGE_CKPT` | off | `1` | Reuse checkpoints of image prompts when tokens and the image signature (bytes, types, grid) match | adopted, no separate A/B |
| `HIVE_DEFER_CKPT` | off | `1` | Take the prompt checkpoint and warm the cache after the first token is sent | adopted; GLM measured together: [performance.md](performance.md#steps-in-order-1) GLM step 23 |
| `HIVE_PREFIX_SHARE` | off | `1` | Snapshots at boundaries hinted by the server (end of system/tools, end of recent assistant turns, and the generation suffix — see below), shared across sessions by exact token prefix; the server computes the hints only when this is on. A hint at most 16 tokens before the end (the generation suffix) is always cut: the piece after it runs on the short path and the snapshot there is where the next turn continues | adopted; generation suffix: [performance.md](performance.md#steps-in-order) step 26 |
| `HIVE_PREFIX_INTERVAL` | 32768 (with `PREFIX_SHARE`) | — | A long prefill keeps a shared snapshot at a chunk end (not in the last 16 tokens; after a chunk that skipped the tail layers it is flagged like a boundary snapshot and restored only when the continuing chunk is in tail mode) once it has read this many tokens past its last snapshot or the point it resumed from — a request that changes a long history deep inside resumes from the nearest one before the change. No extra chunk, only the copy; not for families that rewind (Gemma). `0` = off | adopted 2026-10-19 |
| `HIVE_PREFIX_LEARN` | 512 (with `PREFIX_SHARE`) | — | A request read from token 0 whose prompt shares at least a quarter of itself with a kept snapshot it cannot use (the snapshot lies deeper than the shared part — the log's "shared-prefix not used … (prompt differs)") cuts one extra chunk at that shared length rounded down to this many tokens and keeps a snapshot there, so the next request with the same head resumes from it. Covers clients whose new conversations share the start of a block but not its end (a per-room tail in the system message), which the server's message-end boundaries cannot. Text requests only. `0` = off | adopted 2026-11-04 (production log: new chat rooms shared 27.2–28.0K of 34–38K first prompts and read all of it, 7–15 s) Also past a resume point (2026-11-06): a request that resumes somewhere and shares at least 4 units and a quarter of what is left to read with a snapshot it cannot use keeps a snapshot there too. |
| `HIVE_FIRST_TAIL` | off | `1` | A kind of request (its client tags) whose second request in a conversation keeps the first one's prompt up to its deepest boundary and changes the rest: later first turns of that kind cut there (`prefix_extra`), so the second resumes instead of reading from 0. Memory only, 7 days | adopted 2026-11-06 (production: 19 pairs, 379K tokens, 345 s in 40 hours) |
| `HIVE_PREFIX_EXTRA_CHUNKS` | 1 (with `PREFIX_SHARE`) | `0` | Extra chunks per request a boundary cut may add — a request can raise it for itself (`prefix_extra` in the daemon request, sent by the server with `HIVE_PREFIX_ADAPTIVE`) | adopted (step 16): follow-up turns −25 % TTFT, 80K conversation + 1000 tokens 3.00 → 1.98–2.01 s; GLM (2026-10-07, `config/glm.env` had kept the default 1): 22K-token first turn with a new system block 8.8–9.2 → 7.3–8.1 s. Pair it with `HIVE_PREFIX_FIRST_TURN=seen` so new conversations still share a repeated system block |
| `HIVE_VIT_CACHE_MB` | 0 = off | `2048` | Host LRU cache of vision-encoder outputs (hit only on identical patch bytes, types and grid) | adopted, no separate A/B |

### Engram tables on SSD

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_ENGRAM_SSD` | off (RAM) | — (optional) | Keep the Engram value tables in the checkpoint on disk and read rows with O_DIRECT; scales stay in RAM. `2`/`all` = scales on disk too | optional: resident 478 → 295 GB, cold start −34 %, throughput −1 to −6 %, byte-identical lookups ([performance.md](performance.md#the-engram-tables-on-ssd)) |
| `HIVE_ENGRAM_SSD_CACHE_MB` | 2048 | — | Row cache (CLOCK); `0` = no cache | — |
| `HIVE_ENGRAM_SSD_THREADS` | 64 | — | Reader threads = queue depth (1–256) | — |
| `HIVE_ENGRAM_SSD_NO_PREFETCH` | prefetch on | — | Disable reading rows ahead from token ids | comparison |

A read that fails is retried three times; then only that request fails.

### Sleep and wake

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_SLEEP_VMM` | off | — (optional) | Allocate device memory through CUDA virtual memory management so level-3 sleep can release dense weights and restore them at the same addresses | optional |
| `HIVE_SLEEP_PREPIN` | **on** with VMM | — | Allocate the pinned host shadows for level-3 sleep in the background at start; `0` = allocate at the first sleep | adopted (step 15): first sleep 6.8 → 0.6 s, byte-identical restore |
| `HIVE_START_ASLEEP` | off | — | Load to RAM, then report `sleeping` with no expert cache or session pool; the first wake allocates and warms them | optional |

### Scheduling and yielding

| Switch | Default | hive.env | Meaning | Verdict |
| --- | --- | --- | --- | --- |
| `HIVE_LAYER_YIELD` | off | `150` (`config/glimmer.env`: `80`) | Inside a long prefill forward, at layer boundaries every period (ms ≥ 50; `1` = 500), park the prefill state in pinned memory, admit waiting short requests up to their first token and run decode steps. A request with images is admitted when its images lie in the reused prefix or, on a family that reports its vision encoder loaded (DeepSeek), when they need encoding | adopted (step 14): short request behind an 85K prefill 14.8 → 1.1 s; running decode stall 13.4 → 2.3 s. Periods 1000/2000 ms were worse. 150 ms with a 0.2 share (2026-10-07, live, a ~4 s background prefill of 7–10K rows under a streaming answer): longest stall 0.74 → 0.42 s (none above 0.5 s); the overlapped prefill 349 → 469 ms per 1K tokens (n=3); `80` ms on full-VRAM Glimmer keeps background warmer inter-chunk gaps under ~80 ms |
| `HIVE_LAYER_YIELD_SHARE` | 0.05 | `0.3` | Decode budget per yield as a share of the preceding prefill time | 2026-11-07: 0.2 → 0.3 with `HIVE_IDX_VIS_DEV` — a faster indexer left a decoder beside an 85K prefill at 8.1 / 9.7 tok/s (before 9.8–14.9); at 0.3 11.9 / 17.4 with the prefill still shorter (19.5 s, before 21.5 s); 0.4 gave 30 tok/s but 22.2 s. Earlier: with a 0.05 budget (~26 ms) a yield allowed one ~30 ms decode step, so a shorter period alone did not help; see the row above |
| `HIVE_LAYER_YIELD_STEPS` | 4 | — | Decode steps per yield (≤ 64) | — |
| `HIVE_LAYER_YIELD_MAX` | threshold − 1 | — | Largest request admitted during a yield, counted in rows to prefill (its ids minus the prefix the daemon can resume from — the live state, prompt checkpoint, history frames or archived state; boundary snapshots are not counted). A follow-up turn of a long conversation therefore counts only its new tokens | — |
| `HIVE_WARM_BUSY_CAP` | off | — | While other requests are decoding, cap the synchronous cache warm that follows a prefill at N experts (`1` = effectively skip; the per-step promotions fill the cache instead). Measured: after a follow-up turn's 699-row prefill the warm uploaded 1,065 experts in 693 ms, stalling every running decoder | rejected (performance.md step 19): with `1` the decoders' longest gap fell 1.44 → 1.04 s, but the cache went stale — 17.0 → 10.3 tok/s per decoder. Superseded by `HIVE_WARM_DEFER` |
| `HIVE_WARM_DEFER` | off | `32` | The cache warm after a prefill is not uploaded synchronously but handed to the following decode steps: each step's promotion runs with the warm's cap (N experts) and threshold until `warm_cap` experts were issued or no candidate is left (`Runtime::warm_defer`). Same promotions, paced on the side stream; takes precedence over `HIVE_WARM_BUSY_CAP`; ignored with `--promote-misses` | adopted (step 19 default `32`): decoder throughput with 4 streams 17.0 → 21.5–21.6 tok/s, cached follow-up turns −0.5 to −1.3 s, the decoders' longest stall 1.44 → 1.07 s; `64` gives no further gain (21.5) |
| `HIVE_LAYER_YIELD_MID` | off | `16384` | Also admit a request of more than `HIVE_LAYER_YIELD_MAX` rows (up to this many) at a yield when its rows × 2 ≤ the paused forward's remaining rows, at most that forward's rows per forward; the admitted request's forward yields once more for decode steps only | adopted (step 23): 12K request behind an 85K prefill 14.6 → 4.4 s to the first token, the long prompt 13.9 → 18.2 s, decoder stall 1.83 → 2.05 s |
| `HIVE_LAYER_YIELD_SLICE` | off | — | A queued request that no yield rule admits whole still starts at a layer yield as a sliced prefill: its chunks of at most this many rows (and at most the rows the runtime parked) run at the following yields, alternating with the paused prefill, and the one left when either finishes continues as the main prefill. The same priority class takes turns of about equal length, a better class gets a slice at every yield (also during a priority hold), a worse class is not sliced. A better-class request arriving during a priority hold that the yield cannot take (more rows than it lent) ends the hold so the next layer point takes it. Images inside the reusable prefix count as text (no encoder load mid-prefill); a request with an image still to encode waits. Slices never skip the tail layers before the next chunk (C1) | measured on DeepSeek service logs: a 24,639-row conversation turn waited 156 s behind a 174K read-ahead, and two 1-priority jobs timed out (180 s / 300 s) behind a 300K read-ahead — each one now starts at the next yield |
| `HIVE_PREFILL_PRIORITY_HOLD` | off | — | While a request prefills, decoders of a worse priority class get no time from it: no `--decode-share` between its chunks or rounds and no decode share at its layer yields (`HIVE_LAYER_YIELD`). Decoders of its class or better keep their share; a cancelled or finished decoder is still answered. Schedule only — chunks, forwards and tokens are unchanged | measured on DeepSeek service logs over five days: 131 conversation-turn prefills ran while only background requests decoded and lost 368 s (39 % of their prefill time) to them; a 78,747-row re-read computed in 13.8 s answered after 25.9 s |
| `HIVE_LAYER_YIELD_SMALL` | off | `1` | Layer-boundary yields also inside `HIVE_PREFILL_SMALL` forwards (prompt chunks below the prefill threshold — a few hundred new tokens of a follow-up turn take 0.5–1.5 s, during which no decode step ran) | adopted (step 20, on top of step 19): with the post-prefill warm gone, the decoders' longest stall is that turn's own small prefill — 1.05–1.07 → 0.59–0.60 s; cost 4-stream decode 21.5 → 21.2 tok/s (−1.5 %) and follow-up turns +0.05–0.1 s. Measured before step 19, with the synchronous warm still in place, it showed no gain (the warm stall dominated) |
| `HIVE_LAYER_YIELD_INTRA` | off | `1` | Also yield inside a layer of a long prefill — after each unit's front (embedding/layer-0 units, `forward_multi` units, tiled sub-chunks; the last one right before the expert stage), after the router sync of a streaming layer, and between indexer row batches. These points run decode steps only (no admission); the log line reads `layer yield: … · intra <kind>`. Needs `HIVE_CACHE_ELASTIC` (decode then runs in buffers apart from the paused prefill; off = a startup warning and no intra points). While the paused layer has outstanding pre-copies (`HIVE_PREFETCH`) decoder misses go to the CPU | adopted (step 30): GPU check bit-identical (paused prompt's logits and state); 85K prompt + decoder: decoder tokens during the prompt 57 → 106 / 132, longest gap 1.86 → 1.49 / 1.16 s, the long prompt's first token +8–10 % |
| `HIVE_LAYER_YIELD_CAP` | 200 | — | Look-ahead of intra points (ms; `0` = period only): also yield before the period when the next indivisible segment (moving average per point) would end beyond this — only if the stall removed is at least the cost of a yield | — |
| `HIVE_BATCH_COALESCE_MS` | 25 with layer yield, else 0 | — | Before the first batched-prefill round, wait until arrivals pause this long (cap: ms × slots); `0` = off | adopted (step 14 default): 2.5K × 4 simultaneous requests run together again (5.1–5.2 s instead of one alone, then three) |
| `HIVE_PREFILL_YIELD` | off | — | Admit short requests at existing chunk boundaries of a long prefill | rejected: an 85K prompt is one chunk, no boundary to yield at |
| `HIVE_PREFILL_YIELD_MAX` | threshold − 1 | — | Size limit for that | (with prefill yield) |
| `HIVE_BATCH_WINDOW` | off | — | Wait up to `HIVE_BATCH_WINDOW_MS` (50) for followers before the first batched round | rejected (with SJF/fair): short-request TTFT during a 30K prefill 3.6 → 6.3 s |
| `HIVE_BATCH_WINDOW_MS` | 50 | — | Window length (≤ 10 s) | — |
| `HIVE_BATCH_SJF` | off | — | Give batch slots first to requests that can finish this round | rejected |
| `HIVE_PREFILL_FAIR` | off | — | Give running decoders their share between consecutive prefills | rejected |
| `HIVE_TAIL_FIRST` | on | — | No decode share before a generation-suffix tail (the 3–16 tokens after the last boundary): the tail runs first and the main loop decodes right after, with the new request in the batch (`0` = the share comes first) | adopted 2026-11-11 |

### Diagnostics, tracing and comparison paths

None of these is needed in production. Tracing has overhead; keep it off when measuring speed.

| Switch | Default | hive.env | Meaning |
| --- | --- | --- | --- |
| `HIVE_PROFILE` | off | (monitoring: `64`) | Per-phase timings; N = profile every N steps. The `[decode-host]` line also gives the step-head promotion commit wait (`promo wait … ms/step`, mean over every step since the previous line). GLM: `[profile]`, `[decode-host]` and `[early-route]` in the same formats, from CUDA events on the sample step (no host synchronization added); its `[decode-host]` adds `defer wait` (host time blocked on deferred CPU experts). Host time around the forward: hived prints `[step-host <kind>]` every N decode steps of a kind (both models — gap between steps, pre, draft, forward call, post); GLM adds `[call-host <kind>]` (engine call, logits copy, sampler candidates), `[fwd-host]` on the sample step (host wall against the GPU entry / window / head spans) and one `[glm-prefill]` line per prefill call (yield, MoE prep / GPU / CPU join, KDA / DSA attention, other, streamed GB/s). The daily report turns them into the decode host-time, prefill and TTFT breakdown tables |
| `HIVE_TRACE_CACHE` | off | (monitoring: `1`) | Per-token cache hit/resident lines and snapshot lines (GLM: the `[cache]` line of every decode / verify step) |
| `HIVE_TRACE_MTP` | off | (monitoring: `1`) | Per-step draft/accept/confidence log |
| `HIVE_PREFILL_PROF` | off | (monitoring: `1`) | Per-chunk `[prefill-prof]` phase breakdown (DeepSeek only) |
| `HIVE_EXPERT_TRACE` | off | (monitoring: a path) | Append a binary expert-routing trace to this file (input for cache replay) |
| `HIVE_CACHE_EVENTS` | off | — | Append cache transitions (use/evict/issue/commit/place) as CSV to this file; checked by `tools/check_cache_events.py` |
| `HIVE_LOAD_CHECKSUM` | off | — | After loading, print a 64-bit hash of every host copy (expert arenas, Engram tables) to compare loaders |
| `HIVE_ENGRAM_DIGEST` | off | — | Per-layer hash of every Engram lookup (compare RAM and SSD modes) |
| `HIVE_GRAPH_DUMP` | off | — | Keep CUDA graphs on while dumping (`hive --dump` otherwise runs eagerly); final state only |
| `HIVE_VISION_DUMP` | off | — | Directory for vision-encoder stage dumps (`tools/compare_vision.py`) |
| `HIVE_ATTN_V1` | off | — | Prefill sparse attention v1 kernel (comparison) |
| `HIVE_ATTN_V2` | off | — | Prefill sparse attention v2 kernel instead of the flash kernel (comparison; allocates full scratch) |
| `HIVE_ATTN_TC` | off | — | Three-kernel tensor-core decode attention instead of the fused one (comparison) |
| `HIVE_ATTN_FLASH32` | off (*integer*) | — | Flash attention v3 (32-head blocks) instead of v4 (64); bit-identical (comparison) |
| `HIVE_WOA_TC` | off | — | Older bf16 × fp8 tensor-core kernel for prefill `wo_a` instead of dequantise + cuBLAS (comparison) |
| `HIVE_HC_MIX_ROWS4` | off (*integer*) | — | Older 4-row HC-mix kernel (comparison) |
| `HIVE_HC_CUBLAS` | off | — | HC mixing through cuBLAS fp32 GEMM (the original path, comparison) |

## API server settings

Read by `server/hive_server.py` (the container runs it with `--ckpt $HIVE_CKPT_MOUNT --sock /out/hive.sock
--host $HIVE_BIND --port $HIVE_PORT`). See [install.md](install.md#exposure-and-authentication) before exposing the port.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HIVE_GLM_NOTHINK` | `low` | GLM only: what a no-thinking request becomes — `low` (the official minimum effort) or `empty` (an empty thinking block is prefilled; not an official mode) |
| `HIVE_THINK_EXIT_TEXT` | "I have enough reasoning. I will now stop thinking and write the response." | Phrase forced before `</think>` when `max_thinking_tokens` is reached; empty = only `</think>` |
| `HIVE_CUT_LEAK_STRIP` | unset (off) | `1` = when `max_thinking_tokens` cuts a response that calls a tool and its content is mostly Latin text (the unfinished reasoning written out in front of the call), later requests render that content as empty; the client's history is unchanged. Measured on DeepSeek-V4.1-Flash (Korean agent room): English preambles after a cut 49 % → 2 %. The request right after a cut re-reads from that response on |
| `HIVE_CUT_LEAK_FILE` | `/out/cut-leaks.json` | Where `HIVE_CUT_LEAK_STRIP` keeps the fingerprints of those contents (whitespace and think tags ignored; kept across restarts; the newest 50,000) |
| `HIVE_BIND` | `127.0.0.1` | Address the API server binds (entrypoint); `0.0.0.0` exposes it on every interface of the host (host network) |
| `HIVE_API_KEY` | unset | When set, every endpoint except `/health` requires `Authorization: Bearer <key>` or `x-api-key: <key>` (401 otherwise) |
| `HIVE_MAX_BODY_MB` | `64` | Request bodies above this size are rejected with 413 before parsing |
| `HIVE_IMAGE_FETCH` | on | Image inputs (and GLM video inputs) may be `http(s)` URLs fetched by the server; `0` or empty = `data:` URLs only. Filesystem paths are always rejected |
| `HIVE_REQUEST_LOG` | `/out/logs/requests-server.jsonl` if `/out/logs` exists | One JSON line per request (timings, outcome, client tags — no prompt text); empty = off |
| `HIVE_CLIENT_TAG_PREFIXES` | `x-hive,x-client` | Comma-separated header-name prefixes (case-insensitive) recorded as client tags in the request log, besides `user-agent`, the body `user` and `metadata`; add your gateway's header prefix here; empty = default. Header names that look like credentials (`authorization`, `cookie`, `x-api-key`, anything containing key/token/secret/auth) are never recorded |
| `HIVE_PREFIX_SHARE` | off | Compute the boundary hints sent to the daemon (same switch as the engine). Besides the system/tools end and recent assistant-turn ends it adds a generation-suffix hint for a request with an assistant turn or a conversation key: where the next turn's prompt leaves this one, found by rendering the conversation plus a finished answer and a following user message (DeepSeek ends the prompt in `<think>` while the next turn renders the answer as `</think>…`; GLM's history keeps the empty reasoning block, so no hint is needed there and none is sent) |
| `HIVE_PREFIX_ADAPTIVE` | off | With `HIVE_PREFIX_SHARE`: ask the daemon for one extra boundary chunk (`prefix_extra`) on a request whose conversation is not append-only — the previous request was not a prefix of this one but shared one of its boundary hints (a block near the end is replaced each turn) — or whose conversation already has an assistant turn but was not seen before (a server restart or an evicted entry: one extra chunk once, ~0.9 s on DeepSeek, so that the next turn does not re-read everything), or whose conversation already has an assistant turn and shares none of its old boundaries (re-read from the top because the head changed). Independently of this switch the daemon keeps the deepest boundary of any long re-read of a conversation with turns (≥ one prefill chunk before that boundary — see [architecture.md](architecture.md), "Long re-reads"). The deepest boundary of that request is saved, so the next turn resumes from it instead of prefilling the whole prompt. Append-only conversations keep `HIVE_PREFIX_EXTRA_CHUNKS`. The server keeps only hashes, for 4,096 conversations (LRU). Measured: [performance.md](performance.md#steps-in-order) step 17 |
| `HIVE_PREFIX_FIRST_TURN` | off (`seen` in both shipped configs) | With `HIVE_PREFIX_SHARE`: also ask for the extra chunk on the first turn of a conversation (no assistant message yet), so the end of the system/tools block is saved as a shared snapshot that later new conversations resume from. `1` = on every first turn. `seen` = only when another conversation already sent exactly that block (the server keeps a 16-byte hash per boundary for 4,096 blocks, LRU): a block that never repeats (a per-document date, per-conversation memory) pays no cut, the second conversation with a block pays it, the third and later resume. With `HIVE_PREFIX_EXTRA_CHUNKS=0` and this off, new conversations never share a block — `HIVE_PREFIX_ADAPTIVE` tracks one conversation and does not see a new one. Measured 2026-10-07 (21.5K-token block, ~0.6K-token question, 3 runs each): DeepSeek 3rd and later conversations 4.34–4.37 → 0.84–0.92 s, 2nd 4.33–4.35 → 5.13–5.35 s, a block seen once unchanged (4.3–4.7 s); GLM 3rd and later 7.3–7.7 → 1.6–2.1 s, 2nd 9.0–9.3 s. Earlier (DeepSeek, 9.9K-token block, `1`): first conversation 3.8–4.5 → 6.1–6.5 s, second 6.2 → 1.4 s. With `seen` the cut goes to the deepest boundary another conversation sent (deeper boundaries are left out of that request's hints) — a client whose rooms share the system block but differ after it (a per-room context block) otherwise saved only unshared snapshots (performance step 34) |
| `HIVE_PREFIX_LEAD` | off | With `HIVE_PREFIX_SHARE`: send the daemon the end of the conversation's fixed leading block (`lead`: the system/tools block and fixed user blocks before the first question). A read that passes it saves a snapshot there, in the store's kept class, so a conversation compacted later (its turns replaced by a summary) resumes from it. Families that rewind ignore it. Measured 2026-11-16 (FN): 5 turns right after compaction shared 31.3–32.5K leading tokens with the previous request but resumed nothing (the snapshots sat at chunk ends) — ~5 s each |
| `HIVE_TOOL_STREAM` | on | DeepSeek only (GLM tool calls are always sent when complete): stream DSML tool calls as `tool_calls` deltas while they are generated (id and name first, then argument pieces); `0` = collect the block and send the parsed calls at the end. Either way the arguments equal the reference parser's; the request log records `tool_stream` (match / incomplete / mismatch) for streamed calls. Both families: when a call's arguments are not a JSON object a client can read (not JSON, NaN / Infinity, a non-finite number — for example a string the model marked `string="false"`), the request log records `tool_args_invalid` (the tool names); the call is sent unchanged |
| `HIVE_TOOL_RETRY` | `2` | DeepSeek only, requests with `tools`: when a response ends in a DSML tool block the reference parser reads no call from, generate it again from the end of the content before the block (same session, the tokens already generated kept), up to this many times; when every attempt fails the block is dropped instead of being sent as content. A tool block is DSML that starts after a blank line (or first in the content) and runs to the end of the response; any other `<｜DSML｜` in an answer — the notation explained or quoted, a snippet followed by more text — is content and is sent as written (a stream holds a block-like snippet only until text follows its `</｜DSML｜ calls>`). `0` = off (the block went out as content, as before). Not with `stop` strings or images. Each attempt re-reads from the nearest boundary snapshot (a DeepSeek daemon cannot rewind its live state). Calls already streamed are kept. The request log records `tool_retry` (per attempt: kept tokens, length, finish, ok, time) and `tool_retry_ok` |
| `HIVE_TOOL_MASK` | on | DeepSeek only: serve a request's `allowed_tools` (a list of tool names beside `tools`) by constraining the tool-name span of a DSML block to those names at sampling (`hive/tool_mask.h`); `0` = served unconstrained. Absent, `null`, `[]`, only unknown names, every tool, or `tool_choice: "none"` restrict nothing. The field never reaches the template, the token ids, the session key or the boundary hints, so a request reuses the same cached prefix with or without it. Plain text, reasoning, whether a tool is called and the arguments stay the model's. A call outside the list that still comes back (constraint off, another family, a block written with other token boundaries) is returned as generated and flagged `allowed_violation` in the request log, next to `allowed_tools_n` and `mask_applied` |
| `HIVE_PLAIN_SPELLINGS` | on | DeepSeek: a control-token spelling written in request text (`<｜User｜>`, `</think>`, `｜DSML｜`, … in a message, a tool result, tool-call arguments or a tool definition) is tokenized as text, as DeepSeek's own encoder (deepseek-recipe) does; before, the tokenizer turned it into the control token itself (a forged turn, a reasoning end or a tool marker). Before rendering each such spelling becomes a same-length sentinel; the wrapped tokenizer gives the template's spellings their ids and encodes the text between them without the added vocabulary. A request without any spelling keeps its bytes and ids. `tools/test_plain_spellings_ref.py`: 16 of 16 requests token-identical to deepseek-recipe. Cost: 2 MB of text without a spelling 2.2 ms; a 400K-character prompt holding one tokenized whole 366 → 454 ms (the token cache tokenizes only the tail). `0` = off |
| `HIVE_TOKEN_CACHE` | on | Tokenize only the changed tail of a conversation's prompt: per conversation the last prompt, its token ids and offsets are kept and a new prompt is cut at the last role marker (an added special token) inside the common prefix — a fast tokenizer splits those out first, so the result equals a whole-prompt tokenization. Tokenizers whose template appends tokens at the end are not cached. 159K-token conversation, next turn: prepare 554 → 27 ms (GLM), 590 → 25 ms (DeepSeek); first request 562 → 314 ms (one tokenization with offsets instead of two). `0` = off |
| `HIVE_TOKEN_CACHE_TOKENS` | `32000000` | Token ids the token cache keeps over all conversations (LRU, ~38 bytes a token: ids, offsets and the prompt text — ~1.2 GB at the default). A conversation larger than the budget is still kept alone |
| `HIVE_TOKEN_CACHE_SESSIONS` | unset (`64` for the image and message records) | When set, also caps the number of conversations the token cache keeps. The image preprocessing cache (patch bytes of a conversation's last request) and the message-divergence record keep this many conversations, 64 when unset |
| `HIVE_TOKEN_CACHE_VERIFY` | `32` | Every N-th cached tokenization is compared with a whole-prompt tokenization on a background thread; a mismatch turns the cache off for the process and is logged (`[server] token cache MISMATCH`). `0` = no check |
| `HIVE_HINT_CACHE` | on | With `HIVE_PREFIX_SHARE`: reuse the boundary-hint probe renders of earlier requests. Each boundary is found by rendering the messages before it plus an empty (and a `\x00`) user message over the whole conversation — up to 12 template renders per request; the system block and older turn ends do not change between turns, so a follow-up turn renders only its newest turn end and the generation-suffix pair (4). An entry is used only when a type-exact snapshot of the probe's messages, tools, thinking mode and effort matches (1, 1.0 and true stay distinct, dict key order counts); a new encoder or tokenizer clears it and a template that reads the clock is never cached. Hints are identical to the uncached ones. CPU benchmark (DeepSeek encoding, agent conversation with tools, p50 per follow-up turn): 80K tokens 12.0 → 4.9 ms, 156K tokens 29.1 → 12.2 ms. `0` = off (the previous code) |
| `HIVE_HINT_CACHE_MB` | `256` | Memory for the hint cache (LRU; estimated as twice the kept render text: ~2.3 MB per boundary, ~12 MB for the 5 boundaries of a 150K-token conversation; entries of turn ends no longer probed are the first evicted) |
| `HIVE_HINT_PARALLEL` | off | With `HIVE_PREFIX_SHARE`: render a request's boundary-hint probes at once in worker processes (spawned as needed, up to the most one request renders or the CPU count; each loads the tokenizer and encoding, ~250 MB) instead of one after the other on the request thread, and start them before the prompt is tokenized. A follow-up turn renders the conversation five times for its hints (service log 2026-10-21: hints p50 203 ms at 256K+ prompt tokens, five times the 38 ms template, inside the lock every request's preparation takes). Lossless: the workers run the same encoder on a copy of the same messages and return each text as its common prefix with the prompt plus the rest, so the hints are computed from the exact texts; tests compare every path with the previous implementation. CPU benchmark (follow-up turn, hints p50): 111K tokens 12.5 → 6.9 ms, 337K 41.2 → 17.3 ms, 529K 70.3 → 27.1 ms; on the request path with the token cache 72.8 → 12.5 ms at 529K. A worker that dies turns it off for the process (logged); the renders then run on the request thread |
| `HIVE_IMAGE_HOLD` | on | With images prepared by `MediaTokens`: each image goes to the daemon with a content key (its source bytes and the vision arguments), and an image the daemon accepted before that lies inside the part of the prompt shared with the conversation's previous request is sent as `held` without its patch bytes — the daemon resumes from that part and takes the image's signature from the hash it recorded for the key. The daemon answers `images missing` when it does not know a held image (a restart) or would have to encode it (its reuse ends before the image); the server then sends the same request with every image's bytes (`images_resent` in the request record; `images_held` counts the images left out, `image_bytes` the bytes sent). Production 2026-10-26..28: an agent conversation with screenshots sent 50–300 MB of patches every turn, send → admitted p50 298 ms at 50–100 MB and 797 ms at 200–300 MB. `0` = every image's bytes on every request, without keys |
| `HIVE_STAGE_STATUS` | off | Engine-side stage of each request at `GET /v1/hive/requests/{id}` (`id` = the response id of the first stream chunk): `queued` (other requests were in flight when it arrived — waiting for admission), `prefill` (also before admission when nothing is ahead, with nothing read yet; with the reused and to-be-read token counts, the tokens read so far, the current read rate `prefill_rate` in tokens/s and the time left `prefill_eta_s` at `updated` — both from a cost per token that grows with the position, fitted to this request's chunks (before its first chunk ends: the fit of the last long read, kept in `prefill-rate.json` next to the daemon socket with the chunks it came from; a fit is used and kept only if its cost is positive from position 0 on and it predicts those chunks' total time within ±50 %, and a read resuming more than a quarter of the way in does not replace it); both are `null` when the time left would imply a speed 8x below the slowest or above the fastest whole chunk measured — and `seen_before`, whether this server already served the conversation key), then `thinking` / `answer` / `tool_call` (with the tool name once written) and `done` / `error`; entries are kept 120 s after the end. Off = the route answers 404 and responses are byte-identical — the status is a separate channel for clients that want to show what a response is waiting on |
| `HIVE_TURN_PRERENDER` | off | Server: when a turn ends with an answer and had reasoning, read the conversation ahead in the form of its next request — this turn's reasoning removed (templates drop reasoning before the last user message; clients often send it back only within a turn) — up to where the next user message's content starts, as a lowest-priority one-token request of a separate session with a boundary there. That session (and any `<conversation>~k` slot of concurrent requests) continues from the conversation's own prompt checkpoints, so the read-ahead only prefills what this turn added after its deepest matching prompt end (measured on DeepSeek: a first turn's read-ahead went from 19,228 tokens prefilled from 0 to 260). The next user message then resumes right before itself instead of re-reading the whole last turn (measured: an agent turn of 57,473 tokens re-read in 35.8 s on GLM). Skipped below 4,096 tokens, and when it would save fewer than 4,096: the session already holds the request and its answer, so a next prompt that only appends to them (a client that sends its reasoning back, with a template that keeps it) needs no read-ahead. Whether this turn's reasoning is removed follows the client: what the request's earlier turns show, and for a conversation of one user message (a background job's tool loop) what that client's (user-agent's) earlier requests showed — nothing seen, no read-ahead. A client that renders the answer differently only loses that snapshot, and that conversation is not read ahead again; the conversation's next request records how much of the read-ahead text its prompt kept (`prerender_chars`, `prerender_kept_chars`) and, when it differs, the token position and the text on both sides (`prerender_miss`) — the daily report lists those turns |
| `HIVE_ANTHROPIC_KEEP_THINKING` | on | Server, `/v1/messages`: the `thinking` blocks an Anthropic client replays in an assistant turn of the history become that turn's `reasoning_content`, as on the chat endpoint. A family whose template keeps history reasoning (Qwen4 `preserve_thinking`, Glimmer `PRESERVES_HISTORY_REASONING`) then renders the turn as the model generated it, so the next prompt continues the session's own tokens instead of resuming from the prompt checkpoint and reading the answer again. `0` = drop the blocks (the behaviour before 2026-12-16). The request log's `hist_reasoning` counts the history turns that arrived with reasoning |
| `HIVE_REASONING_MEMO` | on (`1`) | Server (`reasoning-memo.json` next to the daemon socket): on families whose chat template preserves history reasoning across turns (`PRESERVES_HISTORY_REASONING`, e.g. Glimmer), record the exact unstripped `[reasoning_content, visible_content]` pair emitted on final non-tool turns and restore missing `reasoning_content` verbatim when a client replays that assistant turn without its thoughts (including background cache warmers). Preserves 100% of the generated assistant turn's KV cache right up to `<\|eot\|>` without rewinding to the previous user prompt (`0` = off) |
| `HIVE_LOCAL_RAG_DEFAULT` | `off` | Server default mode (`off`, `pre`, or `conf`) for hybrid local retrieval when a request omits `rag_assist` and `X-Hive-Rag`; configured alongside `HIVE_LOCAL_RAG_URL` (`http://127.0.0.1:8095`), `HIVE_LOCAL_RAG_MIN_SCORE` (`0.85`), `HIVE_LOCAL_RAG_TOP_K` (`2`), `HIVE_LOCAL_RAG_CONF_THRESHOLD` (`7.6`), and `HIVE_LOCAL_RAG_TIMEOUT_S` (`2.5`) |
| `HIVE_GLM_CLEAR_THINKING` | off | GLM: render with `clear_thinking=true` (earlier turns lose their reasoning). Off = the official template's default (false: reasoning a client sends back is kept, so the conversation stays a prefix of its next request) |
| `HIVE_STAGE_PROGRESS_MS` | 1000 | Daemon: with a request that asked for stages (`HIVE_STAGE_STATUS` on the server), also report how much of the prompt is read *inside* a prefill forward, at most once per this period (ms) — the layer boundaries of the running forward give the fraction of layers done, sent as rows (chunk start + rows × fraction). Without it a long prompt showed 0 % for a whole chunk (about 25 s on GLM, 20 s on DeepSeek, 9 s on Qwen3.8-Flash-Next). On the GPU the fraction is what the GPU has executed: an event per layer boundary, queried without waiting when the period is due (the host issues layers ahead of the GPU — the host-side index jumped to 75 % of a chunk, then stood still for 8 s). Cost: one clock read and one event record per layer boundary and one short line per period, no GPU synchronization; the Qwen3.8-27B GPU path keeps chunk notices only (its chunks are 2,048 rows, about 0.5 s). `0` = off |
| `HIVE_SESSION_STORE` | off | Daemon: a directory for the persistent session store. Prompt checkpoints and boundary snapshots are written there as they are made (a writer thread; only segments not already on disk, so a follow-up turn writes its increment), and a conversation the daemon does not hold — after a restart, a model switch or a long eviction — continues from its checkpoint on disk; a boundary snapshot on disk serves other conversations with the same prefix. One subdirectory per daemon, store format, checkpoint config and image shape — no build id: before ready a new build resumes the store's canary (the state of a fixed token sequence, written by the build that created the directory) and compares its logits with its own prefill; a mismatch, or entries without a canary, drops the directory (`HIVE_STORE_CANARY*` below). Before 2026-10-19 the build was part of the key and every rebuild dropped every stored conversation. Every file is written to a temporary name, fsync'ed and renamed; a byte range is used only if its length and hash match. Measured motivation: a 379,914-token GLM conversation re-read in 138 s after a restart; its state is ~7.5 GB, read back from NVMe in seconds. `scripts/hive-start.sh` mounts the directory at the same path. `flush` empties it too |
| `HIVE_SESSION_STORE_GB` | 64 | Disk budget of the session store per daemon. Two classes: entries never read since they were written (a one-off request's checkpoint, a boundary nobody resumed from) go first, least recently used first; entries in use (read, reused in memory, a conversation's checkpoint that continues an earlier one, a checkpoint of a request with history, a lead snapshot) go first only once they hold more than 80 % of the budget or nothing unread is left. Counts are kept in the metas (they survive a restart). Measured 2026-11-16 (FN, 120 GB, plain LRU before): 631 one-off requests in 75 minutes wrote 225 GB never read again and pushed out 30 of the 32 conversations over 30K tokens |
| `HIVE_SESSION_STORE_MIN_FREE_GB` | 32 | Space the store leaves free on its filesystem: when other files fill the disk, the budget shrinks below `HIVE_SESSION_STORE_GB` (down to 0) and the store gives back its own entries first. `0` = no floor. `stats` shows the budget in force (`budget_now`) |
| `HIVE_CACHE_LOAD_TIMEOUT_S` | 120 | Server: how long `POST /v1/hive/cache/load` waits for the daemon's answer before replying 202 (`"loading": true`); the read itself continues |
| `HIVE_DROP_SUPERSEDED_HEAD` | on | Server: when a conversation key (`prompt_cache_key`, `session_id`, `X-Session-ID`, `user`) moves to a new session ID because its leading system/user head changed and no in-flight request or other key references the old session, drop the superseded session from daemon memory and persistent storage (`0` = keep superseded sessions until LRU eviction) |
| `HIVE_STORE_CANARY` | on | `0` = no canary check at start-up (the store is trusted as is) |
| `HIVE_STORE_CANARY_TOKENS` / `HIVE_STORE_CANARY_TAIL` | 2048 / 16 | Canary prompt length (at most half the context) and the tail run from its resumed image |
| `HIVE_STORE_CANARY_TOL` | 4 | The store is kept when the canary logits (prompt end, and the tail run from the resumed stored image) have the same argmax and a KL divergence from this run's of at most this many times the noise this run measures between two prefills of its own (clamped to 1e-3 … 0.25 nats). Runs of one build are not bit-identical (CPU-computed experts, timing-driven DMA/CPU split): two starts of one DeepSeek build differed by relative L2 0.18 on random-token logits |
| `HIVE_REPORT_CLIENTS` | unset (all traffic) | Read by `tools/hive_daily_report.py`, not by the server: comma-separated user-agent prefixes whose requests count as real use; requests carrying an `x-client-test` header (the bundled benchmarks set it) are left out of the per-request sections. The server's own read-ahead requests (`HIVE_TURN_PRERENDER`, no client headers) are kept for the conversations that are |

Variables used only by the test harnesses (`HIVE_TEST_SANITIZER`, `HIVE_DAEMON_NEGATIVE`, ...) are listed in
[validation.md](validation.md#harness-variables).

## HTTP request fields

### `POST /v1/chat/completions`

| Field | Default | Meaning |
| --- | --- | --- |
| `messages` | — | Chat messages; image parts (and `video_url` parts on GLM) and tool calls/results are rendered by the model's own encoding (DeepSeek: `encoding/`; GLM: `chat_template.jinja`) |
| `tools` | — | Function definitions (rendered into the system message) |
| `stream` | false | Server-sent events |
| `max_tokens`, `max_completion_tokens` | rest of the context | 0 or absent = up to `max_ctx` minus the prompt |
| `temperature` | 1.0 | Sampling temperature (0 = greedy) |
| `top_p` | 0.95 | Nucleus sampling. Below 1 the daemon samples within the GPU's top 1024 candidates when they hold the needed mass (else a full sort); at 1 (or with `min_p` only) it draws from the full distribution in one pass without sorting |
| `top_k` | 0 = off | Top-k |
| `min_p` | 0 | Min-p |
| `seed` | 0 | Random seed |
| `stop` | — | Stop strings, matched on the visible answer text only (not in reasoning) |
| `ignore_eos` | false | Do not stop at EOS (fixed-length benchmarks) |
| `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort` | 75 (GLM: `high`) | DeepSeek: `none` (thinking off), `minimal` 25, `low` 50, `medium`/`high` 75, `xhigh`/`max` 100, or a number 1–100. GLM: `low`, `high`, `max`; `none`/`minimal` → `low` (or an empty thinking block with `HIVE_GLM_NOTHINK=empty`), `medium` → `high`, `xhigh` → `max`, numbers < 50 / < 90 / ≥ 90 → `low` / `high` / `max`. Glimmer: `low` (8), `medium` (32), `high` (256), `xhigh` (512), or HTTP header `X-Hive-Effort` on both `/v1/chat/completions` and `/v1/messages` |
| `reasoning_strength`, `chat_template_kwargs.reasoning_strength` | family default | Glimmer: continuous integer reasoning strength (`1..1024`) overriding the discrete `reasoning_effort` presets (`1..12` selects the `low` template header with explicit `Reasoning strength: N.` system guidance) |
| `logprobs`, `top_logprobs` | false / 0 | OpenAI-compatible per-token log-probabilities (`top_logprobs` clamped to `0..20`); computed directly from the sampling candidate buffer with zero overhead when off. Also records DeepConf confidence stats under `hive.conf` (`mean`, `min_group`, `bottom10_group`, `stopped_early`) |
| `deepconf` | — | Non-streaming `/v1/chat/completions` parallel Best-of-N with Meta DeepConf confidence gating: `{"n": 2..8, "mode": "vote"\|"verify"\|"synthesize", "conf_k": 20, "conf_window": 256, "early_stop_pct": 0.15, "keep_top_pct": 0.5}`. Uses 2-stage warmup + online `conf_stop` early stopping for `n >= 5` |
| `rag_assist` | — | Hybrid local retrieval on `/v1/chat/completions` and `/v1/messages` (streaming and non-streaming): `{"mode": "pre"\|"conf"\|"off", "url": "http://127.0.0.1:8095", "conf_threshold": 7.6, "min_score": 0.85, "top_k": 2}` (or `false` to disable). Can also be controlled per request via HTTP header `X-Hive-Rag: pre\|conf\|off` or server defaults `HIVE_LOCAL_RAG_DEFAULT` / `HIVE_LOCAL_RAG_URL` / `HIVE_LOCAL_RAG_CONF_THRESHOLD` / `HIVE_LOCAL_RAG_MIN_SCORE` / `HIVE_LOCAL_RAG_TOP_K` (default `off`). In `pre` mode, retrieval runs concurrently alongside CPU prompt tokenization (`0.0 ms` serial latency on 0-hit turns), skips personal/conversational/update queries without technical cues, and records injected reference blocks in `RagMemo` (`rag-memo.json`) so follow-up turns preserve 100% of their cached KV prefix. In `conf` streaming mode, confidence is monitored during initial thinking tokens before any visible answer or tool call is emitted, cancelling and retrying only when local retrieval returns relevant passages. Automatically skipped on warmup probes (`max_tokens <= 4`), tool-result continuations, and short replies (`< 8` chars), and fails open on retrieval timeout |
| `chat_template_kwargs.thinking` (or `enable_thinking`) | true | `false` = no reasoning on DeepSeek; on GLM the same as `none` above |
| `max_thinking_tokens` (alias `thinking_token_budget`; top level or in `chat_template_kwargs`) | no cap | Reasoning cap: at N reasoning tokens the daemon forces `HIVE_THINK_EXIT_TEXT` + `</think>` and the model writes its answer |
| `allowed_tools` | — | List of tool names (a subset of `tools`) the next call may use: the tool-name span of a DSML block is constrained to them at sampling, nothing else changes (`HIVE_TOOL_MASK`). Absent, `null`, `[]`, only unknown names, every tool or `tool_choice: "none"` = no restriction. DeepSeek only |
| `prompt_cache_key`, `session_id` (or header `X-Session-ID`), `user` | — | Conversation key, first one present in this order (the OpenAI/Kimi, OpenRouter/vLLM/SGLang and older OpenAI fields). Mixed with the conversation head into the session key, so conversations whose head is identical (fixed instructions sent as the first user message) no longer share one session. With a key, the generation-suffix hint below is sent from the first turn |
| `hive_session_id` | — | Explicit session identifier for conversation reuse (overrides the above) |
| `priority`, `service_tier` (or header `X-Hive-Priority`) | 0 | Scheduling priority — vLLM `priority` / HTTP header `X-Hive-Priority` (an integer, lower runs first, clamped to ±1000; body `priority` takes precedence over header) or OpenAI `service_tier` (`flex` = 1, `priority` = −1). A decode step runs only the best priority among the running requests (the others keep their state and resume after it), and the queue hands out the best priority first, FIFO among equals, never below a running request. With `HIVE_LAYER_YIELD` a request whose priority beats every request being prefilled is admitted at a layer yield of that prefill and decodes to the end before it resumes (performance step 34) · `HIVE_PRIORITY_SHARED=N` makes every priority ≤ N one class (they decode together and do not hold one another's decode, prefill or admission; priorities above N keep the strict order) |
| `metadata` | — | Logged only |

The session key is otherwise a hash of the messages up to the first user message (mixed with the conversation key when one is sent). Concurrent requests of the
same conversation get auxiliary sessions (`~1`, `~2`, ...). A prompt longer than the context returns HTTP 400
with code `context_length_exceeded`. Responses carry the standard `usage` and a `hive` object (prefill/decode
ms, cached prefix length, cache hits, CPU experts, DMA rows, CPU wait, batch rows, MTP steps/drafted/accepted,
and the reasoning-cap counters when a cap was requested).

### `POST /v1/messages`

| Field | Meaning |
| --- | --- |
| `system`, `messages` | Text, `image`, `tool_use` and `tool_result` blocks |
| `tools` | `name`, `description`, `input_schema` |
| `max_tokens`, `temperature` (1.0), `top_p` (0.95), `stream`, `stop_sequences` | As above |
| `metadata.user_id` | Mixed into the session key |
| `hive_session_id` | Explicit session identifier |
| `thinking` | `{"type": "disabled"}` = no reasoning; `budget_tokens` selects the effort: < 2000 low, < 8000 medium, otherwise high (it is not a token cap) |
| `output_config.effort` | Effort level, as `reasoning_effort` |

`top_k`, `min_p`, `seed` and `max_thinking_tokens` are not forwarded on the messages endpoint.
An assistant turn's `thinking` blocks in `messages` are kept as that turn's reasoning (`HIVE_ANTHROPIC_KEEP_THINKING`); `redacted_thinking` blocks are ignored.

### Control endpoints

| Endpoint | Body | Meaning |
| --- | --- | --- |
| `POST /release_memory_occupation` (alias `/admin/sleep`) | optional `{"level": 2\|3, "timeout_s": N}` | Sleep after running requests finish. HTTP 400 `not idle` if `timeout_s` passes first |
| `POST /resume_memory_occupation` (alias `/admin/wake`) | `{}` | Wake; HTTP 503 if VRAM is still taken (stays asleep) |
| `GET /admin/vram` | — | Current dynamic VRAM budget state (`vram_budget`: `limit_mb`, `own_vram_mib`, `experts_vram_mib`, `slots`, `slots_total`, `partial`, `vmm`) plus device VRAM stats (Qwen4 FP8) |
| `POST /admin/vram` | `{"limit_mb": N, "reserve_mb": M, "timeout_s": T}` | Resize the runtime VRAM budget in place without restarting (`limit_mb: 0` removes the cap). Drains running requests while queueing new arrivals, offloads idle session KV to RAM via delta images, unmaps/remaps CUDA VMM expert slots (`0 B` copied on shrink, async pinned H2D of missing slots only on expand), and resumes the queue. HTTP 400 `not idle` on `timeout_s`, `below fixed` if `limit_mb` is smaller than the fixed model+KV footprint |
| `POST /flush_cache` | — | Drop every reusable prompt state (session checkpoints and history, archived sessions, boundary snapshots) so the next request of any conversation is prefilled from scratch; the expert cache is kept. HTTP 400 `not idle` while a request is decoding (retry when idle). For benchmarks between runs |
| `GET /health` | — | `loading` (503), `ready`, `draining`, `sleeping`, `waking`, plus VRAM use |
| `GET /live` | — | Liveness of the API server |
| `GET /v1/models` | — | One model, `hive` |
| `GET /v1/hive/cache?key=K[&key=K2…]` | — | Where each conversation's reusable state is (`vram`, `ram`, `ssd` or `none`, with `tokens`, `bytes` and every tier) by the client's conversation key — see [architecture: session cache location](architecture.md#session-cache-location) |
| `POST /v1/hive/cache/load` | `{"key": K}` | Read a conversation's stored prompt checkpoint (`HIVE_SESSION_STORE`) into RAM ahead of its next turn; a conversation already in VRAM or RAM is left as it is. Answers the place afterwards; 202 with `"loading": true` if the read outlasts `HIVE_CACHE_LOAD_TIMEOUT_S` |
| `POST /v1/hive/cache/drop` | `{"key": K}` or `{"keys": […], "sessions": […], "disk": true}` | Immediately release specific idle session(s) from VRAM, host RAM, and (when `disk` is true, default) the session store without waiting for the daemon to be globally idle; any session currently decoding/prefilling is marked to drop immediately upon completion (`deferred`). One-shot callers can also pass `"store": false` in the request body or header `X-Hive-Ephemeral: 1` on `/v1/chat/completions` and `/v1/messages` to skip checkpointing and auto-drop on completion |
| `DELETE /v1/sessions/{id}` | `?disk=1\|0` | REST alias for `POST /v1/hive/cache/drop` targeting a single conversation key or session id |
| `GET /v1/hive/requests/{id}` | — | With `HIVE_STAGE_STATUS`: the engine-side stage of a request (`id` = the response id of its first stream chunk); 404 when the option is off or the id is unknown (an entry is kept at least 120 s after the request ends, then dropped when a later request starts) |
