# Performance and how we got there

The Qwen4 results below use dedicated HTTP workloads. The later sections trace
DeepSeek-V4.1-Flash and GLM-5.3-Flash on their reference machine. See
[benchmarks.md](benchmarks.md) for the real-chat benchmark.

## Qwen4 block verification and replayed reasoning (2026-12-16)

One RTX PRO 6000 Blackwell 96 GB at 450 W ran Qwen4-35B-A3B-NVFP4 with native MTP, a 32K draft
vocabulary, BF16 KV, all 10,240 expert slots resident and a 65,536 MiB engine budget. Every
comparison alternated its two settings inside one running daemon through the run-time switches, so
both sides shared the build, the process and the machine state. No other request reached the
engine. Other work on the host used about ten of its 64 CPU cores during the runs. The GPU peaked
at 410 W and 67 °C with no Xid or AER events.

### Block verification of sampled drafts

`HIVE_MTP_BLOCK_VERIFY` (default on) verifies a sampled draft chain jointly and keeps the longest
surviving prefix (Sun et al., arXiv:2403.10444). The token-wise rule stops at the first rejected
draft. The workload was the twelve prompts of `tools/bench_chat.py` with thinking at high effort,
temperature 1.0, top-p 0.95, top-k 20 and 600 output tokens, sent without streaming. Four rounds
alternated the order of the two rules.

| Measure | Token-wise | Block | Change |
| --- | ---: | ---: | ---: |
| Single request, tokens per decode step | 2.289 | 2.313 | +1.0% |
| Single request, decode tok/s | 365.7 | 370.6 | +1.3% |
| Single request, drafts accepted | 40.76% | 41.73% | +0.97 pt |
| Four concurrent, tok/s over wall time | 899.1 | 906.3 | +0.8% |
| Eight concurrent, tok/s over wall time | 1,185.4 | 1,264.9 | inside the spread |

Single requests decoded 28.7K tokens per side, the concurrent rows 57.4K. Three of the four
single-request rounds favoured the block rule. The eight-way rounds read 1,226, 1,008, 1,278 and
1,275 tok/s token-wise against 1,265, 1,226, 1,280 and 1,290, so that row shows no change. The
gain is small next to the 5–8% the paper reports for separate draft models. Chains here are short:
3.3 drafts per step with 41% of them accepted on this workload.

**Distribution check.** A short sampled answer (five random integers at temperature 1.0, top-p
0.95, top-k 20) was requested 21,902 times with three rules interleaved in one daemon: the
token-wise rule (9,998 answers), the block rule (9,920) and an exact reference in which a draft
survives only when the target's own sample equals it (1,984). Chi-square tests over nine features
of the answers (each of the five numbers, three adjacent pairs, the answer's shape) found no
difference: block against token-wise p 0.43 to 0.85, block against the reference p 0.34 to 0.54,
token-wise against the reference p 0.15 to 0.74. This checks the engine path end to end. The
argument for the rule itself is the CPU test, which compares emitted sequences with plain sampling
and catches four deliberately broken variants of the header.

### Copied continuations on sampled requests

`HIVE_SUFFIX_DRAFT_SAMPLED` (opt-in, set in `config/qwen4.env`) lets the exact suffix drafter
propose at temperature > 0. A copied token is a point-mass draft, accepted with the target's own
probability of that token. The code workload gave six source files of 70 to 170 lines and asked
for the whole file back with one comment line added, at high effort and temperature 1.0. Two
rounds alternated the switch.

| Measure | Off | On |
| --- | ---: | ---: |
| Code edit, decode tok/s | 651.0 | 670.9 (+3.1%) |
| Code edit, drafts accepted | 78.6% | 92.7% |
| Code edit, tokens per decode step | 5.22 | 4.18 |
| Code edit, suffix steps / drafts / accepted | – | 5,800 / 19,420 / 99.1% |
| Chat, decode tok/s | 368.3 | 376.7 |
| Chat, suffix steps / drafts / accepted | – | 20 / 85 / 38.8% |

The chat difference is inside the spread: 20 of about 6,000 steps used a copied draft. On the code
edit a step carries fewer drafts with the drafter on (3.4 against 5.4) and still runs faster,
because it skips the draft forward. The gate sizes a verify from the acceptance it learned for MTP
drafts of that confidence, not from the 99% the copied drafts get. Sizing it from the suffix
drafter's own record is left open.

### Replayed reasoning on the messages endpoint

Anthropic clients send an assistant turn's thinking blocks back with the history. The server used
to drop them, so every earlier turn was rendered with an empty thinking block and the next prompt
left the session's own tokens at the start of the answer. With `HIVE_ANTHROPIC_KEEP_THINKING`
(default on) the blocks become the turn's `reasoning_content`. A two-turn check on the chat
endpoint shows the mechanism: with the reasoning replayed the second prompt continued all 297
tokens of the first exchange, without it none.

The agent loop below ran 16 tasks over `/v1/messages` at high effort. Each task follows a ledger
through six to eight tool calls, and the next key depends on the parity of a running total. The
same tasks ran with the client replaying its thinking blocks and with the client stripping them,
which reproduces the earlier server behaviour. The order alternated per task.

| Measure | Stripped | Kept |
| --- | ---: | ---: |
| Tasks solved | 15 / 16 | 16 / 16 |
| Turns | 155 | 138 |
| Output tokens | 14,042 | 8,415 (−40%) |
| Prompt tokens read again | 8,689 | 5,847 (−33%) |
| Wall time | 32.2 s | 18.7 s (−42%) |

Without its earlier reasoning the model worked the running total out again on every turn. This is
one synthetic task family. It shows the mechanism and is not an agent benchmark.

### Long outputs in the request log, and a session-store study that changed nothing

Five days of serving logs (12,574 requests) held two runaway generations: 128,000 tokens that ran
into the output limit and 149,755 tokens that the client cancelled. Together they took 8.8% of the
period's decode time. Both decoded at 175 to 195 tok/s with 14 to 18% of drafts accepted, unlike a
plain repetition loop, which accepts over 96%. The log could not say whether the thinking span had
closed. The daemon now counts thinking tokens for uncapped requests (`done.think_tokens`) and
gives outputs of 2,048 tokens or more a content-free signature of their last tokens
(`done.tail`: distinct tokens among the last 512 and the repeat period of the last 256).
`tools/hive_daily_report.py` shows both in its top-output table. Nothing is cut or forced.

The same logs showed the session store at its 600 GB budget, with 25,149 snapshots writing
3,356 GB in nine and a half days. Snapshots of prefixes under 1K tokens were 2.2% of those bytes,
and restoring one from the SSD took 68 ms at the median, about what reading the tokens again
costs. Long prompts read again from the start numbered 12 in five days, 48 s of prefill. The store
was left as it is.

## Qwen4 adaptive decoding and image reuse (2026-12-12)

One RTX PRO 6000 Blackwell 96 GB at 450 W ran both profiles with Qwen4-35B-A3B-NVFP4,
native MTP, a 32K draft vocabulary, BF16 KV and all 10,240 expert slots resident.
The workstation used a 49,152 MiB engine budget, retained BF16 weights, a 16,384-token
chunk and an effective batch limit of 12. The constrained run used a 32,607 MiB GPU
budget, a 60 GB decimal container limit including file cache, no retained BF16 weights,
an 8,192-token chunk and a batch limit of 8. **The constrained run measures memory fit
on the same GPU. RTX 5090 hardware throughput remains unmeasured.**

### Adaptive profile

The baseline used the previous build with a first stage of two drafts. Both builds
allowed up to seven single-request drafts and four per batch member, with extension
from draft four at confidence 0.90. The new build used `HIVE_MTP_DRAFT_STAGE=3`,
`HIVE_MTP_GATE_INCL_DRAFT=1` and `HIVE_QWEN_GDN_WARPS=2` on the workstation.
The constrained profile used four warps and `HIVE_QWEN_KV_STEP=2048`. These comparisons
include the effects of both code and settings. The batch gate stayed adaptive.

| Workload | Unit | Workstation before | After | Gain | Constrained before | After | Gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | tok/s | 461.43 | 472.44 | +2.39% | 460.46 | 462.18 | +0.37% |
| Greedy, presence penalty 1.5 | tok/s | 442.94 | 447.09 | +0.93% | 446.98 | 450.84 | +0.86% |
| Chat, single | tok/s | 402.24 | 412.13 | +2.46% | 416.89 | 415.61 | -0.31% |
| Thinking, high | tok/s | 384.93 | 386.76 | +0.48% | 393.51 | 409.55 | +4.08% |
| Chat, four concurrent | tok/s | 888.77 | 975.72 | +9.78% | 903.36 | 945.37 | +4.65% |
| 15,533-token prompt | ms | 842.44 | 826.15 | +1.93% | 819.41 | 812.53 | +0.84% |
| Changed image | ms | 138.38 | 133.60 | +3.46% | 130.64 | 132.50 | -1.43% |
| Repeated image | ms | 138.10 | 98.81 | +28.45% | 126.94 | 91.60 | +27.84% |

Each cell is the median of two runs of eight cases after a warm-up per run. Runs
repeated the same seeds. Higher throughput and lower latency give positive gains.
Small gains can reverse across runs. In particular, the workstation high-effort
medians fell 0.23% and 0.57% separately even though pooling the samples gives +0.48%.
Treat this result as inconclusive. Single-request deterministic message hashes matched
80/80 on the workstation and 79/80 under the cap. Sampled messages matched 1/96
and 0/96 respectively. Adaptive draft lengths change random-number consumption.
These checks do not establish quality equivalence.

**Method.** The gateway was stopped and one inference process served non-streaming
HTTP requests directly. Each run used 99 requests including warm-up. No timed
request reused a prompt prefix or decoded on the CPU. For the first five rows,
the prompt asked for 100 database optimization techniques with examples. The
high-effort prompt also asked for a solution process. All generated 512 tokens.
Chat used temperature 0.7, top-p 0.8 and presence penalty 1.5. High used temperature
1.0, top-p 0.95 and no penalty. Both used top-k 20. Four-way throughput divides
all four output counts combined by wall time to the last completion. The latency
tests allowed 32 output tokens. Image requests alternated the color of a square on
a 960 by 640 canvas, then repeated the same image with a different text prompt.

### What changed and what stayed experimental

The engine copies sampled draft results together, partitions the 32K draft head
into 1,024-entry blocks for top-16 selection and skips full vocabulary transfers
when all batch members can use device candidates. Constrained requests retain full
rows. Prefill scratch can stay mapped with enough headroom. The vision encoder
compares the patch buffer byte for byte on a matching grid before reusing the last
output. Changed pixels still run the encoder.

A separate experiment enabled full batch verification with single and batch draft
limits of five and three, four GDN warps and a KV step of 2,048. Against a freshly
measured baseline with those same limits and a first stage of three, a first stage
of four, extension confidence 0.65 and `HIVE_QWEN_DRAFT_MIN_PREFIX=0.12` improved
four-way throughput by 11.28% and 9.72% respectively. High changed by +0.93% and
-0.72%. Under the cap, median accepted drafts fell from 319 to 312.5 per 512 tokens.
This experiment uses a different baseline from the adaptive table. Full batch
verification and the new proposal controls remain opt-in.

## Reference machine

| Part | Value |
| --- | --- |
| GPU | 1 × NVIDIA RTX PRO 6000 Blackwell, 96 GB, power limit 600 W, PCIe 4.0 x16 |
| CPU | AMD Threadripper PRO 3975WX (32 cores, Zen 2, AVX2, no AVX-512) |
| RAM | 1 TB DDR4, 8 channels, 2 NUMA nodes (measured ~61 GB/s per node) |
| Storage | weights on one PCIe 4.0 x4 NVMe (measured 7.1–7.3 GB/s with parallel O_DIRECT reads) |
| PCIe | measured 27.9 GB/s host → GPU |
| Models | DeepSeek-V4.1-Flash, original MXFP4 checkpoint (`config/hive.env`) · GLM-5.3-Flash, NVIDIA NVFP4 checkpoint + Z.ai FP8 tensors (`config/glm.env`) |

## How it is measured

- **Headline and the latest steps of both models:** the real-chat benchmark `tools/bench_chat.py`
  ([benchmarks.md](benchmarks.md#real-chat-benchmark-headline)).
- **DeepSeek steps 1–20:** the development benchmark `tools/bench_tune.py` (historic — not re-run after step 21). Restart the
  server for every configuration, warm up (3 requests × 300 tokens), check 3 known answers; decode with 1 stream ×2, 4 and 8
  concurrent streams on fixed story prompts, 256 tokens each, throughput summed over streams; prefill: time to first token for
  prompts of 1K, 4K, 15K, 42K and 80K tokens (100K with `BENCH_PF100K=1`) cut from a frozen text snapshot of this repository,
  plus decode speed (192 tokens) after the 80K prompt. Steps 13–20 name their own scenario (`tools/bench_turns.py` for the
  chat shapes with several users).
- **GLM steps:** first the engine alone (`glm_check`, greedy, one request), then the daemon with A/B runs of 12 chat requests
  per configuration, interleaved, restarted per configuration.
- Noise floor from repeated identical runs: c1 ±1 %, c4 ±3 %, c8 ±1–2 %, prefill ±2 %. Changes inside the
  noise floor were not adopted.
- Correctness gates for every adopted change: kernel tests that compare against the previous kernel bit for
  bit (or within the documented tolerance), layer-by-layer comparison with the reference model (DeepSeek's "oracle", the
  transformers implementation for GLM), and the self-contained quality suite (long context, Korean/English QA, code, tool
  calls, operations — 179 items on DeepSeek, 163 on GLM; see [validation.md](validation.md#quality-suite)).

## DeepSeek-V4.1-Flash

### Result

Headline (the real-chat benchmark, `tools/bench_chat.py` — [benchmarks.md](benchmarks.md#real-chat-benchmark-headline)),
before and after step 21, with steps 22–23 (two runs; the step-21 column is one run — one-stream runs of the step-21 build
measured 82.2–84.9 tok/s on 2026-10-05, so the step-22 gain is the interleaved 83.9 → 86.0 of its row, not the difference of the columns),
and with steps 29–32 at the GPU's full 600 W and with the board capped at 300 W (`nvidia-smi -pl 300`; one run each, same build, CPU
boost off — 3.5 GHz; no other request on the engine). The long-prompt step builds its prompts from `docs/*.md`, which grew: the
current column's prompts are 17.7K / 44K / 57K tokens:

| Streams | Steps 1–20 | Step 21 | Steps 22–23 | Steps 29–32, 600 W (current) | Steps 29–32, 300 W cap |
| --- | --- | --- | --- | --- | --- |
| 1 | 53.8 tok/s | 76.9 tok/s | 85.3 tok/s | **80.7 tok/s** | 82.9 tok/s |
| 2 / 4 | 68.4 / 81.1 | 92.6 / 124.0 | 92.9 / 124.6 | **106.4 / 125.0** | 99.9 / 115.8 |
| 8 / 16 / 32 | 100.2 / 98.4 / 105.1 | 173.0 / 172.7 / 174.3 | 175.0 / 178.1 / 181.5 | **172.8 / 171.6 / 176.9** | 157.9 / 160.8 / 163.1 |
| Decode after a 17K / 42K / 54K prompt | 36.9 / 43.8 / 44.5 | 64.1 / 72.6 / 77.4 | 63.4 / 79.1 / 75.8 | 71.9 / 82.3 / 74.1 | 71.2 / 80.6 / 72.1 |
| Time to first token, 17K / 42K / 54K | 4.94 / 7.38 / 9.63 s | 4.95 / 7.48 / 9.63 s | 5.05 / 7.53 / 9.69 s | 4.90 / 7.49 / 9.59 s | 6.56 / 11.00 / 13.66 s |
| Quality suite | 172 / 179 | 175 / 179 | (steps 22–23 do not change outputs) | (not re-run) | |

One-stream decode moves by a few percent between runs of the same build (80.7 and 82.9 above are the same build at 600 / 300 W;
the board cap costs prefill and many-stream decode, not one stream).

#### Thinking traffic (2026-10-25, the VRAM-size cell)

The VRAM-size table's cell (96 GB, 262K context, vision on, `--conc 1,4,8,16 --long 8000,32000,64000`, one discarded c1 pass, 600 W) run three
times on the same build: the published axes (thinking off, temperature 0), the thinking traffic of a chat client (`--effort low --temperature 1.0`,
server default top_p 0.95) and the same with `--top-p 1.0` (no nucleus — the case the order-free and two-stage sampling paths serve):

| Axis | Thinking off, T 0 | Thinking low, T 1.0 | Thinking low, T 1.0, top_p 1.0 |
| --- | --- | --- | --- |
| c1 (tok/s) | 85.1 | 79.8 | 79.8 |
| c4 / c8 / c16 total (tok/s) | 122.9 / 176.2 / 173.0 | 119.7 / 156.9 / 153.5 | 117.4 / 159.0 / 157.3 |
| First token, 8K / 32K / 64K (s) | 3.82 / 6.55 / 11.56 | 3.77 / 6.53 / 11.59 | 3.77 / 6.55 / 11.60 |
| Decode after it (tok/s) | 73.8 / 74.4 / 73.8 | 67.1 / 65.0 / 72.8 | 64.1 / 64.9 / 63.6 |

The thinking columns speculate less (mid-confidence drafts at temperature 1) and sample every row; with top_p 1.0 they now cost the same as
with top_p 0.95 — before the order-free path, every token of a top_p 1.0 request sorted the vocabulary (8.5 ms against a 17 ms step).

The development history below uses the development benchmark `tools/bench_tune.py` ([How it is measured](#how-it-is-measured);
it reads lower than the chat benchmark and was not re-run after step 21):

| Metric | First working version | Steps 1–20 | Change |
| --- | --- | --- | --- |
| Decode, 1 stream (tok/s) | 29.6 | 50–60 (two runs) | ×1.9 |
| Decode, 4 streams total (tok/s) | 55.3 | 108–111 | ×2.0 |
| Decode, 8 streams total (tok/s) | 71.1 | 136–141 | ×2.0 |
| Prefill 15K (s) | 16.4 | 4.83 | ×3.4 |
| Prefill 42K (s) | 37.4 | 7.43 | ×5.0 |
| Prefill 80K (s) | 69.7 | 13.98 | ×5.0 |
| Prefill 100K (s) | — | 16.39 | |
| Prefill 1K / 4K (s) | 7.31 / 4.19 (first measured at step 9) | 2.58 / 3.60 | |
| Decode after an 80K prompt (tok/s) | 36.5 (first measured at step 9) | 42–48 (lower when the post-prefill refill of step 19 rides on those steps) | |
| Follow-up turn in an 80K conversation, 1000 new tokens (s) | 3.00 | 1.98–2.01 | −34 % |
| Cold start to ready (s) | 484 | 88–90 | ×5.4 |
| Short request arriving during a long 85K prefill, first token (s) | 14.8 | 1.1–1.4 | |
| Longest stall of a running decode during that prefill (s) | 13.4 | 2.3–2.4 | |
| Release GPU memory ("sleep", first time) | 6.8 s | 0.6 s | |

Quality on the 179-question suite: 174/179 with every optimisation switched off, 177/179 after step 12 and
175/179 after step 20 (McNemar p = 1.0 against step 12 — the flips are questions that also flip between
two runs of the same build). Step 21 was measured against a re-run of the step-20 build, which gave 172/179 (run-to-run
spread; the long-context items gave identical outputs), and reached 175/179.

### Where the time goes (the model of the problem)

DeepSeek-V4.1-Flash is a large mixture-of-experts model: the routed experts alone are ~296 GB in the checkpoint
and the Engram tables another ~203 GB. Neither fits in 96 GB of VRAM, so Eke Hive splits the work:

- Dense weights, attention state and a cache of hot experts live in VRAM.
- All routed experts live in pinned host RAM, split by rows across the two NUMA nodes.
- An expert that is not in the VRAM cache (a "miss") is computed **in place by the CPU** from RAM, or a few of
  them are copied over PCIe and computed on the GPU. Both paths compute the same function.
- During prefill, every expert is needed for every chunk, so experts are streamed over PCIe (~27 GB/s) while
  the GPU computes; bigger chunks amortise the stream.

Three limits shape everything that follows: the GPU for attention and cached experts, **PCIe bandwidth** for
prefill, and **DRAM bandwidth** for CPU experts during decode (one expert record is 17.9 MiB (18.8 MB); the CPU spends
~0.185 ms per record, i.e. ~100 GB/s — most of the ~122 GB/s the two memory nodes measured).

### Steps, in order

Numbers are decode c1 / c4 / c8 tok/s and prefill 15K / 42K / 80K seconds after each step (steps 0–12, `tools/bench_tune.py`);
steps 13–20 give the metric named in the row, step 21 the real-chat benchmark.

| # | Step | What changed | After |
| --- | --- | --- | --- |
| 0 | First correct version | Bit-exact against the reference math; experts computed per token | 29.6 / 55.3 / 71.1 · 16.4 / 37.4 / 69.7 |
| 1 | Opt-in features + tuning | Prefill tiles, early streaming, async prompt checkpoints; stop promoting misses into the cache during prefill; 96 staging buffers | 28.9 / 59.0 / 75.7 · 6.67 / 14.05 / 24.69 |
| 2 | Grouped prefill GEMM, host tiles, batched prefill, prefill DMA share 0.7 | All cached experts of a layer in one or two launches (MoE layers ×2.8–3.0); several prompts prefilled together; 70 % of misses copied to GPU during prefill (42K −24 %) | 29.7 / 59.2 / 76.9 · 5.60 / 7.90 / 14.88 |
| 3 | One expert launch per decode layer, fused decode attention front, cache policy, paced promotions | Decode expert launches ×1.25–1.58, attention front ×1.12–1.94, promotion copies no longer collide with decode (c8 +5 %) | 41.6 / 79.8 / 96.8 |
| 4 | Multi-stage expert kernel (cp.async) | ×1.2–1.3 over step 3 kernels | 43.1 / 81.8 / 96.5 |
| 5 | Host work reordering per decode layer | c4 +6 % | 43.7 / 85.2 / 96.6 |
| 6 | Three prefill host tiles | 98,304 rows per pass with 2.7 GB VRAM headroom kept for vision (100K 19.65 → 17.77 s) | 43.2 / 80.5 / 96.5 · 100K 17.77 |
| 7 | Fused router / shared-expert / projection GEMVs; CPU fp4 GEMV v2 | Layer chain ×1.14–1.50; CPU kernel bit-identical and 6–9 W lower | 47.1 / 91.7 / 104.3 |
| 8 | Router, sparse attention, QKV and HC-mix kernels v3; CPU-first misses in batches | Layer chain ×1.05–1.14 | 48.0 / 91.1–92.6 / 111.0 |
| 9 | Speculative-decoding gate from measured costs; CPU multi-row K tiles; vectorised CPU unpack | MTP drafts only when the measured cost table says they pay | 49.2 / 96.5 / 117.7 |
| 10 | Elastic VRAM cache, deferred slot allocation, short-prefill path, fused kernels v3 | +638 cache slots reclaimed on demand in 3.9 ms; prompts < 1K no longer take the decode path (1K 6.7 → 3.1 s) | 52.2 / 108.3 / 131.6 · 4.93 / 7.18 / 13.99 |
| 11 | Isolation fixes, gate cost split, prefetch scaling, small-prefill threshold 256 | | 54.3 / 108.9 / 134.7 · 5.00 / 7.30 / 13.96 |
| 12 | New MTP verify path, early routing fix, short-layer DMA cap 32, gate v3 | Two-row verify 62.9 → 32.0 ms at 80K, so drafting pays at long context (decode after 80K +12.7 %) | **53.1 / 110.6 / 141.7 · 4.79 / 7.27 / 13.84** |
| 13 | Cold start: parallel O_DIRECT bulk load + prefault overlapped with dense load | Disk reads 1.0 → 7.3 GB/s; 484 → 88–90 s | |
| 14 | Layer-boundary yield during long prefills; coalesce simultaneous arrivals (25 ms) | Short request behind an 85K prefill 14.8 → 1.1–1.4 s; running decode stall 13.4 → 2.3 s | |
| 15 | Pre-pinned host pool for sleep | First sleep 6.8 → 0.6 s, byte-identical restore | |
| 16 | One prefix-reuse chunk instead of two (`HIVE_PREFIX_EXTRA_CHUNKS=0`) | Follow-up turns in long conversations −34 % time to first token, reproduced twice | 80K / 1000-token turn 3.00 → 1.98–2.01 s |
| 17 | Adaptive boundary snapshots (`HIVE_PREFIX_ADAPTIVE`), streamed tool calls, `/flush_cache` | A conversation whose tail is replaced every turn (fresh context before the newest message) found no saved state and prefilled everything again; now the server asks for one boundary chunk only on such turns. Tool-call arguments stream while generated instead of arriving in one piece at the end | 102K-token history with a replaced tail: turns 3+ prefill 17.1 → 0.30 s (102,477 of 102,504 tokens reused), the flagged turn +0.2 s, answers follow the newest context; append-only conversations unchanged (0.19–0.22 s). Tool call: first argument bytes at 2.3 s instead of 6.4 s |
| 18 | Yield admission by rows to prefill | A request waiting behind another prompt's long prefill is admitted at a layer yield when the rows it will actually prefill (ids minus its reusable prefix) fit, not when its whole prompt does — a follow-up turn of a 78K-token conversation has ~540 such rows | Follow-up turn sent 1 s after a 38.6K prompt (4 decoders running): 6.5 → 2.4–3.3 s; the 38.6K prompt's first token 5.6 → 6.7–7.2 s (it serves that turn inside its yields); decoders and the other turns unchanged (4 streams 17.0 tok/s, turns 2.3–3.3 s) |
| 19 | Post-prefill cache warm handed to the decode steps (`HIVE_WARM_DEFER`) | After every prefill the engine refilled the VRAM cache with the top-score experts in one synchronous upload (738–1,065 experts, 0.46–0.69 s each) — every running decoder stalled for it and the new request's first token waited behind it. Now the quota is handed to the following decode steps: each step's promotion runs with the warm's cap (N experts) and threshold until the quota is spent, on the side stream next to the step (the promotion pacing of step 3 kept) | Chat shape — 4 decoders + cached follow-up turns + a fresh 3.9K prompt (bench_turns, off ×3 vs 16/step ×2 vs 32/step ×2): decoder 17.0 → 19.0–19.2 → **21.5–21.6 tok/s**; follow-up turns 3.1–3.3 / 2.3 / 2.3 → 1.9–2.1 / 1.7–1.9 / 1.7 s; fresh 3.9K prompt 2.2 → 1.3–1.5 s; the decoders' longest gap 1.43–1.45 → 1.05–1.07 s (what remains is that turn's own prefill). Answers, long-prompt TTFT (6.7–7.0 s) and errors (0) unchanged. At 32/step the 2048-expert quota completes in 64–85 steps; at 16/step the next prefill resets it first; 64/step changes nothing more (21.5 tok/s, 32–69 steps) |
| 20 | Layer-boundary yields inside small prefills (`HIVE_LAYER_YIELD_SMALL`) | With step 19 in place, the longest stall the running decoders see is a follow-up turn's own short prefill (a few hundred rows, ~1 s, below the prefill threshold, so the step-14 yield never fired inside it); the yield now also fires at layer boundaries of those forwards | Same scenario as step 19, 32/step ×2 vs 32/step + yields ×2: the decoders' longest gap 1.05–1.07 → 0.59–0.60 s (p95 unchanged, 0.05–0.06 s); cost: decoder 21.5–21.6 → 21.2 tok/s, follow-up turns +0.05–0.1 s. Without step 19 it showed no gain — the warm stall dominated |
| 21 | Cache-aware routing (`HIVE_CACHE_PRIOR=0.1`) and expert deferral (`HIVE_DECODE_DEFER`) | Decode only. Each router's selection scores get λ × the layer's running score range for experts already in VRAM, with the top 2 by the original scores always kept and the routing weights left as the model's (idea: Skliar et al., TMLR 2025) — fewer misses reach the CPU. CPU misses ranked 3rd or lower in their row are no longer waited for: they run while the next layer starts and are added to the hidden streams one layer later (idea: KTransformers, SOSP 2025); ~1.5 rows per layer took that path. Both first proved on GLM-5.3 ([below](#glm-53-flash), [glm.md](glm.md#lossy-changes-measured-with-quality-on-top-of-each-other)) | Real-chat benchmark: c1 53.8 → 76.9, c4 81.1 → 124.0, c8 100.2 → 173.0 tok/s; decode after 17–54K prompts +66–74 %; prefill unchanged; quality 172 → 175 / 179 (McNemar p = 0.375; long-context items byte-identical). The first build hung on the first decode: the next layer's job list was rebuilt while the deferred batch still read it — fixed by adding the batch before the list is rebuilt |
| 22 | Decode kernels: expert activations a stage ahead, multi-row head (both bit-identical) | The fused expert kernel (FUSED3) loaded its activation operand only one 4-block step before use, so in launches with few work items (one stream, MTP verify rows) every step waited on an L2 round trip: one expert 53.0 → 37.8 µs, five experts 114.6 → 94.2 µs (`tests/bench_moe_lowm.cu`, L2 flushed); `test_decode_moe` M=1 811 → 912 GB/s. The head kernel read each vocabulary row once per input row (`HIVE_HEAD_ROWS`): 4 rows 1,169 → 911 µs, 8 rows 2,170 → 950 µs (`tests/test_head_rows.cu`) — it serves the verify rows and the MTP draft block | Real-chat benchmark, 7 base runs vs 6, interleaved: c1 83.9 → 86.0 tok/s (+2.5 %), c2 92.4 → 92.9, c4 123.6 → 124.2, c8 171.4 → 173.7; prefill unchanged |
| 23 | Mid-size prompts admitted at layer yields by remaining work (`HIVE_LAYER_YIELD_MID=16384`) | Service log (10-01..10-05): 114 requests of ≥ 4K rows waited > 2 s behind another prefill of ≥ 4K rows (e.g. three 22K-row requests 5.3 s behind a 20K one) — a layer yield admitted only ≤ 1,023-row requests. Now a request of up to 16,384 rows is admitted when it is at most half of the paused forward's remaining rows (its rows × (1 − progress) + its later chunks), at most that forward's rows per forward; its own forward yields once more for decode steps only (`ly::Hooks::max_depth` 2) | 85K prompt + 12K request 3 s later + a decoder (`tools/layer_yield_check.py`, two runs each): request 14.6 → 4.4 s to the first token, the long prompt 13.9 → 18.2 s, mean of the two 14.3 → 11.3 s; decoder's longest stall 1.83 → 2.05 s (5.13 s without the second level) |
| 24 | Server: one tokenization with offsets, and only the changed tail of a conversation (`HIVE_TOKEN_CACHE`, shared with GLM step 28) | prepare step, next turn of a 153K-token conversation: 590 → 25 ms; first request ~590 → 326 ms; ids and boundary hints identical |
| 25 | Shared system blocks for new conversations, only when they repeat (`HIVE_PREFIX_FIRST_TURN=seen`) | With step 16 no first turn was ever cut, so new conversations never shared a system/tools block (`HIVE_PREFIX_ADAPTIVE` follows one conversation). The server now asks for the cut when another conversation already sent the same block: 21.5K-token block + ~0.6K-token question, 3 runs each | 3rd and later new conversations 4.34–4.37 → 0.84–0.92 s; 2nd 4.33–4.35 → 5.13–5.35 s (it saves the snapshot); a block seen once unchanged (4.3–4.7 s) |
| 26 | Generation-suffix checkpoint: the server hints where the next turn continues and the daemon cuts the last few tokens there for free; the tail tracker compares up to that hint | With reasoning on, a DeepSeek prompt ends in `<think>` while the next turn renders the answer as `</think>…`, so the prompt-end checkpoint never matched and follow-up turns re-read most of the conversation. `tools/bench_incr.py --effort low` (35–45K-token conversation, 4 turns per size): 300-token turns 2.98 → 1.43 s (max 7.03 → 1.69 s), 1000-token turns 3.57 → 1.96 s; with reasoning off nothing changes (1.46 / 1.66 s, one chunk). GLM's template keeps the empty reasoning block, so no hint is sent there | |
| 27 | Request priority (`priority` / `service_tier`): a decode step runs only the best priority; the queue admits by priority | Two overlapping streams ran at about half speed each because a batch of two runs without speculation. A 400-token answer sent 3 s after a 1500-token background answer: 8.64 → 5.11 s with the background at priority 1 (its own total unchanged, 25.5 / 25.7 s) | |
| 28 | Server: on a conversation-key miss the token cache takes the kept prompt with the longest common prefix | A conversation under a new key was tokenized whole: 154K tokens 285 → 8 ms, same ids | |
| 29 | Short-prefill DMA band (`HIVE_DMA_BAND_SHORT=1.05`) and per-layer expert-split logging | A service day (715 short chunks) showed the adaptive CPU / DMA share of short prefills sitting at the edge of its ±20 % band: in every size bucket the GPU window (resident compute + DMA) ended 15–25 % after the CPU share, and the GPU side set the layer time (front + MoE = layer time). The two short kinds now use a 5 % band, and on the short streaming kind pre-copied experts count toward the DMA share. `[prefill-prof]` now prints the experts sent to the CPU / DMA per layer group and the pre-copies used / wasted, so the next change can be judged from the log | not measured on its own — rolled out with steps 30–32; expected 3–8 % on short prefills (the CPU side runs at ~100–120 GB/s, near the memory bandwidth) |
| 30 | Prefill CPU share filled up to the GPU's transfer time (`HIVE_GLM_PREFILL_BALANCE`): the CPU took an expert only while it was cheaper there than one copy and then waited (CPU join 0.4 ms of 2.58 s MoE time at 947 tokens) | `cell.sh` with 1 stream and 1K–16K prompts, off / on interleaved twice (not the table's official cell): first token 0.9K 2.99 → 2.76 s, 1.9K 3.90 → 3.17, 3.6K 4.84 → 4.11, 7.5K 5.98 → 5.37, 16K 7.44 → 6.98; experts streamed −20…−30 %; c1 unchanged; `gap_eval` boundary pass counts unchanged |
| 30 | Intra-layer yields (`HIVE_LAYER_YIELD_INTRA`, look-ahead cap `HIVE_LAYER_YIELD_CAP` 200 ms) — decode-only yield points inside a layer: between embedding units, between unit / tile fronts, before the expert pass, between indexer row batches. The paused prefill's staging records are held (decode misses go to the CPU), Work buffers outside the elastic layout are parked | GPU check: a 65,536-row prompt with two decoders, off / on / off: the paused prompt's logits and saved state bit-identical. Live, 85K prompt + one decoder + four short requests (`tools/layer_yield_check.py`), off → on, on: decoder tokens during the long prompt 57 → 106, 132; its longest gap 1.86 → 1.49, 1.16 s (the rest is short admissions at layer boundaries); the long prompt's first token 20.28 → 21.82, 22.21 s (+8–10 %); short requests within noise | |
| 31 | Batched speculation re-measured on the current build (`HIVE_MTP_BATCH=1`, switchable at run time with `{"op":"set","mtp_batch":N}`) | Rejected twice on older builds (c2 +0 %, c4 down). Interleaved off / on twice in one service run at a 300 W cap: total c2 88.2 / 87.9 → 98.7 / 101.0 tok/s, c4 118.1 / 118.2 → 117.7 / 113.9, c8 147.6 / 148.8 → 147.7 / 148.8; first token median c2 0.48–0.52 → 0.25–0.26 s, c4 0.71–0.73 → 0.26–0.27 s | |
| 32 | Server: boundary-hint probe renders reused across turns (`HIVE_HINT_CACHE`, `HIVE_HINT_CACHE_MB`) — each turn rendered the template about 12 times over the whole conversation to find its boundaries; probes whose messages are unchanged (compared by an exact snapshot, not a key) reuse the kept render | CPU, real encoder and tokenizer, 30-turn agent conversations: hints per turn 80K 12.0 → 4.9 ms, 156K 29.1 → 12.2 ms; hints identical to the uncached path on every turn | |

| 33 | The turn after a long re-read resumes (all four families): the daemon keeps the deepest boundary of any long re-read of a conversation with turns (`"history"`), the server flags a conversation re-read from the top, the prompt checkpoint shares the rows of that boundary snapshot, a reset releases the checkpoints the conversation moved away from, Qwen gets its generation-suffix hint one token before the end, and 27B images in several segments load segment by segment | A conversation re-read from the top (its head changed, or the engine lost the state) saved no boundary, and reasoning templates change the tail on the next user message — so the next turn re-read everything again. On Qwen the prompt ends in `<think>\n` and the next turn merges that newline, so even ordinary follow-ups after a long turn re-read it. `tools/reread_check.py` (150 synthetic turns), next turn after a re-read, before → after: GLM (165K) 54.3 / 53.7 → 4.8 / 3.8 s; Flash-Next (192K) 29.1 / 29.4 → 1.0 / 1.0 s; 27B (192K) 80.9 / 80.8 → 6.0 / 5.6 s, and 27B's next turn after a 62K-token turn 15.4 → 1.2 s; DeepSeek (166K) already resumed (0.46 s — its template does not change that tail). The re-read itself +1–4 s (one boundary cut) | |
| 34 | Priority reaches prefill: a layer yield admits a queued request whose priority beats every request being prefilled (up to the rows the runtime lends, without the step-23 ratio test) and keeps stepping it until it finishes; the first-turn cut of step 25 goes to the deepest boundary another conversation already sent | Decode was held by priority (step 27) but a background prefill was not: a conversation admitted into it by step 23 got ≤ 4 decode steps per 150 ms yield. Probe (60K-token background at priority 1, a 6K-token request at −1 sent 3 s / 9 s later, two runs each; alone: TTFT 2.4 s, 54–58 tok/s): at 3 s TTFT 3.2–3.5 → 2.7–3.0 s, decode 13–16 → 42–45 tok/s, total 14.2–15.9 → 5.7–6.8 s; at 9 s decode 34–39 → 47–50 tok/s; the background's own first token unchanged (16.9–18.9 → 16.6–17.9 s). Shared block: a chat client whose rooms send a ~4.5K-token system/tools block shared by every room and a ~15–20K-token per-room block after it: the one extra cut went to the per-room boundary, so every new room cached 0. Three new rooms of that shape (4.2K shared, 18.5K total): 3rd room 0 → 4,234 cached, 4.25 → 3.57 s | 2026-10-18 · DeepSeek 72 GB · 300 W |
| 35 | Interval snapshots in long prefills (`HIVE_PREFIX_INTERVAL`, 32,768 tokens) and boundaries after a leading per-person block followed by per-room notices — a long re-read kept snapshots only near its end, so a later change deep in the history re-read the whole conversation; a client that put a room notice between its per-person block and the conversation shared only the system/tools block between rooms | DeepSeek service, 2026-10-19: 199,508-token conversation, a message at ~164K changed: 0 → 98,304 tokens reused, 43.5 → 23.3 s. Three rooms of one person: second and third 19,806 of 19,813 (chat) and 22,757 of 22,764 (assistant) tokens reused, 6.0 → 0.4–0.5 s |
| 36 | The prefill indexer reads visible counts from device memory (`HIVE_IDX_VIS_DEV`, a small kernel copies the mapped table once per stage), up to 256 rows per launch at long context (`HIVE_IDX_MSUB_MAX`), decode share 0.3 beside a long prefill | Scores read the mapped table in every block, a PCIe round trip each: one process, real buffers, T = 252,505, 32 rows: 1.69 → 0.27 ms per launch with only that table moved. New-token prefill, interleaved before / after ×2 each, then the final build: 48K new tokens at 0 / 256K / 512K context 8.09 → 6.64 s, 11.56 → 7.48 s, 16.55 → 8.41 s; 16K new 3.71 → 3.27 s, 4.95 → 3.78 s, 6.57 → 4.04 s; 4K 1.84 → 1.53 s, 2.53 → 1.68 s, 2.69 → 1.73 s; 1K within noise. Bit-identical logits and session images (`test_layer_yield_intra` at a 1M context, also with intra yields); scores and top-k byte-identical for every row count (`test_idx_tc`). A decoder beside an 85K prefill: 9.8–14.9 → 8.5–17.4 tok/s (mean 12.0 → 13.2), max gap 0.88–1.10 → 0.83–0.91 s, prefill 21.3–21.9 → 18.5–19.8 s. Official cell, 3 passes each: c1 84.5 / 84.5, c4 123.0 / 121.9, c8 172.5 / 173.0, c16 172.0 / 171.1 (all inside the earlier spread; decode kernels unchanged) |
| 37 | SM120 native MXFP8 tensor-core decode GEMV (`HIVE_DECODE_MXTC`, default on) + lossless decode/verify fusions (`dec_attn3` fused `quant_out`, `markov_add_bias_argmax`, `act_quant_fp8_vec4`, zero-copy verify sampling, CPU pool `_mm_pause()`) | Warp-persistent 4-stage `cp.async` + swizzled SMEM (16.5 / 33 KB constant, 0 spills) issuing `QMMA.SF.16832` (`m16n8k32`) for `M <= 16` (`q_b`+RoPE and `E.wkv` for `M >= 1`; `wo_b`, shared experts, `M0.main_proj` for `M >= 2`). Microbench (600 W, `test_decode_mxtc`) at `M = 8`: `q_b` 51.2 → 14.4 µs (3.56×), `E.wkv` 49.2 → 16.4 µs (2.99×), shared 62.6 → 24.7 µs (2.54×), `wo_b` 50.2 → 20.5 µs (2.45×; `M = 16` 651.9 → 22.6 µs, 28.85×), `M0.main_proj` 56.5 → 30.8 µs (1.84×), `markov` 34.3 → 20.5 µs (1.68×, bit-identical). `bench_chat.py` (600 W, previous → this build): greedy c1 80.3 → 83.1 (+3.5 %), c2 99.2 → 102.8 (+3.6 %), c4 117.0 → 117.3 (per-stream 31.4 → 32.5, +3.5 %), c8 161.9 → 167.0 (+3.2 %, per-stream +5.1 %, TTFT 0.56 → 0.44 s), c16 161.8 → 170.6 (+5.4 %); thinking (`effort=low, T=1.0`) c1 78.9 → 79.9 (+1.3 %), c4 109.7 → 111.3 (+1.5 %), c8 149.1 → 149.1. `[profile M=8]`: `segA.comp` 12.64 → 10.34 ms (−18.2 %), `segA.index` 3.69 → 3.13 ms, `segA.engram` 1.23 → 1.02 ms. Quality: `quality_eval.py` 141/143 (98.6 %: `qa` 79/80, `code` 20/20, `tool` 22/22, `ruler` 4K–32K 20/21); `MXTC=0` bit-identical (`test_decode_attn` 90/90, `test_verify_decode` 893/893) | 2026-11-28 · DeepSeek 96 GB · 600 W |
### Rejected (measured, not adopted)

| Idea | Result |
| --- | --- |
| Fetching full logit rows only when the sampler reads them (`HIVE_LOGITS_LAZY`, branch `logits-lazy-20261111`, not merged) | DeepSeek copies rows × 517 KB of logits to pageable host memory after every decode and verify forward, and the daemon copies each row once more. At temperature 1.0 · top_p 1.0 the sampler read none of them: 0 of 25,108 sampled rows needed the full row (c1/c4/c8 thinking-axis chat, 0 decision mismatches; tokens identical off vs on in 702 CPU-harness requests). Yet the same build with the switch on / off, interleaved twice at 450 W: c1 80.6, 83.0 / 81.0, 81.2 · c4 116.8, 117.4 / 117.3, 117.3 · c8 153.9, 156.0 / 158.8, 155.0 tok/s (means +0.9 %, −0.2 %, −1.2 %). The copy is not what the step waits for; the plain batched path adds a copied generator and a candidate pass per row. No gain — 2026-11-11 |
| Prefetching predicted CPU experts during attention (`HIVE_DECODE_PREGATE`) | c4 −24 %, c8 −29 %. Precision 0.20 / recall 0.69 in real decode: wrong prefetches steal the same DRAM bandwidth the CPU experts need. A score threshold reduced the loss (−6 to −13 %) but "off" stayed fastest |
| Next-layer expert prediction for pre-copies (the measurement switch `HIVE_DECODE_PREDICT_EVAL` stays) | The prediction is good — layer l+1's router on layer l's FFN input names 72.5 % of the real top-6 and its first non-resident candidate is routed 63.1 % of the time (`HIVE_DECODE_PREDICT_EVAL`) — but copying it ahead loses: waiting for it each layer c1 −27 %, c4 −21 %; computing it in the front graph and copying only on an idle link c1 −10 % (the link was busy for nearly every candidate); retrying after the front, 18K copies of which 25 % arrived in time, c1 −15 %. A record takes ~0.67 ms on PCIe 4.0 and a decode layer ~0.45 ms, and demand DMA and promotions already fill the link. The same idea gave GLM-5.3 +2 % (its layers are CPU-bound and longer) |
| Skipping low-weight CPU misses (`HIVE_DECODE_SKIP_MISS=0.1`, on top of step 21) | Lossy (rank ≥ 3 misses below 10 % of the row's weight are dropped; ~0.08 rows per layer). Real-chat c1 +8 %, c2–c32 within ±1 %, decode after 17–54K prompts 4–12 % lower; quality 176 / 179 (p = 1 against step 21). No gain worth a lossy change — the same verdict as on GLM (`HIVE_GLM_SKIP_MISS`, +0 / +2 %) |
| Batched speculative decoding across sequences (`HIVE_MTP_BATCH`) — on older builds | Lossless (byte-identical replicated-state test) but c2 +0 %, c4 up to −8 % on those builds; re-measured on the current build and adopted as step 31 (c2 +13 %) |
| Higher DMA share during decode (`HIVE_DMA_FRAC` 0.9) | Decode −28 to −41 % |
| Promoting misses into the cache during prefill | c4 −14 % (kept off) |
| GEMV v2 / router / PDL variants (decode) | Bit-identical but 0.5–0.97× (register preloads lowered occupancy) |
| Blocking per-layer synchronisation | −7 W but c4 −6 % |
| Whole decode step as one CUDA graph | Engine thread CPU ~0 and −11 to −17 W, but c1 −9 % |
| Adaptive prefill/decode work split models | Prefill +13–37 % slower / c4 −3 %, c8 −5 % |
| Sinkhorn fusion | Kernel ×5.5 but hidden behind another stream; fused version c4 −5 % |
| Request scheduling policies (window / SJF / fair) | Short request TTFT during a 30K prefill 3.6 → 6.3 s |
| Larger VRAM reservation (1.8 GB) | Image requests ran out of VRAM |
| Capped post-prefill warm while others decode (`HIVE_WARM_BUSY_CAP=1`) | Decoders' longest gap 1.44 → 1.04 s, but the cache went stale: 17.0 → 10.3 tok/s per decoder (the warm is the general refill after a prefill, not only the new request's experts) — replaced by step 19 |
| Tuning sweeps | CPU threads 8/12/24, MTP draft depth 2/3, 4 host tiles, promote 4/16, larger cache: no gain or loss |
| Lower promotion threshold of the `seq` cache policy (`HIVE_CACHE_POLICY=seq:min=0.0125` / `0.008`, on top of step 22) | Replay of two service traces predicted 4–13 % fewer decode miss jobs, but promotions per step went from 2–4 to 6–7 and the copies compete with demand DMA: real-chat c1 86.4 → 84.2 / 82.9 tok/s, c8 172.8 → 174.6 / 174.0 (two runs each) — kept at 0.025 |
| Commit paced promotions one step head later (opt-in `HIVE_PROMO_COMMIT_LAG=1`, prototype) | Host timestamps showed the verify head waiting 0.44 ms per cycle for promotion copies issued during the MTP draft (up to ~6 ms of copies against a 3.6 ms draft). Delaying the deterministic commit by one head: real-chat c1 85.1 → 85.9, c2 92.7 → 92.7, c4 124.9 → 123.4, c8 172.8 → 173.5 tok/s, decode after 54K tokens 91.1 → 86.6 (two interleaved runs each; c4 and long-context decode lower in both runs) — not adopted, code not kept |
| Sampled drafts at temperature > 0 (`HIVE_MTP_SAMPLE_DRAFTS`, 2026-11-04 — lossless: the draft drawn from the draft head's distribution, accepted with probability min(1, p/q), the correction from norm(max(0, p − q)); `hive/spec_sample.h`, CPU test (6)) | Motivation: production thinking requests (T 1) accepted 73 % of their greedy drafts against 82 % for chat. Thinking-axis cell (effort low, T 1.0, one daemon, off/on interleaved twice through `{"op":"set","sample_drafts"}`): the acceptance rose only 66.4 / 65.1 → 69.4 / 68.5 % (tokens per step 2.39 / 2.33 → 2.48 / 2.44) — the draft head is less peaked than the target, so Σ min(p, q) is about p(argmax q) — while the five row-by-row host round trips of the draft chain (candidates → draw → the token back for the next row's Markov bias) cost 3.3 → 4.3 ms per step (p50): c1 80.1 / 78.0 → 77.1 / 76.0 tok/s, c4 115.1 / 113.9 → 114.9 / 114.1, c8 155.2 / 151.6 → 154.0 / 150.5, c16 152.8 / 150.5 → 147.9 / 153.9, decode after 8K / 32K / 64K within the run-to-run spread. A device-side draw would remove the round trips, but the ceiling of the mechanism here is the +3 % tokens per step — kept off as a measurement switch |
| Larger per-step promotion budget after step 19 (`--promote 16/32`) | Cache replay of a real trace predicted +0.9 / +1.5 points decode hit rate, but on the service (interleaved ×2 each) the four-stream chat scenario gave 21.7–21.9 (8) vs 20.5–21.4 (16) vs 20.9–21.3 (32) tok/s and c1/c4/c8 stayed within noise — the extra promotion copies cost what the hits save; kept at 8 |
| DeepSeek prefill transport and SM120 decode micro-optimisations (`HIVE_PREFILL_BATCH_COPY`, `HIVE_PREFILL_PACK_SCALES`, `HIVE_DECODE_FUSED3_PACKED_SCALES`, `HIVE_DECODE_SPARSE3_FP4_PAIR`, 2026-12-02, 450 W · SM 1,800–2,400 MHz, official 1017 checkpoint) | All four verified lossless on GPU unit checks (`SPARSE3_FP4_PAIR` −5.64 to −14.21 % across 24 cells, 48/48 buffers byte-identical; `FUSED3_PACKED_SCALES` +0.42–2.82 % on 4-stage host path, 72/72 cases identical; `PACK_SCALES` 46,080/46,080 backbone scales SHA-256 identical, H2D −4.96 %, GPU stream −5.37 to −5.48 %, +2.47 GiB pinned host RAM). On the service: `BATCH_COPY` slowed cold TTFT (+1.97 % median) and c8 (128.6 → 105.0 tok/s); combining `PACK_SCALES` + `FUSED3_PACKED_SCALES` + `SPARSE3_FP4_PAIR` slowed 28-prompt cold TTFT (+1.07 % median) and left warm c1/c4/c8 within noise (60.5/98.7/143.7 vs 62.0/99.4/145.4 tok/s). `PACK_SCALES` alone cut 28-prompt cold TTFT by 1.64 % median (1K/4K −4.28 / −3.43 %, 16K/32K +2.08 / +0.76 %) and scored 164/165 base · 35/36 alt-seed, but in the 66-case paired vision click/read check on the same release binary and cache snapshot scored 34 → 31 (control 8 vs pack 5 discordant, McNemar p = 0.58; wall time 359.46 → 348.07 s, −3.17 %). With 95.14 % of production input tokens prefix-cached, the small short-cold gain does not justify +2.47 GiB pinned RAM and the lower click scores — all four kept off |
| Pinning historical top experts in VRAM instead of dynamic `seq` replacement (2026-12-02 trace replay, 8.05 B routed events across three service windows) | Cross-period static top-4,061 covered 66.18 % (11/21–26 → 11/30–12/1) and 79.08 % (11/30–12/1 → 12/2) of decode routing vs 92.50 % live hit rate. Across 42 causal replays protecting 0 / 128 / 512 / 1,000 / 2,000 / 3,000 / 4,061 slots from eviction, 0-pinned dynamic `seq` won every window (93.33–93.57 % vs 93.30–93.54 % at 128 and 64.78–66.60 % at 4,061) — kept dynamic `seq` |

### The Engram tables on SSD

`HIVE_ENGRAM_SSD=1` keeps the ~195 GB Engram value tables on the NVMe and reads only the rows a token needs
(row addresses depend only on token ids, so they are prefetched ahead of use). Same machine, same build:

| | RAM mode | SSD mode |
| --- | --- | --- |
| Cold start | 88–90 s | 58.7–58.8 s (−34 %) |
| Daemon resident memory | 478 GB | 295 GB (−183 GB) |
| Decode c1 / c4 / c8 | baseline | −2.6 % / −1.3 % / −5.6 % |
| Prefill 15K / 80K | baseline | +6 % / +2.4 % |
| Output | | byte-identical Engram lookups (digest of every lookup matched) |

The disk sustained 1.12 M random-read IOPS at queue depth 128; a token needs 48 rows.

### Open problem

Measured on the steps 1–20 build (step 21 then took part of this away): at one stream the GPU waits 2.9 ms of a 19 ms step for CPU experts, and the CPU side is bound by DRAM reads,
not compute. Reading earlier does not help (see the rejected prefetch); the next gains have to come from reading
**less** — which step 21's cache-aware routing started: a higher VRAM cache hit rate (replay of real expert traces of the step-20 build: 85.9 % with the cache policy of
that build, 92.5 % with perfect knowledge of the future — before step 21's cache-aware routing), a better CPU/DMA split per layer, and fewer bytes per CPU expert.

On the GPU side the resident-expert kernel itself has headroom: `bench_gemv` (GPU idle) reads one MXFP4 expert
matrix at about 1.0 TB/s for M=1 even though the 5.9 MB matrix sits in L2, while the grouped six-expert path reaches 1.8–2.4 TB/s
and the VRAM peak is 1.79 TB/s — the single-expert GEMV is latency-bound, not bandwidth-bound.

### Where the time goes now (2026-10-31, current build, 96 GB)

A lossless-only review of the current build, from two days of production request logs (5,349 requests), an nsys capture of
real-chat decode (`--cuda-graph-trace=node`, 3 s windows at c1 and c8) and the cache replay tool. Nothing in it was adopted; it
records where the remaining time sits so the next attempt does not repeat these measurements.

- **Decode, c1.** Kernel shares (capture with `--cuda-graph-trace=node`, time no other kernel overlaps): routed experts
  (`moe_decode_fused3`) 25.7 %, the dense decode GEMVs (`a2_gemv`: q_b, wo_b, shared expert) 21.5 %, the vocabulary head 8.0 %,
  attention 7.6 %, the FP8 `wo_a` GEMV 5.6 %. Against the bytes they read, the expert kernel runs at about the VRAM peak, the dense
  GEMVs at ~79 % of it and the head (1.32 GB, bf16) at ~87 %. Sinkhorn overlaps other streams completely.
  Idle time is measured on a second capture **without** node tracing (graphs as one range), because node tracing inflates
  `cudaGraphLaunch` about 8× (one Flash-Next graph: 1,756 vs 216 µs) and with it every gap in front of a graph: the GPU is idle
  13.5–15.3 % of the wall time (two 3.1 s windows; 20.5 % under node tracing). Of the wall: waiting for CPU experts at a layer end 4.7 %
  (DRAM-bound, below), the next layer's front graph launched only after that wait 2.4 % (4–23 µs per gap), host work before the ring
  restore of a rejected draft 1.3 % (~1 ms, ~13 times per second), demand expert copies 1.1 %, step boundaries (draft ↔ verify) ~1 %,
  the host before `act_quant_fp8` 0.8 %.
- **CPU experts.** One CPU expert job (one row, 18.8 MB) takes 0.143 ms on average over 351 M jobs — about 132 GB/s, the DRAM
  bandwidth of both NUMA nodes together; each job is already split across the two nodes' half records. A verify step's GPU part
  grows from ~18 ms (2 rows) to ~26 ms (6 rows), and every further CPU job adds ~0.13 ms.
- **Short prefills (≤ 2K new tokens).** The GPU expert path (resident experts plus copies at ~20 GB/s over PCIe) and the CPU path
  run side by side and both take about the same time per layer; the attention/front part is ~1.8 ms of 20 layers — overlapping it
  would gain almost nothing.
- **GPU power limit.** The official real-chat cell at 450 W vs 600 W: c1 84.4 vs 85.0, c4 122.9 vs 123.6, c8 172.5 vs 173.1,
  c16 170.7 vs 172.4 tok/s; first token after 8K / 32K / 64K tokens 3.78 / 6.55 / 11.80 vs 3.80 / 6.52 / 11.67 s — within the
  noise floor. DeepSeek is bound by memory, PCIe and DRAM, not by the GPU clock.

| Idea (lossless) | Result |
| --- | --- |
| Snapshots between the interval points of a long re-read (cut a 90K-token chunk into 32K pieces) | A chunk costs a fixed ~2 s (chunk time vs rows over a service day: 3K rows 2.4 s, 22K 5.6 s, 93K 17.1 s → ~0.16 ms per row + ~2 s). A conversation compacted later re-reads from the last snapshot (one case: 85K tokens, 67 s), but the extra cuts would cost ~2 s on every long re-read; over two service days the two roughly cancel |
| Reduced-vocabulary head for the draft only (the verify head stays full, so the output is unchanged) | The draft head is ~0.84 ms of a ~38 ms step; a 64K-token copy of the head needs another 0.65 GB of VRAM, which the expert cache would lose (~35 slots) |
| Fewer concurrent sequences (session pool 8 → 6, +98 cache slots) | Cache replay of a service trace: decode miss jobs per step 59.3 → 57.1 (−3.7 %), about +0.6 % decode; lending the whole idle pool (+300 slots) would give 53.0 (−10.7 %, about +1.9 %) |
| Launching the next layer's front graph before the CPU-expert wait (reordering the decode layer loop) | Not built: the clean capture puts all graph-launch gaps at 2.4 % of the c1 wall, the expected gain at 1–2 % — inside the c1 noise floor (±1 %) of the official cell — for a reordering of the decode critical path |

## GLM-5.3-Flash

GLM-5.3-Flash came second and reuses the DeepSeek machinery that is not model-specific (the expert cache and its promotion,
the CPU expert pool, the daemon's scheduler, sessions, prefix sharing, the speculative-decoding gate, sleep and wake). Its own
parts are new: NVFP4 expert records, the KDA linear-attention and DSA layers, the NextN draft layer and the vision encoder. The
full record, with every A/B, is in [glm.md](glm.md#performance); this section is the summary.

### Result

Real-chat benchmark (`tools/bench_chat.py`, shipped `config/glm.env`; [benchmarks.md](benchmarks.md#real-chat-benchmark-headline)):
decode 70.8 / 87.8 / 103.9 / 130.6 / 130.3 / 130.9 tok/s with 1 / 2 / 4 / 8 / 16 / 32 streams (two runs, 2026-10-07; 2026-10-05 before
steps 25–28: 70.3 / 85.2 / 97.9 / 129.1 / 128.3 / 129.6; before steps 17–21
65.2 / 66.6 / 89.3 / 88.8 / 91.6 / 93.3), time to first token 7.4 / 11.7 / 14.0 s for 17K / 42K / 54K-token prompts (26.4 / 53.7 / 66.3 s for
100K / 200K / 250K, 2026-10-05), quality 158 / 163 (steps 17–28 do not change outputs).
2026-10-09 (a newer build, the shipped OpenAssistant / NSMC draft list, one run each): 68.1 / 86.5 / 103.5 / 129.0 / 127.4 / 128.9 tok/s at 600 W and 69.4 / 85.6 / 102.5 / 129.3 / 129.8 / 130.5 tok/s with the GPU capped at 300 W; first token for 16.9K / 42K / 55K-token prompts 7.21 / 11.31 / 13.74 s (300 W: 8.17 / 15.25 / 18.90 s).

### Where the time goes

- The routed experts are 12,096 records of 13.5 MiB (159.5 GiB in pinned RAM); about 4,690 of them (38.8 %) fit in the VRAM
  cache next to everything else.
- A missed expert costs 0.507 ms over PCIe 4.0, so in decode misses are computed by the CPU from RAM; the CPU phase reads at
  77–91 GB/s, against 118 GB/s for the same kernel in a node-local stream benchmark and a measured 128 GB/s read ceiling.
- Before cache-aware routing about half of a single-stream step was that CPU phase (a 3-row verify: 26.2 ms of 47.8 ms in the
  routed experts, 23.2 ms of it CPU); the rest is GPU work outside the experts — 34 KDA layers (~10 ms), DSA, the
  hyper-connection mixing, the shared expert, router and head ([glm.md](glm.md#where-a-c1-step-goes-hived-hive_glm_prof2-real-chat)).
- Prefill is bound by PCIe: every expert a prompt uses and the cache does not hold has to cross it. Measured 2026-10-14 (96 GB,
  `HIVE_PROFILE=1`): from 1K to 4K tokens nearly every expert of every layer is used, and 91–93 % of the time to the first token
  is the MoE phase streaming 52–93 GB of experts at 20–22 GB/s (attention and the rest 0.2–0.4 s).

### Steps, in order

The first steps were measured on the engine alone (`glm_check`: greedy decoding, 600 tokens, one request), the later ones through
the daemon with interleaved A/B runs of 12 chat requests per configuration; the two scales are not comparable with each other or
with the headline benchmark.

| # | Step | Measured |
| --- | --- | --- |
| 1 | First end-to-end run (CPU shared with another job) | engine only 14.6 tok/s |
| 2 | Tensor-core MoE decode kernel (1.45 TB/s) on a quiet machine | 21.6 |
| 3 | Spin-waiting CPU expert pool | 24.3 |
| 4 | NUMA half records (node-pinned workers read local memory only) | 25.8 |
| 5 | 24 CPU threads | 27.7 |
| 6 | Fused decode kernels, no host → GPU copies on the critical path | 33.5 |
| 7 | Next-layer expert prefetch, one expert per layer (`HIVE_GLM_PREFETCH=1`; 0 / 1 / 2 → 33.5 / 34.1 / 30.7) | 34.1 |
| 8 | Speculative decoding with the NextN layer, k = 3 (77–83 % of drafts accepted) | 50–53 |
| 9 | Prefill: 16K blocks, copies overlapped with compute, CPU share for experts used by ≤ 24 rows, layer-major over up to 64K rows in borrowed cache slots | 15K / 42K prompt 22.7 / 61.4 → 6.9 / 11.0 s |
| 10 | 32 CPU threads instead of 24 | daemon, c1 45.6 → 47.0 tok/s; CPU phase 79 → 86 GB/s |
| 11 | CPU-expert scratch reused instead of allocated per layer | CPU phase per 3-row verify 21–22 → 19–20 ms |
| 12 | KDA verify rows in one launch (`HIVE_GLM_KDA_ROWS`, bit-identical) | 3-row verify 44.0 / 44.5 → 43.1 / 43.4 ms |
| 13 | Cache-aware routing (`HIVE_CACHE_PRIOR=0.1`) | daemon, c1 47.8 → 61.3 tok/s, cache hits 86.7 → 96.3 %; quality 158 vs 160 / 158 for two runs without it |
| 14 | Expert deferral (`HIVE_GLM_DEFER`) | daemon, c1 60.6 → 63.6 tok/s; quality 157 / 157 |
| 15 | Prefix sharing across conversations (boundary snapshots including the KDA state) | same 8.6K system prompt in a new conversation: 5.8 → 0.52 s to the first token |
| 16 | 262,144-token context with KV memory that follows use (`GrowBuf`, CUDA VMM) | session pool 4 × 1,370 → 4 × 458 MiB, expert cache 4,420 → 4,693 slots; prompts up to 250K; quality 157 → 158 / 163 |
| 17 | Layer yields inside a prefill (`HIVE_LAYER_YIELD`, as on DeepSeek; nothing parked — inner forwards use rows the paused prefill does not hold) | 60K prompt + 64-row requests + a decoder: first short requests 14.0 / 12.5 → 0.65 / 0.59 s, decoder's longest stall 14.4 → 1.6 s, the long prompt 14.5 → 16.5 s |
| 18 | 8 sequences per step (`HIVE_MAX_BATCH=8`) and batched MTP verify (`HIVE_MTP_BATCH`) | real-chat, 4 base runs vs 2: c8 93.2 → 125.7 tok/s, c8 first token 23 → 0.6–0.9 s; c2 66.6 → 79.5; c1 / c4 inside the base spread |
| 19 | CPU-expert chunks sized to the workers (`HIVE_GLM_CPU_ADAPT`, bit-identical) | gate/up workers busy 58 → 80 %, CPU phase 70 → 81 GB/s; real-chat unchanged |
| 20 | Logits into a pinned buffer, hived's verify row vector reused | no pageable copy into fresh memory per verify step; real-chat unchanged |
| 21 | Promotion victims sorted once per step (same choices) — `after_step` scanned every slot for each used expert and held the GPU idle 1.88 ms per verify step (host timestamps, CUPTI timeline) | real-chat, interleaved ×2: c1 67.3 → 70.4, c2 78.6 → 86.8, c4 88.1 → 96.6, c8 126.0 → 129.9 tok/s |
| 22 | Early routing on the fast decode path (`HIVE_GLM_EARLY_ROUTE`) — the DeepSeek post-and-gate (`er_route_post`, `er::Gate`) after the router; the host classifies and launches experts while the shared expert runs | outputs identical; real-chat, interleaved ×2: c4 95.3 → 99.4 tok/s, c1 / c2 / c8 +0.4 / −1.7 / −0.1 % |
| 23 | Session snapshots copy only the rows added since the previous one (`HIVE_CKPT_DELTA`) and the prompt checkpoint is taken after the first token is sent (`HIVE_DEFER_CKPT`); shared prefixes checked against the device rows (`HIVE_CKPT_VERIFY=16`) | service log, before / after: time between the end of the prefill and the first token, mean 746 ms (1,097 ms at 64K+) → 0; every prefix check ok |
| 24 | Prefill CPU / streaming split from measured costs (`HIVE_GLM_PREFILL_ADAPT`) — a streamed record took 0.65–0.85 ms instead of the assumed 0.507 ms and the CPU finished its share early | service log, before / after, same size ranges: 65–256-row prefill 1,115 → 862 ms (records streamed 1,241 → 766), 257–1,024 rows 2.99 → 2.85 ms/row, 1K–4K 1.49 → 1.47 ms/row; the CPU (fp32) and GPU (bf16) results of an expert can differ by rounding |
| 25 | MTP draft head over the 65,536 tokens most frequent in public chat answers (`HIVE_GLM_DRAFT_VOCAB`) — the three drafts of a step read the whole bf16 `lm_head` (154,880 × 4,096) three times; the head now reads only the listed rows, in place | outputs unchanged (the verify step uses the full head); real-chat, interleaved ×2: c1 69.4 → 71.4, c4 98.1 → 104.6 tok/s, c2 / c8 unchanged (A/A spread 0.3–2.1 %). Measured with a list built from ShareGPT answers; the shipped list (OpenAssistant oasst2 + NSMC, [glm.md](glm.md)) covers ~1 point fewer chat tokens; measured with it on 2026-10-09 (a newer build, one run each at 600 / 300 W): c1 68.1 / 69.4 tok/s against 70.8 with the earlier list (2–4 % lower), c4 103.5 / 102.5 against 103.9, c8 129.0 / 129.3 against 130.6 |
| 26 | Mid-size requests admitted at layer yields (`HIVE_LAYER_YIELD_MID=16384`, as DeepSeek step 23) | 96K-token prefill, 2K request 8 s in: its first token 18.9 / 18.6 → 2.9 / 2.9 s; the long prompt 22.7 → 31.0 s (it served a 2K and a 12K request meanwhile) |
| 27 | RAM budget for evicted conversations 96 GB (`HIVE_HOST_SESSION_MB=98304`; a 145K-token conversation keeps ~3 GB, 32 GB held about ten) | twelve 145K conversations, then the first one again: 37.0 s → 1.6 s to the first token |
| 28 | Server: one tokenization with offsets, and only the changed tail of a conversation (`HIVE_TOKEN_CACHE`, both models) — the server tokenized each 159K-token prompt twice (ids, then boundary hints) | prepare step, next turn of a 159K conversation: 554 → 27 ms (GLM), 590 → 25 ms (DeepSeek); first request 562 → 314 ms; ids and boundary hints identical |
| 29 | No speculative boundary cut (`HIVE_PREFIX_EXTRA_CHUNKS=0`, as DeepSeek step 16) + `HIVE_PREFIX_FIRST_TURN=seen` (DeepSeek step 25) | `config/glm.env` had kept the default 1: every first turn was cut at the end of its system block, one more chunk that streams all non-resident experts again. Service traffic 2026-10-07 (279 requests): 61 cuts, 8 snapshots later resumed for 2,000+ tokens. 22K-token prompts, 3 runs each | new system block 8.8–9.2 → 7.8–8.4 s (7.3–8.1 with the cut removed alone); follow-up turn 1.2–1.6 s either way; 3rd and later conversations sharing a 21.5K block 1.6–2.1 s (1.7–1.8 before; 7.2–7.7 with the cut removed alone); 2nd 9.0–9.3 s |

Steps 13 and 14 were then carried over to DeepSeek as its step 21.

### Rejected (measured, not adopted)

| Idea | Result |
| --- | --- |
| Cache-aware routing λ 0.2 | 63.5 tok/s (hits 97.9 %), but a long-context item flipped (157) — kept at 0.1 |
| Skipping low-weight CPU misses (`HIVE_GLM_SKIP_MISS` 0.05 / 0.1) | +0 / +2 % (noise), lossy — kept off |
| CPU workers spinning 1,000 / 300 µs instead of 3,000 after a batch (`HIVE_GLM_SPIN_US`) | c1 69.0 / 67.7 vs 68.3 tok/s — no effect |
| MTP depth 4 / 5 | 46.7 / 45.8 vs 48.1 tok/s at 3 |
| More than one expert copied ahead per layer | 2 → 30.7 tok/s; for verify steps 44.5 / 42.0 / 36.3 vs 53.1 tok/s — the copies compete for DRAM bandwidth |
| W4A8 CPU kernel | 49.4 → 44.8 GB/s on one node, lower accuracy |
| Layer-major buffers reserved permanently | 3.6 GiB less cache, c1 −6 % |
| Pinning CPU workers to physical cores | 45.2 / 45.3 vs 46.3 / 45.1 tok/s unpinned |
| 48 CPU expert threads instead of 32 (SMT, chunking bit-identical) | c1 71.1 vs 71.5, c2 85.6 vs 89.2, c4 101.8 vs 103.3, c8 128.9 vs 128.3 tok/s (×2) — the CPU phase is DRAM-bandwidth bound |
| Shorter layer-yield period (250 ms) or 8 decode steps per yield instead of 4, for decoders running during a long prefill | 57K-token prefill with a running decoder: decoder chunks/s 4.65 / 4.65 / 4.72 (500 ms) vs 4.56 / 4.88 (250 ms) vs 4.09 / 5.59 (8 steps); the longest gap stays ~1.0 s in every run — set by the time between yield points, not by these switches |
| Boundary snapshot on the first turn (`HIVE_PREFIX_FIRST_TURN`) | six new conversations sharing a 4.4K-token system block: 3.85 s to the first token from the second one either way — the system-block snapshot is already saved by the first conversation — measured with the default `HIVE_PREFIX_EXTRA_CHUNKS=1`, which already cut every first turn; superseded by step 29 |
| Equal row ranges per CPU worker (`HIVE_GLM_CPU_BALANCE`) | 18.65 / 19.98 vs 19.44 / 19.73 ms per 3-row verify |
| Prefill: resident experts' compute spread between the streamed ones, or 32 staging slots instead of 8 (2026-10-14) | 1K–16K first token within ±3 % of off — the staging ring was not what kept PCIe idle |
| Prefill: the next MoE layer's likely experts copied ahead during the current layer (48 / 96 slots, also gated by expected rows) | 7.5K / 16K first token −7…−10 %, but 1K +12 % (the copies took experts the CPU would have computed) and no gain at 2–4K |

### Open problem

With cache-aware routing the CPU share of a decode step is under a quarter; what remains is mostly GPU work outside the
experts, led by the 34 KDA layers whose projections are BF16 (5.2 ms of a 34 ms 4-row verify, at the HBM limit for those
weights), and the hyper-connection mixing. A CUPTI timeline of one stream still shows the GPU idle about a quarter of the time:
waits for CPU experts and for deferred experts (routing is posted early since step 22). Prefill stays bound by PCIe 4.0: at the
measured 20–22 GB/s even a fully overlapped transfer leaves 1K / 4K prompts at about 2.1 / 3.9 s; fewer bytes over the link (a
larger CPU share, step 30) is what moves it.
