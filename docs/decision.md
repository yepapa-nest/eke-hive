# Karpo Decision 31B NVFP4 (System One Decision Engine)

Eke Hive includes a native C++/CUDA engine (`libhive_decision.so`) and FastAPI server (`server/decision/decision_server.py`) for multimodal **System One** typed-decision models following the `karpo-blocks-v1` protocol (`POST /v1/systemone`), tested on [`MachinePulseAI/karpo-decision-31B-NVFP4`](https://huggingface.co/MachinePulseAI/karpo-decision-31B-NVFP4).

Unlike generative LLMs, a decision model evaluates a shared multimodal context (`state` — text, JSON, documents, or screenshots) together with any number of typed questions (`choice`, `noul`, `score`) in a **single forward pass** and reads calibrated option probabilities directly from a 255-way FP32 linear head with zero output tokens.

## Architecture and SM120 Optimizations

- **Model layout:** Gemma 4 31B-it text decoder (60 layers: 50 sliding-window 1,024 + 10 global, `hidden=5376`, 32/16/4 heads, logit softcap 30.0), 27-layer Gemma 4 ViT vision tower (`16x16` patches, `3x3` spatial average pooling, bidirectional image attention), and a 255-way FP32 readout (`readout.safetensors`).
- **Native Blackwell NVFP4 W4A4 GEMM (`decision_kernels.cu`, `decision_engine.cpp`):** Original `compressed-tensors` NVFP4 weights (`CUDA_R_4F_E2M1` with `VEC16_UE4M3` group scales and calibrated per-tensor scales) run directly via cuBLASLt with cached `LtPlan` handles — no dequantization to BF16 and no PyTorch/Triton runtime dependency.
- **Coalesced 2-lane activation quantization (`quantize_half_group16`):** Adjacent lane pairs cooperate on each 16-element block with contiguous `uint4` loads and `uint32_t` packed stores, eliminating the stride-32B MLP regression seen in naive per-thread group quantization.
- **Fused layer kernels:** `add_postnorm_rmsnorm_nvfp4` fuses residual add, post-norm, next-layer RMSNorm, and NVFP4 quantization/swizzle in one pass; `head_norm_rope_qkv` fuses Q/K/V head norms and RoPE with single-read `k_eq_v` on global layers.
- **BF16 Tensor Core FlashAttention v2 (`flash_attn_v2_kernel`):** Uses `mma.sync.aligned.m16n8k16`, 16B `cp.async` pipelining, `ldmatrix`, flat `FaTile` worklists (zero empty thread blocks), register-resident `P` (`DS=1`) for vision (`D=72->80`, `M=64, KT=64`) and sliding (`D=256`, `M=64, KT=32`), high-intensity `M=48, DS=2, KT=16` for global (`D=512`), per-query bidirectional `qlim` for image spans, and **zero-copy indirect `k_gather`** for multi-question branched attention (removing K/V gather copies completely).
- **Zero-dependency preprocessing & startup warmup:** Gemma 4 aspect-ratio-preserving resize and `16x16` patchify are implemented in pure PIL + NumPy (no `torch` / `torchvision`). `Engine::Engine()` runs startup text and vision warmups and pre-allocates its workspace once for `max_tokens` (zero `cudaMalloc` calls on the hot path).

## Measured Performance (RTX PRO 6000 Blackwell 96 GB)

### Eke Hive v1 -> v3 Optimization Progression

Measured sequentially on one NVIDIA RTX PRO 6000 Blackwell (96 GB), `max_tokens=8192` benchmark configuration (`HIVE_DECISION_PROFILE=1` breakdown):

| Scenario | Input | v1 (initial) | v3 (optimized) | Speedup | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `single_ko_short` | 202 tok · 1q | 28.6 ms *(cold 581 ms)* | **20.7 ms** *(cold 21.5 ms)* | **1.38x** | ~9,758 tok/s · `billing` 99.995% |
| `branched_3q_short` | 338 tok · 3q | 37.4 ms | **25.6 ms** *(min 25.0 ms)* | **1.46x** | ~13,203 tok/s · 3 branched questions |
| `branched_5q_1.5k` | 2,164 tok · 5q | 349.2 ms | **180.3 ms** | **1.94x (-48.4%)** | **12,002 tok/s** · FA sliding 4.59x (`113.7->24.8 ms`) · FA global 6.47x (`124.2->19.2 ms`) · gather `3.84->0.00 ms` |
| `vision_red_circle` | 770 tok · 27L ViT (5,040 patches) · 2q | 181.2 ms *(cold 6,156 ms)* | **113.4 ms** *(cold 100.2 ms)* | **1.60x** | Vision tower `79.8->41.6 ms` · `red` 99.994%, `is_circle` 0.99957 |

### Comparison Against the Official Reference Server (Same GPU)

Published numbers for the official `karpo-decision` PyTorch 2.14 + Triton server (`scaled_mm` cuBLASLt) come from the [`MachinePulseAI/karpo-decision-31B-NVFP4`](https://huggingface.co/MachinePulseAI/karpo-decision-31B-NVFP4) model card, measured on the same GPU (single NVIDIA RTX PRO 6000 Blackwell 96 GB):

| Axis | Official PyTorch 2.14 + Triton (`NVFP4`) | Eke Hive (`libhive_decision.so` v3) |
| --- | --- | --- |
| **Token throughput** | **9,007 tok/s** *(8 concurrent clients, packed)*<br>*(FP8: 6,994 · BF16: 4,807 tok/s)* | **12,002 tok/s** *(2,164 tok branched 5q, single stream)*<br>13,203 tok/s *(338 tok 3q)* · 9,758 tok/s *(202 tok 1q)* — **+33% over official 8-client packed** without cross-request packing |
| **Single-request latency** | Median **85 ms** / mean **326 ms**<br>*(Decision Index 0.3 full 140,178-req suite, up to 32K tokens + screenshots)* | **20.7 ms** (202 tok) · **25.6 ms** (338 tok 3q) · **113.4 ms** (vision 2q) · **180.3 ms** (2.1K 5q)<br>*(Note: full 140K Decision Index suite not yet run directly on Eke Hive)* |
| **VRAM footprint** | 19.4 GiB weights · 39.8 GB peak @ 32K<br>*(23 GiB cap fits ~13,600 tok; 24 GiB fits ~18,400 tok)* | 19.5 GiB weights (incl. 1.1 GiB vision) + 1.9 GiB fixed workspace = **21.5 GiB engine (`nvidia-smi` 23.4 GiB)** for **16,384 tokens** (`cudaMalloc` = 0 in hot path) |
| **Determinism across runs/machines** | Official README notes TorchInductor autotuning picks different kernels across machines (~4% answer drift on NVFP4 without a shared compiler cache) | Fixed deterministic C++/CUDA kernels and cuBLASLt plans — **zero compiler-cache drift** |

## Quality and Correctness Verification

### Published Model Quality (Decision Index)

On **Decision Index 0.4.1** (300 entries), `karpo-decision-31B` ranks **#1 (tied)** with a Full score of **73.9** (private familiar skills **70.7**, private new domains **78.6**, public **75.0**).

On the **Decision Index 0.3 public suite** (140,178 scored requests, paired runs from the official NVFP4 model card):

| Precision | Download | Public Index | Tools & Automation | Retrieval & Classification | Language Understanding | Knowledge & Reasoning | Arts & Human Taste |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 62.6 GB | 75.05 | 88.39 | 76.42 | 76.78 | 65.46 | 68.21 |
| FP8 | 33.3 GB | 75.12 | 88.33 | 76.44 | 76.78 | 65.74 | 68.35 |
| **NVFP4** | **20.5 GB** | **74.66** | **88.34** | **76.34** | **76.58** | **64.55** | **67.52** |
| **NVFP4 − BF16** | **−67%** | **−0.39** | **−0.05** | **−0.08** | **−0.20** | **−0.91** | **−0.69** |

- **95.38%** of answered requests keep the exact same top choice as BF16 across every question.
- For agent routing, tool/browser automation (`−0.05`) and retrieval/classification (`−0.08`), NVFP4 is statistically indistinguishable from BF16/FP8 while cutting weights to 20.5 GB so it co-resides comfortably beside a generative LLM.

### Eke Hive Engine Verification

- **GPU kernel unit tests (`engine/tests/test_decision_nvfp4.cu`):** **7/7 PASS** on RTX PRO 6000 Blackwell:
  - `nvfp4_gemm` vs reference: `max_err = 0.000000`
  - Fused `add_postnorm_rmsnorm_nvfp4` vs unfused: `h_diff = 0, pk_diff = 0, sc_diff = 0`
  - `flash_attn_v2` across all 5 modes (sliding, global, branched indirect `k_gather`, vision `D=72`, bidirectional image mask): `max_err = 0.00018 – 0.00036`
- **CPU protocol & framing tests (`tools/test_decision_cpu.py`, wired into `tools/test_cpu.sh`):** PASS — covers `/v1/systemone` validation, `karpo-blocks-v1` block/branch layout and special-token escaping, gzip/zstd/multipart framing, pure PIL+NumPy Gemma 4 patchify, and `choice`/`noul`/`score` formatting.
- **Live checkpoint canaries:** Korean routing (`billing` 99.995%), multi-question branched policy evaluation (`decline` 99.997%, `eligible` `noul=0.0024`), and vision (`red` 99.994%, `is_circle` 0.99957).
- **Not yet measured:** Running the full 140,178-request `decision-index` kit directly against Eke Hive to compare the end-to-end Public Index score and full-suite median latency 1:1 against the official PyTorch server.

## Co-Residency and Quick Start

On a single 96 GB RTX PRO 6000 Blackwell, `hive_decision` runs alongside `Qwen4-35B-A3B-NVFP4` (`hived_qwen4`) in its own container on a separate port (`:8442`):

- `hived_qwen4` (`:8434`, 10,240/10,240 experts 100% VRAM + 1M BF16 KV): **~43.8 GiB**
- `hive_decision` (`:8442`, `max_tokens=16384`, 27L ViT on): **23.4 GiB** (`nvidia-smi`; 1.1 GiB host RAM)
- **Total:** **67.2 / 97.9 GiB** (~30 GiB free headroom; zero impact on Qwen4 expert residency or decode latency)

```bash
# 1. Download checkpoint (~20.5 GB)
huggingface-cli download MachinePulseAI/karpo-decision-31B-NVFP4 --local-dir /models/karpo-decision-31B-NVFP4

# 2. Build (scripts/build.sh builds libhive_decision.so alongside the other targets)
scripts/build.sh

# 3. Start on :8442 (scripts/hive-start.sh auto-detects decision_config.json, or call decision-start.sh directly)
HIVE_CKPT=/models/karpo-decision-31B-NVFP4 scripts/decision-start.sh --wait

# 4. Query /v1/systemone
curl -s http://127.0.0.1:8442/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "karpo-decision-31b",
  "state": "Order #101 is 55 days old. Policy allows returns within 30 days.",
  "questions": {
    "action": {"type": "choice", "criteria": {"refund": "Approve refund", "decline": "Decline refund"}},
    "eligible": {"type": "noul", "criteria": {"true": "Eligible", "false": "Not eligible"}}
  }
}'
```

Key switches (`config/decision.env`):

- `HIVE_PORT` (default `8442`), `HIVE_CONTAINER` (`hive_decision`), `HIVE_DECISION_SERVED_NAME` (`karpo-decision-31b`)
- `HIVE_DECISION_MAX_TOKENS` (default `16384`) — pre-allocated single-pass token budget
- `HIVE_DECISION_VISION` (`1` default, `0` to skip loading the 1.1 GiB vision tower)
- `HIVE_DECISION_EMBED_HOST` (`0` default, `1` to keep `embed_tokens` in mapped host RAM for tighter VRAM caps)
- `HIVE_DECISION_LOG_DIR` (optional; defaults to `/out/logs` when mounted, writing daily request JSONL under `requests/YYYY-MM-DD.jsonl`)
- `HIVE_DECISION_PROFILE=1` — prints per-stage CUDA timing breakdowns to stderr
