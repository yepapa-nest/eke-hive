# DFlash-2 Domain & Language Distillation (Muse Glimmer 1.5)

Eke Hive includes an end-to-end offline distillation toolkit (`engine/tools/glimmer_distill_capture.cpp` + `tools/dflash_distill/`) for adapting **Muse Glimmer 1.5's 1.8 GB 5-layer DFlash-2 speculative drafter** to target languages or domains (such as Korean chat, technical prose, and mixed Korean+code workloads) while keeping output quality **100% mathematically lossless**.

---

## Why Output Quality Is 100% Lossless

Speculative decoding separates **proposal** (the 1.8 GB DFlash-2 drafter) from **verification** (the frozen 30B base model `Muse-Glimmer-1.5-30B-NVFP4`):

- **At `temperature = 0` (greedy)**: Every draft token is accepted only if it matches the exact `argmax` of the frozen 30B target logits. Any mismatch is discarded and replaced by the target's exact token.
- **At `temperature > 0` (sampling)**: Every draft token goes through exact rejection sampling (`min(1, p_target(x) / q_draft(x))`) with residual resampling `norm(max(0, p_target - q_draft))`, preserving the **exact target probability distribution** regardless of the drafter weights.
- **Zero base-model changes**: `Muse-Glimmer-1.5-30B-NVFP4` weights, `embed_tokens`, and `lm_head` are completely frozen during distillation and serving.

Only **accepted tokens per step (`tok/step`)** — and therefore decode speed (`tok/s`) — change.

---

## Pre-Built Korean Distilled Artifact (GitHub Release)

A drop-in Korean-distilled DFlash-2 drafter (`dflash2-glimmer-ko-v1`, ~1.75 GiB `model.safetensors`, trained strictly on 1.5M tokens of public Korean/code/English text and public on-policy Glimmer 1.5 rollouts) is published under GitHub Releases:

```bash
mkdir -p /models/Muse-Glimmer-1.5-30B-NVFP4-assistant-ko
cd /models/Muse-Glimmer-1.5-30B-NVFP4-assistant-ko

# Download from GitHub Release `dflash2-glimmer-ko-v1`
BASE="https://github.com/yepapa-nest/eke-hive/releases/download/dflash2-glimmer-ko-v1"
for f in model.safetensors config.json hf_quant_config.json distill_metrics.json; do
  curl -fL -O "${BASE}/${f}"
done

# Serve with Eke Hive (drop-in replacement via HIVE_GLIMMER_DFLASH2_DIR)
HIVE_CKPT=/models/Muse-Glimmer-1.5-30B-NVFP4 \
HIVE_GLIMMER_DFLASH2_DIR=/models/Muse-Glimmer-1.5-30B-NVFP4-assistant-ko \
  scripts/hive-start.sh
```

> **License note**: The distilled weights are derived from `Muse-Glimmer-1.5-30B-NVFP4-assistant` and remain subject to the original model publisher's license and usage policy.

---

## Controlled A/B Benchmark Results

Measured on a single **RTX PRO 6000 Blackwell (96 GB, 450 W)** inside identical `hived_glimmer` containers (`HIVE_TREE_TRAVERSAL=1`, `HIVE_GLIMMER_DF2_W4A4=2`, `HIVE_LOCAL_RAG_DEFAULT=off`) across 12 held-out prompts strictly disjoint from the training set (6 Korean prose/technical/legal/essay, 3 Korean+Code, 3 English/Code):

| Mode & Category | Official DFlash-2 (`tok/step` / `tok/s`) | Distilled `ko-spec-r32` (`3.0M` BF16) | **Distilled `ko-spec-r128` (`11.0M` BF16)** | Improvement (`r128` vs Official) |
| --- | --- | --- | --- | --- |
| **`T=1.0` Korean prose (`c=1`)** | `2.724` / `183.5` | `2.832` / `190.6` (`+4.0%`) | **`2.898` / `193.9`** | **`+6.4%` tok/step (`+5.7%` tok/s)** |
| **`T=1.0` Korean+Code (`c=1`)** | `3.491` / `233.4` | **`3.751` / `250.4`** (`+7.4%`) | **`3.669` / `243.7`** | **`+5.1%` tok/step (`+4.4%` tok/s)** |
| **`T=1.0` English/Code (`c=1`)** | `3.223` / `215.1` | `3.198` / `213.7` (`-0.8%`) | `3.111` / `207.8` | `-3.5%` |
| **`T=1.0` All 12 prompts (`c=1`)** | `3.006` / `201.7` | `3.112` / `208.7` (`+3.5%`) | **`3.115` / `208.0`** | **`+3.6%` tok/step (`+3.1%` tok/s)** |
| **`T=1.0` Korean concurrent (`c=4`)** | `471.1 tok/s` | `480.9 tok/s` (`+2.1%`) | **`514.5 tok/s`** | **`+9.2%` (`+43.4 tok/s`)** |
| **`T=0.0` Greedy English (`c=1`)** | `5.000` / `304.7` | `4.611` / `281.8` | **`4.995` / `304.2`** | `-0.1%` (neutral) |

On the deterministic held-out validation set (exact Leviathan et al. `T=1.0` acceptance integral $\sum_v \min(p_{\text{teacher}}(v), q_{\text{draft}}(v))$ across all 15 block slots), `ko-spec-r128` monotonically improved all language splits (`ko: 2.662 → 2.728`, `ko+code: 2.700 → 2.715`, `en: 2.832 → 2.877`).

---

## Key Technical Findings

Two architectural discoveries were essential to achieve genuine real-serving speedups without quantization loss or probability collapse:

### 1. BF16-Native Adaptation Avoids the 4-Bit NVFP4 Quantization Wall
DFlash-2 packs its linear projections in ModelOpt `W4A16_NVFP4` (`E2M1`, only 8 discrete magnitude levels per 16-element group). When standard small-LR LoRA deltas (`rel_l2 ~ 0.001–0.01`) are merged and re-quantized back to NVFP4, **99.98% of packed FP4 nibbles snap straight back to their original pretrained codes** (`bytes_changed = 0.00%`), while recomputing `weight_scale_2` adds up to `2.8%` scale-rounding noise.

However, DFlash-2 stores **216M parameters natively in full BF16** inside `model.safetensors`:
- `layers.0..4.{attention_conv,mlp_conv}.kernel_projection.weight` (`110.7M` BF16) + `base_kernel` (`0.27M` BF16)
- All RMSNorms (`hidden_norm`, `norm`, `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`)
- `candidate_selector.{hidden_projection,predecessor_codebook,successor_codebook}` (`105.1M` BF16)

By leaving all NVFP4 tensors **bit-for-bit untouched** (`--lora-r 0`) and adapting low-rank LoRA inside the BF16 dynamic convolution projections (`--conv-lora-r 128`) plus norms/base kernels with L2 anchor regularization, **100% of every weight update survives export** with zero 4-bit rounding drift (`~1.9 s` export).

### 2. Bounded Speculative Loss (`0.6·TV + 0.4·JS`) Beats Forward KL
Standard Forward KL divergence (`-Σ p log q`) applies an unbounded `-log q` penalty on unpredictable distant draft positions (`slots 3..14`), pushing the drafter to flatten its distribution and **decreasing** true `T=1.0` rejection-sampling acceptance `α = Σ min(p, q)` (`2.662 → 2.316`).

Directly optimizing the bounded **Total Variation + Jensen-Shannon speculative loss** (`--loss-type spec`):

$$\mathcal{L}_{\text{spec}} = 0.6 \cdot \Bigl(1 - \sum_{v=1}^{V} \min\bigl(p_{\text{teacher}}(v), q_{\text{draft}}(v)\bigr)\Bigr) + 0.4 \cdot \mathrm{JS}(p_{\text{teacher}} \,\|\, q_{\text{draft}})$$

directly maximizes Theorem 1 speculative acceptance without tail-flattening or mode-collapse.

### 3. Group-16 MSE-Optimal `W4A16_NVFP4` & Dual-Temperature Top-16 Lattice `candidate_selector` Calibration (R19)
- **Vectorized Group-16 MSE-Optimal `W4A16_NVFP4` (`tools/dflash_distill/nvfp4.py`, `quant_nvfp4(..., mse=True)`)**: When merging LoRA adapters into NVFP4 linear projections, standard Round-to-Nearest (`amax / 6.0`) suffers from outlier scale inflation across 16-element groups. `quant_nvfp4(..., mse=True)` evaluates 35 `float8_e4m3fn` candidate scales (`1.00` RTN anchor + `linspace(0.30, 1.12, 34)`) per 16-weight group on GPU, strictly minimizing exact FP4 `E2M1` L2 reconstruction error ($\text{MSE}_{\text{opt}} \le \text{MSE}_{\text{RTN}}$ guaranteed on every group; **`-15.42%` MSE reduction** across all `2.33B` DFlash-2 linear elements).
- **FP32-Master Top-16 Lattice `candidate_selector` & Multi-Temperature Tree Calibration (`--branch-temp 1.5 --branch-weight 0.25 --sel-weight 0.35`)**: `model.py` maintains FP32 master weights for `candidate_selector.{hidden_projection,predecessor_codebook,successor_codebook}` (`105.2M` parameters, exported back to BF16 with untouched vocabulary rows preserved bit-for-bit under `weight_decay=0.0`), preventing BF16 Adam underflow. `train.py` jointly calibrates the exact C++ `df_score_edges_k` Top-16 transition scores (`unary + succ_cb @ (pred_cb * proj_h)`) at both `T=1.0` (spine Top-1) and `branch_temp=1.5` (`B=32` tree branches) alongside `--lora-r 0` BF16 conv/norm adaptation, lifting 450 W `T=1.0` Korean acceptance from **`2.849` to `3.169 tok/step` (`+11.2%`, `191.5 -> 209.4 tok/s`)** and 4-workload Korean production `KO4(T=1.0)` from **`224.85` to `242.00 tok/s` (`+7.6%`)**.

---

## Reproducing or Adapting to Your Own Language / Domain

### Step 1: Build the Offline Teacher Feature Capture Binary

```bash
cd engine
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --target glimmer_distill_capture -j
```

### Step 2: Prepare Tokenized Sequences (`seqs.bin` + `sequences.json`)

Create a binary file `seqs.bin` (`int32 n_seqs`, then for each sequence: `int32 len, int32 prompt_len, int32 ids[len]`) and matching `sequences.json` (`{"train": [{"cat": "...", "ids": [...], "prompt_len": N}], "val": [...]}`). Mixing ~50% on-policy rollouts generated by the target Glimmer 1.5 server with ~50% diverse domain/language prose yields the best calibration.

### Step 3: Capture Exact 5-Layer Teacher Tap Hidden States (`~7,000+ tok/s`)

```bash
HIVE_VISION=0 HIVE_WARMUP=0 \
./engine/build/glimmer_distill_capture \
  --ckpt /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --assistant /models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --in ./data/seqs.bin \
  --out-dir ./data/captured \
  --max-ctx 1024
```

This writes memory-mapped `taps.bin` (`[N, 5*6656]` BF16), `final_h.bin` (`[N, 6656]` BF16), `ids.bin`, `meta.bin`, and `probe.json` (used by `train.py` to verify C++ vs PyTorch forward parity before step 0).

### Step 4: Run BF16-Native Speculative Distillation

```bash
python3 tools/dflash_distill/train.py \
  --assistant /models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --ckpt /models/Muse-Glimmer-1.5-30B-NVFP4 \
  --data-dir ./data/captured \
  --seqs-json ./data/sequences.json \
  --out-dir /models/Muse-Glimmer-1.5-30B-NVFP4-assistant-custom \
  --loss-type spec --lora-r 0 --conv-lora-r 64 --conv-lora-alpha 64 --train-norms-base \
  --branch-temp 1.5 --branch-weight 0.25 --sel-weight 0.35 \
  --steps 300 --batch-size 8 --grad-accum 4 --ctx-window 384 \
  --pos-decay 0.78 --rollout-prob 0.80 \
  --lr-lora 8e-5 --lr-dense 5e-5 --lr-codebook 3e-4 --anchor-l2 5e-3 --weight-decay 0.05 \
  --eval-every 60
```

The script automatically restores the best validation checkpoint and exports a drop-in `model.safetensors` ready for `HIVE_GLIMMER_DFLASH2_DIR`. An optional Stage-2 `CandidateSelector` refiner is also provided in `tools/dflash_distill/train_selector.py`.
