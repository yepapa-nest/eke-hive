# DFlash2 for hived_glm

Set `HIVE_GLM_DFLASH2_DIR` to a local `lablup/GLM-5.3-Flash-DFlash2-Agentic` or `incoai/GLM-5.3-Flash-DFlash2` checkpoint. An unset or empty value retains the original NextN load, draft, and verification behavior. A nonempty directory selects DFlash2 exclusively: a missing or incompatible checkpoint is an error.

```bash
export HIVE_GLM_DFLASH2_DIR=/models/GLM-5.3-Flash-DFlash2-Agentic
export HIVE_GLM_DFLASH2_K=7
export HIVE_GLM_DFLASH2_SKIP_SELECTOR=0
export HIVE_MTP_GATE2=1
export HIVE_MTP_GATE3=1
```

`HIVE_GLM_DFLASH2_K` defaults to 7 and clamps to 1..7. An explicitly set `HIVE_GLM_MTP_K` further caps it; `HIVE_GLM_MTP_K=0` disables drafting. The daemon's `--mtp-max` also caps the block before drafting. The existing gates choose the verified prefix after seeing the block's confidence scores. Thus gate k may be smaller than the proposed block, and no rejected or unsubmitted proposal enters the committed target state. Benchmark k=3,4,5,7 by setting `HIVE_GLM_DFLASH2_K`, with `HIVE_GLM_MTP_K` unset or at least that large.

The selector is enabled by default. `HIVE_GLM_DFLASH2_SKIP_SELECTOR=1` returns raw draft-head argmax tokens. `HIVE_GLM_DRAFT_VOCAB` and NextN expert lending do not apply to DFlash2. The selector scores the full shared vocabulary before taking its top 16 candidates. Its confidence is the selected score's softmax probability over those candidates; the runtime converts this to log odds for the existing gate. Selector bypass uses the full-vocabulary softmax probability of the raw argmax.

## Math and capture

The implementation follows the supplied `refs/dflash_model.py` and the capture changes in `refs/sglang_pr36708_files.json`. The supplied `.patch` contains the capture unit tests; the JSON contains the model patch. Both [Agentic config](https://huggingface.co/lablup/GLM-5.3-Flash-DFlash2-Agentic/blob/main/config.json) and [base config](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/main/config.json) specify five non-causal sliding-attention layers, window 2048, and default RoPE with theta 10000. Unsupported architectures, causal masks, layer types, or RoPE scaling are rejected rather than silently approximated.

For each processed target token:

1. After target layers 5, 14, 24, 33, and 42, average the four BF16 mHC streams in FP32 and round to BF16. Concatenate the five vectors in that order into 20480 features.
2. Compute `context = hidden_norm(fc(features))`. Each draft layer projects this same context through its own K/V matrices, normalizes each 128-dimensional key head, and applies RoPE at the absolute target position. Values have neither RoPE nor key normalization.
3. In fused target decode, the previous FFN's mHC post operation is deferred until the next attention pre-stage. Capture immediately after that stage writes the completed previous-layer streams. Unfused prefill/decode captures after the completed layer. Layer-major prefill and CPU-placed layers have corresponding capture hooks. Separate capture leases preserve outer forwards across layer yields.

A draft block contains the pending anchor token followed by k mask tokens. Raw embeddings come from the target's embedding table, with the configured input scale. Each of the five draft layers runs:

```text
residual = h
x = input_layernorm(h)
x, attention_dynamic = attention_conv.prepare(x)
a = attention(x, context_keys_and_values, block_keys_and_values)
a = attention_conv.finish(o_proj(a), attention_dynamic)
h = residual + a
residual = h
x = post_attention_layernorm(h)
x, mlp_dynamic = mlp_conv.prepare(x)
y = down_proj(silu(gate_proj(x)) * up_proj(x))
h = residual + mlp_conv.finish(y, mlp_dynamic)
```

Attention uses 32 query heads, 8 KV heads, head dimension 128, and scale `1/sqrt(128)`. Position q sees key p exactly when `abs(q - p) < sliding_window`. There is no causal mask inside the block. Query/key RoPE uses split halves. The target features bypass the layer's input norm and convolution; only block hidden states pass through them.

Each convolution projects the original normalized block input to `[rows, 2, 2, 256]`. Phase 0 prepares the attention/MLP input; phase 1 finishes its output, reusing the dynamic kernel computed before that sublayer. For channel d and lag o=0,1:

```text
value = input[t-o, d] if t >= o else 0
output = BF16(output + BF16(base[phase,o,d] * value))
output = BF16(addcmul(output, dynamic[t,phase,o,d//16], value))
```

The convolution restarts at the first position of each block. It has no persistent convolution state. BF16 rounding boundaries are retained in RMSNorm (normalize, cast, multiply weight), RoPE's products/addition, SiLU, and convolution. The output receives the final draft norm, then the shared target head, configured output multiplier and optional softcap.

The selector uses greedy predecessor conditioning, with no dynamic programming. For each position, its 16 candidates come from that position's raw logits. It picks the maximum of:

```text
logit[token] + dot(predecessor_codebook[previous] * hidden_projection(h),
                   successor_codebook[token])
```

The first predecessor is the anchor; subsequent predecessors are the previously selected draft tokens. BF16 product, dot-output, and score-addition boundaries match the reference. CUDA unsorted top-k boundary ties use the smallest token indices; score ties follow the CUDA candidate order. PyTorch does not promise identical tied top-k order across devices, so CUDA is the authoritative parity oracle; the CPU option is also useful for diagnostics.

## Memory and sequence lifecycle

NextN layer 45, including its 6.75 GiB routed expert arena, is not loaded when DFlash2 is selected. The 81 BF16 draft tensors contain 2,342,160,896 bytes (2.18 GiB). No draft embedding or language-model head copy is allocated. `GlmEngine::lin_f32` is shared by the target and drafters, supporting both BF16 and native quantized MXFP8 `lm_head` checkpoints without duplicating the head matrix.

Each sequence stores five pairs of BF16 `[position, 8*128]` context K/V arrays: 20 KiB per position. The ring holds `min(sequence_capacity, window+8)` positions, or 40.16 MiB before VMM rounding at window 2048. The extra positions preserve all context needed when a verification of up to eight rows rolls back. Scratch block K/V never enters this ring. Prefill captures only the retained tail of a large call, since older features cannot affect any future draft.

GrowBuf mapping, memory-pressure reclamation, reset, and trim follow the target cache lifecycle. Saved images include all ten physical ring buffers, and restore infers the committed length from the image position. Wrapped rings are copied without sharing prefix segments; an unwrapped prefix is shared only when no speculative write could have wrapped. Persistent store identity includes the draft directory and checkpoint file metadata. Sleep level 2 saves the ring with the sequence image and frees the sequence; sleep level 3 uses the existing DevBuf/VMM restoration for draft weights and work buffers.

The existing cache-fit allocation consumes the VRAM left after model, runtime, and sequence initialization. Net cache growth is the skipped NextN allocation minus draft weights, draft scratch, context rings, and any additional KDA snapshots required by a larger k.

## Verification and measured trade-offs

Build the `hived_glm`, `test_glm_dflash2`, and `glm_hybrid_check` targets using the repository's C++20 / SM120a workflow and run the real-weight parity check:

```bash
python3 tools/test_glm_dflash2_ref.py \
  --draft-dir /models/GLM-5.3-Flash-DFlash2-Agentic \
  --target-dir /models/GLM-5.3-Flash-FP4-Local \
  --reference /path/to/refs/dflash_model.py \
  --runner engine/build/test_glm_dflash2 \
  --out /tmp/glm-dflash2-parity --device cpu
```

On RTX PRO 6000 Blackwell (`450 W, SM 1800-2400 MHz`), `test_glm_dflash2` passed all real-weight parity cases against the PyTorch reference (cosine 0.997–0.9999 with exact 7-token matches). In end-to-end `bench_chat.py` on `nvidia/GLM-5.3-Flash-FP4-Local`, however, BF16-trained DFlash2 checkpoints achieved lower acceptance (`60.4%` for `DFlash2-Agentic` k=7, `c1 57.1 tok/s`; `61.9%` for `incoai DFlash2` k=3, `c1 63.5 / c8 137.3 tok/s`, 5,072 cache slots) than `FP4-Local`'s QAD-trained native NVFP4 MTP (`73.4%` acceptance, `c1 75.2 / c8 142.7 tok/s`, 4,931 cache slots). DFlash2 therefore remains an opt-in path (`HIVE_GLM_DFLASH2_DIR`) for future quantized-target drafters.
