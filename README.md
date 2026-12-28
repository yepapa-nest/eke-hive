# Eke Hive

**A from-scratch inference engine for nine popular open models — Mistral 5 Nano, Mistral 5 Flash, Muse Glimmer 1.5, Qwen4-35B-A3B, Tencent Hy4 Flash, DeepSeek-V4.1-Flash, GLM-5.3-Flash,
Qwen3.8-Flash-Next and Qwen3.8-27B — that runs them on whatever GPU memory you give it, with the CPU and RAM computing the part that does not fit.**

> *eke out* — to make a small supply go a long way. In beekeeping, an *eke* is the extra ring added to a hive
> when it runs out of room. Eke Hive does both: it adds RAM and SSD tiers under a single GPU and squeezes the
> most out of each.

## Concept

1. **GPU + CPU + RAM, computing together.** A model that does not fit in VRAM still runs: the CPU computes the layers and experts
   that live in RAM instead of only shipping weights over PCIe.
2. **You choose the VRAM size.** Each model takes a VRAM budget (`HIVE_VRAM_GB`: 96 / 72 / 48 / 32 GB measured), so one GPU can run
   two or more models at once.
3. **No compromise with the whole model in VRAM.** The bar: with enough VRAM, each model matches or beats the best dedicated
   engine for it (Qwen3.8-Flash-Next: SGLang · Qwen3.8-27B: NInfer) — see the benchmark docs for where each axis stands.
4. **Eke out every byte.** Down to 3- and 2-bit quantized builds, each configuration is tuned for the best speed it can reach.
5. **Nine models, not all models.** Eke Hive supports the most popular and useful open models only — Mistral 5 Nano (95B-A7B), Mistral 5 Flash (422B-A24B), Muse Glimmer 1.5 (30B Dense NVFP4), Qwen4-35B-A3B, Tencent Hy4 Flash,
   DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next and Qwen3.8-27B — and follows new versions of these families. Beside them, a
   real-time voice set that shares the card: Gemma 4 12B (chat), Qwen3-ASR 1.7B (speech recognition) and Qwen3-TTS 1.7B
   (speech synthesis), plus a native **System One** multimodal decision engine (`Karpo Decision 31B NVFP4`, [docs/decision.md](docs/decision.md)) that co-resides on the same GPU.
6. **We pick and optimize; we do not fine-tune.** Model quality scores are the model authors'; we run a quality suite only to
   prove a quantization or optimization did not regress. Performance is measured the same way, with one harness, at every
   VRAM size (96 / 72 / 48 / 32 GB on sm_120 cards).

This is not a general-purpose engine. It is built for exactly these model families and one kind of machine, and it was
pieced together from what we had: one RTX PRO 6000 Blackwell (96 GB), an older 32-core Threadripper PRO 3975WX (Zen 2),
1 TB of 8-channel **DDR4-2667** and **PCIe 4.0**. No datacenter, no NVLink, no second GPU. Every number below comes from that
box — on DDR5 and PCIe 5.0 the CPU-side and transfer-side work would get faster (see the hardware note).

How the work is split:

- dense weights, attention state and a cache of the hottest experts live in **VRAM** (the cache fills whatever is left of the budget);
- all routed experts (and DeepSeek's Engram tables) live in pinned **RAM**, split across NUMA nodes;
- experts that miss the VRAM cache are computed by the **CPU** in place, or copied over PCIe to the GPU;
- optionally, DeepSeek's ~195 GB Engram value tables stay on **NVMe** and are read row by row.

## Performance by VRAM size

One GPU (RTX PRO 6000 Blackwell 96 GB; smaller cards reproduced with the engine's VRAM limit `HIVE_VRAM_GB`), 600 W,
context 262,144, vision on, Threadripper PRO 3975WX + 8-channel DDR4-2667 + PCIe 4.0. Benchmark: `tools/bench_chat.py`
(12 real chat prompts, answers up to 600 tokens, temperature 0, thinking off) after one discarded warm pass
(1 / 4 / 8 streams), then 1 / 4 / 8 / 16 streams and one 8K / 32K / 64K-token prompt.

- **VRAM** = the budget (GB actually used) · **RAM** = host RAM of the daemon (GB)
- **c1** = decode tok/s, one stream · **TTFT** = time to first token, one stream (s)
- **c4 / c8 / c16** = total / per-stream decode tok/s (DeepSeek and GLM run 8 at a time; c16 queues)
- **8K / 32K / 64K** = time to first token for that prompt length (s)

| Model | VRAM | RAM | c1 | TTFT | c4 | c8 | c16 | 8K / 32K / 64K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mistral 5 Nano *(R9 Extreme SM120 + Zero-Dead-Indexer + Single-Sync `c1` + `cp.async` INT8 Head, 450 W)* | 96 (56.9) | 51 | **308.1** *(code **353.4** · think **296.2**)* | **0.03** | **644.8 / 176.8** *(think **631.5**)* | **901.0 / 118.3** *(pure **933.6** · think **908.1**)* | — | **0.19 (4K) / 0.83 (16K) / 1.92 (32K) / 2.16 (64K\*)** *(100K\* **2.71 s** · 38.1K/s)* |
| Mistral 5 Nano *(R9 Extreme SM120 + Zero-Dead-Indexer + Single-Sync `c1` + `cp.async` INT8 Head, 350 W)* | 96 (56.9) | 51 | **295.3** *(code **325.5** · think **282.9**)* | **0.03** | **596.6 / 160.7** *(think **571.6**)* | **820.9 / 107.2** *(pure **845.6** · think **819.7**)* | — | **0.23 (4K) / 1.00 (16K) / 2.26 (32K) / 2.50 (64K\*)** *(100K\* **3.13 s** · dec **263.0**)* |
| Mistral 5 Nano *(R8 Extreme SM120 + Zero-Memset MoE + Register Norms + Fused Quant, 450 W)* | 96 (56.7) | 51 | **301.4** *(code **336.2** · think **291.9**)* | **0.03** | **649.0 / 182.8** *(think **629.1**)* | **896.3 / 117.5** *(pure **901.6** · think **888.9**)* | — | **0.19 (4K) / 0.84 (16K) / 1.93 (32K) / 2.36 (64K\*)** *(100K\* **2.85 s** · dec **259.4**)* |
| Mistral 5 Nano *(R8 Extreme SM120 + Zero-Memset MoE + Register Norms + Fused Quant, 350 W)* | 96 (56.7) | 51 | **292.6** *(code **340.4** · think **280.0**)* | **0.04** | **590.1 / 166.8** *(think **579.6**)* | **817.6 / 106.7** *(pure **824.8** · think **818.3**)* | — | **0.24 (4K) / 1.00 (16K) / 2.26 (32K) / 2.70 (64K\*)** *(100K\* **3.28 s** · dec **257.3**)* |
| Mistral 5 Nano *(R7 Extreme SM120 + Lazy Batch Logits + SLIM BK=128, 450 W)* | 96 (56.7) | 51 | **292.8** *(code **358.1** · think **259.9**)* | **0.03** | **634.5 / 176.2** *(think **616.7**)* | **867.6 / 114.6** *(pure **896.8** · think **857.7**)* | — | **0.20 (4K) / 0.84 (16K) / 1.94 (32K) / 2.38 (64K\*)** *(100K\* **2.75 s** · dec **267.2**)* |
| Mistral 5 Nano *(R7 Extreme SM120 + Lazy Batch Logits + SLIM BK=128, 350 W)* | 96 (56.7) | 51 | **287.0** *(code **339.7** · think **274.0**)* | **0.03** | **589.7 / 162.1** *(think **552.2**)* | **815.1 / 105.8** *(pure **832.8** · think **801.5**)* | — | **0.24 (4K) / 1.00 (16K) / 2.26 (32K) / 2.64 (64K\*)** *(100K\* **3.13 s** · dec **248.6**)* |
| Mistral 5 Nano *(R6 Batched DSA + Full Verify CUDA Graph, 350 W)* | 96 (57.6) | 51 | **248.9** *(code **284.6** · think **222.4**)* | **0.04** | **505.6 / 130.6** *(think **430.2**)* | **671.8 / 89.3** *(think **620.3**)* | — | **0.35 (4K) / 1.42 (16K) / 3.16 (32K) / 6.55 (64K)** *(100K **10.19 s** · dec **252.9**)* |
| Mistral 5 Nano *(R5 Extreme SM120 + Mixed MXFP8 + INT8 `lm_head` + Q4 draft, 350 W)* | 96 (56) | 72 | **253.8–254.6** *(code **312.4–315.2** · think **231.9**)* | **0.04** | **496.9** *(think **469.1**)* | **678.3** *(think **624.6**)* | — | **0.34 (4K) / 1.45 (16K) / 3.22 (32K) / 5.88 (64K)** *(100K **9.45 s**)* |
| Mistral 5 Nano *(All MXFP8 + INT8 `lm_head`, 450 W)* | 96 (55) | 72 | **257.3** *(code **310.4** · think **234.6**)* | **0.04** | **525.6** *(think **486.7**)* | **776.8** *(think **676.3**)* | — | **1.54 (16K) / 3.44 / 3.60** *(64K prefix hit)* |
| Mistral 5 Nano *(Lossless BF16 trunk, 450 W)* | 96 (64) | 72 | **206.2–208.4** *(think **181.6–189.6**)* | **0.06** | **427.0–456.8** | **603.2–632.1** | — | **0.67 (7K) / 2.54 (28K) / 5.68–6.14 (64K)** |
| Mistral 5 Flash *(BF16 + MXFP4 hybrid, 450 W)* | 96 (85–95) | 452 | **48.5** *(think **46.1**)* | 0.44 | **59.4 / 16.1** | **65.3 / 9.7** | — | 6.53 (4K) / 35.07 (32K) / 74.10 (64K) |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R18–R19 Extreme SM120 + Fused Tap/ViT MXFP8 + `ReasoningMemo` + Calibrated Async RAG + Parallel Tail `TokenCache`, 450 W)* | 96 (37.1) | 0.9–3.8 | **195.6** *(per-stream **206.5** · code **317.6–321.7** · think **200.4** / RAG **340.6**)* | **0.04** | **509.4 / 152.1** *(think **532.5** · RAG **789.8**)* | **874.9 / 126.9** *(think **867.8** · RAG **983.3**)* | — | **0.29 (4K) / 1.24 (16K) / 2.76 (32K) / 6.37 (64K)** *(long dec **372.9 / 371.5 / 362.5 / 402.1** · 102K dec **397.1** · 124K warm TTFT **43.2 ms** / vis **261.8 ms** / dec **286–313** · 217K TTFT **120.2 ms** · Vision **167.1 ms** / Turn-2 **95.5 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R7 Zero-Copy Rewind + GPU Prefix D2D + Split-K/DB96K Prefill + SM-Wave GQA16 Verify + 5-List Mix Filter, 450 W)* | 96 (28.2) | 0.9 | **198.1** *(per-stream **200.7** · code **312.4** · think **193.1** / code **319.1**)* | **0.04** | **509.6 / 147.2** *(think **501.0**)* | **876.2 / 127.1** *(think **805.1**)* | — | **0.29 (4K) / 1.27 (16K) / 2.81 (32K) / 6.59 (64K)** *(100K cold **11.50 s** · 13.5K shared TTFT **52.7 ms** · 100K inc **138.1 ms** · Vision **177.0 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R7 Zero-Copy Rewind + GPU Prefix D2D + Split-K/DB96K Prefill + SM-Wave GQA16 Verify + 5-List Mix Filter, 350 W)* | 96 (28.2) | 0.9 | **172.7** *(per-stream **174.9** · think code **265.0**)* | **0.05** | **451.2 / 127.9** *(think **440.3**)* | **745.9 / 109.9** *(think **698.6**)* | — | **0.36 (4K) / 1.56 (16K) / 3.45 (32K) / 8.04 (64K)** *(100K cold **14.00 s** · Vision **226.6 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R6 Extreme SM120 + FP16 Epilogue + Tile Gate + 1.5 GiB Async Ckpt, 450 W)* | 96 (23.5) | 0.9 | **198.4** *(per-stream **201.3** · code **314.0** · think **192.1**)* | **0.04** | **507.6 / 147.8** *(think **516.1**)* | **842.5 / 119.0** *(think **845.7**)* | — | **0.41 (4K) / 1.53 (16K) / 3.13 (32K) / 6.02 (64K\*)** *(100K\* **5.98 s** · Vision **239.1 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R6 Extreme SM120 + FP16 Epilogue + Tile Gate + 1.5 GiB Async Ckpt, 350 W)* | 96 (23.4) | 0.9 | **172.6** *(code **273.4** · think **173.3**)* | **0.05** | **431.8 / 127.8** *(think **428.6**)* | **726.7 / 106.6** *(think **734.8**)* | — | **0.49 (4K) / 1.83 (16K) / 3.78 (32K) / 7.23 (64K\*)** *(100K\* **7.40 s** · Vision **288.0 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R5 Extreme SM120 + Fused Quant + ViT TC FA, 450 W)* | 96 (23.4) | 0.9 | **193.8** *(code **294.6** · peak **413.3** · think **188.9**)* | **0.04** | **499.3 / 141.9** *(think **487.7**)* | **839.4 / 116.3** *(think **815.2**)* | — | **0.42 (4K) / 1.54 (16K) / 3.15 (32K) / 6.17 (64K\*)** *(100K\* **6.42 s** · Vision **240.6 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R5 Extreme SM120 + Fused Quant + ViT TC FA, 350 W)* | 96 (23.4) | 0.9 | **168.4** *(code **255.8** · think **168.2**)* | **0.05** | **403.3 / 112.1** *(think **427.0**)* | **692.1 / 103.5** *(think **711.8**)* | — | **0.48 (4K) / 1.83 (16K) / 3.79 (32K) / 7.34 (64K\*)** *(100K\* **7.57 s** · Vision **291.4 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R4 Extreme SM120, 450 W)* | 96 (23.4) | 0.9 | **191.6** *(code **320.7** · think **190.9**)* | **0.05** | **467.4 / 138.4** *(think **472.8**)* | **780.5 / 116.3** *(think **794.7**)* | — | **0.50 (4K) / 1.61 (16K) / 3.47 (32K) / 6.48 (64K\*)** *(100K\* **6.34 s** · Vision **261.6 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R4 Extreme SM120, 350 W)* | 96 (23.4) | 0.9 | **171.4** *(code **290.3** · think **169.0**)* | **0.05** | **409.4 / 112.6** *(think **436.0**)* | **678.3 / 103.9** *(think **717.1**)* | — | **0.56 (4K) / 1.89 (16K) / 4.08 (32K) / 7.64 (64K\*)** *(100K\* **7.40 s** · Vision **299.4 ms**)* |
| Muse Glimmer 1.5 *(30B Dense NVFP4 + DFlash-2 R3, 350 W)* | 96 (22.8) | 0.7 | **123.1** *(code **203.0** · think **125.3**)* | **0.06** | **263.5 / 69.5** *(think **310.9**)* | **411.5 / 55.7** *(think **459.4**)* | — | **0.66 (4K) / 2.15 (16K) / 4.55 (32K) / 8.25 (64K)** *(100K **16.75 s** · 503K restore **15 ms**)* |
| Qwen4-35B-A3B-NVFP4 *(R3 Extreme SM120 + 1-Step MXFP8 + GPU Prefix D2D + Post-Warm RAM Reuse, 450 W)* | 96 (31.4) | 40–68 | **407.1** *(xhigh code **468.1** · 78.8K dec **478.9**)* | **0.02** | **887.5 / 241.2** *(think **934.5**)* | **1,306.0 / 184.0** *(think **1,345.5**)* | — | **0.21 (6.7K) / 0.44 (13.3K) / 2.18 (64K) / 3.15 (100K)** *(35.3K/s · shared TTFT **52.9 ms** · post-warm 78.8K TTFT **41.6 ms** · Vision **87.7 ms**)* |
| Qwen4-35B-A3B-NVFP4 *(Native MTP + SPLIT_OUT R2, 450 W)* | 96 (32.0) | 40–68 | **362.7–394.0** *(code **451.4** · think **369.8** · 43K dec **445.1**)* | **0.02** | **835.7 / 233.9** *(think **860.0**)* | **1,185.9 / 180.5** *(think **1,263.3**)* | — | **0.21 (4K) / 0.85 (16K) / 1.76 (32K) / 3.70 (64K)** *(100K **6.09 s**)* |
| Qwen4-35B-A3B-FP8 *(450 W)* | 96 (47) | 62–167 | **297.0** | **0.02** | **630.4 / 191.1** | **955.9 / 134.5** | — | **0.47 / 1.08 (17K) / 2.57 (43K)** |
| | 32 (31) | 63 | **150.3** | **0.26** | **207.2 / 54.1** | **267.1 / 39.1** | — | 1.75 / 4.33 (17K) / — |
| | 16 (16) | 62 | **53.3** | **0.63** | **40.3 / 10.2** | **39.5 / 10.1** *(4 at a time)* | — | 5.16 / 13.77 (17K) / — |
| | 8 (8) | 59 | **23.9** | **0.75** | — *(batch 1)* | — | — | 24.90 / 60.60 (17K) / — |
| Tencent Hy4.1-flash-INT4 *(220B Official INT4 + FP8 + 5L DFly2.1 R6 SM120 Native FP8/INT4 TC + Graphed Sampled Draft + 128-Row Batch Verify, 450 W)* | 96 (88.9) | 118 | **161.5** *(math **200.8** · code **159.3** · think **187.0**)* | **0.05** | **246.4 / 61.6** | **327.8 / 41.0** | **427.4 / 26.7** *(TTFT p50 **0.75 s**)* | **0.18 (1K) / 0.67 (4K) / 2.71 (16K) / 5.40 (32K) / 11.00 (64K)** *(6,484/s · 64K prep **81.1 ms**)* |
| Tencent Hy4 Flash *(MXFP4 + FP4 KV, 450 W)* | 96 (90) | 193–216 | **103.1** | **0.09** | **183.8 / 48.7** | **238.0 / 31.2** | — | 1.37 / 2.45 (17K) / 7.11 (42K) |
| | 32 (31) | 193 | 43.6 | 0.80 | 50.8 / 13.5 | 52.9 / 13.6 *(4 at a time)* | — | 5.52 / 4.37 (17K) / — |
| | 16 (16) | 193 | 21.7 | 1.04 | — *(batch 1)* | — | — | 6.76 / 7.73 (17K) / — |
| DeepSeek-V4.1-Flash | 96 (92) | 479 | 85.3 | 0.22 | 123.4 / 33.6 | 175.3 / 23.8 | 176.2 / 23.6 | 3.8 / 6.4 / 11.7 |
| | 72 (69) | 479 | 78.7 | 0.26 | 108.8 / 29.3 | 149.2 / 19.7 | 153.8 / 19.7 | 4.1 / 6.9 / 12.0 |
| | 48 (45) | 479 | 67.3 | 0.31 | 87.7 / 22.5 | 105.5 / 14.3 | 111.2 / 14.3 | 4.4 / 7.2 / 12.8 |
| | 32 (29) | 479 | 56.6 | 0.33 | 64.8 / 16.6 | 72.5 / 9.7 | 76.0 / 9.5 | 4.7 / 7.6 / 13.5 |
| GLM-5.3-Flash | 96 (92) | 366 | 71.8 | 0.47 | 103.7 / 29.8 | 130.0 / 17.3 | 133.4 / 17.5 | 5.4 / 10.1 / 16.2 |
| | 72 (70) | 360 | 64.5 | 0.54 | 86.8 / 23.7 | 117.7 / 16.2 | 116.1 / 16.2 | 6.2 / 9.8 / 16.3 |
| | 48 (46) | 360 | 53.3 | 0.64 | 67.1 / 17.9 | 77.8 / 10.4 | 80.5 / 10.6 | 6.9 / 10.3 / 16.4 |
| | 32 (30) | 358 | 34.9 | 0.75 | 46.2 / 12.2 | 50.9 / 6.6 | 52.7 / 6.8 | 7.4 / 10.5 / 22.4 |
| Qwen3.8-Flash-Next | 96 (92) | 199 | 220.7 | 0.04 | 436.5 / 127.7 | 639.9 / 90.4 | 806.4 / 58.2 | 0.83 / 3.47 / 7.20 |
| | 72 (69) | 199 | 163.6 | 0.13 | 254.4 / 72.7 | 378.6 / 51.3 | 457.0 / 34.8 | 2.8 / 4.9 / 9.6 |
| | 48 (45) | 199 | 132.7 | 0.13 | 192.2 / 50.8 | 246.9 / 32.3 | 298.3 / 21.5 | 3.3 / 5.5 / 11.1 |
| | 32 (29) | 199 | 87.8 | 0.17 | 115.6 / 30.3 | 142.7 / 19.1 | 154.6 / 10.9 | 3.7 / 7.1 / 19.2 |
| Qwen3.8-27B | 96 (55) | 17 | 190.7 | 0.02 | 508.5 / 140.2 | 803.9 / 125.3 | 900.8 / 64.3 | 1.0 / 4.2 / 11.1 |
| | 72 (47) | 17 | 190.5 | 0.02 | 507.9 / 137.7 | 802.1 / 125.0 | 888.9 / 63.5 | 0.97 / 4.2 / 11.1 |
| | 48 (45) | 17 | 190.0 | 0.02 | 510.2 / 138.2 | 800.0 / 124.2 | 881.6 / 61.8 | 0.97 / 4.2 / 11.1 |
| | 32 (32) | 27 | 158.8 | 0.03 | 444.2 / 122.5 | 745.2 / 112.1 | 825.6 / 59.6 | 0.99 / 4.6 / 11.8 |

DeepSeek's 72 / 48 / 32 GB rows were measured with a 1-stream warm pass (the other rows: 1 + 4 + 8 streams).

The Tencent Hy4 Flash rows were measured on 2026-12-03 with the GPU capped at **450 W** (`nvidia-smi -pl 450`, clocks locked to
1,800–2,600 MHz), no other requests on the server, contexts of 1,048,576 / 131,072 / 32,768 tokens at 96 / 32 / 16 GB, and
8K / 17K / 42K-token prompts. At 32 GB four requests run at a time and the rest queue; at 16 GB one request runs at a time with
the drafter and the vision encoder off. Host RAM at 96 GB grows from 193 GB after the start to 216 GB with session caches.
DeepSeek-V4.1-Flash at the same 450 W cap: 85.7 / 123.0 / 172.2 tok/s at c1 / c4 / c8 (2026-11-29), 17K prompt 4.16 s.

How speed falls with VRAM depends on the model. For the three MoE models the speed is set by how many of the needed experts are
in the VRAM cache; the misses are computed by the CPU from RAM.

- **Mistral 5 Nano (95B-A7B)** ([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), ~59 GiB, 40 layers: 32 GDP + 8 DSA, 28 MoE layers × 512 MXFP4 experts, 30L Pixtral ViT, 1M native context, native sequential MTP) keeps **all 14,848 / 14,848 MXFP4 experts 100% resident in VRAM** on a single 96 GB GPU (`0` evictions, `56.9 GiB` idle VRAM). **R7–R9 lossless SM120 optimizations** (all `STACK:0 LOCAL:0`) add shared `RtHasBatchLazyRows`, native SM120 `cuBLASLt MXFP8` (`901–906 TFLOPS`), SLIM `BK=128` coalesced MoE prefill (`1.76×`), 128-bit `uint4` + hardware FP4 MoE decode (`1,696–1,709 GB/s`) with fused `float4` zeroing, `ml5_gemv_int8_head` (`1,686 GB/s` at `M <= 3`, `cp.async` BF16 TC at `M = 12..64`), 256-thread 8-warp register-resident `D=3072` Wide/LayerNorm/AddRMSNorm kernels, dense-prefix & short-context DSA indexer gating (`-22` dead launches/cycle for `T <= 2048` and `-548 MB` HBM traffic on `Short 4.2K`), single-sync `c1` (`sync_argmax = false`), `256 MiB` pre-allocated `idx_scores_d_` (zero runtime graph invalidation), VRAM `cand_it_dev_` + 188-SM `topk_select_rows_t_ws`, and `hive/mtp_gate.h` 16-row Tensor Core tile-boundary extrapolation: **350 W** Greedy **`c1 295.3`** / **`c4 596.6`** / **`c8 820.9 tok/s`** (pure `845.6` / peak `871.2`, Think `c1 282.9` / `c8 819.7`, Warm 4K `201 ms` `20.4K/s`), **450 W** Greedy **`c1 308.1`** (Korean **`296.7`** · English **`306.9`** · code **`353.4`**) / **`c4 644.8`** / **`c8 901.0 tok/s`** (pure 8-way **`933.6`** / peak **`953.6`**, Think `c1 296.2` / `c4 631.5` / `c8 908.1`, Warm 4K **`167 ms` `24.5K/s`**, Short 4.2K **`216.4 ms`**, 16K cold `0.83 s` `19.2K/s`, 64K\* **`2.16 s` `30.6K/s`**, 100K\* **`2.71 s` `38.1K/s`**), verified lossless (`quality_eval` `--effort low` **`175/177 (98.9%)`**, R9 1:1 `--effort none` all 5 suites `McNemar p >= 0.50`, `165.3 s`, `0.00%` Korean Han/kana mixing). Details in [docs/ml5.md](docs/ml5.md).
- **Muse Glimmer 1.5 (30B Dense NVFP4)** ([`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) + 2-block DFlash-2 assistant [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), 52 layers: 39 sliding-window 2K + 13 global NoPE GQA, 50-layer ViT-G/14 vision encoder, 1M dynamic paged KV at `13 KB/tok`) fits the entire model, DFlash-2 drafter, and ViT-G/14 into **`23.4–23.6 GiB` VRAM** (`28.2–37.1 GiB` with auto-enabled persistent MXFP8 `qkvg+o+lm_head`, DFlash-2, and 50L ViT `fc1` caches, leaving `>60 GiB` free on 96 GB) and **`0.9–3.8 GiB` host RAM** (`7.7 s` warm container start / `~19.1 s` cold start, `0` runtime JIT graph captures). **R4–R19 lossless SM120 & live-service optimizations** (all `STACK:0 LOCAL:0`, `quality_eval` 177Q **`177/177 (100.0%)`**) combine `u4_vec` (`1,849 GB/s`), `W4A16_M16_DBL` double-buffered `lm_head` (`439.1 µs`, `1,723 GB/s`), `W4A4_F32_1X8` draft `lm_head` (`419.6 µs`, `1,803 GB/s`), `nostall16` W4A4 verify (`1,774 GB/s`), CTA Split-K narrow-N projections (`mlp_down`/`o_proj` `SK=4/2`, `qkvg` single-launch `SK=1` at `M <= 16` saving `-52` launches & `-109 µs/step`), zero-SMEM register-resident `add_postnorm_reg16` with **register-fused 5-slot DFlash-2 tap capture** (`-5` launches/step, `-272 MiB` HBM per 4K prefill chunk), single-launch 52L `compact_tree_kv_both`, **packed single-DMA H2D `TreeMetaPack`/`PropInPack` staging** (`14 → 2` async driver calls/step, lifting 450 W `c=8` to **`929.0 tok/s`** and `1.26K` cold prefill to **`18,732.5 tok/s`**), **multi-branch O(1) suffix automaton `draft_multi`** (**`999.7 tok/s`** on multi-block structured edits), **group-16 MSE-optimal `W4A16_NVFP4` (`-15.42%` MSE) + dual-temperature Top-16 lattice `candidate_selector` distillation** (450 W `T=1.0` Korean **`209.4 tok/s`** at `3.169 tok/step`, `KO4` **`242.0 tok/s`**, Greedy English **`319.0 tok/s`**), **52L SM120 Split-K tuning** (39L SWA `sp=23` `13.25 µs/L`, 13L Global `8K..32K` `sp=32` `-23.7%`, `48K+` 2-wave `sp=94` `76.4 µs/L`, long-context incremental prefill `search_cap=16`), `!A.tool.in_span()` keeping 32-node DFlash-2 tree verification active inside `<atem:function_calls>` (`74.4 → 553.5–630.2 tok/s`, `7.4×–8.5×`), `ALLNODE_Q=1` (`Q_SCALE=1.15`, `ADAPT_PROSE=16`, `DF2_W4A4=2`) + batched draft packing (`S=2→7, S=3→4, S=4→3, S<=8→3`), **50L `ViT-G/14` host-RAM `VisionEmbedCache`** (`1920×1080` cross-session TTFT **`335.1 → 196.3 ms` [`1.71×`]**, `+0 B` permanent VRAM) + **`vision_flash_attn_96_k` register-fused 3-block (`HD=96`) MXFP8 epilogue** (`-50` quant launches & `-50` `o_buf` HBM round-trips/image) + `MediaTokens`/`DaemonImages` zero-copy hold + direct `<|patch|>` ID splicing (`49.1×`) & parallel multi-image preprocessing (`1.54×`), hybrid marker+seam parallel `TokenCache._reuse` (`3.4×–5.6×`), **`ReasoningMemo` exact `[to=self → to=user]` replay** (100% assistant-turn KV reuse up to `<|eot|>`, **`20.2 ms` TTFT**), **concurrent overlapped `pre` RAG** (`min_score=0.85`, `top_k=2`, `0.0 ms` serial wait on 0-hit turns, `RagMemo` multi-turn KV invariance), and `X-Hive-Priority` preemption with `80 ms` layer yield: **450 W** Think `high` (`T=1.0`) **`c1 200.4–209.4`** (RAG **`340.6–378.4`**) / **`c2 298.4`** (**`404.8`**) / **`c4 532.5`** (**`789.8`**) / **`c8 867.8 tok/s`** (RAG **`983.3`**), Greedy **`c1 195.6`** (per-stream **`206.5`**, code **`317.6–321.7`**) / **`c2 301.5`** / **`c4 509.4`** / **`c8 874.9–929.0 tok/s`** (`c64` R8 steady-state up to **`4,291 tok/s`**), Short `2.5K / 4.8K` **`177.6 ms` (`14.1K/s`) / `354.7 ms` (`13.5K/s`)**, Cold `4K / 16K / 32K / 64K` **`0.29 / 1.24 / 2.76 / 6.37 s`** with immediate long-context decode **`372.9 / 371.5 / 362.5 / 402.1 tok/s`** (`+34%..+89%` vs R7; `102K` **`397.1 tok/s`**, `2.04×`), Vision `896×896` **`167.1 ms` (`7,128.5 tok/s`)**, `1080p` cross-session `VisionEmbedCache` **`196.3 ms`**, & `1080p` Turn-2 hold **`95.5 ms` (`prep 1.6 ms`)**, and live `124K–347K` sessions sustaining **`43.2 ms` server TTFT** (`261.8 ms` first visible Korean token, **`286–313 tok/s`**, `max` chunk gap `18.4 ms` at `124K`; **`70.6 ms` / `91.8 ms`** cache-hit TTFT at `212K` / `347K`; **`120.2 ms`** warm follow-up TTFT at `217K`; multi-session long-context residency `~870K–925K` tok in `~25–27 GiB` VRAM with `0` evictions), alongside the native 5-list answer-channel language-mixing filter (`0.00%` mixing). Details in [docs/glimmer.md](docs/glimmer.md).
- **Mistral 5 Flash (422B-A24B)** ([`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview), ~241 GiB, 74 MoE layers × 256 MXFP4 experts top-8, 30L Pixtral ViT, 1M context) runs on a single 96 GB GPU + ~452 GiB host RAM via 2-NUMA interleaved pinned RAM, half-record static row-stripe AVX2 CPU experts (28 threads, `178–182 s` cold start), EWMA LFU-LRU VRAM caching (`4,137–4,496 / 18,944` slots, 22–24% resident), `M<=32` hybrid CPU/DMA overlap, and batched MTP (`K=5 / batch K=3`): Greedy `c1 48.5` / `c2 56.1` / `c4 59.4` / `c8 65.3 tok/s`, Think `high` `c1 46.1` / `c8 64.0 tok/s`, 64K cold prefill `74.10 s` (`871 tok/s`), `quality_eval` `171/172 (99.4%)` completed (`QA 80/80`, `Code 20/20`, `Ops 22/22`, `RULER 4K–64K 28/28`; 100K OOMs on 96 GB with ViT resident). Details in [docs/ml5.md](docs/ml5.md).
- **Qwen4-35B-A3B-NVFP4** ([`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), single checkpoint — includes updated native MTP weights, no external drafter required) fits all 10,240 NVFP4 routed experts (`16.9 GiB`), native BF16 dense/attention/HC/1M KV, and native MTP (`0.75 GiB` FP8) into **~31 GiB VRAM** (`65+ GiB` free on a 96 GB card; `28.7 GiB` with `KEEP_BF16=0` for **100% resident experts on 32 GB RTX 5090**) at **450 W**: SM120 native `cvt.rn.f16x2.e2m1x2` tensor-core MoE kernels (`gu4_e4m3tc` / `down4_e4m3tc`, `M=5 -48%`, 0 register spills), BF16 tensor-core `qsa_select` (`512K -51%`), dynamic CUDA VMM prefill scratch (`HIVE_QWEN_SCRATCH_VMM=1`, saving **`2.82 GiB` VRAM** with fixed VA and zero CUDA graph invalidation), multi-row QSA prefill (`16K` in `0.74 s`, `21.3K tok/s`; `43K` in `2.13 s`, `20.3K tok/s`), `TemplateCache` incremental rendering (`62K` `4.89 → 0.50 ms`, `9.9×`), 2 MB THP or multi-GPU POSIX shared-memory PLE tables (`HIVE_QWEN_PLE_SHARED=1`, `0 s` attach copy saving `19.1 GiB` RAM per extra GPU) and multi-file `O_DIRECT` SSD PLE (`HIVE_QWEN_PLE=ssd`), optional E4M3 QSA KV (`HIVE_QWEN_KV_FP8=1`, K/V `-46.9%`, 130K RULER `5/5`, 32 GB `97K×4` `+1,139` expert slots), lossless Qwen4-specific 32K draft vocab (`config/qwen4-draft-vocab-32k.bin`, `c1 +9.6%` / `c4 +13.1%`), hybrid exact suffix drafter (`HIVE_SUFFIX_DRAFT`, `9.5 µs` miss, code-edit peak `695.1 tok/s`), native zero-dependency OpenAI `response_format` (`json_object` / `json_schema`) constrained decoding active only outside `<think>...</think>` (`33% → 100%` strict pass), and staged + batched CUDA-graphed native MTP (`mtp_draft_batch_sampled`, lossless `T>0` `min(1, p/q)` verification). **R3 SM120 extreme optimizations & session/preprocessing upgrades** add 1-step BF16→MXFP8 `FnMx` prefill (`100K` cold **`3.15 s` `35.3K tok/s`**, `64K` **`2.18 s`**), hardware-FP4 SIMT `m=1` MoE decode + `uint4` prefill combine, Split-8 register-resident GDN WY v2, 1-pass `uint4` HC combine+norm & ViT Bias+LN (`896×896` **`87.7 ms`**), a 2 GiB GPU-resident LRU shared-prefix D2D cache (`0.48 ms` restore, **`52.9 ms`** shared TTFT), **post-warmup `N-3` generation-boundary RAM `shared_snaps` promotion** (`78.8K` first user turn after warm-up **`1,850 ms → 41.6 ms` TTFT**, `6.8 ms` RAM restore with `0 B` SSD re-read), unified 24-chunk parallel `TokenCache` + 2-message / 96-message `TemplateCache` (`78.8K` follow-up `prep_ms` **`135.6 → 6.9 ms`**), and refined Korean context language-mixing guards (2-letter function words, inline quote parity, case-sensitive `EXT_KEEP`, and opening-quote leading-space guards), delivering Greedy **`c1 407.1`** · **`c4 887.5`** · **`c8 1,306.0 tok/s`**, Thinking `high` **`c4 934.5`** · **`c8 1,345.5 tok/s`** (`xhigh` code `468.1`), and `quality_eval` 177Q **`175/177 (98.9%, pass→fail 0, McNemar p = 1.0000)`**. Optional external DFlash2 / DMTP drafters remain supported via `HIVE_QWEN_DFLASH2_DIR` — details and RTX 5090 1-GPU / 2-GPU deployment profiles in [docs/qwen.md](docs/qwen.md#rtx-5090-32-gb-deployment-profiles).
- **Qwen4-35B-A3B-FP8** keeps all 10,240 original FP8 experts (`30.0 GiB`) in VRAM on 96 GB alongside native BF16 1M KV, vision, and MTP while using only ~47 GiB VRAM (~48 GiB free) and ~62 GiB host RAM: thinking `high` `c1 297.0` (code `350.3`) · `c2 436.1` · `c4 638.0` · `c8 911.6 tok/s`, greedy `c1 286.5` (per-stream `293.0`, code `332.1`) · `c2 443.4` · `c4 630.4` · `c8 955.9 tok/s`, TTFT `0.02 s`, 17K prefill `1.08 s` (`16.1K tok/s`), 152K cold prefill `9.55 s` (`15.9K tok/s`), all at 450 W. Because non-expert weights are only 3.6–4.5 GiB, partial VRAM caching with pinned-RAM PCIe zero-copy offload and dynamic LRU hot-expert promotion scales down cleanly to consumer cards: **32 GB** (`62.3%` VRAM experts, MTP on, 128K ctx) `c1 150.3` / `c8 267.1 tok/s`; **16 GB** (`19.5%`, MTP on, 32K ctx) `c1 53.3 tok/s`; **8 GB** (`3.4%`, MTP off, batch 1) `c1 23.9 tok/s` — details in [docs/qwen.md](docs/qwen.md#qwen4-35b-a3b-fp8-2026-12-04). Korean answers go through an answer-span **language-mixing filter** that is on by default: a soft logit shift (nothing is removed or replaced) on Chinese / Japanese tokens and, inside Korean text only, on single ideographs, other scripts and English words — 161.4 → 0.53 mixing characters per 10,000 on 400 Korean prompts, with requested Japanese / Chinese answers, readings in parentheses, code and verbatim strings left alone; off per request with `"hanja_filter": false` ([docs/qwen.md](docs/qwen.md#language-mixing-filter-context-rules-qwen4-35b-a3b-2026-12-04)).
- **Tencent Hy4 Flash & Hy4.1-flash-INT4 (220B)** run **all 20,992 / 20,992 routed experts 100.0% resident in VRAM** on a single 96 GB GPU: on the official **Hy4.1-flash-INT4** checkpoint (`155.5B` backbone + `63.5B` Engram + SigLIP2 + 5-layer DFly2.1, `88.9 GiB` VRAM + `118.0 GiB` pinned UVA Engram, **R6 SM120 native** `STACK:0 LOCAL:0`), double-buffered `cp.async` SM120 native FP8 projections (`mma.m16n8k32.e4m3.e4m3` without BF16 weight dequantization), dynamic warp-split `uint4b8 → E4M3` Tensor Core grouped MoE prefill, `M <= 8` `hy4_fp8_gu_silu_gemv` (`-94` launches/step on `Q=7` DFly2.1 verify), single-CUDA-graph + single-sync Top-64 GPU sampled drafting (`hy4_dfly_sample_draw_k`, replacing 7 serial `cudaStreamSynchronize` calls), 128-row batched verify, and parallel seam `TokenCache` deliver **450 W** `c=1` 6-suite average **`161.5 tok/s`** (math **`200.8`**, code **`159.3`**, JSON **`167.5`**, Think `high` **`187.0 tok/s`**), `c=2 / 4 / 8 / 16` **`166.8 / 246.4 / 327.8 / 427.4 tok/s`** (`c=16` TTFT p50 **`3,094 → 751 ms`**, max **`7,435 → 1,535 ms`**, `4.84×` faster), and cold prefill `1K / 4K / 16K / 32K / 64K` **`0.18 / 0.67 / 2.71 / 5.40 / 11.00 s`** (`6,484 tok/s` peak, 64K server prep `219.8 → 81.1 ms`). On the FP8 **Hy4 Flash** checkpoint quantized to MSE MXFP4 (`73.5 GiB` + 1M FP4 KV pool, 13-segment CUDA graphs + SM120 `FUSED3` + tensor-core indexer), 96 GB @ 450 W sustains `c1 103.1` / `c8 238.0 tok/s` (17K TTFT `2.45 s`, 131K read `22.8 s`), scaling down cleanly under `HIVE_VRAM_GB=32` (`43.6 tok/s`, `c4 50.8`) and `HIVE_VRAM_GB=16` (`21.7 tok/s` PCIe streaming) — full details in [docs/hy4.md](docs/hy4.md).
- **DeepSeek-V4.1-Flash** falls gently: one stream 85.3 → 56.6 tok/s from 96 to 32 GB, long prompts within 2 s of the whole card.
- **GLM-5.3-Flash** keeps three quarters of its single-stream speed at 48 GB and the 64K prompt at ~16 s down to 48 GB: the profiles
  give the expert cache everything else, run each long prompt in one layer-major pass sized to the free cache tail, and lend the
  draft layer's 6.75 GiB of experts to the cache while several streams decode.
- **Qwen3.8-Flash-Next** keeps its decode step on the GPU at every size: at 72 GB the experts that are not resident are read over
  PCIe, below 60 % residency the CPU computes them inside the same CUDA graph — 132.7 tok/s at 48 GB and 87.8 at 32 GB for one stream.
- **Qwen3.8-27B** is dense: it runs at full speed while the whole model fits (96 / 72 / 48 GB are the same). At 32 GB every layer
  and the drafter still fit; decode reads the official FP8 weights instead of the 4-bit decode copies (158.8 vs ~190 tok/s), and KV
  beyond ~100K positions moves to pinned RAM — the full 262K context stays available and a 64K prompt starts in 11.8 s (11.1 s
  on the whole card).

### How these numbers were measured

Every number in the table above is **measured on the machine described here, not projected** from a drafter card or a
speed-up ratio. All cells use the same harness and the same settings, so they can be compared with each other.

- **Harness:** `tools/bench_chat.py` (in this repository). Twelve real chat prompts: 5 Korean, 3 English, 2 code,
  2 creative. Answers up to 600 tokens, `temperature 0`, thinking off (`reasoning_effort: none`, or the model's lowest
  effort where thinking cannot be turned off, as on GLM-5.3-Flash).
- **Order per cell:** one discarded warm pass (1, 4 and 8 streams), then 1 / 4 / 8 / 16 streams, then one prompt each of
  ~8K, ~32K and ~64K tokens (documentation text). A long prompt that would take more than 10 minutes is cut
  (`--long-timeout 600`).
- **Decode tok/s:** tokens after the first token divided by the time they took. c1 runs the twelve prompts one after
  another; cN starts N streams at once and reports total and per-stream (median) throughput, including queueing when
  N is above the model's batch limit (DeepSeek and GLM run 8 at a time).
- **TTFT:** time to first token as the client sees it, median over the requests.
- **Speculative decoding** (MTP / DFlash2) is on wherever the model ships a drafter, as in normal serving. Its speed-up
  depends heavily on the text: math and code drafts are accepted far more often than Korean or creative prose. That is
  why we measure on mixed real chat rather than on a math benchmark such as GSM8K, and why our numbers can be lower than
  figures quoted from drafter cards.
- **Conditions:** one RTX PRO 6000 Blackwell (96 GB) at 600 W; smaller cards are reproduced with the engine's own VRAM
  limit (`HIVE_VRAM_GB`), so the RAM, CPU and PCIe side is the same in every row. Context 262,144 tokens and vision on
  in every cell. Threadripper PRO 3975WX (Zen 2, 32 cores), 8 × 128 GB DDR4-2667, PCIe 4.0 x16.
- **Exclusive GPU:** each cell runs alone on the GPU. Running two models side by side (see
  [Reference: two models on one card](#reference-two-models-on-one-card)) shares GPU compute, PCIe and the CPU pool, so each
  will be slower while both are busy.
- **Builds:** the cells the latest changes do not touch (DeepSeek 72 / 48 / 32 GB, Qwen3.8-Flash-Next 96 GB, Qwen3.8-27B
  96 / 72 / 48 GB) were kept from the previous build, whose code path for them is the same; every other cell was measured on
  this source tree. The per-size settings are the files in `config/profiles/`, each with its measurement.

### DeepSeek-V4.1-Flash and GLM-5.3-Flash on the whole card, in detail

DeepSeek-V4.1-Flash is the main model; GLM-5.3-Flash is the second option — slower here, but a good model to have
on the same box. The details below are from an earlier build (2026-10-09; the table above is current), both measured with the same real-chat benchmark (`tools/bench_chat.py`: twelve different
chat prompts — 5 Korean, 3 English, 2 code, 2 creative — answers up to 600 tokens, thinking off, decode speed after
the first token; [docs/benchmarks.md](docs/benchmarks.md#real-chat-benchmark-headline)):

| | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | [GLM-5.3-Flash](docs/glm.md) |
| --- | --- | --- |
| Checkpoint used | original (MXFP4 experts, FP8 dense, Engram) | NVIDIA NVFP4 + Z.ai's FP8 attention / shared experts |
| Inputs | text and images | text, images and video |
| Thinking off | yes (`reasoning_effort: none`) | no — the model always thinks; "off" maps to its lowest effort |
| Context | 262,144 | 262,144 |
| Decode, 1 stream | **80.7 tok/s** (Korean 87.1 · English 82.0 · code 78.2 · creative 62.0) | 68.1 tok/s (72.0 · 67.3 · 67.1 · 56.8) |
| Decode, 2 / 4 streams (total) | **106.4 / 125.0 tok/s** | 86.5 / 103.5 tok/s |
| Decode, 8 / 16 / 32 streams (total) | **172.8 / 171.6 / 176.9 tok/s** (8 at a time) | 129.0 / 127.4 / 128.9 tok/s (8 at a time) |
| Time to first token, 1 stream | **0.26 s** | 0.52 s |
| Time to first token, 17K / 42K / 54K prompt | **4.90 / 7.49 / 9.59 s** (17.7K / 44K / 57K tokens) | 7.2 / 11.3 / 13.7 s (16.9K / 42K / 55K tokens) |
| The same with the GPU capped at 300 W (`nvidia-smi -pl 300`): decode 1 / 4 / 8 streams · first token, 17K / 42K / 54K | 82.9 / 115.8 / 157.9 tok/s · 6.6 / 11.0 / 13.7 s | 69.4 / 102.5 / 129.3 tok/s · 8.2 / 15.3 / 18.9 s |
| Time to first token, 100K / 200K / 250K prompt | — | 26.4 / 53.7 / 66.3 s |
| Quality suite (bundled) | 175 / 179 | 158 / 163 (thinking at its lowest level) |
| Sleep / wake (level 3, a 120K conversation open, GPU memory back to ~1 GB) | 0.7 s / 3.2 s | 3.8 s / 3.0 s |
| Cold start to ready | 88 s | 95–97 s |
| Host RAM in use | ~480 GB (RAM mode) · ~300 GB (Engram on SSD) | ~385 GB (358 GiB) |

### Why DeepSeek runs faster than GLM here

Both models get the same treatment, but on this machine DeepSeek comes out ahead, for measured reasons:

- **Maturity.** The DeepSeek path went through about twenty measured optimisation steps (fused decode kernels, early routing,
  CUDA graphs, a CPU/PCIe split for cache misses, tuned batching — [docs/performance.md](docs/performance.md)). The GLM path is new.
- **Where the time goes.** Only about 39 % of GLM's experts fit in VRAM. Before cache-aware routing about half of a GLM decode
  step was the CPU computing the missed experts (at 77–91 GB/s, bound by this DDR4); with it the CPU share is
  under a quarter, and what remains is mostly GPU work outside the experts — 34 linear-attention (KDA) layers with BF16
  projections, and the hyper-connection mixing ([docs/glm.md](docs/glm.md)).
- **PCIe is already busy.** GLM's cache promotions and next-layer prefetches already send expert records (13.5 MiB each)
  over PCIe 4.0 on every decode step, so its misses are not also streamed to the GPU the way DeepSeek's are.
- **The same two routing changes paid off more on DeepSeek.** Cache-aware routing and expert deferral
  ([docs/configuration.md](docs/configuration.md)) took DeepSeek from 53.8 to 76.9 tok/s for one stream and from 100.2 to
  173.0 for eight (the same benchmark, before the later decode-kernel step).
- **Speculative decoding helps one or two streams.** GLM's draft layer gives 2.5 tokens per step for a single user, and with two
  users both drafts are verified in one step (`HIVE_MTP_BATCH`); with more users at once each step is plain decoding bound by the CPU.
- **Thinking cannot be switched off** on GLM-5.3-Flash, so a "no thinking" request still produces some reasoning tokens.

If you can only run one, run DeepSeek. GLM is there because it is a good model and the engine can serve it.

### Sharing the GPU: keep the model in RAM, hand the card over

The weights never leave host RAM, so the GPU can be lent out and taken back in seconds. `HIVE_SLEEP_LEVEL=3 scripts/hive-sleep.sh sleep`
drains running requests, moves the dense weights, sessions and work buffers to RAM and frees the expert cache — about 1 GB
of VRAM stays in use (the script's default, level 1, frees only the expert cache). `wake` brings it back and refills the expert cache in ~3 s; open conversations
continue where they were (measured with a 120K-token conversation open: the next turn after the wake answered correctly
with its first token after 0.6 s on DeepSeek and 2.6 s on GLM, the whole history reused). We use this every day to alternate between one of the two big models and a **media stack plus a
smaller model (for example a 27B model next to image and video generation)** on the same card: put Eke Hive to sleep,
run the media job, wake it up — no reload from disk (a cold start takes 60–100 s). Details: [docs/install.md](docs/install.md#sleep-and-wake-sharing-the-gpu).

> **Hardware note.** Everything here was measured on 8-channel DDR4 (Zen 2) with PCIe 4.0 — what we had, not what we would
> pick. Experts that miss the VRAM cache are read from host RAM and prefill streams experts over PCIe, so a DDR5 / PCIe 5.0
> platform should do better — an estimate, not a measurement: roughly +30–45 % multi-stream decode, ~2× faster long-prompt
> prefill, and about +10 % single-stream decode for DeepSeek (bound mostly by per-layer GPU work). GLM still spends about a
> quarter of each decode step reading experts from RAM, so it should gain more from faster memory than DeepSeek does.

How each of these numbers was reached — including the ideas that were measured and dropped — is in
[docs/performance.md](docs/performance.md); the benchmark itself is described in [docs/benchmarks.md](docs/benchmarks.md).

## Use case: one 96 GB card for chat, images, video and music

Eke Hive exists to get the most out of a single RTX PRO 6000 (96 GB). Our own box runs the same idea one level up: the GPU
serves one chat model at full speed, while the image, video and music engines — and a second LLM for media prompts — wait
in host RAM and swap onto the GPU only when a request needs them. Nothing is cold-started for a media request.

**What stays where**

| Component | Engine | While idle | How it wakes |
|---|---|---|---|
| Main chat model (DeepSeek-V4.1-Flash, GLM-5.3-Flash or Qwen3.8-Flash-Next) | Eke Hive | on the GPU, serving | — |
| Media-mode LLM (Qwen3.8-27B) | Eke Hive | asleep in RAM (hive sleep level 3: weights and sessions kept in pinned RAM, ~0.8 GB VRAM) | hive wake, ~1.3 s |
| Image (Qwen-Image 2.1), video (MiniMax H3, 4 engines), music (YuE2) | SGLang Diffusion / own worker | GPU state saved to RAM with NVIDIA `cuda-checkpoint`, container paused (`docker pause`) | `cuda-checkpoint` restore + unpause, ~1.4 s for the image engine |

**A media request, step by step** (measured on this box, one image request)

| Step | Time |
|---|---|
| Main chat model goes to sleep (hive level 3, VRAM released, sessions kept) | 0.97 s |
| Image engine restored from RAM | 1.4 s |
| Media-mode 27B woken from RAM | 1.3 s |
| **Swap in, total** (steps overlap) | **2.4 s** |
| Image generation (first after load) | 65.7 s |
| 27B back to sleep, main model woken | 3.3 s + 3.2 s |
| **Swap out, total** | **7.2 s** |

After the swap the main model comes back with its expert cache intact (4,396 of 4,400 slots) and answers immediately.

**What makes it work**
- **Eke Hive sleep / wake.** The engine can hand its VRAM back while keeping weights, KV sessions and caches in pinned
  host RAM, and take the GPU again in about a second. This is an engine feature, not a restart.
- **`cuda-checkpoint`** (NVIDIA's tool shipped with the driver) for engines that have no sleep mode of their own: it moves
  a running process's whole GPU state to host memory and back.
- **A small orchestration script** that runs the steps in order: wait until no request is in flight, put the main model
  to sleep, wake what the request needs, then reverse. It also checks the RAM budget before keeping everything resident.

**The RAM budget it needs** (1 TB installed; measured)

| Item | Host RAM |
|---|---|
| DeepSeek-V4.1-Flash, awake | 479 GB |
| Qwen3.8-27B, asleep | 26 GB |
| Video engines (4) | 252 GB |
| Image engine | 45 GB |
| Music engine | 14 GB |

With GLM-5.3-Flash or Qwen3.8-Flash-Next as the main model the budget is roughly 90 GB or 280 GB smaller. The idea
scales down: on a box with less RAM, keep only the engines you use most resident and cold-start the rest.

## Reference: two models on one card

GLM-5.3-Flash with a 48 GB budget and Qwen3.8-27B with a 32 GB budget, both running at the same time on the one
RTX PRO 6000 (96 GB). Each daemon sizes itself at start exactly as it does alone; after start they share the card's free
memory (`HIVE_VRAM_BALLAST_RELEASE=1` frees the VRAM-limit ballast just before ready and leaves growth after start uncapped, `HIVE_START_WAIT_OTHERS=0` lets the second
start beside the first — [docs/configuration.md](docs/configuration.md)). Same harness as above (`tools/bench_chat.py`, warm pass discarded); total tok/s, long prompts as time to first
token.

| | GLM c1 / c4 / c8 | GLM 8K / 32K | 27B c1 / c4 / c8 | 27B 8K / 32K |
| --- | --- | --- | --- | --- |
| Alone on the card (table above) | 53.3 / 67.1 / 77.8 | 6.9 / 10.3 s | 158.8 / 444.2 / 745.2 | 0.99 / 4.6 s |
| Both loaded, the other idle | 57.4 / 67.6 / 78.1 | 7.2 / 10.7 s | 158.7 / 449.1 / 752.5 | 0.97 / 5.0 s |
| Both loaded, the other busy (steady 8 streams) | 19.2 / 23.3 / 37.2 | 20.7 / 28.3 s | 118.0 / 332.5 / 587.0 | 1.4 / 7.1 s |

- **Memory:** 75.6 GB on the card after start, at most 88.0 GB under load (GLM 54.8 + 27B 32.8 GB); host RAM about
  366 GB (GLM) + 7–22 GB (27B). No out-of-memory events.
- **Loaded but idle costs nothing:** each model runs at its solo speed while the other only waits.
- **Busy together, they share the GPU and the CPU:** the card sits at 100 % and the 600 W limit, and both daemons use the
  same 32 CPU cores. The 27B, which runs fully on the GPU, keeps about 75–80 % of its speed; GLM, which computes its
  missing experts on the CPU, drops to a third to a half.

## Reference: 1M-token context (GLM-5.3-Flash, DeepSeek-V4.1-Flash)

Both checkpoints declare 1,048,576 positions (DeepSeek-V4.1-Flash through its built-in YaRN ×16 over 65,536 original
positions, GLM-5.3-Flash natively), so a 1M context needs no model change — only `HIVE_MAX_CTX=1048576`. Same machine and
600 W as the tables above; the prompts are real documentation text (no repeated filler), one request at a time.

**How the KV memory is found**

- **DeepSeek-V4.1-Flash** reserves each session's KV in VRAM at start. At 1M the session pool grows from 8 × 252 MiB to
  8 × 942 MiB, so the expert cache starts smaller: 4,447 → 4,118 slots at 96 GB, 1,741 → 1,411 slots at 48 GB.
- **GLM-5.3-Flash** maps KV as a conversation grows (about 19 KB per position: 11 DSA layers plus the MTP layer) and
  takes the room from the tail of the expert cache. When VRAM runs short it first moves the least recently used idle
  conversation to host RAM, then lends cache slots ([glm.md](docs/glm.md#context-and-kv-memory)). A 1M conversation needs
  about 20 GB, which at 48 GB is nearly the whole expert cache.

**Short chat at 1M** (bench_chat c1 / c4 / c8 total tok/s; the official 262,144-token numbers in brackets)

| Model | VRAM | c1 | c4 | c8 | Start | Host RAM |
| --- | --- | --- | --- | --- | --- | --- |
| GLM-5.3-Flash | 96 GB | 70.7 (71.8) | 103.7 (103.7) | 133.0 (130.0) | 107 s | 405 GB |
| GLM-5.3-Flash | 48 GB | 52.9 (53.3) | 66.4 (67.1) | 78.8 (77.8) | 112 s | 399 GB |
| DeepSeek-V4.1-Flash | 96 GB | 85.3 (85.3) | 121.1 (123.4) | 172.0 (175.3) | 89 s | 492 GB |
| DeepSeek-V4.1-Flash | 48 GB | 64.3 (67.3) | 81.2 (87.7) | 93.4 (105.5) | 91 s | 492 GB |

A 1M limit costs short chats nothing on GLM. On DeepSeek it costs 0–2 % at 96 GB and 4–11 % at 48 GB, where the reserved KV takes a larger share of a smaller expert cache. Host RAM is the peak of the daemon process during the run.

**Long prompts** (time to first token, then decode tok/s right after it)

| Prompt | GLM 96 GB | DeepSeek 96 GB | GLM 48 GB | DeepSeek 48 GB |
| --- | --- | --- | --- | --- |
| 128K | 31.4 s · 47.4 | 27.7 s · 55.1 | 32.0 s · 28.8 | 34.1 s · 39.5 |
| 256K | 69.7 s · 40.6 | 76.1 s · 33.9 | 69.9 s · 27.5 | — |
| 512K | 144.8 s · 36.8 | 151.0 s · 45.1 | 152.9 s · 23.9 | — |
| ~1M (1,039,904 tokens) | 335.0 s · 10.0 | 469.5 s · 23.6 | 386.8 s · 8.1 | 459.1 s · 26.1 |

Prefill stays at 2,200–4,700 tokens/s all the way to 1M (repeat runs vary by about 10 %). Decode slows as the context
grows; GLM drops hardest near 1M because its KV then occupies most of the expert cache (about 2,200 of 4,323 slots left
at 96 GB, none at 48 GB), so more experts are computed on the CPU. DeepSeek keeps its reserved KV apart from the cache and
holds 23–26 tok/s. The GLM 48 GB column was measured with one long prompt per daemon start; with the idle-session reclaim
in this release the same sequence runs in one daemon at the same times (128K 34.0 s, 512K 152.7 s, 1M 386.2 s).

**The next turn of a long conversation** (time to first token for a short follow-up)

| Conversation | GLM 96 GB | DeepSeek 96 GB | GLM 48 GB | DeepSeek 48 GB |
| --- | --- | --- | --- | --- |
| 512K, session kept | 1.07 s | 2.29 s | 1.26 s | — |
| 512K, cache flushed | 146.8 s | 135.7 s | 146.5 s | — |
| 1M, session kept | 3.88 s | 4.11 s | 4.02 s | 4.06 s |
| 1M, cache flushed | 361.6 s | 461.0 s | 400.6 s | — |

With the session kept, only the new message is processed, so a 1M conversation answers its next turn in about 4 s instead
of 6–8 minutes — the context never has to be summarised to stay usable. Sessions live in the VRAM session pool and, when
it is full, in host RAM (`HIVE_HOST_SESSION_MB`, 96 GB in the shipped configs); the least recently used one is dropped
first, with no time-based expiry. A sleeping engine (level 3) keeps them; a restart does not.

**Needle retrieval** (a made-up name and a 6-digit code placed at a depth of the prompt; greedy; the model must return the code; not run for DeepSeek at 48 GB)

| Prompt · depth | GLM 96 GB | DeepSeek 96 GB | GLM 48 GB |
| --- | --- | --- | --- |
| 128K · 10 / 50 / 90 % | ✗ ✓ ✓ | ✓ ✓ ✓ | ✓ ✓ ✓ |
| 512K · 10 / 50 / 90 % | ✓ ✓ ✗ | ✓ ✓ ✓ | ✓ ✓ ✓ |
| 1M · 10 / 50 / 90 % | ✗ ✓ ✓ | ✓ ✓ ✓ | ✓ ✓ ✓ |
| Total | 6 / 9 | 9 / 9 | 9 / 9 |

At 512K and 1M the 50 % code sits in the first turn of a two-turn conversation and is asked as the follow-up question. DeepSeek found
every code. GLM missed three at 96 GB but none of the same positions at 48 GB; its output varies between runs, so read its
misses as model behaviour at this length rather than an effect of the VRAM size.

## Model sources

Eke Hive runs the models' published weights as they are — nothing is re-trained, distilled or re-quantized here. Download them
yourself; they are not part of this repository. Licenses as stated in each release's own license file or model card.

| Model | Maker (official page) | Weights loaded | Format | License |
| --- | --- | --- | --- | --- |
| Mistral 5 Nano *(95B-A7B)* | Mistral AI ([`mistralai`](https://huggingface.co/mistralai)) | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (~59 GiB — 40 layers, 28 MoE layers × 512 MXFP4 experts, 30L Pixtral ViT, native MTP, Tekken tokenizer) | MXFP4 routed experts, BF16 dense/attention/head (optional MXFP8 trunk + INT8 `lm_head`) | `mistral-5-ecosystem-open-weight-license` (`LICENSE.md`) |
| Mistral 5 Flash *(422B-A24B)* | Mistral AI ([`mistralai`](https://huggingface.co/mistralai)) | [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (~241 GiB — 74 MoE layers × 256 MXFP4 experts, 30L Pixtral ViT, native MTP, Tekken tokenizer) | MXFP4 routed experts, BF16 dense/attention/head (2-NUMA RAM offload on 96 GB) | `mistral-5-ecosystem-open-weight-license` (`LICENSE.md`) |
| Muse Glimmer 1.5 *(30B Dense NVFP4)* | Meta ([`meta-models`](https://huggingface.co/meta-models)) | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (~17 GiB — 52 layers: 39 SWA-2K + 13 Global NoPE GQA, 50L ViT-G/14) + [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (~1.8 GiB — 2-block DFlash-2 drafter) | NVFP4 W4A4/W4A16 backbone, BF16 vision & DFlash-2 drafter, 1M dynamic paged KV | See model card (`LICENSE`) |
| Qwen4-35B-A3B-NVFP4 *(recommended)* | Qwen / RadixArk | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (~44 GB — 40 layers, 256 NVFP4 experts/layer, layer-1 FP8 PLE table, updated native MTP, vision encoder, tokenizer; single checkpoint, no extra drafter needed) | ModelOpt NVFP4 routed experts, FP8 PLE, BF16 dense/attention/HC/KV (optional INT8 `proj` decode copies) | Apache-2.0 |
| Qwen4-35B-A3B-FP8 | Qwen ([`Qwen`](https://huggingface.co/Qwen)) | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (~56 GB — 40 layers, 256 FP8 experts/layer, layer-1 FP8 PLE table, MTP, vision encoder, tokenizer) | original: block-128 FP8 routed experts, FP8 PLE, BF16 dense (optional INT8 `proj` decode copies) | Apache-2.0 |
| Tencent Hy4 Flash | Tencent ([`tencent`](https://huggingface.co/tencent)) | [`tencent/Hy4-flash-FP8`](https://huggingface.co/tencent/Hy4-flash-FP8) (~268 GB — backbone, 4 Engram layers, ViT vision encoder, DFly2 drafter) | FP8 checkpoint; optional MSE MXFP4 routed experts (default on, 73.5 GiB NVMe cache) + FP4/FP8 sparse KV | Tencent Hy License |
| DeepSeek-V4.1-Flash | DeepSeek ([`deepseek-ai`](https://huggingface.co/deepseek-ai)) | [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) — everything: experts, dense weights, Engram tables, MTP layer, vision encoder, tokenizer and chat encoding | original: MXFP4 routed experts, FP8 dense, Engram tables | MIT |
| GLM-5.3-Flash | Z.ai ([`zai-org`](https://huggingface.co/zai-org)) | [`nvidia/GLM-5.3-Flash-NVFP4`](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) (NVIDIA ModelOpt quantization of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash)) + Z.ai's own FP8 tensors from `zai-org/GLM-5.3-Flash` (DSA attention projections, shared experts, MTP experts — `scripts/glm-fetch-fp8.py`) | NVFP4 routed experts, BF16 vision encoder · FP8 (Z.ai tensors) | NVFP4 release: MIT · Z.ai release: see its model card |
| Qwen3.8-Flash-Next | Qwen ([`Qwen`](https://huggingface.co/Qwen)) | [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) (NVIDIA ModelOpt quantization of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)) | NVFP4 | NVIDIA Open Model License; the base model's Qwen Community License 1.0 (both named on the model card) |
| Qwen3.8-27B | Qwen ([`Qwen`](https://huggingface.co/Qwen)) | [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) (base [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)) + the DFlash2 drafter [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) | NVFP4 (compressed-tensors; FP8 `lm_head`) · drafter BF16 | Apache-2.0 (NVFP4 release, base model and drafter) |

| Gemma 4 12B (voice chat) | Google ([`google`](https://huggingface.co/google)) | `google/gemma-4-12B-it-qat-w4a16-ct` + the MTP assistant `google/gemma-4-12B-it-qat-q4_0-unquantized-assistant` (text and images; the audio projection is not loaded) | int4 group 32 (compressed-tensors, quantization-aware trained) · assistant BF16 | Apache-2.0 |
| Qwen3-ASR 1.7B | Qwen ([`Qwen`](https://huggingface.co/Qwen)) | `Qwen/Qwen3-ASR-1.7B` | BF16 | Apache-2.0 |
| Qwen3-TTS 12 Hz 1.7B CustomVoice | Qwen ([`Qwen`](https://huggingface.co/Qwen)) | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (speech tokenizer included) | BF16 | Apache-2.0 |
| Karpo Decision 31B NVFP4 (System One decision) | MachinePulse ([`MachinePulseAI`](https://huggingface.co/MachinePulseAI)) | `MachinePulseAI/karpo-decision-31B-NVFP4` (Gemma 4 31B-it + 27L ViT + 255-way FP32 readout) | NVFP4 W4A4 (`compressed-tensors`, SmoothQuant 0.5) · vision BF16 · readout FP32 | Apache-2.0 + Gemma 4 |

## Requirements (short version)

- NVIDIA Blackwell GPU with `sm_120a` (RTX PRO 6000 Blackwell, RTX 50 series); 96 GB was used for development.
- x86-64 CPU with AVX2/FMA/F16C, ideally with many memory channels (CPU experts are memory-bandwidth bound).
- RAM: DeepSeek ~480 GB resident in RAM mode (512 GB installed is comfortable), ~300 GB in SSD mode (384 GB installed);
  GLM ~385 GB (358 GiB) resident after start, growing with open conversations; Qwen3.8-Flash-Next ~200 GB; Qwen3.8-27B 17–27 GB;
  plus headroom.
- Fast local NVMe for the checkpoint: ~510 GB (DeepSeek), ~200 GB (GLM: ~191 GB NVFP4 checkpoint + Z.ai FP8 tensors).
- Linux, Docker and the NVIDIA Container Toolkit.

Details and what is measured vs. estimated: [docs/requirements.md](docs/requirements.md).

### RTX PRO 6000 Blackwell Linux host notes

On Linux with the NVIDIA open kernel modules (`580+` branches), Blackwell workstation GPUs can hit `Xid 79 (GPU has fallen off the bus)` / `Xid 154 (Node Reboot Required)` on sharp idle-to-compute transitions (`P8 180 MHz` to peak boost; tracked upstream under NVIDIA bug `6426268` and `NVIDIA/open-gpu-kernel-modules` `#1151` / `#1495`). Recovery requires a cold power cycle. To avoid `P8` drop-offs and boost spikes on 24/7 servers:

- Disable runtime dynamic power management (`options nvidia NVreg_DynamicPowerManagement=0x00` in `/etc/modprobe.d/` and rebuild initramfs) and PCIe ASPM (`pcie_aspm=off` on the kernel command line).
- Keep persistence mode enabled (`nvidia-smi -pm 1`) and bound the SM clock range at boot (for example, `nvidia-smi -i 0 -pl 450` and `nvidia-smi -i 0 -lgc 1800,2600`; memory clock stays at `13,365 MHz`).
- Measured on DeepSeek-V4.1-Flash (`bench_chat.py`, greedy): `450 W` + `-lgc 1800,2600` showed no throughput loss vs. `600 W` unlocked (`c1 85.7` · `c2 107.9` · `c4 123.0` · `c8 172.2` · `c16 172.2 tok/s`; long-prompt TTFT `4.82 / 5.64 / 4.55 s` for `17.2K / 42.8K / 56.0K` tokens, compared with `600 W` unlocked `83.1 / 102.8 / 117.3 / 167.0 / 170.6 tok/s`).

Step-by-step host commands and persistence setup: [docs/install.md](docs/install.md#rtx-pro-6000-blackwell-linux-stability-settings).

## Quick start

```bash
git clone https://github.com/yepapa-nest/eke-hive.git && cd eke-hive
# 1. Get the checkpoint (~510 GB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash --local-dir /models/DeepSeek-V4.1-Flash
export HIVE_CKPT=/models/DeepSeek-V4.1-Flash
# 2. Build the image and the engine (no GPU needed for this step)
docker build -t eke-hive:latest -f docker/Dockerfile .
scripts/build.sh
# 3. One-time preparation (exports the Engram hash constants)
scripts/prepare.sh
# 4. Start (daemon + API server on :8430); ready when the log prints "[hived] ready in"
scripts/hive-start.sh
tail -f run/logs/hived.log
# 5. Use it
curl -s localhost:8430/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"hive","messages":[{"role":"user","content":"Hello!"}]}'
```

For **Mistral 5 Nano (95B-A7B)** and **Mistral 5 Flash (422B-A24B)** (`scripts/build.sh` builds `hived_ml5` alongside `hived`, `hived_qwen`, `hived_hy4`, and `hived_glm`; no `prepare.sh`):

```bash
# Mistral 5 Nano (~59 GB, 100% VRAM resident on 96 GB — recommended R4 mixed MXFP8 + INT8 lm_head + Q4 draft, ~55.8 GiB VRAM)
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /models/NemoChonk-Nano-95B-A7B-Preview
HIVE_MODEL=ml5-nano HIVE_VRAM_GB=96 HIVE_ML5_TRUNK_MXFP8=2 HIVE_ML5_LM_HEAD_INT8=1 HIVE_ML5_DRAFT_HEAD_Q4=1 \
  HIVE_CKPT=/models/NemoChonk-Nano-95B-A7B-Preview scripts/hive-start.sh

# Or Mistral 5 Flash (~241 GB, 96 GB GPU + ~452 GB 2-NUMA host RAM hybrid)
huggingface-cli download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir /models/NemoChonk-Flash-422B-A24B-Preview
HIVE_MODEL=ml5-flash HIVE_VRAM_GB=96 HIVE_CKPT=/models/NemoChonk-Flash-422B-A24B-Preview scripts/hive-start.sh
```

Full benchmarks (450 W / 350 W / lossless BF16 / R6 batched DSA + verify CUDA graph), SM120 prefill/vision kernels, async delta checkpointing, and quality tables: [docs/ml5.md](docs/ml5.md).

For **Muse Glimmer 1.5 (30B Dense NVFP4 + DFlash-2)** (`scripts/build.sh` builds `hived_glimmer`; `22.8 GiB` VRAM, `0.7 GiB` RAM, `19.1 s` cold start, `1M` dynamic paged KV):

```bash
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir /models/Muse-Glimmer-1.5-30B-NVFP4-assistant
HIVE_MODEL=glimmer HIVE_VRAM_GB=96 HIVE_CKPT=/models/Muse-Glimmer-1.5-30B-NVFP4 \
  HIVE_GLIMMER_DFLASH_DIR=/models/Muse-Glimmer-1.5-30B-NVFP4-assistant scripts/hive-start.sh
```

Full R1–R3 SM120 kernel optimizations, Hybrid SpecInfer+Sequoia tree verification, in-place 15 ms restore, and quality tables: [docs/glimmer.md](docs/glimmer.md).

For Qwen4-35B-A3B (**NVFP4 recommended** — single checkpoint with updated native MTP, ~44 GB; `scripts/build.sh` builds `hived_qwen` alongside `hived`, `hived_hy4`, and `hived_glm`; no `prepare.sh`):

```bash
# Recommended: NVFP4 + updated native MTP (~44 GB, ~34 GiB VRAM on 96 GB with 1M BF16 KV)
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir /models/Qwen4-35B-A3B-NVFP4
HIVE_MODEL=qwen4 HIVE_VRAM_GB=96 HIVE_CKPT=/models/Qwen4-35B-A3B-NVFP4 scripts/hive-start.sh

# Or original FP8 (~56 GB, ~47 GiB VRAM on 96 GB — also supports HIVE_VRAM_GB=32 / 16 / 8)
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 --local-dir /models/Qwen4-35B-A3B-FP8
HIVE_MODEL=qwen4 HIVE_VRAM_GB=96 HIVE_CKPT=/models/Qwen4-35B-A3B-FP8 scripts/hive-start.sh
```

For Tencent Hy4 Flash (`scripts/build.sh` builds `hived_hy4` alongside `hived` and `hived_glm`; no `prepare.sh`):

```bash
huggingface-cli download tencent/Hy4-flash-FP8 --local-dir /models/Hy4-flash-FP8
# 96 GB (100% MXFP4 VRAM + 1M FP4 KV + CUDA Graph + FUSED3) — or HIVE_VRAM_GB=32 / 16
HIVE_MODEL=hy4 HIVE_VRAM_GB=96 HIVE_CKPT=/models/Hy4-flash-FP8 \
  HIVE_HY4_MXFP4_CACHE=/out/hy4-mxfp4-experts.bin scripts/hive-start.sh
```

See [docs/hy4.md](docs/hy4.md) for 96 / 32 / 16 GB measurements, quality benchmarks, and DeepSeek-V4.1-Flash comparisons.

For GLM-5.3-Flash (same image and build — `scripts/build.sh` builds both `hived` and `hived_glm`; no `prepare.sh`):

```bash
huggingface-cli download nvidia/GLM-5.3-Flash-NVFP4 --local-dir /models/GLM-5.3-Flash-NVFP4
python3 scripts/glm-fetch-fp8.py /models/GLM-5.3-Flash-zai-fp8 --mtp-experts   # Z.ai FP8 tensors (HIVE_GLM_FP8_DIR)
HIVE_CKPT=/models/GLM-5.3-Flash-NVFP4 scripts/hive-start.sh
```

The launcher sees a GLM checkpoint, starts `hived_glm` and uses `config/glm.env` (`HIVE_CONFIG=config/glm.env` also works);
see [docs/glm.md](docs/glm.md#quick-start).

For **Karpo Decision 31B NVFP4** (System One `/v1/systemone` multimodal decision engine — co-resides on `:8442` beside `Qwen4-35B-A3B` in `23.4 GiB` VRAM for `16,384` tokens; single-stream `12,002 tok/s` vs official PyTorch+Triton 8-client packed `9,007 tok/s` on the same RTX PRO 6000):

```bash
huggingface-cli download MachinePulseAI/karpo-decision-31B-NVFP4 --local-dir /models/karpo-decision-31B-NVFP4
HIVE_CKPT=/models/karpo-decision-31B-NVFP4 scripts/decision-start.sh --wait
```

Full benchmarks, official server comparison, and Decision Index tables: [docs/decision.md](docs/decision.md).

Full instructions, smaller-RAM (SSD) mode and running as a service: [docs/install.md](docs/install.md).

## Reasoning levels and budget

DeepSeek-V4.1-Flash thinks before it answers. Two request fields control it:

- `reasoning_effort` (or `reasoning.effort`): `none` turns thinking off; `minimal` 25,
  `low` 50, `medium`/`high` 75 (the default, the model's documented setting), `xhigh`/`max` 100, or any number 1–100.
  The number is the model's own effort scale, not a token count.
- `max_thinking_tokens` (alias `thinking_token_budget`): a hard cap. When the reasoning reaches N tokens the daemon
  inserts a short exit phrase (`HIVE_THINK_EXIT_TEXT`) and closes the thinking block, and the model writes its
  answer from what it has. Uncapped by default; a cap trades answer quality on hard questions for a bounded response
  time, so pick it per use (chat vs. batch jobs).
  After a cut a model may write the rest of its reasoning in front of a tool call; with `HIVE_CUT_LEAK_STRIP=1` such
  text is left out of what the model sees on later requests, so it is not copied into the next answers.
- Both are per request; nothing is restarted. Thinking text is returned as `reasoning_content` (streamed as it is
  generated), separate from the visible answer.

Details: [docs/configuration.md](docs/configuration.md#http-request-fields). GLM-5.3-Flash always thinks and has three levels
(low, high, max — unset means high): [docs/glm.md](docs/glm.md#thinking).

## Documentation

| | |
| --- | --- |
| [docs/install.md](docs/install.md) | Install, build, start, stop, sleep/wake, SSD mode, monitoring |
| [docs/build.md](docs/build.md) | Building from source, tests and the CPU-only test suite |
| [docs/configuration.md](docs/configuration.md) | Every option and environment switch, with the measurement behind its default |
| [docs/litellm.md](docs/litellm.md) | Running Eke Hive behind LiteLLM (or another OpenAI-compatible gateway): config, thinking fields, timeouts, sleep |
| [docs/architecture.md](docs/architecture.md) | How the engine is put together |
| [docs/performance.md](docs/performance.md) | The optimisation history of both models, step by step, including what was measured and dropped |
| [docs/benchmarks.md](docs/benchmarks.md) | The real-chat benchmark behind the headline numbers, both models |
| [docs/validation.md](docs/validation.md) | How correctness is checked (oracle, kernel bit-exact tests, quality suite) |
| [docs/limitations.md](docs/limitations.md) | Known limitations |
| [docs/ml5.md](docs/ml5.md) | The Mistral Large 5 family (`hived_ml5`): Mistral 5 Nano (95B-A7B) & Flash (422B-A24B), R6 batched DSA & verify CUDA graph, SM120 prefill/vision TC kernels, async delta checkpointing, benchmarks and quality tables |
| [docs/glimmer.md](docs/glimmer.md) | The Muse Glimmer 1.5 family (`hived_glimmer`): 30B Dense NVFP4 + DFlash-2 + 50L ViT-G/14, Hybrid SpecInfer+Sequoia tree verify, 15 ms in-place 503K restore, R1–R3 benchmarks and quality tables |
| [docs/dflash-distill.md](docs/dflash-distill.md) | Offline lossless DFlash-2 distillation toolkit (`tools/dflash_distill/` + `glimmer_distill_capture`): BF16-native adaptation, bounded `TV+JS` speculative loss, Korean distilled artifact & A/B benchmarks |
| [docs/rag.md](docs/rag.md) | Model-agnostic Local Hybrid RAG platform (`tools/rag/` + `scripts/hive-rag-start.sh`): zero-VRAM CPU multilingual reranker, multi-shard SQLite FTS5 hot-mount, Markdown/Git indexer |
| [docs/hy4.md](docs/hy4.md) | The Tencent Hy4 Flash family: MXFP4 100% VRAM & 32/16 GB offload, 1M FP4 KV, CUDA graphs, benchmarks and DeepSeek comparison |
| [docs/glm.md](docs/glm.md) | The GLM-5.3-Flash family: setup, correctness, performance and its switches |
| [docs/qwen.md](docs/qwen.md) | The Qwen3.8-Flash-Next family: model layout, routing with a partial expert cache, PLE in RAM or on the SSD, its switches |
| [docs/q27.md](docs/q27.md) | The Qwen3.8-27B family: CPU and GPU daemons, DFlash2 speculation, placement and the KV tier under a VRAM budget, its switches |
| [docs/vram-footprint.md](docs/vram-footprint.md) | Where the VRAM goes per family and card size |
| [docs/gemma.md](docs/gemma.md) | Gemma 4 12B for voice chat: int4 GEMV, paged fp8 KV with sliding-window release, Frozen-KV MTP, measurements |
| [docs/qasr.md](docs/qasr.md) · [validation](docs/qasr-validation-20261018.md) | Qwen3-ASR 1.7B: `/generate` server, engine library, accuracy and latency against the reference server |
| [docs/qtts.md](docs/qtts.md) · [validation](docs/qtts-validation-20261018.md) | Qwen3-TTS 1.7B: streaming `/ws/speak` server, engine library, first-chunk latency and quality |
| [docs/decision.md](docs/decision.md) | Karpo Decision 31B NVFP4: native SM120 NVFP4 W4A4 + FlashAttention v2 System One (`/v1/systemone`) engine, official PyTorch+Triton comparison, Decision Index quality, and Qwen4 co-residency |

## Status

Eke Hive is a dedicated engine for nine models (Mistral 5 Nano, Mistral 5 Flash, Muse Glimmer 1.5, Qwen4-35B-A3B, Tencent Hy4 Flash, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Qwen3.8-27B), a voice set (Gemma 4 12B,
Qwen3-ASR, Qwen3-TTS), and a co-resident System One decision engine (Karpo Decision 31B NVFP4) on one machine type that we own, put
together from the parts we had. It is shared as-is: it works for us every day, and the documentation says exactly what was
and was not measured. Other models and other GPUs are not planned; faster memory and PCIe would help most.

## License

MIT — see [LICENSE](LICENSE). Third-party material (DeepSeek reference code, GLM-5.3-Flash, nlohmann/json, the llama.cpp
nvfp4 dot-product technique) and its licenses are listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights are not part
of this repository and are distributed by their publishers (Mistral AI, Meta, DeepSeek, Z.ai, NVIDIA, Qwen, Tencent, Unsloth, Z Lab) under their own licenses —
see [Model sources](#model-sources).
