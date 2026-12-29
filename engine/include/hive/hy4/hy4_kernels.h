// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// CUDA elementwise, iHC, Engram, M-RoPE, Router, and Linear dispatch kernels for Hy4 Flash.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/hy4/hy4_model.h"

namespace hive::hy4 {

// ---- Linear dispatch (BF16 streaming GEMV/cuBLAS or FP8 block-128 PTX GEMV/TC/dequant+GEMM) ----
// `dequant_tmp`: device scratch >= max(N*K)*2 bytes when `M > 16` and `W.is_fp8`.
void hy4_linear(const Hy4Linear& W, const bf16* x, int M, bf16* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Single-quantized triple projection sharing input `x` (e.g. attention linear_gate, q_a, kv_a on SM120 FP8 prefill).
void hy4_linear_triple(const Hy4Linear& W1, const Hy4Linear& W2, const Hy4Linear& W3, const bf16* x, int M,
                       bf16* y1, bf16* y2, bf16* y3, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Fused `y = (attn_out * sigmoid(gate)) @ W^T` (fuses sigmoid gate directly into SM120 FP8 activation quantizer on prefill).
void hy4_linear_gated_sigmoid(const Hy4Linear& W, bf16* attn_out, const bf16* gate, int M, bf16* y,
                              Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Single-quantized MoE `routed_down` + shared expert `gate`/`up` + SiLU-mul sharing input `x` on SM120 FP8 prefill.
void hy4_fp8_routed_down_and_shared_gu(const Hy4Linear& W_rd, const Hy4Linear& W_sg, const Hy4Linear& W_su,
                                       const bf16* x, int M, bf16* y_rd, bf16* y_mid, bf16* g_buf, bf16* u_buf,
                                       Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Accumulating linear dispatch: `y = x @ W^T + y` (supports BF16 or FP8 block-128).
void hy4_linear_acc(const Hy4Linear& W, const bf16* x, int M, bf16* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Accumulating linear dispatch reading FP32 `x_f32` directly (rounds to BF16 in-register for small M; supports BF16 or FP8).
void hy4_linear_f32in_acc(const Hy4Linear& W, const float* x_f32, int M, bf16* y, bf16* tmp_bf16,
                          Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// FP32-output linear dispatch (supports BF16 or FP8 block-128, e.g. DFly2.1 private FP8 lm_head or quantized lm_head).
void hy4_linear_f32out(const Hy4Linear& W, const bf16* x, int M, float* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// On-device 1-step BF16 -> FP8 E4M3 block-128 quantization (matches checkpoint FP8 block-128 scale layout).
void hy4_quant_bf16_to_fp8_b128(const bf16* src, int N, int K, uint8_t* w_out, float* s_out, cudaStream_t st);
// Streaming BF16 GEMV for small decode/verify batches (`M <= 8`, falls back to cuBLAS when `M > 8` or unaligned).
// Optional `bias [N]` is fused on the epilogue when non-null.
void hy4_bf16_gemv(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st,
                   const bf16* bias = nullptr);
// Accumulating BF16 GEMV: `y = x @ W^T + y` (`M <= 8` streaming kernel, cuBLAS otherwise).
void hy4_bf16_gemv_acc(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st);
// Accumulating BF16 GEMV reading FP32 `x_f32` directly (rounds inputs to BF16 in-register, eliminating separate f32->bf16 launch).
void hy4_bf16_gemv_f32in_acc(const float* x_f32, const bf16* W, bf16* y, int M, int N, int K,
                             bf16* tmp_bf16, Blas& blas, cudaStream_t st);
// FP32-output BF16 GEMV (for `lm_head`, `M <= 8` streaming kernel, cuBLAS otherwise).
void hy4_bf16_gemv_f32out(const bf16* x, const bf16* W, float* y, int M, int N, int K, Blas& blas, cudaStream_t st);
// Fused Gate + Up + plain SiLU-mul GEMV: `out = silu(x @ W_gate^T) * (x @ W_up^T)` (`M <= 8` fused, cuBLAS+silu otherwise).
void hy4_bf16_gu_silu_gemv(const bf16* x, const bf16* W_gate, const bf16* W_up, bf16* out,
                           bf16* tmp_gate, bf16* tmp_up, int M, int N, int K, Blas& blas, cudaStream_t st);
// Fused FP8 (or BF16) Gate + Up + plain SiLU-mul GEMV for DFly2/2.1 MLPs (`M <= 8` fused, fallback otherwise).
void hy4_fp8_gu_silu_gemv(const bf16* x, const Hy4Linear& W_gate, const Hy4Linear& W_up, bf16* out,
                          bf16* tmp_gate, bf16* tmp_up, int M, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Fused absorbed MLA Q projection (`M <= 8`): splits `q_b [M, H, 256]` into `q_pe [M, H, 64]` and computes `q_abs = q_nope @ w_uk`.
void hy4_q_abs_gemv(const bf16* q_b, const bf16* w_uk, int M, int n_heads, bf16* q_pe, bf16* q_abs, cudaStream_t st);
// Fused absorbed MLA O projection + sigmoid gate (`M <= 8`): `attn_out = (o_lat @ w_uv^T) * sigmoid(gate)`.
void hy4_o_v_gated_gemv(const bf16* o_lat, const bf16* w_uv, const bf16* gate, int M, int n_heads,
                        bf16* attn_out, cudaStream_t st);
// Fast vectorized PTX FP8 E4M3 block-128 -> BF16 dequantization.
void hy4_fp8_dequant(const hive::glm::Fp8BMat& W, bf16* out, cudaStream_t st);

// ---- RMSNorm (configurable eps: 1e-5f for backbone, FLT_EPSILON=1.1920929e-7f for Engram) ----
void hy4_rmsnorm(const bf16* x, const bf16* w, bf16* y, int M, int D, float eps, cudaStream_t st);
void hy4_rmsnorm_f32w(const float* x, const float* w, float* y, int M, int D, float eps, cudaStream_t st);

// ---- iHC (Identity Hyper-Connections, strictly FP32, no Sinkhorn) ----
// Expand initial embeddings [M, H] -> 4 identical streams [M, 4, H].
void hy4_ihc_expand(const bf16* emb, bf16* streams, int M, int H, cudaStream_t st);

// Compute `flat = streams.float()`, `mixes = linear(flat, fn) * rsqrt(mean(flat^2) + rms_eps)`,
// `pre = sigmoid(mixes[0..3] * scale[0] + base[0..3]) + hc_eps`,
// `post = magnitude * sigmoid(mixes[4..7] * scale[1] + base[4..7]) + hc_eps`,
// `out = bf16(sum_s pre[s] * streams[s])`.
// `flat_f32` [M, 4*H] and `mixes_f32` [M, 8] are caller-provided scratch buffers.
// The fused kernel behind hy4_ihc_pre (aligned inputs, H % 4 == 0). `pipelined` issues four iterations' loads together;
// the output bytes do not depend on it.
void hy4_ihc_pre_fused(const bf16* streams, const Hy4HcWeights& hc, int M, int H, float rms_eps, float hc_eps, float magnitude,
                       float* post_f32, bf16* out_bf16, bool pipelined, cudaStream_t st);
void hy4_ihc_pre(const bf16* streams, const Hy4HcWeights& hc, int M, int H, float rms_eps, float hc_eps, float magnitude,
                 float* flat_f32, float* mixes_f32, float* post_f32, bf16* out_bf16, Blas& blas, cudaStream_t st);
// Fused iHC pre-combine + RMSNorm (multi-block K-split for small M, single-pass for large M; zero sub_in_d round trip).
void hy4_ihc_pre_rmsnorm(const bf16* streams, const Hy4HcWeights& hc, const bf16* norm_w, int M, int H,
                         float rms_eps, float hc_eps, float magnitude, float* flat_f32, float* mixes_f32,
                         float* post_f32, bf16* out_bf16, Blas& blas, cudaStream_t st);

// `streams[m, s, d] = bf16(streams[m, s, d].float() + post[m, s] * sub_out[m, d].float())`
void hy4_ihc_post_add(bf16* streams, const float* post_f32, const bf16* sub_out, int M, int H, cudaStream_t st);
// Fused RMSNorm(sub_out, norm_w) + iHC post-add directly into `streams [M, 4, H]` (eliminates separate rmsnorm + sub_out write).
void hy4_rmsnorm_ihc_post_add(bf16* streams, const float* post_f32, const bf16* sub_out, const bf16* norm_w,
                              int M, int H, float rms_eps, cudaStream_t st);

// Final 4-stream collapse (`model.hc_head`): `out = bf16(sum_s pre[s] * streams[s])`
void hy4_ihc_head(const bf16* streams, const Hy4HcHeadWeights& head, int M, int H, float rms_eps, float hc_eps,
                  float* flat_f32, float* mixes_f32, bf16* out_bf16, Blas& blas, cudaStream_t st);
// Fused `model.hc_head` + final `model.norm` RMSNorm.
void hy4_ihc_head_rmsnorm(const bf16* streams, const Hy4HcHeadWeights& head, const bf16* norm_w, int M, int H,
                          float rms_eps, float hc_eps, float* flat_f32, float* mixes_f32, bf16* out_bf16,
                          Blas& blas, cudaStream_t st);

// ---- Engram GPU ops (eps = FLT_EPSILON = 1.1920929e-7f) ----
// Per-head RMSNorm over [M, 16, 96] using per-head weights [16, 96] -> contiguous [M, 1536] BF16.
void hy4_engram_per_head_norm(const bf16* gathered, const bf16* w_16x96, bf16* out_1536, int M, cudaStream_t st);
// Fused GPU UVA hash + pinned host table gather + per-head RMSNorm (zero host sync, CUDA-graph safe!).
// `t0_d`, `t1_d`, `t2_d` are int32 [M] token IDs on device. Writes `normed_out [M, 1536]` BF16 and `mask_out [M]` uint8.
void hy4_engram_uva_gather_norm(const Hy4EngramLayerWeights& ew, const int32_t* t0_d, const int32_t* t1_d,
                                const int32_t* t2_d, int M, int vocab, bf16* normed_out, uint8_t* mask_out,
                                cudaStream_t st);

// Add bias [N] to every row of [M, N] BF16 in-place.
void hy4_add_bias_inplace(bf16* x, const bf16* bias, int M, int N, cudaStream_t st);

// Fused 5-projection Engram value + 4-stream key projection with biases (`M <= 8` single GEMV launch, fallback otherwise).
// `normed_in` is [M, E_dim], `val_out` is [M, H], `keys4_out` is [4, M, H].
void hy4_engram_kv_proj(const bf16* normed_in, const Hy4EngramLayerWeights& ew,
                        bf16* val_out, bf16* keys4_out, int M, int H, int E_dim,
                        Blas& blas, cudaStream_t st);

// Compute Engram gates per stream c=0..3, unified_rmsnorm(v) * pre_gamma, and add masked output to `streams [M, 4, H]`.
// `keys_4` is [4, M, H] (output of key_projs[c] + bias), `val` is [M, H] (output of value_proj + bias).
void hy4_engram_gate_add(bf16* streams, const bf16* keys_4, const bf16* val, const Hy4EngramLayerWeights& ew,
                         const uint8_t* engram_mask_d, int M, int H, cudaStream_t st);

// Scoped opt-in for fusing `out_f32_dev` zeroing directly into `Hy4Experts::decode_layer_gpu_direct`'s grouping kernel
// (eliminating 41 separate `cudaMemsetAsync` nodes per decode/verify step while keeping `Hy4Experts::decode_layer` additive).
struct Hy4DirectZeroScope {
  bool prev;
  explicit Hy4DirectZeroScope(bool enable = true) noexcept;
  ~Hy4DirectZeroScope() noexcept;
  Hy4DirectZeroScope(const Hy4DirectZeroScope&) = delete;
  Hy4DirectZeroScope& operator=(const Hy4DirectZeroScope&) = delete;
};
bool hy4_direct_zero_active() noexcept;

// ---- 3D Interleaved M-RoPE (mrope_section = [12, 10, 10], FP64 trig rounded to FP32) ----
// Exactly the original coefficients, [M, sec0+sec1+sec2] float2(cos, sin).
// pos_stride=12 selects the first position of each four-token indexer group.
void hy4_mrope_coefficients(const int32_t* pos_3d, int M, int pos_stride, float rope_theta,
                            int sec0, int sec1, int sec2, float2* out, cudaStream_t st);
// Rotates trailing `rot_dim=64` channels of strided Q [M, n_heads, head_stride] (starting at offset `rot_off`)
// and optionally K [M, 1, k_stride] (starting at `k_rot_off`, if `k != nullptr`) in-place.
// `pos_3d` is int32 [M, 3] = (T, H, W) per token.
void hy4_mrope_inplace(bf16* q, int q_heads, int q_head_stride, int q_rot_off,
                       bf16* k, int k_stride, int k_rot_off,
                       const int32_t* pos_3d, int M, float rope_theta,
                       int sec0, int sec1, int sec2, cudaStream_t st, const float2* coefficients = nullptr);

// Answer-span penalty, called only for requests with a nonzero row penalty.
void hy4_mask_logits(float* logits, int rows, int vocab, const float* penalties,
                      const int32_t* ids, int n_ids, cudaStream_t st);
// Fused 5-list answer-span penalty: each `packed_ids[i]` encodes `(slot_bits_5 << 24) | token_id_24`
// over unique token IDs across slots 0..4; `penalties` has shape `[5, rows]`.
void hy4_mask_logits_packed(float* logits, int rows, int vocab, const float* penalties,
                            const uint32_t* packed_ids, int n_packed, uint32_t active_mask, cudaStream_t st);
// Sparse per-row presence/frequency penalty directly on device logits (`RtHasRowPenalty`).
void hy4_apply_penalties(float* logits, int rows, int vocab,
                         const int32_t* row_off_d, const int32_t* tok_ids_d, const float* pen_vals_d,
                         cudaStream_t st);

// ---- Gated MLA output gating: `attn_out [M, D] *= sigmoid(gate [M, D])` ----
void hy4_sigmoid_gate_mul(bf16* attn_out, const bf16* gate, int M, int D, cudaStream_t st);

// ---- Dense / Shared MLP SwiGLU (plain, no clamp) ----
void hy4_silu_mul(const bf16* gate, const bf16* up, bf16* out, int M, int I, cudaStream_t st);

// ---- Add two BF16 tensors: `out = a + b` ----
void hy4_add_bf16(const bf16* a, const bf16* b, bf16* out, int n, cudaStream_t st);
void hy4_f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t st);
void hy4_bf16_to_f32(const bf16* in, float* out, int n, cudaStream_t st);
void hy4_embed_lookup(const bf16* table, const int32_t* ids, bf16* out, int M, int H, cudaStream_t st);

// ---- LatentMoE Router (FP32 sigmoid + e_score_correction_bias, top-16, norm + routed_scaling_factor) ----
// Direct BF16-input x FP32-weight GEMV -> FP32 logits for decode/verify (M <= 32), bypassing bf16_to_f32 + cuBLAS FP32.
void hy4_router_gemv(const bf16* x_bf16, const float* router_w_f32, float* logits_f32, int M, int E, int H, cudaStream_t st);
// `logits_f32` is [M, E] (computed via hy4_router_gemv or cuBLAS FP32 gemm against router_w).
// Optional `resident_mask_d` [E] + `cache_prior` > 0 biases non-top-2 choices toward VRAM-resident experts.
void hy4_router_topk(const float* logits_f32, const float* bias_f32, int M, int E, int K, float scaling,
                     int32_t* topk_ids_d, float* topk_w_d, cudaStream_t st,
                     const uint8_t* resident_mask_d = nullptr, float cache_prior = 0.0f);

// ---- MLA layout & fused split helpers ----
// Split `q_b [M, n_heads, 256]` into head-major `q_nope_hm [n_heads, M, 192]` and row-major `q_pe_mh [M, n_heads, 64]`.
void hy4_split_q_b(const bf16* q_b, int M, int n_heads, bf16* q_nope_hm, bf16* q_pe_mh, cudaStream_t st);
// Extract ONLY `q_pe_mh [M, n_heads, 64]` from `q_b [M, n_heads, 256]` (used with zero-transpose strided GEMM for q_abs).
void hy4_extract_q_pe(const bf16* q_b, int M, int n_heads, bf16* q_pe_mh, cudaStream_t st);
// Fast 128-bit GPU content digest over device buffer `[data_d, nbytes)` (~10 us for 12.5 MB 1080p patches).
void hy4_hash128_dev(const void* data_d, size_t nbytes, uint64_t seed, uint64_t out_h[2], cudaStream_t st);
// Transpose `[H, M, D]` <-> `[M, H, D]` (used for batched cuBLAS absorbed MLA projections).
void hy4_transpose_hm_to_mh(const bf16* in_hm, bf16* out_mh, int H, int M, int D, cudaStream_t st);
void hy4_transpose_mh_to_hm(const bf16* in_mh, bf16* out_hm, int M, int H, int D, cudaStream_t st);
// Split `kv_a [M, 576]` into `kv_c = rmsnorm(kv_a[:, :512], w, eps)` and `k_pe = kv_a[:, 512:]`.
void hy4_split_kv_a_norm(const bf16* kv_a, const bf16* kv_a_norm_w, bf16* kv_c, bf16* k_pe, int M, float rms_eps, cudaStream_t st);

// ---- DFly2 small helpers ----
// `cat_2h = [rmsnorm(a, wa), rmsnorm(b, wb)]` (single row, dim H -> 2*H).
void hy4_rmsnorm_concat2(const bf16* a, const bf16* wa, const bf16* b, const bf16* wb, bf16* cat_2h, int H, float rms_eps, cudaStream_t st);
// Batched strided `cat_2h[m] = [rmsnorm(a + m*a_stride, wa), rmsnorm(b + m*b_stride, wb)]` (`M` rows -> `[M, 2*H]`).
void hy4_rmsnorm_concat2_batch(const bf16* a, int a_stride, const bf16* wa,
                               const bf16* b, int b_stride, const bf16* wb,
                               bf16* cat_2h, int M, int H, float rms_eps, cudaStream_t st);
// `dst[i] = bf16(dst[i].float() + gate[i].float() * fused[i].float())` (single row, dim H).
void hy4_gated_residual_add(bf16* dst, const bf16* gate, const bf16* fused, int H, cudaStream_t st);
// Batched strided gated residual add: `dst[m*dst_stride + i] += gate[i] * fused[m*H + i]`.
void hy4_gated_residual_add_strided(bf16* dst, int dst_stride, const bf16* gate, const bf16* fused, int M, int H, cudaStream_t st);
// DFly2.1 fuse012: single-launch gated residual add to slots 0, 1, 2 of every sequence block (`S` seqs, block width `Q`).
void hy4_dfly_fuse012_add(bf16* blocks, int S, int Q, int H, const bf16* gate0, const bf16* gate1,
                          const bf16* gate2, const bf16* fused, cudaStream_t st);
// Batched strided BF16 add: `out[m*out_stride + i] = a[m*a_stride + i] + b[m*b_stride + i]`.
void hy4_add_bf16_strided(const bf16* a, int a_stride, const bf16* b, int b_stride, bf16* out, int out_stride, int M, int H, cudaStream_t st);
// Single-row argmax of FP32 logits `[V]` -> `out_idx[0]`.
void hy4_argmax_f32(const float* logits, int V, int32_t* out_idx, cudaStream_t st);
// DFly confidence head: `out_logit[m] = dot(h[m], w) + b[0]` (raw logit matching mtp_gate.h logit buckets).
void hy4_dfly_confidence(const bf16* h, const bf16* w, const bf16* b, float* out_logit, int H, cudaStream_t st, int M = 1);
// DFly2.1 confidence head with logit-correction low-rank vector: `dot(h[m], w[0..H-1]) + dot(lc_low[m], w[H..H+R-1]) + b[0]`.
void hy4_dfly_confidence_lc(const bf16* h, int h_stride, const bf16* lc_low, const bf16* w, const bf16* b,
                            float* out_logit, int H, int R, int M, cudaStream_t st);

// ---- Native INT4 uint4b8 group-128 linear ops (DFly2.1 logit_correction) ----
// Fused INT4 Gate + Up + plain SiLU-mul GEMV: `out [M, N] = silu(x @ Wg^T) * (x @ Wu^T)` (`M <= 8`).
void hy4_int4_gu_silu_gemv(const bf16* x, const Hy4Int4Linear& Wg, const Hy4Int4Linear& Wu,
                           int M, bf16* out, cudaStream_t st);
// INT4 GEMV with optional scalar multiplier (`slot_scale[slot_idx]`): `out [M, N] = (x @ W^T) * scale`.
void hy4_int4_gemv_scaled(const bf16* x, const Hy4Int4Linear& W, int M, const float* slot_scale_d,
                          int slot_idx, bf16* out, cudaStream_t st);
// Fused INT4 low-rank out_proj (`K = 128`, `N = V`) added in-place to FP32 `logits [M, V]`:
//   `logits[m, n] += dot(x[m], W[n])`.
void hy4_int4_out_proj_add(const bf16* x, const Hy4Int4Linear& W, int M, float* logits_inout, cudaStream_t st);
// Fused INT4 low-rank out_proj (`K = 128`, `N = V`) + base_logits add + greedy argmax (zero logits DRAM write/re-read).
// `blk_val_ws` and `blk_idx_ws` each hold `M * ceil(N / 256)` elements.
void hy4_int4_out_proj_add_argmax(const bf16* x, const Hy4Int4Linear& W, int M, const float* base_logits,
                                  int32_t* argmax_out, float* blk_val_ws, int32_t* blk_idx_ws, cudaStream_t st);
// Fused INT4 low-rank out_proj (`K = 128`, `N = V`) + in-place add to `logits_inout` + exact row argmax & max
// (eliminates `sc_argmax_part/final` full-vocab read pass during sampled drafting).
void hy4_int4_out_proj_add_write_max(const bf16* x, const Hy4Int4Linear& W, int M, float* logits_inout,
                                     int32_t* argmax_out, float* max_out,
                                     float* blk_val_ws, int32_t* blk_idx_ws, cudaStream_t st);
// Fused INT4 low-rank out_proj (`K = 128`, `N = V`) + shared `base_logits [V]` add + exact sorted top-16 `(ids, logits)`
// across `M <= 4` parent branches (reads `W` and `base_logits` once, zero DRAM logit writes).
// `blk_val_ws` and `blk_idx_ws` each hold at least `M * ceil(N / 256) * 8` elements.
void hy4_int4_out_proj_branch_top16(const bf16* x, const Hy4Int4Linear& W, int M, const float* base_logits,
                                    int32_t* out_ids16, float* out_vals16,
                                    float* blk_val_ws, int32_t* blk_idx_ws, cudaStream_t st);
// Copy `M` (`1` or `2`) top-16 rows into `hist_ids/hist_vals` at `out_slot`, and pick `next_prev_tok_d[0]` on GPU
// (argmax when `inv_temp <= 0`, or exact 16-way softmax CDF draw using `u_d[step]` when `inv_temp > 0`).
void hy4_tree_spine_pick(const int32_t* top_ids16, const float* top_vals16, int M,
                         float inv_temp, const double* u_d, int step, int out_slot,
                         int32_t* hist_ids, float* hist_vals,
                         int32_t* chosen_idx_d, int32_t* next_prev_tok_d, cudaStream_t st);

// DFly2 / DFly2.1 CUDA-graphed sampled draft draw (`S` blocks x 1 warp, `NC == 64`):
// Sorts top-64 candidates from `sample_cands_fast` by probability descending, applies `top_k`, `min_p`, `top_p` cuts,
// re-sorts kept tokens by token id ascending (`hive::spec::Dist::kept`), draws `argmax_out[step*S + s]` using pre-drawn
// uniform `params_u[step*S + s]`, and writes exact `{mx, argmax_id, keep, out_ids, out_probs}` for lossless verification.
void hy4_dfly_sample_draw(const int32_t* s_next, const float* s_mx, const float* s_sum,
                          const int32_t* s_idx, const float* s_val, const int32_t* s_fb,
                          const float* params_it, const float* params_top_p, const float* params_min_p,
                          const int32_t* params_top_k, const double* params_u,
                          int S, int NC, int step,
                          int32_t* argmax_out, float* out_mx, int32_t* out_argmax_id, int32_t* out_keep,
                          int32_t* out_ids, float* out_probs, cudaStream_t st);

}  // namespace hive::hy4
