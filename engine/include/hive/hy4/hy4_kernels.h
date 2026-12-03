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

// ---- Linear dispatch (BF16 streaming GEMV/cuBLAS or FP8 block-128 PTX GEMV/dequant+GEMM) ----
// `dequant_tmp`: device scratch >= max(N*K)*2 bytes when `M > 16` and `W.is_fp8`.
void hy4_linear(const Hy4Linear& W, const bf16* x, int M, bf16* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);
// Streaming BF16 GEMV for small decode/verify batches (`M <= 8`, falls back to cuBLAS when `M > 8` or unaligned).
// Optional `bias [N]` is fused on the epilogue when non-null.
void hy4_bf16_gemv(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st,
                   const bf16* bias = nullptr);
// Accumulating BF16 GEMV: `y = x @ W^T + y` (`M <= 8` streaming kernel, cuBLAS otherwise).
void hy4_bf16_gemv_acc(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st);
// FP32-output BF16 GEMV (for `lm_head`, `M <= 8` streaming kernel, cuBLAS otherwise).
void hy4_bf16_gemv_f32out(const bf16* x, const bf16* W, float* y, int M, int N, int K, Blas& blas, cudaStream_t st);
// Fused Gate + Up + plain SiLU-mul GEMV: `out = silu(x @ W_gate^T) * (x @ W_up^T)` (`M <= 8` fused, cuBLAS+silu otherwise).
void hy4_bf16_gu_silu_gemv(const bf16* x, const bf16* W_gate, const bf16* W_up, bf16* out,
                           bf16* tmp_gate, bf16* tmp_up, int M, int N, int K, Blas& blas, cudaStream_t st);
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

// `streams[m, s, d] = bf16(streams[m, s, d].float() + post[m, s] * sub_out[m, d].float())`
void hy4_ihc_post_add(bf16* streams, const float* post_f32, const bf16* sub_out, int M, int H, cudaStream_t st);

// Final 4-stream collapse (`model.hc_head`): `out = bf16(sum_s pre[s] * streams[s])`
void hy4_ihc_head(const bf16* streams, const Hy4HcHeadWeights& head, int M, int H, float rms_eps, float hc_eps,
                  float* flat_f32, float* mixes_f32, bf16* out_bf16, Blas& blas, cudaStream_t st);

// ---- Engram GPU ops (eps = FLT_EPSILON = 1.1920929e-7f) ----
// Per-head RMSNorm over [M, 16, 96] using per-head weights [16, 96] -> contiguous [M, 1536] BF16.
void hy4_engram_per_head_norm(const bf16* gathered, const bf16* w_16x96, bf16* out_1536, int M, cudaStream_t st);

// Add bias [N] to every row of [M, N] BF16 in-place.
void hy4_add_bias_inplace(bf16* x, const bf16* bias, int M, int N, cudaStream_t st);

// Compute Engram gates per stream c=0..3, unified_rmsnorm(v) * pre_gamma, and add masked output to `streams [M, 4, H]`.
// `keys_4` is [4, M, H] (output of key_projs[c] + bias), `val` is [M, H] (output of value_proj + bias).
void hy4_engram_gate_add(bf16* streams, const bf16* keys_4, const bf16* val, const Hy4EngramLayerWeights& ew,
                         const uint8_t* engram_mask_d, int M, int H, cudaStream_t st);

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
// Batched strided BF16 add: `out[m*out_stride + i] = a[m*a_stride + i] + b[m*b_stride + i]`.
void hy4_add_bf16_strided(const bf16* a, int a_stride, const bf16* b, int b_stride, bf16* out, int out_stride, int M, int H, cudaStream_t st);
// Single-row argmax of FP32 logits `[V]` -> `out_idx[0]`.
void hy4_argmax_f32(const float* logits, int V, int32_t* out_idx, cudaStream_t st);
// DFly confidence head: `out_logit[m] = dot(h[m], w) + b[0]` (raw logit matching mtp_gate.h logit buckets).
void hy4_dfly_confidence(const bf16* h, const bf16* w, const bf16* b, float* out_logit, int H, cudaStream_t st, int M = 1);

}  // namespace hive::hy4
