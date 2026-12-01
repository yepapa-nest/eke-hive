// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// HIVE_DECODE_MXTC (default on; "0" = off) — SM120 native MXFP8 tensor-core decode GEMV (M <= 16):
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//   Replaces the CUDA-core scalar-fmaf a2_gemv_kernel (which hits 66 KB SMEM / 1-block/SM and M-serial scalar decode at M=8)
//   and the legacy v1 gemv_bs_kernel on E.wkv (157.3 MB/step) and M0.main_proj (78.6 MB/step).
//   Numeric contract: lossless MXFP8 math (exact same E4M3 activations + E4M3 weights + UE8M0/32 block scales as the reference
//   and prefill gemm_mx); only the FP32 accumulation order differs from scalar warp_dot.
//   Out-of-envelope shapes return false so callers fall back cleanly.
#pragma once
#include <cstdint>

#include "hive/common.h"

namespace hive::k {

bool decode_mxtc_on();       // default on unless HIVE_DECODE_MXTC=0
void decode_mxtc_force(int f);  // tests only: -1 env, 0 off, 1 on

// Pre-quantized A[M, K] (e4m3 + ue8m0/32) x B[N, K]^T (e4m3 + ue8m0/32) -> C[M, N] bf16 (M <= 16, K % 128 == 0, N % 8 == 0).
bool mxtc_gemv(const uint8_t* aq, const uint8_t* as, const uint8_t* B, const uint8_t* sb, int M, int N, int K, bf16* C, cudaStream_t st);

// bf16 A -> act_quant_fp8(aq_tmp, as_tmp) -> mxtc_gemv -> C bf16.
bool mxtc_gemv_quantin(const bf16* A, int K, const uint8_t* B, const uint8_t* sb, int M, int N, bf16* C, uint8_t* aq_tmp, uint8_t* as_tmp,
                       cudaStream_t st);

// Weight-only MXFP8 x BF16, without activation quantization loss. Each 32-column activation block is split into two exact E4M3
// terms; blocks that cannot be represented exactly use BF16 MMA with weights expanded in registers. Only accumulation order changes.
// C or Cf (exactly one non-null) selects BF16 / FP32 output. lda / ldc are element strides. Optional weight_rows[N] gathers rows
// in place (e.g. a draft vocabulary). M=1..16, K%128=0, N%8=0. Caller-owned scratch; no allocation, host synchronization or global toggle.
// The caller owns its family toggle. Returns false before launching for unsupported shapes / alignments.
size_t mxtc_w8a16_workspace_bytes(int M, int K);
bool mxtc_gemv_bf16in(const bf16* A, int lda, const uint8_t* B, const uint8_t* sb, int M, int N, int K,
                       bf16* C, float* Cf, int ldc, void* scratch, size_t scratch_bytes, cudaStream_t st, const int32_t* weight_rows = nullptr);

// q_b (+RoPE) + quantized qrn side output (side_q, side_s must be non-null; positions = pos[m * pos_stride]).
bool mxtc_qb(const bf16* qrn, int K, const uint8_t* B, const uint8_t* sb, int M, int N, int D, int rd, const float2* freqs, const int32_t* pos,
             int pos_stride, bf16* q, uint8_t* side_q, uint8_t* side_s, cudaStream_t st);

// q_a (+last-block RMSNorm -> qrn) + q_b (+RoPE) using xq_tmp/xs_tmp and qrq/qrs.
bool mxtc_q_proj(const bf16* xn, int K, const uint8_t* wqa, const uint8_t* sqa, int Nqa, const bf16* q_norm, float eps, const uint8_t* wqb,
                 const uint8_t* sqb, int H, int D, int rd, const float2* freqs, const int32_t* pos, int M, bf16* qr, bf16* qrn, bf16* q,
                 uint8_t* xq_tmp, uint8_t* xs_tmp, uint8_t* qrq, uint8_t* qrs, int* counter, cudaStream_t st);

// Shared experts: xn -> xq/xs -> fused w1||w3 + SwiGLU -> y -> yq_tmp/ys_tmp -> w2 -> float* acc.
bool mxtc_shared_experts(const bf16* xn, int K, const uint8_t* w1, const uint8_t* s1, const uint8_t* w3, const uint8_t* s3, const uint8_t* w2,
                         const uint8_t* s2, int M, int I, float limit, bf16* y, uint8_t* xq, uint8_t* xs, uint8_t* yq_tmp, uint8_t* ys_tmp,
                         float* acc, cudaStream_t st);

}  // namespace hive::k
