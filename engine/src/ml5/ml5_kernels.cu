// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/ml5/ml5_kernels.h"
#include "hive/ml5/ml5_experts.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "hive/cublas_ops.h"
#include "hive/glm/mxfp8.h"
#include "hive/kernels.h"
#include "hive/model_kernels.h"
#include "hive/qwen/fn_gemv.h"
#include "hive/warp_reduce.cuh"

namespace hive::ml5 {

namespace {

__device__ __forceinline__ float sigmoidf_dev(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t ld_stream_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void bf16x8_to_f32(uint4 v, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
  f[4] = __uint_as_float(v.z << 16);
  f[5] = __uint_as_float(v.z & 0xFFFF0000u);
  f[6] = __uint_as_float(v.w << 16);
  f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 f32x8_to_bf16_u4(const float (&f)[8]) {
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

__device__ __forceinline__ void e2m1x8_to_f32(uint32_t word, float (&w)[8]) {
  const __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(word & 0xFFu), __NV_E2M1);
  const __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 8) & 0xFFu), __NV_E2M1);
  const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 16) & 0xFFu), __NV_E2M1);
  const __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((word >> 24) & 0xFFu), __NV_E2M1);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  w[0] = f0.x;
  w[1] = f0.y;
  w[2] = f1.x;
  w[3] = f1.y;
  w[4] = f2.x;
  w[5] = f2.y;
  w[6] = f3.x;
  w[7] = f3.y;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  v = (threadIdx.x < nwarps) ? sm[threadIdx.x] : 0.0f;
  if (warp == 0) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  }
  return v;
}

__global__ void wide_init_k(const bf16* __restrict__ x, bf16* __restrict__ streams, int M, int D, int S) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)M * D;
  if (idx >= total) return;
  const int m = (int)(idx / D);
  const int d = (int)(idx % D);
  const bf16 v = x[idx];
  bf16* dst = streams + ((int64_t)m * S) * D + d;
  for (int s = 0; s < S; ++s) dst[(int64_t)s * D] = v;
}

// Zero-stack shared-memory Wide Residual Read + RMSNorm (supports D <= 6144 in 12 KiB SMEM, 0B local stack).
__global__ void wide_read_rmsnorm_k(const bf16* __restrict__ streams,
                                    const float* __restrict__ read_logit,
                                    const bf16* __restrict__ w_norm,
                                    float eps, int D, int S,
                                    bf16* __restrict__ out) {
  constexpr int kMaxSmemD = 6144;
  __shared__ float sf[8];
  __shared__ bf16 sm_mix[kMaxSmemD];
  if (threadIdx.x < S) {
    sf[threadIdx.x] = bf2f(f2bf(sigmoidf_dev(read_logit[threadIdx.x])));
  }
  __syncthreads();

  const int m = blockIdx.x;
  const bf16* row = streams + (int64_t)m * S * D;
  const bool use_smem = (D <= kMaxSmemD);

  float sum2 = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc = fmaf(sf[s], bf2f(row[(int64_t)s * D + d]), acc);
    const bf16 mb = f2bf(acc);
    if (use_smem) sm_mix[d] = mb;
    const float mix = bf2f(mb);
    sum2 = fmaf(mix, mix, sum2);
  }
  sum2 = block_reduce_sum(sum2);
  __shared__ float rstd_s;
  if (threadIdx.x == 0) rstd_s = rsqrtf(sum2 / (float)D + eps);
  __syncthreads();
  const float rstd = rstd_s;

  bf16* dst = out + (int64_t)m * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float mix;
    if (use_smem) {
      mix = bf2f(sm_mix[d]);
    } else {
      float acc = 0.0f;
      for (int s = 0; s < S; ++s) acc = fmaf(sf[s], bf2f(row[(int64_t)s * D + d]), acc);
      mix = bf2f(f2bf(acc));
    }
    dst[d] = f2bf(mix * rstd * bf2f(w_norm[d]));
  }
}

__global__ void wide_write_k(bf16* __restrict__ streams,
                             const bf16* __restrict__ update,
                             const bf16* __restrict__ extra_update,
                             const float* __restrict__ write_logit,
                             const float* __restrict__ retention_logit,
                             float max_forget, int M, int D, int S) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = (int64_t)M * D;
  if (idx >= total) return;
  const int m = (int)(idx / D);
  const int d = (int)(idx % D);
  float u = bf2f(update[idx]);
  if (extra_update) u += bf2f(extra_update[idx]);
  bf16* row = streams + (int64_t)m * S * D + d;
  for (int s = 0; s < S; ++s) {
    const float w = 2.0f * sigmoidf_dev(write_logit[s]);
    const float ret = fmaf(sigmoidf_dev(-retention_logit[s]), -max_forget, 1.0f);
    const float x = bf2f(row[(int64_t)s * D]);
    row[(int64_t)s * D] = f2bf(fmaf(u, w, x * ret));
  }
}

// Zero-stack Fused Wide Residual write + 1 or 2 RMSNorm reads in 1 pass (12-24 KiB SMEM, 0B local stack).
template <bool READ2>
__global__ void wide_write_read_rmsnorm_k(bf16* __restrict__ streams,
                                          const bf16* __restrict__ update,
                                          const bf16* __restrict__ extra_update,
                                          const float* __restrict__ write_logit,
                                          const float* __restrict__ retention_logit,
                                          float max_forget,
                                          const float* __restrict__ read_logit1,
                                          const bf16* __restrict__ w_norm1,
                                          bf16* __restrict__ out1,
                                          const float* __restrict__ read_logit2,
                                          const bf16* __restrict__ w_norm2,
                                          bf16* __restrict__ out2,
                                          float eps, int D, int S) {
  constexpr int kMaxSmemD = 6144;
  __shared__ float sw[8], sret[8], sr1[8], sr2[8];
  __shared__ bf16 sm_mix1[kMaxSmemD];
  __shared__ bf16 sm_mix2[READ2 ? kMaxSmemD : 1];
  if (threadIdx.x < S) {
    const int s = threadIdx.x;
    sw[s] = 2.0f * sigmoidf_dev(write_logit[s]);
    sret[s] = fmaf(sigmoidf_dev(-retention_logit[s]), -max_forget, 1.0f);
    sr1[s] = bf2f(f2bf(sigmoidf_dev(read_logit1[s])));
    if constexpr (READ2) {
      sr2[s] = bf2f(f2bf(sigmoidf_dev(read_logit2[s])));
    }
  }
  __syncthreads();

  const int m = blockIdx.x;
  bf16* row = streams + (int64_t)m * S * D;
  const bf16* u1_row = update + (int64_t)m * D;
  const bf16* u2_row = extra_update ? (extra_update + (int64_t)m * D) : nullptr;
  const bool use_smem = (D <= kMaxSmemD);

  float sum2_1 = 0.0f;
  float sum2_2 = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float u = bf2f(u1_row[d]);
    if (u2_row) u += bf2f(u2_row[d]);
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    for (int s = 0; s < S; ++s) {
      const float x_old = bf2f(row[(int64_t)s * D + d]);
      const bf16 x_new_bf = f2bf(fmaf(u, sw[s], x_old * sret[s]));
      row[(int64_t)s * D + d] = x_new_bf;
      const float x_new = bf2f(x_new_bf);
      acc1 = fmaf(sr1[s], x_new, acc1);
      if constexpr (READ2) {
        acc2 = fmaf(sr2[s], x_new, acc2);
      }
    }
    const bf16 m1b = f2bf(acc1);
    if (use_smem) sm_mix1[d] = m1b;
    const float m1 = bf2f(m1b);
    sum2_1 = fmaf(m1, m1, sum2_1);
    if constexpr (READ2) {
      const bf16 m2b = f2bf(acc2);
      if (use_smem) sm_mix2[d] = m2b;
      const float m2 = bf2f(m2b);
      sum2_2 = fmaf(m2, m2, sum2_2);
    }
  }

  sum2_1 = block_reduce_sum(sum2_1);
  __shared__ float rstd1_s, rstd2_s;
  if (threadIdx.x == 0) rstd1_s = rsqrtf(sum2_1 / (float)D + eps);
  if constexpr (READ2) {
    __syncthreads();
    sum2_2 = block_reduce_sum(sum2_2);
    if (threadIdx.x == 0) rstd2_s = rsqrtf(sum2_2 / (float)D + eps);
  }
  __syncthreads();
  const float rstd1 = rstd1_s;
  const float rstd2 = READ2 ? rstd2_s : 0.0f;

  bf16* dst1 = out1 + (int64_t)m * D;
  bf16* dst2 = READ2 ? (out2 + (int64_t)m * D) : nullptr;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    if (use_smem) {
      dst1[d] = f2bf(bf2f(sm_mix1[d]) * rstd1 * bf2f(w_norm1[d]));
      if constexpr (READ2) {
        dst2[d] = f2bf(bf2f(sm_mix2[d]) * rstd2 * bf2f(w_norm2[d]));
      }
    } else {
      float acc1 = 0.0f, acc2 = 0.0f;
      for (int s = 0; s < S; ++s) {
        const float xv = bf2f(row[(int64_t)s * D + d]);
        acc1 = fmaf(sr1[s], xv, acc1);
        if constexpr (READ2) acc2 = fmaf(sr2[s], xv, acc2);
      }
      dst1[d] = f2bf(bf2f(f2bf(acc1)) * rstd1 * bf2f(w_norm1[d]));
      if constexpr (READ2) dst2[d] = f2bf(bf2f(f2bf(acc2)) * rstd2 * bf2f(w_norm2[d]));
    }
  }
}

// Vectorized uint4 (8x BF16) Wide Residual Read + RMSNorm (D % 8 == 0, D <= 6144, 0B local stack).
__global__ void wide_read_rmsnorm_vec8_k(const bf16* __restrict__ streams,
                                         const float* __restrict__ read_logit,
                                         const bf16* __restrict__ w_norm,
                                         float eps, int D, int S,
                                         bf16* __restrict__ out) {
  constexpr int kMaxSmemD8 = 768;  // 6144 / 8
  __shared__ float sf[8];
  __shared__ uint4 sm_mix[kMaxSmemD8];
  if (threadIdx.x < S) {
    sf[threadIdx.x] = bf2f(f2bf(sigmoidf_dev(read_logit[threadIdx.x])));
  }
  __syncthreads();

  const int m = blockIdx.x;
  const int D8 = D >> 3;
  const uint4* row = reinterpret_cast<const uint4*>(streams + (int64_t)m * S * D);

  float sum2 = 0.0f;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      float xv[8];
      bf16x8_to_f32(row[(int64_t)s * D8 + i], xv);
      const float g = sf[s];
      #pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = fmaf(g, xv[k], acc[k]);
    }
    const uint4 mb = f32x8_to_bf16_u4(acc);
    sm_mix[i] = mb;
    float mf[8];
    bf16x8_to_f32(mb, mf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum2 = fmaf(mf[k], mf[k], sum2);
  }
  sum2 = block_reduce_sum(sum2);
  __shared__ float rstd_s;
  if (threadIdx.x == 0) rstd_s = rsqrtf(sum2 / (float)D + eps);
  __syncthreads();
  const float rstd = rstd_s;

  const uint4* wn8 = reinterpret_cast<const uint4*>(w_norm);
  uint4* dst8 = reinterpret_cast<uint4*>(out + (int64_t)m * D);
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    float mf[8], wf[8], of[8];
    bf16x8_to_f32(sm_mix[i], mf);
    bf16x8_to_f32(__ldg(wn8 + i), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = mf[k] * rstd * wf[k];
    dst8[i] = f32x8_to_bf16_u4(of);
  }
}

// Vectorized uint4 (8x BF16) Fused Wide Residual write + 1 or 2 RMSNorm reads (D % 8 == 0, D <= 6144).
template <bool READ2>
__global__ void wide_write_read_rmsnorm_vec8_k(bf16* __restrict__ streams,
                                               const bf16* __restrict__ update,
                                               const bf16* __restrict__ extra_update,
                                               const float* __restrict__ write_logit,
                                               const float* __restrict__ retention_logit,
                                               float max_forget,
                                               const float* __restrict__ read_logit1,
                                               const bf16* __restrict__ w_norm1,
                                               bf16* __restrict__ out1,
                                               const float* __restrict__ read_logit2,
                                               const bf16* __restrict__ w_norm2,
                                               bf16* __restrict__ out2,
                                               float eps, int D, int S) {
  constexpr int kMaxSmemD8 = 768;
  __shared__ float sw[8], sret[8], sr1[8], sr2[8];
  __shared__ uint4 sm_mix1[kMaxSmemD8];
  __shared__ uint4 sm_mix2[READ2 ? kMaxSmemD8 : 1];
  if (threadIdx.x < S) {
    const int s = threadIdx.x;
    sw[s] = 2.0f * sigmoidf_dev(write_logit[s]);
    sret[s] = fmaf(sigmoidf_dev(-retention_logit[s]), -max_forget, 1.0f);
    sr1[s] = bf2f(f2bf(sigmoidf_dev(read_logit1[s])));
    if constexpr (READ2) {
      sr2[s] = bf2f(f2bf(sigmoidf_dev(read_logit2[s])));
    }
  }
  __syncthreads();

  const int m = blockIdx.x;
  const int D8 = D >> 3;
  uint4* row = reinterpret_cast<uint4*>(streams + (int64_t)m * S * D);
  const uint4* u1_row = reinterpret_cast<const uint4*>(update + (int64_t)m * D);
  const uint4* u2_row = extra_update ? reinterpret_cast<const uint4*>(extra_update + (int64_t)m * D) : nullptr;

  float sum2_1 = 0.0f;
  float sum2_2 = 0.0f;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    float uf[8];
    bf16x8_to_f32(__ldg(u1_row + i), uf);
    if (u2_row) {
      float u2f[8];
      bf16x8_to_f32(__ldg(u2_row + i), u2f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) uf[k] += u2f[k];
    }
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      float xo[8], xn[8];
      bf16x8_to_f32(row[(int64_t)s * D8 + i], xo);
      const float ws = sw[s], rs = sret[s], g1 = sr1[s], g2 = READ2 ? sr2[s] : 0.f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = fmaf(uf[k], ws, xo[k] * rs);
      const uint4 xnb = f32x8_to_bf16_u4(xn);
      row[(int64_t)s * D8 + i] = xnb;
      bf16x8_to_f32(xnb, xn);
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc1[k] = fmaf(g1, xn[k], acc1[k]);
        if constexpr (READ2) acc2[k] = fmaf(g2, xn[k], acc2[k]);
      }
    }
    const uint4 m1b = f32x8_to_bf16_u4(acc1);
    sm_mix1[i] = m1b;
    float m1f[8];
    bf16x8_to_f32(m1b, m1f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum2_1 = fmaf(m1f[k], m1f[k], sum2_1);
    if constexpr (READ2) {
      const uint4 m2b = f32x8_to_bf16_u4(acc2);
      sm_mix2[i] = m2b;
      float m2f[8];
      bf16x8_to_f32(m2b, m2f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) sum2_2 = fmaf(m2f[k], m2f[k], sum2_2);
    }
  }

  sum2_1 = block_reduce_sum(sum2_1);
  __shared__ float rstd1_s, rstd2_s;
  if (threadIdx.x == 0) rstd1_s = rsqrtf(sum2_1 / (float)D + eps);
  if constexpr (READ2) {
    __syncthreads();
    sum2_2 = block_reduce_sum(sum2_2);
    if (threadIdx.x == 0) rstd2_s = rsqrtf(sum2_2 / (float)D + eps);
  }
  __syncthreads();
  const float rstd1 = rstd1_s;
  const float rstd2 = READ2 ? rstd2_s : 0.0f;

  const uint4* wn1 = reinterpret_cast<const uint4*>(w_norm1);
  const uint4* wn2 = READ2 ? reinterpret_cast<const uint4*>(w_norm2) : nullptr;
  uint4* dst1 = reinterpret_cast<uint4*>(out1 + (int64_t)m * D);
  uint4* dst2 = READ2 ? reinterpret_cast<uint4*>(out2 + (int64_t)m * D) : nullptr;
  for (int i = threadIdx.x; i < D8; i += blockDim.x) {
    float mf[8], wf[8], of[8];
    bf16x8_to_f32(sm_mix1[i], mf);
    bf16x8_to_f32(__ldg(wn1 + i), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = mf[k] * rstd1 * wf[k];
    dst1[i] = f32x8_to_bf16_u4(of);
    if constexpr (READ2) {
      bf16x8_to_f32(sm_mix2[i], mf);
      bf16x8_to_f32(__ldg(wn2 + i), wf);
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = mf[k] * rstd2 * wf[k];
      dst2[i] = f32x8_to_bf16_u4(of);
    }
  }
}

// Fast Nano D=3072, S=3 register-resident single-barrier Wide Residual & Norm kernels (256 threads = 8 warps,
// tid in 0..255 holds i0=tid and tid < 128 also holds i1=tid+256 in registers -> 100% bit-identical reduction tree to 8-warp vec8!).
__device__ __forceinline__ float reduce8w_sum(float v, int warp, int lane, float* s_red) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  if (lane == 0) s_red[warp] = v;
  __syncthreads();
  float tot = (lane < 8) ? s_red[lane] : 0.0f;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, d);
  return __shfl_sync(0xFFFFFFFFu, tot, 0);
}

__global__ void __launch_bounds__(256, 4)
wide_read_rmsnorm_d3072_s3_k(const bf16* __restrict__ streams,
                             const float* __restrict__ read_logit,
                             const bf16* __restrict__ w_norm,
                             float eps, bf16* __restrict__ out) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const bool has_hi = (tid < 128);
  const int hi = tid + 256;

  float rl = (lane < 3) ? bf2f(f2bf(sigmoidf_dev(__ldg(read_logit + lane)))) : 0.0f;
  const float g0 = __shfl_sync(0xFFFFFFFFu, rl, 0);
  const float g1 = __shfl_sync(0xFFFFFFFFu, rl, 1);
  const float g2 = __shfl_sync(0xFFFFFFFFu, rl, 2);

  const uint4* row = reinterpret_cast<const uint4*>(streams + (int64_t)m * (3 * 3072));
  float mf0[8], mf1[8];
  float sum2 = 0.0f;
  {
    float x0[8], x1[8], x2[8], acc[8];
    bf16x8_to_f32(__ldg(row + 0 * 384 + tid), x0);
    bf16x8_to_f32(__ldg(row + 1 * 384 + tid), x1);
    bf16x8_to_f32(__ldg(row + 2 * 384 + tid), x2);
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = fmaf(g2, x2[k], fmaf(g1, x1[k], g0 * x0[k]));
    bf16x8_to_f32(f32x8_to_bf16_u4(acc), mf0);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum2 = fmaf(mf0[k], mf0[k], sum2);
  }
  if (has_hi) {
    float x0[8], x1[8], x2[8], acc[8];
    bf16x8_to_f32(__ldg(row + 0 * 384 + hi), x0);
    bf16x8_to_f32(__ldg(row + 1 * 384 + hi), x1);
    bf16x8_to_f32(__ldg(row + 2 * 384 + hi), x2);
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = fmaf(g2, x2[k], fmaf(g1, x1[k], g0 * x0[k]));
    bf16x8_to_f32(f32x8_to_bf16_u4(acc), mf1);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum2 = fmaf(mf1[k], mf1[k], sum2);
  }

  __shared__ float s_red[8];
  const float tot2 = reduce8w_sum(sum2, warp, lane, s_red);
  const float rstd = rsqrtf(tot2 * (1.0f / 3072.0f) + eps);

  const uint4* wn = reinterpret_cast<const uint4*>(w_norm);
  uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)m * 3072);
  {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn + tid), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = mf0[k] * rstd * wf[k];
    dst[tid] = f32x8_to_bf16_u4(of);
  }
  if (has_hi) {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn + hi), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = mf1[k] * rstd * wf[k];
    dst[hi] = f32x8_to_bf16_u4(of);
  }
}

template <bool READ2>
__global__ void __launch_bounds__(256, 4)
wide_init_read_rmsnorm_d3072_s3_k(const bf16* __restrict__ x,
                                  bf16* __restrict__ streams,
                                  const float* __restrict__ read_logit1,
                                  const bf16* __restrict__ w_norm1,
                                  bf16* __restrict__ out1,
                                  const float* __restrict__ read_logit2,
                                  const bf16* __restrict__ w_norm2,
                                  bf16* __restrict__ out2,
                                  float eps) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const bool has_hi = (tid < 128);
  const int hi = tid + 256;

  float rl1 = (lane < 3) ? bf2f(f2bf(sigmoidf_dev(__ldg(read_logit1 + lane)))) : 0.0f;
  const float g10 = __shfl_sync(0xFFFFFFFFu, rl1, 0);
  const float g11 = __shfl_sync(0xFFFFFFFFu, rl1, 1);
  const float g12 = __shfl_sync(0xFFFFFFFFu, rl1, 2);
  float g20 = 0.0f, g21 = 0.0f, g22 = 0.0f;
  if constexpr (READ2) {
    float rl2 = (lane < 3) ? bf2f(f2bf(sigmoidf_dev(__ldg(read_logit2 + lane)))) : 0.0f;
    g20 = __shfl_sync(0xFFFFFFFFu, rl2, 0);
    g21 = __shfl_sync(0xFFFFFFFFu, rl2, 1);
    g22 = __shfl_sync(0xFFFFFFFFu, rl2, 2);
  }

  const uint4* xrow = reinterpret_cast<const uint4*>(x + (int64_t)m * 3072);
  uint4* row = reinterpret_cast<uint4*>(streams + (int64_t)m * (3 * 3072));
  float m1f0[8], m1f1[8], m2f0[8], m2f1[8];
  float sum2_1 = 0.0f, sum2_2 = 0.0f;

  auto proc = [&](int idx, float (&o1)[8], float (&o2)[8]) {
    const uint4 xv = __ldg(xrow + idx);
    row[0 * 384 + idx] = xv;
    row[1 * 384 + idx] = xv;
    row[2 * 384 + idx] = xv;
    float xf[8], acc1[8], acc2[8];
    bf16x8_to_f32(xv, xf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      acc1[k] = fmaf(g12, xf[k], fmaf(g11, xf[k], g10 * xf[k]));
      if constexpr (READ2) acc2[k] = fmaf(g22, xf[k], fmaf(g21, xf[k], g20 * xf[k]));
    }
    bf16x8_to_f32(f32x8_to_bf16_u4(acc1), o1);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum2_1 = fmaf(o1[k], o1[k], sum2_1);
    if constexpr (READ2) {
      bf16x8_to_f32(f32x8_to_bf16_u4(acc2), o2);
      #pragma unroll
      for (int k = 0; k < 8; ++k) sum2_2 = fmaf(o2[k], o2[k], sum2_2);
    }
  };
  proc(tid, m1f0, m2f0);
  if (has_hi) proc(hi, m1f1, m2f1);

  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum2_1 += __shfl_xor_sync(0xFFFFFFFFu, sum2_1, d);
    if constexpr (READ2) sum2_2 += __shfl_xor_sync(0xFFFFFFFFu, sum2_2, d);
  }
  __shared__ float s_red1[8];
  __shared__ float s_red2[READ2 ? 8 : 1];
  if (lane == 0) {
    s_red1[warp] = sum2_1;
    if constexpr (READ2) s_red2[warp] = sum2_2;
  }
  __syncthreads();

  float tot1 = (lane < 8) ? s_red1[lane] : 0.0f;
  float tot2 = (READ2 && lane < 8) ? s_red2[lane] : 0.0f;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    tot1 += __shfl_xor_sync(0xFFFFFFFFu, tot1, d);
    if constexpr (READ2) tot2 += __shfl_xor_sync(0xFFFFFFFFu, tot2, d);
  }
  const float rstd1 = rsqrtf(__shfl_sync(0xFFFFFFFFu, tot1, 0) * (1.0f / 3072.0f) + eps);
  const float rstd2 = READ2 ? rsqrtf(__shfl_sync(0xFFFFFFFFu, tot2, 0) * (1.0f / 3072.0f) + eps) : 0.0f;

  const uint4* wn1 = reinterpret_cast<const uint4*>(w_norm1);
  uint4* dst1 = reinterpret_cast<uint4*>(out1 + (int64_t)m * 3072);
  {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn1 + tid), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = m1f0[k] * rstd1 * wf[k];
    dst1[tid] = f32x8_to_bf16_u4(of);
  }
  if (has_hi) {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn1 + hi), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = m1f1[k] * rstd1 * wf[k];
    dst1[hi] = f32x8_to_bf16_u4(of);
  }
  if constexpr (READ2) {
    const uint4* wn2 = reinterpret_cast<const uint4*>(w_norm2);
    uint4* dst2 = reinterpret_cast<uint4*>(out2 + (int64_t)m * 3072);
    {
      float wf[8], of[8];
      bf16x8_to_f32(__ldg(wn2 + tid), wf);
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = m2f0[k] * rstd2 * wf[k];
      dst2[tid] = f32x8_to_bf16_u4(of);
    }
    if (has_hi) {
      float wf[8], of[8];
      bf16x8_to_f32(__ldg(wn2 + hi), wf);
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = m2f1[k] * rstd2 * wf[k];
      dst2[hi] = f32x8_to_bf16_u4(of);
    }
  }
}

template <bool READ2>
__global__ void __launch_bounds__(256, 3)
wide_write_read_rmsnorm_d3072_s3_k(bf16* __restrict__ streams,
                                   const bf16* __restrict__ update,
                                   const bf16* __restrict__ extra_update,
                                   const float* __restrict__ write_logit,
                                   const float* __restrict__ retention_logit,
                                   float max_forget,
                                   const float* __restrict__ read_logit1,
                                   const bf16* __restrict__ w_norm1,
                                   bf16* __restrict__ out1,
                                   const float* __restrict__ read_logit2,
                                   const bf16* __restrict__ w_norm2,
                                   bf16* __restrict__ out2,
                                   float eps) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const bool has_hi = (tid < 128);
  const int hi = tid + 256;

  float wl_v = 0.f, ret_v = 0.f, rl1_v = 0.f, rl2_v = 0.f;
  if (lane < 3) {
    wl_v = 2.0f * sigmoidf_dev(__ldg(write_logit + lane));
    ret_v = fmaf(sigmoidf_dev(-__ldg(retention_logit + lane)), -max_forget, 1.0f);
    rl1_v = bf2f(f2bf(sigmoidf_dev(__ldg(read_logit1 + lane))));
    if constexpr (READ2) rl2_v = bf2f(f2bf(sigmoidf_dev(__ldg(read_logit2 + lane))));
  }
  const float sw[3] = {__shfl_sync(0xFFFFFFFFu, wl_v, 0),
                       __shfl_sync(0xFFFFFFFFu, wl_v, 1),
                       __shfl_sync(0xFFFFFFFFu, wl_v, 2)};
  const float sret[3] = {__shfl_sync(0xFFFFFFFFu, ret_v, 0),
                         __shfl_sync(0xFFFFFFFFu, ret_v, 1),
                         __shfl_sync(0xFFFFFFFFu, ret_v, 2)};
  const float sr1[3] = {__shfl_sync(0xFFFFFFFFu, rl1_v, 0),
                        __shfl_sync(0xFFFFFFFFu, rl1_v, 1),
                        __shfl_sync(0xFFFFFFFFu, rl1_v, 2)};
  const float sr2[3] = {READ2 ? __shfl_sync(0xFFFFFFFFu, rl2_v, 0) : 0.f,
                        READ2 ? __shfl_sync(0xFFFFFFFFu, rl2_v, 1) : 0.f,
                        READ2 ? __shfl_sync(0xFFFFFFFFu, rl2_v, 2) : 0.f};

  uint4* row = reinterpret_cast<uint4*>(streams + (int64_t)m * (3 * 3072));
  const uint4* u1_row = reinterpret_cast<const uint4*>(update + (int64_t)m * 3072);
  const uint4* u2_row = extra_update ? reinterpret_cast<const uint4*>(extra_update + (int64_t)m * 3072) : nullptr;

  float m1f0[8], m1f1[8], m2f0[8], m2f1[8];
  float sum2_1 = 0.0f, sum2_2 = 0.0f;
  auto proc = [&](int idx, float (&o1)[8], float (&o2)[8]) {
    float uf[8];
    bf16x8_to_f32(__ldg(u1_row + idx), uf);
    if (u2_row) {
      float u2f[8];
      bf16x8_to_f32(__ldg(u2_row + idx), u2f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) uf[k] += u2f[k];
    }
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
      float xo[8], xn[8];
      bf16x8_to_f32(row[s * 384 + idx], xo);
      #pragma unroll
      for (int k = 0; k < 8; ++k) xn[k] = fmaf(uf[k], sw[s], xo[k] * sret[s]);
      const uint4 xnb = f32x8_to_bf16_u4(xn);
      row[s * 384 + idx] = xnb;
      bf16x8_to_f32(xnb, xn);
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc1[k] = fmaf(sr1[s], xn[k], acc1[k]);
        if constexpr (READ2) acc2[k] = fmaf(sr2[s], xn[k], acc2[k]);
      }
    }
    bf16x8_to_f32(f32x8_to_bf16_u4(acc1), o1);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum2_1 = fmaf(o1[k], o1[k], sum2_1);
    if constexpr (READ2) {
      bf16x8_to_f32(f32x8_to_bf16_u4(acc2), o2);
      #pragma unroll
      for (int k = 0; k < 8; ++k) sum2_2 = fmaf(o2[k], o2[k], sum2_2);
    }
  };
  proc(tid, m1f0, m2f0);
  if (has_hi) proc(hi, m1f1, m2f1);

  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    sum2_1 += __shfl_xor_sync(0xFFFFFFFFu, sum2_1, d);
    if constexpr (READ2) sum2_2 += __shfl_xor_sync(0xFFFFFFFFu, sum2_2, d);
  }
  __shared__ float s_red1[8];
  __shared__ float s_red2[READ2 ? 8 : 1];
  if (lane == 0) {
    s_red1[warp] = sum2_1;
    if constexpr (READ2) s_red2[warp] = sum2_2;
  }
  __syncthreads();

  float tot1 = (lane < 8) ? s_red1[lane] : 0.0f;
  float tot2 = (READ2 && lane < 8) ? s_red2[lane] : 0.0f;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    tot1 += __shfl_xor_sync(0xFFFFFFFFu, tot1, d);
    if constexpr (READ2) tot2 += __shfl_xor_sync(0xFFFFFFFFu, tot2, d);
  }
  const float rstd1 = rsqrtf(__shfl_sync(0xFFFFFFFFu, tot1, 0) * (1.0f / 3072.0f) + eps);
  const float rstd2 = READ2 ? rsqrtf(__shfl_sync(0xFFFFFFFFu, tot2, 0) * (1.0f / 3072.0f) + eps) : 0.0f;

  const uint4* wn1 = reinterpret_cast<const uint4*>(w_norm1);
  uint4* dst1 = reinterpret_cast<uint4*>(out1 + (int64_t)m * 3072);
  {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn1 + tid), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = m1f0[k] * rstd1 * wf[k];
    dst1[tid] = f32x8_to_bf16_u4(of);
  }
  if (has_hi) {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn1 + hi), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = m1f1[k] * rstd1 * wf[k];
    dst1[hi] = f32x8_to_bf16_u4(of);
  }
  if constexpr (READ2) {
    const uint4* wn2 = reinterpret_cast<const uint4*>(w_norm2);
    uint4* dst2 = reinterpret_cast<uint4*>(out2 + (int64_t)m * 3072);
    {
      float wf[8], of[8];
      bf16x8_to_f32(__ldg(wn2 + tid), wf);
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = m2f0[k] * rstd2 * wf[k];
      dst2[tid] = f32x8_to_bf16_u4(of);
    }
    if (has_hi) {
      float wf[8], of[8];
      bf16x8_to_f32(__ldg(wn2 + hi), wf);
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = m2f1[k] * rstd2 * wf[k];
      dst2[hi] = f32x8_to_bf16_u4(of);
    }
  }
}

__global__ void __launch_bounds__(256, 4)
layernorm_d3072_vec8_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                       const bf16* __restrict__ b, float eps, bf16* __restrict__ out) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const bool has_hi = (tid < 128);
  const int hi = tid + 256;

  const uint4* xrow = reinterpret_cast<const uint4*>(x + (int64_t)m * 3072);
  float xf0[8], xf1[8];
  bf16x8_to_f32(__ldg(xrow + tid), xf0);
  float sum = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) sum += xf0[k];
  if (has_hi) {
    bf16x8_to_f32(__ldg(xrow + hi), xf1);
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += xf1[k];
  }

  __shared__ float s_red[8];
  const float mean = reduce8w_sum(sum, warp, lane, s_red) * (1.0f / 3072.0f);

  float var = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float diff = xf0[k] - mean;
    xf0[k] = diff;
    var = fmaf(diff, diff, var);
  }
  if (has_hi) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float diff = xf1[k] - mean;
      xf1[k] = diff;
      var = fmaf(diff, diff, var);
    }
  }
  __syncthreads();
  const float rstd = rsqrtf(reduce8w_sum(var, warp, lane, s_red) * (1.0f / 3072.0f) + eps);

  const uint4* wn = reinterpret_cast<const uint4*>(w);
  const uint4* bn = b ? reinterpret_cast<const uint4*>(b) : nullptr;
  uint4* dst = reinterpret_cast<uint4*>(out + (int64_t)m * 3072);
  auto store_chunk = [&](int idx, const float (&xf)[8]) {
    float wf[8], bf_v[8], of[8];
    bf16x8_to_f32(__ldg(wn + idx), wf);
    if (bn) {
      bf16x8_to_f32(__ldg(bn + idx), bf_v);
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = fmaf(xf[k] * rstd, wf[k], bf_v[k]);
    } else {
      #pragma unroll
      for (int k = 0; k < 8; ++k) of[k] = xf[k] * rstd * wf[k];
    }
    dst[idx] = f32x8_to_bf16_u4(of);
  };
  store_chunk(tid, xf0);
  if (has_hi) store_chunk(hi, xf1);
}

__global__ void layernorm_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                            const bf16* __restrict__ b, float eps, int D,
                            bf16* __restrict__ out) {
  const int m = blockIdx.x;
  const bf16* row = x + (int64_t)m * D;
  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) sum += bf2f(row[d]);
  sum = block_reduce_sum(sum);
  __shared__ float mean_s, rstd_s;
  if (threadIdx.x == 0) mean_s = sum / (float)D;
  __syncthreads();
  const float mean = mean_s;

  float var = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float diff = bf2f(row[d]) - mean;
    var = fmaf(diff, diff, var);
  }
  var = block_reduce_sum(var);
  if (threadIdx.x == 0) rstd_s = rsqrtf(var / (float)D + eps);
  __syncthreads();
  const float rstd = rstd_s;

  bf16* dst = out + (int64_t)m * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = (bf2f(row[d]) - mean) * rstd * bf2f(w[d]) + (b ? bf2f(b[d]) : 0.0f);
    dst[d] = f2bf(v);
  }
}

__device__ __forceinline__ float clamped_relu2_val(float x, float scale, float inv_scale) {
  if (x <= 0.0f) return 0.0f;
  const float c = scale * tanhf(x * inv_scale);
  return c * c;
}

__global__ void clamped_relu2_vec2_k(const __nv_bfloat162* __restrict__ x,
                                     __nv_bfloat162* __restrict__ out,
                                     int64_t n2, float scale, float inv_scale) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n2) return;
  const float2 f = __bfloat1622float2(x[i]);
  out[i] = __floats2bfloat162_rn(clamped_relu2_val(f.x, scale, inv_scale),
                                 clamped_relu2_val(f.y, scale, inv_scale));
}

__global__ void clamped_relu2_k(const bf16* __restrict__ x, bf16* __restrict__ out,
                                int64_t n, float scale, float inv_scale) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = f2bf(clamped_relu2_val(bf2f(x[i]), scale, inv_scale));
}

__global__ void clamped_relu2_quant_fp8_k(const bf16* __restrict__ x,
                                          uint8_t* __restrict__ yq,
                                          uint8_t* __restrict__ ys,
                                          int M, int I, float scale, float inv_scale) {
  const int nb = I / 32;
  const int blk_id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane = threadIdx.x & 31;
  if (blk_id >= M * nb) return;
  const int row = blk_id / nb;
  const int b = blk_id % nb;
  const int off = row * I + b * 32 + lane;
  const float val = bf2f(f2bf(clamped_relu2_val(bf2f(x[off]), scale, inv_scale)));
  float amax = fabsf(val);
  for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
  const float sc_raw = fmaxf(amax, 1e-4f) / 448.0f;
  const uint8_t e8 = f32_ceil_pow2_e8m0(sc_raw);
  const float inv = 1.0f / e8m0_to_f32(e8);
  yq[off] = f32_to_e4m3(val * inv);
  if (lane == 0) ys[blk_id] = e8;
}

// Fast Small-N BF16 GEMV for M <= 16 and N <= 512 (w_decay_beta N=96/160, weights_proj N=4/16, idx.wk N=128).
// One CTA (128 threads = 4 warps splitting K) per output row -> keeps 96..128+ SMs busy while streaming W[n] once across all M rows!
template <int MAX_M>
__global__ void __launch_bounds__(128)
bf16_gemv_small_n_warp_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                         int M, int N, int K, bf16* __restrict__ y, float* __restrict__ yf) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int K8 = K >> 3;
  const uint4* wr = reinterpret_cast<const uint4*>(w + (int64_t)n * K);
  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  for (int i = tid; i < K8; i += 128) {
    float wf[8];
    bf16x8_to_f32(__ldg(wr + i), wf);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* xr = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
        float xf[8];
        bf16x8_to_f32(__ldg(xr + i), xf);
        acc[m] = fmaf(xf[0], wf[0], fmaf(xf[1], wf[1], fmaf(xf[2], wf[2], fmaf(xf[3], wf[3], acc[m]))));
        acc[m] = fmaf(xf[4], wf[4], fmaf(xf[5], wf[5], fmaf(xf[6], wf[6], fmaf(xf[7], wf[7], acc[m]))));
      }
    }
  }
  __shared__ float s_red[4][MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    const int64_t out_idx = (int64_t)tid * N + n;
    if (y) y[out_idx] = f2bf(sum);
    if (yf) yf[out_idx] = sum;
  }
}

// High-bandwidth SM120 1-warp/row GEMV (4 rows/CTA -> 320..4608 CTAs, saturates all 188 SMs at M <= 2, ~1616 GB/s Cold HBM).
__device__ __forceinline__ uint4 ml5_ld_stream_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

template <int MAX_M>
__global__ void __launch_bounds__(128, 6)
ml5_bf16_gemv_1wpr_k(const bf16* __restrict__ W, const bf16* __restrict__ X,
                     int M, int N, int K, bf16* __restrict__ Y, float* __restrict__ Yf) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;
  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
  const int K8 = K >> 3;
  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
  int i = lane;
  for (; i + 32 < K8; i += 64) {
    const uint4 w0 = ml5_ld_stream_u4(wr + i);
    const uint4 w1 = ml5_ld_stream_u4(wr + i + 32);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.w));
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)m * K);
        const uint4 x0 = __ldg(xr + i);
        const uint4 x1 = __ldg(xr + i + 32);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.w));
        const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.x));
        const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.y));
        const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.z));
        const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x1.w));
        acc[m] = fmaf(a0.x, p0.x, fmaf(a0.y, p0.y, fmaf(a1.x, p1.x, fmaf(a1.y, p1.y, acc[m]))));
        acc[m] = fmaf(a2.x, p2.x, fmaf(a2.y, p2.y, fmaf(a3.x, p3.x, fmaf(a3.y, p3.y, acc[m]))));
        acc[m] = fmaf(b0.x, q0.x, fmaf(b0.y, q0.y, fmaf(b1.x, q1.x, fmaf(b1.y, q1.y, acc[m]))));
        acc[m] = fmaf(b2.x, q2.x, fmaf(b2.y, q2.y, fmaf(b3.x, q3.x, fmaf(b3.y, q3.y, acc[m]))));
      }
    }
  }
  for (; i < K8; i += 32) {
    const uint4 w0 = ml5_ld_stream_u4(wr + i);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.w));
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K) + i);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.y));
        const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.z));
        const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x0.w));
        acc[m] = fmaf(a0.x, p0.x, fmaf(a0.y, p0.y, fmaf(a1.x, p1.x, fmaf(a1.y, p1.y, acc[m]))));
        acc[m] = fmaf(a2.x, p2.x, fmaf(a2.y, p2.y, fmaf(a3.x, p3.x, fmaf(a3.y, p3.y, acc[m]))));
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        if (Y) Y[(size_t)m * N + row] = f2bf(v);
        if (Yf) Yf[(size_t)m * N + row] = v;
      }
    }
  }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M <= 4 ? 6 : 4))
ml5_mxfp8_gemv_1wpr_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                      const bf16* __restrict__ X, int M, int N, int K,
                      bf16* __restrict__ Y, float* __restrict__ Yf) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;
  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * K);
  const uint8_t* sr = S + (size_t)row * (K >> 5);
  const int K16 = K >> 4;
  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  auto accum_step = [&](const uint4& wv, float sc, int idx) {
    float d[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) d[m] = 0.0f;
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)m * K);
        const uint4 x0 = __ldg(xr + idx * 2);
        const uint4 x1 = __ldg(xr + idx * 2 + 1);
        const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          uint32_t h0, h1;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(words[u] & 0xFFFFu)));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(words[u] >> 16)));
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
          const float2 xv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[u * 2]));
          const float2 xv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[u * 2 + 1]));
          d[m] = fmaf(f0.x, xv0.x, fmaf(f0.y, xv0.y, d[m]));
          d[m] = fmaf(f1.x, xv1.x, fmaf(f1.y, xv1.y, d[m]));
        }
        acc[m] = fmaf(d[m], sc, acc[m]);
      }
    }
  };

  int i = lane;
  for (; i + 32 < K16; i += 64) {
    // Issue two 512B/warp weight streams + scales back-to-back (1,024B in flight per warp) to hide GDDR7 latency.
    const uint4 wv0 = ml5_ld_stream_u4(wr + i);
    const uint4 wv1 = ml5_ld_stream_u4(wr + i + 32);
    const uint8_t sb0 = __ldg(sr + (i >> 1));
    const uint8_t sb1 = __ldg(sr + ((i + 32) >> 1));
    accum_step(wv0, __int_as_float((int)sb0 << 23), i);
    accum_step(wv1, __int_as_float((int)sb1 << 23), i + 32);
  }
  for (; i < K16; i += 32) {
    const uint4 wv0 = ml5_ld_stream_u4(wr + i);
    const float sc0 = __int_as_float((int)__ldg(sr + (i >> 1)) << 23);
    accum_step(wv0, sc0, i);
  }
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        if (Y) Y[(size_t)m * N + row] = f2bf(v);
        if (Yf) Yf[(size_t)m * N + row] = v;
      }
    }
  }
}

// SMEM-cached X 1-warp/row BF16 GEMV (8 rows/CTA sharing X[MAX_M][256] in 4KB smem -> 4.44us on 3072x768, 11.75us on 1280x3072 @ M=8!).
template <int MAX_M>
__global__ void __launch_bounds__(256, 4)
ml5_bf16_gemv_smemx_k(const bf16* __restrict__ W, const bf16* __restrict__ X,
                      int M, int N, int K, bf16* __restrict__ Y, float* __restrict__ Yf) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + warp;
  const bool row_ok = (row < N);

  __shared__ __align__(16) bf16 sX[MAX_M][256];
  const uint4* w4 = row_ok ? reinterpret_cast<const uint4*>(W + (size_t)row * K) : nullptr;
  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
#pragma unroll
    for (int idx = tid; idx < MAX_M * 32; idx += 256) {
      const int m = idx >> 5;
      const int c8 = idx & 31;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) v = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0) + c8);
      *reinterpret_cast<uint4*>(&sX[m][c8 * 8]) = v;
    }
    __syncthreads();
    if (row_ok) {
      const uint4 wv = ml5_ld_stream_u4(w4 + (k0 >> 3) + lane);
      const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
      const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
      const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xFFFF0000u);
      const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xFFFF0000u);
      const int c = lane << 3;
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        const uint4 xv = *reinterpret_cast<const uint4*>(&sX[m][c]);
        float d = w0 * __uint_as_float(xv.x << 16);
        d = fmaf(w1, __uint_as_float(xv.x & 0xFFFF0000u), d);
        d = fmaf(w2, __uint_as_float(xv.y << 16), d);
        d = fmaf(w3, __uint_as_float(xv.y & 0xFFFF0000u), d);
        d = fmaf(w4f, __uint_as_float(xv.z << 16), d);
        d = fmaf(w5, __uint_as_float(xv.z & 0xFFFF0000u), d);
        d = fmaf(w6, __uint_as_float(xv.w << 16), d);
        d = fmaf(w7, __uint_as_float(xv.w & 0xFFFF0000u), d);
        acc[m] += d;
      }
    }
    __syncthreads();
  }
  if (row_ok) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m >= M) break;
      float v = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        if (Y) Y[(size_t)m * N + row] = f2bf(v);
        if (Yf) Yf[(size_t)m * N + row] = v;
      }
    }
  }
}

// Fast 4-thread-per-32-elem BF16 -> MXFP8 (E4M3 + cuBLASLt 128x4 swizzled UE8M0) quantizer.
// Pads rows [M .. M_pad) with zeros and scale=127 so cuBLASLt VEC32_UE8M0 runs at full 906 TF on any M!
__device__ __forceinline__ uint16_t ml5_cvt_f32x2_e4m3x2(float a, float b) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

__global__ void __launch_bounds__(256)
act_quant_fp8_swizzled_k(const bf16* __restrict__ x, int M, int M_pad, int K,
                         uint8_t* __restrict__ yq, uint8_t* __restrict__ ys_swz) {
  const int nb = K >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int rows_s = ((M_pad + 127) >> 7) << 7;
  // 4 threads per 32-elem block (each thread loads uint4 = 8 bf16, writes uint2 = 8 e4m3)
  const int64_t gtid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t blk_id = gtid >> 2;
  const int sub = (int)(gtid & 3);
  const int64_t total_blks = (int64_t)rows_s * nb;
  if (blk_id >= total_blks) return;
  const int row = (int)(blk_id / nb);
  const int kb = (int)(blk_id - (int64_t)row * nb);

  // Swizzled 128x4 UE8M0 scale destination index
  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;
  const size_t tk = (size_t)(kb >> 2);
  const size_t kin = (size_t)(kb & 3);
  const size_t swz_off = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;

  if (row >= M) {
    if (row < M_pad) {
      *reinterpret_cast<uint2*>(yq + (size_t)row * K + kb * 32 + sub * 8) = make_uint2(0u, 0u);
    }
    if (sub == 0) ys_swz[swz_off] = 127u;
    return;
  }

  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * K + kb * 32 + sub * 8));
  float f[8];
  bf16x8_to_f32(xv, f);
  float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const uint8_t e8 = f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv = (e8 == 0) ? 0.0f : __int_as_float((254 - (int)e8) << 23);

  const uint16_t p0 = ml5_cvt_f32x2_e4m3x2(f[0] * inv, f[1] * inv);
  const uint16_t p1 = ml5_cvt_f32x2_e4m3x2(f[2] * inv, f[3] * inv);
  const uint16_t p2 = ml5_cvt_f32x2_e4m3x2(f[4] * inv, f[5] * inv);
  const uint16_t p3 = ml5_cvt_f32x2_e4m3x2(f[6] * inv, f[7] * inv);
  uint2 out_q;
  out_q.x = (uint32_t)p0 | ((uint32_t)p1 << 16);
  out_q.y = (uint32_t)p2 | ((uint32_t)p3 << 16);
  *reinterpret_cast<uint2*>(yq + (size_t)row * K + kb * 32 + sub * 8) = out_q;
  if (sub == 0) ys_swz[swz_off] = e8;
}

__global__ void __launch_bounds__(256)
clamped_relu2_act_quant_fp8_swizzled_k(const bf16* __restrict__ x, int M, int M_pad, int K,
                                       float clamp_scale, float inv_clamp,
                                       uint8_t* __restrict__ yq, uint8_t* __restrict__ ys_swz) {
  const int nb = K >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int rows_s = ((M_pad + 127) >> 7) << 7;
  const int64_t gtid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t blk_id = gtid >> 2;
  const int sub = (int)(gtid & 3);
  const int64_t total_blks = (int64_t)rows_s * nb;
  if (blk_id >= total_blks) return;
  const int row = (int)(blk_id / nb);
  const int kb = (int)(blk_id - (int64_t)row * nb);

  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;
  const size_t tk = (size_t)(kb >> 2);
  const size_t kin = (size_t)(kb & 3);
  const size_t swz_off = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;

  if (row >= M) {
    if (row < M_pad) {
      *reinterpret_cast<uint2*>(yq + (size_t)row * K + kb * 32 + sub * 8) = make_uint2(0u, 0u);
    }
    if (sub == 0) ys_swz[swz_off] = 127u;
    return;
  }

  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * K + kb * 32 + sub * 8));
  float f[8];
  bf16x8_to_f32(xv, f);
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    f[k] = bf2f(f2bf(clamped_relu2_val(f[k], clamp_scale, inv_clamp)));
  }
  float amax = fmaxf(fmaxf(f[0], f[1]), fmaxf(f[2], f[3]));
  amax = fmaxf(amax, fmaxf(fmaxf(f[4], f[5]), fmaxf(f[6], f[7])));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const uint8_t e8 = f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv = (e8 == 0) ? 0.0f : __int_as_float((254 - (int)e8) << 23);

  const uint16_t p0 = ml5_cvt_f32x2_e4m3x2(f[0] * inv, f[1] * inv);
  const uint16_t p1 = ml5_cvt_f32x2_e4m3x2(f[2] * inv, f[3] * inv);
  const uint16_t p2 = ml5_cvt_f32x2_e4m3x2(f[4] * inv, f[5] * inv);
  const uint16_t p3 = ml5_cvt_f32x2_e4m3x2(f[6] * inv, f[7] * inv);
  uint2 out_q;
  out_q.x = (uint32_t)p0 | ((uint32_t)p1 << 16);
  out_q.y = (uint32_t)p2 | ((uint32_t)p3 << 16);
  *reinterpret_cast<uint2*>(yq + (size_t)row * K + kb * 32 + sub * 8) = out_q;
  if (sub == 0) ys_swz[swz_off] = e8;
}

__global__ void __launch_bounds__(256)
bf16_gemv_small_n_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                    int N, int K, bf16* __restrict__ y, float* __restrict__ yf) {
  const int n = blockIdx.x;
  const int m = blockIdx.y;
  const int K8 = K >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
  const uint4* wr = reinterpret_cast<const uint4*>(w + (int64_t)n * K);
  float acc = 0.0f;
  for (int i = threadIdx.x; i < K8; i += 256) {
    float xf[8], wf[8];
    bf16x8_to_f32(__ldg(xr + i), xf);
    bf16x8_to_f32(__ldg(wr + i), wf);
    acc = fmaf(xf[0], wf[0], acc);
    acc = fmaf(xf[1], wf[1], acc);
    acc = fmaf(xf[2], wf[2], acc);
    acc = fmaf(xf[3], wf[3], acc);
    acc = fmaf(xf[4], wf[4], acc);
    acc = fmaf(xf[5], wf[5], acc);
    acc = fmaf(xf[6], wf[6], acc);
    acc = fmaf(xf[7], wf[7], acc);
  }
  acc = block_reduce_sum(acc);
  if (threadIdx.x == 0) {
    const int64_t out_idx = (int64_t)m * N + n;
    if (y) y[out_idx] = f2bf(acc);
    if (yf) yf[out_idx] = acc;
  }
}

__global__ void router_gemm_f32_vec8_k(const bf16* __restrict__ x, const float* __restrict__ w,
                                       int M, int E, int D, float* __restrict__ out) {
  const int me = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane = threadIdx.x & 31;
  if (me >= M * E) return;
  const int m = me / E;
  const int e = me % E;
  const uint4* xr8 = reinterpret_cast<const uint4*>(x + (int64_t)m * D);
  const float4* wr4 = reinterpret_cast<const float4*>(w + (int64_t)e * D);
  const int D8 = D >> 3;
  float acc = 0.0f;
  for (int i = lane; i < D8; i += 32) {
    float xf[8];
    bf16x8_to_f32(__ldg(xr8 + i), xf);
    const float4 wa = __ldg(wr4 + 2 * i);
    const float4 wb = __ldg(wr4 + 2 * i + 1);
    acc = fmaf(xf[0], wa.x, acc);
    acc = fmaf(xf[1], wa.y, acc);
    acc = fmaf(xf[2], wa.z, acc);
    acc = fmaf(xf[3], wa.w, acc);
    acc = fmaf(xf[4], wb.x, acc);
    acc = fmaf(xf[5], wb.y, acc);
    acc = fmaf(xf[6], wb.z, acc);
    acc = fmaf(xf[7], wb.w, acc);
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  if (lane == 0) out[me] = acc;
}

__global__ void router_gemm_f32_k(const bf16* __restrict__ x, const float* __restrict__ w,
                                  int M, int E, int D, float* __restrict__ out) {
  const int me = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane = threadIdx.x & 31;
  if (me >= M * E) return;
  const int m = me / E;
  const int e = me % E;
  const bf16* xr = x + (int64_t)m * D;
  const float* wr = w + (int64_t)e * D;
  float acc = 0.0f;
  for (int d = lane; d < D; d += 32) acc = fmaf(bf2f(xr[d]), wr[d], acc);
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  if (lane == 0) out[me] = acc;
}

__device__ __forceinline__ int64_t pack_key_desc(float key, int idx, int max_e) {
  if (isnan(key)) key = INFINITY;
  int32_t bits = __float_as_int(key);
  int32_t ordered = (bits < 0) ? (bits ^ 0x7FFFFFFF) : bits;
  return ((int64_t)ordered << 32) | (int64_t)(uint32_t)(max_e - 1 - idx);
}

// Register-resident 128-thread top-K router for E <= 512 (4 elems/thread, 0 keys smem, 1 sync/step vs 2!).
__global__ void __launch_bounds__(128)
router_sigmoid_topk_e512_k(const float* __restrict__ logits,
                           const float* __restrict__ bias,
                           int E, int K, float routed_scale, bool bias_on_logits,
                           int32_t* __restrict__ ids_out,
                           float* __restrict__ w_out,
                           int stride, int H_lat, bf16* __restrict__ latent_out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + (int64_t)m * stride;

  if (latent_out && H_lat > 0) {
    bf16* lat_dst = latent_out + (int64_t)m * H_lat;
    if ((H_lat & 3) == 0 && ((reinterpret_cast<uintptr_t>(row + E) & 15u) == 0)) {
      const float4* src4 = reinterpret_cast<const float4*>(row + E);
      uint2* dst4 = reinterpret_cast<uint2*>(lat_dst);
      const int H4 = H_lat >> 2;
      for (int h = tid; h < H4; h += 128) {
        const float4 v = __ldg(src4 + h);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        dst4[h] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                             *reinterpret_cast<const uint32_t*>(&b1));
      }
    } else {
      for (int h = tid; h < H_lat; h += 128) lat_dst[h] = f2bf(row[E + h]);
    }
  }

  int64_t kv[4];
  float sig[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = tid + j * 128;
    if (e < E) {
      const float lg = __ldg(row + e);
      const float s = sigmoidf_dev(lg);
      sig[j] = s;
      const float b = bias ? __ldg(bias + e) : 0.0f;
      const float key = bias_on_logits ? (lg + b) : (s + b);
      kv[j] = pack_key_desc(key, e, E);
    } else {
      sig[j] = 0.0f;
      kv[j] = INT64_MIN;
    }
  }

  __shared__ int64_t w_best_k[4];
  __shared__ int32_t w_best_e[4];
  __shared__ int32_t sel_ids[32];
  __shared__ float sel_w[32];

  for (int k = 0; k < K; ++k) {
    int64_t best_k = kv[0];
    int32_t best_e = tid;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (kv[j] > best_k) { best_k = kv[j]; best_e = tid + j * 128; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const int64_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, off);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
      if (ok > best_k) { best_k = ok; best_e = oe; }
    }
    if (lane == 0) {
      w_best_k[warp] = best_k;
      w_best_e[warp] = best_e;
    }
    __syncthreads();
    int64_t gk = w_best_k[0];
    int32_t ge = w_best_e[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (w_best_k[w] > gk) { gk = w_best_k[w]; ge = w_best_e[w]; }
    }
    if ((ge & 127) == tid) {
      const int slot = ge >> 7;
      float sw;
      if (slot == 0) { sw = sig[0]; kv[0] = INT64_MIN; }
      else if (slot == 1) { sw = sig[1]; kv[1] = INT64_MIN; }
      else if (slot == 2) { sw = sig[2]; kv[2] = INT64_MIN; }
      else { sw = sig[3]; kv[3] = INT64_MIN; }
      sel_ids[k] = ge;
      sel_w[k] = sw;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < K) {
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) wsum += sel_w[k];
    const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
    ids_out[(int64_t)m * K + lane] = sel_ids[lane];
    w_out[(int64_t)m * K + lane] = sel_w[lane] * inv;
  }
}

// Parallel 256-thread block argmax top-K router (fallback for E > 512).
__global__ void __launch_bounds__(256)
router_sigmoid_topk_k(const float* __restrict__ logits,
                      const float* __restrict__ bias,
                      int E, int K, float routed_scale, bool bias_on_logits,
                      int32_t* __restrict__ ids_out,
                      float* __restrict__ w_out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + (int64_t)m * E;

  __shared__ int64_t keys_s[1024];
  __shared__ int64_t w_best_k[8];
  __shared__ int32_t w_best_e[8];
  __shared__ int32_t sel_ids[32];
  __shared__ float sel_w[32];

  for (int e = tid; e < E; e += 256) {
    const float lg = row[e];
    const float b = bias ? bias[e] : 0.0f;
    const float k = bias_on_logits ? (lg + b) : (sigmoidf_dev(lg) + b);
    keys_s[e] = pack_key_desc(k, e, E);
  }
  __syncthreads();

  for (int k = 0; k < K; ++k) {
    int64_t best_k = INT64_MIN;
    int32_t best_e = 0;
    for (int e = tid; e < E; e += 256) {
      const int64_t kv = keys_s[e];
      if (kv > best_k) { best_k = kv; best_e = e; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const int64_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, off);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
      if (ok > best_k) { best_k = ok; best_e = oe; }
    }
    if (lane == 0) {
      w_best_k[warp] = best_k;
      w_best_e[warp] = best_e;
    }
    __syncthreads();
    if (tid == 0) {
      int64_t gk = w_best_k[0];
      int32_t ge = w_best_e[0];
      for (int w = 1; w < 8; ++w) {
        if (w_best_k[w] > gk) { gk = w_best_k[w]; ge = w_best_e[w]; }
      }
      keys_s[ge] = INT64_MIN;
      sel_ids[k] = ge;
      sel_w[k] = sigmoidf_dev(row[ge]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) wsum += sel_w[k];
    const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
    for (int k = 0; k < K; ++k) {
      ids_out[(int64_t)m * K + k] = sel_ids[k];
      w_out[(int64_t)m * K + k] = sel_w[k] * inv;
    }
  }
}

// Strided router top-K + FP32->BF16 latent split for stacked [gate (E); down_proj (H_lat)] GEMV output.
__global__ void __launch_bounds__(256)
router_sigmoid_topk_strided_k(const float* __restrict__ gate_down,
                              const float* __restrict__ bias,
                              int E, int H_lat, int K, float routed_scale, bool bias_on_logits,
                              int32_t* __restrict__ ids_out,
                              float* __restrict__ w_out,
                              bf16* __restrict__ latent_out) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int stride = E + H_lat;
  const float* row = gate_down + (int64_t)m * stride;

  bf16* lat_dst = latent_out + (int64_t)m * H_lat;
  for (int h = tid; h < H_lat; h += 256) {
    lat_dst[h] = f2bf(row[E + h]);
  }

  __shared__ int64_t keys_s[1024];
  __shared__ int64_t w_best_k[8];
  __shared__ int32_t w_best_e[8];
  __shared__ int32_t sel_ids[32];
  __shared__ float sel_w[32];

  for (int e = tid; e < E; e += 256) {
    const float lg = row[e];
    const float b = bias ? bias[e] : 0.0f;
    const float k = bias_on_logits ? (lg + b) : (sigmoidf_dev(lg) + b);
    keys_s[e] = pack_key_desc(k, e, E);
  }
  __syncthreads();

  for (int k = 0; k < K; ++k) {
    int64_t best_k = INT64_MIN;
    int32_t best_e = 0;
    for (int e = tid; e < E; e += 256) {
      const int64_t kv = keys_s[e];
      if (kv > best_k) { best_k = kv; best_e = e; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const int64_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, off);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
      if (ok > best_k) { best_k = ok; best_e = oe; }
    }
    if (lane == 0) {
      w_best_k[warp] = best_k;
      w_best_e[warp] = best_e;
    }
    __syncthreads();
    if (tid == 0) {
      int64_t gk = w_best_k[0];
      int32_t ge = w_best_e[0];
      for (int w = 1; w < 8; ++w) {
        if (w_best_k[w] > gk) { gk = w_best_k[w]; ge = w_best_e[w]; }
      }
      keys_s[ge] = INT64_MIN;
      sel_ids[k] = ge;
      sel_w[k] = sigmoidf_dev(row[ge]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) wsum += sel_w[k];
    const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
    for (int k = 0; k < K; ++k) {
      ids_out[(int64_t)m * K + k] = sel_ids[k];
      w_out[(int64_t)m * K + k] = sel_w[k] * inv;
    }
  }
}

__global__ void embed_gather_k(const bf16* __restrict__ table, const int32_t* __restrict__ ids,
                               int M, int D, bf16* __restrict__ out) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)M * D) return;
  const int m = (int)(idx / D);
  const int d = (int)(idx % D);
  out[idx] = table[(int64_t)ids[m] * D + d];
}

__global__ void add_bf16_k(const bf16* __restrict__ a, const bf16* __restrict__ b,
                           bf16* __restrict__ out, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}

__global__ void add_f32_inplace_k(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] += src[i];
}

__global__ void f32_to_bf16_k(const float* __restrict__ src, bf16* __restrict__ dst, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = f2bf(src[i]);
}

__global__ void concat_bf16_k(const bf16* __restrict__ a, const bf16* __restrict__ b,
                              bf16* __restrict__ out, int M, int D) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t row_w = 2 * (int64_t)D;
  if (idx >= (int64_t)M * row_w) return;
  const int m = (int)(idx / row_w);
  const int c = (int)(idx % row_w);
  out[idx] = (c < D) ? a[(int64_t)m * D + c] : b[(int64_t)m * D + (c - D)];
}

// Fast register-resident float4 FP32->BF16 rounding + RMSNorm for D <= 1024 and D % 8 == 0 (H_lat=768!).
// 64 threads (2 warps), 0B data smem, 1 CTA sync, 100% coalesced float4 load + uint4 store!
__global__ void __launch_bounds__(64)
f32_rmsnorm_bf16_vec4_k(const float* __restrict__ src_f32, const bf16* __restrict__ w_norm,
                        float eps, int D, bf16* __restrict__ out_bf16) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int D4 = D >> 2;
  const float4* src4 = reinterpret_cast<const float4*>(src_f32 + (int64_t)m * D);
  const uint2* w4 = reinterpret_cast<const uint2*>(w_norm);
  uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + (int64_t)m * D);

  // Max D=1024 -> D4 <= 256 -> at most 4 float4 per thread (16 floats in registers, static unroll -> STACK:0!)
  float xv[4][4];
  float ss = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tid + j * 64;
    if (i < D4) {
      const float4 v = __ldg(src4 + i);
      const float v0 = bf2f(f2bf(v.x));
      const float v1 = bf2f(f2bf(v.y));
      const float v2 = bf2f(f2bf(v.z));
      const float v3 = bf2f(f2bf(v.w));
      xv[j][0] = v0; xv[j][1] = v1; xv[j][2] = v2; xv[j][3] = v3;
      ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, ss))));
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, d);
  __shared__ float wsum[2];
  if (lane == 0) wsum[warp] = ss;
  __syncthreads();
  const float rs = rsqrtf((wsum[0] + wsum[1]) / (float)D + eps);

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = tid + j * 64;
    if (i < D4) {
      const uint2 ww = __ldg(w4 + i);
      const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww.x));
      const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww.y));
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(w0.x * (xv[j][0] * rs), w0.y * (xv[j][1] * rs));
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(w1.x * (xv[j][2] * rs), w1.y * (xv[j][3] * rs));
      dst4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                           *reinterpret_cast<const uint32_t*>(&b1));
    }
  }
}

// Fused FP32->BF16 rounding + RMSNorm (exact bit-for-bit match to ml5_f32_to_bf16 + k::rmsnorm).
__global__ void __launch_bounds__(256)
f32_rmsnorm_bf16_k(const float* __restrict__ src_f32, const bf16* __restrict__ w_norm,
                   float eps, int D, bf16* __restrict__ out_bf16) {
  constexpr int kMaxSmemD = 6144;
  __shared__ bf16 sm_x[kMaxSmemD];
  __shared__ float rstd_s;
  const int m = blockIdx.x;
  const float* row = src_f32 + (int64_t)m * D;
  const bool use_smem = (D <= kMaxSmemD);

  float ss = 0.0f;
  for (int i = threadIdx.x; i < D; i += 256) {
    const bf16 xb = f2bf(row[i]);
    if (use_smem) sm_x[i] = xb;
    const float v = bf2f(xb);
    ss += v * v;
  }
  ss = block_reduce_sum(ss);
  if (threadIdx.x == 0) rstd_s = rsqrtf(ss / (float)D + eps);
  __syncthreads();
  const float rs = rstd_s;

  bf16* dst = out_bf16 + (int64_t)m * D;
  for (int i = threadIdx.x; i < D; i += 256) {
    const float v = use_smem ? bf2f(sm_x[i]) : bf2f(f2bf(row[i]));
    dst[i] = f2bf(bf2f(w_norm[i]) * (v * rs));
  }
}

__global__ void __launch_bounds__(256, 4)
rmsnorm2_concat_d3072_vec8_k(const bf16* __restrict__ a, const bf16* __restrict__ wa,
                             const bf16* __restrict__ b, const bf16* __restrict__ wb,
                             float eps, bf16* __restrict__ cat_out) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const int side = blockIdx.y;  // 0 -> a, 1 -> b
  const bool has_hi = (tid < 128);
  const int hi = tid + 256;
  const uint4* src = reinterpret_cast<const uint4*>((side == 0 ? a : b) + (int64_t)m * 3072);
  const uint4* w = reinterpret_cast<const uint4*>(side == 0 ? wa : wb);

  float xf0[8], xf1[8];
  bf16x8_to_f32(__ldg(src + tid), xf0);
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) ss = fmaf(xf0[k], xf0[k], ss);
  if (has_hi) {
    bf16x8_to_f32(__ldg(src + hi), xf1);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(xf1[k], xf1[k], ss);
  }

  __shared__ float s_red[8];
  const float rs = rsqrtf(reduce8w_sum(ss, warp, lane, s_red) * (1.0f / 3072.0f) + eps);

  uint4* dst = reinterpret_cast<uint4*>(cat_out + (int64_t)m * 6144 + (int64_t)side * 3072);
  {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(w + tid), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = wf[k] * (xf0[k] * rs);
    dst[tid] = f32x8_to_bf16_u4(of);
  }
  if (has_hi) {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(w + hi), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = wf[k] * (xf1[k] * rs);
    dst[hi] = f32x8_to_bf16_u4(of);
  }
}

// Fused dual RMSNorm + concat: grid=(M, 2), block=256 (exact bit-for-bit match to 2x k::rmsnorm + ml5_concat_bf16).
__global__ void __launch_bounds__(256)
rmsnorm2_concat_bf16_k(const bf16* __restrict__ a, const bf16* __restrict__ wa,
                       const bf16* __restrict__ b, const bf16* __restrict__ wb,
                       float eps, int D, bf16* __restrict__ cat_out) {
  __shared__ float rstd_s;
  const int m = blockIdx.x;
  const int side = blockIdx.y;  // 0 -> a, 1 -> b
  const bf16* src = (side == 0 ? a : b) + (int64_t)m * D;
  const bf16* w = (side == 0 ? wa : wb);

  float ss = 0.0f;
  for (int i = threadIdx.x; i < D; i += 256) {
    const float v = bf2f(src[i]);
    ss += v * v;
  }
  ss = block_reduce_sum(ss);
  if (threadIdx.x == 0) rstd_s = rsqrtf(ss / (float)D + eps);
  __syncthreads();
  const float rs = rstd_s;

  bf16* dst = cat_out + (int64_t)m * (2 * D) + (int64_t)side * D;
  for (int i = threadIdx.x; i < D; i += 256) {
    dst[i] = f2bf(bf2f(w[i]) * (bf2f(src[i]) * rs));
  }
}

__global__ void __launch_bounds__(256, 4)
add_rmsnorm_d3072_vec8_k(bf16* __restrict__ res, const bf16* __restrict__ u1, const bf16* __restrict__ u2,
                         const bf16* __restrict__ w_norm, float eps, bf16* __restrict__ norm_out) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const bool has_hi = (tid < 128);
  const int hi = tid + 256;

  uint4* r_row = reinterpret_cast<uint4*>(res + (int64_t)m * 3072);
  const uint4* u1_row = reinterpret_cast<const uint4*>(u1 + (int64_t)m * 3072);
  const uint4* u2_row = u2 ? reinterpret_cast<const uint4*>(u2 + (int64_t)m * 3072) : nullptr;
  float rf0[8], rf1[8];
  float ss = 0.0f;

  auto proc = [&](int idx, float (&rf)[8]) {
    float u1f[8];
    bf16x8_to_f32(r_row[idx], rf);
    bf16x8_to_f32(__ldg(u1_row + idx), u1f);
    if (u2_row) {
      float u2f[8], upf[8];
      bf16x8_to_f32(__ldg(u2_row + idx), u2f);
      #pragma unroll
      for (int k = 0; k < 8; ++k) upf[k] = bf2f(f2bf(u1f[k] + u2f[k]));
      #pragma unroll
      for (int k = 0; k < 8; ++k) rf[k] += upf[k];
    } else {
      #pragma unroll
      for (int k = 0; k < 8; ++k) rf[k] += u1f[k];
    }
    const uint4 rb = f32x8_to_bf16_u4(rf);
    r_row[idx] = rb;
    bf16x8_to_f32(rb, rf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(rf[k], rf[k], ss);
  };
  proc(tid, rf0);
  if (has_hi) proc(hi, rf1);

  __shared__ float s_red[8];
  const float rs = rsqrtf(reduce8w_sum(ss, warp, lane, s_red) * (1.0f / 3072.0f) + eps);

  const uint4* wn = reinterpret_cast<const uint4*>(w_norm);
  uint4* dst = reinterpret_cast<uint4*>(norm_out + (int64_t)m * 3072);
  {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn + tid), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = wf[k] * (rf0[k] * rs);
    dst[tid] = f32x8_to_bf16_u4(of);
  }
  if (has_hi) {
    float wf[8], of[8];
    bf16x8_to_f32(__ldg(wn + hi), wf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = wf[k] * (rf1[k] * rs);
    dst[hi] = f32x8_to_bf16_u4(of);
  }
}

// Fused in-place residual add + RMSNorm (exact bit-for-bit match to ml5_add_bf16 + k::rmsnorm).
__global__ void __launch_bounds__(256)
add_rmsnorm_bf16_k(bf16* __restrict__ res, const bf16* __restrict__ u1, const bf16* __restrict__ u2,
                   const bf16* __restrict__ w_norm, float eps, int D, bf16* __restrict__ norm_out) {
  constexpr int kMaxSmemD = 6144;
  __shared__ bf16 sm_r[kMaxSmemD];
  __shared__ float rstd_s;
  const int m = blockIdx.x;
  bf16* r_row = res + (int64_t)m * D;
  const bf16* u1_row = u1 + (int64_t)m * D;
  const bf16* u2_row = u2 ? (u2 + (int64_t)m * D) : nullptr;
  const bool use_smem = (D <= kMaxSmemD);

  float ss = 0.0f;
  for (int i = threadIdx.x; i < D; i += 256) {
    const bf16 up = u2_row ? f2bf(bf2f(u1_row[i]) + bf2f(u2_row[i])) : u1_row[i];
    const bf16 rb = f2bf(bf2f(r_row[i]) + bf2f(up));
    r_row[i] = rb;
    if (use_smem) sm_r[i] = rb;
    const float v = bf2f(rb);
    ss += v * v;
  }
  ss = block_reduce_sum(ss);
  if (threadIdx.x == 0) rstd_s = rsqrtf(ss / (float)D + eps);
  __syncthreads();
  const float rs = rstd_s;

  bf16* dst = norm_out + (int64_t)m * D;
  for (int i = threadIdx.x; i < D; i += 256) {
    const float v = use_smem ? bf2f(sm_r[i]) : bf2f(r_row[i]);
    dst[i] = f2bf(bf2f(w_norm[i]) * (v * rs));
  }
}

template <typename T>
__global__ void gather_rows_k(const T* __restrict__ x, const int32_t* __restrict__ rows,
                              int n, int H, T* __restrict__ out) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)n * H) return;
  const int i = (int)(idx / H);
  const int h = (int)(idx % H);
  out[idx] = x[(int64_t)rows[i] * H + h];
}

__global__ void scatter_add_weighted_bf16_k(const bf16* __restrict__ y,
                                            const int32_t* __restrict__ rows,
                                            const float* __restrict__ weights,
                                            int n, int H, float* __restrict__ out_f32) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)n * H) return;
  const int i = (int)(idx / H);
  const int h = (int)(idx % H);
  atomicAdd(&out_f32[(int64_t)rows[i] * H + h], bf2f(y[idx]) * weights[i]);
}

// Zero-atomic deterministic weighted gather-sum for prefill MoE:
//   out_f32[m, h] = sum_{k=0..top_k-1} bf2f(expert_out[pair_pos[m, k], h]) * weights[m, k]
__global__ void __launch_bounds__(128)
gather_sum_weighted_bf16_vec8_k(const bf16* __restrict__ expert_out,
                                const int32_t* __restrict__ pair_pos,
                                const float* __restrict__ weights,
                                int top_k, int H, float* __restrict__ out_f32) {
  __shared__ int32_t s_pos[32];
  __shared__ float s_w[32];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < top_k) {
    s_pos[tid] = pair_pos[(int64_t)m * top_k + tid];
    s_w[tid] = weights[(int64_t)m * top_k + tid];
  }
  __syncthreads();

  const int H8 = H >> 3;
  for (int h8 = tid; h8 < H8; h8 += 128) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < top_k; ++k) {
      const int pos = s_pos[k];
      if (pos >= 0) {
        const float wk = s_w[k];
        float yv[8];
        bf16x8_to_f32(__ldg(reinterpret_cast<const uint4*>(expert_out + (int64_t)pos * H) + h8), yv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += yv[j] * wk;
      }
    }
    float4* dst4 = reinterpret_cast<float4*>(out_f32 + (int64_t)m * H + (h8 << 3));
    dst4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  }
}

__global__ void __launch_bounds__(256)
gather_sum_weighted_bf16_k(const bf16* __restrict__ expert_out,
                           const int32_t* __restrict__ pair_pos,
                           const float* __restrict__ weights,
                           int top_k, int H, float* __restrict__ out_f32) {
  __shared__ int32_t s_pos[32];
  __shared__ float s_w[32];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < top_k) {
    s_pos[tid] = pair_pos[(int64_t)m * top_k + tid];
    s_w[tid] = weights[(int64_t)m * top_k + tid];
  }
  __syncthreads();

  float* dst = out_f32 + (int64_t)m * H;
  for (int h = tid; h < H; h += 256) {
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      const int pos = s_pos[k];
      if (pos >= 0) acc += bf2f(expert_out[(int64_t)pos * H + h]) * s_w[k];
    }
    dst[h] = acc;
  }
}

__global__ void scatter_rows_bf16_k(const bf16* __restrict__ src, bf16* const* __restrict__ dst_ptrs,
                                    int B, int D8) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)B * D8) return;
  const int b = (int)(idx / D8);
  const int d8 = (int)(idx - (int64_t)b * D8);
  bf16* dst = dst_ptrs[b];
  if (!dst) return;
  reinterpret_cast<uint4*>(dst)[d8] = reinterpret_cast<const uint4*>(src)[idx];
}

__global__ void scatter_indexed_rows_bf16_k(const bf16* __restrict__ src, const int32_t* __restrict__ src_rows,
                                            bf16* const* __restrict__ dst_ptrs, int B, int D8) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)B * D8) return;
  const int b = (int)(idx / D8);
  const int d8 = (int)(idx - (int64_t)b * D8);
  bf16* dst = dst_ptrs[b];
  if (!dst) return;
  const int r = src_rows[b];
  reinterpret_cast<uint4*>(dst)[d8] = reinterpret_cast<const uint4*>(src)[(int64_t)r * D8 + d8];
}

__global__ void gather_ptrs_bf16_k(const bf16* const* __restrict__ src_ptrs, bf16* __restrict__ dst,
                                   int B, int D8) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)B * D8) return;
  const int b = (int)(idx / D8);
  const int d8 = (int)(idx - (int64_t)b * D8);
  reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src_ptrs[b])[d8];
}

__global__ void gdp_restore_snaps_k(bf16* const* __restrict__ conv_dst,
                                    const bf16* const* __restrict__ conv_src,
                                    size_t conv_elems,
                                    float* const* __restrict__ ssm_dst,
                                    const float* const* __restrict__ ssm_src,
                                    size_t ssm_elems4) {
  const int gi = blockIdx.y;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  bf16* cd = conv_dst[gi];
  const bf16* cs = conv_src[gi];
  for (size_t i = idx; i < conv_elems; i += stride) cd[i] = cs[i];
  float4* sd = reinterpret_cast<float4*>(ssm_dst[gi]);
  const float4* ss = reinterpret_cast<const float4*>(ssm_src[gi]);
  for (size_t i = idx; i < ssm_elems4; i += stride) sd[i] = ss[i];
}

// ---- Zero-Sync GPU-Direct Grouping Kernel for 100%-resident MXFP4 Experts (M <= 64, <= 640 pairs) -
__global__ void __launch_bounds__(256)
ml5_mx_direct_group_k(const int32_t* __restrict__ ids_d, const float* __restrict__ w_d,
                      const uint8_t* __restrict__ layer_slots_base, size_t rec_total,
                      int M, int K, int E,
                      const uint8_t** __restrict__ grp_rec_ptrs_d,
                      int32_t* __restrict__ grp_off_d, int32_t* __restrict__ grp_cnt_d,
                      int32_t* __restrict__ pair_row_d, float* __restrict__ pair_w_d,
                      int32_t* __restrict__ n_groups_d,
                      float* __restrict__ zero_out_f32, int zero_f32_elems) {
  if (zero_out_f32 && zero_f32_elems > 0) {
    const int gtid = blockIdx.x * 256 + threadIdx.x;
    const int gstride = gridDim.x * 256;
    if ((reinterpret_cast<uintptr_t>(zero_out_f32) & 15u) == 0) {
      float4* z4 = reinterpret_cast<float4*>(zero_out_f32);
      const int n4 = zero_f32_elems >> 2;
      for (int i = gtid; i < n4; i += gstride) z4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int i = (n4 << 2) + gtid; i < zero_f32_elems; i += gstride) zero_out_f32[i] = 0.f;
    } else {
      for (int i = gtid; i < zero_f32_elems; i += gstride) zero_out_f32[i] = 0.f;
    }
  }
  if (blockIdx.x > 0) return;

  constexpr int kMaxPairs = 640;
  constexpr int kMaxE = 1024;
  __shared__ int32_t s_ids[kMaxPairs];
  __shared__ float s_w[kMaxPairs];
  __shared__ int32_t s_cnt[kMaxE];
  __shared__ int32_t s_off[kMaxE];
  __shared__ int32_t s_wrow[8];
  __shared__ int32_t s_wgrp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total = M * K;

  for (int i = tid; i < total; i += 256) {
    s_ids[i] = ids_d[i];
    s_w[i] = w_d[i];
  }
  for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int i = tid; i < total; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int pass_row_base = 0;
  int pass_grp_base = 0;
  for (int base_e = 0; base_e < E; base_e += 256) {
    const int e = base_e + tid;
    const int c = (e < E) ? s_cnt[e] : 0;
    const int g = (c > 0) ? 1 : 0;

    int rc = c;
    int gc = g;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nr = __shfl_up_sync(0xFFFFFFFFu, rc, off);
      const int ng = __shfl_up_sync(0xFFFFFFFFu, gc, off);
      if (lane >= off) { rc += nr; gc += ng; }
    }
    if (lane == 31) {
      s_wrow[warp] = rc;
      s_wgrp[warp] = gc;
    }
    __syncthreads();

    if (warp == 0) {
      int wr = (lane < 8) ? s_wrow[lane] : 0;
      int wg = (lane < 8) ? s_wgrp[lane] : 0;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nr = __shfl_up_sync(0xFFFFFFFFu, wr, off);
        const int ng = __shfl_up_sync(0xFFFFFFFFu, wg, off);
        if (lane >= off) { wr += nr; wg += ng; }
      }
      if (lane < 8) { s_wrow[lane] = wr; s_wgrp[lane] = wg; }
    }
    __syncthreads();

    const int warp_row_off = (warp > 0) ? s_wrow[warp - 1] : 0;
    const int warp_grp_off = (warp > 0) ? s_wgrp[warp - 1] : 0;
    const int row_excl = pass_row_base + warp_row_off + (rc - c);
    const int grp_excl = pass_grp_base + warp_grp_off + (gc - g);

    if (e < E) {
      s_off[e] = row_excl;
      if (c > 0) {
        grp_rec_ptrs_d[grp_excl] = layer_slots_base + (size_t)e * rec_total;
        grp_off_d[grp_excl] = row_excl;
        grp_cnt_d[grp_excl] = c;
      }
    }
    pass_row_base += s_wrow[7];
    pass_grp_base += s_wgrp[7];
    __syncthreads();
  }

  if (tid == 0) n_groups_d[0] = pass_grp_base;
  for (int i = tid; i < total; i += 256) {
    const int e = s_ids[i];
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_off[e], 1);
      pair_row_d[pos] = i / K;
      pair_w_d[pos] = s_w[i];
    }
  }
}

// ---- Coalesced 256-Element Warp MXFP4 Decode Kernels (0B spills, tiled chunks up to 32 rows/expert)
template <int MAX_R>
__global__ void __launch_bounds__(256, 2)
moe_mxfp4_dec_w1_vec_k(const uint8_t* const* __restrict__ grp_rec,
                       const int32_t* __restrict__ grp_off,
                       const int32_t* __restrict__ grp_cnt,
                       const int32_t* __restrict__ n_groups_d,
                       size_t off_w1, size_t off_s1,
                       int H, int I, float clamp_scale, float inv_scale,
                       const int32_t* __restrict__ pair_row,
                       const bf16* __restrict__ x,
                       bf16* __restrict__ mid_buf) {
  const int g = blockIdx.y;
  if (n_groups_d && g >= __ldg(n_groups_d)) return;
  const int cnt = __ldg(grp_cnt + g);
  const int p0 = __ldg(grp_off + g);
  __shared__ int32_t s_rows[32];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) s_rows[i] = __ldg(pair_row + p0 + i);
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_row = blockIdx.x * 8 + warp;
  if (n_row >= I) return;

  const uint8_t* rec = grp_rec[g];
  const uint32_t* w1_u32 = reinterpret_cast<const uint32_t*>(rec + off_w1 + (size_t)n_row * (H / 2));
  const uint8_t* s1 = rec + off_s1 + (size_t)n_row * (H / 32);
  const int blk_in_8 = lane >> 2;
  const int nb8 = H >> 8;

  for (int c0 = 0; c0 < cnt; c0 += MAX_R) {
    const int rc = min(MAX_R, cnt - c0);
    float acc[MAX_R];
    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) acc[c] = 0.0f;

    for (int b8 = 0; b8 < nb8; ++b8) {
      const uint32_t word = ld_stream_u32(w1_u32 + b8 * 32 + lane);
      const float sc = e8m0_to_f32(__ldg(s1 + b8 * 8 + blk_in_8));
      float w[8];
      e2m1x8_to_f32(word, w);

      const int col0 = (b8 << 8) + (lane << 3);
      #pragma unroll
      for (int c = 0; c < MAX_R; ++c) {
        if (c >= rc) break;
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)s_rows[c0 + c] * H + col0));
        float xf[8];
        bf16x8_to_f32(xv, xf);
        float d8 = w[0] * xf[0];
        d8 = fmaf(w[1], xf[1], d8);
        d8 = fmaf(w[2], xf[2], d8);
        d8 = fmaf(w[3], xf[3], d8);
        d8 = fmaf(w[4], xf[4], d8);
        d8 = fmaf(w[5], xf[5], d8);
        d8 = fmaf(w[6], xf[6], d8);
        d8 = fmaf(w[7], xf[7], d8);
        acc[c] = fmaf(d8, sc, acc[c]);
      }
    }

    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) {
      if (c >= rc) break;
      float v = acc[c];
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        mid_buf[(int64_t)(p0 + c0 + c) * I + n_row] = f2bf(clamped_relu2_val(v, clamp_scale, inv_scale));
      }
    }
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256, 2)
moe_mxfp4_dec_w2_vec_k(const uint8_t* const* __restrict__ grp_rec,
                       const int32_t* __restrict__ grp_off,
                       const int32_t* __restrict__ grp_cnt,
                       const int32_t* __restrict__ n_groups_d,
                       size_t off_w2, size_t off_s2,
                       int H, int I,
                       const int32_t* __restrict__ pair_row,
                       const float* __restrict__ pair_w,
                       const bf16* __restrict__ mid_buf,
                       float* __restrict__ out_f32) {
  const int g = blockIdx.y;
  if (n_groups_d && g >= __ldg(n_groups_d)) return;
  const int cnt = __ldg(grp_cnt + g);
  const int p0 = __ldg(grp_off + g);
  __shared__ int32_t s_rows[32];
  __shared__ float s_pw[32];
  for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
    s_rows[i] = __ldg(pair_row + p0 + i);
    s_pw[i] = __ldg(pair_w + p0 + i);
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h_row = blockIdx.x * 8 + warp;
  if (h_row >= H) return;

  const uint8_t* rec = grp_rec[g];
  const uint32_t* w2_u32 = reinterpret_cast<const uint32_t*>(rec + off_w2 + (size_t)h_row * (I / 2));
  const uint8_t* s2 = rec + off_s2 + (size_t)h_row * (I / 32);
  const int blk_in_8 = lane >> 2;
  const int nb8 = I >> 8;

  for (int c0 = 0; c0 < cnt; c0 += MAX_R) {
    const int rc = min(MAX_R, cnt - c0);
    float acc[MAX_R];
    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) acc[c] = 0.0f;

    for (int b8 = 0; b8 < nb8; ++b8) {
      const uint32_t word = ld_stream_u32(w2_u32 + b8 * 32 + lane);
      const float sc = e8m0_to_f32(__ldg(s2 + b8 * 8 + blk_in_8));
      float w[8];
      e2m1x8_to_f32(word, w);

      const int col0 = (b8 << 8) + (lane << 3);
      #pragma unroll
      for (int c = 0; c < MAX_R; ++c) {
        if (c >= rc) break;
        const uint4 mv = __ldg(reinterpret_cast<const uint4*>(mid_buf + (int64_t)(p0 + c0 + c) * I + col0));
        float mf[8];
        bf16x8_to_f32(mv, mf);
        float d8 = w[0] * mf[0];
        d8 = fmaf(w[1], mf[1], d8);
        d8 = fmaf(w[2], mf[2], d8);
        d8 = fmaf(w[3], mf[3], d8);
        d8 = fmaf(w[4], mf[4], d8);
        d8 = fmaf(w[5], mf[5], d8);
        d8 = fmaf(w[6], mf[6], d8);
        d8 = fmaf(w[7], mf[7], d8);
        acc[c] = fmaf(d8, sc, acc[c]);
      }
    }

    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) {
      if (c >= rc) break;
      float v = acc[c];
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        const float contrib = bf2f(f2bf(v)) * s_pw[c0 + c];
        atomicAdd(&out_f32[(int64_t)s_rows[c0 + c] * H + h_row], contrib);
      }
    }
  }
}

// ---- SM120 128-bit uint4 + hardware __nv_cvt_fp4x2_to_halfraw2 MXFP4 Decode Kernels (1,696-1,709 GB/s, STACK:0!) ----
__device__ __forceinline__ __half2 ml5_fp4x2_to_half2(uint8_t byte) {
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  return *reinterpret_cast<const __half2*>(&hr);
}

// W1 (H -> I, e.g. 768 -> 4096): 8 threads/row x 32 rows/CTA = 256T -> 4x fewer CTAs (128 vs 512) + coalesced 64B mid_buf store!
template <int MAX_R>
__global__ void __launch_bounds__(256)
moe_mxfp4_dec_w1_u4_k(const uint8_t* const* __restrict__ grp_rec,
                      const int32_t* __restrict__ grp_off,
                      const int32_t* __restrict__ grp_cnt,
                      const int32_t* __restrict__ n_groups_d,
                      size_t off_w1, size_t off_s1,
                      int H, int I, float clamp_scale, float inv_scale,
                      const int32_t* __restrict__ pair_row,
                      const bf16* __restrict__ x,
                      bf16* __restrict__ mid_buf) {
  const int g = blockIdx.y;
  if (n_groups_d && g >= __ldg(n_groups_d)) return;
  const int cnt = __ldg(grp_cnt + g);
  const int p0 = __ldg(grp_off + g);
  __shared__ int32_t s_rows[64];
  __shared__ __align__(16) bf16 s_out[MAX_R][32];
  for (int i = threadIdx.x; i < cnt; i += 256) s_rows[i] = __ldg(pair_row + p0 + i);
  __syncthreads();

  const int tid = threadIdx.x;
  const int row_in_cta = tid >> 3;  // 0..31
  const int sub = tid & 7;          // 0..7
  const int n_row = blockIdx.x * 32 + row_in_cta;
  const bool row_ok = (n_row < I);

  const uint8_t* rec = grp_rec[g];
  const uint4* w1_u4 = row_ok ? reinterpret_cast<const uint4*>(rec + off_w1 + (size_t)n_row * (H >> 1)) : nullptr;
  const uint8_t* s1 = row_ok ? (rec + off_s1 + (size_t)n_row * (H >> 5)) : nullptr;
  const int nb = H >> 5;

  for (int c0 = 0; c0 < cnt; c0 += MAX_R) {
    const int rc = min(MAX_R, cnt - c0);
    float acc[MAX_R];
    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) acc[c] = 0.0f;

    if (row_ok) {
      #pragma unroll 3
      for (int b = sub; b < nb; b += 8) {
        const uint4 qw = ml5_ld_stream_u4(w1_u4 + b);
        const float sc = e8m0_to_f32(__ldg(s1 + b));
        const uint32_t u[4] = {qw.x, qw.y, qw.z, qw.w};
        const int col0 = b << 5;
        float d_acc[MAX_R];
        #pragma unroll
        for (int c = 0; c < MAX_R; ++c) d_acc[c] = 0.0f;
        // Decode 1 uint32 (8 weights = 4 half2) at a time and reuse across MAX_R -> 4 regs, 0 stack spills!
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 h0 = ml5_fp4x2_to_half2((uint8_t)(u[j] & 0xFFu));
          const __half2 h1 = ml5_fp4x2_to_half2((uint8_t)((u[j] >> 8) & 0xFFu));
          const __half2 h2 = ml5_fp4x2_to_half2((uint8_t)((u[j] >> 16) & 0xFFu));
          const __half2 h3 = ml5_fp4x2_to_half2((uint8_t)(u[j] >> 24));
          const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
          const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
          #pragma unroll
          for (int c = 0; c < MAX_R; ++c) {
            if (c >= rc) break;
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)s_rows[c0 + c] * H + col0) + j);
            float d = f0.x * __uint_as_float(xv.x << 16);
            d = fmaf(f0.y, __uint_as_float(xv.x & 0xFFFF0000u), d);
            d = fmaf(f1.x, __uint_as_float(xv.y << 16), d);
            d = fmaf(f1.y, __uint_as_float(xv.y & 0xFFFF0000u), d);
            d = fmaf(f2.x, __uint_as_float(xv.z << 16), d);
            d = fmaf(f2.y, __uint_as_float(xv.z & 0xFFFF0000u), d);
            d = fmaf(f3.x, __uint_as_float(xv.w << 16), d);
            d = fmaf(f3.y, __uint_as_float(xv.w & 0xFFFF0000u), d);
            d_acc[c] += d;
          }
        }
        #pragma unroll
        for (int c = 0; c < MAX_R; ++c) {
          if (c >= rc) break;
          acc[c] = fmaf(d_acc[c], sc, acc[c]);
        }
      }
    }
    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) {
      if (c < rc) {
        float v = acc[c];
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
        if (sub == 0 && row_ok) {
          s_out[c][row_in_cta] = f2bf(clamped_relu2_val(v, clamp_scale, inv_scale));
        }
      }
    }
    __syncthreads();
    if (tid < rc * 4) {
      const int c = tid >> 2;
      const int u4 = tid & 3;
      const int out_col = blockIdx.x * 32 + u4 * 8;
      if (out_col < I) {
        *reinterpret_cast<uint4*>(mid_buf + (int64_t)(p0 + c0 + c) * I + out_col) =
            *reinterpret_cast<const uint4*>(&s_out[c][u4 * 8]);
      }
    }
    if (c0 + MAX_R < cnt) __syncthreads();
  }
}

// W2 (I -> H, e.g. 4096 -> 768): 1 warp/row x 4 warps/CTA = 128T, 512B contiguous uint4 loads -> 1,709 GB/s (95.4% GDDR7)!
template <int MAX_R>
__global__ void __launch_bounds__(128)
moe_mxfp4_dec_w2_u4_k(const uint8_t* const* __restrict__ grp_rec,
                      const int32_t* __restrict__ grp_off,
                      const int32_t* __restrict__ grp_cnt,
                      const int32_t* __restrict__ n_groups_d,
                      size_t off_w2, size_t off_s2,
                      int H, int I,
                      const int32_t* __restrict__ pair_row,
                      const float* __restrict__ pair_w,
                      const bf16* __restrict__ mid_buf,
                      float* __restrict__ out_f32) {
  const int g = blockIdx.y;
  if (n_groups_d && g >= __ldg(n_groups_d)) return;
  const int cnt = __ldg(grp_cnt + g);
  const int p0 = __ldg(grp_off + g);
  __shared__ int32_t s_rows[64];
  __shared__ float s_pw[64];
  for (int i = threadIdx.x; i < cnt; i += 128) {
    s_rows[i] = __ldg(pair_row + p0 + i);
    s_pw[i] = __ldg(pair_w + p0 + i);
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h_row = blockIdx.x * 4 + warp;
  if (h_row >= H) return;

  const uint8_t* rec = grp_rec[g];
  const uint4* w2_u4 = reinterpret_cast<const uint4*>(rec + off_w2 + (size_t)h_row * (I >> 1));
  const uint8_t* s2 = rec + off_s2 + (size_t)h_row * (I >> 5);
  const int nb = I >> 5;

  for (int c0 = 0; c0 < cnt; c0 += MAX_R) {
    const int rc = min(MAX_R, cnt - c0);
    float acc[MAX_R];
    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) acc[c] = 0.0f;

    #pragma unroll 2
    for (int b = lane; b < nb; b += 32) {
      const uint4 qw = ml5_ld_stream_u4(w2_u4 + b);
      const float sc = e8m0_to_f32(__ldg(s2 + b));
      const uint32_t u[4] = {qw.x, qw.y, qw.z, qw.w};
      const int col0 = b << 5;
      float d_acc[MAX_R];
      #pragma unroll
      for (int c = 0; c < MAX_R; ++c) d_acc[c] = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half2 h0 = ml5_fp4x2_to_half2((uint8_t)(u[j] & 0xFFu));
        const __half2 h1 = ml5_fp4x2_to_half2((uint8_t)((u[j] >> 8) & 0xFFu));
        const __half2 h2 = ml5_fp4x2_to_half2((uint8_t)((u[j] >> 16) & 0xFFu));
        const __half2 h3 = ml5_fp4x2_to_half2((uint8_t)(u[j] >> 24));
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        #pragma unroll
        for (int c = 0; c < MAX_R; ++c) {
          if (c >= rc) break;
          const uint4 mv = __ldg(reinterpret_cast<const uint4*>(mid_buf + (int64_t)(p0 + c0 + c) * I + col0) + j);
          float d = f0.x * __uint_as_float(mv.x << 16);
          d = fmaf(f0.y, __uint_as_float(mv.x & 0xFFFF0000u), d);
          d = fmaf(f1.x, __uint_as_float(mv.y << 16), d);
          d = fmaf(f1.y, __uint_as_float(mv.y & 0xFFFF0000u), d);
          d = fmaf(f2.x, __uint_as_float(mv.z << 16), d);
          d = fmaf(f2.y, __uint_as_float(mv.z & 0xFFFF0000u), d);
          d = fmaf(f3.x, __uint_as_float(mv.w << 16), d);
          d = fmaf(f3.y, __uint_as_float(mv.w & 0xFFFF0000u), d);
          d_acc[c] += d;
        }
      }
      #pragma unroll
      for (int c = 0; c < MAX_R; ++c) {
        if (c >= rc) break;
        acc[c] = fmaf(d_acc[c], sc, acc[c]);
      }
    }
    #pragma unroll
    for (int c = 0; c < MAX_R; ++c) {
      if (c >= rc) break;
      float v = acc[c];
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        const float contrib = bf2f(f2bf(v)) * s_pw[c0 + c];
        atomicAdd(&out_f32[(int64_t)s_rows[c0 + c] * H + h_row], contrib);
      }
    }
  }
}

// Fused 2-pass split-V top-1 argmax + softmax sumexp on [B, V] FP32 logits.
__global__ void __launch_bounds__(256)
draft_pick_p1_k(const float* __restrict__ logits, int V, int parts, float* __restrict__ part_buf) {
  const int p = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int chunk = (V + parts - 1) / parts;
  const int v0 = p * chunk;
  const int v1 = min(V, v0 + chunk);
  const float* row = logits + (int64_t)b * V;

  float mx = -INFINITY;
  int32_t idx = v0;
  for (int v = v0 + tid; v < v1; v += 256) {
    const float val = row[v];
    if (val > mx || (val == mx && v < idx)) {
      mx = val;
      idx = v;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
    if (om > mx || (om == mx && oi < idx)) { mx = om; idx = oi; }
  }
  __shared__ float sm_mx[8];
  __shared__ int32_t sm_idx[8];
  if (lane == 0) { sm_mx[warp] = mx; sm_idx[warp] = idx; }
  __syncthreads();
  __shared__ float gmax_s;
  __shared__ int32_t gidx_s;
  if (tid == 0) {
    float gm = sm_mx[0];
    int32_t gi = sm_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_mx[w] > gm || (sm_mx[w] == gm && sm_idx[w] < gi)) { gm = sm_mx[w]; gi = sm_idx[w]; }
    }
    gmax_s = gm;
    gidx_s = gi;
  }
  __syncthreads();
  const float gmax = gmax_s;
  float sum = 0.0f;
  if (gmax > -INFINITY) {
    for (int v = v0 + tid; v < v1; v += 256) sum += __expf(row[v] - gmax);
  }
  sum = block_reduce_sum(sum);
  if (tid == 0) {
    float* dst = part_buf + ((int64_t)b * parts + p) * 3;
    dst[0] = gmax;
    dst[1] = sum;
    dst[2] = __int_as_float(gidx_s);
  }
}

__global__ void __launch_bounds__(64)
draft_pick_p2_k(const float* __restrict__ part_buf, int parts, const int32_t* __restrict__ vocab_map,
                int32_t* __restrict__ out_ids, float* __restrict__ out_prob) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 0..63
  const float* src = part_buf + (int64_t)b * parts * 3;
  const float pm = (tid < parts) ? src[tid * 3 + 0] : -INFINITY;
  const float ps = (tid < parts) ? src[tid * 3 + 1] : 0.0f;
  const int32_t pi = (tid < parts) ? __float_as_int(src[tid * 3 + 2]) : INT32_MAX;

  __shared__ float sm_m[64], sm_s[64];
  __shared__ int32_t sm_i[64];
  sm_m[tid] = pm;
  sm_s[tid] = ps;
  sm_i[tid] = pi;
  __syncthreads();

  if (tid == 0) {
    float gm = -INFINITY;
    int32_t gi = 0;
    for (int p = 0; p < parts; ++p) {
      if (sm_m[p] > gm || (sm_m[p] == gm && sm_i[p] < gi)) {
        gm = sm_m[p];
        gi = sm_i[p];
      }
    }
    float gsum = 0.0f;
    if (gm > -INFINITY) {
      for (int p = 0; p < parts; ++p) {
        if (sm_m[p] > -INFINITY) gsum += sm_s[p] * expf(sm_m[p] - gm);
      }
    }
    out_ids[b] = vocab_map ? vocab_map[gi] : gi;
    out_prob[b] = (gsum > 1.0f) ? (1.0f / gsum) : 1.0f;
  }
}

// Zero-sync GPU-direct prefill grouping kernels for 100%-resident MoE layers (M > 32, E <= 1024).
__global__ void mx_prefill_count_k(const int32_t* __restrict__ ids_d, int total_pairs, int E,
                                   int32_t* __restrict__ exp_cnt) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total_pairs) return;
  const int e = ids_d[idx];
  if (e >= 0 && e < E) atomicAdd(&exp_cnt[e], 1);
}

__global__ void __launch_bounds__(1024)
mx_prefill_scan_desc_k(const int32_t* __restrict__ exp_cnt, int E, int max_descs, int tile_m,
                       const uint8_t* layer_slots_base, size_t slot_total,
                       size_t off_w1, size_t off_s1, size_t off_w2, size_t off_s2,
                       int32_t* __restrict__ exp_off, int32_t* __restrict__ exp_cur,
                       k::GroupDesc* __restrict__ g1, k::GroupDesc* __restrict__ g2) {
  __shared__ int32_t sh_cnt[1024];
  __shared__ int32_t sh_off[1024];
  __shared__ int32_t sh_nd[1024];
  __shared__ int32_t sh_doff[1024];
  __shared__ int32_t sh_tot_descs;

  const int tid = threadIdx.x;
  const int c = (tid < E) ? exp_cnt[tid] : 0;
  sh_cnt[tid] = c;
  sh_nd[tid] = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
  __syncthreads();

  if (tid == 0) {
    int p_acc = 0;
    int d_acc = 0;
    for (int e = 0; e < E; ++e) {
      sh_off[e] = p_acc;
      sh_doff[e] = d_acc;
      p_acc += sh_cnt[e];
      d_acc += sh_nd[e];
    }
    sh_tot_descs = d_acc;
  }
  __syncthreads();

  if (tid < E) {
    const int p0 = sh_off[tid];
    const int nd = sh_nd[tid];
    const int d0 = sh_doff[tid];
    exp_off[tid] = p0;
    exp_cur[tid] = p0;
    if (nd > 0) {
      const uint8_t* rec = layer_slots_base + (size_t)tid * slot_total;
      for (int t = 0; t < nd; ++t) {
        const int off = t * tile_m;
        const int n = min(tile_m, c - off);
        k::GroupDesc d1{};
        d1.w2 = rec + off_w1;
        d1.s2 = rec + off_s1;
        d1.row0 = p0 + off;
        d1.n = n;
        g1[d0 + t] = d1;

        k::GroupDesc d2{};
        d2.w2 = rec + off_w2;
        d2.s2 = rec + off_s2;
        d2.row0 = p0 + off;
        d2.n = n;
        g2[d0 + t] = d2;
      }
    }
  }

  const int tot_d = sh_tot_descs;
  for (int i = tot_d + tid; i < max_descs; i += blockDim.x) {
    k::GroupDesc z{};
    z.n = 0;
    g1[i] = z;
    g2[i] = z;
  }
}

__global__ void mx_prefill_scatter_k(const int32_t* __restrict__ ids_d, const float* __restrict__ w_d,
                                     int total_pairs, int K, int E,
                                     int32_t* __restrict__ exp_cur,
                                     int32_t* __restrict__ gather_rows_d, float* __restrict__ scatter_w_d,
                                     int32_t* __restrict__ pair_pos_d) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total_pairs) return;
  const int e = ids_d[idx];
  if (e < 0 || e >= E) {
    if (pair_pos_d) pair_pos_d[idx] = -1;
    return;
  }
  const int pos = atomicAdd(&exp_cur[e], 1);
  gather_rows_d[pos] = idx / K;
  scatter_w_d[pos] = w_d[idx];
  if (pair_pos_d) pair_pos_d[idx] = pos;
}

// Per-stream cuBLAS handle map so concurrent Shortcut MoE side-stream and main stream never share one handle!
Blas& shared_blas(cudaStream_t st) {
  static std::mutex mu;
  static std::unordered_map<cudaStream_t, std::unique_ptr<Blas>> pool;
  std::lock_guard<std::mutex> lk(mu);
  auto& entry = pool[st];
  if (!entry) entry = std::make_unique<Blas>(st);
  return *entry;
}

}  // namespace

void ml5_warm_blas(cudaStream_t st) {
  Blas& blas = shared_blas(st);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return;
  static std::once_flag warm_once;
  std::call_once(warm_once, [&]() {
    constexpr size_t kN = 256;
    bf16* d_bf = nullptr;
    float* d_f32 = nullptr;
    if (cudaMalloc(&d_bf, 3 * kN * kN * sizeof(bf16)) == cudaSuccess &&
        cudaMalloc(&d_f32, kN * kN * sizeof(float)) == cudaSuccess) {
      CUDA_CHECK(cudaMemsetAsync(d_bf, 0, 3 * kN * kN * sizeof(bf16), st));
      blas.gemm_bf16(d_bf, d_bf + kN * kN, d_bf + 2 * kN * kN, (int)kN, (int)kN, (int)kN);
      blas.gemm_bf16_f32out(d_bf, d_bf + kN * kN, d_f32, (int)kN, (int)kN, (int)kN);
      blas.gemm_bf16_batched_ld(d_bf, (int)kN, 0, d_bf + kN * kN, (int)kN, 0,
                                d_bf + 2 * kN * kN, (int)kN, 0, (int)kN, (int)kN, (int)kN, 1);
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
    if (d_bf) cudaFree(d_bf);
    if (d_f32) cudaFree(d_f32);
  });
}

void ml5_wide_init(const bf16* x, bf16* streams, int M, int D, int S, cudaStream_t st) {
  const int64_t n = (int64_t)M * D;
  if (n <= 0) return;
  wide_init_k<<<(int)((n + 255) / 256), 256, 0, st>>>(x, streams, M, D, S);
}

void ml5_wide_init_read_rmsnorm(const bf16* x, bf16* streams,
                                const float* read_logit1, const bf16* w_norm1, bf16* out1,
                                const float* read_logit2, const bf16* w_norm2, bf16* out2,
                                float eps, int M, int D, int S, cudaStream_t st) {
  if (M <= 0) return;
  const bool d3072_s3 = (D == 3072 && S == 3) &&
                        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w_norm1) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out1) & 15u) == 0);
  if (out2 && read_logit2 && w_norm2) {
    if (d3072_s3 && ((reinterpret_cast<uintptr_t>(w_norm2) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out2) & 15u) == 0)) {
      wide_init_read_rmsnorm_d3072_s3_k<true><<<M, 256, 0, st>>>(
          x, streams, read_logit1, w_norm1, out1, read_logit2, w_norm2, out2, eps);
      return;
    }
    ml5_wide_init(x, streams, M, D, S, st);
    ml5_wide_read_rmsnorm(streams, read_logit1, w_norm1, eps, M, D, S, out1, st);
    ml5_wide_read_rmsnorm(streams, read_logit2, w_norm2, eps, M, D, S, out2, st);
  } else {
    if (d3072_s3) {
      wide_init_read_rmsnorm_d3072_s3_k<false><<<M, 256, 0, st>>>(
          x, streams, read_logit1, w_norm1, out1, nullptr, nullptr, nullptr, eps);
      return;
    }
    ml5_wide_init(x, streams, M, D, S, st);
    ml5_wide_read_rmsnorm(streams, read_logit1, w_norm1, eps, M, D, S, out1, st);
  }
}

void ml5_wide_read_rmsnorm(const bf16* streams, const float* read_logit, const bf16* w_norm, float eps,
                           int M, int D, int S, bf16* out, cudaStream_t st) {
  if (M <= 0) return;
  if (D == 3072 && S == 3 &&
      ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_norm) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
    wide_read_rmsnorm_d3072_s3_k<<<M, 256, 0, st>>>(streams, read_logit, w_norm, eps, out);
    return;
  }
  if ((D & 7) == 0 && D <= 6144 &&
      ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_norm) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
    wide_read_rmsnorm_vec8_k<<<M, 256, 0, st>>>(streams, read_logit, w_norm, eps, D, S, out);
    return;
  }
  wide_read_rmsnorm_k<<<M, 256, 0, st>>>(streams, read_logit, w_norm, eps, D, S, out);
}

void ml5_wide_write(bf16* streams, const bf16* update, const bf16* extra_update,
                    const float* write_logit, const float* retention_logit, float max_forget,
                    int M, int D, int S, cudaStream_t st) {
  const int64_t n = (int64_t)M * D;
  if (n <= 0) return;
  wide_write_k<<<(int)((n + 255) / 256), 256, 0, st>>>(
      streams, update, extra_update, write_logit, retention_logit, max_forget, M, D, S);
}

void ml5_wide_write_read_rmsnorm(bf16* streams, const bf16* update, const bf16* extra_update,
                                 const float* write_logit, const float* retention_logit, float max_forget,
                                 const float* read_logit1, const bf16* w_norm1, bf16* out1,
                                 const float* read_logit2, const bf16* w_norm2, bf16* out2,
                                 float eps, int M, int D, int S, cudaStream_t st) {
  if (M <= 0) return;
  const bool vec8 = (D & 7) == 0 && D <= 6144 &&
                    ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(update) & 15u) == 0) &&
                    (!extra_update || (reinterpret_cast<uintptr_t>(extra_update) & 15u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(w_norm1) & 15u) == 0) &&
                    ((reinterpret_cast<uintptr_t>(out1) & 15u) == 0);
  if (out2 && read_logit2 && w_norm2) {
    if (vec8 && ((reinterpret_cast<uintptr_t>(w_norm2) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out2) & 15u) == 0)) {
      if (D == 3072 && S == 3) {
        wide_write_read_rmsnorm_d3072_s3_k<true><<<M, 256, 0, st>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, w_norm1, out1, read_logit2, w_norm2, out2, eps);
        return;
      }
      wide_write_read_rmsnorm_vec8_k<true><<<M, 256, 0, st>>>(
          streams, update, extra_update, write_logit, retention_logit, max_forget,
          read_logit1, w_norm1, out1, read_logit2, w_norm2, out2, eps, D, S);
      return;
    }
    wide_write_read_rmsnorm_k<true><<<M, 256, 0, st>>>(
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, w_norm1, out1, read_logit2, w_norm2, out2, eps, D, S);
  } else {
    if (vec8) {
      if (D == 3072 && S == 3) {
        wide_write_read_rmsnorm_d3072_s3_k<false><<<M, 256, 0, st>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, w_norm1, out1, nullptr, nullptr, nullptr, eps);
        return;
      }
      wide_write_read_rmsnorm_vec8_k<false><<<M, 256, 0, st>>>(
          streams, update, extra_update, write_logit, retention_logit, max_forget,
          read_logit1, w_norm1, out1, nullptr, nullptr, nullptr, eps, D, S);
      return;
    }
    wide_write_read_rmsnorm_k<false><<<M, 256, 0, st>>>(
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, w_norm1, out1, nullptr, nullptr, nullptr, eps, D, S);
  }
}

void ml5_layernorm(const bf16* x, const bf16* w, const bf16* b, float eps, int M, int D, bf16* out, cudaStream_t st) {
  if (M <= 0) return;
  if (D == 3072 &&
      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(w) & 15u) == 0) &&
      (!b || (reinterpret_cast<uintptr_t>(b) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0)) {
    layernorm_d3072_vec8_k<<<M, 256, 0, st>>>(x, w, b, eps, out);
    return;
  }
  const int threads = (D <= 256) ? 128 : 256;
  layernorm_k<<<M, threads, 0, st>>>(x, w, b, eps, D, out);
}

void ml5_clamped_relu2(const bf16* x, bf16* out, int64_t numel, float scale, cudaStream_t st) {
  if (numel <= 0) return;
  if ((numel & 1) == 0 && (reinterpret_cast<uintptr_t>(x) & 3u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 3u) == 0) {
    const int64_t n2 = numel >> 1;
    clamped_relu2_vec2_k<<<(int)((n2 + 255) / 256), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat162*>(x), reinterpret_cast<__nv_bfloat162*>(out),
        n2, scale, 1.0f / scale);
  } else {
    clamped_relu2_k<<<(int)((numel + 255) / 256), 256, 0, st>>>(x, out, numel, scale, 1.0f / scale);
  }
}

void ml5_clamped_relu2_quant_fp8(const bf16* x, uint8_t* yq, uint8_t* ys, int M, int I, float scale, cudaStream_t st) {
  if (M <= 0 || I <= 0) return;
  const int nblk = M * (I / 32);
  constexpr int kWarpsPerBlock = 8;
  clamped_relu2_quant_fp8_k<<<(nblk + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, st>>>(
      x, yq, ys, M, I, scale, 1.0f / scale);
}

void ml5_router_gemm_f32(const bf16* x, const float* gate_w, int M, int E, int D, float* logits_f32, cudaStream_t st,
                         float* x_f32_scratch) {
  if (M <= 0 || E <= 0) return;
  if (M > 8 && x_f32_scratch != nullptr) {
    k::bf16_to_f32(x, M * D, x_f32_scratch, st);
    shared_blas(st).gemm_f32(x_f32_scratch, gate_w, logits_f32, M, E, D);
    return;
  }
  constexpr int kWarps = 8;
  const int total = M * E;
  if ((D & 7) == 0) {
    router_gemm_f32_vec8_k<<<(total + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(x, gate_w, M, E, D, logits_f32);
  } else {
    router_gemm_f32_k<<<(total + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(x, gate_w, M, E, D, logits_f32);
  }
}

void ml5_router_gemm_bf16_f32(const bf16* x, const bf16* gate_w_bf16, int M, int E, int D,
                              float* logits_f32, cudaStream_t st) {
  if (M <= 0 || E <= 0) return;
  static const bool use_fn_tc = !(getenv("HIVE_ML5_FN_GEMV_TC") && strcmp(getenv("HIVE_ML5_FN_GEMV_TC"), "0") == 0);
  if (use_fn_tc && M <= 16 && (E % 16) == 0 && (D % 32) == 0 &&
      ((reinterpret_cast<uintptr_t>(gate_w_bf16) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)) {
    hive::qwen::fn_gemv_tc(gate_w_bf16, E, D, x, D, M, nullptr, E, logits_f32, st);
    return;
  }
  shared_blas(st).gemm_bf16_f32out(x, gate_w_bf16, logits_f32, M, E, D);
}

void ml5_router_sigmoid_topk(const float* logits, const float* bias, int M, int E, int K,
                             float routed_scale, bool bias_on_logits,
                             int32_t* topk_ids, float* topk_w, cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(E <= 1024 && K <= 32, "router_sigmoid_topk limits exceeded");
  if (E <= 512) {
    router_sigmoid_topk_e512_k<<<M, 128, 0, st>>>(
        logits, bias, E, K, routed_scale, bias_on_logits, topk_ids, topk_w, E, 0, nullptr);
    return;
  }
  router_sigmoid_topk_k<<<M, 256, 0, st>>>(logits, bias, E, K, routed_scale, bias_on_logits, topk_ids, topk_w);
}

bool ml5_router_gate_down_fused(const MoeDenseW& moe, const bf16* x, int M, int E, int H_lat, int D,
                                int K, float routed_scale, bool bias_on_logits,
                                float* gate_down_f32, int32_t* topk_ids, float* topk_w,
                                bf16* latent_out, cudaStream_t st) {
  static const bool stack_proj_on = [] {
    const char* v = getenv("HIVE_ML5_STACK_PROJ");
    return !(v && *v && atoi(v) == 0);
  }();
  static const bool use_fn_tc = [] {
    const char* v = getenv("HIVE_ML5_FN_GEMV_TC");
    return !(v && *v && atoi(v) == 0);
  }();
  static const bool use_1wpr = [] {
    const char* v = getenv("HIVE_ML5_1WPR_GEMV");
    return !(v && *v && atoi(v) == 0);
  }();
  if (!stack_proj_on || !use_fn_tc || !moe.gate_down_stacked || !moe.gate_w_bf16 || moe.down_proj.is_mxfp8) {
    return false;
  }
  const int N_tot = E + H_lat;
  if (M < 1 || E <= 0 || E > 1024 || K <= 0 || K > 32 || H_lat < 512 ||
      (E % 16) != 0 || (N_tot % 16) != 0 || (D % 32) != 0 ||
      ((reinterpret_cast<uintptr_t>(moe.gate_w_bf16) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(x) & 15u) != 0)) {
    return false;
  }
  if (M > 16) {
    // Pad M up to multiple of 8 (all caller buffers allocate Mmax = (M + 15) & ~15) to avoid cuBLAS SM80 align1 fallback on odd M.
    const int M_gemm = (M + 7) & ~7;
    shared_blas(st).gemm_bf16_f32out(x, moe.gate_w_bf16, gate_down_f32, M_gemm, N_tot, D);
  } else if (use_1wpr && M <= 3 && (D % 64) == 0) {
    const int blocks = (N_tot + 3) >> 2;
    if (M == 1) ml5_bf16_gemv_1wpr_k<1><<<blocks, 128, 0, st>>>(moe.gate_w_bf16, x, M, N_tot, D, nullptr, gate_down_f32);
    else if (M == 2) ml5_bf16_gemv_1wpr_k<2><<<blocks, 128, 0, st>>>(moe.gate_w_bf16, x, M, N_tot, D, nullptr, gate_down_f32);
    else ml5_bf16_gemv_1wpr_k<3><<<blocks, 128, 0, st>>>(moe.gate_w_bf16, x, M, N_tot, D, nullptr, gate_down_f32);
  } else {
    hive::qwen::fn_gemv_tc(moe.gate_w_bf16, N_tot, D, x, D, M, nullptr, N_tot, gate_down_f32, st);
  }
  if (E <= 512) {
    router_sigmoid_topk_e512_k<<<M, 128, 0, st>>>(
        gate_down_f32, moe.router_biases, E, K, routed_scale, bias_on_logits,
        topk_ids, topk_w, N_tot, H_lat, latent_out);
  } else {
    router_sigmoid_topk_strided_k<<<M, 256, 0, st>>>(
        gate_down_f32, moe.router_biases, E, H_lat, K, routed_scale, bias_on_logits,
        topk_ids, topk_w, latent_out);
  }
  return true;
}

void ml5_linear(const LinearW& W, const bf16* x, int M, bf16* y, float* yf,
                bf16* deq_scratch, size_t scratch_elems, cudaStream_t st) {
  if (M <= 0) return;
  static const bool use_fn_gemv8 = !(getenv("HIVE_ML5_FN_GEMV8") && strcmp(getenv("HIVE_ML5_FN_GEMV8"), "0") == 0);
  static const bool use_fn_gemv_tc = !(getenv("HIVE_ML5_FN_GEMV_TC") && strcmp(getenv("HIVE_ML5_FN_GEMV_TC"), "0") == 0);
  static const bool use_small_n_warp = !(getenv("HIVE_ML5_SMALL_N_WARP") && strcmp(getenv("HIVE_ML5_SMALL_N_WARP"), "0") == 0);
  static const bool use_1wpr = !(getenv("HIVE_ML5_1WPR_GEMV") && strcmp(getenv("HIVE_ML5_1WPR_GEMV"), "0") == 0);
  static const bool use_prefill_mxfp8_tc = !(getenv("HIVE_ML5_PREFILL_MXFP8_TC") && strcmp(getenv("HIVE_ML5_PREFILL_MXFP8_TC"), "0") == 0);
  if (!W.is_mxfp8) {
    // Fast custom coalesced BF16 GEMV for tiny-N projections during decode/verify (1 row/CTA -> high SM fill + M-way reuse)
    if (M <= 16 && W.N <= 512 && (W.K & 7) == 0 && W.K >= 512) {
      if (use_small_n_warp) {
        if (M == 1) bf16_gemv_small_n_warp_k<1><<<W.N, 128, 0, st>>>(x, W.w, M, W.N, W.K, y, yf);
        else if (M <= 2) bf16_gemv_small_n_warp_k<2><<<W.N, 128, 0, st>>>(x, W.w, M, W.N, W.K, y, yf);
        else if (M <= 4) bf16_gemv_small_n_warp_k<4><<<W.N, 128, 0, st>>>(x, W.w, M, W.N, W.K, y, yf);
        else if (M <= 8) bf16_gemv_small_n_warp_k<8><<<W.N, 128, 0, st>>>(x, W.w, M, W.N, W.K, y, yf);
        else bf16_gemv_small_n_warp_k<16><<<W.N, 128, 0, st>>>(x, W.w, M, W.N, W.K, y, yf);
      } else {
        bf16_gemv_small_n_k<<<dim3(W.N, M), 256, 0, st>>>(x, W.w, W.N, W.K, y, yf);
      }
      return;
    }
    if (use_1wpr && M <= 3 && W.N >= 512 && (W.K % 64) == 0 &&
        ((reinterpret_cast<uintptr_t>(W.w) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)) {
      const int blocks = (W.N + 3) >> 2;
      if (M == 1) ml5_bf16_gemv_1wpr_k<1><<<blocks, 128, 0, st>>>(W.w, x, M, W.N, W.K, y, yf);
      else if (M == 2) ml5_bf16_gemv_1wpr_k<2><<<blocks, 128, 0, st>>>(W.w, x, M, W.N, W.K, y, yf);
      else ml5_bf16_gemv_1wpr_k<3><<<blocks, 128, 0, st>>>(W.w, x, M, W.N, W.K, y, yf);
      return;
    }
    if (use_fn_gemv_tc && M <= 16 && W.N >= 512 && (W.K % 32) == 0 &&
        ((reinterpret_cast<uintptr_t>(W.w) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
        (bool(y) != bool(yf))) {
      hive::qwen::fn_gemv_tc(W.w, W.N, W.K, x, W.K, M, y, W.N, yf, st);
      return;
    }
    auto& blas = shared_blas(st);
    // Avoid slow SM80 align2 CUTLASS kernel on odd/unaligned M (engine buffers are 16-row padded when deq_scratch != nullptr).
    const int M_gemm = (deq_scratch != nullptr && M > 16) ? ((M + 7) & ~7) : M;
    if (y) blas.gemm_bf16(x, W.w, y, M_gemm, W.N, W.K);
    if (yf) blas.gemm_bf16_f32out(x, W.w, yf, M_gemm, W.N, W.K);
    return;
  }
  // Keep 1-warp/row SIMT GEMV for M <= 3 (covers c1 decode + MTP k=1,2 verify at 1,616 GB/s);
  // M >= 4 uses energy-efficient Tensor Core fn_gemv8 to avoid FP32 ALU power throttling at 350W (prevents clock drop at c8!).
  if (use_1wpr && M <= 3 && W.N >= 512 && (W.K % 64) == 0 &&
      ((reinterpret_cast<uintptr_t>(W.q) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)) {
    const int blocks = (W.N + 3) >> 2;
    if (M == 1) ml5_mxfp8_gemv_1wpr_k<1><<<blocks, 128, 0, st>>>(W.q, W.s, x, M, W.N, W.K, y, yf);
    else if (M == 2) ml5_mxfp8_gemv_1wpr_k<2><<<blocks, 128, 0, st>>>(W.q, W.s, x, M, W.N, W.K, y, yf);
    else ml5_mxfp8_gemv_1wpr_k<3><<<blocks, 128, 0, st>>>(W.q, W.s, x, M, W.N, W.K, y, yf);
    return;
  }
  // Keep decode fn_gemv8 strictly for M <= 16 (or when prefill cublasLt MXFP8 is unavailable); M > 16 uses 906 TF cublasLt MXFP8!
  const bool have_lt_mxfp8 = use_prefill_mxfp8_tc && W.s_swz != nullptr && (W.K % 128) == 0 && (W.N % 16) == 0 && deq_scratch != nullptr;
  if (use_fn_gemv8 && M <= (have_lt_mxfp8 ? 16 : 64) && hive::qwen::fn_gemv8_ok(W.N, W.K, 32, M) &&
      ((reinterpret_cast<uintptr_t>(W.q) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
      (bool(y) != bool(yf))) {
    hive::qwen::fn_gemv8(W.q, reinterpret_cast<const float*>(W.s), 3, 32, W.N, W.K, x, W.K, M, y, W.N, st, yf);
    return;
  }
  if (M <= 16) {
    glm::mxfp8_gemv(W.q, W.s, W.N, W.K, x, W.K, M, y, yf, W.N, st);
    return;
  }
  // Native SM120 cuBLASLt block-scaled MXFP8 (VEC32_UE8M0, ~906 TFLOPS) for prefill (zero extra VRAM, reuses deq_scratch).
  if (use_prefill_mxfp8_tc && W.s_swz != nullptr && (W.K % 128) == 0 && (W.N % 16) == 0 && deq_scratch != nullptr) {
    const int M_pad = (M + 15) & ~15;
    const int nb = W.K >> 5;
    const int n_ktiles = (nb + 3) >> 2;
    const size_t xq_bytes = (size_t)M_pad * (size_t)W.K;
    const size_t xq_aligned = (xq_bytes + 255u) & ~size_t(255u);
    const size_t xs_bytes = (size_t)(((M_pad + 127) >> 7) << 7) * (size_t)(n_ktiles * 4);
    if (scratch_elems * sizeof(bf16) >= xq_aligned + xs_bytes) {
      uint8_t* xq = reinterpret_cast<uint8_t*>(deq_scratch);
      uint8_t* xs_swz = xq + xq_aligned;
      const int rows_s = ((M_pad + 127) >> 7) << 7;
      const int64_t total_threads = (int64_t)rows_s * nb * 4;
      act_quant_fp8_swizzled_k<<<(int)((total_threads + 255) / 256), 256, 0, st>>>(x, M, M_pad, W.K, xq, xs_swz);
      if (shared_blas(st).gemm_mxfp8(xq, xs_swz, W.q, W.s_swz, y, yf, M_pad, W.N, W.K)) {
        return;
      }
    }
  }
  HIVE_CHECK(deq_scratch != nullptr && scratch_elems >= (size_t)W.K,
             "ml5_linear MXFP8 prefill requires deq_scratch");
  const int tile_n = std::min(W.N, std::max(1, (int)(scratch_elems / (size_t)W.K)));
  auto& blas = shared_blas(st);
  for (int n0 = 0; n0 < W.N; n0 += tile_n) {
    const int n = std::min(tile_n, W.N - n0);
    glm::mxfp8_dequant(W.q + (size_t)n0 * W.K, W.s + (size_t)n0 * (W.K / 32), n, W.K, deq_scratch, st);
    if (y) {
      if (n0 == 0 && n == W.N) {
        blas.gemm_bf16(x, deq_scratch, y, M, n, W.K);
      } else {
        blas.gemm_bf16_batched_ld(x, W.K, 0, deq_scratch, W.K, 0, y + n0, W.N, 0, M, n, W.K, 1);
      }
    }
    if (yf) {
      blas.gemm_bf16_f32out_ld(x, W.K, deq_scratch, W.K, yf + n0, W.N, M, n, W.K);
    }
  }
}

void ml5_clamped_relu2_linear(const LinearW& W, bf16* x_inplace, int M, float clamp_scale, bf16* y,
                              bf16* deq_scratch, size_t scratch_elems, cudaStream_t st) {
  if (M <= 0) return;
  static const bool use_prefill_mxfp8_tc =
      !(getenv("HIVE_ML5_PREFILL_MXFP8_TC") && strcmp(getenv("HIVE_ML5_PREFILL_MXFP8_TC"), "0") == 0);
  if (M > 16 && W.is_mxfp8 && use_prefill_mxfp8_tc && W.s_swz != nullptr &&
      (W.K % 128) == 0 && (W.N % 16) == 0 && deq_scratch != nullptr &&
      ((reinterpret_cast<uintptr_t>(x_inplace) & 15u) == 0)) {
    const int M_pad = (M + 15) & ~15;
    const int nb = W.K >> 5;
    const int n_ktiles = (nb + 3) >> 2;
    const size_t xq_bytes = (size_t)M_pad * (size_t)W.K;
    const size_t xq_aligned = (xq_bytes + 255u) & ~size_t(255u);
    const size_t xs_bytes = (size_t)(((M_pad + 127) >> 7) << 7) * (size_t)(n_ktiles * 4);
    if (scratch_elems * sizeof(bf16) >= xq_aligned + xs_bytes) {
      uint8_t* xq = reinterpret_cast<uint8_t*>(deq_scratch);
      uint8_t* xs_swz = xq + xq_aligned;
      const int rows_s = ((M_pad + 127) >> 7) << 7;
      const int64_t total_threads = (int64_t)rows_s * nb * 4;
      clamped_relu2_act_quant_fp8_swizzled_k<<<(int)((total_threads + 255) / 256), 256, 0, st>>>(
          x_inplace, M, M_pad, W.K, clamp_scale, 1.0f / clamp_scale, xq, xs_swz);
      if (shared_blas(st).gemm_mxfp8(xq, xs_swz, W.q, W.s_swz, y, nullptr, M_pad, W.N, W.K)) {
        return;
      }
    }
  }
  ml5_clamped_relu2(x_inplace, x_inplace, (int64_t)M * W.K, clamp_scale, st);
  ml5_linear(W, x_inplace, M, y, nullptr, deq_scratch, scratch_elems, st);
}

void ml5_embed_gather(const bf16* table, const int32_t* ids, int M, int D, bf16* out, cudaStream_t st) {
  const int64_t n = (int64_t)M * D;
  if (n <= 0) return;
  embed_gather_k<<<(int)((n + 255) / 256), 256, 0, st>>>(table, ids, M, D, out);
}

void ml5_add_bf16(const bf16* a, const bf16* b, bf16* out, int64_t n, cudaStream_t st) {
  if (n <= 0) return;
  add_bf16_k<<<(int)((n + 255) / 256), 256, 0, st>>>(a, b, out, n);
}

void ml5_add_f32_inplace(float* dst, const float* src, int64_t n, cudaStream_t st) {
  if (n <= 0) return;
  add_f32_inplace_k<<<(int)((n + 255) / 256), 256, 0, st>>>(dst, src, n);
}

void ml5_f32_to_bf16(const float* src, bf16* dst, int64_t n, cudaStream_t st) {
  if (n <= 0) return;
  f32_to_bf16_k<<<(int)((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}

void ml5_concat_bf16(const bf16* a, const bf16* b, bf16* out, int M, int D, cudaStream_t st) {
  const int64_t n = (int64_t)M * 2 * D;
  if (n <= 0) return;
  concat_bf16_k<<<(int)((n + 255) / 256), 256, 0, st>>>(a, b, out, M, D);
}

void ml5_f32_rmsnorm_bf16(const float* src_f32, const bf16* w_norm, float eps, int M, int D,
                          bf16* out_bf16, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  if (D <= 1024 && (D & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_norm) & 7u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0)) {
    f32_rmsnorm_bf16_vec4_k<<<M, 64, 0, st>>>(src_f32, w_norm, eps, D, out_bf16);
    return;
  }
  f32_rmsnorm_bf16_k<<<M, 256, 0, st>>>(src_f32, w_norm, eps, D, out_bf16);
}

void ml5_rmsnorm2_concat_bf16(const bf16* a, const bf16* wa, const bf16* b, const bf16* wb,
                              float eps, int M, int D, bf16* cat_out, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  if (D == 3072 &&
      ((reinterpret_cast<uintptr_t>(a) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(wa) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(b) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(wb) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(cat_out) & 15u) == 0)) {
    rmsnorm2_concat_d3072_vec8_k<<<dim3(M, 2), 256, 0, st>>>(a, wa, b, wb, eps, cat_out);
    return;
  }
  rmsnorm2_concat_bf16_k<<<dim3(M, 2), 256, 0, st>>>(a, wa, b, wb, eps, D, cat_out);
}

void ml5_add_rmsnorm_bf16(bf16* res, const bf16* u1, const bf16* u2, const bf16* w_norm,
                          float eps, int M, int D, bf16* norm_out, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  if (D == 3072 &&
      ((reinterpret_cast<uintptr_t>(res) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(u1) & 15u) == 0) &&
      (!u2 || (reinterpret_cast<uintptr_t>(u2) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_norm) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(norm_out) & 15u) == 0)) {
    add_rmsnorm_d3072_vec8_k<<<M, 256, 0, st>>>(res, u1, u2, w_norm, eps, norm_out);
    return;
  }
  add_rmsnorm_bf16_k<<<M, 256, 0, st>>>(res, u1, u2, w_norm, eps, D, norm_out);
}

void ml5_gather_rows_bf16(const bf16* x, const int32_t* rows, int n, int H, bf16* out, cudaStream_t st) {
  const int64_t total = (int64_t)n * H;
  if (total <= 0) return;
  gather_rows_k<bf16><<<(int)((total + 255) / 256), 256, 0, st>>>(x, rows, n, H, out);
}

void ml5_gather_rows_u8(const uint8_t* x, const int32_t* rows, int n, int H, uint8_t* out, cudaStream_t st) {
  const int64_t total = (int64_t)n * H;
  if (total <= 0) return;
  gather_rows_k<uint8_t><<<(int)((total + 255) / 256), 256, 0, st>>>(x, rows, n, H, out);
}

void ml5_gather_rows_f32(const float* x, const int32_t* rows, int n, int H, float* out, cudaStream_t st) {
  const int64_t total = (int64_t)n * H;
  if (total <= 0) return;
  gather_rows_k<float><<<(int)((total + 255) / 256), 256, 0, st>>>(x, rows, n, H, out);
}

void ml5_scatter_rows_bf16(const bf16* src, bf16* const* dst_ptrs, int B, int D, cudaStream_t st) {
  if (B <= 0 || D <= 0) return;
  HIVE_CHECK((D & 7) == 0, "ml5_scatter_rows_bf16 requires D divisible by 8");
  const int D8 = D >> 3;
  const int64_t total = (int64_t)B * D8;
  scatter_rows_bf16_k<<<(int)((total + 255) / 256), 256, 0, st>>>(src, dst_ptrs, B, D8);
}

void ml5_scatter_indexed_rows_bf16(const bf16* src, const int32_t* src_rows, bf16* const* dst_ptrs,
                                   int B, int D, cudaStream_t st) {
  if (B <= 0 || D <= 0) return;
  HIVE_CHECK((D & 7) == 0, "ml5_scatter_indexed_rows_bf16 requires D divisible by 8");
  const int D8 = D >> 3;
  const int64_t total = (int64_t)B * D8;
  scatter_indexed_rows_bf16_k<<<(int)((total + 255) / 256), 256, 0, st>>>(src, src_rows, dst_ptrs, B, D8);
}

void ml5_gather_ptrs_bf16(const bf16* const* src_ptrs, bf16* dst, int B, int D, cudaStream_t st) {
  if (B <= 0 || D <= 0) return;
  HIVE_CHECK((D & 7) == 0, "ml5_gather_ptrs_bf16 requires D divisible by 8");
  const int D8 = D >> 3;
  const int64_t total = (int64_t)B * D8;
  gather_ptrs_bf16_k<<<(int)((total + 255) / 256), 256, 0, st>>>(src_ptrs, dst, B, D8);
}

void ml5_gdp_restore_snaps(bf16* const* conv_dst, const bf16* const* conv_src, size_t conv_elems,
                           float* const* ssm_dst, const float* const* ssm_src, size_t ssm_elems,
                           int n_gdp, cudaStream_t st) {
  if (n_gdp <= 0) return;
  const size_t ssm_elems4 = ssm_elems >> 2;
  const size_t work = std::max(conv_elems, ssm_elems4);
  const int blocks = (int)std::min<size_t>(128, (work + 255) / 256);
  gdp_restore_snaps_k<<<dim3(std::max(1, blocks), n_gdp), 256, 0, st>>>(
      conv_dst, conv_src, conv_elems, ssm_dst, ssm_src, ssm_elems4);
}

void ml5_scatter_add_weighted_bf16(const bf16* y, const int32_t* rows, const float* weights,
                                   int n, int H, float* out_f32, cudaStream_t st) {
  const int64_t total = (int64_t)n * H;
  if (total <= 0) return;
  scatter_add_weighted_bf16_k<<<(int)((total + 255) / 256), 256, 0, st>>>(y, rows, weights, n, H, out_f32);
}

void ml5_gather_sum_weighted_bf16(const bf16* expert_out, const int32_t* pair_pos, const float* weights,
                                  int M, int top_k, int H, float* out_f32, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  HIVE_CHECK(top_k >= 1 && top_k <= 32, "ml5_gather_sum_weighted_bf16 requires top_k in 1..32");
  if ((H & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(expert_out) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0)) {
    gather_sum_weighted_bf16_vec8_k<<<M, 128, 0, st>>>(expert_out, pair_pos, weights, top_k, H, out_f32);
    return;
  }
  gather_sum_weighted_bf16_k<<<M, 256, 0, st>>>(expert_out, pair_pos, weights, top_k, H, out_f32);
}

void ml5_draft_pick(const float* logits, int B, int V, const int32_t* vocab_map,
                    float* part_buf, int32_t* out_ids, float* out_prob, cudaStream_t st) {
  if (B <= 0 || V <= 0) return;
  constexpr int kParts = kMl5DraftPickParts;
  draft_pick_p1_k<<<dim3(kParts, B), 256, 0, st>>>(logits, V, kParts, part_buf);
  draft_pick_p2_k<<<B, 64, 0, st>>>(part_buf, kParts, vocab_map, out_ids, out_prob);
}

namespace {

__device__ __forceinline__ bool better_vi(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

__global__ void draft_sd_p1_k(const float* __restrict__ logits, int V, int K,
                              float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  constexpr int kParts = kMl5DraftSdParts;
  constexpr int kMaxReg = 16;
  const int part = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const int chunk = (V + kParts - 1) / kParts;
  const int base = part * chunk;
  const int end = min(V, base + chunk);
  const float* lrow = logits + (size_t)row * V;

  float rv[kMaxReg];
  int32_t ri[kMaxReg];
  int cnt = 0;
  for (int i = base + tid; i < end && cnt < kMaxReg; i += 256) {
    rv[cnt] = lrow[i];
    ri[cnt] = i;
    ++cnt;
  }

  __shared__ float sw_v[8];
  __shared__ int32_t sw_i[8];
  __shared__ int32_t sb_i;

  float* pv = part_val + ((size_t)row * kParts + part) * K;
  int32_t* pi = part_idx + ((size_t)row * kParts + part) * K;

  for (int k = 0; k < K; ++k) {
    float lv = -INFINITY;
    int32_t li = -1;
    int lslot = -1;
    for (int j = 0; j < cnt; ++j) {
      if (better_vi(rv[j], ri[j], lv, li)) {
        lv = rv[j];
        li = ri[j];
        lslot = j;
      }
    }
    float wv = lv;
    int32_t wi = li;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffff, wv, off);
      const int32_t oi = __shfl_down_sync(0xffffffff, wi, off);
      if (better_vi(ov, oi, wv, wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) { sw_v[warp] = wv; sw_i[warp] = wi; }
    __syncthreads();
    if (warp == 0) {
      float bv = (lane < 8) ? sw_v[lane] : -INFINITY;
      int32_t bi = (lane < 8) ? sw_i[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffff, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
        if (better_vi(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        sb_i = bi;
        pv[k] = bv;
        pi[k] = bi;
      }
    }
    __syncthreads();
    if (lslot >= 0 && li == sb_i) rv[lslot] = -INFINITY;
    __syncthreads();
  }
}

__global__ void draft_sd_p2_k(const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
                              int K, const int32_t* __restrict__ vocab_map,
                              const Ml5DraftSdParams* __restrict__ params,
                              int32_t* __restrict__ out_ids, float* __restrict__ out_prob,
                              int32_t* __restrict__ q_ids_out, float* __restrict__ q_probs_out) {
  constexpr int kParts = kMl5DraftSdParts;
  constexpr int kMaxReg = 16;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const int total = kParts * K;
  const float* pv = part_val + (size_t)row * total;
  const int32_t* pi = part_idx + (size_t)row * total;

  float rv[kMaxReg];
  int32_t ri[kMaxReg];
  int cnt = 0;
  for (int i = tid; i < total && cnt < kMaxReg; i += 256) {
    rv[cnt] = pv[i];
    ri[cnt] = pi[i];
    ++cnt;
  }

  __shared__ float sw_v[8];
  __shared__ int32_t sw_i[8];
  __shared__ float top_v[kMl5DraftSdMaxK];
  __shared__ int32_t top_i[kMl5DraftSdMaxK];
  __shared__ int32_t sb_i;

  for (int k = 0; k < K; ++k) {
    float lv = -INFINITY;
    int32_t li = -1;
    int lslot = -1;
    for (int j = 0; j < cnt; ++j) {
      if (better_vi(rv[j], ri[j], lv, li)) {
        lv = rv[j];
        li = ri[j];
        lslot = j;
      }
    }
    float wv = lv;
    int32_t wi = li;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffff, wv, off);
      const int32_t oi = __shfl_down_sync(0xffffffff, wi, off);
      if (better_vi(ov, oi, wv, wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) { sw_v[warp] = wv; sw_i[warp] = wi; }
    __syncthreads();
    if (warp == 0) {
      float bv = (lane < 8) ? sw_v[lane] : -INFINITY;
      int32_t bi = (lane < 8) ? sw_i[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffff, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffff, bi, off);
        if (better_vi(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        top_v[k] = bv;
        top_i[k] = bi;
        sb_i = bi;
      }
    }
    __syncthreads();
    if (lslot >= 0 && li == sb_i) rv[lslot] = -INFINITY;
    __syncthreads();
  }

  if (tid != 0) return;

  const Ml5DraftSdParams* sp = params ? params + row : nullptr;
  int32_t* qid = q_ids_out ? q_ids_out + (size_t)row * K : nullptr;
  float* qpr = q_probs_out ? q_probs_out + (size_t)row * K : nullptr;

  int nvalid = 0;
  int32_t cid[kMl5DraftSdMaxK];
  for (int j = 0; j < K; ++j) {
    if (top_i[j] >= 0 && isfinite(top_v[j])) {
      cid[nvalid] = vocab_map ? vocab_map[top_i[j]] : top_i[j];
      top_v[nvalid] = top_v[j];
      ++nvalid;
    }
  }
  if (nvalid == 0) {
    out_ids[row] = 0;
    out_prob[row] = 0.f;
    for (int j = 0; j < K; ++j) {
      if (qid) qid[j] = -1;
      if (qpr) qpr[j] = 0.f;
    }
    return;
  }

  const float mx = top_v[0];
  const float it = (sp && sp->inv_temp > 0.f) ? sp->inv_temp : 0.f;
  if (it <= 0.f) {
    float sum = 0.f;
    for (int j = 0; j < nvalid; ++j) sum += expf(top_v[j] - mx);
    out_ids[row] = cid[0];
    out_prob[row] = (sum > 0.f) ? (1.f / sum) : 0.f;
    for (int j = 0; j < K; ++j) {
      if (qid) qid[j] = (j == 0) ? cid[0] : -1;
      if (qpr) qpr[j] = (j == 0) ? 1.f : 0.f;
    }
    return;
  }

  float w[kMl5DraftSdMaxK];
  float sum_all = 0.f;
  for (int j = 0; j < nvalid; ++j) {
    w[j] = expf((top_v[j] - mx) * it);
    sum_all += w[j];
  }

  int keep = nvalid;
  if (sp->top_k > 0 && sp->top_k < keep) keep = sp->top_k;
  if (sp->min_p > 0.f) {
    const float thr = w[0] * sp->min_p;
    int k2 = 0;
    while (k2 < keep && w[k2] >= thr) ++k2;
    keep = k2 > 0 ? k2 : 1;
  }
  if (sp->top_p > 0.f && sp->top_p < 1.f && sum_all > 0.f) {
    const float target = sp->top_p * sum_all;
    float cum = 0.f;
    int k2 = 0;
    while (k2 < keep) {
      cum += w[k2];
      ++k2;
      if (cum >= target) break;
    }
    keep = k2 > 0 ? k2 : 1;
  }

  float sum_keep = 0.f;
  for (int j = 0; j < keep; ++j) sum_keep += w[j];
  const float inv_keep = (sum_keep > 0.f) ? (1.f / sum_keep) : 1.f;
  const float u = sp->u * sum_keep;
  float cum = 0.f;
  int picked = keep - 1;
  bool found = false;
  for (int j = 0; j < K; ++j) {
    const float pr = (j < keep) ? (w[j] * inv_keep) : 0.f;
    if (qid) qid[j] = (j < keep) ? cid[j] : -1;
    if (qpr) qpr[j] = pr;
    if (j < keep && !found) {
      cum += w[j];
      if (u <= cum) {
        picked = j;
        found = true;
      }
    }
  }
  out_ids[row] = cid[picked];
  out_prob[row] = w[0] * inv_keep;
}

__device__ __forceinline__ uint32_t sd_f32_to_ord(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Single-CTA 512-thread 11-bit Radix + 16-warp bucket scan + 128-elem sort sparse draft sampler.
// Reads L2-resident [B, V] logits directly with zero intermediate global memory writes/reads.
__global__ void __launch_bounds__(512, 2)
draft_sd_1cta_k(const float* __restrict__ logits, int V, int K,
                const int32_t* __restrict__ vocab_map,
                const Ml5DraftSdParams* __restrict__ params,
                int32_t* __restrict__ out_ids, float* __restrict__ out_prob,
                int32_t* __restrict__ q_ids_out, float* __restrict__ q_probs_out) {
  __shared__ uint32_t sh_hist[2048];
  __shared__ uint32_t sh_wsum[16];
  __shared__ uint32_t sh_wmask[16];
  __shared__ float sh_cv[128];
  __shared__ int32_t sh_ci[128];
  __shared__ float sh_tv[kMl5DraftSdMaxK];
  __shared__ int32_t sh_cid[kMl5DraftSdMaxK];
  __shared__ float sh_w[kMl5DraftSdMaxK];
  __shared__ uint32_t sh_thr_prefix;
  __shared__ uint32_t sh_thr_mask;
  __shared__ int32_t sh_gt_cnt;
  __shared__ int32_t sh_eq_cnt;
  __shared__ int32_t sh_valid_cnt;
  __shared__ int32_t sh_pos;
  __shared__ int sh_win_w;
  __shared__ int sh_pre_w;
  __shared__ int sh_b_sel;
  __shared__ int sh_gt_add;
  __shared__ int sh_eq_out;
  __shared__ int sh_nvalid;
  __shared__ float sh_it;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* lrow = logits + (size_t)row * V;

  auto find_bucket_16w = [&](int nbuckets, int need) {
    const int hi = 2047 - tid * 4;
    uint32_t s4 = 0u;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      const int b = hi - d;
      s4 += (b < nbuckets) ? sh_hist[b] : 0u;
    }
    uint32_t ws = s4;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, ws, off);
      if (lane >= off) ws += n;
    }
    if (lane == 31) sh_wsum[warp] = ws;
    __syncthreads();
    if (warp == 0) {
      uint32_t wv = (lane < 16) ? sh_wsum[lane] : 0u;
      uint32_t wp = wv;
      #pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wp, off);
        if (lane >= off) wp += n;
      }
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, lane < 16 && (int)wp >= need);
      const int ww = (m != 0u) ? (__ffs(m) - 1) : 15;
      if (lane == ww) {
        sh_win_w = ww;
        sh_pre_w = (int)(wp - wv);
      }
    }
    __syncthreads();
    if (warp == sh_win_w) {
      const int tot = sh_pre_w + (int)ws;
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, tot >= need);
      const int wl = (m != 0u) ? (__ffs(m) - 1) : 31;
      if (lane == wl) {
        int acc = tot - (int)s4;
        int chosen = max(0, hi - 3);
        int eq_c = 0;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          const int b = hi - d;
          const int c = (b < nbuckets) ? (int)sh_hist[b] : 0;
          if (acc + c >= need) {
            chosen = b;
            eq_c = c;
            break;
          }
          acc += c;
        }
        sh_b_sel = chosen;
        sh_gt_add = acc;
        sh_eq_out = eq_c;
      }
    }
    __syncthreads();
  };

  for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0u;
  if (tid == 0) sh_valid_cnt = 0;
  __syncthreads();

  int local_valid = 0;
  if ((V & 3) == 0 && ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0)) {
    const int V4 = V >> 2;
    const float4* lrow4 = reinterpret_cast<const float4*>(lrow);
    for (int i4 = tid; i4 < V4; i4 += 512) {
      const float4 f = lrow4[i4];
      if (!isnan(f.x)) { atomicAdd(&sh_hist[sd_f32_to_ord(f.x) >> 21], 1u); ++local_valid; }
      if (!isnan(f.y)) { atomicAdd(&sh_hist[sd_f32_to_ord(f.y) >> 21], 1u); ++local_valid; }
      if (!isnan(f.z)) { atomicAdd(&sh_hist[sd_f32_to_ord(f.z) >> 21], 1u); ++local_valid; }
      if (!isnan(f.w)) { atomicAdd(&sh_hist[sd_f32_to_ord(f.w) >> 21], 1u); ++local_valid; }
    }
  } else {
    for (int i = tid; i < V; i += 512) {
      const float v = lrow[i];
      if (!isnan(v)) { atomicAdd(&sh_hist[sd_f32_to_ord(v) >> 21], 1u); ++local_valid; }
    }
  }
  if (local_valid > 0) atomicAdd(&sh_valid_cnt, local_valid);
  __syncthreads();

  if (sh_valid_cnt <= K) {
    if (tid == 0) sh_pos = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 512) {
      const float v = lrow[i];
      if (!isnan(v)) {
        const int p = atomicAdd(&sh_pos, 1);
        if (p < 128) { sh_cv[p] = v; sh_ci[p] = i; }
      }
    }
    __syncthreads();
    for (int p = sh_pos + tid; p < 128; p += 512) { sh_cv[p] = -INFINITY; sh_ci[p] = -1; }
    __syncthreads();
  } else {
    find_bucket_16w(2048, K);
    if (tid == 0) {
      sh_thr_prefix = (uint32_t)sh_b_sel << 21;
      sh_thr_mask = 0xFFE00000u;
      sh_gt_cnt = sh_gt_add;
      sh_eq_cnt = sh_eq_out;
    }
    __syncthreads();

    if (sh_gt_cnt + sh_eq_cnt > 128) {
      const uint32_t pfx1 = sh_thr_prefix;
      for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0u;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v)) {
          const uint32_t ord = sd_f32_to_ord(v);
          if ((ord & 0xFFE00000u) == pfx1) atomicAdd(&sh_hist[(ord >> 10) & 0x7FFu], 1u);
        }
      }
      __syncthreads();
      find_bucket_16w(2048, K - sh_gt_cnt);
      if (tid == 0) {
        sh_thr_prefix = pfx1 | ((uint32_t)sh_b_sel << 10);
        sh_thr_mask = 0xFFFFFC00u;
        sh_gt_cnt += sh_gt_add;
        sh_eq_cnt = sh_eq_out;
      }
      __syncthreads();
    }

    if (sh_gt_cnt + sh_eq_cnt > 128) {
      const uint32_t pfx2 = sh_thr_prefix;
      for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0u;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v)) {
          const uint32_t ord = sd_f32_to_ord(v);
          if ((ord & 0xFFFFFC00u) == pfx2) atomicAdd(&sh_hist[ord & 0x3FFu], 1u);
        }
      }
      __syncthreads();
      find_bucket_16w(1024, K - sh_gt_cnt);
      if (tid == 0) {
        sh_thr_prefix = pfx2 | (uint32_t)sh_b_sel;
        sh_thr_mask = 0xFFFFFFFFu;
        sh_gt_cnt += sh_gt_add;
        sh_eq_cnt = sh_eq_out;
      }
      __syncthreads();
    }

    const uint32_t pfx = sh_thr_prefix;
    const uint32_t msk = sh_thr_mask;
    if (sh_gt_cnt + sh_eq_cnt <= 128) {
      if (tid == 0) sh_pos = 0;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v) && (sd_f32_to_ord(v) & msk) >= pfx) {
          const int p = atomicAdd(&sh_pos, 1);
          if (p < 128) { sh_cv[p] = v; sh_ci[p] = i; }
        }
      }
      __syncthreads();
      for (int p = sh_pos + tid; p < 128; p += 512) { sh_cv[p] = -INFINITY; sh_ci[p] = -1; }
      __syncthreads();
    } else {
      if (tid == 0) sh_pos = 0;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v) && sd_f32_to_ord(v) > pfx) {
          const int p = atomicAdd(&sh_pos, 1);
          if (p < 128) { sh_cv[p] = v; sh_ci[p] = i; }
        }
      }
      __syncthreads();
      for (int i0 = 0; i0 < V; i0 += 512) {
        if (sh_pos >= 128) break;
        const int i = i0 + tid;
        float v = -INFINITY;
        bool eq = false;
        if (i < V) {
          v = lrow[i];
          eq = (!isnan(v) && sd_f32_to_ord(v) == pfx);
        }
        const uint32_t mw = __ballot_sync(0xFFFFFFFFu, eq);
        if (lane == 0) sh_wmask[warp] = mw;
        __syncthreads();
        const int base_p = sh_pos;
        if (eq) {
          int off = __popc(mw & ((1u << lane) - 1u));
          for (int w = 0; w < warp; ++w) off += __popc(sh_wmask[w]);
          if (base_p + off < 128) {
            sh_cv[base_p + off] = v;
            sh_ci[base_p + off] = i;
          }
        }
        __syncthreads();
        if (tid == 0) {
          int tot = 0;
          for (int w = 0; w < 16; ++w) tot += __popc(sh_wmask[w]);
          sh_pos = min(128, base_p + tot);
        }
        __syncthreads();
      }
      for (int p = sh_pos + tid; p < 128; p += 512) { sh_cv[p] = -INFINITY; sh_ci[p] = -1; }
      __syncthreads();
    }
  }

  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < 64) {
        const int low = tid & (j - 1);
        const int i0 = ((tid - low) << 1) + low;
        const int i1 = i0 ^ j;
        const bool desc_dir = ((i0 & k) == 0);
        const float v0 = sh_cv[i0], v1 = sh_cv[i1];
        const int32_t id0 = sh_ci[i0], id1 = sh_ci[i1];
        const bool swap = desc_dir ? better_vi(v1, id1, v0, id0) : better_vi(v0, id0, v1, id1);
        if (swap) {
          sh_cv[i0] = v1; sh_ci[i0] = id1;
          sh_cv[i1] = v0; sh_ci[i1] = id0;
        }
      }
      __syncthreads();
    }
  }

  const Ml5DraftSdParams* sp = params ? params + row : nullptr;
  int32_t* qid = q_ids_out ? q_ids_out + (size_t)row * K : nullptr;
  float* qpr = q_probs_out ? q_probs_out + (size_t)row * K : nullptr;

  if (tid == 0) {
    int nv = 0;
    for (int j = 0; j < K; ++j) {
      if (sh_ci[j] >= 0 && isfinite(sh_cv[j])) {
        sh_cid[nv] = vocab_map ? vocab_map[sh_ci[j]] : sh_ci[j];
        sh_tv[nv] = sh_cv[j];
        ++nv;
      }
    }
    sh_nvalid = nv;
    sh_it = (sp && sp->inv_temp > 0.f) ? sp->inv_temp : 0.f;
  }
  __syncthreads();

  const int nvalid = sh_nvalid;
  if (nvalid == 0) {
    if (tid == 0) { out_ids[row] = 0; out_prob[row] = 0.f; }
    if (tid < K) {
      if (qid) qid[tid] = -1;
      if (qpr) qpr[tid] = 0.f;
    }
    return;
  }

  const float mx = sh_tv[0];
  const float it = sh_it;
  if (tid < nvalid) {
    sh_w[tid] = (it <= 0.f) ? expf(sh_tv[tid] - mx) : expf((sh_tv[tid] - mx) * it);
  }
  __syncthreads();

  if (tid != 0) return;

  if (it <= 0.f) {
    float sum = 0.f;
    for (int j = 0; j < nvalid; ++j) sum += sh_w[j];
    out_ids[row] = sh_cid[0];
    out_prob[row] = (sum > 0.f) ? (1.f / sum) : 0.f;
    for (int j = 0; j < K; ++j) {
      if (qid) qid[j] = (j == 0) ? sh_cid[0] : -1;
      if (qpr) qpr[j] = (j == 0) ? 1.f : 0.f;
    }
    return;
  }

  float sum_all = 0.f;
  for (int j = 0; j < nvalid; ++j) sum_all += sh_w[j];

  int keep = nvalid;
  if (sp->top_k > 0 && sp->top_k < keep) keep = sp->top_k;
  if (sp->min_p > 0.f) {
    const float thr = sh_w[0] * sp->min_p;
    int k2 = 0;
    while (k2 < keep && sh_w[k2] >= thr) ++k2;
    keep = k2 > 0 ? k2 : 1;
  }
  if (sp->top_p > 0.f && sp->top_p < 1.f && sum_all > 0.f) {
    const float target = sp->top_p * sum_all;
    float cum = 0.f;
    int k2 = 0;
    while (k2 < keep) {
      cum += sh_w[k2];
      ++k2;
      if (cum >= target) break;
    }
    keep = k2 > 0 ? k2 : 1;
  }

  float sum_keep = 0.f;
  for (int j = 0; j < keep; ++j) sum_keep += sh_w[j];
  const float inv_keep = (sum_keep > 0.f) ? (1.f / sum_keep) : 1.f;
  const float u = sp->u * sum_keep;
  float cum = 0.f;
  int picked = keep - 1;
  bool found = false;
  for (int j = 0; j < K; ++j) {
    const float pr = (j < keep) ? (sh_w[j] * inv_keep) : 0.f;
    if (qid) qid[j] = (j < keep) ? sh_cid[j] : -1;
    if (qpr) qpr[j] = pr;
    if (j < keep && !found) {
      cum += sh_w[j];
      if (u <= cum) {
        picked = j;
        found = true;
      }
    }
  }
  out_ids[row] = sh_cid[picked];
  out_prob[row] = sh_w[0] * inv_keep;
}

}  // namespace

void ml5_draft_sample_sparse(const float* logits, int B, int V, int K, const int32_t* vocab_map,
                             const Ml5DraftSdParams* params_d,
                             float* part_val, int32_t* part_idx,
                             int32_t* out_ids, float* out_prob,
                             int32_t* q_ids_out, float* q_probs_out, cudaStream_t st) {
  if (B <= 0 || V <= 0 || K <= 0) return;
  HIVE_CHECK(K >= 1 && K <= kMl5DraftSdMaxK, "ml5_draft_sample_sparse: K out of range");
  HIVE_CHECK(V <= kMl5DraftSdParts * 256 * 16, "ml5_draft_sample_sparse: vocab exceeds 262144");
  static const int fast_sd = [] {
    const char* v = getenv("HIVE_ML5_FAST_DRAFT_SD");
    return (v && *v) ? atoi(v) : 1;
  }();
  if (fast_sd >= 1) {
    draft_sd_1cta_k<<<B, 512, 0, st>>>(logits, V, K, vocab_map, params_d,
                                       out_ids, out_prob, q_ids_out, q_probs_out);
  } else {
    draft_sd_p1_k<<<dim3(kMl5DraftSdParts, B), 256, 0, st>>>(logits, V, K, part_val, part_idx);
    draft_sd_p2_k<<<B, 256, 0, st>>>(part_val, part_idx, K, vocab_map, params_d,
                                     out_ids, out_prob, q_ids_out, q_probs_out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void ml5_mx_direct_group(const int32_t* ids_d, const float* w_d,
                         const uint8_t* layer_slots_base, const Ml5ExpertLayout& L,
                         int M, int K, int E,
                         const uint8_t** grp_rec_ptrs_d, int32_t* grp_off_d, int32_t* grp_cnt_d,
                         int32_t* pair_row_d, float* pair_w_d, int32_t* n_groups_d,
                         cudaStream_t st,
                         float* zero_out_f32, int zero_f32_elems) {
  HIVE_CHECK(M >= 1 && M <= 64 && K >= 1 && M * K <= 640 && E >= 1 && E <= 1024,
             "ml5_mx_direct_group: invalid shape");
  const int n_blocks = (zero_out_f32 && zero_f32_elems > 6144) ? 4 : 1;
  ml5_mx_direct_group_k<<<n_blocks, 256, 0, st>>>(ids_d, w_d, layer_slots_base, L.total, M, K, E,
                                                  grp_rec_ptrs_d, grp_off_d, grp_cnt_d,
                                                  pair_row_d, pair_w_d, n_groups_d,
                                                  zero_out_f32, zero_f32_elems);
}

void ml5_mx_prefill_group(const int32_t* ids_d, const float* w_d,
                          const uint8_t* layer_slots_base, const Ml5ExpertLayout& L,
                          int M, int K, int E, int max_descs,
                          int32_t* exp_cnt_d, int32_t* exp_off_d, int32_t* exp_cur_d,
                          int32_t* gather_rows_d, float* scatter_w_d,
                          void* gdesc_w1_d, void* gdesc_w2_d, cudaStream_t st,
                          int32_t* pair_pos_d, int tile_m) {
  const int total_pairs = M * K;
  HIVE_CHECK(M >= 1 && K >= 1 && E >= 1 && E <= 1024 && max_descs >= E && (tile_m == 32 || tile_m == 64 || tile_m == 128),
             "ml5_mx_prefill_group: invalid shape");
  CUDA_CHECK(cudaMemsetAsync(exp_cnt_d, 0, (size_t)E * sizeof(int32_t), st));
  const int blocks = (total_pairs + 255) / 256;
  mx_prefill_count_k<<<blocks, 256, 0, st>>>(ids_d, total_pairs, E, exp_cnt_d);
  const int scan_threads = (E <= 512) ? 512 : 1024;
  mx_prefill_scan_desc_k<<<1, scan_threads, 0, st>>>(
      exp_cnt_d, E, max_descs, tile_m, layer_slots_base, L.total,
      L.off_w1, L.off_s1, L.off_w2, L.off_s2,
      exp_off_d, exp_cur_d,
      static_cast<k::GroupDesc*>(gdesc_w1_d), static_cast<k::GroupDesc*>(gdesc_w2_d));
  mx_prefill_scatter_k<<<blocks, 256, 0, st>>>(
      ids_d, w_d, total_pairs, K, E, exp_cur_d, gather_rows_d, scatter_w_d, pair_pos_d);
}

void ml5_moe_mxfp4_decode_grouped(const uint8_t* const* grp_rec_ptrs_d,
                                  const int32_t* grp_off_d, const int32_t* grp_cnt_d,
                                  int max_groups, const int32_t* n_groups_d, int max_cnt_hint,
                                  const Ml5ExpertLayout& L,
                                  const int32_t* pair_row_d, const float* pair_w_d,
                                  const bf16* x_d, float clamp_scale,
                                  bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (max_groups <= 0) return;
  HIVE_CHECK(L.H % 256 == 0 && L.I % 256 == 0, "ML5 MXFP4 decode kernel requires H and I divisible by 256");
  static const bool wide_maxr = [] {
    const char* v = getenv("HIVE_ML5_MOE_DEC_MAXR");
    return !(v && *v && atoi(v) == 0);
  }();
  static const bool use_u4 = [] {
    const char* v = getenv("HIVE_ML5_MOE_DEC_U4");
    return !(v && *v && atoi(v) == 0);
  }();
  const float inv_scale = 1.0f / clamp_scale;
  if (use_u4 && (L.I % 32) == 0 && (L.H % 256) == 0 && (L.I % 256) == 0) {
    const dim3 g1((L.I + 31) / 32, max_groups);
    const dim3 g2((L.H + 3) / 4, max_groups);
    if (max_cnt_hint <= 1) {
      moe_mxfp4_dec_w1_u4_k<1><<<g1, 256, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
          L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
      moe_mxfp4_dec_w2_u4_k<1><<<g2, 128, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
          L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
    } else if (max_cnt_hint <= 8) {
      moe_mxfp4_dec_w1_u4_k<2><<<g1, 256, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
          L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
      moe_mxfp4_dec_w2_u4_k<2><<<g2, 128, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
          L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
    } else if (max_cnt_hint <= 16 || !wide_maxr) {
      moe_mxfp4_dec_w1_u4_k<4><<<g1, 256, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
          L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
      moe_mxfp4_dec_w2_u4_k<4><<<g2, 128, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
          L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
    } else {
      moe_mxfp4_dec_w1_u4_k<8><<<g1, 256, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
          L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
      moe_mxfp4_dec_w2_u4_k<8><<<g2, 128, 0, st>>>(
          grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
          L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
    }
    return;
  }
  constexpr int kWarps = 8;
  const dim3 g1((L.I + kWarps - 1) / kWarps, max_groups);
  const dim3 g2((L.H + kWarps - 1) / kWarps, max_groups);
  if (max_cnt_hint <= 1) {
    moe_mxfp4_dec_w1_vec_k<1><<<g1, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
        L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
    moe_mxfp4_dec_w2_vec_k<1><<<g2, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
        L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else if (max_cnt_hint <= 8) {
    // At M <= 8 (<= 80 pairs across 512 experts), ~95% of active experts have cnt <= 2;
    // MAX_R=2 (REG:40/44 -> 6 CTAs/SM = 75% occupancy) beats MAX_R=4/8 by 0.84 ms on M=5 verify.
    moe_mxfp4_dec_w1_vec_k<2><<<g1, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
        L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
    moe_mxfp4_dec_w2_vec_k<2><<<g2, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
        L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else if (max_cnt_hint <= 16 || !wide_maxr) {
    moe_mxfp4_dec_w1_vec_k<4><<<g1, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
        L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
    moe_mxfp4_dec_w2_vec_k<4><<<g2, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
        L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else {
    moe_mxfp4_dec_w1_vec_k<8><<<g1, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w1, L.off_s1,
        L.H, L.I, clamp_scale, inv_scale, pair_row_d, x_d, mid_buf_d);
    moe_mxfp4_dec_w2_vec_k<8><<<g2, 256, 0, st>>>(
        grp_rec_ptrs_d, grp_off_d, grp_cnt_d, n_groups_d, L.off_w2, L.off_s2,
        L.H, L.I, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  }
}

namespace {

__device__ __forceinline__ uint8_t f32_to_e2m1_dev(float v) {
  const uint8_t sign = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  uint8_t mag = 0u;
  if (a >= 5.0f) mag = 7u;
  else if (a >= 3.5f) mag = 6u;
  else if (a >= 2.5f) mag = 5u;
  else if (a >= 1.75f) mag = 4u;
  else if (a >= 1.25f) mag = 3u;
  else if (a >= 0.75f) mag = 2u;
  else if (a >= 0.25f) mag = 1u;
  return static_cast<uint8_t>(sign | mag);
}

// Quantize BF16 [N, K] into packed E2M1 [N, K/2] + continuous BF16 scale [N, K/32] (gs=32).
__global__ void quant_fp4_head_k(const bf16* __restrict__ w, int N, int K,
                                 uint8_t* __restrict__ q_out, bf16* __restrict__ s_out) {
  const int ng = K >> 5;
  const int64_t gidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total_g = (int64_t)N * ng;
  if (gidx >= total_g) return;
  const int row = (int)(gidx / ng);
  const int g = (int)(gidx - (int64_t)row * ng);
  const bf16* src = w + (int64_t)row * K + (g << 5);

  float vals[32];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    vals[i] = bf2f(src[i]);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  const bf16 sc_bf = f2bf(amax * (1.0f / 6.0f));
  s_out[gidx] = sc_bf;
  const float sc = bf2f(sc_bf);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  uint8_t* dst = q_out + (int64_t)row * (K >> 1) + (g << 4);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint8_t lo = f32_to_e2m1_dev(vals[i * 2] * inv);
    const uint8_t hi = f32_to_e2m1_dev(vals[i * 2 + 1] * inv);
    dst[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
}

// SM120 4-bit E2M1 + BF16 scale (gs=32) draft-head GEMV: out[m, n] = dot(x[m, :], W[n, :]).
// 1 warp/row x 4 warps/CTA (128 threads), 512B contiguous uint4 loads + HW __nv_cvt_fp4x2_to_halfraw2.
template <int M_TILE>
__global__ void __launch_bounds__(128, 6)
gemv_fp4_head_k(const uint8_t* __restrict__ W, const bf16* __restrict__ S,
                int N, int K, const bf16* __restrict__ x, int m_cnt, float* __restrict__ out) {
  extern __shared__ __align__(16) uint4 sX4[];
  const int K8 = K >> 3;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int m = 0; m < m_cnt; ++m) {
    const uint4* xsrc = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
    uint4* xdst = sX4 + (int64_t)m * K8;
    for (int i = tid; i < K8; i += 128) xdst[i] = __ldg(xsrc + i);
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int nb = K >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (int64_t)row * (K >> 1));
  const bf16* s_row = S + (int64_t)row * nb;

  float acc[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

  #pragma unroll 3
  for (int b = lane; b < nb; b += 32) {
    const uint4 qw = ml5_ld_stream_u4(w_u4 + b);
    const float sc = bf2f(__ldg(s_row + b));
    const uint32_t u[4] = {qw.x, qw.y, qw.z, qw.w};
    const int k8_base = b << 2;
    float d_acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) d_acc[m] = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __half2 h0 = ml5_fp4x2_to_half2((uint8_t)(u[j] & 0xFFu));
      const __half2 h1 = ml5_fp4x2_to_half2((uint8_t)((u[j] >> 8) & 0xFFu));
      const __half2 h2 = ml5_fp4x2_to_half2((uint8_t)((u[j] >> 16) & 0xFFu));
      const __half2 h3 = ml5_fp4x2_to_half2((uint8_t)(u[j] >> 24));
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
      #pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        if (m < m_cnt) {
          const uint4 xv = sX4[(int64_t)m * K8 + k8_base + j];
          float d = f0.x * __uint_as_float(xv.x << 16);
          d = fmaf(f0.y, __uint_as_float(xv.x & 0xFFFF0000u), d);
          d = fmaf(f1.x, __uint_as_float(xv.y << 16), d);
          d = fmaf(f1.y, __uint_as_float(xv.y & 0xFFFF0000u), d);
          d = fmaf(f2.x, __uint_as_float(xv.z << 16), d);
          d = fmaf(f2.y, __uint_as_float(xv.z & 0xFFFF0000u), d);
          d = fmaf(f3.x, __uint_as_float(xv.w << 16), d);
          d = fmaf(f3.y, __uint_as_float(xv.w & 0xFFFF0000u), d);
          d_acc[m] += d;
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      if (m < m_cnt) acc[m] = fmaf(d_acc[m], sc, acc[m]);
    }
  }

  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) out[(int64_t)m * N + row] = v;
    }
  }
}

}  // namespace

void ml5_quant_fp4_head(const bf16* w, int N, int K, uint8_t* q, bf16* s, cudaStream_t st) {
  HIVE_CHECK(N > 0 && K > 0 && (K % 256) == 0, "ml5_quant_fp4_head requires K divisible by 256");
  const int64_t total_g = (int64_t)N * (K >> 5);
  const int blocks = (int)((total_g + 255) / 256);
  quant_fp4_head_k<<<blocks, 256, 0, st>>>(w, N, K, q, s);
}

void ml5_gemv_fp4_head(const uint8_t* q, const bf16* s, int N, int K,
                       const bf16* x, int M, float* out_f32, cudaStream_t st) {
  if (M <= 0 || N <= 0) return;
  HIVE_CHECK((K % 256) == 0 && ((reinterpret_cast<uintptr_t>(q) & 15u) == 0),
             "ml5_gemv_fp4_head requires K divisible by 256 and 16B-aligned q");
  const int grid = (N + 3) / 4;
  for (int m0 = 0; m0 < M; ) {
    const int rem = M - m0;
    const bf16* xm = x + (int64_t)m0 * K;
    float* om = out_f32 + (int64_t)m0 * N;
    if (rem == 1) {
      const size_t smem = (size_t)K * sizeof(bf16);
      gemv_fp4_head_k<1><<<grid, 128, smem, st>>>(q, s, N, K, xm, 1, om);
      m0 += 1;
    } else if (rem == 2) {
      const size_t smem = (size_t)2 * K * sizeof(bf16);
      gemv_fp4_head_k<2><<<grid, 128, smem, st>>>(q, s, N, K, xm, 2, om);
      m0 += 2;
    } else {
      const int mc = std::min(4, rem);
      const size_t smem = (size_t)mc * K * sizeof(bf16);
      gemv_fp4_head_k<4><<<grid, 128, smem, st>>>(q, s, N, K, xm, mc, om);
      m0 += mc;
    }
  }
}

namespace {

__global__ void ml5_mask_logits_kernel(float* __restrict__ lg, int V,
                                       const float* __restrict__ pen,
                                       const int32_t* __restrict__ ids, int n) {
  const int r = blockIdx.y;
  const float p = pen[r];
  if (p == 0.f) return;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) {
    float* x = lg + (size_t)r * V + ids[j];
    *x = isinf(p) ? -INFINITY : *x - p;
  }
}

}  // namespace

void ml5_mask_logits(float* logits, int rows, int V, const float* pen, const int32_t* ids, int n, cudaStream_t st) {
  if (rows <= 0 || n <= 0) return;
  ml5_mask_logits_kernel<<<dim3((unsigned)((n + 255) / 256), (unsigned)rows), 256, 0, st>>>(logits, V, pen, ids, n);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ uint32_t ml5_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ml5_cp_async16_pred(void* smem_ptr, const void* glob_ptr, bool pred) {
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(ml5_smem_u32(smem_ptr)), "l"(glob_ptr), "r"(src_sz));
}

__device__ __forceinline__ void ml5_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void ml5_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ml5_ldmatrix_x4_b16(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(ml5_smem_u32(p)));
}

__device__ __forceinline__ void ml5_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ml5_int8x2_to_bf16x2_u32(uint32_t two_bytes) {
  const float f0 = static_cast<float>(static_cast<int8_t>(two_bytes & 0xFFu));
  const float f1 = static_cast<float>(static_cast<int8_t>((two_bytes >> 8) & 0xFFu));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&b);
}

// 1-warp/row 512B-coalesced SM120 INT8 (gs=128) lm_head GEMV for M <= 3 (c1 decode & MTP k=1,2 verify, ~1,650+ GB/s, STACK:0).
template <int M_TILE>
__global__ void __launch_bounds__(128, 4)
gemv_int8_head_1wpr_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                      int N, int K, const bf16* __restrict__ x, int m_cnt, float* __restrict__ out) {
  extern __shared__ __align__(16) uint4 sX4[];
  const int K8 = K >> 3;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int m = 0; m < m_cnt; ++m) {
    const uint4* xsrc = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
    uint4* xdst = sX4 + (int64_t)m * K8;
    for (int i = tid; i < K8; i += 128) xdst[i] = __ldg(xsrc + i);
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int nb16 = K >> 4;
  const int ng = K >> 7;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const float* s_row = S + (int64_t)row * ng;

  float acc[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

  #pragma unroll 2
  for (int b16 = lane; b16 < nb16; b16 += 32) {
    const uint4 qw = ml5_ld_stream_u4(w_u4 + b16);
    const float sc = __ldg(s_row + (b16 >> 3));
    const uint32_t u[4] = {qw.x, qw.y, qw.z, qw.w};
    const int k8_base = b16 << 1;

    const float w00 = (float)(int8_t)(u[0] & 0xFFu),       w01 = (float)(int8_t)((u[0] >> 8) & 0xFFu);
    const float w02 = (float)(int8_t)((u[0] >> 16) & 0xFFu), w03 = (float)(int8_t)(u[0] >> 24);
    const float w04 = (float)(int8_t)(u[1] & 0xFFu),       w05 = (float)(int8_t)((u[1] >> 8) & 0xFFu);
    const float w06 = (float)(int8_t)((u[1] >> 16) & 0xFFu), w07 = (float)(int8_t)(u[1] >> 24);

    const float w10 = (float)(int8_t)(u[2] & 0xFFu),       w11 = (float)(int8_t)((u[2] >> 8) & 0xFFu);
    const float w12 = (float)(int8_t)((u[2] >> 16) & 0xFFu), w13 = (float)(int8_t)(u[2] >> 24);
    const float w14 = (float)(int8_t)(u[3] & 0xFFu),       w15 = (float)(int8_t)((u[3] >> 8) & 0xFFu);
    const float w16 = (float)(int8_t)((u[3] >> 16) & 0xFFu), w17 = (float)(int8_t)(u[3] >> 24);

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      if (m < m_cnt) {
        const uint4 xv0 = sX4[(int64_t)m * K8 + k8_base];
        const uint4 xv1 = sX4[(int64_t)m * K8 + k8_base + 1];
        float d = w00 * __uint_as_float(xv0.x << 16);
        d = fmaf(w01, __uint_as_float(xv0.x & 0xFFFF0000u), d);
        d = fmaf(w02, __uint_as_float(xv0.y << 16), d);
        d = fmaf(w03, __uint_as_float(xv0.y & 0xFFFF0000u), d);
        d = fmaf(w04, __uint_as_float(xv0.z << 16), d);
        d = fmaf(w05, __uint_as_float(xv0.z & 0xFFFF0000u), d);
        d = fmaf(w06, __uint_as_float(xv0.w << 16), d);
        d = fmaf(w07, __uint_as_float(xv0.w & 0xFFFF0000u), d);
        d = fmaf(w10, __uint_as_float(xv1.x << 16), d);
        d = fmaf(w11, __uint_as_float(xv1.x & 0xFFFF0000u), d);
        d = fmaf(w12, __uint_as_float(xv1.y << 16), d);
        d = fmaf(w13, __uint_as_float(xv1.y & 0xFFFF0000u), d);
        d = fmaf(w14, __uint_as_float(xv1.z << 16), d);
        d = fmaf(w15, __uint_as_float(xv1.z & 0xFFFF0000u), d);
        d = fmaf(w16, __uint_as_float(xv1.w << 16), d);
        d = fmaf(w17, __uint_as_float(xv1.w & 0xFFFF0000u), d);
        acc[m] = fmaf(d, sc, acc[m]);
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) out[(int64_t)m * N + row] = v;
    }
  }
}

// High-occupancy SM120 cp.async + ldmatrix BF16 Tensor Core INT8 (gs=128) lm_head GEMM for M = 4..64 (~1,680+ GB/s, STACK:0).
// 17.0 KiB SMEM (5 CTAs/SM for M <= 32), full 128-byte cacheline streaming weight loads per row, energy-efficient TC for 350W & 450W.
template <int M_TILES, int NW, int KS>
__global__ void __launch_bounds__(256)
gemv_int8_head_cpasync_tc_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                            int N, int K, const bf16* __restrict__ X, int m_cnt, float* __restrict__ yf) {
  static_assert(NW * KS == 8, "NW * KS must be 8");
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BK = 128;
  constexpr int XS = BK + 8;
  constexpr bool DBL_KS = (KS > 1) && (M_TILES * KS <= 2);
  constexpr int NBUF = DBL_KS ? (2 * KS) : KS;
  __shared__ __align__(128) bf16 sX[NBUF][M_MAX * XS];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw_id = warp / KS;
  const int sl = warp % KS;
  const int n0 = (blockIdx.x * NW + nw_id) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int ng = K >> 7;
  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * K;
  const float* sc_col0 = S + (size_t)min(n0 + 2 * q, N - 1) * ng;
  const float* sc_col1 = S + (size_t)min(n0 + 2 * q + 1, N - 1) * ng;

  float acc[M_TILES][4];
  #pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

  const int lm_r = lane & 15;
  const int lm_c = (lane >> 4) * 8;
  const int k_tiles = ng;

  auto mma_half64 = [&](const bf16* sxb, uint4 wv, int kc_base, float (&g_acc)[M_TILES][4]) {
    #pragma unroll
    for (int sq = 0; sq < 4; ++sq) {
      const int src_lane = (r << 2) | sq;
      const uint32_t wx = __shfl_sync(0xffffffffu, wv.x, src_lane);
      const uint32_t wy = __shfl_sync(0xffffffffu, wv.y, src_lane);
      const uint32_t wz = __shfl_sync(0xffffffffu, wv.z, src_lane);
      const uint32_t ww = __shfl_sync(0xffffffffu, wv.w, src_lane);
      const uint32_t p_lo = ((q & 2) ? wy : wx) >> ((q & 1) * 16);
      const uint32_t p_hi = ((q & 2) ? ww : wz) >> ((q & 1) * 16);
      const uint32_t b0 = ml5_int8x2_to_bf16x2_u32(p_lo);
      const uint32_t b1 = ml5_int8x2_to_bf16x2_u32(p_hi);
      const int kc = kc_base + sq * 16;
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint32_t a[4];
        ml5_ldmatrix_x4_b16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
        ml5_mma_bf16_m16n8k16(g_acc[mt], a[0], a[1], a[2], a[3], b0, b1);
      }
    }
  };

  auto compute_tile = [&](const bf16* sxb, uint4 w_lo, uint4 w_hi, float sc0, float sc1) {
    float g_acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) g_acc[mt][0] = g_acc[mt][1] = g_acc[mt][2] = g_acc[mt][3] = 0.f;
    mma_half64(sxb, w_lo, 0, g_acc);
    mma_half64(sxb, w_hi, 64, g_acc);
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      acc[mt][0] = fmaf(g_acc[mt][0], sc0, acc[mt][0]);
      acc[mt][1] = fmaf(g_acc[mt][1], sc1, acc[mt][1]);
      acc[mt][2] = fmaf(g_acc[mt][2], sc0, acc[mt][2]);
      acc[mt][3] = fmaf(g_acc[mt][3], sc1, acc[mt][3]);
    }
  };

  if constexpr (DBL_KS) {
    auto issue_stage = [&](int stg, int kt0) {
      const int rem = min(KS, k_tiles - kt0);
      const int base_slot = stg * KS;
      for (int idx = tid; idx < rem * M_MAX * 16; idx += 256) {
        const int st_i = idx / (M_MAX * 16);
        const int rem2 = idx - st_i * (M_MAX * 16);
        const int m = rem2 >> 4;
        const int c8 = (rem2 & 15) << 3;
        ml5_cp_async16_pred(sX[base_slot + st_i] + m * XS + c8,
                            X + (size_t)(m < m_cnt ? m : 0) * K + ((kt0 + st_i) << 7) + c8,
                            m < m_cnt);
      }
      ml5_cp_async_commit();
    };
    if (k_tiles > 0) {
      issue_stage(0, 0);
      uint4 wlo_cur = make_uint4(0u, 0u, 0u, 0u), whi_cur = make_uint4(0u, 0u, 0u, 0u);
      float sc0_cur = 0.f, sc1_cur = 0.f;
      if (sl < min(KS, k_tiles)) {
        wlo_cur = ml5_ld_stream_u4(wr + (size_t)sl * 128 + q * 16);
        whi_cur = ml5_ld_stream_u4(wr + (size_t)sl * 128 + 64 + q * 16);
        sc0_cur = __ldg(sc_col0 + sl);
        sc1_cur = __ldg(sc_col1 + sl);
      }
      ml5_cp_async_wait<0>();
      __syncthreads();

      for (int kt0 = 0, step = 0; kt0 < k_tiles; kt0 += KS, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int rem = min(KS, k_tiles - kt0);
        uint4 wlo_nxt = make_uint4(0u, 0u, 0u, 0u), whi_nxt = make_uint4(0u, 0u, 0u, 0u);
        float sc0_nxt = 0.f, sc1_nxt = 0.f;
        if (kt0 + KS < k_tiles) {
          const int kt_nxt = kt0 + KS;
          issue_stage(nxt, kt_nxt);
          if (sl < min(KS, k_tiles - kt_nxt)) {
            const int my_kt = kt_nxt + sl;
            wlo_nxt = ml5_ld_stream_u4(wr + (size_t)my_kt * 128 + q * 16);
            whi_nxt = ml5_ld_stream_u4(wr + (size_t)my_kt * 128 + 64 + q * 16);
            sc0_nxt = __ldg(sc_col0 + my_kt);
            sc1_nxt = __ldg(sc_col1 + my_kt);
          }
        }
        if (sl < rem) compute_tile(sX[cur * KS + sl], wlo_cur, whi_cur, sc0_cur, sc1_cur);
        if (kt0 + KS < k_tiles) {
          ml5_cp_async_wait<0>();
          __syncthreads();
          wlo_cur = wlo_nxt;
          whi_cur = whi_nxt;
          sc0_cur = sc0_nxt;
          sc1_cur = sc1_nxt;
        }
      }
      __syncthreads();
    }
  } else {
    for (int kt0 = 0; kt0 < k_tiles; kt0 += KS) {
      const int rem = min(KS, k_tiles - kt0);
      for (int idx = tid; idx < rem * M_MAX * 16; idx += 256) {
        const int st_i = idx / (M_MAX * 16);
        const int rem2 = idx - st_i * (M_MAX * 16);
        const int m = rem2 >> 4;
        const int c8 = (rem2 & 15) << 3;
        ml5_cp_async16_pred(sX[st_i] + m * XS + c8,
                            X + (size_t)(m < m_cnt ? m : 0) * K + ((kt0 + st_i) << 7) + c8,
                            m < m_cnt);
      }
      ml5_cp_async_commit();
      uint4 wlo = make_uint4(0u, 0u, 0u, 0u), whi = make_uint4(0u, 0u, 0u, 0u);
      float sc0 = 0.f, sc1 = 0.f;
      if (sl < rem) {
        const int my_kt = kt0 + sl;
        wlo = ml5_ld_stream_u4(wr + (size_t)my_kt * 128 + q * 16);
        whi = ml5_ld_stream_u4(wr + (size_t)my_kt * 128 + 64 + q * 16);
        sc0 = __ldg(sc_col0 + my_kt);
        sc1 = __ldg(sc_col1 + my_kt);
      }
      ml5_cp_async_wait<0>();
      __syncthreads();
      if (sl < rem) compute_tile(sX[sl], wlo, whi, sc0, sc1);
      __syncthreads();
    }
  }

  float* red = reinterpret_cast<float*>(&sX[0][0]);
  if (sl > 0) {
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m0 = mt * 16 + r, m1 = m0 + 8;
      const int base = (nw_id * (KS - 1) + (sl - 1)) * M_MAX * 8;
      red[base + m0 * 8 + 2 * q] = acc[mt][0];
      red[base + m0 * 8 + 2 * q + 1] = acc[mt][1];
      red[base + m1 * 8 + 2 * q] = acc[mt][2];
      red[base + m1 * 8 + 2 * q + 1] = acc[mt][3];
    }
  }
  __syncthreads();
  if (sl == 0) {
    const int c0 = n0 + 2 * q;
    if (c0 < N) {
      const bool pair_ok = (c0 + 1 < N) && ((N & 1) == 0);
      #pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + r, m1 = m0 + 8;
        float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
        #pragma unroll
        for (int s_i = 1; s_i < KS; ++s_i) {
          const int base = (nw_id * (KS - 1) + (s_i - 1)) * M_MAX * 8;
          v0 += red[base + m0 * 8 + 2 * q];
          v1 += red[base + m0 * 8 + 2 * q + 1];
          v2 += red[base + m1 * 8 + 2 * q];
          v3 += red[base + m1 * 8 + 2 * q + 1];
        }
        if (m0 < m_cnt) {
          if (pair_ok) *reinterpret_cast<float2*>(yf + (size_t)m0 * N + c0) = make_float2(v0, v1);
          else { yf[(size_t)m0 * N + c0] = v0; if (c0 + 1 < N) yf[(size_t)m0 * N + c0 + 1] = v1; }
        }
        if (m1 < m_cnt) {
          if (pair_ok) *reinterpret_cast<float2*>(yf + (size_t)m1 * N + c0) = make_float2(v2, v3);
          else { yf[(size_t)m1 * N + c0] = v2; if (c0 + 1 < N) yf[(size_t)m1 * N + c0 + 1] = v3; }
        }
      }
    }
  }
}

}  // namespace

void ml5_gemv_int8_head(const uint8_t* q, const float* s, int N, int K,
                        const bf16* x, int M, float* out_f32, cudaStream_t st) {
  if (M <= 0 || N <= 0) return;
  HIVE_CHECK((K % 256) == 0 &&
             ((reinterpret_cast<uintptr_t>(q) & 15u) == 0) &&
             ((reinterpret_cast<uintptr_t>(x) & 15u) == 0),
             "ml5_gemv_int8_head requires K divisible by 256 and 16B-aligned q/x");
  static const int simt_max_m = [] {
    const char* v = getenv("HIVE_ML5_INT8_HEAD_SIMT_M");
    return (v && *v) ? atoi(v) : 3;
  }();
  if (M <= simt_max_m && M <= 3) {
    const int grid = (N + 3) >> 2;
    const size_t smem = (size_t)M * K * sizeof(bf16);
    if (M == 1) gemv_int8_head_1wpr_k<1><<<grid, 128, smem, st>>>(q, s, N, K, x, 1, out_f32);
    else if (M == 2) gemv_int8_head_1wpr_k<2><<<grid, 128, smem, st>>>(q, s, N, K, x, 2, out_f32);
    else gemv_int8_head_1wpr_k<3><<<grid, 128, smem, st>>>(q, s, N, K, x, 3, out_f32);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M <= 11 && hive::qwen::fn_gemv8_ok(N, K, 128, M)) {
    hive::qwen::fn_gemv8(q, s, 2, 128, N, K, x, K, M, nullptr, N, st, out_f32);
    return;
  }
  const int g32 = (N + 31) >> 5;
  for (int m0 = 0; m0 < M; m0 += 64) {
    const int mc = std::min(64, M - m0);
    const bf16* xm = x + (size_t)m0 * K;
    float* ym = out_f32 + (size_t)m0 * N;
    if (mc <= 16) {
      gemv_int8_head_cpasync_tc_k<1, 4, 2><<<g32, 256, 0, st>>>(q, s, N, K, xm, mc, ym);
    } else if (mc <= 32) {
      gemv_int8_head_cpasync_tc_k<2, 4, 2><<<g32, 256, 0, st>>>(q, s, N, K, xm, mc, ym);
    } else {
      gemv_int8_head_cpasync_tc_k<4, 4, 2><<<g32, 256, 0, st>>>(q, s, N, K, xm, mc, ym);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::ml5
