// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash CUDA FP8 PTX linear/dequant, elementwise, RMSNorm, iHC, Engram, M-RoPE, Router, layout, and DFly2 kernels.
#include "hive/hy4/hy4_kernels.h"

#include <cstring>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "hive/common.h"
#include "hive/glm/fp8b.h"
#include "hy4_mma.cuh"

namespace hive::hy4 {

namespace {

constexpr float kEngramEps = 1.1920928955078125e-7f;  // IEEE-754 FLT_EPSILON (PyTorch nn.RMSNorm default)

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ void e4m3x4(uint32_t word, float (&w)[4]) {
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(word & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(word >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  w[0] = a.x;
  w[1] = a.y;
  w[2] = b.x;
  w[3] = b.y;
}

__device__ __forceinline__ void e4m3x8(uint32_t w0, uint32_t w1, float (&w)[8]) {
  float a[4], b[4];
  e4m3x4(w0, a);
  e4m3x4(w1, b);
  w[0] = a[0]; w[1] = a[1]; w[2] = a[2]; w[3] = a[3];
  w[4] = b[0]; w[5] = b[1]; w[6] = b[2]; w[7] = b[3];
}

__device__ __forceinline__ void e4m3x16(const uint4 q, float (&w)[16]) {
  const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float t[4];
    e4m3x4(words[j], t);
    w[4 * j + 0] = t[0];
    w[4 * j + 1] = t[1];
    w[4 * j + 2] = t[2];
    w[4 * j + 3] = t[3];
  }
}

__device__ __forceinline__ void bf16x4_to_f(const uint2 v, float (&f)[4]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

__device__ __forceinline__ void bf16x8_to_f(const uint4 v, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
  f[4] = __uint_as_float(v.z << 16);
  f[5] = __uint_as_float(v.z & 0xFFFF0000u);
  f[6] = __uint_as_float(v.w << 16);
  f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint4 pack_bf16x8_scaled(const float* f, float s) {
  return make_uint4(pack_bf16x2_u32(f[0] * s, f[1] * s),
                    pack_bf16x2_u32(f[2] * s, f[3] * s),
                    pack_bf16x2_u32(f[4] * s, f[5] * s),
                    pack_bf16x2_u32(f[6] * s, f[7] * s));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---- SM120 PTX FP8 E4M3 block-128 GEMV (M <= 8, BF16 or FP32 output, optional ACC) ----
// One warp per output row n, WARPS warps/block (`WARPS=2` for N<=4096 kills 33% tail wave on 188 SMs).
// Processes 8 weights at a time (2 x e4m3x4) to cut live register pressure in half for M=8.
template <int MM, int WARPS, bool F32_OUT = false, bool ACC = false>
__global__ void __launch_bounds__(WARPS * 32)
hy4_fp8_gemv_k(const uint8_t* __restrict__ W, const float* __restrict__ S, int N, int K,
               const bf16* __restrict__ x, int ldx, int M, void* __restrict__ y, int ldy) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + warp;
  const int kb_n = (K + 127) / 128;
  const int n_chunks = K >> 4;
  const uint4* wr = (n < N) ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  const float* srow = (n < N) ? (S + static_cast<size_t>(n >> 7) * kb_n) : nullptr;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  float s0 = 0.0f;
  if (n < N && lane < n_chunks) {
    q0 = ld_stream(wr + lane);
    s0 = __ldg(srow + (lane >> 3));
  }
  pdl::wait();
  if (n >= N) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
    const float s = (c == lane) ? s0 : __ldg(srow + (c >> 3));
    float d[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) d[m] = 0.0f;
    {
      float wf[8];
      e4m3x8(q.x, q.y, wf);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ldx + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp), xf);
        d[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], d[m]))))))));
      }
    }
    {
      float wf[8];
      e4m3x8(q.z, q.w, wf);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ldx + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp + 1), xf);
        d[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], d[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      acc[m] = fmaf(d[m], s, acc[m]);
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) {
      if (m >= M) break;
    }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) {
      const size_t idx = static_cast<size_t>(m) * ldy + n;
      if constexpr (F32_OUT) {
        static_cast<float*>(y)[idx] = sum;
      } else if constexpr (ACC) {
        bf16* yp = static_cast<bf16*>(y);
        yp[idx] = f2bf(bf2f(yp[idx]) + sum);
      } else {
        static_cast<bf16*>(y)[idx] = f2bf(sum);
      }
    }
  }
}

// ---- SM120 FP8 E4M3 block-128 GEMV reading FP32 input and accumulating into BF16 y (routed_up) ----
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_fp8_gemv_f32in_acc_k(const uint8_t* __restrict__ W, const float* __restrict__ S, int N, int K,
                         const float* __restrict__ x, int M, bf16* __restrict__ y) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + warp;
  const int kb_n = (K + 127) / 128;
  const int n_chunks = K >> 4;
  const uint4* wr = (n < N) ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  const float* srow = (n < N) ? (S + static_cast<size_t>(n >> 7) * kb_n) : nullptr;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  float s0 = 0.0f;
  if (n < N && lane < n_chunks) {
    q0 = ld_stream(wr + lane);
    s0 = __ldg(srow + (lane >> 3));
  }
  pdl::wait();
  if (n >= N) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
    const float s = (c == lane) ? s0 : __ldg(srow + (c >> 3));
    float d[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) d[m] = 0.0f;
    {
      float wf[8];
      e4m3x8(q.x, q.y, wf);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + c * 16);
        const float4 x0 = __ldg(xp);
        const float4 x1 = __ldg(xp + 1);
        d[m] = fmaf(wf[0], bf2f(f2bf(x0.x)), fmaf(wf[1], bf2f(f2bf(x0.y)),
               fmaf(wf[2], bf2f(f2bf(x0.z)), fmaf(wf[3], bf2f(f2bf(x0.w)),
               fmaf(wf[4], bf2f(f2bf(x1.x)), fmaf(wf[5], bf2f(f2bf(x1.y)),
               fmaf(wf[6], bf2f(f2bf(x1.z)), fmaf(wf[7], bf2f(f2bf(x1.w)), d[m]))))))));
      }
    }
    {
      float wf[8];
      e4m3x8(q.z, q.w, wf);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + c * 16);
        const float4 x2 = __ldg(xp + 2);
        const float4 x3 = __ldg(xp + 3);
        d[m] = fmaf(wf[0], bf2f(f2bf(x2.x)), fmaf(wf[1], bf2f(f2bf(x2.y)),
               fmaf(wf[2], bf2f(f2bf(x2.z)), fmaf(wf[3], bf2f(f2bf(x2.w)),
               fmaf(wf[4], bf2f(f2bf(x3.x)), fmaf(wf[5], bf2f(f2bf(x3.y)),
               fmaf(wf[6], bf2f(f2bf(x3.z)), fmaf(wf[7], bf2f(f2bf(x3.w)), d[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      acc[m] = fmaf(d[m], s, acc[m]);
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) {
      const size_t idx = static_cast<size_t>(m) * N + n;
      y[idx] = f2bf(bf2f(y[idx]) + sum);
    }
  }
}

// ---- On-device 1-step BF16 -> FP8 E4M3 block-128 quantizer ----
__global__ void __launch_bounds__(256)
hy4_quant_bf16_to_fp8_b128_k(const bf16* __restrict__ src, int N, int K,
                             uint8_t* __restrict__ w_out, float* __restrict__ s_out) {
  const int nb = blockIdx.y;
  const int kb = blockIdx.x;
  const int kb_n = (K + 127) / 128;
  const int r0 = nb * 128;
  const int c0 = kb * 128;
  const int nr = min(128, N - r0);
  const int nc = min(128, K - c0);
  const int total = nr * nc;
  const int tid = threadIdx.x;

  float amax = 0.0f;
  for (int idx = tid; idx < total; idx += 256) {
    const int r = r0 + (idx / nc);
    const int c = c0 + (idx % nc);
    amax = fmaxf(amax, fabsf(bf2f(src[static_cast<size_t>(r) * K + c])));
  }
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
  }
  __shared__ float sm[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sm[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) {
      const float sc = fmaxf(v / 448.0f, 1e-12f);
      sm[0] = sc;
      s_out[static_cast<size_t>(nb) * kb_n + kb] = sc;
    }
  }
  __syncthreads();

  const float inv_s = 1.0f / sm[0];
  for (int idx = tid; idx < total; idx += 256) {
    const int r = r0 + (idx / nc);
    const int c = c0 + (idx % nc);
    const size_t pos = static_cast<size_t>(r) * K + c;
    const float v = bf2f(src[pos]) * inv_s;
    w_out[pos] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
  }
}

// ---- SM120 Tensor-Core Direct FP8-weight x BF16-act GEMM (zero dequant_tmp DRAM round-trip!) ----
// Converts FP8 block-128 weights to BF16 on-chip (matching hy4_fp8_dequant rounding) into padded SMEM
// and executes mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// Small-M variant: BM=16, BN=64, BK=64, 4 warps (128 threads), 10.4 KiB smem -> 6+ blocks/SM for M=9..64.
template <bool F32_OUT, bool ACC = false, bool F32_IN = false>
__global__ void __launch_bounds__(128)
hy4_fp8_tc_gemm_m16_k(const uint8_t* __restrict__ W, const float* __restrict__ S, int N, int K,
                      const void* __restrict__ x, int M, void* __restrict__ y) {
  constexpr int BM = 16, BN = 64, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 b_s[BN][PAD];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int kb_n = (K + 127) / 128;

  // 4 warps divide BN=64 into 4 x 16 cols (2 m16n8k16 tiles per warp).
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Load A [16, 64] BF16 (or F32 rounded on-chip to BF16): 128 threads x 8 elems = full tile in 1 pass!
    {
      const int mr = tid >> 3;
      const int kc = (tid & 7) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + mr < M && k0 + kc < K) {
        if constexpr (F32_IN) {
          const float4* fp = reinterpret_cast<const float4*>(
              static_cast<const float*>(x) + static_cast<size_t>(m0 + mr) * K + k0 + kc);
          const float4 f0 = __ldg(fp);
          const float4 f1 = __ldg(fp + 1);
          v = make_uint4(pack_bf16x2_u32(f0.x, f0.y), pack_bf16x2_u32(f0.z, f0.w),
                         pack_bf16x2_u32(f1.x, f1.y), pack_bf16x2_u32(f1.z, f1.w));
        } else {
          v = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const bf16*>(x) + static_cast<size_t>(m0 + mr) * K + k0 + kc));
        }
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    // Load & dequant B [64, 64] FP8 -> BF16: 128 threads x 2 uint4 (32 FP8 = half a row) -> 1 scale load/thread!
    {
      const int nr = tid >> 1;
      const int half = tid & 1;
      const int kc = half * 32;
      if (n0 + nr < N && k0 + kc < K) {
        const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0 + nr) * K + k0 + kc);
        const float sc = __ldg(S + static_cast<size_t>((n0 + nr) >> 7) * kb_n + ((k0 + kc) >> 7));
        const uint4 q0 = ld_stream(wp);
        const uint4 q1 = ld_stream(wp + 1);
        float f[16];
        e4m3x16(q0, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = pack_bf16x8_scaled(f + 8, sc);
        e4m3x16(q1, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 16]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 24]) = pack_bf16x8_scaled(f + 8, sc);
      } else {
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 16]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 24]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int wn = warp * 16;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      const uint32_t a[4] = {tc::pair(&a_s[r][k + 2 * q]), tc::pair(&a_s[r + 8][k + 2 * q]),
                             tc::pair(&a_s[r][k + 2 * q + 8]), tc::pair(&a_s[r + 8][k + 2 * q + 8])};
      const uint32_t b0[2] = {tc::pair(&b_s[wn + r][k + 2 * q]), tc::pair(&b_s[wn + r][k + 2 * q + 8])};
      const uint32_t b1[2] = {tc::pair(&b_s[wn + 8 + r][k + 2 * q]), tc::pair(&b_s[wn + 8 + r][k + 2 * q + 8])};
      tc::mma(acc0, a, b0);
      tc::mma(acc1, a, b1);
    }
    __syncthreads();
  }

  const int wn = warp * 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int mr = m0 + r + (j >> 1) * 8;
    if (mr >= M) continue;
    const int nr0 = n0 + wn + 2 * q + (j & 1);
    const int nr1 = nr0 + 8;
    if (nr0 < N) {
      const size_t idx = static_cast<size_t>(mr) * N + nr0;
      const float v = ACC ? (F32_OUT ? static_cast<float*>(y)[idx] + acc0[j] : bf2f(static_cast<bf16*>(y)[idx]) + acc0[j]) : acc0[j];
      if constexpr (F32_OUT) static_cast<float*>(y)[idx] = v;
      else static_cast<bf16*>(y)[idx] = f2bf(v);
    }
    if (nr1 < N) {
      const size_t idx = static_cast<size_t>(mr) * N + nr1;
      const float v = ACC ? (F32_OUT ? static_cast<float*>(y)[idx] + acc1[j] : bf2f(static_cast<bf16*>(y)[idx]) + acc1[j]) : acc1[j];
      if constexpr (F32_OUT) static_cast<float*>(y)[idx] = v;
      else static_cast<bf16*>(y)[idx] = f2bf(v);
    }
  }
}

// Split-K SM120 FP8 TC GEMM (BM=16, BN=64, BK=64) for narrow N <= 8192 (e.g. o_proj N=3072, K=16384):
// saturates all 188 SMs by splitting K across blockIdx.z and writing FP32 partials into dequant_tmp.
template <bool F32_IN = false>
__global__ void __launch_bounds__(128)
hy4_fp8_tc_gemm_m16_sk_k(const uint8_t* __restrict__ W, const float* __restrict__ S, int N, int K,
                         const void* __restrict__ x, int M, int split_k, float* __restrict__ part) {
  constexpr int BM = 16, BN = 64, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 b_s[BN][PAD];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int sk = blockIdx.z;
  const int k_tiles = K / BK;
  const int kt0 = (k_tiles * sk) / split_k;
  const int kt1 = (k_tiles * (sk + 1)) / split_k;
  const int kb_n = (K + 127) / 128;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  for (int kt = kt0; kt < kt1; ++kt) {
    const int k0 = kt * BK;
    {
      const int mr = tid >> 3;
      const int kc = (tid & 7) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + mr < M && k0 + kc < K) {
        if constexpr (F32_IN) {
          const float4* fp = reinterpret_cast<const float4*>(
              static_cast<const float*>(x) + static_cast<size_t>(m0 + mr) * K + k0 + kc);
          const float4 f0 = __ldg(fp);
          const float4 f1 = __ldg(fp + 1);
          v = make_uint4(pack_bf16x2_u32(f0.x, f0.y), pack_bf16x2_u32(f0.z, f0.w),
                         pack_bf16x2_u32(f1.x, f1.y), pack_bf16x2_u32(f1.z, f1.w));
        } else {
          v = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const bf16*>(x) + static_cast<size_t>(m0 + mr) * K + k0 + kc));
        }
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    {
      const int nr = tid >> 1;
      const int half = tid & 1;
      const int kc = half * 32;
      if (n0 + nr < N && k0 + kc < K) {
        const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0 + nr) * K + k0 + kc);
        const float sc = __ldg(S + static_cast<size_t>((n0 + nr) >> 7) * kb_n + ((k0 + kc) >> 7));
        const uint4 q0 = ld_stream(wp);
        const uint4 q1 = ld_stream(wp + 1);
        float f[16];
        e4m3x16(q0, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = pack_bf16x8_scaled(f + 8, sc);
        e4m3x16(q1, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 16]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 24]) = pack_bf16x8_scaled(f + 8, sc);
      } else {
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 16]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 24]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int wn = warp * 16;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      const uint32_t a[4] = {tc::pair(&a_s[r][k + 2 * q]), tc::pair(&a_s[r + 8][k + 2 * q]),
                             tc::pair(&a_s[r][k + 2 * q + 8]), tc::pair(&a_s[r + 8][k + 2 * q + 8])};
      const uint32_t b0[2] = {tc::pair(&b_s[wn + r][k + 2 * q]), tc::pair(&b_s[wn + r][k + 2 * q + 8])};
      const uint32_t b1[2] = {tc::pair(&b_s[wn + 8 + r][k + 2 * q]), tc::pair(&b_s[wn + 8 + r][k + 2 * q + 8])};
      tc::mma(acc0, a, b0);
      tc::mma(acc1, a, b1);
    }
    __syncthreads();
  }

  float* dst = part + static_cast<size_t>(sk) * M * N;
  const int wn = warp * 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int mr = m0 + r + (j >> 1) * 8;
    if (mr >= M) continue;
    const int nr0 = n0 + wn + 2 * q + (j & 1);
    const int nr1 = nr0 + 8;
    if (nr0 < N) dst[static_cast<size_t>(mr) * N + nr0] = acc0[j];
    if (nr1 < N) dst[static_cast<size_t>(mr) * N + nr1] = acc1[j];
  }
}

template <bool ACC>
__global__ void __launch_bounds__(256)
hy4_splitk_reduce_k(const float* __restrict__ part, int split_k, size_t elems, bf16* __restrict__ y) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) sum += part[static_cast<size_t>(s) * elems + i];
  if constexpr (ACC) y[i] = f2bf(bf2f(y[i]) + sum);
  else y[i] = f2bf(sum);
}

// Large-M variant: BM=64, BN=64, BK=64, 8 warps (256 threads, 4x2 warp grid -> 16x32 per warp, 18.4 KiB smem).
template <bool F32_OUT, bool ACC = false>
__global__ void __launch_bounds__(256)
hy4_fp8_tc_gemm_m64_k(const uint8_t* __restrict__ W, const float* __restrict__ S, int N, int K,
                      const bf16* __restrict__ x, int M, void* __restrict__ y) {
  constexpr int BM = 64, BN = 64, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 b_s[BN][PAD];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 (each owns 16 rows)
  const int wn = warp & 1;   // 0..1 (each owns 32 cols = 4 x 8)
  const int r = lane >> 2;
  const int q = lane & 3;
  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int kb_n = (K + 127) / 128;

  float acc[4][4] = {{0.f}};

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Load A [64, 64] BF16: 256 threads x 2 uint4 (8 BF16 each) = 4096 BF16
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int mr = idx >> 3;
      const int kc = (idx & 7) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + mr < M && k0 + kc < K) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + mr) * K + k0 + kc));
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    // Load & dequant B [64, 64] FP8 -> BF16: 256 threads x 1 uint4 (16 FP8)
    {
      const int nr = tid >> 2;
      const int kc = (tid & 3) << 4;
      if (n0 + nr < N && k0 + kc < K) {
        const uint4 qv = ld_stream(reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0 + nr) * K + k0 + kc));
        const float sc = __ldg(S + static_cast<size_t>((n0 + nr) >> 7) * kb_n + ((k0 + kc) >> 7));
        float f[16];
        e4m3x16(qv, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = pack_bf16x8_scaled(f + 8, sc);
      } else {
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int am = wm * 16;
    const int bn = wn * 32;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      const uint32_t a[4] = {tc::pair(&a_s[am + r][k + 2 * q]), tc::pair(&a_s[am + r + 8][k + 2 * q]),
                             tc::pair(&a_s[am + r][k + 2 * q + 8]), tc::pair(&a_s[am + r + 8][k + 2 * q + 8])};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t b[2] = {tc::pair(&b_s[bn + t * 8 + r][k + 2 * q]),
                               tc::pair(&b_s[bn + t * 8 + r][k + 2 * q + 8])};
        tc::mma(acc[t], a, b);
      }
    }
    __syncthreads();
  }

  const int am = wm * 16;
  const int bn = wn * 32;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int mr = m0 + am + r + (j >> 1) * 8;
      const int nr = n0 + bn + t * 8 + 2 * q + (j & 1);
      if (mr < M && nr < N) {
        const size_t idx = static_cast<size_t>(mr) * N + nr;
        const float v = ACC ? (F32_OUT ? static_cast<float*>(y)[idx] + acc[t][j] : bf2f(static_cast<bf16*>(y)[idx]) + acc[t][j]) : acc[t][j];
        if constexpr (F32_OUT) static_cast<float*>(y)[idx] = v;
        else static_cast<bf16*>(y)[idx] = f2bf(v);
      }
    }
  }
}

// ---- SM120 Fused FP8 Gate + Up + Plain SiLU-Mul GEMV (M <= 8, DFly2/2.1 & Shared MLPs) ----
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_fp8_gu_silu_gemv_k(const uint8_t* __restrict__ Wg, const float* __restrict__ Sg,
                       const uint8_t* __restrict__ Wu, const float* __restrict__ Su,
                       int N, int K, const bf16* __restrict__ x, int M, bf16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + warp;
  const int kb_n = (K + 127) / 128;
  const int n_chunks = K >> 4;
  const uint4* wgr = (n < N) ? reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(n) * K) : nullptr;
  const uint4* wur = (n < N) ? reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(n) * K) : nullptr;
  const float* sgr = (n < N) ? (Sg + static_cast<size_t>(n >> 7) * kb_n) : nullptr;
  const float* sur = (n < N) ? (Su + static_cast<size_t>(n >> 7) * kb_n) : nullptr;

  uint4 qg0 = make_uint4(0u, 0u, 0u, 0u), qu0 = make_uint4(0u, 0u, 0u, 0u);
  float sg0 = 0.0f, su0 = 0.0f;
  if (n < N && lane < n_chunks) {
    qg0 = ld_stream(wgr + lane);
    qu0 = ld_stream(wur + lane);
    sg0 = __ldg(sgr + (lane >> 3));
    su0 = __ldg(sur + (lane >> 3));
  }
  pdl::wait();
  if (n >= N) return;

  float ag[MM], au[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qg = (c == lane) ? qg0 : ld_stream(wgr + c);
    const uint4 qu = (c == lane) ? qu0 : ld_stream(wur + c);
    const float sg = (c == lane) ? sg0 : __ldg(sgr + (c >> 3));
    const float su = (c == lane) ? su0 : __ldg(sur + (c >> 3));
    float dg[MM], du[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) { dg[m] = 0.0f; du[m] = 0.0f; }
    {
      float wg[8], wu[8];
      e4m3x8(qg.x, qg.y, wg);
      e4m3x8(qu.x, qu.y, wu);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp), xf);
        dg[m] = fmaf(wg[0], xf[0], fmaf(wg[1], xf[1], fmaf(wg[2], xf[2], fmaf(wg[3], xf[3],
                fmaf(wg[4], xf[4], fmaf(wg[5], xf[5], fmaf(wg[6], xf[6], fmaf(wg[7], xf[7], dg[m]))))))));
        du[m] = fmaf(wu[0], xf[0], fmaf(wu[1], xf[1], fmaf(wu[2], xf[2], fmaf(wu[3], xf[3],
                fmaf(wu[4], xf[4], fmaf(wu[5], xf[5], fmaf(wu[6], xf[6], fmaf(wu[7], xf[7], du[m]))))))));
      }
    }
    {
      float wg[8], wu[8];
      e4m3x8(qg.z, qg.w, wg);
      e4m3x8(qu.z, qu.w, wu);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp + 1), xf);
        dg[m] = fmaf(wg[0], xf[0], fmaf(wg[1], xf[1], fmaf(wg[2], xf[2], fmaf(wg[3], xf[3],
                fmaf(wg[4], xf[4], fmaf(wg[5], xf[5], fmaf(wg[6], xf[6], fmaf(wg[7], xf[7], dg[m]))))))));
        du[m] = fmaf(wu[0], xf[0], fmaf(wu[1], xf[1], fmaf(wu[2], xf[2], fmaf(wu[3], xf[3],
                fmaf(wu[4], xf[4], fmaf(wu[5], xf[5], fmaf(wu[6], xf[6], fmaf(wu[7], xf[7], du[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      ag[m] = fmaf(dg[m], sg, ag[m]);
      au[m] = fmaf(du[m], su, au[m]);
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float g = warp_sum(ag[m]);
    const float u = warp_sum(au[m]);
    if (lane == 0) {
      out[static_cast<size_t>(m) * N + n] = f2bf((g / (1.0f + expf(-g))) * u);
    }
  }
}

// ---- SM120 Fused Triple FP8 GEMV sharing input x (M <= 8: linear_gate + q_a + kv_a in 1 launch, 0 ULP!) ----
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_fp8_triple_gemv_k(const uint8_t* __restrict__ W1, const float* __restrict__ S1, int N1, bf16* __restrict__ y1,
                      const uint8_t* __restrict__ W2, const float* __restrict__ S2, int N2, bf16* __restrict__ y2,
                      const uint8_t* __restrict__ W3, const float* __restrict__ S3, int N3, bf16* __restrict__ y3,
                      int b1, int b2, int K, const bf16* __restrict__ x, int M) {
  const int bx = blockIdx.x;
  const uint8_t* W = W1;
  const float* S = S1;
  int N = N1;
  bf16* y = y1;
  int local_bx = bx;
  if (bx >= b1) {
    if (bx < b1 + b2) {
      W = W2; S = S2; N = N2; y = y2; local_bx = bx - b1;
    } else {
      W = W3; S = S3; N = N3; y = y3; local_bx = bx - b1 - b2;
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = local_bx * WARPS + warp;
  const int kb_n = (K + 127) / 128;
  const int n_chunks = K >> 4;
  const uint4* wr = (n < N) ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  const float* srow = (n < N) ? (S + static_cast<size_t>(n >> 7) * kb_n) : nullptr;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  float s0 = 0.0f;
  if (n < N && lane < n_chunks) {
    q0 = ld_stream(wr + lane);
    s0 = __ldg(srow + (lane >> 3));
  }
  pdl::wait();
  if (n >= N) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
    const float s = (c == lane) ? s0 : __ldg(srow + (c >> 3));
    float d[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) d[m] = 0.0f;
    {
      float wf[8];
      e4m3x8(q.x, q.y, wf);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp), xf);
        d[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], d[m]))))))));
      }
    }
    {
      float wf[8];
      e4m3x8(q.z, q.w, wf);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp + 1), xf);
        d[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], d[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      acc[m] = fmaf(d[m], s, acc[m]);
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) y[static_cast<size_t>(m) * N + n] = f2bf(sum);
  }
}

// ---- SM120 Fused FP8 Routed-Down + Shared Gate/Up + SiLU GEMV (M <= 8: 2 launches -> 1 launch, 0 ULP!) ----
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_fp8_rd_sh_gu_gemv_k(const uint8_t* __restrict__ Wrd, const float* __restrict__ Srd, int Nrd, bf16* __restrict__ yrd,
                        const uint8_t* __restrict__ Wsg, const float* __restrict__ Ssg,
                        const uint8_t* __restrict__ Wsu, const float* __restrict__ Ssu,
                        int Nsh, bf16* __restrict__ ymid,
                        int brd, int K, const bf16* __restrict__ x, int M) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kb_n = (K + 127) / 128;
  const int n_chunks = K >> 4;
  const int bx = blockIdx.x;

  if (bx < brd) {
    const int n = bx * WARPS + warp;
    const uint4* wr = (n < Nrd) ? reinterpret_cast<const uint4*>(Wrd + static_cast<size_t>(n) * K) : nullptr;
    const float* srow = (n < Nrd) ? (Srd + static_cast<size_t>(n >> 7) * kb_n) : nullptr;
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
    float s0 = 0.0f;
    if (n < Nrd && lane < n_chunks) {
      q0 = ld_stream(wr + lane);
      s0 = __ldg(srow + (lane >> 3));
    }
    pdl::wait();
    if (n >= Nrd) return;

    float acc[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

    for (int c = lane; c < n_chunks; c += 32) {
      const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
      const float s = (c == lane) ? s0 : __ldg(srow + (c >> 3));
      float d[MM];
#pragma unroll
      for (int m = 0; m < MM; ++m) d[m] = 0.0f;
      {
        float wf[8];
        e4m3x8(q.x, q.y, wf);
#pragma unroll
        for (int m = 0; m < MM; ++m) {
          if constexpr (MM > 1) { if (m >= M) break; }
          const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
          float xf[8];
          bf16x8_to_f(__ldg(xp), xf);
          d[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
                 fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], d[m]))))))));
        }
      }
      {
        float wf[8];
        e4m3x8(q.z, q.w, wf);
#pragma unroll
        for (int m = 0; m < MM; ++m) {
          if constexpr (MM > 1) { if (m >= M) break; }
          const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
          float xf[8];
          bf16x8_to_f(__ldg(xp + 1), xf);
          d[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
                 fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], d[m]))))))));
        }
      }
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        acc[m] = fmaf(d[m], s, acc[m]);
      }
    }
    pdl::trigger();

#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      const float sum = warp_sum(acc[m]);
      if (lane == 0) yrd[static_cast<size_t>(m) * Nrd + n] = f2bf(sum);
    }
    return;
  }

  const int n = (bx - brd) * WARPS + warp;
  const uint4* wgr = (n < Nsh) ? reinterpret_cast<const uint4*>(Wsg + static_cast<size_t>(n) * K) : nullptr;
  const uint4* wur = (n < Nsh) ? reinterpret_cast<const uint4*>(Wsu + static_cast<size_t>(n) * K) : nullptr;
  const float* sgr = (n < Nsh) ? (Ssg + static_cast<size_t>(n >> 7) * kb_n) : nullptr;
  const float* sur = (n < Nsh) ? (Ssu + static_cast<size_t>(n >> 7) * kb_n) : nullptr;
  uint4 qg0 = make_uint4(0u, 0u, 0u, 0u), qu0 = make_uint4(0u, 0u, 0u, 0u);
  float sg0 = 0.0f, su0 = 0.0f;
  if (n < Nsh && lane < n_chunks) {
    qg0 = ld_stream(wgr + lane);
    qu0 = ld_stream(wur + lane);
    sg0 = __ldg(sgr + (lane >> 3));
    su0 = __ldg(sur + (lane >> 3));
  }
  pdl::wait();
  if (n >= Nsh) return;

  float ag[MM], au[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qg = (c == lane) ? qg0 : ld_stream(wgr + c);
    const uint4 qu = (c == lane) ? qu0 : ld_stream(wur + c);
    const float sg = (c == lane) ? sg0 : __ldg(sgr + (c >> 3));
    const float su = (c == lane) ? su0 : __ldg(sur + (c >> 3));
    float dg[MM], du[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) { dg[m] = 0.0f; du[m] = 0.0f; }
    {
      float wg[8], wu[8];
      e4m3x8(qg.x, qg.y, wg);
      e4m3x8(qu.x, qu.y, wu);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp), xf);
        dg[m] = fmaf(wg[0], xf[0], fmaf(wg[1], xf[1], fmaf(wg[2], xf[2], fmaf(wg[3], xf[3],
                fmaf(wg[4], xf[4], fmaf(wg[5], xf[5], fmaf(wg[6], xf[6], fmaf(wg[7], xf[7], dg[m]))))))));
        du[m] = fmaf(wu[0], xf[0], fmaf(wu[1], xf[1], fmaf(wu[2], xf[2], fmaf(wu[3], xf[3],
                fmaf(wu[4], xf[4], fmaf(wu[5], xf[5], fmaf(wu[6], xf[6], fmaf(wu[7], xf[7], du[m]))))))));
      }
    }
    {
      float wg[8], wu[8];
      e4m3x8(qg.z, qg.w, wg);
      e4m3x8(qu.z, qu.w, wu);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + c * 16);
        float xf[8];
        bf16x8_to_f(__ldg(xp + 1), xf);
        dg[m] = fmaf(wg[0], xf[0], fmaf(wg[1], xf[1], fmaf(wg[2], xf[2], fmaf(wg[3], xf[3],
                fmaf(wg[4], xf[4], fmaf(wg[5], xf[5], fmaf(wg[6], xf[6], fmaf(wg[7], xf[7], dg[m]))))))));
        du[m] = fmaf(wu[0], xf[0], fmaf(wu[1], xf[1], fmaf(wu[2], xf[2], fmaf(wu[3], xf[3],
                fmaf(wu[4], xf[4], fmaf(wu[5], xf[5], fmaf(wu[6], xf[6], fmaf(wu[7], xf[7], du[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      ag[m] = fmaf(dg[m], sg, ag[m]);
      au[m] = fmaf(du[m], su, au[m]);
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float g = warp_sum(ag[m]);
    const float u = warp_sum(au[m]);
    if (lane == 0) ymid[static_cast<size_t>(m) * Nsh + n] = f2bf((g / (1.0f + expf(-g))) * u);
  }
}

// ---- SM120 Tensor-Core Fused Triple FP8 GEMM (M = 9..64: linear_gate + q_a + kv_a in 1 launch!) ----
__global__ void __launch_bounds__(128)
hy4_fp8_tc_triple_gemm_m16_k(const uint8_t* __restrict__ W1, const float* __restrict__ S1, int N1, bf16* __restrict__ y1,
                             const uint8_t* __restrict__ W2, const float* __restrict__ S2, int N2, bf16* __restrict__ y2,
                             const uint8_t* __restrict__ W3, const float* __restrict__ S3, int N3, bf16* __restrict__ y3,
                             int bn1, int bn2, int K, const bf16* __restrict__ x, int M) {
  constexpr int BM = 16, BN = 64, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 b_s[BN][PAD];

  const int bx = blockIdx.x;
  const uint8_t* W = W1;
  const float* S = S1;
  int N = N1;
  bf16* y = y1;
  int lbx = bx;
  if (bx >= bn1) {
    if (bx < bn1 + bn2) {
      W = W2; S = S2; N = N2; y = y2; lbx = bx - bn1;
    } else {
      W = W3; S = S3; N = N3; y = y3; lbx = bx - bn1 - bn2;
    }
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int m0 = blockIdx.y * BM;
  const int n0 = lbx * BN;
  const int kb_n = (K + 127) / 128;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  for (int k0 = 0; k0 < K; k0 += BK) {
    {
      const int mr = tid >> 3;
      const int kc = (tid & 7) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + mr < M && k0 + kc < K) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + mr) * K + k0 + kc));
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    {
      const int nr = tid >> 1;
      const int half = tid & 1;
      const int kc = half * 32;
      if (n0 + nr < N && k0 + kc < K) {
        const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n0 + nr) * K + k0 + kc);
        const float sc = __ldg(S + static_cast<size_t>((n0 + nr) >> 7) * kb_n + ((k0 + kc) >> 7));
        const uint4 q0 = ld_stream(wp);
        const uint4 q1 = ld_stream(wp + 1);
        float f[16];
        e4m3x16(q0, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = pack_bf16x8_scaled(f + 8, sc);
        e4m3x16(q1, f);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 16]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 24]) = pack_bf16x8_scaled(f + 8, sc);
      } else {
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 8]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 16]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&b_s[nr][kc + 24]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int wn = warp * 16;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      const uint32_t a[4] = {tc::pair(&a_s[r][k + 2 * q]), tc::pair(&a_s[r + 8][k + 2 * q]),
                             tc::pair(&a_s[r][k + 2 * q + 8]), tc::pair(&a_s[r + 8][k + 2 * q + 8])};
      const uint32_t b0[2] = {tc::pair(&b_s[wn + r][k + 2 * q]), tc::pair(&b_s[wn + r][k + 2 * q + 8])};
      const uint32_t b1v[2] = {tc::pair(&b_s[wn + 8 + r][k + 2 * q]), tc::pair(&b_s[wn + 8 + r][k + 2 * q + 8])};
      tc::mma(acc0, a, b0);
      tc::mma(acc1, a, b1v);
    }
    __syncthreads();
  }

  const int wn = warp * 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int mr = m0 + r + (j >> 1) * 8;
    if (mr >= M) continue;
    const int nr0 = n0 + wn + 2 * q + (j & 1);
    const int nr1 = nr0 + 8;
    if (nr0 < N) y[static_cast<size_t>(mr) * N + nr0] = f2bf(acc0[j]);
    if (nr1 < N) y[static_cast<size_t>(mr) * N + nr1] = f2bf(acc1[j]);
  }
}

// ---- SM120 Tensor-Core Fused Routed-Down + Shared Gate/Up + SiLU GEMM (M = 9..64, BN = 32 -> 192 CTAs @ B=24!) ----
__global__ void __launch_bounds__(128)
hy4_fp8_tc_rd_sh_gu_m16_k(const uint8_t* __restrict__ Wrd, const float* __restrict__ Srd, int Nrd, bf16* __restrict__ yrd,
                          const uint8_t* __restrict__ Wsg, const float* __restrict__ Ssg,
                          const uint8_t* __restrict__ Wsu, const float* __restrict__ Ssu,
                          int Nsh, bf16* __restrict__ ymid,
                          int bn_rd, int K, const bf16* __restrict__ x, int M) {
  constexpr int BM = 16, BN = 32, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 bg_s[BN][PAD];
  __shared__ bf16 bu_s[BN][PAD];

  const int bx = blockIdx.x;
  const bool is_rd = (bx < bn_rd);
  const int lbx = is_rd ? bx : (bx - bn_rd);
  const int N = is_rd ? Nrd : Nsh;
  const int n0 = lbx * BN;
  const int m0 = blockIdx.y * BM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int kb_n = (K + 127) / 128;

  float ag[4] = {0.f, 0.f, 0.f, 0.f};
  float au[4] = {0.f, 0.f, 0.f, 0.f};

  for (int k0 = 0; k0 < K; k0 += BK) {
    {
      const int mr = tid >> 3;
      const int kc = (tid & 7) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m0 + mr < M && k0 + kc < K) {
        v = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + mr) * K + k0 + kc));
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    if (is_rd) {
      // 128 threads x 16 FP8 = 2048 FP8 = [32, 64] tile
      const int nr = tid >> 2;
      const int kc = (tid & 3) << 4;
      if (n0 + nr < Nrd && k0 + kc < K) {
        const uint4 qv = ld_stream(reinterpret_cast<const uint4*>(Wrd + static_cast<size_t>(n0 + nr) * K + k0 + kc));
        const float sc = __ldg(Srd + static_cast<size_t>((n0 + nr) >> 7) * kb_n + ((k0 + kc) >> 7));
        float f[16];
        e4m3x16(qv, f);
        *reinterpret_cast<uint4*>(&bg_s[nr][kc + 0]) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(&bg_s[nr][kc + 8]) = pack_bf16x8_scaled(f + 8, sc);
      } else {
        *reinterpret_cast<uint4*>(&bg_s[nr][kc + 0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&bg_s[nr][kc + 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      // tid 0..63 load Gate [32, 64] (32 FP8/thread), tid 64..127 load Up [32, 64] (32 FP8/thread)
      const bool up_half = (tid >= 64);
      const int idx = tid & 63;
      const int nr = idx >> 1;
      const int kc = (idx & 1) << 5;
      bf16* dst = up_half ? &bu_s[nr][kc] : &bg_s[nr][kc];
      if (n0 + nr < Nsh && k0 + kc < K) {
        const uint8_t* Wp = up_half ? Wsu : Wsg;
        const float* Sp = up_half ? Ssu : Ssg;
        const uint4* wp = reinterpret_cast<const uint4*>(Wp + static_cast<size_t>(n0 + nr) * K + k0 + kc);
        const float sc = __ldg(Sp + static_cast<size_t>((n0 + nr) >> 7) * kb_n + ((k0 + kc) >> 7));
        const uint4 q0 = ld_stream(wp);
        const uint4 q1 = ld_stream(wp + 1);
        float f[16];
        e4m3x16(q0, f);
        *reinterpret_cast<uint4*>(dst + 0) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(dst + 8) = pack_bf16x8_scaled(f + 8, sc);
        e4m3x16(q1, f);
        *reinterpret_cast<uint4*>(dst + 16) = pack_bf16x8_scaled(f, sc);
        *reinterpret_cast<uint4*>(dst + 24) = pack_bf16x8_scaled(f + 8, sc);
      } else {
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 16) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 24) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int wn = warp * 8;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      const uint32_t a[4] = {tc::pair(&a_s[r][k + 2 * q]), tc::pair(&a_s[r + 8][k + 2 * q]),
                             tc::pair(&a_s[r][k + 2 * q + 8]), tc::pair(&a_s[r + 8][k + 2 * q + 8])};
      const uint32_t bg[2] = {tc::pair(&bg_s[wn + r][k + 2 * q]), tc::pair(&bg_s[wn + r][k + 2 * q + 8])};
      tc::mma(ag, a, bg);
      if (!is_rd) {
        const uint32_t bu[2] = {tc::pair(&bu_s[wn + r][k + 2 * q]), tc::pair(&bu_s[wn + r][k + 2 * q + 8])};
        tc::mma(au, a, bu);
      }
    }
    __syncthreads();
  }

  const int wn = warp * 8;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int mr = m0 + r + (j >> 1) * 8;
    const int nr = n0 + wn + 2 * q + (j & 1);
    if (mr < M && nr < N) {
      if (is_rd) {
        yrd[static_cast<size_t>(mr) * Nrd + nr] = f2bf(ag[j]);
      } else {
        // Match unfused intermediate BF16 rounding before SiLU-mul.
        const float g = bf2f(f2bf(ag[j]));
        const float u = bf2f(f2bf(au[j]));
        ymid[static_cast<size_t>(mr) * Nsh + nr] = f2bf((g / (1.0f + expf(-g))) * u);
      }
    }
  }
}

// ---- Fused Absorbed MLA Q Projection + q_pe Split (M <= 8) ----
// Replaces split_q_b + batched cuBLAS gemm_bf16_nn_batched + transpose_hm_to_mh in 1 coalesced launch!
// w_uk is [n_heads, 192, 512] row-major (contiguous along c=0..511).
// Grid: (8, n_heads), 32 threads (1 warp)/block -> 256 blocks (32H sparse/DFly) or 512 blocks (64H SWA):
// 100% SM saturation across 188 SMs, lockstep single-warp shared cache (zero __syncthreads() barrier!), 100% coalesced!
template <int MM>
__global__ void __launch_bounds__(32)
hy4_q_abs_gemv_k(const bf16* __restrict__ q_b, const bf16* __restrict__ w_uk,
                 int M, int n_heads, bf16* __restrict__ q_pe, bf16* __restrict__ q_abs) {
  __shared__ float sq[MM][192];
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  const int c0 = blockIdx.x * 32 + lane;  // 0..255 in units of bf16x2 (8 blocks x 32 lanes = 512 cols)
  const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w_uk + static_cast<size_t>(h) * 192 * 512);
  const uint32_t wraw0 = __ldg(w2 + c0);
  pdl::wait();

  // Cooperatively load q_nope [M, h, 0..191] into smem (3 iterations per warp), and blockIdx.x==0 copies q_pe [M, h, 192..255].
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const bf16* src = q_b + (static_cast<size_t>(m) * n_heads + h) * 256;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
      const int idx = it * 32 + lane;  // 0..95 -> 192 elements as bf16x2
      const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(src + idx * 2);
      const float2 f = __bfloat1622float2(p);
      sq[m][idx * 2 + 0] = f.x;
      sq[m][idx * 2 + 1] = f.y;
    }
    if (blockIdx.x == 0) {
      *reinterpret_cast<uint32_t*>(q_pe + (static_cast<size_t>(m) * n_heads + h) * 64 + lane * 2) =
          *reinterpret_cast<const uint32_t*>(src + 192 + lane * 2);
    }
  }
  __syncwarp();

  float a0[MM], a1[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

#pragma unroll 4
  for (int k = 0; k < 192; ++k) {
    const uint32_t wraw = (k == 0) ? wraw0 : __ldg(w2 + static_cast<size_t>(k) * 256 + c0);
    const float w0 = __uint_as_float(wraw << 16);
    const float w1 = __uint_as_float(wraw & 0xFFFF0000u);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      const float qv = sq[m][k];
      a0[m] = fmaf(qv, w0, a0[m]);
      a1[m] = fmaf(qv, w1, a1[m]);
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    uint32_t* dst = reinterpret_cast<uint32_t*>(q_abs + (static_cast<size_t>(m) * n_heads + h) * 512);
    dst[c0] = pack_bf16x2_u32(a0[m], a1[m]);
  }
}

// ---- Fused Absorbed MLA O Projection + Sigmoid Gate (M <= 8) ----
// Replaces transpose_mh_to_hm + batched cuBLAS + transpose_hm_to_mh + sigmoid_gate_mul in 1 launch!
// w_uv is [n_heads, 256, 512] row-major; 8 warps/block, 1 warp per output v in [0..255], 2 uint4 iters/lane.
template <int MM>
__global__ void __launch_bounds__(256)
hy4_o_v_gated_gemv_k(const bf16* __restrict__ o_lat, const bf16* __restrict__ w_uv,
                     const bf16* __restrict__ gate, int M, int n_heads, bf16* __restrict__ attn_out) {
  __shared__ uint4 so[MM][64];  // M x 512 BF16 = M x 64 uint4 (1 KiB at M=1, 8 KiB at M=8)
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v = blockIdx.x * 8 + warp;

  // Prefetch BOTH w_uv chunks from GDDR7 before waiting on preceding MLA attention kernel!
  uint4 q_pre[2];
  if (v < 256) {
    const uint4* wr = reinterpret_cast<const uint4*>(w_uv + (static_cast<size_t>(h) * 256 + v) * 512);
    q_pre[0] = ld_stream(wr + lane);
    q_pre[1] = ld_stream(wr + lane + 32);
  }
  pdl::wait();

  // Cooperatively cache o_lat[0..M-1, h, 0..511] in shared memory (shared across all 8 warps).
  const int total_u4 = M * 64;
  for (int i = tid; i < total_u4; i += 256) {
    const int m = i >> 6;
    const int c = i & 63;
    so[m][c] = __ldg(reinterpret_cast<const uint4*>(o_lat + (static_cast<size_t>(m) * n_heads + h) * 512) + c);
  }
  __syncthreads();

  if (v >= 256) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int c = lane + it * 32;
    float wf[8];
    bf16x8_to_f(q_pre[it], wf);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      float xf[8];
      bf16x8_to_f(so[m][c], xf);
      acc[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], acc[m]))))))));
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) {
      const size_t idx = (static_cast<size_t>(m) * n_heads + h) * 256 + v;
      const float g = bf2f(__ldg(gate + idx));
      const float sg = 1.0f / (1.0f + expf(-g));
      // Match unfused rounding: o_v is rounded to BF16 before sigmoid_gate_mul.
      attn_out[idx] = f2bf(bf2f(f2bf(sum)) * sg);
    }
  }
}

// ---- SM120 Streaming BF16 GEMV (M <= 8, 2 or 4 warps/block, 1 warp per output row) ----
// Uses 2 warps/block (64 threads) for narrow N <= 1536 to double block occupancy across 188 SMs with zero extra memory.
template <int MM, int WARPS, bool ACC, bool F32_OUT, bool HAS_BIAS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_bf16_gemv_k(const bf16* __restrict__ W, int N, int K,
                const bf16* __restrict__ x, int ldx, int M,
                void* __restrict__ y_out, int ldy, const bf16* __restrict__ bias) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + warp;
  const int n_chunks = K >> 3;
  const uint4* wr = (n < N) ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  if (n < N && lane < n_chunks) q0 = ld_stream(wr + lane);
  pdl::wait();
  if (n >= N) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
    float wf[8];
    bf16x8_to_f(q, wf);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) {
        if (m >= M) break;
      }
      const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ldx) + c);
      float xf[8];
      bf16x8_to_f(xr, xf);
      acc[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], acc[m]))))))));
    }
  }
  pdl::trigger();

  const float bv = (HAS_BIAS && lane == 0) ? bf2f(__ldg(bias + n)) : 0.0f;
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) {
      if (m >= M) break;
    }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) {
      const size_t idx = static_cast<size_t>(m) * ldy + n;
      if constexpr (F32_OUT) {
        static_cast<float*>(y_out)[idx] = sum + bv;
      } else if constexpr (ACC) {
        bf16* yp = static_cast<bf16*>(y_out);
        yp[idx] = f2bf(sum + bv + bf2f(yp[idx]));
      } else {
        static_cast<bf16*>(y_out)[idx] = f2bf(sum + bv);
      }
    }
  }
}

// ---- SM120 Fused 5-Projection Engram Value + 4-Stream Key BF16 GEMV with Bias (M <= 8: 5 launches -> 1, 0 ULP!) ----
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_engram_kv_gemv_k(const bf16* __restrict__ val_w, const bf16* __restrict__ val_b, bf16* __restrict__ val_out,
                     const bf16* __restrict__ key_w, const bf16* __restrict__ key_b, bf16* __restrict__ keys4_out,
                     int H, int K, int blks_per_proj, const bf16* __restrict__ x, int M) {
  const int p = blockIdx.x / blks_per_proj;  // 0 = value, 1..4 = key[0..3]
  const int lbx = blockIdx.x - p * blks_per_proj;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = lbx * WARPS + warp;
  const int n_chunks = K >> 3;

  const bf16* W = (p == 0) ? val_w : (key_w + static_cast<size_t>(p - 1) * H * K);
  const bf16* B = (p == 0) ? val_b : (key_b + static_cast<size_t>(p - 1) * H);
  bf16* Y = (p == 0) ? val_out : (keys4_out + static_cast<size_t>(p - 1) * M * H);

  const uint4* wr = (n < H) ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  if (n < H && lane < n_chunks) q0 = ld_stream(wr + lane);
  pdl::wait();
  if (n >= H) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
    float wf[8];
    bf16x8_to_f(q, wf);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K) + c);
      float xf[8];
      bf16x8_to_f(xr, xf);
      acc[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], acc[m]))))))));
    }
  }
  pdl::trigger();

  const float bv = (B != nullptr && lane == 0) ? bf2f(__ldg(B + n)) : 0.0f;
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) Y[static_cast<size_t>(m) * H + n] = f2bf(sum + bv);
  }
}

// ---- SM120 Streaming BF16 GEMV reading FP32 input (rounds to BF16 in-register, accumulates into y) ----
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_bf16_gemv_f32in_acc_k(const bf16* __restrict__ W, int N, int K,
                          const float* __restrict__ x_f32, int M, bf16* __restrict__ y_out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + warp;
  const int n_chunks = K >> 3;
  const uint4* wr = (n < N) ? reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K) : nullptr;
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  if (n < N && lane < n_chunks) q0 = ld_stream(wr + lane);
  pdl::wait();
  if (n >= N) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : ld_stream(wr + c);
    float wf[8];
    bf16x8_to_f(q, wf);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      const float4* xp = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K + c * 8);
      const float4 f0 = __ldg(xp);
      const float4 f1 = __ldg(xp + 1);
      // Round inputs to BF16 in-register to preserve exact parity with unfused f32_to_bf16 + gemv_acc.
      const float x0 = bf2f(f2bf(f0.x)), x1 = bf2f(f2bf(f0.y)), x2 = bf2f(f2bf(f0.z)), x3 = bf2f(f2bf(f0.w));
      const float x4 = bf2f(f2bf(f1.x)), x5 = bf2f(f2bf(f1.y)), x6 = bf2f(f2bf(f1.z)), x7 = bf2f(f2bf(f1.w));
      acc[m] = fmaf(wf[0], x0, fmaf(wf[1], x1, fmaf(wf[2], x2, fmaf(wf[3], x3,
               fmaf(wf[4], x4, fmaf(wf[5], x5, fmaf(wf[6], x6, fmaf(wf[7], x7, acc[m]))))))));
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) {
      const size_t idx = static_cast<size_t>(m) * N + n;
      y_out[idx] = f2bf(sum + bf2f(y_out[idx]));
    }
  }
}

// ---- SM120 Fused BF16 Gate + Up + Plain SiLU-Mul GEMV (M <= 8, 2 or 4 warps/block) ----
// Reads input activation x[m] ONCE while streaming W_gate[n] and W_up[n], avoiding intermediate buffers & silu launch.
template <int MM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
hy4_bf16_gu_silu_gemv_k(const bf16* __restrict__ Wg, const bf16* __restrict__ Wu, int N, int K,
                        const bf16* __restrict__ x, int M, bf16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * WARPS + warp;
  const int n_chunks = K >> 3;
  const uint4* wgr = (n < N) ? reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(n) * K) : nullptr;
  const uint4* wur = (n < N) ? reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(n) * K) : nullptr;
  uint4 qg0 = make_uint4(0u, 0u, 0u, 0u), qu0 = make_uint4(0u, 0u, 0u, 0u);
  if (n < N && lane < n_chunks) {
    qg0 = ld_stream(wgr + lane);
    qu0 = ld_stream(wur + lane);
  }
  pdl::wait();
  if (n >= N) return;

  float ag[MM], au[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    ag[m] = 0.0f;
    au[m] = 0.0f;
  }

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qg = (c == lane) ? qg0 : ld_stream(wgr + c);
    const uint4 qu = (c == lane) ? qu0 : ld_stream(wur + c);
    float wg[8], wu[8];
    bf16x8_to_f(qg, wg);
    bf16x8_to_f(qu, wu);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) {
        if (m >= M) break;
      }
      const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K) + c);
      float xf[8];
      bf16x8_to_f(xr, xf);
      ag[m] = fmaf(wg[0], xf[0], fmaf(wg[1], xf[1], fmaf(wg[2], xf[2], fmaf(wg[3], xf[3],
              fmaf(wg[4], xf[4], fmaf(wg[5], xf[5], fmaf(wg[6], xf[6], fmaf(wg[7], xf[7], ag[m]))))))));
      au[m] = fmaf(wu[0], xf[0], fmaf(wu[1], xf[1], fmaf(wu[2], xf[2], fmaf(wu[3], xf[3],
              fmaf(wu[4], xf[4], fmaf(wu[5], xf[5], fmaf(wu[6], xf[6], fmaf(wu[7], xf[7], au[m]))))))));
    }
  }
  pdl::trigger();

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) {
      if (m >= M) break;
    }
    const float g = warp_sum(ag[m]);
    const float u = warp_sum(au[m]);
    if (lane == 0) {
      const float sg = g / (1.0f + expf(-g));
      out[static_cast<size_t>(m) * N + n] = f2bf(sg * u);
    }
  }
}

// ---- Vectorized PTX FP8 E4M3 block-128 -> BF16 dequantization ----
// Fast path (K % 16 == 0, 16B aligned): 16 FP8 -> 16 floats * block scale -> 2 x uint4 BF16 stores.
__global__ void __launch_bounds__(256)
hy4_fp8_dequant_vec16_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                        int N, int K, bf16* __restrict__ out) {
  const uint32_t cpr = static_cast<uint32_t>(K >> 4);
  const size_t kb_n = static_cast<size_t>((K + 127) / 128);
  const size_t total = static_cast<size_t>(N) * static_cast<size_t>(cpr);
  const uint4* w4 = reinterpret_cast<const uint4*>(W);
  uint4* o4 = reinterpret_cast<uint4*>(out);

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    size_t n, c;
    if (total <= 0xFFFFFFFFull) {
      const uint32_t iu = static_cast<uint32_t>(i);
      const uint32_t nu = iu / cpr;
      n = static_cast<size_t>(nu);
      c = static_cast<size_t>(iu - nu * cpr);
    } else {
      n = i / static_cast<size_t>(cpr);
      c = i - n * static_cast<size_t>(cpr);
    }
    const uint4 q = ld_stream(w4 + i);
    const float s = __ldg(S + (n >> 7) * kb_n + (c >> 3));

    float f[16];
    e4m3x16(q, f);

    o4[2 * i] = pack_bf16x8_scaled(f, s);
    o4[2 * i + 1] = pack_bf16x8_scaled(f + 8, s);
  }
}

// Scalar fallback when K % 16 != 0 or buffers are not 16B aligned.
__global__ void hy4_fp8_dequant_scalar_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                                         int N, int K, bf16* __restrict__ out) {
  const size_t kb_n = static_cast<size_t>((K + 127) / 128);
  const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t n = i / static_cast<size_t>(K);
    const size_t k = i - n * static_cast<size_t>(K);
    const float s = __ldg(S + (n >> 7) * kb_n + (k >> 7));
    __nv_fp8_e4m3 t;
    t.__x = W[i];
    out[i] = f2bf(static_cast<float>(t) * s);
  }
}

__device__ __forceinline__ float block_sum(float v, float* smem_red) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  if (lane == 0) smem_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < nwarps) ? smem_red[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) smem_red[0] = s;
  }
  __syncthreads();
  const float out = smem_red[0];
  __syncthreads();
  return out;
}

inline int grid_1d(size_t n, int threads = 256, int max_blocks = 65535) {
  if (n == 0) return 0;
  return static_cast<int>(std::min<size_t>((n + threads - 1) / threads, static_cast<size_t>(max_blocks)));
}

// ---- RMSNorm (supports in-place x == y; vectorized uint2 fast path when D % 4 == 0) ----
__global__ void rmsnorm_bf16_vec4_k(const bf16* x, const bf16* __restrict__ w, bf16* y,
                                    int D, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const uint2* xr = reinterpret_cast<const uint2*>(x + row * D);
  const uint2* wr = reinterpret_cast<const uint2*>(w);
  uint2* yr = reinterpret_cast<uint2*>(y + row * D);
  const int D4 = D >> 2;
  __shared__ float red[32];
  float sq = 0.0f;
  for (int c = threadIdx.x; c < D4; c += blockDim.x) {
    float xf[4];
    bf16x4_to_f(xr[c], xf);
    sq = fmaf(xf[0], xf[0], fmaf(xf[1], xf[1], fmaf(xf[2], xf[2], fmaf(xf[3], xf[3], sq))));
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);
  for (int c = threadIdx.x; c < D4; c += blockDim.x) {
    float xf[4], wf[4];
    bf16x4_to_f(xr[c], xf);
    bf16x4_to_f(__ldg(wr + c), wf);
    yr[c] = make_uint2(pack_bf16x2_u32(xf[0] * inv * wf[0], xf[1] * inv * wf[1]),
                       pack_bf16x2_u32(xf[2] * inv * wf[2], xf[3] * inv * wf[3]));
  }
}

__global__ void rmsnorm_bf16_k(const bf16* x, const bf16* __restrict__ w, bf16* y,
                               int D, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const bf16* xr = x + row * D;
  bf16* yr = y + row * D;
  __shared__ float red[32];
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = bf2f(xr[d]);
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    yr[d] = f2bf(bf2f(xr[d]) * inv * bf2f(w[d]));
  }
}

__global__ void rmsnorm_f32_k(const float* x, const float* __restrict__ w, float* y,
                              int D, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const float* xr = x + row * D;
  float* yr = y + row * D;
  __shared__ float red[32];
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = xr[d];
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    yr[d] = xr[d] * inv * w[d];
  }
}

// ---- iHC (Identity Hyper-Connections, strictly FP32) ----
__global__ void ihc_expand_vec8_k(const uint4* __restrict__ emb, uint4* __restrict__ streams, int M, int H8) {
  const size_t total = static_cast<size_t>(M) * H8;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H8);
    const size_t c = i - m * static_cast<size_t>(H8);
    const uint4 v = __ldg(emb + i);
    uint4* base = streams + m * 4 * static_cast<size_t>(H8) + c;
    base[0] = v;
    base[H8] = v;
    base[2 * static_cast<size_t>(H8)] = v;
    base[3 * static_cast<size_t>(H8)] = v;
  }
}

__global__ void ihc_expand_k(const bf16* __restrict__ emb, bf16* __restrict__ streams, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H);
    const size_t d = i % static_cast<size_t>(H);
    const bf16 v = emb[i];
    bf16* base = streams + m * 4 * static_cast<size_t>(H) + d;
    base[0] = v;
    base[H] = v;
    base[2 * static_cast<size_t>(H)] = v;
    base[3 * static_cast<size_t>(H)] = v;
  }
}

// Fused FP32 iHC pre-combine: reads streams[m] BF16 ONCE, computes RMS + 8 dot products against hc.fn
// directly in FP32, writes post_f32 and combined out_bf16 (eliminates bf16_to_f32 + cuBLAS FP32 GEMM!).
// PRE = iterations whose loads are issued together before any of their arithmetic. One block serves a row, so a decode
// step (one row) ran 12 + 3 load round trips one after another on a single SM: 17.2 us per call, 84 calls per token
// (1.44 ms of a 13.0 ms step, profiled 2026-12-03). The arithmetic and its order are those of PRE = 1: same bytes.
template <int PRE>
__global__ void __launch_bounds__(256)
ihc_pre_fused_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
                const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                int H, float rms_eps, float hc_eps, float magnitude,
                float* __restrict__ post_f32, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat_dim = 4 * H;
  const int flat4 = flat_dim >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * flat_dim);
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float sq = 0.0f;
  float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c0 = tid; c0 < flat4; c0 += 256 * PRE) {
    uint2 raw[PRE];
    float4 w[PRE][8];
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      const int c = c0 + 256 * j;
      if (c < flat4) {
        raw[j] = __ldg(sr2 + c);
#pragma unroll
        for (int o = 0; o < 8; ++o) w[j][o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      if (c0 + 256 * j >= flat4) continue;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
      const float2 a = __bfloat1622float2(b2[0]);
      const float2 b = __bfloat1622float2(b2[1]);
      sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
      for (int o = 0; o < 8; ++o) {
        dot[o] = fmaf(a.x, w[j][o].x, fmaf(a.y, w[j][o].y, fmaf(b.x, w[j][o].z, fmaf(b.y, w[j][o].w, dot[o]))));
      }
    }
  }

  __shared__ float s_red[9][8];
  __shared__ float s_pre[4];
  sq = warp_sum(sq);
  if (lane == 0) s_red[8][warp] = sq;
#pragma unroll
  for (int o = 0; o < 8; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 9) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    s_red[tid][0] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_red[8][0] / static_cast<float>(flat_dim) + rms_eps);
    const float sc0 = scale_f32[0];
    const float sc1 = scale_f32[1];
    const float pre_logit = s_red[tid][0] * inv_rms * sc0 + base_f32[tid];
    const float post_logit = s_red[4 + tid][0] * inv_rms * sc1 + base_f32[4 + tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    post_f32[m * 4 + tid] = magnitude / (1.0f + expf(-post_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * H);
  for (int c0 = tid; c0 < H4; c0 += 256 * PRE) {
    uint2 r[PRE][4];
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      const int c = c0 + 256 * j;
      if (c < H4) {
        r[j][0] = __ldg(sr2 + c);
        r[j][1] = __ldg(sr2 + H4 + c);
        r[j][2] = __ldg(sr2 + 2 * H4 + c);
        r[j][3] = __ldg(sr2 + 3 * H4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      const int c = c0 + 256 * j;
      if (c >= H4) continue;
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r[j][0]);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r[j][1]);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r[j][2]);
      const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r[j][3]);
      const float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
      const float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
      const float2 f20 = __bfloat1622float2(b2[0]), f21 = __bfloat1622float2(b2[1]);
      const float2 f30 = __bfloat1622float2(b3[0]), f31 = __bfloat1622float2(b3[1]);
      __nv_bfloat162 o[2];
      o[0] = __floats2bfloat162_rn(
          fmaf(p3, f30.x, fmaf(p2, f20.x, fmaf(p1, f10.x, p0 * f00.x))),
          fmaf(p3, f30.y, fmaf(p2, f20.y, fmaf(p1, f10.y, p0 * f00.y))));
      o[1] = __floats2bfloat162_rn(
          fmaf(p3, f31.x, fmaf(p2, f21.x, fmaf(p1, f11.x, p0 * f01.x))),
          fmaf(p3, f31.y, fmaf(p2, f21.y, fmaf(p1, f11.y, p0 * f01.y))));
      dst2[c] = *reinterpret_cast<const uint2*>(o);
    }
  }
}

__global__ void __launch_bounds__(256)
ihc_head_fused_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
                 const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                 int H, float rms_eps, float hc_eps, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat_dim = 4 * H;
  const int flat4 = flat_dim >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * flat_dim);
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float sq = 0.0f;
  float dot[4] = {0.f, 0.f, 0.f, 0.f};

  for (int c0 = tid; c0 < flat4; c0 += 256 * 4) {
    uint2 raw[4];
    float4 w[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + 256 * j;
      if (c < flat4) {
        raw[j] = __ldg(sr2 + c);
#pragma unroll
        for (int o = 0; o < 4; ++o) w[j][o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + 256 * j >= flat4) continue;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
      const float2 a = __bfloat1622float2(b2[0]);
      const float2 b = __bfloat1622float2(b2[1]);
      sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
      for (int o = 0; o < 4; ++o) {
        dot[o] = fmaf(a.x, w[j][o].x, fmaf(a.y, w[j][o].y, fmaf(b.x, w[j][o].z, fmaf(b.y, w[j][o].w, dot[o]))));
      }
    }
  }

  __shared__ float s_red[5][8];
  __shared__ float s_pre[4];
  sq = warp_sum(sq);
  if (lane == 0) s_red[4][warp] = sq;
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 5) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    s_red[tid][0] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_red[4][0] / static_cast<float>(flat_dim) + rms_eps);
    const float logit = s_red[tid][0] * inv_rms * scale_f32[0] + base_f32[tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * H);
  for (int c = tid; c < H4; c += 256) {
    const uint2 r0 = __ldg(sr2 + c);
    const uint2 r1 = __ldg(sr2 + H4 + c);
    const uint2 r2 = __ldg(sr2 + 2 * H4 + c);
    const uint2 r3 = __ldg(sr2 + 3 * H4 + c);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
    const float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
    const float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
    const float2 f20 = __bfloat1622float2(b2[0]), f21 = __bfloat1622float2(b2[1]);
    const float2 f30 = __bfloat1622float2(b3[0]), f31 = __bfloat1622float2(b3[1]);
    __nv_bfloat162 o[2];
    o[0] = __floats2bfloat162_rn(
        fmaf(p3, f30.x, fmaf(p2, f20.x, fmaf(p1, f10.x, p0 * f00.x))),
        fmaf(p3, f30.y, fmaf(p2, f20.y, fmaf(p1, f10.y, p0 * f00.y))));
    o[1] = __floats2bfloat162_rn(
        fmaf(p3, f31.x, fmaf(p2, f21.x, fmaf(p1, f11.x, p0 * f01.x))),
        fmaf(p3, f31.y, fmaf(p2, f21.y, fmaf(p1, f11.y, p0 * f01.y))));
    dst2[c] = *reinterpret_cast<const uint2*>(o);
  }
}

// ---- Multi-block deterministic K-split iHC pre + fused RMSNorm (M <= 16, 24 SMs/token instead of 1!) ----
constexpr int kIhcPreSplits = 24;

__global__ void __launch_bounds__(128)
ihc_pre_part_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
               int H, float* __restrict__ partials) {
  const int split = blockIdx.x;
  const size_t m = static_cast<size_t>(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat4 = H;  // (4 * H) / 4 == H
  const int slice = (flat4 + kIhcPreSplits - 1) / kIhcPreSplits;
  const int lo = split * slice;
  const int hi = min(flat4, lo + slice);

  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * static_cast<size_t>(4 * H));
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float4 w_pre[8];
  if (lo + tid < hi) {
    const int c0 = lo + tid;
#pragma unroll
    for (int o = 0; o < 8; ++o) w_pre[o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c0);
  }
  pdl::wait();

  float sq = 0.0f;
  float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c = lo + tid; c < hi; c += 128) {
    const uint2 raw = __ldg(sr2 + c);
    float4 w[8];
    if (c == lo + tid) {
#pragma unroll
      for (int o = 0; o < 8; ++o) w[o] = w_pre[o];
    } else {
#pragma unroll
      for (int o = 0; o < 8; ++o) w[o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
    }
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a = __bfloat1622float2(b2[0]);
    const float2 b = __bfloat1622float2(b2[1]);
    sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
    for (int o = 0; o < 8; ++o) {
      dot[o] = fmaf(a.x, w[o].x, fmaf(a.y, w[o].y, fmaf(b.x, w[o].z, fmaf(b.y, w[o].w, dot[o]))));
    }
  }
  pdl::trigger();

  __shared__ float s_red[9][4];
  sq = warp_sum(sq);
  if (lane == 0) s_red[8][warp] = sq;
#pragma unroll
  for (int o = 0; o < 8; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 9) {
    float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    partials[(m * kIhcPreSplits + split) * 9 + tid] = tot;
  }
}

__global__ void __launch_bounds__(256)
ihc_pre_combine_rmsnorm_k(const bf16* __restrict__ streams, const float* __restrict__ partials,
                          const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                          const bf16* __restrict__ norm_w, int H, float rms_eps, float hc_eps, float magnitude,
                          float* __restrict__ post_f32, bf16* __restrict__ out_bf16) {
  pdl::wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  __shared__ float s_tot[9];
  __shared__ float s_pre[4];
  __shared__ float s_red[32];

  if (tid < 9) {
    float tot = 0.0f;
    const float* pbase = partials + m * kIhcPreSplits * 9 + tid;
#pragma unroll
    for (int s = 0; s < kIhcPreSplits; ++s) tot += pbase[s * 9];
    s_tot[tid] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_tot[8] / static_cast<float>(4 * H) + rms_eps);
    const float pre_logit = s_tot[tid] * inv_rms * scale_f32[0] + base_f32[tid];
    const float post_logit = s_tot[4 + tid] * inv_rms * scale_f32[1] + base_f32[4 + tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    post_f32[m * 4 + tid] = magnitude / (1.0f + expf(-post_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * static_cast<size_t>(4 * H));
  const uint2* wr2 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * static_cast<size_t>(H));

  uint2 comb[4];
  float sq_c = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float f0[4], f1[4], f2[4], f3[4];
      bf16x4_to_f(__ldg(sr2 + c), f0);
      bf16x4_to_f(__ldg(sr2 + H4 + c), f1);
      bf16x4_to_f(__ldg(sr2 + 2 * H4 + c), f2);
      bf16x4_to_f(__ldg(sr2 + 3 * H4 + c), f3);
      const uint2 packed = make_uint2(
          pack_bf16x2_u32(fmaf(p3, f3[0], fmaf(p2, f2[0], fmaf(p1, f1[0], p0 * f0[0]))),
                          fmaf(p3, f3[1], fmaf(p2, f2[1], fmaf(p1, f1[1], p0 * f0[1])))),
          pack_bf16x2_u32(fmaf(p3, f3[2], fmaf(p2, f2[2], fmaf(p1, f1[2], p0 * f0[2]))),
                          fmaf(p3, f3[3], fmaf(p2, f2[3], fmaf(p1, f1[3], p0 * f0[3])))));
      comb[it] = packed;
      float cf[4];
      bf16x4_to_f(packed, cf);
      sq_c = fmaf(cf[0], cf[0], fmaf(cf[1], cf[1], fmaf(cf[2], cf[2], fmaf(cf[3], cf[3], sq_c))));
    }
  }

  const float tot_sq = block_sum(sq_c, s_red);
  const float inv_n = rsqrtf(tot_sq / static_cast<float>(H) + rms_eps);
  pdl::trigger();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float cf[4], wf[4];
      bf16x4_to_f(comb[it], cf);
      bf16x4_to_f(__ldg(wr2 + c), wf);
      dst2[c] = make_uint2(pack_bf16x2_u32(cf[0] * inv_n * wf[0], cf[1] * inv_n * wf[1]),
                           pack_bf16x2_u32(cf[2] * inv_n * wf[2], cf[3] * inv_n * wf[3]));
    }
  }
}

// Single-pass fused iHC pre + RMSNorm for large M (prefill, where M already saturates 188 SMs).
__global__ void __launch_bounds__(256)
ihc_pre_fused_rmsnorm_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
                        const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                        const bf16* __restrict__ norm_w, int H, float rms_eps, float hc_eps, float magnitude,
                        float* __restrict__ post_f32, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat_dim = 4 * H;
  const int flat4 = flat_dim >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * flat_dim);
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float sq = 0.0f;
  float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c0 = tid; c0 < flat4; c0 += 256 * 4) {
    uint2 raw[4];
    float4 w[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + 256 * j;
      if (c < flat4) {
        raw[j] = __ldg(sr2 + c);
#pragma unroll
        for (int o = 0; o < 8; ++o) w[j][o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + 256 * j >= flat4) continue;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
      const float2 a = __bfloat1622float2(b2[0]);
      const float2 b = __bfloat1622float2(b2[1]);
      sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
      for (int o = 0; o < 8; ++o) {
        dot[o] = fmaf(a.x, w[j][o].x, fmaf(a.y, w[j][o].y, fmaf(b.x, w[j][o].z, fmaf(b.y, w[j][o].w, dot[o]))));
      }
    }
  }

  __shared__ float s_red[9][8];
  __shared__ float s_pre[4];
  __shared__ float s_nred[32];
  sq = warp_sum(sq);
  if (lane == 0) s_red[8][warp] = sq;
#pragma unroll
  for (int o = 0; o < 8; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 9) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    s_red[tid][0] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_red[8][0] / static_cast<float>(flat_dim) + rms_eps);
    const float pre_logit = s_red[tid][0] * inv_rms * scale_f32[0] + base_f32[tid];
    const float post_logit = s_red[4 + tid][0] * inv_rms * scale_f32[1] + base_f32[4 + tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    post_f32[m * 4 + tid] = magnitude / (1.0f + expf(-post_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  const uint2* wr2 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * static_cast<size_t>(H));

  uint2 comb[4];
  float sq_c = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float f0[4], f1[4], f2[4], f3[4];
      bf16x4_to_f(__ldg(sr2 + c), f0);
      bf16x4_to_f(__ldg(sr2 + H4 + c), f1);
      bf16x4_to_f(__ldg(sr2 + 2 * H4 + c), f2);
      bf16x4_to_f(__ldg(sr2 + 3 * H4 + c), f3);
      const uint2 packed = make_uint2(
          pack_bf16x2_u32(fmaf(p3, f3[0], fmaf(p2, f2[0], fmaf(p1, f1[0], p0 * f0[0]))),
                          fmaf(p3, f3[1], fmaf(p2, f2[1], fmaf(p1, f1[1], p0 * f0[1])))),
          pack_bf16x2_u32(fmaf(p3, f3[2], fmaf(p2, f2[2], fmaf(p1, f1[2], p0 * f0[2]))),
                          fmaf(p3, f3[3], fmaf(p2, f2[3], fmaf(p1, f1[3], p0 * f0[3])))));
      comb[it] = packed;
      float cf[4];
      bf16x4_to_f(packed, cf);
      sq_c = fmaf(cf[0], cf[0], fmaf(cf[1], cf[1], fmaf(cf[2], cf[2], fmaf(cf[3], cf[3], sq_c))));
    }
  }

  const float tot_sq = block_sum(sq_c, s_nred);
  const float inv_n = rsqrtf(tot_sq / static_cast<float>(H) + rms_eps);

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float cf[4], wf[4];
      bf16x4_to_f(comb[it], cf);
      bf16x4_to_f(__ldg(wr2 + c), wf);
      dst2[c] = make_uint2(pack_bf16x2_u32(cf[0] * inv_n * wf[0], cf[1] * inv_n * wf[1]),
                           pack_bf16x2_u32(cf[2] * inv_n * wf[2], cf[3] * inv_n * wf[3]));
    }
  }
}

// ---- Fused RMSNorm(sub_out, norm_w) + iHC post-add into streams[M, 4, H] (H <= 4096) ----
__global__ void __launch_bounds__(256)
rmsnorm_ihc_post_add_k(bf16* __restrict__ streams, const float* __restrict__ post_f32,
                       const bf16* __restrict__ sub_out, const bf16* __restrict__ norm_w,
                       int H, float rms_eps) {
  pdl::wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int H4 = H >> 2;
  const uint2* sub2 = reinterpret_cast<const uint2*>(sub_out + m * static_cast<size_t>(H));
  const uint2* w2 = reinterpret_cast<const uint2*>(norm_w);
  uint2* st2 = reinterpret_cast<uint2*>(streams + m * static_cast<size_t>(4 * H));
  __shared__ float s_red[32];

  uint2 sv[4];
  float sq = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      sv[it] = __ldg(sub2 + c);
      float sf[4];
      bf16x4_to_f(sv[it], sf);
      sq = fmaf(sf[0], sf[0], fmaf(sf[1], sf[1], fmaf(sf[2], sf[2], fmaf(sf[3], sf[3], sq))));
    }
  }
  const float tot = block_sum(sq, s_red);
  const float inv = rsqrtf(tot / static_cast<float>(H) + rms_eps);
  const float4 p = __ldg(reinterpret_cast<const float4*>(post_f32) + m);
  const float ps[4] = {p.x, p.y, p.z, p.w};

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float sf[4], wf[4];
      bf16x4_to_f(sv[it], sf);
      bf16x4_to_f(__ldg(w2 + c), wf);
      // Match unfused rmsnorm BF16 output rounding before post-add.
      const uint2 n_bf = make_uint2(pack_bf16x2_u32(sf[0] * inv * wf[0], sf[1] * inv * wf[1]),
                                    pack_bf16x2_u32(sf[2] * inv * wf[2], sf[3] * inv * wf[3]));
      float nf[4];
      bf16x4_to_f(n_bf, nf);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const size_t off = static_cast<size_t>(s) * H4 + c;
        float bf[4];
        bf16x4_to_f(st2[off], bf);
        const float pv = ps[s];
        st2[off] = make_uint2(pack_bf16x2_u32(fmaf(pv, nf[0], bf[0]), fmaf(pv, nf[1], bf[1])),
                              pack_bf16x2_u32(fmaf(pv, nf[2], bf[2]), fmaf(pv, nf[3], bf[3])));
      }
    }
  }
  pdl::trigger();
}

// ---- Fused hc_head + final model.norm RMSNorm (H <= 4096) ----
__global__ void __launch_bounds__(256)
ihc_head_fused_rmsnorm_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
                         const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                         const bf16* __restrict__ norm_w, int H, float rms_eps, float hc_eps,
                         bf16* __restrict__ out_bf16) {
  pdl::wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat_dim = 4 * H;
  const int flat4 = flat_dim >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * flat_dim);
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float sq = 0.0f;
  float dot[4] = {0.f, 0.f, 0.f, 0.f};

  for (int c0 = tid; c0 < flat4; c0 += 256 * 4) {
    uint2 raw[4];
    float4 w[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = c0 + 256 * j;
      if (c < flat4) {
        raw[j] = __ldg(sr2 + c);
#pragma unroll
        for (int o = 0; o < 4; ++o) w[j][o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (c0 + 256 * j >= flat4) continue;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
      const float2 a = __bfloat1622float2(b2[0]);
      const float2 b = __bfloat1622float2(b2[1]);
      sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
      for (int o = 0; o < 4; ++o) {
        dot[o] = fmaf(a.x, w[j][o].x, fmaf(a.y, w[j][o].y, fmaf(b.x, w[j][o].z, fmaf(b.y, w[j][o].w, dot[o]))));
      }
    }
  }

  __shared__ float s_red[5][8];
  __shared__ float s_pre[4];
  __shared__ float s_nred[32];
  sq = warp_sum(sq);
  if (lane == 0) s_red[4][warp] = sq;
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 5) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    s_red[tid][0] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_red[4][0] / static_cast<float>(flat_dim) + rms_eps);
    const float logit = s_red[tid][0] * inv_rms * scale_f32[0] + base_f32[tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  const uint2* wr2 = reinterpret_cast<const uint2*>(norm_w);
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * static_cast<size_t>(H));

  uint2 comb[4];
  float sq_c = 0.0f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float f0[4], f1[4], f2[4], f3[4];
      bf16x4_to_f(__ldg(sr2 + c), f0);
      bf16x4_to_f(__ldg(sr2 + H4 + c), f1);
      bf16x4_to_f(__ldg(sr2 + 2 * H4 + c), f2);
      bf16x4_to_f(__ldg(sr2 + 3 * H4 + c), f3);
      const uint2 packed = make_uint2(
          pack_bf16x2_u32(fmaf(p3, f3[0], fmaf(p2, f2[0], fmaf(p1, f1[0], p0 * f0[0]))),
                          fmaf(p3, f3[1], fmaf(p2, f2[1], fmaf(p1, f1[1], p0 * f0[1])))),
          pack_bf16x2_u32(fmaf(p3, f3[2], fmaf(p2, f2[2], fmaf(p1, f1[2], p0 * f0[2]))),
                          fmaf(p3, f3[3], fmaf(p2, f2[3], fmaf(p1, f1[3], p0 * f0[3])))));
      comb[it] = packed;
      float cf[4];
      bf16x4_to_f(packed, cf);
      sq_c = fmaf(cf[0], cf[0], fmaf(cf[1], cf[1], fmaf(cf[2], cf[2], fmaf(cf[3], cf[3], sq_c))));
    }
  }
  const float tot_sq = block_sum(sq_c, s_nred);
  const float inv_n = rsqrtf(tot_sq / static_cast<float>(H) + rms_eps);
  pdl::trigger();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int c = tid + it * 256;
    if (c < H4) {
      float cf[4], wf[4];
      bf16x4_to_f(comb[it], cf);
      bf16x4_to_f(__ldg(wr2 + c), wf);
      dst2[c] = make_uint2(pack_bf16x2_u32(cf[0] * inv_n * wf[0], cf[1] * inv_n * wf[1]),
                           pack_bf16x2_u32(cf[2] * inv_n * wf[2], cf[3] * inv_n * wf[3]));
    }
  }
}

// Direct BF16-input x FP32-weight GEMV for LatentMoE router (M <= 32 single launch), 2 warps/block (256 blocks across 188 SMs).
template <int MM, int WARPS = 2>
__global__ void __launch_bounds__(WARPS * 32)
hy4_router_gemv_k(const bf16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                  int M, int E, int H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e = blockIdx.x * WARPS + warp;
  const int H4 = H >> 2;
  const uint4* wr = (e < E) ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(e) * H) : nullptr;
  uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
  if (e < E && lane < H4) w0 = ld_stream(wr + lane);
  pdl::wait();
  if (e >= E) return;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < H4; c += 32) {
    const uint4 wraw = (c == lane) ? w0 : ld_stream(wr + c);
    const float4 wf = *reinterpret_cast<const float4*>(&wraw);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if (m >= M) break;
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * H) + c);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(b2[0]);
      const float2 f1 = __bfloat1622float2(b2[1]);
      acc[m] = fmaf(f0.x, wf.x, fmaf(f0.y, wf.y, fmaf(f1.x, wf.z, fmaf(f1.y, wf.w, acc[m]))));
    }
  }
  pdl::trigger();
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if (m >= M) break;
    const float s = warp_sum(acc[m]);
    if (lane == 0) out[static_cast<size_t>(m) * E + e] = s;
  }
}

__global__ void ihc_pre_combine_k(const bf16* __restrict__ streams, const float* __restrict__ mixes_f32,
                                  const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                                  int H, float rms_eps, float hc_eps, float magnitude,
                                  float* __restrict__ post_f32, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int flat_dim = 4 * H;
  const bf16* sr = streams + m * flat_dim;
  __shared__ float red[32];
  __shared__ float s_pre[4];

  float sq = 0.0f;
  const bool vec4_ok = ((H & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(sr) & 7u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0);
  if (vec4_ok) {
    const uint2* sr2 = reinterpret_cast<const uint2*>(sr);
    const int flat4 = flat_dim >> 2;
    for (int c = threadIdx.x; c < flat4; c += blockDim.x) {
      float f[4];
      bf16x4_to_f(__ldg(sr2 + c), f);
      sq = fmaf(f[0], f[0], fmaf(f[1], f[1], fmaf(f[2], f[2], fmaf(f[3], f[3], sq))));
    }
  } else {
    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
      const float v = bf2f(sr[i]);
      sq = fmaf(v, v, sq);
    }
  }
  const float total = block_sum(sq, red);
  const float inv_rms = rsqrtf(total / static_cast<float>(flat_dim) + rms_eps);

  if (threadIdx.x < 4) {
    const int s = threadIdx.x;
    const float sc0 = scale_f32[0];
    const float sc1 = scale_f32[1];
    const float pre_logit = mixes_f32[m * 8 + s] * inv_rms * sc0 + base_f32[s];
    const float post_logit = mixes_f32[m * 8 + 4 + s] * inv_rms * sc1 + base_f32[4 + s];
    s_pre[s] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    post_f32[m * 4 + s] = magnitude / (1.0f + expf(-post_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  bf16* dst = out_bf16 + m * H;
  if (vec4_ok) {
    const int H4 = H >> 2;
    const uint2* sr2 = reinterpret_cast<const uint2*>(sr);
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    for (int c = threadIdx.x; c < H4; c += blockDim.x) {
      float f0[4], f1[4], f2[4], f3[4];
      bf16x4_to_f(__ldg(sr2 + c), f0);
      bf16x4_to_f(__ldg(sr2 + H4 + c), f1);
      bf16x4_to_f(__ldg(sr2 + 2 * H4 + c), f2);
      bf16x4_to_f(__ldg(sr2 + 3 * H4 + c), f3);
      dst2[c] = make_uint2(
          pack_bf16x2_u32(fmaf(p3, f3[0], fmaf(p2, f2[0], fmaf(p1, f1[0], p0 * f0[0]))),
                          fmaf(p3, f3[1], fmaf(p2, f2[1], fmaf(p1, f1[1], p0 * f0[1])))),
          pack_bf16x2_u32(fmaf(p3, f3[2], fmaf(p2, f2[2], fmaf(p1, f1[2], p0 * f0[2]))),
                          fmaf(p3, f3[3], fmaf(p2, f2[3], fmaf(p1, f1[3], p0 * f0[3])))));
    }
  } else {
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
      float acc = p0 * bf2f(sr[d]);
      acc = fmaf(p1, bf2f(sr[H + d]), acc);
      acc = fmaf(p2, bf2f(sr[2 * H + d]), acc);
      acc = fmaf(p3, bf2f(sr[3 * H + d]), acc);
      dst[d] = f2bf(acc);
    }
  }
}

__global__ void ihc_post_add_vec4_k(bf16* __restrict__ streams, const float* __restrict__ post_f32,
                                    const bf16* __restrict__ sub_out, int M, int H4) {
  const size_t total = static_cast<size_t>(M) * H4;
  const uint2* sub4 = reinterpret_cast<const uint2*>(sub_out);
  uint2* st4 = reinterpret_cast<uint2*>(streams);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H4);
    const size_t c = i - m * static_cast<size_t>(H4);
    float sf[4];
    bf16x4_to_f(__ldg(sub4 + i), sf);
    const float4 p = __ldg(reinterpret_cast<const float4*>(post_f32) + m);
    const float ps[4] = {p.x, p.y, p.z, p.w};
    uint2* base = st4 + m * 4 * static_cast<size_t>(H4) + c;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t off = static_cast<size_t>(s) * H4;
      float bf[4];
      bf16x4_to_f(base[off], bf);
      const float pv = ps[s];
      base[off] = make_uint2(pack_bf16x2_u32(fmaf(pv, sf[0], bf[0]), fmaf(pv, sf[1], bf[1])),
                             pack_bf16x2_u32(fmaf(pv, sf[2], bf[2]), fmaf(pv, sf[3], bf[3])));
    }
  }
}

__global__ void ihc_post_add_k(bf16* __restrict__ streams, const float* __restrict__ post_f32,
                               const bf16* __restrict__ sub_out, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H);
    const size_t d = i % static_cast<size_t>(H);
    const float sub = bf2f(sub_out[i]);
    const float* p = post_f32 + m * 4;
    bf16* base = streams + m * 4 * static_cast<size_t>(H) + d;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t off = static_cast<size_t>(s) * H;
      base[off] = f2bf(fmaf(p[s], sub, bf2f(base[off])));
    }
  }
}

__global__ void ihc_head_combine_k(const bf16* __restrict__ streams, const float* __restrict__ mixes_f32,
                                   const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                                   int H, float rms_eps, float hc_eps, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int flat_dim = 4 * H;
  const bf16* sr = streams + m * flat_dim;
  __shared__ float red[32];
  __shared__ float s_pre[4];

  float sq = 0.0f;
  const bool vec4_ok = ((H & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(sr) & 7u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0);
  if (vec4_ok) {
    const uint2* sr2 = reinterpret_cast<const uint2*>(sr);
    const int flat4 = flat_dim >> 2;
    for (int c = threadIdx.x; c < flat4; c += blockDim.x) {
      float f[4];
      bf16x4_to_f(__ldg(sr2 + c), f);
      sq = fmaf(f[0], f[0], fmaf(f[1], f[1], fmaf(f[2], f[2], fmaf(f[3], f[3], sq))));
    }
  } else {
    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
      const float v = bf2f(sr[i]);
      sq = fmaf(v, v, sq);
    }
  }
  const float total = block_sum(sq, red);
  const float inv_rms = rsqrtf(total / static_cast<float>(flat_dim) + rms_eps);

  if (threadIdx.x < 4) {
    const int s = threadIdx.x;
    const float pre_logit = mixes_f32[m * 4 + s] * inv_rms * scale_f32[0] + base_f32[s];
    s_pre[s] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  bf16* dst = out_bf16 + m * H;
  if (vec4_ok) {
    const int H4 = H >> 2;
    const uint2* sr2 = reinterpret_cast<const uint2*>(sr);
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    for (int c = threadIdx.x; c < H4; c += blockDim.x) {
      float f0[4], f1[4], f2[4], f3[4];
      bf16x4_to_f(__ldg(sr2 + c), f0);
      bf16x4_to_f(__ldg(sr2 + H4 + c), f1);
      bf16x4_to_f(__ldg(sr2 + 2 * H4 + c), f2);
      bf16x4_to_f(__ldg(sr2 + 3 * H4 + c), f3);
      dst2[c] = make_uint2(
          pack_bf16x2_u32(fmaf(p3, f3[0], fmaf(p2, f2[0], fmaf(p1, f1[0], p0 * f0[0]))),
                          fmaf(p3, f3[1], fmaf(p2, f2[1], fmaf(p1, f1[1], p0 * f0[1])))),
          pack_bf16x2_u32(fmaf(p3, f3[2], fmaf(p2, f2[2], fmaf(p1, f1[2], p0 * f0[2]))),
                          fmaf(p3, f3[3], fmaf(p2, f2[3], fmaf(p1, f1[3], p0 * f0[3])))));
    }
  } else {
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
      float acc = p0 * bf2f(sr[d]);
      acc = fmaf(p1, bf2f(sr[H + d]), acc);
      acc = fmaf(p2, bf2f(sr[2 * H + d]), acc);
      acc = fmaf(p3, bf2f(sr[3 * H + d]), acc);
      dst[d] = f2bf(acc);
    }
  }
}

// ---- Engram GPU kernels ----
// 1 block per token row, 16 warps (512 threads): warp h normalizes head h (96 dims = 3 per lane).
__global__ void engram_per_head_norm_k(const bf16* __restrict__ gathered, const bf16* __restrict__ w_16x96,
                                       bf16* __restrict__ out_1536) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int h = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const size_t off = (m * 16 + static_cast<size_t>(h)) * 96 + lane;
  const size_t woff = static_cast<size_t>(h) * 96 + lane;

  const float v0 = bf2f(gathered[off]);
  const float v1 = bf2f(gathered[off + 32]);
  const float v2 = bf2f(gathered[off + 64]);
  const float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
  const float inv = rsqrtf(sq / 96.0f + kEngramEps);

  out_1536[off]      = f2bf(v0 * inv * bf2f(w_16x96[woff]));
  out_1536[off + 32] = f2bf(v1 * inv * bf2f(w_16x96[woff + 32]));
  out_1536[off + 64] = f2bf(v2 * inv * bf2f(w_16x96[woff + 64]));
}

// Fused GPU UVA hash + pinned host RAM table gather + per-head RMSNorm (zero host sync, CUDA-graph safe!).
// Grid: M blocks, 512 threads (16 warps, warp h handles head h: 96 BF16 = 3 elements per lane).
__global__ void __launch_bounds__(512)
engram_uva_gather_norm_k(const bf16* __restrict__ host_table_dev,
                         const int32_t* __restrict__ token_map_d, int vocab,
                         const int64_t* __restrict__ mults_d,
                         const int64_t* __restrict__ primes_d,
                         const int64_t* __restrict__ offsets_d,
                         int pad_id, int img_id, int vid_id,
                         const int32_t* __restrict__ t0_d,
                         const int32_t* __restrict__ t1_d,
                         const int32_t* __restrict__ t2_d,
                         const bf16* __restrict__ w_16x96,
                         bf16* __restrict__ out_1536,
                         uint8_t* __restrict__ mask_out) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int h = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int32_t t0 = t0_d[m];
  const bool valid = (t0 != pad_id) && (t0 != img_id) && (t0 != vid_id);
  if (threadIdx.x == 0) mask_out[m] = valid ? 1 : 0;

  const size_t out_off = (m * 16 + static_cast<size_t>(h)) * 96 + lane;
  if (!valid) {
    out_1536[out_off]      = f2bf(0.0f);
    out_1536[out_off + 32] = f2bf(0.0f);
    out_1536[out_off + 64] = f2bf(0.0f);
    return;
  }

  const int32_t pad_mapped = token_map_d[pad_id];
  auto map_tok = [&](int32_t t) -> int64_t {
    return (t >= 0 && t < vocab) ? static_cast<int64_t>(token_map_d[t]) : static_cast<int64_t>(pad_mapped);
  };
  const int64_t m0 = map_tok(t0) * mults_d[0];
  const int64_t m1 = map_tok(t1_d[m]) * mults_d[1];
  const int64_t m2 = map_tok(t2_d[m]) * mults_d[2];
  const int64_t mix = (h < 8) ? (m0 ^ m1) : (m0 ^ m1 ^ m2);
  const int64_t row_idx = offsets_d[h] + (mix % primes_d[h]);

  // Direct UVA PCIe read from pinned host Engram table (192 bytes per warp = 1.5 cache lines)
  const bf16* src = host_table_dev + static_cast<size_t>(row_idx) * 96 + lane;
  const float v0 = bf2f(src[0]);
  const float v1 = bf2f(src[32]);
  const float v2 = bf2f(src[64]);
  const float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
  const float inv = rsqrtf(sq / 96.0f + kEngramEps);

  const size_t woff = static_cast<size_t>(h) * 96 + lane;
  out_1536[out_off]      = f2bf(v0 * inv * bf2f(__ldg(w_16x96 + woff)));
  out_1536[out_off + 32] = f2bf(v1 * inv * bf2f(__ldg(w_16x96 + woff + 32)));
  out_1536[out_off + 64] = f2bf(v2 * inv * bf2f(__ldg(w_16x96 + woff + 64)));
}

__global__ void add_bias_inplace_k(bf16* __restrict__ x, const bf16* __restrict__ bias, size_t total, int N) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    x[i] = f2bf(bf2f(x[i]) + bf2f(bias[i % static_cast<size_t>(N)]));
  }
}

// Grid: (M, 4), 256 threads per block. Computes Engram gate + main signal on the fly with zero temp VRAM.
__global__ void __launch_bounds__(256)
engram_gate_add_k(bf16* __restrict__ streams, const bf16* __restrict__ keys_4,
                  const bf16* __restrict__ val, const bf16* __restrict__ norm_key,
                  const bf16* __restrict__ norm_query, const bf16* __restrict__ pre_gamma,
                  const bf16* __restrict__ hc_scales, const uint8_t* __restrict__ engram_mask_d,
                  int M, int H) {
  pdl::wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t c = static_cast<size_t>(blockIdx.y);
  if (engram_mask_d != nullptr && engram_mask_d[m] == 0) return;

  bf16* q_row = streams + (m * 4 + c) * H;
  const bf16* k_row = keys_4 + (c * static_cast<size_t>(M) + m) * H;
  const bf16* v_row = val + m * H;
  const bf16* nk_row = norm_key + c * H;
  const bf16* nq_row = norm_query + c * H;
  const bf16* sc_row = hc_scales + c * H;

  __shared__ float red_k[32];
  __shared__ float red_q[32];
  __shared__ float red_v[32];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;

  // Register-cached fast path for H <= 3072 (12 elements/thread = 36 registers): reads k_row, q_row, v_row ONCE!
  if (H <= 3072) {
    float kr[12], qr[12], vr[12];
    float k_sq = 0.0f, q_sq = 0.0f, v_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      const int d = threadIdx.x + it * 256;
      if (d < H) {
        const float kv = bf2f(__ldg(k_row + d));
        const float qv = bf2f(q_row[d]);
        const float vv = bf2f(__ldg(v_row + d));
        kr[it] = kv;
        qr[it] = qv;
        vr[it] = vv;
        k_sq = fmaf(kv, kv, k_sq);
        q_sq = fmaf(qv, qv, q_sq);
        v_sq = fmaf(vv, vv, v_sq);
      }
    }
    k_sq = warp_sum(k_sq);
    q_sq = warp_sum(q_sq);
    v_sq = warp_sum(v_sq);
    if (lane == 0) {
      red_k[warp] = k_sq;
      red_q[warp] = q_sq;
      red_v[warp] = v_sq;
    }
    __syncthreads();
    if (warp == 0) {
      float sk = (lane < nwarps) ? red_k[lane] : 0.0f;
      float sq = (lane < nwarps) ? red_q[lane] : 0.0f;
      float sv = (lane < nwarps) ? red_v[lane] : 0.0f;
      sk = warp_sum(sk);
      sq = warp_sum(sq);
      sv = warp_sum(sv);
      if (lane == 0) {
        red_k[0] = rsqrtf(sk / static_cast<float>(H) + kEngramEps);
        red_q[0] = rsqrtf(sq / static_cast<float>(H) + kEngramEps);
        red_v[0] = rsqrtf(sv / static_cast<float>(H) + kEngramEps);
      }
    }
    __syncthreads();
    const float k_inv = red_k[0];
    const float q_inv = red_q[0];
    const float v_inv = red_v[0];
    __syncthreads();

    float dot = 0.0f;
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      const int d = threadIdx.x + it * 256;
      if (d < H) {
        const float kn = kr[it] * k_inv * bf2f(__ldg(nk_row + d));
        const float qn = qr[it] * q_inv * bf2f(__ldg(nq_row + d));
        dot = fmaf(kn, qn, dot);
      }
    }
    dot = block_sum(dot, red_k);
    const float scaled = dot * rsqrtf(static_cast<float>(H));
    const float sign = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
    const float signed_sqrt = sign * sqrtf(fmaxf(fabsf(scaled), 1e-6f));
    const float gate = 1.0f / (1.0f + expf(-signed_sqrt));
    pdl::trigger();

#pragma unroll
    for (int it = 0; it < 12; ++it) {
      const int d = threadIdx.x + it * 256;
      if (d < H) {
        const float main_sig = bf2f(__ldg(pre_gamma + d)) * (vr[it] * v_inv);
        const float upd = (gate + bf2f(__ldg(sc_row + d))) * main_sig;
        q_row[d] = f2bf(qr[it] + upd);
      }
    }
    return;
  }

  float k_sq = 0.0f, q_sq = 0.0f, v_sq = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float kv = bf2f(k_row[d]);
    const float qv = bf2f(q_row[d]);
    const float vv = bf2f(v_row[d]);
    k_sq = fmaf(kv, kv, k_sq);
    q_sq = fmaf(qv, qv, q_sq);
    v_sq = fmaf(vv, vv, v_sq);
  }
  k_sq = warp_sum(k_sq);
  q_sq = warp_sum(q_sq);
  v_sq = warp_sum(v_sq);
  if (lane == 0) {
    red_k[warp] = k_sq;
    red_q[warp] = q_sq;
    red_v[warp] = v_sq;
  }
  __syncthreads();
  if (warp == 0) {
    float sk = (lane < nwarps) ? red_k[lane] : 0.0f;
    float sq = (lane < nwarps) ? red_q[lane] : 0.0f;
    float sv = (lane < nwarps) ? red_v[lane] : 0.0f;
    sk = warp_sum(sk);
    sq = warp_sum(sq);
    sv = warp_sum(sv);
    if (lane == 0) {
      red_k[0] = rsqrtf(sk / static_cast<float>(H) + kEngramEps);
      red_q[0] = rsqrtf(sq / static_cast<float>(H) + kEngramEps);
      red_v[0] = rsqrtf(sv / static_cast<float>(H) + kEngramEps);
    }
  }
  __syncthreads();
  const float k_inv = red_k[0];
  const float q_inv = red_q[0];
  const float v_inv = red_v[0];
  __syncthreads();

  float dot = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float kn = bf2f(k_row[d]) * k_inv * bf2f(nk_row[d]);
    const float qn = bf2f(q_row[d]) * q_inv * bf2f(nq_row[d]);
    dot = fmaf(kn, qn, dot);
  }
  dot = block_sum(dot, red_k);
  const float scaled = dot * rsqrtf(static_cast<float>(H));
  const float sign = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
  const float signed_sqrt = sign * sqrtf(fmaxf(fabsf(scaled), 1e-6f));
  const float gate = 1.0f / (1.0f + expf(-signed_sqrt));
  pdl::trigger();

  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float main_sig = bf2f(pre_gamma[d]) * (bf2f(v_row[d]) * v_inv);
    const float upd = (gate + bf2f(sc_row[d])) * main_sig;
    q_row[d] = f2bf(bf2f(q_row[d]) + upd);
  }
}

// ---- 3D Interleaved M-RoPE ----
__global__ void mrope_coefficients_k(const int32_t* pos_3d, int pos_stride, float theta,
                                     int sec1, int sec2, int half, float2* out) {
  const int p = threadIdx.x;
  if (p >= half) return;
  int axis = 0;
  if ((p % 3) == 1 && p < sec1 * 3) axis = 1;
  else if ((p % 3) == 2 && p < sec2 * 3) axis = 2;
  const double inv_freq = 1.0 / pow(static_cast<double>(theta), (2.0 * static_cast<double>(p)) / (2.0 * static_cast<double>(half)));
  const double angle = static_cast<double>(pos_3d[static_cast<size_t>(blockIdx.x) * pos_stride + axis]) * inv_freq;
  double ds, dc;
  sincos(angle, &ds, &dc);
  out[static_cast<size_t>(blockIdx.x) * half + p] = make_float2(static_cast<float>(dc), static_cast<float>(ds));
}

__global__ void mrope_cached_k(bf16* q, int q_heads, int q_head_stride, int q_rot_off,
                               bf16* k, int k_stride, int k_rot_off, const float2* coefficients, int half) {
  const size_t m = blockIdx.x;
  const int h = blockIdx.y, p = threadIdx.x;
  if (p >= half) return;
  const float2 cs = coefficients[m * half + p];
  bf16* row = h < q_heads ? q + (m * q_heads + h) * q_head_stride + q_rot_off
                         : k + m * k_stride + k_rot_off;
  const float x0 = bf2f(row[2 * p]);
  const float x1 = bf2f(row[2 * p + 1]);
  row[2 * p] = f2bf(x0 * cs.x - x1 * cs.y);
  row[2 * p + 1] = f2bf(x1 * cs.x + x0 * cs.y);
}

// Grid: (M, q_heads + (k ? 1 : 0)), blockDim.x = half (32 for rot_dim=64).
__global__ void mrope_inplace_k(bf16* __restrict__ q, int q_heads, int q_head_stride, int q_rot_off,
                                bf16* __restrict__ k, int k_stride, int k_rot_off,
                                const int32_t* __restrict__ pos_3d, float rope_theta,
                                int sec1, int sec2, int half) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int p = threadIdx.x;
  if (p >= half) return;

  int axis = 0;
  if ((p % 3) == 1 && p < sec1 * 3) {
    axis = 1;
  } else if ((p % 3) == 2 && p < sec2 * 3) {
    axis = 2;
  }

  const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), (2.0 * static_cast<double>(p)) / (2.0 * static_cast<double>(half)));
  const double angle = static_cast<double>(pos_3d[m * 3 + axis]) * inv_freq;
  double ds, dc;
  sincos(angle, &ds, &dc);
  const float c = static_cast<float>(dc);
  const float s = static_cast<float>(ds);

  bf16* row = nullptr;
  if (h < q_heads) {
    row = q + (m * static_cast<size_t>(q_heads) + static_cast<size_t>(h)) * static_cast<size_t>(q_head_stride) + q_rot_off;
  } else if (k != nullptr) {
    row = k + m * static_cast<size_t>(k_stride) + k_rot_off;
  }
  if (row == nullptr) return;

  const float x0 = bf2f(row[2 * p]);
  const float x1 = bf2f(row[2 * p + 1]);
  row[2 * p]     = f2bf(x0 * c - x1 * s);
  row[2 * p + 1] = f2bf(x1 * c + x0 * s);
}

__global__ void mask_logits_k(float* logits, int vocab, const float* penalties, const int32_t* ids, int n) {
  const float penalty = penalties[blockIdx.y];
  if (penalty == 0.f) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float* value = logits + (size_t)blockIdx.y * vocab + ids[i];
    *value = isinf(penalty) ? -INFINITY : *value - penalty;
  }
}

__global__ void __launch_bounds__(256)
mask_logits_packed_k(float* logits, int rows, int vocab,
                     const float* __restrict__ penalties,
                     const uint32_t* __restrict__ packed_ids,
                     int n, uint32_t active_mask) {
  __shared__ float s_pen[5];
  __shared__ uint32_t s_nz_mask;
  __shared__ uint32_t s_inf_mask;

  const int r = blockIdx.y;
  if (threadIdx.x < 5) {
    s_pen[threadIdx.x] = penalties[static_cast<size_t>(threadIdx.x) * rows + r];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t nz = 0u, infm = 0u;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (active_mask & (1u << s)) {
        const float p = s_pen[s];
        if (p != 0.f) {
          nz |= (1u << s);
          if (isinf(p)) infm |= (1u << s);
        }
      }
    }
    s_nz_mask = nz;
    s_inf_mask = infm;
  }
  __syncthreads();

  const uint32_t row_nz = s_nz_mask;
  if (!row_nz) return;

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t pk = __ldg(packed_ids + i);
  const uint32_t bits = (pk >> 24) & row_nz;
  if (!bits) return;
  const int32_t id = static_cast<int32_t>(pk & 0x00FFFFFFu);
  float* dst = logits + static_cast<size_t>(r) * vocab + id;
  if (bits & s_inf_mask) {
    *dst = -INFINITY;
    return;
  }
  float v = *dst;
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    if (bits & (1u << s)) v -= s_pen[s];
  }
  *dst = v;
}

__global__ void apply_penalties_k(float* __restrict__ logits, int vocab,
                                  const int32_t* __restrict__ row_off,
                                  const int32_t* __restrict__ tok_ids,
                                  const float* __restrict__ pen_vals) {
  const int r = blockIdx.x;
  const int lo = row_off[r];
  const int hi = row_off[r + 1];
  float* row = logits + static_cast<size_t>(r) * vocab;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    const int32_t id = tok_ids[i];
    if (id >= 0 && id < vocab) row[id] -= pen_vals[i];
  }
}

// ---- Elementwise & conversion helpers ----
__global__ void sigmoid_gate_mul_vec4_k(uint2* __restrict__ attn_out, const uint2* __restrict__ gate, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float af[4], gf[4];
    bf16x4_to_f(attn_out[i], af);
    bf16x4_to_f(__ldg(gate + i), gf);
    const float g0 = 1.0f / (1.0f + expf(-gf[0]));
    const float g1 = 1.0f / (1.0f + expf(-gf[1]));
    const float g2 = 1.0f / (1.0f + expf(-gf[2]));
    const float g3 = 1.0f / (1.0f + expf(-gf[3]));
    attn_out[i] = make_uint2(pack_bf16x2_u32(af[0] * g0, af[1] * g1),
                             pack_bf16x2_u32(af[2] * g2, af[3] * g3));
  }
}

__global__ void sigmoid_gate_mul_k(bf16* __restrict__ attn_out, const bf16* __restrict__ gate, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float g = 1.0f / (1.0f + expf(-bf2f(gate[i])));
    attn_out[i] = f2bf(bf2f(attn_out[i]) * g);
  }
}

__global__ void silu_mul_vec4_k(const uint2* __restrict__ gate, const uint2* __restrict__ up,
                                uint2* __restrict__ out, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float gf[4], uf[4];
    bf16x4_to_f(__ldg(gate + i), gf);
    bf16x4_to_f(__ldg(up + i), uf);
    const float s0 = (gf[0] / (1.0f + expf(-gf[0]))) * uf[0];
    const float s1 = (gf[1] / (1.0f + expf(-gf[1]))) * uf[1];
    const float s2 = (gf[2] / (1.0f + expf(-gf[2]))) * uf[2];
    const float s3 = (gf[3] / (1.0f + expf(-gf[3]))) * uf[3];
    out[i] = make_uint2(pack_bf16x2_u32(s0, s1), pack_bf16x2_u32(s2, s3));
  }
}

__global__ void silu_mul_k(const bf16* gate, const bf16* up, bf16* out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float g = bf2f(gate[i]);
    const float sg = g / (1.0f + expf(-g));
    out[i] = f2bf(sg * bf2f(up[i]));
  }
}

__global__ void add_bf16_vec4_k(const uint2* a, const uint2* b, uint2* out, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float af[4], bf[4];
    bf16x4_to_f(a[i], af);
    bf16x4_to_f(b[i], bf);
    out[i] = make_uint2(pack_bf16x2_u32(af[0] + bf[0], af[1] + bf[1]),
                        pack_bf16x2_u32(af[2] + bf[2], af[3] + bf[3]));
  }
}

__global__ void add_bf16_k(const bf16* a, const bf16* b, bf16* out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
  }
}

__global__ void f32_to_bf16_vec4_k(const float4* __restrict__ in, uint2* __restrict__ out, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float4 v = in[i];
    out[i] = make_uint2(pack_bf16x2_u32(v.x, v.y), pack_bf16x2_u32(v.z, v.w));
  }
}

__global__ void f32_to_bf16_k(const float* __restrict__ in, bf16* __restrict__ out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    out[i] = f2bf(in[i]);
  }
}

__global__ void bf16_to_f32_k(const bf16* __restrict__ in, float* __restrict__ out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    out[i] = bf2f(in[i]);
  }
}

__global__ void embed_lookup_vec8_k(const uint4* __restrict__ table, const int32_t* __restrict__ ids,
                                    uint4* __restrict__ out, int H8) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int32_t id = ids[m];
  const uint4* src = table + static_cast<size_t>(id) * H8;
  uint4* dst = out + m * H8;
  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    dst[c] = __ldg(src + c);
  }
}

__global__ void embed_lookup_k(const bf16* __restrict__ table, const int32_t* __restrict__ ids,
                               bf16* __restrict__ out, int H) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int32_t id = ids[m];
  const bf16* src = table + static_cast<size_t>(id) * H;
  bf16* dst = out + m * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    dst[d] = src[d];
  }
}

// ---- LatentMoE Router (global sigmoid + bias, optional cache-aware prior, top-K, norm + scaling) ----
// Zero-SMEM, zero-barrier single-warp register specialization for E == 512, K <= 32 (16 regs/lane, 0 ULP bit-exact!).
__global__ void __launch_bounds__(32)
router_topk_w32_k(const float* __restrict__ logits_f32, const float* __restrict__ bias_f32,
                  int K, float scaling, int32_t* __restrict__ topk_ids_d,
                  float* __restrict__ topk_w_d,
                  const uint8_t* __restrict__ resident_mask_d, float cache_prior) {
  pdl::wait();
  const int lane = threadIdx.x & 31;
  const size_t m = static_cast<size_t>(blockIdx.x);
  const float* lr = logits_f32 + m * 512u;
  const bool use_prior = (resident_mask_d != nullptr && cache_prior > 0.0f);

  float sv[16], cv[16];
  float rmx = -INFINITY, rmn = INFINITY;
#pragma unroll
  for (int t = 0; t < 16; ++t) {
    const int e = lane + (t << 5);
    const float v = 1.0f / (1.0f + expf(-__ldg(lr + e)));
    const float c = bias_f32 ? (v + __ldg(bias_f32 + e)) : v;
    sv[t] = v;
    cv[t] = c;
    rmx = fmaxf(rmx, c);
    rmn = fminf(rmn, c);
  }

  float bonus = 0.0f;
  if (use_prior) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, o));
      rmn = fminf(rmn, __shfl_xor_sync(0xffffffffu, rmn, o));
    }
    bonus = cache_prior * fmaxf(0.0f, rmx - rmn);
  }

  int my_id = 0;
  float my_s = 0.0f;
  for (int j = 0; j < K; ++j) {
    if (use_prior && j == 2) {
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        const int e = lane + (t << 5);
        if (__ldg(resident_mask_d + e) != 0 && cv[t] > -INFINITY) cv[t] += bonus;
      }
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      const int e = lane + (t << 5);
      const float v = cv[t];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    float win_s = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (lane + (t << 5) == bi) {
        win_s = sv[t];
        cv[t] = -INFINITY;
      }
    }
    win_s = __shfl_sync(0xffffffffu, win_s, bi & 31);
    if (lane == j) {
      my_id = bi;
      my_s = win_s;
    }
  }
  pdl::trigger();

  // Preserve exact left-to-right IEEE-754 addition order `j = 0 .. K-1`.
  float sum = 0.0f;
  for (int j = 0; j < K; ++j) {
    sum += __shfl_sync(0xffffffffu, my_s, j);
  }
  const float inv = 1.0f / (sum + 1e-20f);
  if (lane < K) {
    topk_ids_d[m * static_cast<size_t>(K) + lane] = my_id;
    topk_w_d[m * static_cast<size_t>(K) + lane] = my_s * inv * scaling;
  }
}
__global__ void router_topk_k(const float* __restrict__ logits_f32, const float* __restrict__ bias_f32,
                              int E, int K, float scaling, int32_t* __restrict__ topk_ids_d,
                              float* __restrict__ topk_w_d,
                              const uint8_t* __restrict__ resident_mask_d, float cache_prior) {
  extern __shared__ float sm[];
  float* s = sm;
  float* c = sm + E;
  __shared__ float wv[32];
  __shared__ int wi[32];
  __shared__ int sel[64];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  const bool use_prior = (resident_mask_d != nullptr && cache_prior > 0.0f);

  __shared__ float s_bonus;
  const size_t m = static_cast<size_t>(blockIdx.x);
  const float* lr = logits_f32 + m * static_cast<size_t>(E);
  float rmx = -INFINITY, rmn = INFINITY;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    const float v = 1.0f / (1.0f + expf(-lr[e]));
    const float cv = bias_f32 ? (v + bias_f32[e]) : v;
    s[e] = v;
    c[e] = cv;
    rmx = fmaxf(rmx, cv);
    rmn = fminf(rmn, cv);
  }
  if (use_prior) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, o));
      rmn = fminf(rmn, __shfl_xor_sync(0xffffffffu, rmn, o));
    }
    if (lane == 0) {
      wv[warp] = rmx;
      wi[warp] = __float_as_int(rmn);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float mx = wv[0], mn = __int_as_float(wi[0]);
      for (int q = 1; q < nwarps; ++q) {
        mx = fmaxf(mx, wv[q]);
        mn = fminf(mn, __int_as_float(wi[q]));
      }
      s_bonus = cache_prior * fmaxf(0.0f, mx - mn);
    }
  }
  __syncthreads();

  for (int j = 0; j < K; ++j) {
    // Top-2 selections are always unbiased; bias remaining slots toward VRAM-resident experts by lambda * (max(c) - min(c)).
    if (use_prior && j == 2) {
      const float bonus = s_bonus;
      for (int e = threadIdx.x; e < E; e += blockDim.x) {
        if (__ldg(resident_mask_d + e) != 0 && c[e] > -INFINITY) {
          c[e] += bonus;
        }
      }
      __syncthreads();
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      const float v = c[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      wv[warp] = bv;
      wi[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float best_v = wv[0];
      int best_i = wi[0];
      for (int q = 1; q < nwarps; ++q) {
        if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) {
          best_v = wv[q];
          best_i = wi[q];
        }
      }
      sel[j] = best_i;
      c[best_i] = -INFINITY;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int j = 0; j < K; ++j) sum += s[sel[j]];
    const float inv = 1.0f / (sum + 1e-20f);
    for (int j = 0; j < K; ++j) {
      topk_ids_d[m * static_cast<size_t>(K) + j] = sel[j];
      topk_w_d[m * static_cast<size_t>(K) + j] = s[sel[j]] * inv * scaling;
    }
  }
}

// ---- MLA layout & split helpers ----
// Grid: (M, n_heads), blockDim.x = 256.
__global__ void split_q_b_k(const bf16* __restrict__ q_b, int M, int n_heads,
                            bf16* __restrict__ q_nope_hm, bf16* __restrict__ q_pe_mh) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t h = static_cast<size_t>(blockIdx.y);
  const int d = threadIdx.x;
  const bf16 v = q_b[(m * static_cast<size_t>(n_heads) + h) * 256 + d];
  if (d < 192) {
    q_nope_hm[(h * static_cast<size_t>(M) + m) * 192 + d] = v;
  } else {
    q_pe_mh[(m * static_cast<size_t>(n_heads) + h) * 64 + (d - 192)] = v;
  }
}

// Grid: (M, H), blockDim.x = 256.
__global__ void transpose_hm_to_mh_k(const bf16* __restrict__ in_hm, bf16* __restrict__ out_mh, int H, int M, int D) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t h = static_cast<size_t>(blockIdx.y);
  const bf16* src = in_hm + (h * static_cast<size_t>(M) + m) * static_cast<size_t>(D);
  bf16* dst = out_mh + (m * static_cast<size_t>(H) + h) * static_cast<size_t>(D);
  for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

__global__ void transpose_mh_to_hm_k(const bf16* __restrict__ in_mh, bf16* __restrict__ out_hm, int M, int H, int D) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t h = static_cast<size_t>(blockIdx.y);
  const bf16* src = in_mh + (m * static_cast<size_t>(H) + h) * static_cast<size_t>(D);
  bf16* dst = out_hm + (h * static_cast<size_t>(M) + m) * static_cast<size_t>(D);
  for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Grid: M blocks, 256 threads per block (2 elements per thread over 512 dims + 64 threads copy k_pe).
__global__ void split_kv_a_norm_k(const bf16* __restrict__ kv_a, const bf16* __restrict__ kv_a_norm_w,
                                  bf16* __restrict__ kv_c, bf16* __restrict__ k_pe, float rms_eps) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const bf16* src = kv_a + m * 576;
  __shared__ float red[32];

  const float v0 = bf2f(src[tid]);
  const float v1 = bf2f(src[tid + 256]);
  const float total = block_sum(v0 * v0 + v1 * v1, red);
  const float inv = rsqrtf(total / 512.0f + rms_eps);

  bf16* dst_c = kv_c + m * 512;
  dst_c[tid]       = f2bf(v0 * inv * bf2f(kv_a_norm_w[tid]));
  dst_c[tid + 256] = f2bf(v1 * inv * bf2f(kv_a_norm_w[tid + 256]));

  if (tid < 64) {
    k_pe[m * 64 + tid] = src[512 + tid];
  }
}

// ---- DFly2 helpers ----
__global__ void rmsnorm_concat2_batch_k(const bf16* __restrict__ a, int a_stride, const bf16* __restrict__ wa,
                                        const bf16* __restrict__ b, int b_stride, const bf16* __restrict__ wb,
                                        bf16* __restrict__ cat_2h, int H, float rms_eps) {
  const bool second = (blockIdx.x == 1);
  const size_t m = static_cast<size_t>(blockIdx.y);
  const bf16* x = second ? (b + m * b_stride) : (a + m * a_stride);
  const bf16* w = second ? wb : wa;
  bf16* y = cat_2h + m * (2 * static_cast<size_t>(H)) + (second ? H : 0);
  __shared__ float red[32];

  float sq = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float v = bf2f(x[d]);
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(H) + rms_eps);
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    y[d] = f2bf(bf2f(x[d]) * inv * bf2f(w[d]));
  }
}

__global__ void gated_residual_add_strided_k(bf16* __restrict__ dst, int dst_stride, const bf16* __restrict__ gate,
                                             const bf16* __restrict__ fused, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    bf16* dst_p = dst + m * static_cast<size_t>(dst_stride) + d;
    *dst_p = f2bf(fmaf(bf2f(gate[d]), bf2f(fused[idx]), bf2f(*dst_p)));
  }
}

__global__ void dfly_fuse012_add_k(bf16* __restrict__ blocks, int S, int Q, int H,
                                   const bf16* __restrict__ g0, const bf16* __restrict__ g1,
                                   const bf16* __restrict__ g2, const bf16* __restrict__ fused) {
  const size_t total = static_cast<size_t>(S) * H;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t s = idx / static_cast<size_t>(H);
    const size_t d = idx - s * static_cast<size_t>(H);
    const float fv = bf2f(fused[idx]);
    bf16* base = blocks + s * static_cast<size_t>(Q) * H + d;
    base[0] = f2bf(fmaf(bf2f(g0[d]), fv, bf2f(base[0])));
    if (g1 && Q > 1) base[H] = f2bf(fmaf(bf2f(g1[d]), fv, bf2f(base[H])));
    if (g2 && Q > 2) base[2 * H] = f2bf(fmaf(bf2f(g2[d]), fv, bf2f(base[2 * H])));
  }
}

__global__ void add_bf16_strided_k(const bf16* __restrict__ a, int a_stride,
                                   const bf16* __restrict__ b, int b_stride,
                                   bf16* __restrict__ out, int out_stride, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    out[m * static_cast<size_t>(out_stride) + d] =
        f2bf(bf2f(a[m * static_cast<size_t>(a_stride) + d]) + bf2f(b[m * static_cast<size_t>(b_stride) + d]));
  }
}

__global__ void argmax_f32_k(const float* __restrict__ logits, int V, int32_t* __restrict__ out_idx) {
  __shared__ float wv[32];
  __shared__ int32_t wi[32];

  float bv = -INFINITY;
  int32_t bi = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = logits[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  if (lane == 0) {
    wv[warp] = bv;
    wi[warp] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float best_v = wv[0];
    int32_t best_i = wi[0];
    for (int q = 1; q < nwarps; ++q) {
      if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) {
        best_v = wv[q];
        best_i = wi[q];
      }
    }
    out_idx[0] = best_i;
  }
}

__global__ void dfly_confidence_k(const bf16* __restrict__ h, const bf16* __restrict__ w,
                                  const bf16* __restrict__ b, float* __restrict__ out_logit, int H) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const bf16* hr = h + m * static_cast<size_t>(H);
  __shared__ float red[32];
  float dot = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dot = fmaf(bf2f(hr[i]), bf2f(w[i]), dot);
  }
  const float total = block_sum(dot, red);
  if (threadIdx.x == 0) {
    const float bias = b ? bf2f(b[0]) : 0.0f;
    // Output raw logit (not sigmoid) so hived.cpp mtp_conf and mtp_gate.h 8-bucket logit calibration work natively.
    out_logit[m] = total + bias;
  }
}

__global__ void dfly_confidence_lc_k(const bf16* __restrict__ h, int h_stride,
                                     const bf16* __restrict__ lc_low,
                                     const bf16* __restrict__ w,
                                     const bf16* __restrict__ b,
                                     float* __restrict__ out_logit, int H, int R) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const bf16* hr = h + m * static_cast<size_t>(h_stride);
  const bf16* lr = lc_low + m * static_cast<size_t>(R);
  __shared__ float red[32];
  float dot = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dot = fmaf(bf2f(hr[i]), bf2f(w[i]), dot);
  }
  for (int i = threadIdx.x; i < R; i += blockDim.x) {
    dot = fmaf(bf2f(lr[i]), bf2f(w[H + i]), dot);
  }
  const float total = block_sum(dot, red);
  if (threadIdx.x == 0) {
    const float bias = b ? bf2f(b[0]) : 0.0f;
    out_logit[m] = total + bias;
  }
}

}  // namespace

// =================================================================================================
// Public launch wrappers
// =================================================================================================

void hy4_fp8_dequant(const hive::glm::Fp8BMat& W, bf16* out, cudaStream_t st) {
  if (W.N <= 0 || W.K <= 0) return;
  if ((W.K % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(W.w) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
    const size_t total_chunks = static_cast<size_t>(W.N) * static_cast<size_t>(W.K >> 4);
    const int blocks = static_cast<int>(std::min<size_t>((total_chunks + 255) / 256, 65535 * 4));
    hy4_fp8_dequant_vec16_k<<<blocks, 256, 0, st>>>(W.w, W.s, W.N, W.K, out);
  } else {
    const size_t total = static_cast<size_t>(W.N) * static_cast<size_t>(W.K);
    const int blocks = static_cast<int>(std::min<size_t>((total + 255) / 256, 65535 * 4));
    hy4_fp8_dequant_scalar_k<<<blocks, 256, 0, st>>>(W.w, W.s, W.N, W.K, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

namespace {

template <bool ACC, bool F32_OUT, bool HAS_BIAS>
inline void launch_bf16_gemv(const bf16* W, int N, int K, const bf16* x, int M, void* y_out,
                             const bf16* bias, cudaStream_t st) {
  if (N <= 3072) {
    const int blocks = (N + 1) / 2;
    if (M == 1) {
      pdl::launch(hy4_bf16_gemv_k<1, 2, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(64), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else if (M == 2) {
      pdl::launch(hy4_bf16_gemv_k<2, 2, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(64), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else if (M <= 4) {
      pdl::launch(hy4_bf16_gemv_k<4, 2, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(64), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else if (M <= 6) {
      pdl::launch(hy4_bf16_gemv_k<6, 2, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(64), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else {
      pdl::launch(hy4_bf16_gemv_k<8, 2, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(64), 0, st, W, N, K, x, K, M, y_out, N, bias);
    }
  } else {
    const int blocks = (N + 3) / 4;
    if (M == 1) {
      pdl::launch(hy4_bf16_gemv_k<1, 4, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(128), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else if (M == 2) {
      pdl::launch(hy4_bf16_gemv_k<2, 4, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(128), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else if (M <= 4) {
      pdl::launch(hy4_bf16_gemv_k<4, 4, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(128), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else if (M <= 6) {
      pdl::launch(hy4_bf16_gemv_k<6, 4, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(128), 0, st, W, N, K, x, K, M, y_out, N, bias);
    } else {
      pdl::launch(hy4_bf16_gemv_k<8, 4, ACC, F32_OUT, HAS_BIAS>, dim3(blocks), dim3(128), 0, st, W, N, K, x, K, M, y_out, N, bias);
    }
  }
}

template <bool F32_OUT, bool ACC = false>
inline void launch_fp8_gemv_slice(const hive::glm::Fp8BMat& fm, const bf16* xs, int mb, void* ys, cudaStream_t st) {
  if (fm.N <= 4096) {
    const int blocks = (fm.N + 1) / 2;
    if (mb == 1) pdl::launch(hy4_fp8_gemv_k<1, 2, F32_OUT, ACC>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb == 2) pdl::launch(hy4_fp8_gemv_k<2, 2, F32_OUT, ACC>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb <= 4) pdl::launch(hy4_fp8_gemv_k<4, 2, F32_OUT, ACC>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb <= 6) pdl::launch(hy4_fp8_gemv_k<6, 2, F32_OUT, ACC>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else pdl::launch(hy4_fp8_gemv_k<8, 2, F32_OUT, ACC>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
  } else if (fm.N <= 16384) {
    const int blocks = (fm.N + 3) / 4;
    if (mb == 1) pdl::launch(hy4_fp8_gemv_k<1, 4, F32_OUT, ACC>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb == 2) pdl::launch(hy4_fp8_gemv_k<2, 4, F32_OUT, ACC>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb <= 4) pdl::launch(hy4_fp8_gemv_k<4, 4, F32_OUT, ACC>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb <= 6) pdl::launch(hy4_fp8_gemv_k<6, 4, F32_OUT, ACC>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else pdl::launch(hy4_fp8_gemv_k<8, 4, F32_OUT, ACC>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
  } else {
    const int blocks = (fm.N + 7) / 8;
    if (mb == 1) pdl::launch(hy4_fp8_gemv_k<1, 8, F32_OUT, ACC>, dim3(blocks), dim3(256), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb == 2) pdl::launch(hy4_fp8_gemv_k<2, 8, F32_OUT, ACC>, dim3(blocks), dim3(256), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb <= 4) pdl::launch(hy4_fp8_gemv_k<4, 8, F32_OUT, ACC>, dim3(blocks), dim3(256), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else if (mb <= 6) pdl::launch(hy4_fp8_gemv_k<6, 8, F32_OUT, ACC>, dim3(blocks), dim3(256), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
    else pdl::launch(hy4_fp8_gemv_k<8, 8, F32_OUT, ACC>, dim3(blocks), dim3(256), 0, st, fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
  }
}

template <bool ACC, bool F32_IN = false>
inline bool try_launch_fp8_tc_splitk(const hive::glm::Fp8BMat& fm, const void* x, int M, bf16* y,
                                     DevBuf& dequant_tmp, cudaStream_t st) {
  if (M > 64 || fm.N >= 16384 || (fm.K % 64 != 0) || fm.K < 1024) return false;
  const int bn = (fm.N + 63) / 64;
  const int bm = (M + 15) / 16;
  const int base_blks = bn * bm;
  int split_k = (base_blks < 188) ? ((188 + base_blks - 1) / base_blks) : 1;
  split_k = std::min(split_k, std::min(8, fm.K / 128));
  if (split_k < 2) return false;
  const size_t elems = static_cast<size_t>(M) * static_cast<size_t>(fm.N);
  const size_t part_bytes = static_cast<size_t>(split_k) * elems * sizeof(float);
  if (dequant_tmp.n < part_bytes) return false;  // never allocate inside CUDA Graph capture
  hy4_fp8_tc_gemm_m16_sk_k<F32_IN><<<dim3(bn, bm, split_k), 128, 0, st>>>(
      fm.w, fm.s, fm.N, fm.K, x, M, split_k, dequant_tmp.as<float>());
  hy4_splitk_reduce_k<ACC><<<static_cast<unsigned>((elems + 255) / 256), 256, 0, st>>>(
      dequant_tmp.as<float>(), split_k, elems, y);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

int fp8_tc_max_m() {
  static const int v = [] {
    if (const char* e = getenv("HIVE_HY4_FP8_TC"); e && strcmp(e, "0") == 0) return 0;
    if (const char* m = getenv("HIVE_HY4_FP8_TC_MAX_M"); m && *m) return std::max(0, atoi(m));
    return 128;
  }();
  return v;
}

bool sm120_fp8_on() {
  static const bool on = !(getenv("HIVE_HY4_SM120_FP8") && strcmp(getenv("HIVE_HY4_SM120_FP8"), "0") == 0);
  return on;
}

__device__ __forceinline__ void cp_async16_zfill(void* smem_ptr, const void* glob_ptr, int src_bytes) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s_addr), "l"(glob_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}

template <int N_KEEP>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N_KEEP));
}

__device__ __forceinline__ void mma_fp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float x0, float x1) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x0), "f"(x1));
  return out;
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float x0, float x1, float x2, float x3) {
  const uint32_t lo = f32x2_to_e4m3x2(x0, x1);
  const uint32_t hi = f32x2_to_e4m3x2(x2, x3);
  return lo | (hi << 16);
}

// Dynamic Group-128 BF16 -> FP8 E4M3 Activation Quantizer (1 warp per 128-element group, 8 warps/CTA).
__global__ void __launch_bounds__(256)
sm120_act_quant_group128_k(const bf16* __restrict__ X, uint8_t* __restrict__ X_q, float* __restrict__ X_s,
                           int M, int K, int sb_k) {
  const int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
  const int total_groups = M * sb_k;
  if (warp_global >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int m = warp_global / sb_k;
  const int kb = warp_global - m * sb_k;
  const size_t base = static_cast<size_t>(m) * K + (kb << 7) + (lane << 2);

  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(X + base));
  const float x0 = __uint_as_float(raw.x << 16);
  const float x1 = __uint_as_float(raw.x & 0xFFFF0000u);
  const float x2 = __uint_as_float(raw.y << 16);
  const float x3 = __uint_as_float(raw.y & 0xFFFF0000u);

  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }

  const float scale = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv   = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;

  *reinterpret_cast<uint32_t*>(X_q + base) = f32x4_to_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
  if (lane == 0) X_s[warp_global] = scale;
}

// Fused Sigmoid-Gate + Dynamic Group-128 BF16 -> FP8 E4M3 Activation Quantizer (`(X * sigmoid(G)) -> FP8`).
// Eliminates separate hy4_sigmoid_gate_mul DRAM write + re-read before o_proj on prefill.
__global__ void __launch_bounds__(256)
sm120_gated_act_quant_group128_k(const bf16* __restrict__ X, const bf16* __restrict__ G,
                                 uint8_t* __restrict__ X_q, float* __restrict__ X_s,
                                 int M, int K, int sb_k) {
  const int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
  const int total_groups = M * sb_k;
  if (warp_global >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int m = warp_global / sb_k;
  const int kb = warp_global - m * sb_k;
  const size_t base = static_cast<size_t>(m) * K + (kb << 7) + (lane << 2);

  const uint2 raw_x = __ldg(reinterpret_cast<const uint2*>(X + base));
  const uint2 raw_g = __ldg(reinterpret_cast<const uint2*>(G + base));
  const float g0 = __uint_as_float(raw_g.x << 16);
  const float g1 = __uint_as_float(raw_g.x & 0xFFFF0000u);
  const float g2 = __uint_as_float(raw_g.y << 16);
  const float g3 = __uint_as_float(raw_g.y & 0xFFFF0000u);
  const float x0 = __uint_as_float(raw_x.x << 16) / (1.0f + __expf(-g0));
  const float x1 = __uint_as_float(raw_x.x & 0xFFFF0000u) / (1.0f + __expf(-g1));
  const float x2 = __uint_as_float(raw_x.y << 16) / (1.0f + __expf(-g2));
  const float x3 = __uint_as_float(raw_x.y & 0xFFFF0000u) / (1.0f + __expf(-g3));

  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }

  const float scale = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv   = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;

  *reinterpret_cast<uint32_t*>(X_q + base) = f32x4_to_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
  if (lane == 0) X_s[warp_global] = scale;
}

// Direct FP32 -> Dynamic Group-128 FP8 E4M3 Activation Quantizer (eliminates f32->bf16 round-trip before routed_up).
__global__ void __launch_bounds__(256)
sm120_act_quant_f32_group128_k(const float* __restrict__ X, uint8_t* __restrict__ X_q, float* __restrict__ X_s,
                               int M, int K, int sb_k) {
  const int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
  const int total_groups = M * sb_k;
  if (warp_global >= total_groups) return;

  const int lane = threadIdx.x & 31;
  const int m = warp_global / sb_k;
  const int kb = warp_global - m * sb_k;
  const size_t base = static_cast<size_t>(m) * K + (kb << 7) + (lane << 2);

  const float4 v = __ldg(reinterpret_cast<const float4*>(X + base));
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }

  const float scale = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv   = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;

  *reinterpret_cast<uint32_t*>(X_q + base) = f32x4_to_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  if (lane == 0) X_s[warp_global] = scale;
}

// Double-buffered cp.async SM120 Native FP8 Block-128x128 GEMM (zero BF16 weight dequantization!).
template <int BM, int BN, int THREADS, int WM_TILES, int WN_TILES, int WN_WARPS, bool BETA_ONE, bool OUT_F32>
__global__ void __launch_bounds__(THREADS, 2)
sm120_fp8_gemm_k(const uint8_t* __restrict__ X_q, const float* __restrict__ X_s,
                 const uint8_t* __restrict__ W_q, const float* __restrict__ W_s,
                 void* __restrict__ Y, int M, int N, int K, int sb_k) {
  extern __shared__ uint8_t dyn_smem[];
  auto A_s  = reinterpret_cast<uint8_t (*)[BM][128]>(dyn_smem);
  auto B_s  = reinterpret_cast<uint8_t (*)[BN][128]>(dyn_smem + 2 * BM * 128);
  auto As_s = reinterpret_cast<float   (*)[BM]>(dyn_smem + 2 * (BM + BN) * 128);

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;
  const int wm   = warp / WN_WARPS;
  const int wn   = warp % WN_WARPS;

  auto load_stage = [&](int stg, int kb) {
    const int k0 = kb << 7;
    constexpr int A_CHUNKS = (BM * 128) / 16;
#pragma unroll
    for (int i = tid; i < A_CHUNKS; i += THREADS) {
      const int r   = i >> 3;
      const int c16 = i & 7;
      const bool ok = (m0 + r < M);
      const uint8_t* src = ok ? (X_q + static_cast<size_t>(m0 + r) * K + k0 + (c16 << 4)) : X_q;
      cp_async16_zfill(&A_s[stg][r][(c16 ^ (r & 7)) << 4], src, ok ? 16 : 0);
    }
    constexpr int B_CHUNKS = (BN * 128) / 16;
#pragma unroll
    for (int i = tid; i < B_CHUNKS; i += THREADS) {
      const int r   = i >> 3;
      const int c16 = i & 7;
      const bool ok = (n0 + r < N);
      const uint8_t* src = ok ? (W_q + static_cast<size_t>(n0 + r) * K + k0 + (c16 << 4)) : W_q;
      cp_async16_zfill(&B_s[stg][r][(c16 ^ (r & 7)) << 4], src, ok ? 16 : 0);
    }
    if (tid < BM) {
      As_s[stg][tid] = (m0 + tid < M) ? __ldg(X_s + static_cast<size_t>(m0 + tid) * sb_k + kb) : 0.f;
    }
    cp_async_commit();
  };

  float acc[WM_TILES][WN_TILES][4];
#pragma unroll
  for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][ni][j] = 0.f;

  load_stage(0, 0);
  if (sb_k > 1) load_stage(1, 1);

  for (int kb = 0; kb < sb_k; ++kb) {
    if (kb + 1 < sb_k) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    const int stg = kb & 1;
    const float ws = __ldg(W_s + static_cast<size_t>(n0 >> 7) * sb_k + kb);

    float sub[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
      for (int ni = 0; ni < WN_TILES; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) sub[mi][ni][j] = 0.f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int swz0 = ((ks * 2 + 0) ^ g) << 4;
      const int swz1 = ((ks * 2 + 1) ^ g) << 4;

      uint32_t af[WM_TILES][4];
#pragma unroll
      for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = (wm * WM_TILES + mi) * 16 + g;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(&A_s[stg][r0][swz0 + t * 4]);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(&A_s[stg][r0 + 8][swz0 + t * 4]);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(&A_s[stg][r0][swz1 + t * 4]);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(&A_s[stg][r0 + 8][swz1 + t * 4]);
      }

      uint32_t bf[WN_TILES][2];
#pragma unroll
      for (int ni = 0; ni < WN_TILES; ++ni) {
        const int nr = (wn * WN_TILES + ni) * 8 + g;
        bf[ni][0] = *reinterpret_cast<const uint32_t*>(&B_s[stg][nr][swz0 + t * 4]);
        bf[ni][1] = *reinterpret_cast<const uint32_t*>(&B_s[stg][nr][swz1 + t * 4]);
      }

#pragma unroll
      for (int mi = 0; mi < WM_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni)
          mma_fp8_m16n8k32(sub[mi][ni], af[mi], bf[ni]);
    }

#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
      const int r0 = (wm * WM_TILES + mi) * 16 + g;
      const float s0 = As_s[stg][r0] * ws;
      const float s1 = As_s[stg][r0 + 8] * ws;
#pragma unroll
      for (int ni = 0; ni < WN_TILES; ++ni) {
        acc[mi][ni][0] = fmaf(sub[mi][ni][0], s0, acc[mi][ni][0]);
        acc[mi][ni][1] = fmaf(sub[mi][ni][1], s0, acc[mi][ni][1]);
        acc[mi][ni][2] = fmaf(sub[mi][ni][2], s1, acc[mi][ni][2]);
        acc[mi][ni][3] = fmaf(sub[mi][ni][3], s1, acc[mi][ni][3]);
      }
    }

    if (kb + 2 < sb_k) {
      __syncthreads();
      load_stage(stg, kb + 2);
    }
  }

#pragma unroll
  for (int mi = 0; mi < WM_TILES; ++mi) {
    const int gm0 = m0 + (wm * WM_TILES + mi) * 16 + g;
    const int gm1 = gm0 + 8;
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
      const int gn = n0 + (wn * WN_TILES + ni) * 8 + t * 2;
      if (gn >= N) continue;
      const bool pair_ok = (gn + 1 < N);

      if constexpr (OUT_F32) {
        float* Yf = static_cast<float*>(Y);
        if (gm0 < M) {
          float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1];
          if constexpr (BETA_ONE) {
            v0 += Yf[static_cast<size_t>(gm0) * N + gn];
            if (pair_ok) v1 += Yf[static_cast<size_t>(gm0) * N + gn + 1];
          }
          if (pair_ok && ((gn & 1) == 0)) *reinterpret_cast<float2*>(Yf + static_cast<size_t>(gm0) * N + gn) = make_float2(v0, v1);
          else { Yf[static_cast<size_t>(gm0) * N + gn] = v0; if (pair_ok) Yf[static_cast<size_t>(gm0) * N + gn + 1] = v1; }
        }
        if (gm1 < M) {
          float v0 = acc[mi][ni][2], v1 = acc[mi][ni][3];
          if constexpr (BETA_ONE) {
            v0 += Yf[static_cast<size_t>(gm1) * N + gn];
            if (pair_ok) v1 += Yf[static_cast<size_t>(gm1) * N + gn + 1];
          }
          if (pair_ok && ((gn & 1) == 0)) *reinterpret_cast<float2*>(Yf + static_cast<size_t>(gm1) * N + gn) = make_float2(v0, v1);
          else { Yf[static_cast<size_t>(gm1) * N + gn] = v0; if (pair_ok) Yf[static_cast<size_t>(gm1) * N + gn + 1] = v1; }
        }
      } else {
        bf16* Yb = static_cast<bf16*>(Y);
        if (gm0 < M) {
          float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1];
          if (pair_ok) {
            if constexpr (BETA_ONE) {
              const float2 prev = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Yb + static_cast<size_t>(gm0) * N + gn));
              v0 += prev.x; v1 += prev.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(Yb + static_cast<size_t>(gm0) * N + gn) = __floats2bfloat162_rn(v0, v1);
          } else {
            if constexpr (BETA_ONE) v0 += bf2f(Yb[static_cast<size_t>(gm0) * N + gn]);
            Yb[static_cast<size_t>(gm0) * N + gn] = f2bf(v0);
          }
        }
        if (gm1 < M) {
          float v0 = acc[mi][ni][2], v1 = acc[mi][ni][3];
          if (pair_ok) {
            if constexpr (BETA_ONE) {
              const float2 prev = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(Yb + static_cast<size_t>(gm1) * N + gn));
              v0 += prev.x; v1 += prev.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(Yb + static_cast<size_t>(gm1) * N + gn) = __floats2bfloat162_rn(v0, v1);
          } else {
            if constexpr (BETA_ONE) v0 += bf2f(Yb[static_cast<size_t>(gm1) * N + gn]);
            Yb[static_cast<size_t>(gm1) * N + gn] = f2bf(v0);
          }
        }
      }
    }
  }
}

void ensure_sm120_fp8_smem_attrs() {
  static std::once_flag once;
  std::call_once(once, [] {
    constexpr int kMaxSmem = 2 * (64 + 128) * 128 + 2 * 64 * sizeof(float);  // 49,664 B
    cudaFuncSetAttribute(sm120_fp8_gemm_k<64, 128, 256, 2, 4, 4, false, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem);
    cudaFuncSetAttribute(sm120_fp8_gemm_k<64, 128, 256, 2, 4, 4, true, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem);
    cudaFuncSetAttribute(sm120_fp8_gemm_k<64, 128, 256, 2, 4, 4, false, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem);
    cudaFuncSetAttribute(sm120_fp8_gemm_k<64, 128, 256, 2, 4, 4, true, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem);
  });
}

template <bool BETA_ONE, bool OUT_F32>
inline void dispatch_sm120_fp8_gemm(const uint8_t* X_q, const float* X_s,
                                    const uint8_t* W_q, const float* W_s,
                                    void* Y, int M, int N, int K, cudaStream_t st) {
  const int sb_k = K >> 7;
  const int gx128 = (N + 127) / 128;
  const int gy64  = (M + 63) / 64;
  if (gx128 * gy64 < 188) {
    constexpr size_t kSmemSmall = 2 * (32 + 64) * 128 + 2 * 32 * sizeof(float);
    sm120_fp8_gemm_k<32, 64, 128, 1, 4, 2, BETA_ONE, OUT_F32><<<dim3((N + 63) / 64, (M + 31) / 32), 128, kSmemSmall, st>>>(
        X_q, X_s, W_q, W_s, Y, M, N, K, sb_k);
  } else {
    constexpr size_t kSmemLarge = 2 * (64 + 128) * 128 + 2 * 64 * sizeof(float);
    sm120_fp8_gemm_k<64, 128, 256, 2, 4, 4, BETA_ONE, OUT_F32><<<dim3(gx128, gy64), 256, kSmemLarge, st>>>(
        X_q, X_s, W_q, W_s, Y, M, N, K, sb_k);
  }
}

inline bool prepare_sm120_act_quant(const bf16* x, int M, int K, DevBuf& dequant_tmp,
                                    uint8_t*& x_q, float*& x_s, cudaStream_t st) {
  if (!sm120_fp8_on() || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0) return false;
  const int sb_k = K >> 7;
  const size_t need_q = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t off_s  = (need_q + 255u) & ~size_t(255u);
  const size_t need_s = static_cast<size_t>(M) * static_cast<size_t>(sb_k) * sizeof(float);
  const size_t total  = off_s + need_s;
  if (total > (256ull << 20)) return false;
  if (dequant_tmp.n < total) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    dequant_tmp.alloc(std::max<size_t>(total, 136ull << 20));
  }
  ensure_sm120_fp8_smem_attrs();
  x_q = dequant_tmp.as<uint8_t>();
  x_s = reinterpret_cast<float*>(x_q + off_s);
  const int total_groups = M * sb_k;
  sm120_act_quant_group128_k<<<(total_groups + 7) / 8, 256, 0, st>>>(x, x_q, x_s, M, K, sb_k);
  return true;
}

inline bool prepare_sm120_gated_act_quant(const bf16* x, const bf16* gate, int M, int K, DevBuf& dequant_tmp,
                                          uint8_t*& x_q, float*& x_s, cudaStream_t st) {
  if (!sm120_fp8_on() || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  if (((reinterpret_cast<uintptr_t>(x) & 7u) != 0) || ((reinterpret_cast<uintptr_t>(gate) & 7u) != 0)) return false;
  const int sb_k = K >> 7;
  const size_t need_q = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t off_s  = (need_q + 255u) & ~size_t(255u);
  const size_t need_s = static_cast<size_t>(M) * static_cast<size_t>(sb_k) * sizeof(float);
  const size_t total  = off_s + need_s;
  if (total > (256ull << 20)) return false;
  if (dequant_tmp.n < total) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    dequant_tmp.alloc(std::max<size_t>(total, 136ull << 20));
  }
  ensure_sm120_fp8_smem_attrs();
  x_q = dequant_tmp.as<uint8_t>();
  x_s = reinterpret_cast<float*>(x_q + off_s);
  const int total_groups = M * sb_k;
  sm120_gated_act_quant_group128_k<<<(total_groups + 7) / 8, 256, 0, st>>>(x, gate, x_q, x_s, M, K, sb_k);
  return true;
}

inline bool prepare_sm120_f32_act_quant(const float* x, int M, int K, DevBuf& dequant_tmp,
                                        uint8_t*& x_q, float*& x_s, cudaStream_t st) {
  if (!sm120_fp8_on() || M <= 0 || K <= 0 || (K & 127) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) return false;
  const int sb_k = K >> 7;
  const size_t need_q = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t off_s  = (need_q + 255u) & ~size_t(255u);
  const size_t need_s = static_cast<size_t>(M) * static_cast<size_t>(sb_k) * sizeof(float);
  const size_t total  = off_s + need_s;
  if (total > (256ull << 20)) return false;
  if (dequant_tmp.n < total) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    dequant_tmp.alloc(std::max<size_t>(total, 136ull << 20));
  }
  ensure_sm120_fp8_smem_attrs();
  x_q = dequant_tmp.as<uint8_t>();
  x_s = reinterpret_cast<float*>(x_q + off_s);
  const int total_groups = M * sb_k;
  sm120_act_quant_f32_group128_k<<<(total_groups + 7) / 8, 256, 0, st>>>(x, x_q, x_s, M, K, sb_k);
  return true;
}

template <bool BETA_ONE, bool OUT_F32>
inline bool try_launch_sm120_fp8_linear(const hive::glm::Fp8BMat& fm, const bf16* x, int M, void* y,
                                        DevBuf& dequant_tmp, cudaStream_t st) {
  if ((reinterpret_cast<uintptr_t>(fm.w) & 15u) != 0) return false;
  uint8_t* x_q = nullptr;
  float* x_s = nullptr;
  if (!prepare_sm120_act_quant(x, M, fm.K, dequant_tmp, x_q, x_s, st)) return false;
  dispatch_sm120_fp8_gemm<BETA_ONE, OUT_F32>(x_q, x_s, fm.w, fm.s, y, M, fm.N, fm.K, st);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

__global__ void __launch_bounds__(32)
hy4_dfly_sample_draw_k(const int32_t* __restrict__ s_next, const float* __restrict__ s_mx,
                       const float* __restrict__ s_sum, const int32_t* __restrict__ s_idx,
                       const float* __restrict__ s_val, const int32_t* __restrict__ s_fb,
                       const float* __restrict__ params_it, const float* __restrict__ params_top_p,
                       const float* __restrict__ params_min_p, const int32_t* __restrict__ params_top_k,
                       const double* __restrict__ params_u,
                       int S, int step,
                       int32_t* __restrict__ argmax_out, float* __restrict__ out_mx,
                       int32_t* __restrict__ out_argmax_id, int32_t* __restrict__ out_keep,
                       int32_t* __restrict__ out_ids, float* __restrict__ out_probs) {
  constexpr int NC = 64;
  const int s = blockIdx.x;
  const int lane = threadIdx.x;
  const int slot = step * S + s;
  const float it = params_it[s];
  if (!(it > 0.0f)) {
    if (lane == 0) {
      const int32_t tok = s_next[s];
      argmax_out[slot] = tok;
      out_mx[slot] = 0.0f;
      out_argmax_id[slot] = tok;
      out_keep[slot] = 0;
    }
    return;
  }

  const float mx = s_mx[s];
  const float sum = s_sum[s];
  const int32_t fb = *s_fb;
  auto emit_point_mass = [&]() {
    if (lane == 0) {
      const int32_t tok = s_next[s];
      argmax_out[slot] = tok;
      out_mx[slot] = isfinite(mx) ? mx : 0.0f;
      out_argmax_id[slot] = tok;
      out_keep[slot] = 1;
      out_ids[slot * NC + 0] = tok;
      out_probs[slot * NC + 0] = 1.0f;
    }
  };
  if (fb != 0 || !(sum > 0.0f) || !isfinite(sum)) {
    emit_point_mass();
    return;
  }

  __shared__ float sp[NC];
  __shared__ int32_t sid[NC];
  const double inv_denom = 1.0 / static_cast<double>(sum);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = lane + k * 32;
    int32_t id = s_idx[s * NC + i];
    float pr = -1.0f;
    if (id >= 0) {
      const float val = s_val[s * NC + i];
      const float p = static_cast<float>(exp(static_cast<double>(val - mx) * static_cast<double>(it)) * inv_denom);
      if (p > 0.0f && isfinite(p)) pr = p;
      else id = 0x7FFFFFFF;
    } else {
      id = 0x7FFFFFFF;
    }
    sid[i] = id;
    sp[i] = pr;
  }
  __syncwarp();

  // Sort by (prob DESC, id ASC) — exact match to hive::sampling::ByProbDesc
  for (int size = 2; size <= NC; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = lane + k * 32;
        const int j = i ^ stride;
        if (j > i) {
          const bool up = ((i & size) == 0);
          const float pa = sp[i], pb = sp[j];
          const int32_t ia = sid[i], ib = sid[j];
          const bool a_better = (pa > pb) || (pa == pb && ia < ib);
          if (a_better != up) {
            sp[i] = pb; sp[j] = pa;
            sid[i] = ib; sid[j] = ia;
          }
        }
      }
      __syncwarp();
    }
  }

  int keep = 0;
  int32_t argmax_id = -1;
  if (lane == 0) {
    int nvalid = 0;
    while (nvalid < NC && sid[nvalid] != 0x7FFFFFFF) ++nvalid;
    if (nvalid > 0) {
      argmax_id = sid[0];
      const int tk = params_top_k[s];
      keep = (tk > 0) ? min(nvalid, tk) : nvalid;
      const float min_p = params_min_p[s];
      const float top_p = params_top_p[s];
      if (min_p > 0.0f) {
        const float thr = sp[0] * min_p;
        int k2 = 0;
        while (k2 < keep && sp[k2] >= thr) ++k2;
        keep = max(1, k2);
      }
      if (top_p > 0.0f && top_p < 1.0f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
          c += static_cast<double>(sp[k2]);
          ++k2;
          if (c >= static_cast<double>(top_p)) break;
        }
        keep = max(1, k2);
      }
    }
  }
  keep = __shfl_sync(0xffffffffu, keep, 0);
  argmax_id = __shfl_sync(0xffffffffu, argmax_id, 0);
  if (keep <= 0) {
    emit_point_mass();
    return;
  }

#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = lane + k * 32;
    if (i >= keep) {
      sid[i] = 0x7FFFFFFF;
      sp[i] = 0.0f;
    }
  }
  __syncwarp();

  // Re-sort kept elements [0..keep-1] by token ID ascending (exact match to hive::spec::detail::finish_sparse)
  for (int size = 2; size <= NC; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = lane + k * 32;
        const int j = i ^ stride;
        if (j > i) {
          const bool up = ((i & size) == 0);
          const int32_t ia = sid[i], ib = sid[j];
          if ((ia < ib) != up) {
            const float pa = sp[i]; sp[i] = sp[j]; sp[j] = pa;
            sid[i] = ib; sid[j] = ia;
          }
        }
      }
      __syncwarp();
    }
  }

#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = lane + k * 32;
    if (i < keep) {
      out_ids[slot * NC + i] = sid[i];
      out_probs[slot * NC + i] = sp[i];
    }
  }
  if (lane == 0) {
    double total = 0.0;
    for (int i = 0; i < keep; ++i) total += static_cast<double>(sp[i]);
    const double r = params_u[slot] * total;
    double c = 0.0;
    int32_t chosen = sid[keep - 1];
    for (int i = 0; i < keep; ++i) {
      c += static_cast<double>(sp[i]);
      if (r <= c) {
        chosen = sid[i];
        break;
      }
    }
    argmax_out[slot] = chosen;
    out_mx[slot] = mx;
    out_argmax_id[slot] = argmax_id;
    out_keep[slot] = keep;
  }
}

}  // namespace

void hy4_bf16_gemv(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st,
                   const bf16* bias) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    if (bias != nullptr) {
      launch_bf16_gemv<false, false, true>(W, N, K, x, M, y, bias, st);
    } else {
      launch_bf16_gemv<false, false, false>(W, N, K, x, M, y, nullptr, st);
    }
    return;
  }
  blas.gemm_bf16(x, W, y, M, N, K);
  if (bias != nullptr) hy4_add_bias_inplace(y, bias, M, N, st);
}

void hy4_bf16_gemv_acc(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    launch_bf16_gemv<true, false, false>(W, N, K, x, M, y, nullptr, st);
    return;
  }
  blas.gemm_bf16_acc(x, W, y, M, N, K);
}

void hy4_bf16_gemv_f32in_acc(const float* x_f32, const bf16* W, bf16* y, int M, int N, int K,
                             bf16* tmp_bf16, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0) {
    if (N <= 3072) {
      const int blocks = (N + 1) / 2;
      if (M == 1) pdl::launch(hy4_bf16_gemv_f32in_acc_k<1, 2>, dim3(blocks), dim3(64), 0, st, W, N, K, x_f32, M, y);
      else if (M == 2) pdl::launch(hy4_bf16_gemv_f32in_acc_k<2, 2>, dim3(blocks), dim3(64), 0, st, W, N, K, x_f32, M, y);
      else if (M <= 4) pdl::launch(hy4_bf16_gemv_f32in_acc_k<4, 2>, dim3(blocks), dim3(64), 0, st, W, N, K, x_f32, M, y);
      else if (M <= 6) pdl::launch(hy4_bf16_gemv_f32in_acc_k<6, 2>, dim3(blocks), dim3(64), 0, st, W, N, K, x_f32, M, y);
      else pdl::launch(hy4_bf16_gemv_f32in_acc_k<8, 2>, dim3(blocks), dim3(64), 0, st, W, N, K, x_f32, M, y);
    } else {
      const int blocks = (N + 3) / 4;
      if (M == 1) pdl::launch(hy4_bf16_gemv_f32in_acc_k<1, 4>, dim3(blocks), dim3(128), 0, st, W, N, K, x_f32, M, y);
      else if (M == 2) pdl::launch(hy4_bf16_gemv_f32in_acc_k<2, 4>, dim3(blocks), dim3(128), 0, st, W, N, K, x_f32, M, y);
      else if (M <= 4) pdl::launch(hy4_bf16_gemv_f32in_acc_k<4, 4>, dim3(blocks), dim3(128), 0, st, W, N, K, x_f32, M, y);
      else if (M <= 6) pdl::launch(hy4_bf16_gemv_f32in_acc_k<6, 4>, dim3(blocks), dim3(128), 0, st, W, N, K, x_f32, M, y);
      else pdl::launch(hy4_bf16_gemv_f32in_acc_k<8, 4>, dim3(blocks), dim3(128), 0, st, W, N, K, x_f32, M, y);
    }
    return;
  }
  hy4_f32_to_bf16(x_f32, tmp_bf16, M * K, st);
  blas.gemm_bf16_acc(tmp_bf16, W, y, M, N, K);
}

void hy4_bf16_gemv_f32out(const bf16* x, const bf16* W, float* y, int M, int N, int K, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    launch_bf16_gemv<false, true, false>(W, N, K, x, M, y, nullptr, st);
    return;
  }
  blas.gemm_bf16_f32out(x, W, y, M, N, K);
}

void hy4_bf16_gu_silu_gemv(const bf16* x, const bf16* W_gate, const bf16* W_up, bf16* out,
                           bf16* tmp_gate, bf16* tmp_up, int M, int N, int K, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_up) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    if (N <= 2048) {
      const int blocks = (N + 1) / 2;
      if (M == 1) pdl::launch(hy4_bf16_gu_silu_gemv_k<1, 2>, dim3(blocks), dim3(64), 0, st, W_gate, W_up, N, K, x, M, out);
      else if (M == 2) pdl::launch(hy4_bf16_gu_silu_gemv_k<2, 2>, dim3(blocks), dim3(64), 0, st, W_gate, W_up, N, K, x, M, out);
      else if (M <= 4) pdl::launch(hy4_bf16_gu_silu_gemv_k<4, 2>, dim3(blocks), dim3(64), 0, st, W_gate, W_up, N, K, x, M, out);
      else if (M <= 6) pdl::launch(hy4_bf16_gu_silu_gemv_k<6, 2>, dim3(blocks), dim3(64), 0, st, W_gate, W_up, N, K, x, M, out);
      else pdl::launch(hy4_bf16_gu_silu_gemv_k<8, 2>, dim3(blocks), dim3(64), 0, st, W_gate, W_up, N, K, x, M, out);
    } else {
      const int blocks = (N + 3) / 4;
      if (M == 1) pdl::launch(hy4_bf16_gu_silu_gemv_k<1, 4>, dim3(blocks), dim3(128), 0, st, W_gate, W_up, N, K, x, M, out);
      else if (M == 2) pdl::launch(hy4_bf16_gu_silu_gemv_k<2, 4>, dim3(blocks), dim3(128), 0, st, W_gate, W_up, N, K, x, M, out);
      else if (M <= 4) pdl::launch(hy4_bf16_gu_silu_gemv_k<4, 4>, dim3(blocks), dim3(128), 0, st, W_gate, W_up, N, K, x, M, out);
      else if (M <= 6) pdl::launch(hy4_bf16_gu_silu_gemv_k<6, 4>, dim3(blocks), dim3(128), 0, st, W_gate, W_up, N, K, x, M, out);
      else pdl::launch(hy4_bf16_gu_silu_gemv_k<8, 4>, dim3(blocks), dim3(128), 0, st, W_gate, W_up, N, K, x, M, out);
    }
    return;
  }
  blas.gemm_bf16(x, W_gate, tmp_gate, M, N, K);
  blas.gemm_bf16(x, W_up, tmp_up, M, N, K);
  hy4_silu_mul(tmp_gate, tmp_up, out, M, N, st);
}

void hy4_fp8_gu_silu_gemv(const bf16* x, const Hy4Linear& W_gate, const Hy4Linear& W_up, bf16* out,
                          bf16* tmp_gate, bf16* tmp_up, int M, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W_gate.N <= 0 || W_gate.K <= 0) return;
  if (!W_gate.is_fp8 && !W_up.is_fp8) {
    hy4_bf16_gu_silu_gemv(x, W_gate.bf16_w(), W_up.bf16_w(), out, tmp_gate, tmp_up, M, W_gate.N, W_gate.K, blas, st);
    return;
  }
  if (W_gate.is_fp8 && W_up.is_fp8 && M <= 8 && (W_gate.K % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(W_gate.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_up.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const auto fg = W_gate.fp8_mat();
    const auto fu = W_up.fp8_mat();
    if (fg.N <= 2048) {
      const int blocks = (fg.N + 1) / 2;
      if (M == 1) pdl::launch(hy4_fp8_gu_silu_gemv_k<1, 2>, dim3(blocks), dim3(64), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else if (M == 2) pdl::launch(hy4_fp8_gu_silu_gemv_k<2, 2>, dim3(blocks), dim3(64), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else if (M <= 4) pdl::launch(hy4_fp8_gu_silu_gemv_k<4, 2>, dim3(blocks), dim3(64), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else if (M <= 6) pdl::launch(hy4_fp8_gu_silu_gemv_k<6, 2>, dim3(blocks), dim3(64), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else pdl::launch(hy4_fp8_gu_silu_gemv_k<8, 2>, dim3(blocks), dim3(64), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
    } else {
      const int blocks = (fg.N + 3) / 4;
      if (M == 1) pdl::launch(hy4_fp8_gu_silu_gemv_k<1, 4>, dim3(blocks), dim3(128), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else if (M == 2) pdl::launch(hy4_fp8_gu_silu_gemv_k<2, 4>, dim3(blocks), dim3(128), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else if (M <= 4) pdl::launch(hy4_fp8_gu_silu_gemv_k<4, 4>, dim3(blocks), dim3(128), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else if (M <= 6) pdl::launch(hy4_fp8_gu_silu_gemv_k<6, 4>, dim3(blocks), dim3(128), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
      else pdl::launch(hy4_fp8_gu_silu_gemv_k<8, 4>, dim3(blocks), dim3(128), 0, st, fg.w, fg.s, fu.w, fu.s, fg.N, fg.K, x, M, out);
    }
    return;
  }
  const int tc_max = fp8_tc_max_m();
  if (W_gate.is_fp8 && W_up.is_fp8 && W_gate.N == W_up.N && W_gate.K == W_up.K &&
      M >= 9 && M <= std::min(tc_max, 64) && (W_gate.K % 64 == 0) &&
      (reinterpret_cast<uintptr_t>(W_gate.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_up.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const auto fg = W_gate.fp8_mat();
    const auto fu = W_up.fp8_mat();
    const int bn_sh = (fg.N + 31) / 32;
    const int bm = (M + 15) / 16;
    if (bn_sh * bm >= 96) {
      hy4_fp8_tc_rd_sh_gu_m16_k<<<dim3(bn_sh, bm), 128, 0, st>>>(
          nullptr, nullptr, 0, nullptr, fg.w, fg.s, fu.w, fu.s, fg.N, out, 0, fg.K, x, M);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  // Single-quantize shared input x once for both W_gate and W_up on SM120 native FP8 prefill path (M > tc_max)!
  if (W_gate.is_fp8 && W_up.is_fp8 && W_gate.N == W_up.N && W_gate.K == W_up.K &&
      M > tc_max &&
      (reinterpret_cast<uintptr_t>(W_gate.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_up.w_buf.p) & 15u) == 0) {
    uint8_t* x_q = nullptr;
    float* x_s = nullptr;
    if (prepare_sm120_act_quant(x, M, W_gate.K, dequant_tmp, x_q, x_s, st)) {
      const auto fg = W_gate.fp8_mat();
      const auto fu = W_up.fp8_mat();
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, fg.w, fg.s, tmp_gate, M, fg.N, fg.K, st);
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, fu.w, fu.s, tmp_up, M, fu.N, fu.K, st);
      hy4_silu_mul(tmp_gate, tmp_up, out, M, W_gate.N, st);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  hy4_linear(W_gate, x, M, tmp_gate, blas, dequant_tmp, st);
  hy4_linear(W_up, x, M, tmp_up, blas, dequant_tmp, st);
  hy4_silu_mul(tmp_gate, tmp_up, out, M, W_gate.N, st);
}

void hy4_q_abs_gemv(const bf16* q_b, const bf16* w_uk, int M, int n_heads, bf16* q_pe, bf16* q_abs, cudaStream_t st) {
  if (M <= 0 || n_heads <= 0) return;
  HIVE_CHECK(M <= 8, "hy4_q_abs_gemv: M must be <= 8");
  const dim3 grid(8, n_heads);
  if (M == 1) pdl::launch(hy4_q_abs_gemv_k<1>, grid, dim3(32), 0, st, q_b, w_uk, M, n_heads, q_pe, q_abs);
  else if (M == 2) pdl::launch(hy4_q_abs_gemv_k<2>, grid, dim3(32), 0, st, q_b, w_uk, M, n_heads, q_pe, q_abs);
  else if (M <= 4) pdl::launch(hy4_q_abs_gemv_k<4>, grid, dim3(32), 0, st, q_b, w_uk, M, n_heads, q_pe, q_abs);
  else if (M <= 6) pdl::launch(hy4_q_abs_gemv_k<6>, grid, dim3(32), 0, st, q_b, w_uk, M, n_heads, q_pe, q_abs);
  else pdl::launch(hy4_q_abs_gemv_k<8>, grid, dim3(32), 0, st, q_b, w_uk, M, n_heads, q_pe, q_abs);
}

void hy4_o_v_gated_gemv(const bf16* o_lat, const bf16* w_uv, const bf16* gate, int M, int n_heads,
                        bf16* attn_out, cudaStream_t st) {
  if (M <= 0 || n_heads <= 0) return;
  HIVE_CHECK(M <= 8, "hy4_o_v_gated_gemv: M must be <= 8");
  const dim3 grid(32, n_heads);
  if (M == 1) pdl::launch(hy4_o_v_gated_gemv_k<1>, grid, dim3(256), 0, st, o_lat, w_uv, gate, M, n_heads, attn_out);
  else if (M == 2) pdl::launch(hy4_o_v_gated_gemv_k<2>, grid, dim3(256), 0, st, o_lat, w_uv, gate, M, n_heads, attn_out);
  else if (M <= 4) pdl::launch(hy4_o_v_gated_gemv_k<4>, grid, dim3(256), 0, st, o_lat, w_uv, gate, M, n_heads, attn_out);
  else if (M <= 6) pdl::launch(hy4_o_v_gated_gemv_k<6>, grid, dim3(256), 0, st, o_lat, w_uv, gate, M, n_heads, attn_out);
  else pdl::launch(hy4_o_v_gated_gemv_k<8>, grid, dim3(256), 0, st, o_lat, w_uv, gate, M, n_heads, attn_out);
}

void hy4_quant_bf16_to_fp8_b128(const bf16* src, int N, int K, uint8_t* w_out, float* s_out, cudaStream_t st) {
  if (N <= 0 || K <= 0) return;
  const dim3 grid((K + 127) / 128, (N + 127) / 128);
  hy4_quant_bf16_to_fp8_b128_k<<<grid, 256, 0, st>>>(src, N, K, w_out, s_out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_linear(const Hy4Linear& W, const bf16* x, int M, bf16* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if (!W.is_fp8) {
    hy4_bf16_gemv(x, W.bf16_w(), y, M, W.N, W.K, blas, st);
    return;
  }
  const auto fm = W.fp8_mat();
  const bool aligned = (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  const int tc_max = fp8_tc_max_m();
  if (M >= 6 && M <= std::min(tc_max, 64) && aligned && fm.N <= 8192 &&
      (M >= 9 || fm.K >= 8192) && try_launch_fp8_tc_splitk<false>(fm, x, M, y, dequant_tmp, st)) {
    return;
  }
  if (M <= 8 && (W.K % 16 == 0) && aligned) {
    launch_fp8_gemv_slice<false, false>(fm, x, M, y, st);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M >= 9 && M <= tc_max && (W.K % 64 == 0) && aligned) {
    if (M <= 64) {
      hy4_fp8_tc_gemm_m16_k<false, false><<<dim3((fm.N + 63) / 64, (M + 15) / 16), 128, 0, st>>>(
          fm.w, fm.s, fm.N, fm.K, x, M, y);
    } else {
      hy4_fp8_tc_gemm_m64_k<false, false><<<dim3((fm.N + 63) / 64, (M + 63) / 64), 256, 0, st>>>(
          fm.w, fm.s, fm.N, fm.K, x, M, y);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M >= 9 && try_launch_sm120_fp8_linear<false, false>(fm, x, M, y, dequant_tmp, st)) {
    return;
  }
  const size_t need = static_cast<size_t>(W.N) * static_cast<size_t>(W.K) * sizeof(bf16);
  if (dequant_tmp.n < need) dequant_tmp.alloc(need);
  hy4_fp8_dequant(fm, dequant_tmp.as<bf16>(), st);
  blas.gemm_bf16(x, dequant_tmp.as<bf16>(), y, M, W.N, W.K);
}

void hy4_linear_triple(const Hy4Linear& W1, const Hy4Linear& W2, const Hy4Linear& W3, const bf16* x, int M,
                       bf16* y1, bf16* y2, bf16* y3, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0) return;
  const bool fp8_aligned = W1.is_fp8 && W2.is_fp8 && W3.is_fp8 && W1.K == W2.K && W1.K == W3.K &&
                           (reinterpret_cast<uintptr_t>(W1.w_buf.p) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(W2.w_buf.p) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(W3.w_buf.p) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (fp8_aligned && M <= 8 && (W1.K % 16 == 0)) {
    const auto f1 = W1.fp8_mat();
    const auto f2 = W2.fp8_mat();
    const auto f3 = W3.fp8_mat();
    const int b1 = (f1.N + 3) / 4;
    const int b2 = (f2.N + 3) / 4;
    const int b3 = (f3.N + 3) / 4;
    const dim3 grid(b1 + b2 + b3);
    if (M == 1) pdl::launch(hy4_fp8_triple_gemv_k<1, 4>, grid, dim3(128), 0, st, f1.w, f1.s, f1.N, y1, f2.w, f2.s, f2.N, y2, f3.w, f3.s, f3.N, y3, b1, b2, f1.K, x, M);
    else if (M == 2) pdl::launch(hy4_fp8_triple_gemv_k<2, 4>, grid, dim3(128), 0, st, f1.w, f1.s, f1.N, y1, f2.w, f2.s, f2.N, y2, f3.w, f3.s, f3.N, y3, b1, b2, f1.K, x, M);
    else if (M <= 4) pdl::launch(hy4_fp8_triple_gemv_k<4, 4>, grid, dim3(128), 0, st, f1.w, f1.s, f1.N, y1, f2.w, f2.s, f2.N, y2, f3.w, f3.s, f3.N, y3, b1, b2, f1.K, x, M);
    else if (M <= 6) pdl::launch(hy4_fp8_triple_gemv_k<6, 4>, grid, dim3(128), 0, st, f1.w, f1.s, f1.N, y1, f2.w, f2.s, f2.N, y2, f3.w, f3.s, f3.N, y3, b1, b2, f1.K, x, M);
    else pdl::launch(hy4_fp8_triple_gemv_k<8, 4>, grid, dim3(128), 0, st, f1.w, f1.s, f1.N, y1, f2.w, f2.s, f2.N, y2, f3.w, f3.s, f3.N, y3, b1, b2, f1.K, x, M);
    return;
  }
  const int tc_max = fp8_tc_max_m();
  if (fp8_aligned && M >= 9 && M <= std::min(tc_max, 64) && (W1.K % 64 == 0)) {
    const auto f1 = W1.fp8_mat();
    const auto f2 = W2.fp8_mat();
    const auto f3 = W3.fp8_mat();
    const int bn1 = (f1.N + 63) / 64;
    const int bn2 = (f2.N + 63) / 64;
    const int bn3 = (f3.N + 63) / 64;
    const int bm = (M + 15) / 16;
    if ((bn1 + bn2 + bn3) * bm >= 188) {
      hy4_fp8_tc_triple_gemm_m16_k<<<dim3(bn1 + bn2 + bn3, bm), 128, 0, st>>>(
          f1.w, f1.s, f1.N, y1, f2.w, f2.s, f2.N, y2, f3.w, f3.s, f3.N, y3, bn1, bn2, f1.K, x, M);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  if (W1.is_fp8 && W2.is_fp8 && W3.is_fp8 && W1.K == W2.K && W1.K == W3.K &&
      M > tc_max && M >= 9 &&
      (reinterpret_cast<uintptr_t>(W1.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W2.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W3.w_buf.p) & 15u) == 0) {
    uint8_t* x_q = nullptr;
    float* x_s = nullptr;
    if (prepare_sm120_act_quant(x, M, W1.K, dequant_tmp, x_q, x_s, st)) {
      const auto f1 = W1.fp8_mat();
      const auto f2 = W2.fp8_mat();
      const auto f3 = W3.fp8_mat();
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, f1.w, f1.s, y1, M, f1.N, f1.K, st);
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, f2.w, f2.s, y2, M, f2.N, f2.K, st);
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, f3.w, f3.s, y3, M, f3.N, f3.K, st);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  hy4_linear(W1, x, M, y1, blas, dequant_tmp, st);
  hy4_linear(W2, x, M, y2, blas, dequant_tmp, st);
  hy4_linear(W3, x, M, y3, blas, dequant_tmp, st);
}

void hy4_linear_gated_sigmoid(const Hy4Linear& W, bf16* attn_out, const bf16* gate, int M, bf16* y,
                              Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if (W.is_fp8 && M > fp8_tc_max_m() && M >= 9 &&
      (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0) {
    uint8_t* x_q = nullptr;
    float* x_s = nullptr;
    if (prepare_sm120_gated_act_quant(attn_out, gate, M, W.K, dequant_tmp, x_q, x_s, st)) {
      const auto fm = W.fp8_mat();
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, fm.w, fm.s, y, M, fm.N, fm.K, st);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  hy4_sigmoid_gate_mul(attn_out, gate, M, W.K, st);
  hy4_linear(W, attn_out, M, y, blas, dequant_tmp, st);
}

void hy4_fp8_routed_down_and_shared_gu(const Hy4Linear& W_rd, const Hy4Linear& W_sg, const Hy4Linear& W_su,
                                       const bf16* x, int M, bf16* y_rd, bf16* y_mid, bf16* g_buf, bf16* u_buf,
                                       Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0) return;
  const bool fp8_aligned = W_rd.is_fp8 && W_sg.is_fp8 && W_su.is_fp8 &&
                           W_rd.K == W_sg.K && W_rd.K == W_su.K && W_sg.N == W_su.N &&
                           (reinterpret_cast<uintptr_t>(W_rd.w_buf.p) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(W_sg.w_buf.p) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(W_su.w_buf.p) & 15u) == 0 &&
                           (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (fp8_aligned && M <= 8 && (W_rd.K % 16 == 0) && W_rd.N <= 4096 && W_sg.N <= 2048) {
    const auto frd = W_rd.fp8_mat();
    const auto fsg = W_sg.fp8_mat();
    const auto fsu = W_su.fp8_mat();
    const int brd = (frd.N + 1) / 2;
    const int bsh = (fsg.N + 1) / 2;
    const dim3 grid(brd + bsh);
    if (M == 1) pdl::launch(hy4_fp8_rd_sh_gu_gemv_k<1, 2>, grid, dim3(64), 0, st, frd.w, frd.s, frd.N, y_rd, fsg.w, fsg.s, fsu.w, fsu.s, fsg.N, y_mid, brd, frd.K, x, M);
    else if (M == 2) pdl::launch(hy4_fp8_rd_sh_gu_gemv_k<2, 2>, grid, dim3(64), 0, st, frd.w, frd.s, frd.N, y_rd, fsg.w, fsg.s, fsu.w, fsu.s, fsg.N, y_mid, brd, frd.K, x, M);
    else if (M <= 4) pdl::launch(hy4_fp8_rd_sh_gu_gemv_k<4, 2>, grid, dim3(64), 0, st, frd.w, frd.s, frd.N, y_rd, fsg.w, fsg.s, fsu.w, fsu.s, fsg.N, y_mid, brd, frd.K, x, M);
    else if (M <= 6) pdl::launch(hy4_fp8_rd_sh_gu_gemv_k<6, 2>, grid, dim3(64), 0, st, frd.w, frd.s, frd.N, y_rd, fsg.w, fsg.s, fsu.w, fsu.s, fsg.N, y_mid, brd, frd.K, x, M);
    else pdl::launch(hy4_fp8_rd_sh_gu_gemv_k<8, 2>, grid, dim3(64), 0, st, frd.w, frd.s, frd.N, y_rd, fsg.w, fsg.s, fsu.w, fsu.s, fsg.N, y_mid, brd, frd.K, x, M);
    return;
  }
  const int tc_max = fp8_tc_max_m();
  if (fp8_aligned && M >= 9 && M <= std::min(tc_max, 64) && (W_rd.K % 64 == 0)) {
    const auto frd = W_rd.fp8_mat();
    const auto fsg = W_sg.fp8_mat();
    const auto fsu = W_su.fp8_mat();
    const int bn_rd = (frd.N + 31) / 32;
    const int bn_sh = (fsg.N + 31) / 32;
    const int bm = (M + 15) / 16;
    if ((bn_rd + bn_sh) * bm >= 96) {
      hy4_fp8_tc_rd_sh_gu_m16_k<<<dim3(bn_rd + bn_sh, bm), 128, 0, st>>>(
          frd.w, frd.s, frd.N, y_rd, fsg.w, fsg.s, fsu.w, fsu.s, fsg.N, y_mid, bn_rd, frd.K, x, M);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  if (W_rd.is_fp8 && W_sg.is_fp8 && W_su.is_fp8 && W_rd.K == W_sg.K && W_rd.K == W_su.K &&
      W_sg.N == W_su.N && M > tc_max && M >= 9 &&
      (reinterpret_cast<uintptr_t>(W_rd.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_sg.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_su.w_buf.p) & 15u) == 0) {
    uint8_t* x_q = nullptr;
    float* x_s = nullptr;
    if (prepare_sm120_act_quant(x, M, W_rd.K, dequant_tmp, x_q, x_s, st)) {
      const auto frd = W_rd.fp8_mat();
      const auto fsg = W_sg.fp8_mat();
      const auto fsu = W_su.fp8_mat();
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, frd.w, frd.s, y_rd, M, frd.N, frd.K, st);
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, fsg.w, fsg.s, g_buf, M, fsg.N, fsg.K, st);
      dispatch_sm120_fp8_gemm<false, false>(x_q, x_s, fsu.w, fsu.s, u_buf, M, fsu.N, fsu.K, st);
      hy4_silu_mul(g_buf, u_buf, y_mid, M, W_sg.N, st);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  hy4_linear(W_rd, x, M, y_rd, blas, dequant_tmp, st);
  hy4_fp8_gu_silu_gemv(x, W_sg, W_su, y_mid, g_buf, u_buf, M, blas, dequant_tmp, st);
}

void hy4_linear_acc(const Hy4Linear& W, const bf16* x, int M, bf16* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if (!W.is_fp8) {
    hy4_bf16_gemv_acc(x, W.bf16_w(), y, M, W.N, W.K, blas, st);
    return;
  }
  const auto fm = W.fp8_mat();
  const bool aligned = (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  const int tc_max = fp8_tc_max_m();
  if (M >= 6 && M <= std::min(tc_max, 64) && aligned && fm.N <= 8192 &&
      (M >= 9 || fm.K >= 8192) && try_launch_fp8_tc_splitk<true>(fm, x, M, y, dequant_tmp, st)) {
    return;
  }
  if (M <= 8 && (W.K % 16 == 0) && aligned) {
    launch_fp8_gemv_slice<false, true>(fm, x, M, y, st);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M >= 9 && M <= tc_max && (W.K % 64 == 0) && aligned) {
    if (M <= 64) {
      hy4_fp8_tc_gemm_m16_k<false, true><<<dim3((fm.N + 63) / 64, (M + 15) / 16), 128, 0, st>>>(
          fm.w, fm.s, fm.N, fm.K, x, M, y);
    } else {
      hy4_fp8_tc_gemm_m64_k<false, true><<<dim3((fm.N + 63) / 64, (M + 63) / 64), 256, 0, st>>>(
          fm.w, fm.s, fm.N, fm.K, x, M, y);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M >= 9 && try_launch_sm120_fp8_linear<true, false>(fm, x, M, y, dequant_tmp, st)) {
    return;
  }
  const size_t need = static_cast<size_t>(W.N) * static_cast<size_t>(W.K) * sizeof(bf16);
  if (dequant_tmp.n < need) dequant_tmp.alloc(need);
  hy4_fp8_dequant(fm, dequant_tmp.as<bf16>(), st);
  blas.gemm_bf16_acc(x, dequant_tmp.as<bf16>(), y, M, W.N, W.K);
}

void hy4_linear_f32in_acc(const Hy4Linear& W, const float* x_f32, int M, bf16* y, bf16* tmp_bf16,
                          Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if (!W.is_fp8) {
    hy4_bf16_gemv_f32in_acc(x_f32, W.bf16_w(), y, M, W.N, W.K, tmp_bf16, blas, st);
    return;
  }
  const auto fm = W.fp8_mat();
  const bool aligned = (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0;
  const int tc_max = fp8_tc_max_m();
  if (M >= 6 && M <= std::min(tc_max, 64) && aligned && fm.N <= 8192 &&
      (M >= 9 || fm.K >= 8192) && try_launch_fp8_tc_splitk<true, true>(fm, x_f32, M, y, dequant_tmp, st)) {
    return;
  }
  if (M <= 8 && (W.K % 16 == 0) && aligned) {
    if (fm.N <= 4096) {
      const int blocks = (fm.N + 1) / 2;
      if (M == 1) pdl::launch(hy4_fp8_gemv_f32in_acc_k<1, 2>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else if (M == 2) pdl::launch(hy4_fp8_gemv_f32in_acc_k<2, 2>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else if (M <= 4) pdl::launch(hy4_fp8_gemv_f32in_acc_k<4, 2>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else if (M <= 6) pdl::launch(hy4_fp8_gemv_f32in_acc_k<6, 2>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else pdl::launch(hy4_fp8_gemv_f32in_acc_k<8, 2>, dim3(blocks), dim3(64), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
    } else {
      const int blocks = (fm.N + 3) / 4;
      if (M == 1) pdl::launch(hy4_fp8_gemv_f32in_acc_k<1, 4>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else if (M == 2) pdl::launch(hy4_fp8_gemv_f32in_acc_k<2, 4>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else if (M <= 4) pdl::launch(hy4_fp8_gemv_f32in_acc_k<4, 4>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else if (M <= 6) pdl::launch(hy4_fp8_gemv_f32in_acc_k<6, 4>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
      else pdl::launch(hy4_fp8_gemv_f32in_acc_k<8, 4>, dim3(blocks), dim3(128), 0, st, fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
    }
    return;
  }
  if (M >= 9 && M <= std::min(tc_max, 64) && (W.K % 64 == 0) && aligned) {
    hy4_fp8_tc_gemm_m16_k<false, true, true><<<dim3((fm.N + 63) / 64, (M + 15) / 16), 128, 0, st>>>(
        fm.w, fm.s, fm.N, fm.K, x_f32, M, y);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M > tc_max && M >= 9 && (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0) {
    uint8_t* x_q = nullptr;
    float* x_s = nullptr;
    if (prepare_sm120_f32_act_quant(x_f32, M, W.K, dequant_tmp, x_q, x_s, st)) {
      dispatch_sm120_fp8_gemm<true, false>(x_q, x_s, fm.w, fm.s, y, M, fm.N, fm.K, st);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  hy4_f32_to_bf16(x_f32, tmp_bf16, M * W.K, st);
  hy4_linear_acc(W, tmp_bf16, M, y, blas, dequant_tmp, st);
}

void hy4_linear_f32out(const Hy4Linear& W, const bf16* x, int M, float* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if (!W.is_fp8) {
    hy4_bf16_gemv_f32out(x, W.bf16_w(), y, M, W.N, W.K, blas, st);
    return;
  }
  const auto fm = W.fp8_mat();
  const bool aligned = (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (M <= 8 && (W.K % 16 == 0) && aligned) {
    launch_fp8_gemv_slice<true>(fm, x, M, y, st);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int tc_max = fp8_tc_max_m();
  if (M >= 9 && M <= tc_max && (W.K % 64 == 0) && aligned) {
    if (M <= 64) {
      hy4_fp8_tc_gemm_m16_k<true, false><<<dim3((fm.N + 63) / 64, (M + 15) / 16), 128, 0, st>>>(
          fm.w, fm.s, fm.N, fm.K, x, M, y);
    } else {
      hy4_fp8_tc_gemm_m64_k<true, false><<<dim3((fm.N + 63) / 64, (M + 63) / 64), 256, 0, st>>>(
          fm.w, fm.s, fm.N, fm.K, x, M, y);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M >= 9 && try_launch_sm120_fp8_linear<false, true>(fm, x, M, y, dequant_tmp, st)) {
    return;
  }
  // Chunked FP8 -> BF16 dequantization along N (in multiples of 128) to stay inside existing dequant_tmp (96 MiB)
  // without allocating a 708 MiB full-vocab temporary buffer.
  const int kb_n = (fm.K + 127) / 128;
  const size_t max_bytes = std::max<size_t>(dequant_tmp.n, 64ull << 20);
  if (dequant_tmp.n < max_bytes) dequant_tmp.alloc(max_bytes);
  const int rows_per_chunk = std::max(128, (static_cast<int>(dequant_tmp.n / (static_cast<size_t>(fm.K) * sizeof(bf16))) / 128) * 128);
  for (int n0 = 0; n0 < fm.N; n0 += rows_per_chunk) {
    const int nb = std::min(rows_per_chunk, fm.N - n0);
    hive::glm::Fp8BMat sub{fm.w + static_cast<size_t>(n0) * fm.K, fm.s + static_cast<size_t>(n0 >> 7) * kb_n, nb, fm.K};
    hy4_fp8_dequant(sub, dequant_tmp.as<bf16>(), st);
    blas.gemm_bf16_f32out_ld(x, fm.K, dequant_tmp.as<bf16>(), fm.K, y + n0, fm.N, M, nb, fm.K);
  }
}

void hy4_rmsnorm(const bf16* x, const bf16* w, bf16* y, int M, int D, float eps, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  if ((D % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(w) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(y) & 7u) == 0) {
    const int threads = (D <= 512) ? 128 : 256;
    rmsnorm_bf16_vec4_k<<<M, threads, 0, st>>>(x, w, y, D, eps);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int threads = (D <= 1024) ? 128 : 256;
  rmsnorm_bf16_k<<<M, threads, 0, st>>>(x, w, y, D, eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_f32w(const float* x, const float* w, float* y, int M, int D, float eps, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  const int threads = (D <= 1024) ? 128 : 256;
  rmsnorm_f32_k<<<M, threads, 0, st>>>(x, w, y, D, eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_expand(const bf16* emb, bf16* streams, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(emb) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(streams) & 15u) == 0) {
    const int H8 = H >> 3;
    const size_t total = static_cast<size_t>(M) * H8;
    ihc_expand_vec8_k<<<grid_1d(total), 256, 0, st>>>(
        reinterpret_cast<const uint4*>(emb), reinterpret_cast<uint4*>(streams), M, H8);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t total = static_cast<size_t>(M) * H;
  ihc_expand_k<<<grid_1d(total), 256, 0, st>>>(emb, streams, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_pre_fused(const bf16* streams, const Hy4HcWeights& hc, int M, int H, float rms_eps, float hc_eps, float magnitude,
                       float* post_f32, bf16* out_bf16, bool pipelined, cudaStream_t st) {
  if (pipelined) ihc_pre_fused_k<4><<<M, 256, 0, st>>>(streams, hc.fn.as<float>(), hc.base.as<float>(), hc.scale.as<float>(),
                                                      H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
  else ihc_pre_fused_k<1><<<M, 256, 0, st>>>(streams, hc.fn.as<float>(), hc.base.as<float>(), hc.scale.as<float>(),
                                            H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_pre(const bf16* streams, const Hy4HcWeights& hc, int M, int H, float rms_eps, float hc_eps, float magnitude,
                 float* flat_f32, float* mixes_f32, float* post_f32, bf16* out_bf16, Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(hc.fn.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0) {
    // HIVE_HY4_IHC_PIPE=0: one load round trip per iteration (the previous kernel shape). Same output bytes either way.
    static const bool pipe = !(getenv("HIVE_HY4_IHC_PIPE") && strcmp(getenv("HIVE_HY4_IHC_PIPE"), "0") == 0);
    hy4_ihc_pre_fused(streams, hc, M, H, rms_eps, hc_eps, magnitude, post_f32, out_bf16, pipe, st);
    return;
  }
  const size_t flat_n = static_cast<size_t>(M) * 4 * H;
  bf16_to_f32_k<<<grid_1d(flat_n), 256, 0, st>>>(streams, flat_f32, flat_n);
  CUDA_CHECK(cudaGetLastError());
  blas.gemm_f32(flat_f32, hc.fn.as<float>(), mixes_f32, M, 8, 4 * H);
  ihc_pre_combine_k<<<M, 256, 0, st>>>(streams, mixes_f32, hc.base.as<float>(), hc.scale.as<float>(),
                                       H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_pre_rmsnorm(const bf16* streams, const Hy4HcWeights& hc, const bf16* norm_w, int M, int H,
                         float rms_eps, float hc_eps, float magnitude, float* flat_f32, float* mixes_f32,
                         float* post_f32, bf16* out_bf16, Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) && H <= 4096 &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(hc.fn.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0) {
    if (M <= 32 && flat_f32 != nullptr) {
      pdl::launch(ihc_pre_part_k, dim3(kIhcPreSplits, M), dim3(128), 0, st, streams, hc.fn.as<float>(), H, flat_f32);
      pdl::launch(ihc_pre_combine_rmsnorm_k, dim3(M), dim3(256), 0, st, streams, flat_f32, hc.base.as<float>(), hc.scale.as<float>(),
                  norm_w, H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
    } else {
      ihc_pre_fused_rmsnorm_k<<<M, 256, 0, st>>>(streams, hc.fn.as<float>(), hc.base.as<float>(), hc.scale.as<float>(),
                                                 norm_w, H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
      CUDA_CHECK(cudaGetLastError());
    }
    return;
  }
  hy4_ihc_pre(streams, hc, M, H, rms_eps, hc_eps, magnitude, flat_f32, mixes_f32, post_f32, out_bf16, blas, st);
  hy4_rmsnorm(out_bf16, norm_w, out_bf16, M, H, rms_eps, st);
}

void hy4_ihc_post_add(bf16* streams, const float* post_f32, const bf16* sub_out, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(post_f32) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(sub_out) & 7u) == 0) {
    const int H4 = H >> 2;
    const size_t total = static_cast<size_t>(M) * H4;
    ihc_post_add_vec4_k<<<grid_1d(total), 256, 0, st>>>(streams, post_f32, sub_out, M, H4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t total = static_cast<size_t>(M) * H;
  ihc_post_add_k<<<grid_1d(total), 256, 0, st>>>(streams, post_f32, sub_out, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_ihc_post_add(bf16* streams, const float* post_f32, const bf16* sub_out, const bf16* norm_w,
                              int M, int H, float rms_eps, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) && H <= 4096 &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(post_f32) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(sub_out) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0) {
    pdl::launch(rmsnorm_ihc_post_add_k, dim3(M), dim3(256), 0, st, streams, post_f32, sub_out, norm_w, H, rms_eps);
    return;
  }
  hy4_rmsnorm(sub_out, norm_w, const_cast<bf16*>(sub_out), M, H, rms_eps, st);
  hy4_ihc_post_add(streams, post_f32, sub_out, M, H, st);
}

void hy4_ihc_head(const bf16* streams, const Hy4HcHeadWeights& head, int M, int H, float rms_eps, float hc_eps,
                  float* flat_f32, float* mixes_f32, bf16* out_bf16, Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(head.fn.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0) {
    ihc_head_fused_k<<<M, 256, 0, st>>>(streams, head.fn.as<float>(), head.base.as<float>(), head.scale.as<float>(),
                                        H, rms_eps, hc_eps, out_bf16);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t flat_n = static_cast<size_t>(M) * 4 * H;
  bf16_to_f32_k<<<grid_1d(flat_n), 256, 0, st>>>(streams, flat_f32, flat_n);
  CUDA_CHECK(cudaGetLastError());
  blas.gemm_f32(flat_f32, head.fn.as<float>(), mixes_f32, M, 4, 4 * H);
  ihc_head_combine_k<<<M, 256, 0, st>>>(streams, mixes_f32, head.base.as<float>(), head.scale.as<float>(),
                                        H, rms_eps, hc_eps, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_head_rmsnorm(const bf16* streams, const Hy4HcHeadWeights& head, const bf16* norm_w, int M, int H,
                          float rms_eps, float hc_eps, float* flat_f32, float* mixes_f32, bf16* out_bf16,
                          Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) && H <= 4096 &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(head.fn.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0) {
    pdl::launch(ihc_head_fused_rmsnorm_k, dim3(M), dim3(256), 0, st, streams, head.fn.as<float>(), head.base.as<float>(),
                head.scale.as<float>(), norm_w, H, rms_eps, hc_eps, out_bf16);
    return;
  }
  hy4_ihc_head(streams, head, M, H, rms_eps, hc_eps, flat_f32, mixes_f32, out_bf16, blas, st);
  hy4_rmsnorm(out_bf16, norm_w, out_bf16, M, H, rms_eps, st);
}

void hy4_router_gemv(const bf16* x_bf16, const float* router_w_f32, float* logits_f32, int M, int E, int H, cudaStream_t st) {
  if (M <= 0 || E <= 0 || H <= 0) return;
  HIVE_CHECK(M <= 128 && (H % 4 == 0), "hy4_router_gemv: invalid M or H");
  const dim3 grid((E + 1) / 2);
  for (int m0 = 0; m0 < M; m0 += 32) {
    const int mb = std::min(32, M - m0);
    const bf16* xs = x_bf16 + static_cast<size_t>(m0) * H;
    float* ls = logits_f32 + static_cast<size_t>(m0) * E;
    if (mb == 1) {
      pdl::launch(hy4_router_gemv_k<1>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    } else if (mb == 2) {
      pdl::launch(hy4_router_gemv_k<2>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    } else if (mb <= 4) {
      pdl::launch(hy4_router_gemv_k<4>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    } else if (mb <= 8) {
      pdl::launch(hy4_router_gemv_k<8>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    } else if (mb <= 16) {
      pdl::launch(hy4_router_gemv_k<16>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    } else if (mb <= 24) {
      pdl::launch(hy4_router_gemv_k<24>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    } else {
      pdl::launch(hy4_router_gemv_k<32>, grid, dim3(64), 0, st, xs, router_w_f32, ls, mb, E, H);
    }
  }
}

void hy4_engram_per_head_norm(const bf16* gathered, const bf16* w_16x96, bf16* out_1536, int M, cudaStream_t st) {
  if (M <= 0) return;
  engram_per_head_norm_k<<<M, 512, 0, st>>>(gathered, w_16x96, out_1536);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_engram_uva_gather_norm(const Hy4EngramLayerWeights& ew, const int32_t* t0_d, const int32_t* t1_d,
                                const int32_t* t2_d, int M, int vocab, bf16* normed_out, uint8_t* mask_out,
                                cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(ew.host_table_dev != nullptr && ew.token_map_d.p != nullptr,
             "hy4_engram_uva_gather_norm: pinned UVA host table unavailable");
  engram_uva_gather_norm_k<<<M, 512, 0, st>>>(
      ew.host_table_dev, ew.token_map_d.as<int32_t>(), vocab,
      ew.mults_d.as<int64_t>(), ew.primes_d.as<int64_t>(), ew.offsets_d.as<int64_t>(),
      ew.hash.pad_id, ew.hash.image_token_id, ew.hash.video_token_id,
      t0_d, t1_d, t2_d, ew.per_head_norms.as<bf16>(), normed_out, mask_out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_add_bias_inplace(bf16* x, const bf16* bias, int M, int N, cudaStream_t st) {
  if (M <= 0 || N <= 0) return;
  const size_t total = static_cast<size_t>(M) * N;
  add_bias_inplace_k<<<grid_1d(total), 256, 0, st>>>(x, bias, total, N);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_engram_kv_proj(const bf16* normed_in, const Hy4EngramLayerWeights& ew,
                        bf16* val_out, bf16* keys4_out, int M, int H, int E_dim,
                        Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0 || E_dim <= 0) return;
  const bf16* vw = ew.value_proj_w.as<bf16>();
  const bf16* vb = ew.value_proj_b.as<bf16>();
  const bf16* kw = ew.key_proj_w.as<bf16>();
  const bf16* kb = ew.key_proj_b.as<bf16>();
  if (M <= 8 && (E_dim % 8 == 0) && H <= 3072 &&
      ((static_cast<size_t>(H) * E_dim * sizeof(bf16)) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(vw) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(kw) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(normed_in) & 15u) == 0) {
    const int bpp = (H + 1) / 2;
    const dim3 grid(5 * bpp);
    if (M == 1) pdl::launch(hy4_engram_kv_gemv_k<1, 2>, grid, dim3(64), 0, st, vw, vb, val_out, kw, kb, keys4_out, H, E_dim, bpp, normed_in, M);
    else if (M == 2) pdl::launch(hy4_engram_kv_gemv_k<2, 2>, grid, dim3(64), 0, st, vw, vb, val_out, kw, kb, keys4_out, H, E_dim, bpp, normed_in, M);
    else if (M <= 4) pdl::launch(hy4_engram_kv_gemv_k<4, 2>, grid, dim3(64), 0, st, vw, vb, val_out, kw, kb, keys4_out, H, E_dim, bpp, normed_in, M);
    else if (M <= 6) pdl::launch(hy4_engram_kv_gemv_k<6, 2>, grid, dim3(64), 0, st, vw, vb, val_out, kw, kb, keys4_out, H, E_dim, bpp, normed_in, M);
    else pdl::launch(hy4_engram_kv_gemv_k<8, 2>, grid, dim3(64), 0, st, vw, vb, val_out, kw, kb, keys4_out, H, E_dim, bpp, normed_in, M);
    return;
  }
  hy4_bf16_gemv(normed_in, vw, val_out, M, H, E_dim, blas, st, vb);
  for (int s = 0; s < 4; ++s) {
    bf16* ks = keys4_out + static_cast<size_t>(s) * M * H;
    const bf16* kws = kw + static_cast<size_t>(s) * H * E_dim;
    const bf16* kbs = kb ? (kb + static_cast<size_t>(s) * H) : nullptr;
    hy4_bf16_gemv(normed_in, kws, ks, M, H, E_dim, blas, st, kbs);
  }
}

void hy4_engram_gate_add(bf16* streams, const bf16* keys_4, const bf16* val, const Hy4EngramLayerWeights& ew,
                         const uint8_t* engram_mask_d, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  pdl::launch(engram_gate_add_k, dim3(M, 4), dim3(256), 0, st,
              streams, keys_4, val, ew.norm_key.as<bf16>(), ew.norm_query.as<bf16>(),
              ew.pre_gamma.as<bf16>(), ew.hc_scales.as<bf16>(), engram_mask_d, M, H);
}

void hy4_mrope_coefficients(const int32_t* pos_3d, int M, int pos_stride, float rope_theta,
                            int sec0, int sec1, int sec2, float2* out, cudaStream_t st) {
  const int half = sec0 + sec1 + sec2;
  if (M <= 0) return;
  HIVE_CHECK(half > 0 && half <= 256 && pos_stride >= 3, "hy4_mrope_coefficients: invalid shape");
  mrope_coefficients_k<<<M, ((half + 31) / 32) * 32, 0, st>>>(pos_3d, pos_stride, rope_theta, sec1, sec2, half, out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mrope_inplace(bf16* q, int q_heads, int q_head_stride, int q_rot_off,
                       bf16* k, int k_stride, int k_rot_off,
                       const int32_t* pos_3d, int M, float rope_theta,
                       int sec0, int sec1, int sec2, cudaStream_t st, const float2* coefficients) {
  const int half = sec0 + sec1 + sec2;
  const int eff_qh = (q != nullptr) ? q_heads : 0;
  const int total_h = eff_qh + ((k != nullptr) ? 1 : 0);
  if (M <= 0 || half <= 0 || total_h <= 0) return;
  HIVE_CHECK(half <= 256, "hy4_mrope_inplace: rotary half-dim exceeds block limit");
  const int threads = ((half + 31) / 32) * 32;
  if (coefficients) {
    mrope_cached_k<<<dim3(M, total_h), threads, 0, st>>>(
        q, eff_qh, q_head_stride, q_rot_off, k, k_stride, k_rot_off, coefficients, half);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  mrope_inplace_k<<<dim3(M, total_h), threads, 0, st>>>(
      q, eff_qh, q_head_stride, q_rot_off, k, k_stride, k_rot_off,
      pos_3d, rope_theta, sec1, sec2, half);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mask_logits(float* logits, int rows, int vocab, const float* penalties,
                      const int32_t* ids, int n_ids, cudaStream_t st) {
  if (rows <= 0 || n_ids <= 0) return;
  mask_logits_k<<<dim3((n_ids + 255) / 256, rows), 256, 0, st>>>(logits, vocab, penalties, ids, n_ids);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mask_logits_packed(float* logits, int rows, int vocab, const float* penalties,
                            const uint32_t* packed_ids, int n_packed, uint32_t active_mask, cudaStream_t st) {
  if (rows <= 0 || n_packed <= 0 || active_mask == 0u) return;
  mask_logits_packed_k<<<dim3((n_packed + 255) / 256, rows), 256, 0, st>>>(
      logits, rows, vocab, penalties, packed_ids, n_packed, active_mask);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_apply_penalties(float* logits, int rows, int vocab,
                         const int32_t* row_off_d, const int32_t* tok_ids_d, const float* pen_vals_d,
                         cudaStream_t st) {
  if (rows <= 0 || !row_off_d || !tok_ids_d || !pen_vals_d) return;
  apply_penalties_k<<<rows, 256, 0, st>>>(logits, vocab, row_off_d, tok_ids_d, pen_vals_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_sigmoid_gate_mul(bf16* attn_out, const bf16* gate, int M, int D, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  const size_t total = static_cast<size_t>(M) * D;
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(attn_out) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(gate) & 7u) == 0) {
    const size_t n4 = total >> 2;
    sigmoid_gate_mul_vec4_k<<<grid_1d(n4), 256, 0, st>>>(reinterpret_cast<uint2*>(attn_out),
                                                         reinterpret_cast<const uint2*>(gate), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  sigmoid_gate_mul_k<<<grid_1d(total), 256, 0, st>>>(attn_out, gate, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_silu_mul(const bf16* gate, const bf16* up, bf16* out, int M, int I, cudaStream_t st) {
  if (M <= 0 || I <= 0) return;
  const size_t total = static_cast<size_t>(M) * I;
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(gate) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(up) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
    const size_t n4 = total >> 2;
    silu_mul_vec4_k<<<grid_1d(n4), 256, 0, st>>>(
        reinterpret_cast<const uint2*>(gate), reinterpret_cast<const uint2*>(up),
        reinterpret_cast<uint2*>(out), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  silu_mul_k<<<grid_1d(total), 256, 0, st>>>(gate, up, out, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_add_bf16(const bf16* a, const bf16* b, bf16* out, int n, cudaStream_t st) {
  if (n <= 0) return;
  const size_t total = static_cast<size_t>(n);
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(a) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(b) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
    const size_t n4 = total >> 2;
    add_bf16_vec4_k<<<grid_1d(n4), 256, 0, st>>>(reinterpret_cast<const uint2*>(a),
                                                 reinterpret_cast<const uint2*>(b),
                                                 reinterpret_cast<uint2*>(out), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  add_bf16_k<<<grid_1d(total), 256, 0, st>>>(a, b, out, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t st) {
  if (n <= 0) return;
  const size_t total = static_cast<size_t>(n);
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(in) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
    const size_t n4 = total >> 2;
    f32_to_bf16_vec4_k<<<grid_1d(n4), 256, 0, st>>>(reinterpret_cast<const float4*>(in),
                                                    reinterpret_cast<uint2*>(out), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  f32_to_bf16_k<<<grid_1d(total), 256, 0, st>>>(in, out, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_bf16_to_f32(const bf16* in, float* out, int n, cudaStream_t st) {
  if (n <= 0) return;
  bf16_to_f32_k<<<grid_1d(static_cast<size_t>(n)), 256, 0, st>>>(in, out, static_cast<size_t>(n));
  CUDA_CHECK(cudaGetLastError());
}

void hy4_embed_lookup(const bf16* table, const int32_t* ids, bf16* out, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(table) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
    embed_lookup_vec8_k<<<M, 256, 0, st>>>(
        reinterpret_cast<const uint4*>(table), ids, reinterpret_cast<uint4*>(out), H >> 3);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  embed_lookup_k<<<M, 256, 0, st>>>(table, ids, out, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_router_topk(const float* logits_f32, const float* bias_f32, int M, int E, int K, float scaling,
                     int32_t* topk_ids_d, float* topk_w_d, cudaStream_t st,
                     const uint8_t* resident_mask_d, float cache_prior) {
  if (M <= 0 || E <= 0 || K <= 0) return;
  HIVE_CHECK(K <= 64 && K <= E, "hy4_router_topk: invalid K");
  if (E == 512 && K <= 32) {
    pdl::launch(router_topk_w32_k, dim3(M), dim3(32), 0, st,
                logits_f32, bias_f32, K, scaling, topk_ids_d, topk_w_d,
                resident_mask_d, cache_prior);
    return;
  }
  const size_t smem = static_cast<size_t>(2 * E) * sizeof(float);
  router_topk_k<<<M, 256, smem, st>>>(logits_f32, bias_f32, E, K, scaling, topk_ids_d, topk_w_d,
                                      resident_mask_d, cache_prior);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_split_q_b(const bf16* q_b, int M, int n_heads, bf16* q_nope_hm, bf16* q_pe_mh, cudaStream_t st) {
  if (M <= 0 || n_heads <= 0) return;
  split_q_b_k<<<dim3(M, n_heads), 256, 0, st>>>(q_b, M, n_heads, q_nope_hm, q_pe_mh);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
extract_q_pe_k(const bf16* __restrict__ q_b, int M, int n_heads, bf16* __restrict__ q_pe_mh) {
  // Each head has 64 BF16 = 8 uint4 chunks; 256 threads handle 32 (row, head) slices per block.
  const size_t total_u4 = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * 8u;
  const size_t gid = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (gid >= total_u4) return;
  const size_t mh = gid >> 3;
  const int c = static_cast<int>(gid & 7u);
  const bf16* src = q_b + mh * 256u + 192u + (c << 3);
  bf16* dst = q_pe_mh + mh * 64u + (c << 3);
  *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
}

void hy4_extract_q_pe(const bf16* q_b, int M, int n_heads, bf16* q_pe_mh, cudaStream_t st) {
  if (M <= 0 || n_heads <= 0) return;
  const size_t total_u4 = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * 8u;
  const unsigned blocks = static_cast<unsigned>((total_u4 + 255u) / 256u);
  extract_q_pe_k<<<blocks, 256, 0, st>>>(q_b, M, n_heads, q_pe_mh);
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ uint64_t hash_mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

__global__ void __launch_bounds__(256)
hash128_dev_k(const uint64_t* __restrict__ words, size_t n_words, const uint8_t* __restrict__ tail,
              size_t tail_bytes, uint64_t seed, unsigned long long* __restrict__ out2) {
  __shared__ uint64_t s0[256];
  __shared__ uint64_t s1[256];
  const size_t tid = threadIdx.x;
  const size_t gid = static_cast<size_t>(blockIdx.x) * 256u + tid;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  uint64_t a = 0, b = 0;
  for (size_t i = gid; i < n_words; i += stride) {
    const uint64_t v = words[i];
    a += hash_mix64(v ^ (i * 0x9e3779b97f4a7c15ULL + seed));
    b ^= hash_mix64((v + 0x517cc1b727220a95ULL) ^ (i * 0xbf58476d1ce4e5b9ULL));
  }
  if (gid == 0 && tail_bytes > 0) {
    uint64_t tv = 0;
    for (size_t j = 0; j < tail_bytes; ++j) tv |= static_cast<uint64_t>(tail[j]) << (j * 8);
    a += hash_mix64(tv ^ seed ^ 0xdeadbeefcafe1234ULL);
    b ^= hash_mix64(tv + 0x123456789abcdef0ULL);
  }
  s0[tid] = a;
  s1[tid] = b;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < static_cast<size_t>(off)) {
      s0[tid] += s0[tid + off];
      s1[tid] ^= s1[tid + off];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd(&out2[0], static_cast<unsigned long long>(s0[0]));
    atomicXor(&out2[1], static_cast<unsigned long long>(s1[0]));
  }
}

void hy4_hash128_dev(const void* data_d, size_t nbytes, uint64_t seed, uint64_t out_h[2], cudaStream_t st) {
  out_h[0] = seed;
  out_h[1] = seed ^ 0x9e3779b97f4a7c15ULL;
  if (!data_d || nbytes == 0) return;
  static thread_local DevBuf d_acc;
  if (d_acc.n < 16) d_acc.alloc(16);
  const unsigned long long init[2] = {static_cast<unsigned long long>(out_h[0]),
                                      static_cast<unsigned long long>(out_h[1])};
  CUDA_CHECK(cudaMemcpyAsync(d_acc.p, init, 16, cudaMemcpyHostToDevice, st));
  const size_t n_words = nbytes >> 3;
  const size_t tail_bytes = nbytes & 7u;
  const unsigned blocks = static_cast<unsigned>(std::min<size_t>(256, std::max<size_t>(1, (n_words + 1023) / 1024)));
  hash128_dev_k<<<blocks, 256, 0, st>>>(static_cast<const uint64_t*>(data_d), n_words,
                                        static_cast<const uint8_t*>(data_d) + (n_words << 3),
                                        tail_bytes, seed, d_acc.as<unsigned long long>());
  CUDA_CHECK(cudaMemcpyAsync(out_h, d_acc.p, 16, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
}

void hy4_transpose_hm_to_mh(const bf16* in_hm, bf16* out_mh, int H, int M, int D, cudaStream_t st) {
  if (H <= 0 || M <= 0 || D <= 0) return;
  transpose_hm_to_mh_k<<<dim3(M, H), 256, 0, st>>>(in_hm, out_mh, H, M, D);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_transpose_mh_to_hm(const bf16* in_mh, bf16* out_hm, int M, int H, int D, cudaStream_t st) {
  if (M <= 0 || H <= 0 || D <= 0) return;
  transpose_mh_to_hm_k<<<dim3(M, H), 256, 0, st>>>(in_mh, out_hm, M, H, D);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_split_kv_a_norm(const bf16* kv_a, const bf16* kv_a_norm_w, bf16* kv_c, bf16* k_pe,
                         int M, float rms_eps, cudaStream_t st) {
  if (M <= 0) return;
  split_kv_a_norm_k<<<M, 256, 0, st>>>(kv_a, kv_a_norm_w, kv_c, k_pe, rms_eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_concat2_batch(const bf16* a, int a_stride, const bf16* wa,
                               const bf16* b, int b_stride, const bf16* wb,
                               bf16* cat_2h, int M, int H, float rms_eps, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  rmsnorm_concat2_batch_k<<<dim3(2, M), 256, 0, st>>>(a, a_stride, wa, b, b_stride, wb, cat_2h, H, rms_eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_concat2(const bf16* a, const bf16* wa, const bf16* b, const bf16* wb,
                         bf16* cat_2h, int H, float rms_eps, cudaStream_t st) {
  hy4_rmsnorm_concat2_batch(a, H, wa, b, H, wb, cat_2h, 1, H, rms_eps, st);
}

void hy4_gated_residual_add_strided(bf16* dst, int dst_stride, const bf16* gate, const bf16* fused,
                                    int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  const size_t total = static_cast<size_t>(M) * H;
  gated_residual_add_strided_k<<<grid_1d(total), 256, 0, st>>>(dst, dst_stride, gate, fused, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_gated_residual_add(bf16* dst, const bf16* gate, const bf16* fused, int H, cudaStream_t st) {
  hy4_gated_residual_add_strided(dst, H, gate, fused, 1, H, st);
}

void hy4_dfly_fuse012_add(bf16* blocks, int S, int Q, int H, const bf16* gate0, const bf16* gate1,
                          const bf16* gate2, const bf16* fused, cudaStream_t st) {
  if (S <= 0 || Q <= 0 || H <= 0) return;
  const size_t total = static_cast<size_t>(S) * H;
  dfly_fuse012_add_k<<<grid_1d(total), 256, 0, st>>>(blocks, S, Q, H, gate0, gate1, gate2, fused);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_add_bf16_strided(const bf16* a, int a_stride, const bf16* b, int b_stride, bf16* out, int out_stride,
                          int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  const size_t total = static_cast<size_t>(M) * H;
  add_bf16_strided_k<<<grid_1d(total), 256, 0, st>>>(a, a_stride, b, b_stride, out, out_stride, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_argmax_f32(const float* logits, int V, int32_t* out_idx, cudaStream_t st) {
  if (V <= 0) return;
  argmax_f32_k<<<1, 512, 0, st>>>(logits, V, out_idx);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_dfly_confidence(const bf16* h, const bf16* w, const bf16* b, float* out_logit, int H, cudaStream_t st, int M) {
  if (M <= 0 || H <= 0) return;
  dfly_confidence_k<<<M, 256, 0, st>>>(h, w, b, out_logit, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_dfly_confidence_lc(const bf16* h, int h_stride, const bf16* lc_low, const bf16* w, const bf16* b,
                            float* out_logit, int H, int R, int M, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  dfly_confidence_lc_k<<<M, 256, 0, st>>>(h, h_stride, lc_low, w, b, out_logit, H, R);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_dfly_sample_draw(const int32_t* s_next, const float* s_mx, const float* s_sum,
                          const int32_t* s_idx, const float* s_val, const int32_t* s_fb,
                          const float* params_it, const float* params_top_p, const float* params_min_p,
                          const int32_t* params_top_k, const double* params_u,
                          int S, int NC, int step,
                          int32_t* argmax_out, float* out_mx, int32_t* out_argmax_id, int32_t* out_keep,
                          int32_t* out_ids, float* out_probs, cudaStream_t st) {
  if (S <= 0) return;
  HIVE_CHECK(NC == 64, "hy4_dfly_sample_draw: NC must be 64");
  hy4_dfly_sample_draw_k<<<S, 32, 0, st>>>(
      s_next, s_mx, s_sum, s_idx, s_val, s_fb,
      params_it, params_top_p, params_min_p, params_top_k, params_u,
      S, step, argmax_out, out_mx, out_argmax_id, out_keep, out_ids, out_probs);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
