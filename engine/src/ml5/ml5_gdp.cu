// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Gated DeltaProduct (GDP) linear attention kernels for Mistral Large 5:
//   - Causal depthwise conv1d (K=4 scalar register fast path, 0B stack) + SiLU on strided qkv_gate
//   - 4x Split-V Householder-3 gated delta rule recurrence on FP32 state S[H, v_dim=64, qk_dim=128]
//     (4 CTAs per head -> 96 CTAs Nano / 160 CTAs Flash, 4 rows/warp, low reg pressure, 0 spills)
//   - Mamba2 gated per-head RMSNorm (norm_before_gate = False): RMSNorm(x * silu(gate)) * w
#include "hive/ml5/ml5_kernels.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "hive/devbuf.h"
#include "hive/warp_reduce.cuh"

namespace hive::ml5 {

namespace {

__device__ __forceinline__ float siluf_dev(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf_dev(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_dev(float x) {
  return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

// Fast zero-stack scalar-register specialization for K_conv == 4 (all Mistral 5 Nano & Flash layers).
__global__ void gdp_conv1d_silu_k4_k(bf16* __restrict__ mixed_qkv,
                                     const bf16* __restrict__ conv_w,
                                     bf16* __restrict__ state,
                                     bf16* __restrict__ conv_snaps,
                                     int M, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)c * 4));
  const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
  const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
  const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
  bf16* st_row = state + (int64_t)c * 3;
  float b0 = bf2f(st_row[0]);
  float b1 = bf2f(st_row[1]);
  float b2 = bf2f(st_row[2]);

  for (int m = 0; m < M; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)m * qkv_stride + c]);
    const float acc = fmaf(cur, w3, fmaf(b2, w2, fmaf(b1, w1, b0 * w0)));
    mixed_qkv[(int64_t)m * qkv_stride + c] = f2bf(siluf_dev(acc));
    b0 = b1;
    b1 = b2;
    b2 = cur;
    if (conv_snaps && m + 1 < M) {
      bf16* snap_row = conv_snaps + ((int64_t)m * C + c) * 3;
      snap_row[0] = f2bf(b0);
      snap_row[1] = f2bf(b1);
      snap_row[2] = f2bf(b2);
    }
  }
  st_row[0] = f2bf(b0);
  st_row[1] = f2bf(b1);
  st_row[2] = f2bf(b2);
}

// 2D-parallel depthwise conv1d (K=4) + SiLU for long prefills (M >= 64, conv_snaps == nullptr).
// Step 1 saves the 3-row halo before every 64-row tile (and updates conv_state with the final 3 rows).
// Step 2 processes all (channel, tile) pairs in parallel — bit-exact against the sequential kernel!
constexpr int kConvTileM = 64;

// Vectorized uint4 (8x BF16 = 16B) 2D-parallel depthwise conv1d (K=4) + SiLU for C % 8 == 0 and qkv_stride % 8 == 0.
__global__ void gdp_conv1d_save_halo_vec8_k(const bf16* __restrict__ mixed_qkv,
                                            bf16* __restrict__ conv_state,
                                            bf16* __restrict__ halo,
                                            int M, int C, int qkv_stride, int n_tiles) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = blockIdx.y;
  const int C8 = C >> 3;
  if (c8 >= C8 || tile >= n_tiles) return;
  const int qs8 = qkv_stride >> 3;
  uint4* h_base = reinterpret_cast<uint4*>(halo) + (int64_t)tile * 3 * C8;
  if (tile == 0) {
    const int c = c8 << 3;
    __align__(16) bf16 t0[8], t1[8], t2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const bf16* st_row = conv_state + (int64_t)(c + j) * 3;
      t0[j] = st_row[0]; t1[j] = st_row[1]; t2[j] = st_row[2];
    }
    h_base[0 * C8 + c8] = *reinterpret_cast<const uint4*>(t0);
    h_base[1 * C8 + c8] = *reinterpret_cast<const uint4*>(t1);
    h_base[2 * C8 + c8] = *reinterpret_cast<const uint4*>(t2);
  } else {
    const int m0 = tile * kConvTileM;
    const uint4* src = reinterpret_cast<const uint4*>(mixed_qkv);
    h_base[0 * C8 + c8] = __ldg(src + (int64_t)(m0 - 3) * qs8 + c8);
    h_base[1 * C8 + c8] = __ldg(src + (int64_t)(m0 - 2) * qs8 + c8);
    h_base[2 * C8 + c8] = __ldg(src + (int64_t)(m0 - 1) * qs8 + c8);
  }
  if (tile == n_tiles - 1) {
    const uint4* src = reinterpret_cast<const uint4*>(mixed_qkv);
    const uint4 u0 = __ldg(src + (int64_t)(M - 3) * qs8 + c8);
    const uint4 u1 = __ldg(src + (int64_t)(M - 2) * qs8 + c8);
    const uint4 u2 = __ldg(src + (int64_t)(M - 1) * qs8 + c8);
    const bf16* p0 = reinterpret_cast<const bf16*>(&u0);
    const bf16* p1 = reinterpret_cast<const bf16*>(&u1);
    const bf16* p2 = reinterpret_cast<const bf16*>(&u2);
    const int c = c8 << 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      bf16* st_row = conv_state + (int64_t)(c + j) * 3;
      st_row[0] = p0[j]; st_row[1] = p1[j]; st_row[2] = p2[j];
    }
  }
}

__global__ void __launch_bounds__(256)
gdp_conv1d_silu_2d_k4_vec8_k(bf16* __restrict__ mixed_qkv,
                             const bf16* __restrict__ conv_w,
                             const bf16* __restrict__ halo,
                             int M, int C, int qkv_stride) {
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = blockIdx.y;
  const int C8 = C >> 3;
  if (c8 >= C8) return;
  const int qs8 = qkv_stride >> 3;
  const int m0 = tile * kConvTileM;
  const int m1 = min(M, m0 + kConvTileM);
  const int c = c8 << 3;

  float w0[8], w1[8], w2[8], w3[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)(c + j) * 4));
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    w0[j] = fa.x; w1[j] = fa.y; w2[j] = fb.x; w3[j] = fb.y;
  }

  auto unpack8 = [](uint4 v, float (&o)[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
    o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
  };
  const uint4* h_base = reinterpret_cast<const uint4*>(halo) + (int64_t)tile * 3 * C8;
  float b0[8], b1[8], b2[8];
  unpack8(__ldg(h_base + 0 * C8 + c8), b0);
  unpack8(__ldg(h_base + 1 * C8 + c8), b1);
  unpack8(__ldg(h_base + 2 * C8 + c8), b2);

  uint4* qkv8 = reinterpret_cast<uint4*>(mixed_qkv);
  for (int m = m0; m < m1; ++m) {
    const int64_t off = (int64_t)m * qs8 + c8;
    float cur[8], res[8];
    unpack8(qkv8[off], cur);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float acc = fmaf(cur[j], w3[j], fmaf(b2[j], w2[j], fmaf(b1[j], w1[j], b0[j] * w0[j])));
      res[j] = siluf_dev(acc);
      b0[j] = b1[j]; b1[j] = b2[j]; b2[j] = cur[j];
    }
    const __nv_bfloat162 r0 = __floats2bfloat162_rn(res[0], res[1]);
    const __nv_bfloat162 r1 = __floats2bfloat162_rn(res[2], res[3]);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(res[4], res[5]);
    const __nv_bfloat162 r3 = __floats2bfloat162_rn(res[6], res[7]);
    qkv8[off] = make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                           *reinterpret_cast<const uint32_t*>(&r1),
                           *reinterpret_cast<const uint32_t*>(&r2),
                           *reinterpret_cast<const uint32_t*>(&r3));
  }
}

// Vectorized 2D-parallel depthwise conv1d (K=4) + SiLU for C % 4 == 0 and qkv_stride % 4 == 0:
//   Stores halo as [tile, 3, C] so every global read/write is 100% coalesced uint2 (4x bf16 = 8B)!
__global__ void gdp_conv1d_save_halo_vec4_k(const bf16* __restrict__ mixed_qkv,
                                            bf16* __restrict__ conv_state,
                                            bf16* __restrict__ halo,
                                            int M, int C, int qkv_stride, int n_tiles) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = blockIdx.y;
  const int C4 = C >> 2;
  if (c4 >= C4 || tile >= n_tiles) return;
  const int qs4 = qkv_stride >> 2;
  uint2* h_base = reinterpret_cast<uint2*>(halo) + (int64_t)tile * 3 * C4;
  if (tile == 0) {
    const int c = c4 << 2;
    bf16 t0[4], t1[4], t2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bf16* st_row = conv_state + (int64_t)(c + j) * 3;
      t0[j] = st_row[0]; t1[j] = st_row[1]; t2[j] = st_row[2];
    }
    h_base[0 * C4 + c4] = *reinterpret_cast<const uint2*>(t0);
    h_base[1 * C4 + c4] = *reinterpret_cast<const uint2*>(t1);
    h_base[2 * C4 + c4] = *reinterpret_cast<const uint2*>(t2);
  } else {
    const int m0 = tile * kConvTileM;
    const uint2* src = reinterpret_cast<const uint2*>(mixed_qkv);
    h_base[0 * C4 + c4] = __ldg(src + (int64_t)(m0 - 3) * qs4 + c4);
    h_base[1 * C4 + c4] = __ldg(src + (int64_t)(m0 - 2) * qs4 + c4);
    h_base[2 * C4 + c4] = __ldg(src + (int64_t)(m0 - 1) * qs4 + c4);
  }
  if (tile == n_tiles - 1) {
    const uint2* src = reinterpret_cast<const uint2*>(mixed_qkv);
    const uint2 u0 = __ldg(src + (int64_t)(M - 3) * qs4 + c4);
    const uint2 u1 = __ldg(src + (int64_t)(M - 2) * qs4 + c4);
    const uint2 u2 = __ldg(src + (int64_t)(M - 1) * qs4 + c4);
    const bf16* p0 = reinterpret_cast<const bf16*>(&u0);
    const bf16* p1 = reinterpret_cast<const bf16*>(&u1);
    const bf16* p2 = reinterpret_cast<const bf16*>(&u2);
    const int c = c4 << 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      bf16* st_row = conv_state + (int64_t)(c + j) * 3;
      st_row[0] = p0[j]; st_row[1] = p1[j]; st_row[2] = p2[j];
    }
  }
}

__global__ void __launch_bounds__(256)
gdp_conv1d_silu_2d_k4_vec4_k(bf16* __restrict__ mixed_qkv,
                             const bf16* __restrict__ conv_w,
                             const bf16* __restrict__ halo,
                             int M, int C, int qkv_stride) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = blockIdx.y;
  const int C4 = C >> 2;
  if (c4 >= C4) return;
  const int qs4 = qkv_stride >> 2;
  const int m0 = tile * kConvTileM;
  const int m1 = min(M, m0 + kConvTileM);
  const int c = c4 << 2;

  float w0[4], w1[4], w2[4], w3[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)(c + j) * 4));
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    w0[j] = fa.x; w1[j] = fa.y; w2[j] = fb.x; w3[j] = fb.y;
  }

  const uint2* h_base = reinterpret_cast<const uint2*>(halo) + (int64_t)tile * 3 * C4;
  auto unpack4 = [](uint2 v, float (&o)[4]) {
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    o[0] = fa.x; o[1] = fa.y; o[2] = fb.x; o[3] = fb.y;
  };
  float b0[4], b1[4], b2[4];
  unpack4(__ldg(h_base + 0 * C4 + c4), b0);
  unpack4(__ldg(h_base + 1 * C4 + c4), b1);
  unpack4(__ldg(h_base + 2 * C4 + c4), b2);

  uint2* qkv4 = reinterpret_cast<uint2*>(mixed_qkv);
  for (int m = m0; m < m1; ++m) {
    const int64_t off = (int64_t)m * qs4 + c4;
    float cur[4], res[4];
    unpack4(qkv4[off], cur);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float acc = fmaf(cur[j], w3[j], fmaf(b2[j], w2[j], fmaf(b1[j], w1[j], b0[j] * w0[j])));
      res[j] = siluf_dev(acc);
      b0[j] = b1[j]; b1[j] = b2[j]; b2[j] = cur[j];
    }
    const __nv_bfloat162 r0 = __floats2bfloat162_rn(res[0], res[1]);
    const __nv_bfloat162 r1 = __floats2bfloat162_rn(res[2], res[3]);
    qkv4[off] = make_uint2(*reinterpret_cast<const uint32_t*>(&r0),
                           *reinterpret_cast<const uint32_t*>(&r1));
  }
}

__global__ void gdp_conv1d_save_halo_k(const bf16* __restrict__ mixed_qkv,
                                       bf16* __restrict__ conv_state,
                                       bf16* __restrict__ halo,
                                       int M, int C, int qkv_stride, int n_tiles) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = blockIdx.y;
  if (c >= C || tile >= n_tiles) return;
  bf16* hdst = halo + ((int64_t)tile * C + c) * 3;
  if (tile == 0) {
    const bf16* st_row = conv_state + (int64_t)c * 3;
    hdst[0] = st_row[0];
    hdst[1] = st_row[1];
    hdst[2] = st_row[2];
  } else {
    const int m0 = tile * kConvTileM;
    hdst[0] = mixed_qkv[(int64_t)(m0 - 3) * qkv_stride + c];
    hdst[1] = mixed_qkv[(int64_t)(m0 - 2) * qkv_stride + c];
    hdst[2] = mixed_qkv[(int64_t)(m0 - 1) * qkv_stride + c];
  }
  if (tile == n_tiles - 1) {
    bf16* st_row = conv_state + (int64_t)c * 3;
    st_row[0] = mixed_qkv[(int64_t)(M - 3) * qkv_stride + c];
    st_row[1] = mixed_qkv[(int64_t)(M - 2) * qkv_stride + c];
    st_row[2] = mixed_qkv[(int64_t)(M - 1) * qkv_stride + c];
  }
}

__global__ void gdp_conv1d_silu_2d_k4_k(bf16* __restrict__ mixed_qkv,
                                        const bf16* __restrict__ conv_w,
                                        const bf16* __restrict__ halo,
                                        int M, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int tile = blockIdx.y;
  if (c >= C) return;
  const int m0 = tile * kConvTileM;
  const int m1 = min(M, m0 + kConvTileM);
  const bf16* wr = conv_w + (int64_t)c * 4;
  const float w0 = bf2f(wr[0]);
  const float w1 = bf2f(wr[1]);
  const float w2 = bf2f(wr[2]);
  const float w3 = bf2f(wr[3]);
  const bf16* hsrc = halo + ((int64_t)tile * C + c) * 3;
  float b0 = bf2f(hsrc[0]);
  float b1 = bf2f(hsrc[1]);
  float b2 = bf2f(hsrc[2]);

  for (int m = m0; m < m1; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)m * qkv_stride + c]);
    const float acc = fmaf(cur, w3, fmaf(b2, w2, fmaf(b1, w1, b0 * w0)));
    mixed_qkv[(int64_t)m * qkv_stride + c] = f2bf(siluf_dev(acc));
    b0 = b1;
    b1 = b2;
    b2 = cur;
  }
}

__global__ void gdp_conv1d_silu_batch_k4_k(bf16* __restrict__ mixed_qkv,
                                           const bf16* __restrict__ conv_w,
                                           bf16* const* __restrict__ state_ptrs,
                                           int B, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= C || b >= B) return;
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)c * 4));
  const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
  const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
  bf16* st_row = state_ptrs[b] + (int64_t)c * 3;
  const float b0 = bf2f(st_row[0]);
  const float b1 = bf2f(st_row[1]);
  const float b2 = bf2f(st_row[2]);
  const float cur = bf2f(mixed_qkv[(int64_t)b * qkv_stride + c]);
  const float acc = fmaf(cur, w23.y, fmaf(b2, w23.x, fmaf(b1, w01.y, b0 * w01.x)));
  mixed_qkv[(int64_t)b * qkv_stride + c] = f2bf(siluf_dev(acc));
  st_row[0] = f2bf(b1);
  st_row[1] = f2bf(b2);
  st_row[2] = f2bf(cur);
}

__global__ void gdp_conv1d_silu_k(bf16* __restrict__ mixed_qkv,
                                  const bf16* __restrict__ conv_w,
                                  bf16* __restrict__ state,
                                  bf16* __restrict__ conv_snaps,
                                  int M, int C, int qkv_stride, int K_conv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int S = K_conv - 1;
  float w[8], buf[8];
  for (int k = 0; k < K_conv; ++k) w[k] = bf2f(conv_w[(int64_t)c * K_conv + k]);
  bf16* st_row = state + (int64_t)c * S;
  for (int s = 0; s < S; ++s) buf[s] = bf2f(st_row[s]);

  for (int m = 0; m < M; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)m * qkv_stride + c]);
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc = fmaf(buf[s], w[s], acc);
    acc = fmaf(cur, w[S], acc);
    mixed_qkv[(int64_t)m * qkv_stride + c] = f2bf(siluf_dev(acc));
    for (int s = 0; s + 1 < S; ++s) buf[s] = buf[s + 1];
    if (S > 0) buf[S - 1] = cur;
    if (conv_snaps) {
      bf16* snap_row = conv_snaps + ((int64_t)m * C + c) * S;
      for (int s = 0; s < S; ++s) snap_row[s] = f2bf(buf[s]);
    }
  }
  for (int s = 0; s < S; ++s) st_row[s] = f2bf(buf[s]);
}

__global__ void gdp_conv1d_silu_batch_k(bf16* __restrict__ mixed_qkv,
                                        const bf16* __restrict__ conv_w,
                                        bf16* const* __restrict__ state_ptrs,
                                        int B, int C, int qkv_stride, int K_conv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= C || b >= B) return;
  const int S = K_conv - 1;
  bf16* st_row = state_ptrs[b] + (int64_t)c * S;
  float acc = 0.0f;
  float buf[8];
  for (int s = 0; s < S; ++s) {
    buf[s] = bf2f(st_row[s]);
    acc = fmaf(buf[s], bf2f(conv_w[(int64_t)c * K_conv + s]), acc);
  }
  const float cur = bf2f(mixed_qkv[(int64_t)b * qkv_stride + c]);
  acc = fmaf(cur, bf2f(conv_w[(int64_t)c * K_conv + S]), acc);
  mixed_qkv[(int64_t)b * qkv_stride + c] = f2bf(siluf_dev(acc));
  for (int s = 0; s + 1 < S; ++s) st_row[s] = f2bf(buf[s + 1]);
  if (S > 0) st_row[S - 1] = f2bf(cur);
}

__global__ void gdp_conv1d_silu_multi_k4_k(bf16* __restrict__ mixed_qkv,
                                           const bf16* __restrict__ conv_w,
                                           bf16* const* __restrict__ state_ptrs,
                                           bf16* const* __restrict__ snap_ptrs,
                                           const int32_t* __restrict__ row_off_d,
                                           const int32_t* __restrict__ row_m_d,
                                           int S, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y;
  if (c >= C || s >= S) return;
  const int r0 = row_off_d[s];
  const int M = row_m_d[s];
  const uint2 wv = __ldg(reinterpret_cast<const uint2*>(conv_w + (int64_t)c * 4));
  const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
  const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
  const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
  bf16* st_row = state_ptrs[s] + (int64_t)c * 3;
  bf16* snaps = snap_ptrs ? snap_ptrs[s] : nullptr;
  float b0 = bf2f(st_row[0]);
  float b1 = bf2f(st_row[1]);
  float b2 = bf2f(st_row[2]);

  for (int m = 0; m < M; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)(r0 + m) * qkv_stride + c]);
    const float acc = fmaf(cur, w3, fmaf(b2, w2, fmaf(b1, w1, b0 * w0)));
    mixed_qkv[(int64_t)(r0 + m) * qkv_stride + c] = f2bf(siluf_dev(acc));
    b0 = b1;
    b1 = b2;
    b2 = cur;
    if (snaps && m + 1 < M) {
      bf16* snap_row = snaps + ((int64_t)m * C + c) * 3;
      snap_row[0] = f2bf(b0);
      snap_row[1] = f2bf(b1);
      snap_row[2] = f2bf(b2);
    }
  }
  st_row[0] = f2bf(b0);
  st_row[1] = f2bf(b1);
  st_row[2] = f2bf(b2);
}

// 8x Split-V Gated DeltaProduct recurrence kernel:
//   Grid: (H * 8, B_or_S). Each CTA handles 8 rows of v_dim=64 for one head h = blockIdx.x >> 3,
//   v_block = (blockIdx.x & 7) * 8. Block = 128 threads (4 warps, 2 rows/warp, 4 cols/lane).
//   Only 8 state floats/thread (S[2][4]) -> ~32 regs, 0 spills, 192 CTAs (Nano) / 320 CTAs (Flash) -> 100% SM fill!
//   MODE: 0 = single seq (M steps), 1 = batched 1-token (B seqs), 2 = batched multi-step verify (S seqs).
template <int MODE>
__global__ void __launch_bounds__(128)
gdp_recur_splitv_k(const bf16* __restrict__ mixed_qkv,
                   int qkv_stride,
                   const bf16* __restrict__ decay_beta,
                   const float* __restrict__ A_log,
                   const float* __restrict__ dt_bias,
                   bool has_lower_bound, float lower_bound,
                   float* __restrict__ single_state,
                   float* __restrict__ ssm_snaps,
                   float* const* __restrict__ batch_states,
                   float* const* __restrict__ batch_snaps,
                   const int32_t* __restrict__ row_off_d,
                   const int32_t* __restrict__ row_m_d,
                   bf16* __restrict__ out,
                   int M_or_B, int H, int num_hh) {
  constexpr int QK = 128;
  constexpr int VD = 64;
  constexpr int V_TILE = 8;
  constexpr int WARPS = 4;
  constexpr int ROWS_PER_WARP = V_TILE / WARPS;  // 2
  constexpr float kEps = 1e-6f;
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

  const int h = blockIdx.x >> 3;
  const int v_blk = (blockIdx.x & 7) * V_TILE;
  const int b = (MODE != 0) ? blockIdx.y : 0;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v0 = v_blk + warp * ROWS_PER_WARP;

  float* state_base = (MODE != 0) ? batch_states[b] : single_state;
  float* sh = state_base + (int64_t)h * VD * QK;
  float* snaps = (MODE == 0) ? ssm_snaps : ((MODE == 2 && batch_snaps) ? batch_snaps[b] : nullptr);

  float S[ROWS_PER_WARP][4];
  #pragma unroll
  for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
    const float* srow = sh + (v0 + rv) * QK + lane * 4;
    const float4 v4 = *reinterpret_cast<const float4*>(srow);
    S[rv][0] = v4.x;
    S[rv][1] = v4.y;
    S[rv][2] = v4.z;
    S[rv][3] = v4.w;
  }

  const int q_dim = H * QK;
  const int k_dim = H * num_hh * QK;
  const int db_stride = H * (1 + num_hh);
  const float neg_exp_a = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  const int t_start = (MODE == 0) ? 0 : ((MODE == 1) ? b : row_off_d[b]);
  const int t_end = (MODE == 0) ? M_or_B : ((MODE == 1) ? (b + 1) : (t_start + row_m_d[b]));

  for (int t = t_start; t < t_end; ++t) {
    const bf16* row_qkv = mixed_qkv + (int64_t)t * qkv_stride;
    const bf16* row_db = decay_beta + (int64_t)t * db_stride;

    float log_g = neg_exp_a * softplusf_dev(bf2f(row_db[h]) + bias_h);
    if (has_lower_bound && log_g < lower_bound) log_g = lower_bound;
    const float decay_fac = expf(log_g);
    #pragma unroll
    for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
      S[rv][0] *= decay_fac;
      S[rv][1] *= decay_fac;
      S[rv][2] *= decay_fac;
      S[rv][3] *= decay_fac;
    }

    for (int r = 0; r < num_hh; ++r) {
      const bf16* k_ptr = row_qkv + q_dim + ((int64_t)h * num_hh + r) * QK + lane * 4;
      const uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(k_ptr));
      float k0 = __uint_as_float(k_raw.x << 16);
      float k1 = __uint_as_float(k_raw.x & 0xFFFF0000u);
      float k2 = __uint_as_float(k_raw.y << 16);
      float k3 = __uint_as_float(k_raw.y & 0xFFFF0000u);
      float kn2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) kn2 += __shfl_xor_sync(0xFFFFFFFFu, kn2, d);
      const float k_inv = rsqrtf(kn2 + kEps);
      k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

      const float beta = sigmoidf_dev(bf2f(row_db[H + h * num_hh + r]));
      const bf16* v_ptr = row_qkv + q_dim + k_dim + ((int64_t)h * num_hh + r) * VD;

      #pragma unroll
      for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
        float vp = fmaf(S[rv][0], k0, fmaf(S[rv][1], k1, fmaf(S[rv][2], k2, S[rv][3] * k3)));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) vp += __shfl_xor_sync(0xFFFFFFFFu, vp, d);
        const float delta = beta * (bf2f(v_ptr[v0 + rv]) - vp);
        S[rv][0] = fmaf(delta, k0, S[rv][0]);
        S[rv][1] = fmaf(delta, k1, S[rv][1]);
        S[rv][2] = fmaf(delta, k2, S[rv][2]);
        S[rv][3] = fmaf(delta, k3, S[rv][3]);
      }
    }

    const bf16* q_ptr = row_qkv + (int64_t)h * QK + lane * 4;
    const uint2 q_raw = __ldg(reinterpret_cast<const uint2*>(q_ptr));
    float q0 = __uint_as_float(q_raw.x << 16);
    float q1 = __uint_as_float(q_raw.x & 0xFFFF0000u);
    float q2 = __uint_as_float(q_raw.y << 16);
    float q3 = __uint_as_float(q_raw.y & 0xFFFF0000u);
    float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) qn2 += __shfl_xor_sync(0xFFFFFFFFu, qn2, d);
    const float q_inv = rsqrtf(qn2 + kEps) * kScale;
    q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

    bf16* o_ptr = out + (int64_t)t * H * VD + (int64_t)h * VD;
    #pragma unroll
    for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
      float ov = fmaf(S[rv][0], q0, fmaf(S[rv][1], q1, fmaf(S[rv][2], q2, S[rv][3] * q3)));
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, d);
      if (lane == 0) o_ptr[v0 + rv] = f2bf(ov);
    }

    if constexpr (MODE != 1) {
      if (snaps && (t + 1 < t_end)) {
        const int snap_idx = t - t_start;
        float* snap_h = snaps + ((int64_t)snap_idx * H + h) * VD * QK;
        #pragma unroll
        for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
          float* srow = snap_h + (v0 + rv) * QK + lane * 4;
          *reinterpret_cast<float4*>(srow) = make_float4(S[rv][0], S[rv][1], S[rv][2], S[rv][3]);
        }
      }
    }
  }

  #pragma unroll
  for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
    float* srow = sh + (v0 + rv) * QK + lane * 4;
    *reinterpret_cast<float4*>(srow) = make_float4(S[rv][0], S[rv][1], S[rv][2], S[rv][3]);
  }
}

// Vectorized __nv_bfloat162 per-head gated RMSNorm specialization for v_dim == 64 (1 warp = 32 x bfloat162 = 64 elems).
__global__ void gdp_o_norm_v64_vec2_k(const bf16* __restrict__ x, const bf16* __restrict__ gate,
                                      int gate_stride, const bf16* __restrict__ weight, float eps,
                                      int M, int H, bf16* __restrict__ out) {
  const int mh = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (mh >= M * H) return;
  const int m = mh / H;
  const int h = mh - m * H;
  const __nv_bfloat162 xv = __ldg(reinterpret_cast<const __nv_bfloat162*>(x + (int64_t)mh * 64) + lane);
  const __nv_bfloat162 gv = __ldg(reinterpret_cast<const __nv_bfloat162*>(gate + (int64_t)m * gate_stride + (int64_t)h * 64) + lane);
  const float2 xf = __bfloat1622float2(xv);
  const float2 gf = __bfloat1622float2(gv);
  const float y0 = xf.x * siluf_dev(gf.x);
  const float y1 = xf.y * siluf_dev(gf.y);
  float sum2 = fmaf(y0, y0, y1 * y1);
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) sum2 += __shfl_xor_sync(0xFFFFFFFFu, sum2, d);
  const float rstd = rsqrtf(sum2 * (1.0f / 64.0f) + eps);
  const float2 wf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(weight + h * 64) + lane));
  reinterpret_cast<__nv_bfloat162*>(out + (int64_t)mh * 64)[lane] =
      __floats2bfloat162_rn(y0 * rstd * wf.x, y1 * rstd * wf.y);
}

__global__ void gdp_o_norm_k(const bf16* __restrict__ x, const bf16* __restrict__ gate,
                             int gate_stride, const bf16* __restrict__ weight, float eps,
                             int M, int H, int v_dim, bf16* __restrict__ out) {
  const int mh = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane = threadIdx.x & 31;
  if (mh >= M * H) return;
  const int m = mh / H;
  const int h = mh - m * H;
  const int64_t xbase = (int64_t)mh * v_dim;
  const int64_t gbase = (int64_t)m * gate_stride + (int64_t)h * v_dim;
  const int wbase = h * v_dim;

  float y0 = bf2f(x[xbase + lane]) * siluf_dev(bf2f(gate[gbase + lane]));
  float y1 = (lane + 32 < v_dim)
                 ? (bf2f(x[xbase + lane + 32]) * siluf_dev(bf2f(gate[gbase + lane + 32])))
                 : 0.0f;
  float sum2 = y0 * y0 + y1 * y1;
  for (int d = 16; d > 0; d >>= 1) sum2 += __shfl_xor_sync(0xFFFFFFFFu, sum2, d);
  const float rstd = rsqrtf(sum2 / (float)v_dim + eps);

  out[xbase + lane] = f2bf(y0 * rstd * bf2f(weight[wbase + lane]));
  if (lane + 32 < v_dim) {
    out[xbase + lane + 32] = f2bf(y1 * rstd * bf2f(weight[wbase + lane + 32]));
  }
}

// ---- Chunkwise WY Parallel TF32 Tensor Core GDP Prefill (num_hh == 3, QK == 128, VD == 64) ----------
// Exact algebraic equivalence to 3-Householder Gated DeltaProduct recurrence:
//   Unrolls BT=16 tokens into L=48 single-Householder steps per chunk with cumulative log-decay G[i] <= 0.
//   1) gdp_wy_prep_k:  parallel across (NC chunks x H heads) -> K_norm, T=(I+A)^-1, U_w, W_w, G_cum.
//   2) gdp_wy_recur_k: 4x VD-split (H*4 CTAs) register-resident S[16,128] + TF32 mma.m16n8k8 over NC chunks.
//   3) gdp_wy_out_k:   parallel across (NC chunks x H heads) -> inter-chunk + intra-chunk output O[M, H, 64].
constexpr int kWyBt = 16;
constexpr int kWyL = kWyBt * 3;  // 48 Householder steps per chunk
constexpr int kWyQk = 128;
constexpr int kWyVd = 64;

__device__ __forceinline__ void mma_tf32_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128)
gdp_wy_prep_k(const bf16* __restrict__ mixed_qkv, int qkv_stride,
              const bf16* __restrict__ decay_beta,
              const float* __restrict__ A_log, const float* __restrict__ dt_bias,
              bool has_lower_bound, float lower_bound,
              int M, int H, int NC,
              float* __restrict__ k_norm_out,  // [H, NC, 48, 128]
              float* __restrict__ w_w_out,     // [H, NC, 48, 128]
              float* __restrict__ u_w_out,     // [H, NC, 48, 64]
              float* __restrict__ g_cum_out) { // [H, NC, 48]
  constexpr float kEps = 1e-6f;
  const int c = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int t0 = c * kWyBt;
  const int nt = min(kWyBt, M - t0);
  const int nL = nt * 3;
  const int q_dim = H * kWyQk;
  const int k_dim = H * 3 * kWyQk;
  const int db_stride = H * 4;
  const float neg_exp_a = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  __shared__ float sK[kWyL][kWyQk];     // 24,576 B
  __shared__ float sV[kWyL][kWyVd];     // 12,288 B
  __shared__ float sA[kWyL][kWyL + 1];  //  9,408 B (T = (I+A)^-1 computed in place)
  __shared__ float sG[kWyL];
  __shared__ float sBeta[kWyL];
  __shared__ float sTmp[kWyL];

  // 1. Cumulative log-decay across the 16 tokens in this chunk
  if (tid == 0) {
    float acc = 0.0f;
    for (int t = 0; t < kWyBt; ++t) {
      if (t < nt) {
        const bf16* row_db = decay_beta + (int64_t)(t0 + t) * db_stride;
        float lg = neg_exp_a * softplusf_dev(bf2f(row_db[h]) + bias_h);
        if (has_lower_bound && lg < lower_bound) lg = lower_bound;
        acc += lg;
      }
      sG[t * 3 + 0] = acc;
      sG[t * 3 + 1] = acc;
      sG[t * 3 + 2] = acc;
    }
  }
  if (tid < kWyL) {
    const int t = tid / 3;
    const int r = tid - t * 3;
    if (t < nt) {
      const bf16* row_db = decay_beta + (int64_t)(t0 + t) * db_stride;
      sBeta[tid] = sigmoidf_dev(bf2f(row_db[H + h * 3 + r]));
    } else {
      sBeta[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int64_t hc = (int64_t)h * NC + c;
  if (tid < kWyL) g_cum_out[hc * kWyL + tid] = sG[tid];

  // 2. Load & normalize K[48, 128] and load V[48, 64]
  for (int i = warp; i < kWyL; i += 4) {
    const int t = i / 3;
    const int r = i - t * 3;
    if (t < nt) {
      const bf16* row_qkv = mixed_qkv + (int64_t)(t0 + t) * qkv_stride;
      const bf16* k_ptr = row_qkv + q_dim + ((int64_t)h * 3 + r) * kWyQk + lane * 4;
      const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k_ptr));
      float k0 = __uint_as_float(kr.x << 16);
      float k1 = __uint_as_float(kr.x & 0xFFFF0000u);
      float k2 = __uint_as_float(kr.y << 16);
      float k3 = __uint_as_float(kr.y & 0xFFFF0000u);
      float kn2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) kn2 += __shfl_xor_sync(0xFFFFFFFFu, kn2, d);
      const float k_inv = rsqrtf(kn2 + kEps);
      k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;
      *reinterpret_cast<float4*>(&sK[i][lane * 4]) = make_float4(k0, k1, k2, k3);
      *reinterpret_cast<float4*>(k_norm_out + (hc * kWyL + i) * kWyQk + lane * 4) = make_float4(k0, k1, k2, k3);

      const bf16* v_ptr = row_qkv + q_dim + k_dim + ((int64_t)h * 3 + r) * kWyVd;
      sV[i][lane] = bf2f(v_ptr[lane]);
      sV[i][lane + 32] = bf2f(v_ptr[lane + 32]);
    } else {
      *reinterpret_cast<float4*>(&sK[i][lane * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<float4*>(k_norm_out + (hc * kWyL + i) * kWyQk + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      sV[i][lane] = 0.0f;
      sV[i][lane + 32] = 0.0f;
    }
  }
  __syncthreads();

  // 3. Strictly lower-triangular A[i, j] = beta[i] * exp(G[i] - G[j]) * dot(K[i], K[j]) for j < i < nL
  for (int idx = tid; idx < kWyL * kWyL; idx += 128) {
    const int i = idx / kWyL;
    const int j = idx - i * kWyL;
    if (i < nL && j < i) {
      float dot = 0.0f;
      #pragma unroll 4
      for (int d = 0; d < kWyQk; d += 4) {
        const float4 a4 = *reinterpret_cast<const float4*>(&sK[i][d]);
        const float4 b4 = *reinterpret_cast<const float4*>(&sK[j][d]);
        dot = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, fmaf(a4.z, b4.z, fmaf(a4.w, b4.w, dot))));
      }
      sA[i][j] = sBeta[i] * expf(sG[i] - sG[j]) * dot;
    } else {
      sA[i][j] = (i == j) ? 1.0f : 0.0f;
    }
  }
  __syncthreads();

  // 4. Unit lower-triangular inverse T = (I + A)^-1 in place (row by row, all j < i in parallel).
  //    Stage new row in sTmp before committing to sA[i] so warp 0 and warp 1 never race on sA[i][m].
  for (int i = 1; i < nL; ++i) {
    if (tid < i) {
      const int j = tid;
      float acc = -sA[i][j];
      for (int m = j + 1; m < i; ++m) {
        acc = fmaf(-sA[i][m], sA[m][j], acc);
      }
      sTmp[j] = acc;
    }
    __syncthreads();
    if (tid < i) sA[i][tid] = sTmp[tid];
    __syncthreads();
  }

  // 5. Scale V and K into U_raw / W_raw in place in sV / sK, then compute U_w = T @ U_raw and W_w = T @ W_raw
  for (int i = 0; i < kWyL; ++i) {
    const float bi = sBeta[i];
    const float bgi = bi * expf(sG[i]);
    sK[i][tid] *= bgi;
    if (tid < kWyVd) sV[i][tid] *= bi;
  }
  __syncthreads();

  // U_w [48, 64]: 128 threads cover 2 rows per step (64 cols each)
  for (int i = 0; i < kWyL; ++i) {
    if (tid < kWyVd) {
      float acc = 0.0f;
      if (i < nL) {
        for (int j = 0; j <= i; ++j) acc = fmaf(sA[i][j], sV[j][tid], acc);
      }
      u_w_out[(hc * kWyL + i) * kWyVd + tid] = acc;
    }
    // W_w [48, 128]: all 128 threads compute 128 cols
    float wacc = 0.0f;
    if (i < nL) {
      for (int j = 0; j <= i; ++j) wacc = fmaf(sA[i][j], sK[j][tid], wacc);
    }
    w_w_out[(hc * kWyL + i) * kWyQk + tid] = wacc;
  }
}

// Stage 2: Inter-chunk state recurrence with register-resident S_sub[16, 128] + SM120 TF32 Tensor Core.
// Grid: (H, 4) = 96 CTAs (each owns 16 rows of VD=64 -> independent across VD!).
__global__ void __launch_bounds__(128, 2)
gdp_wy_recur_k(const float* __restrict__ k_norm,  // [H, NC, 48, 128]
               const float* __restrict__ w_w,     // [H, NC, 48, 128]
               float* __restrict__ u_w_io,        // [H, NC, 48, 64] -> overwritten in place with V_new
               const float* __restrict__ g_cum,   // [H, NC, 48]
               float* __restrict__ s_hist,        // [H, NC, 64, 128]
               float* __restrict__ ssm_state,     // [H, 64, 128]
               int H, int NC) {
  constexpr int kSCol = kWyQk + 4;  // 132 floats (16B aligned, avoids 32-bank conflict)
  const int h = blockIdx.x;
  const int v_blk = blockIdx.y;  // 0..3 -> 16 rows of VD
  const int v0 = v_blk * 16;
  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3 -> owns 32 cols of QK (4 x n8)
  const int lane = tid & 31;
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3

  __shared__ __align__(16) float sS[16][kSCol];       //  8,448 B
  __shared__ __align__(16) float sW[kWyL][kSCol];     // 25,344 B (reused for W_w then K_decay)
  __shared__ __align__(16) float sVnew[kWyL][16 + 4]; //  3,840 B

  // Load initial S[h, v0..v0+15, 0..127] into warp registers S_reg[4][4] (16 floats/thread)
  float* st_h = ssm_state + (int64_t)h * kWyVd * kWyQk;
  float S_reg[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = warp * 32 + nt * 8 + t * 2;
    S_reg[nt][0] = st_h[(v0 + g) * kWyQk + col0];
    S_reg[nt][1] = st_h[(v0 + g) * kWyQk + col0 + 1];
    S_reg[nt][2] = st_h[(v0 + g + 8) * kWyQk + col0];
    S_reg[nt][3] = st_h[(v0 + g + 8) * kWyQk + col0 + 1];
  }

  for (int c = 0; c < NC; ++c) {
    const int64_t hc = (int64_t)h * NC + c;
    float* sh_dst = s_hist + (hc * kWyVd + v0) * kWyQk;

    // 1. Save S_reg to s_hist[h, c] and stage into sS[16][128]
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = warp * 32 + nt * 8 + t * 2;
      sS[g][col0] = S_reg[nt][0];
      sS[g][col0 + 1] = S_reg[nt][1];
      sS[g + 8][col0] = S_reg[nt][2];
      sS[g + 8][col0 + 1] = S_reg[nt][3];
      sh_dst[g * kWyQk + col0] = S_reg[nt][0];
      sh_dst[g * kWyQk + col0 + 1] = S_reg[nt][1];
      sh_dst[(g + 8) * kWyQk + col0] = S_reg[nt][2];
      sh_dst[(g + 8) * kWyQk + col0 + 1] = S_reg[nt][3];
    }

    // 2. Load W_w[h, c, 48, 128] into sW (128 threads x float4 -> 12 iterations)
    const float* w_src = w_w + hc * kWyL * kWyQk;
    for (int i = tid; i < kWyL * 32; i += 128) {
      const int r = i >> 5;
      const int c4 = i & 31;
      *reinterpret_cast<float4*>(&sW[r][c4 * 4]) = __ldg(reinterpret_cast<const float4*>(w_src + r * kWyQk) + c4);
    }
    __syncthreads();

    // 3. V_new[48, 16] = U_w[48, v0..v0+15] - W_w[48, 128] @ S_sub[16, 128]^T
    //    3 m16 tiles (rows 0..15, 16..31, 32..47) x 2 n8 tiles (v 0..7, 8..15) = 6 tiles across 4 warps.
    float* u_ptr = u_w_io + hc * kWyL * kWyVd;
    for (int mt = warp; mt < 3; mt += 4) {
      const int r0 = mt * 16;
      float d0[4] = {0.f, 0.f, 0.f, 0.f};
      float d1[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k0 = 0; k0 < kWyQk; k0 += 8) {
        const uint32_t a0 = __float_as_uint(sW[r0 + g][k0 + t]);
        const uint32_t a1 = __float_as_uint(sW[r0 + g + 8][k0 + t]);
        const uint32_t a2 = __float_as_uint(sW[r0 + g][k0 + t + 4]);
        const uint32_t a3 = __float_as_uint(sW[r0 + g + 8][k0 + t + 4]);

        const uint32_t b0_0 = __float_as_uint(sS[g][k0 + t]);
        const uint32_t b0_1 = __float_as_uint(sS[g][k0 + t + 4]);
        mma_tf32_m16n8k8(d0, a0, a1, a2, a3, b0_0, b0_1);

        const uint32_t b1_0 = __float_as_uint(sS[g + 8][k0 + t]);
        const uint32_t b1_1 = __float_as_uint(sS[g + 8][k0 + t + 4]);
        mma_tf32_m16n8k8(d1, a0, a1, a2, a3, b1_0, b1_1);
      }
      const int c0 = t * 2;
      const float v00 = u_ptr[(r0 + g) * kWyVd + v0 + c0] - d0[0];
      const float v01 = u_ptr[(r0 + g) * kWyVd + v0 + c0 + 1] - d0[1];
      const float v02 = u_ptr[(r0 + g + 8) * kWyVd + v0 + c0] - d0[2];
      const float v03 = u_ptr[(r0 + g + 8) * kWyVd + v0 + c0 + 1] - d0[3];
      sVnew[r0 + g][c0] = v00;
      sVnew[r0 + g][c0 + 1] = v01;
      sVnew[r0 + g + 8][c0] = v02;
      sVnew[r0 + g + 8][c0 + 1] = v03;
      u_ptr[(r0 + g) * kWyVd + v0 + c0] = v00;
      u_ptr[(r0 + g) * kWyVd + v0 + c0 + 1] = v01;
      u_ptr[(r0 + g + 8) * kWyVd + v0 + c0] = v02;
      u_ptr[(r0 + g + 8) * kWyVd + v0 + c0 + 1] = v03;

      const float v10 = u_ptr[(r0 + g) * kWyVd + v0 + 8 + c0] - d1[0];
      const float v11 = u_ptr[(r0 + g) * kWyVd + v0 + 8 + c0 + 1] - d1[1];
      const float v12 = u_ptr[(r0 + g + 8) * kWyVd + v0 + 8 + c0] - d1[2];
      const float v13 = u_ptr[(r0 + g + 8) * kWyVd + v0 + 8 + c0 + 1] - d1[3];
      sVnew[r0 + g][8 + c0] = v10;
      sVnew[r0 + g][8 + c0 + 1] = v11;
      sVnew[r0 + g + 8][8 + c0] = v12;
      sVnew[r0 + g + 8][8 + c0 + 1] = v13;
      u_ptr[(r0 + g) * kWyVd + v0 + 8 + c0] = v10;
      u_ptr[(r0 + g) * kWyVd + v0 + 8 + c0 + 1] = v11;
      u_ptr[(r0 + g + 8) * kWyVd + v0 + 8 + c0] = v12;
      u_ptr[(r0 + g + 8) * kWyVd + v0 + 8 + c0 + 1] = v13;
    }
    __syncthreads();

    // 4. Load K_decay[i, :] = exp(g_end - G[i]) * K_norm[h, c, i, :] into sW
    const float* g_ptr = g_cum + hc * kWyL;
    const float g_end = g_ptr[kWyL - 1];
    const float dec_end = expf(g_end);
    const float* k_src = k_norm + hc * kWyL * kWyQk;
    for (int i = tid; i < kWyL * 32; i += 128) {
      const int r = i >> 5;
      const int c4 = i & 31;
      const float dec = expf(g_end - g_ptr[r]);
      const float4 kv = __ldg(reinterpret_cast<const float4*>(k_src + r * kWyQk) + c4);
      *reinterpret_cast<float4*>(&sW[r][c4 * 4]) = make_float4(kv.x * dec, kv.y * dec, kv.z * dec, kv.w * dec);
    }
    __syncthreads();

    // 5. S_reg = dec_end * S_reg + V_new^T [16, 48] @ K_decay [48, 128] via TF32 MMA
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      S_reg[nt][0] *= dec_end;
      S_reg[nt][1] *= dec_end;
      S_reg[nt][2] *= dec_end;
      S_reg[nt][3] *= dec_end;
    }
    #pragma unroll
    for (int k0 = 0; k0 < kWyL; k0 += 8) {
      const uint32_t a0 = __float_as_uint(sVnew[k0 + t][g]);
      const uint32_t a1 = __float_as_uint(sVnew[k0 + t][g + 8]);
      const uint32_t a2 = __float_as_uint(sVnew[k0 + t + 4][g]);
      const uint32_t a3 = __float_as_uint(sVnew[k0 + t + 4][g + 8]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int n_col = warp * 32 + nt * 8 + g;
        const uint32_t b0 = __float_as_uint(sW[k0 + t][n_col]);
        const uint32_t b1 = __float_as_uint(sW[k0 + t + 4][n_col]);
        mma_tf32_m16n8k8(S_reg[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  // Store final S_reg back to ssm_state[h, v0..v0+15, 0..127]
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = warp * 32 + nt * 8 + t * 2;
    st_h[(v0 + g) * kWyQk + col0] = S_reg[nt][0];
    st_h[(v0 + g) * kWyQk + col0 + 1] = S_reg[nt][1];
    st_h[(v0 + g + 8) * kWyQk + col0] = S_reg[nt][2];
    st_h[(v0 + g + 8) * kWyQk + col0 + 1] = S_reg[nt][3];
  }
}

// Stage 3: Parallel chunk output O[t, h, :] = exp(G[3t+2]) * S_hist @ q_t + causal(Q @ K^T) @ V_new.
// Grid: (NC, H), Block: 128 (4 warps -> each warp owns 2 n8 tiles = 16 cols of VD=64).
__global__ void __launch_bounds__(128)
gdp_wy_out_k(const bf16* __restrict__ mixed_qkv, int qkv_stride,
             const float* __restrict__ k_norm,  // [H, NC, 48, 128]
             const float* __restrict__ v_new,   // [H, NC, 48, 64]
             const float* __restrict__ g_cum,   // [H, NC, 48]
             const float* __restrict__ s_hist,  // [H, NC, 64, 128]
             bf16* __restrict__ out,            // [M, H, 64]
             int M, int H, int NC) {
  constexpr float kEps = 1e-6f;
  constexpr float kScale = 0.08838834764831845f;
  const int c = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int t0 = c * kWyBt;
  const int nt = min(kWyBt, M - t0);
  const int64_t hc = (int64_t)h * NC + c;

  __shared__ float sQ[kWyBt][kWyQk];      //  8,192 B (normalized * scale)
  __shared__ float sP[kWyBt][kWyL + 4];   //  3,328 B (causal Q @ K^T with exp decay)
  __shared__ float sG[kWyL];
  __shared__ float sK[kWyL][kWyQk];       // 24,576 B (reused for V_new [48, 64] after P computed)

  if (tid < kWyL) sG[tid] = g_cum[hc * kWyL + tid];

  // 1. Load & normalize Q[16, 128]
  for (int ti = warp; ti < kWyBt; ti += 4) {
    if (ti < nt) {
      const bf16* q_ptr = mixed_qkv + (int64_t)(t0 + ti) * qkv_stride + (int64_t)h * kWyQk + lane * 4;
      const uint2 qr = __ldg(reinterpret_cast<const uint2*>(q_ptr));
      float q0 = __uint_as_float(qr.x << 16);
      float q1 = __uint_as_float(qr.x & 0xFFFF0000u);
      float q2 = __uint_as_float(qr.y << 16);
      float q3 = __uint_as_float(qr.y & 0xFFFF0000u);
      float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) qn2 += __shfl_xor_sync(0xFFFFFFFFu, qn2, d);
      const float qi = rsqrtf(qn2 + kEps) * kScale;
      *reinterpret_cast<float4*>(&sQ[ti][lane * 4]) = make_float4(q0 * qi, q1 * qi, q2 * qi, q3 * qi);
    } else {
      *reinterpret_cast<float4*>(&sQ[ti][lane * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  // Load K_norm[48, 128] into sK
  const float* k_src = k_norm + hc * kWyL * kWyQk;
  for (int i = tid; i < kWyL * 32; i += 128) {
    const int r = i >> 5;
    const int c4 = i & 31;
    *reinterpret_cast<float4*>(&sK[r][c4 * 4]) = __ldg(reinterpret_cast<const float4*>(k_src + r * kWyQk) + c4);
  }
  __syncthreads();

  // 2. Causal intra-chunk scores P[16, 48] = Q[16, 128] @ K[48, 128]^T * exp(G[3t+2] - G[j]) for j <= 3t+2
  //    4 warps split 6 n8 tiles (48 cols / 8 = 6 tiles)
  for (int jblk = warp; jblk < 6; jblk += 4) {
    const int j0 = jblk * 8;
    float dp[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < kWyQk; k0 += 8) {
      const uint32_t a0 = __float_as_uint(sQ[g][k0 + t]);
      const uint32_t a1 = __float_as_uint(sQ[g + 8][k0 + t]);
      const uint32_t a2 = __float_as_uint(sQ[g][k0 + t + 4]);
      const uint32_t a3 = __float_as_uint(sQ[g + 8][k0 + t + 4]);
      const uint32_t b0 = __float_as_uint(sK[j0 + g][k0 + t]);
      const uint32_t b1 = __float_as_uint(sK[j0 + g][k0 + t + 4]);
      mma_tf32_m16n8k8(dp, a0, a1, a2, a3, b0, b1);
    }
    const int jA = j0 + t * 2;
    const int jB = jA + 1;
    const int ra = g, rb = g + 8;
    const float ga = sG[ra * 3 + 2], gb = sG[rb * 3 + 2];
    sP[ra][jA] = (jA <= ra * 3 + 2) ? (dp[0] * expf(ga - sG[jA])) : 0.0f;
    sP[ra][jB] = (jB <= ra * 3 + 2) ? (dp[1] * expf(ga - sG[jB])) : 0.0f;
    sP[rb][jA] = (jA <= rb * 3 + 2) ? (dp[2] * expf(gb - sG[jA])) : 0.0f;
    sP[rb][jB] = (jB <= rb * 3 + 2) ? (dp[3] * expf(gb - sG[jB])) : 0.0f;
  }
  __syncthreads();

  // 3. Inter-chunk O_inter[16, 64] = (exp(G[3t+2]) * Q[16, 128]) @ S_hist[64, 128]^T
  //    Reuse sK as sVbuf (first load S_hist tiles directly or into sK, then V_new into sK).
  //    Each warp owns 16 cols of VD (2 x n8 tiles: v_w0 = warp * 16).
  //    Scale sQ[ti, :] by exp(G[3*ti+2]) in place first!
  for (int ti = 0; ti < kWyBt; ++ti) {
    sQ[ti][tid] *= expf(sG[ti * 3 + 2]);
  }
  __syncthreads();

  // Load V_new[48, 64] into sK[0..47][0..63]
  const float* vn_src = v_new + hc * kWyL * kWyVd;
  for (int i = tid; i < kWyL * 16; i += 128) {
    const int r = i >> 4;
    const int c4 = i & 15;
    *reinterpret_cast<float4*>(&sK[r][c4 * 4]) = __ldg(reinterpret_cast<const float4*>(vn_src + r * kWyVd) + c4);
  }
  __syncthreads();

  float o0[4] = {0.f, 0.f, 0.f, 0.f};  // cols warp*16 + 0..7
  float o1[4] = {0.f, 0.f, 0.f, 0.f};  // cols warp*16 + 8..15
  const int v_w0 = warp * 16;

  // Intra-chunk: P[16, 48] @ V_new[48, 16]
  #pragma unroll
  for (int k0 = 0; k0 < kWyL; k0 += 8) {
    const uint32_t a0 = __float_as_uint(sP[g][k0 + t]);
    const uint32_t a1 = __float_as_uint(sP[g + 8][k0 + t]);
    const uint32_t a2 = __float_as_uint(sP[g][k0 + t + 4]);
    const uint32_t a3 = __float_as_uint(sP[g + 8][k0 + t + 4]);
    const uint32_t b0_0 = __float_as_uint(sK[k0 + t][v_w0 + g]);
    const uint32_t b0_1 = __float_as_uint(sK[k0 + t + 4][v_w0 + g]);
    mma_tf32_m16n8k8(o0, a0, a1, a2, a3, b0_0, b0_1);
    const uint32_t b1_0 = __float_as_uint(sK[k0 + t][v_w0 + 8 + g]);
    const uint32_t b1_1 = __float_as_uint(sK[k0 + t + 4][v_w0 + 8 + g]);
    mma_tf32_m16n8k8(o1, a0, a1, a2, a3, b1_0, b1_1);
  }

  // Inter-chunk: Q_scaled[16, 128] @ S_hist[v_w0..+15, 128]^T
  const float* sh_base = s_hist + hc * kWyVd * kWyQk;
  #pragma unroll
  for (int k0 = 0; k0 < kWyQk; k0 += 8) {
    const uint32_t a0 = __float_as_uint(sQ[g][k0 + t]);
    const uint32_t a1 = __float_as_uint(sQ[g + 8][k0 + t]);
    const uint32_t a2 = __float_as_uint(sQ[g][k0 + t + 4]);
    const uint32_t a3 = __float_as_uint(sQ[g + 8][k0 + t + 4]);
    const uint32_t b0_0 = __float_as_uint(__ldg(&sh_base[(v_w0 + g) * kWyQk + k0 + t]));
    const uint32_t b0_1 = __float_as_uint(__ldg(&sh_base[(v_w0 + g) * kWyQk + k0 + t + 4]));
    mma_tf32_m16n8k8(o0, a0, a1, a2, a3, b0_0, b0_1);
    const uint32_t b1_0 = __float_as_uint(__ldg(&sh_base[(v_w0 + 8 + g) * kWyQk + k0 + t]));
    const uint32_t b1_1 = __float_as_uint(__ldg(&sh_base[(v_w0 + 8 + g) * kWyQk + k0 + t + 4]));
    mma_tf32_m16n8k8(o1, a0, a1, a2, a3, b1_0, b1_1);
  }

  // Write out[t0 + row, h, v_w0 + col]
  const int ra = g, rb = g + 8;
  const int c0 = v_w0 + t * 2;
  if (ra < nt) {
    bf16* dst = out + ((int64_t)(t0 + ra) * H + h) * kWyVd;
    dst[c0] = f2bf(o0[0]);
    dst[c0 + 1] = f2bf(o0[1]);
    dst[c0 + 8] = f2bf(o1[0]);
    dst[c0 + 9] = f2bf(o1[1]);
  }
  if (rb < nt) {
    bf16* dst = out + ((int64_t)(t0 + rb) * H + h) * kWyVd;
    dst[c0] = f2bf(o0[2]);
    dst[c0 + 1] = f2bf(o0[3]);
    dst[c0 + 8] = f2bf(o1[2]);
    dst[c0 + 9] = f2bf(o1[3]);
  }
}

struct GdpPrefillWs {
  DevBuf conv_halo;
  DevBuf k_norm, w_w, u_w, g_cum, s_hist;
  DevBuf k_norm_bf, w_w_bf, u_w_bf, s_hist_bf;
};

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2(bf16 lo, bf16 hi) {
  const __nv_bfloat162 p = __halves2bfloat162(lo, hi);
  uint32_t u;
  memcpy(&u, &p, 4);
  return u;
}

__device__ __forceinline__ uint32_t pack_f32x2_bf16(float lo, float hi) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
  uint32_t u;
  memcpy(&u, &p, 4);
  return u;
}

// ---- Chunkwise WY v2: SM120 BF16 Tensor Core (m16n8k16) + Block Triangular Inversion + Coalesced BF16 I/O ----
// Keeps FP32 state accumulation (S_reg) and FP32 T=(I+A)^-1 inversion while halving global HBM traffic
// and doubling Tensor Core K-throughput vs v1 TF32 (HIVE_ML5_GDP_WY_V2=0 reverts to v1 TF32).
__global__ void __launch_bounds__(128)
gdp_wy_prep_v2_k(const bf16* __restrict__ mixed_qkv, int qkv_stride,
                 const bf16* __restrict__ decay_beta,
                 const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                 bool has_lower_bound, float lower_bound,
                 int M, int H, int NC,
                 bf16* __restrict__ k_norm_out,   // [H, NC, 48, 128]
                 bf16* __restrict__ w_w_out,      // [H, NC, 48, 128]
                 bf16* __restrict__ u_w_out,      // [H, NC, 48, 64]
                 float* __restrict__ g_cum_out) { // [H, NC, 48]
  constexpr float kEps = 1e-6f;
  constexpr int kQkStr = kWyQk + 8;  // 136 bf16 (272 B -> 16B aligned, 0-bank-conflict)
  constexpr int kVdStr = kWyVd + 8;  //  72 bf16 (144 B -> 16B aligned)
  constexpr int kLStr  = kWyL + 8;   //  56 bf16 (112 B -> 16B aligned)
  constexpr int kAStr  = kWyL + 4;   //  52 floats (208 B)

  const int c = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int t0 = c * kWyBt;
  const int nt = min(kWyBt, M - t0);
  const int nL = nt * 3;
  const int q_dim = H * kWyQk;
  const int k_dim = H * 3 * kWyQk;
  const int db_stride = H * 4;
  const float neg_exp_a = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  __shared__ __align__(16) bf16 sK[kWyL][kQkStr];       // 13,056 B
  __shared__ __align__(16) bf16 sV[kWyL][kVdStr];       //  6,912 B
  __shared__ __align__(16) float sA[kWyL][kAStr];       //  9,984 B (I+A -> T in place)
  __shared__ __align__(16) bf16 sT[kWyL][kLStr];        //  5,376 B (BF16 T for MMA)
  __shared__ __align__(16) float sBlk[2][16][20];       //  2,560 B (temp 16x16 blocks for block inv)
  __shared__ float sG[kWyL];
  __shared__ float sBeta[kWyL];

  // 1. Cumulative log-decay & beta
  if (tid == 0) {
    float acc = 0.0f;
    for (int ti = 0; ti < kWyBt; ++ti) {
      if (ti < nt) {
        const bf16* row_db = decay_beta + (int64_t)(t0 + ti) * db_stride;
        float lg = neg_exp_a * softplusf_dev(bf2f(row_db[h]) + bias_h);
        if (has_lower_bound && lg < lower_bound) lg = lower_bound;
        acc += lg;
      }
      sG[ti * 3 + 0] = acc;
      sG[ti * 3 + 1] = acc;
      sG[ti * 3 + 2] = acc;
    }
  }
  if (tid < kWyL) {
    const int ti = tid / 3;
    const int r = tid - ti * 3;
    if (ti < nt) {
      const bf16* row_db = decay_beta + (int64_t)(t0 + ti) * db_stride;
      sBeta[tid] = sigmoidf_dev(bf2f(row_db[H + h * 3 + r]));
    } else {
      sBeta[tid] = 0.0f;
    }
  }
  __syncthreads();

  const int64_t hc = (int64_t)h * NC + c;
  if (tid < kWyL) g_cum_out[hc * kWyL + tid] = sG[tid];

  // 2. Load & normalize K[48, 128] into sK (BF16) and write k_norm_out (BF16 coalesced); load V[48, 64]
  for (int i = warp; i < kWyL; i += 4) {
    const int ti = i / 3;
    const int r = i - ti * 3;
    bf16* kdst_g = k_norm_out + (hc * kWyL + i) * kWyQk;
    if (ti < nt) {
      const bf16* row_qkv = mixed_qkv + (int64_t)(t0 + ti) * qkv_stride;
      const bf16* k_ptr = row_qkv + q_dim + ((int64_t)h * 3 + r) * kWyQk + lane * 4;
      const uint2 kr = __ldg(reinterpret_cast<const uint2*>(k_ptr));
      float k0 = __uint_as_float(kr.x << 16);
      float k1 = __uint_as_float(kr.x & 0xFFFF0000u);
      float k2 = __uint_as_float(kr.y << 16);
      float k3 = __uint_as_float(kr.y & 0xFFFF0000u);
      float kn2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) kn2 += __shfl_xor_sync(0xFFFFFFFFu, kn2, d);
      const float k_inv = rsqrtf(kn2 + kEps);
      uint2 packed;
      packed.x = pack_f32x2_bf16(k0 * k_inv, k1 * k_inv);
      packed.y = pack_f32x2_bf16(k2 * k_inv, k3 * k_inv);
      *reinterpret_cast<uint2*>(&sK[i][lane * 4]) = packed;
      *reinterpret_cast<uint2*>(kdst_g + lane * 4) = packed;

      const bf16* v_ptr = row_qkv + q_dim + k_dim + ((int64_t)h * 3 + r) * kWyVd;
      *reinterpret_cast<uint32_t*>(&sV[i][lane * 2]) = __ldg(reinterpret_cast<const uint32_t*>(v_ptr + lane * 2));
    } else {
      const uint2 z = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(&sK[i][lane * 4]) = z;
      *reinterpret_cast<uint2*>(kdst_g + lane * 4) = z;
      *reinterpret_cast<uint32_t*>(&sV[i][lane * 2]) = 0u;
    }
  }
  __syncthreads();

  __shared__ float sExpG[kWyL];
  __shared__ float sInvExpG[kWyL];
  __shared__ int sFastExp;
  if (tid < kWyL) {
    const float gv = sG[tid];
    sExpG[tid] = expf(gv);
    sInvExpG[tid] = (gv > -40.0f) ? expf(-gv) : 0.0f;
  }
  if (tid == 0) sFastExp = (sG[kWyL - 1] > -40.0f) ? 1 : 0;
  __syncthreads();
  const bool fast_exp = (sFastExp != 0);

  // 3. Lower-triangular A[48, 48] = beta[i] * exp(G[i] - G[j]) * (K[i] . K[j]) via BF16 TC m16n8k16.
  //    18 total m16 x n8 tiles; upper tiles (jblk >= (iblk+1)*2) are zero -> 12 lower tiles across 4 warps.
  for (int tile = warp; tile < 18; tile += 4) {
    const int iblk = tile / 6;        // 0..2 (rows r0..r0+15)
    const int jblk = tile - iblk * 6; // 0..5 (cols j0..j0+7)
    const int r0 = iblk * 16;
    const int j0 = jblk * 8;
    if (j0 >= r0 + 16) {
      sA[r0 + g][j0 + t * 2] = 0.0f;
      sA[r0 + g][j0 + t * 2 + 1] = 0.0f;
      sA[r0 + g + 8][j0 + t * 2] = 0.0f;
      sA[r0 + g + 8][j0 + t * 2 + 1] = 0.0f;
      continue;
    }
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < kWyQk; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[r0 + g][k0 + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[r0 + g + 8][k0 + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[r0 + g][k0 + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[r0 + g + 8][k0 + t * 2 + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[j0 + g][k0 + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[j0 + g][k0 + t * 2 + 8]);
      mma_bf16_m16n8k16(d, a0, a1, a2, a3, b0, b1);
    }
    const int ra = r0 + g, rb = r0 + g + 8;
    const int ca = j0 + t * 2, cb = ca + 1;
    auto eval = [&](int rr, int cc, float dot) -> float {
      if (rr == cc) return 1.0f;
      if (rr < nL && cc < rr) {
        const float eg = fast_exp ? (sExpG[rr] * sInvExpG[cc]) : expf(sG[rr] - sG[cc]);
        return sBeta[rr] * eg * dot;
      }
      return 0.0f;
    };
    sA[ra][ca] = eval(ra, ca, d[0]);
    sA[ra][cb] = eval(ra, cb, d[1]);
    sA[rb][ca] = eval(rb, ca, d[2]);
    sA[rb][cb] = eval(rb, cb, d[3]);
  }
  __syncthreads();

  // 4. Block Triangular Inversion of unit lower-triangular (I + A) [48, 48] in FP32:
  //    4a: 3 diagonal 16x16 blocks inverted in parallel by warps 0, 1, 2 (warp-sync only, 0 CTA syncs!).
  if (warp < 3) {
    const int b0 = warp * 16;
    for (int i = 1; i < 16; ++i) {
      float acc = 0.0f;
      if (lane < i) {
        const int j = lane;
        acc = -sA[b0 + i][b0 + j];
        for (int m = j + 1; m < i; ++m) {
          acc = fmaf(-sA[b0 + i][b0 + m], sA[b0 + m][b0 + j], acc);
        }
      }
      __syncwarp();
      if (lane < i) sA[b0 + i][b0 + lane] = acc;
      __syncwarp();
    }
  }
  __syncthreads();

  // Helper: 16x16 = 16x16 @ 16x16 via TF32 MMA using 2 warps (each computes 1 n8 tile -> 8 cols).
  // 4b: Compute X10 = A10 @ T00 (warps 0,1 -> sBlk[0]) and X21 = A21 @ T11 (warps 2,3 -> sBlk[1]) in parallel.
  //     (sA[32..47][0..31] still holds untouched A20 | A21 here.)
  {
    const int which = warp >> 1;   // 0: (A10, T00), 1: (A21, T11)
    const int nt_c = warp & 1;     // 0 or 1 (cols 0..7 or 8..15)
    const int a_r0 = (which == 0) ? 16 : 32;
    const int a_c0 = (which == 0) ? 0 : 16;
    const int b_r0 = a_c0;
    const int b_c0 = a_c0 + nt_c * 8;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < 16; k0 += 8) {
      const uint32_t a0 = __float_as_uint(sA[a_r0 + g][a_c0 + k0 + t]);
      const uint32_t a1 = __float_as_uint(sA[a_r0 + g + 8][a_c0 + k0 + t]);
      const uint32_t a2 = __float_as_uint(sA[a_r0 + g][a_c0 + k0 + t + 4]);
      const uint32_t a3 = __float_as_uint(sA[a_r0 + g + 8][a_c0 + k0 + t + 4]);
      const uint32_t b0 = __float_as_uint(sA[b_r0 + k0 + t][b_c0 + g]);
      const uint32_t b1 = __float_as_uint(sA[b_r0 + k0 + t + 4][b_c0 + g]);
      mma_tf32_m16n8k8(d, a0, a1, a2, a3, b0, b1);
    }
    const int c0 = nt_c * 8 + t * 2;
    sBlk[which][g][c0] = d[0];
    sBlk[which][g][c0 + 1] = d[1];
    sBlk[which][g + 8][c0] = d[2];
    sBlk[which][g + 8][c0 + 1] = d[3];
  }
  __syncthreads();

  // 4c: T10 = -T11 @ sBlk[0] -> write to sA[16..31][0..15] (keep sA[32..47][16..31] = A21 intact for 4d!)
  if (warp < 2) {
    const int nt_c = warp;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < 16; k0 += 8) {
      const uint32_t a0 = __float_as_uint(sA[16 + g][16 + k0 + t]);
      const uint32_t a1 = __float_as_uint(sA[16 + g + 8][16 + k0 + t]);
      const uint32_t a2 = __float_as_uint(sA[16 + g][16 + k0 + t + 4]);
      const uint32_t a3 = __float_as_uint(sA[16 + g + 8][16 + k0 + t + 4]);
      const uint32_t b0 = __float_as_uint(sBlk[0][k0 + t][nt_c * 8 + g]);
      const uint32_t b1 = __float_as_uint(sBlk[0][k0 + t + 4][nt_c * 8 + g]);
      mma_tf32_m16n8k8(d, a0, a1, a2, a3, b0, b1);
    }
    const int c0 = nt_c * 8 + t * 2;
    sA[16 + g][c0] = -d[0];
    sA[16 + g][c0 + 1] = -d[1];
    sA[16 + g + 8][c0] = -d[2];
    sA[16 + g + 8][c0 + 1] = -d[3];
  }
  __syncthreads();

  // 4d: M20 = A20 @ T00 + A21 @ T10 (warps 0,1 -> sBlk[0]; sBlk[1] still holds X21 = A21 @ T11)
  if (warp < 2) {
    const int nt_c = warp;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < 32; k0 += 8) {
      const uint32_t a0 = __float_as_uint(sA[32 + g][k0 + t]);
      const uint32_t a1 = __float_as_uint(sA[32 + g + 8][k0 + t]);
      const uint32_t a2 = __float_as_uint(sA[32 + g][k0 + t + 4]);
      const uint32_t a3 = __float_as_uint(sA[32 + g + 8][k0 + t + 4]);
      const uint32_t b0 = __float_as_uint(sA[k0 + t][nt_c * 8 + g]);
      const uint32_t b1 = __float_as_uint(sA[k0 + t + 4][nt_c * 8 + g]);
      mma_tf32_m16n8k8(d, a0, a1, a2, a3, b0, b1);
    }
    const int c0 = nt_c * 8 + t * 2;
    sBlk[0][g][c0] = d[0];
    sBlk[0][g][c0 + 1] = d[1];
    sBlk[0][g + 8][c0] = d[2];
    sBlk[0][g + 8][c0 + 1] = d[3];
  }
  __syncthreads();

  // 4e: T20 = -T22 @ sBlk[0] (warps 0,1 -> sA[32..47][0..15]) and T21 = -T22 @ sBlk[1] (warps 2,3 -> sA[32..47][16..31])
  {
    const int which = warp >> 1;  // 0: T20, 1: T21
    const int nt_c = warp & 1;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < 16; k0 += 8) {
      const uint32_t a0 = __float_as_uint(sA[32 + g][32 + k0 + t]);
      const uint32_t a1 = __float_as_uint(sA[32 + g + 8][32 + k0 + t]);
      const uint32_t a2 = __float_as_uint(sA[32 + g][32 + k0 + t + 4]);
      const uint32_t a3 = __float_as_uint(sA[32 + g + 8][32 + k0 + t + 4]);
      const uint32_t b0 = __float_as_uint(sBlk[which][k0 + t][nt_c * 8 + g]);
      const uint32_t b1 = __float_as_uint(sBlk[which][k0 + t + 4][nt_c * 8 + g]);
      mma_tf32_m16n8k8(d, a0, a1, a2, a3, b0, b1);
    }
    const int c0 = which * 16 + nt_c * 8 + t * 2;
    sA[32 + g][c0] = -d[0];
    sA[32 + g][c0 + 1] = -d[1];
    sA[32 + g + 8][c0] = -d[2];
    sA[32 + g + 8][c0 + 1] = -d[3];
  }
  __syncthreads();

  // 5. Convert T -> sT (BF16) and scale sK / sV in place by beta*exp(G) / beta
  for (int idx = tid; idx < kWyL * kWyL; idx += 128) {
    const int i = idx / kWyL;
    const int j = idx - i * kWyL;
    sT[i][j] = (i < nL && j <= i) ? f2bf(sA[i][j]) : f2bf(0.0f);
  }
  for (int i = 0; i < kWyL; ++i) {
    const float bi = sBeta[i];
    const float bgi = bi * sExpG[i];
    sK[i][tid] = f2bf(bf2f(sK[i][tid]) * bgi);
    if (tid < kWyVd) sV[i][tid] = f2bf(bf2f(sV[i][tid]) * bi);
  }
  __syncthreads();

  // 6. U_w [48, 64] = T [48, 48] @ V_scaled [48, 64] via BF16 TC m16n8k16 (4 warps x 2 n8 = 64 cols)
  bf16* u_dst = u_w_out + hc * kWyL * kWyVd;
  const int uv_w0 = warp * 16;
  #pragma unroll
  for (int iblk = 0; iblk < 3; ++iblk) {
    const int r0 = iblk * 16;
    const int k_end = (iblk + 1) * 16;  // T is lower-triangular!
    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < k_end; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g][k0 + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g + 8][k0 + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g][k0 + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g + 8][k0 + t * 2 + 8]);
      const uint32_t b0_0 = pack_bf16x2(sV[k0 + t * 2][uv_w0 + g], sV[k0 + t * 2 + 1][uv_w0 + g]);
      const uint32_t b0_1 = pack_bf16x2(sV[k0 + t * 2 + 8][uv_w0 + g], sV[k0 + t * 2 + 9][uv_w0 + g]);
      mma_bf16_m16n8k16(d0, a0, a1, a2, a3, b0_0, b0_1);
      const uint32_t b1_0 = pack_bf16x2(sV[k0 + t * 2][uv_w0 + 8 + g], sV[k0 + t * 2 + 1][uv_w0 + 8 + g]);
      const uint32_t b1_1 = pack_bf16x2(sV[k0 + t * 2 + 8][uv_w0 + 8 + g], sV[k0 + t * 2 + 9][uv_w0 + 8 + g]);
      mma_bf16_m16n8k16(d1, a0, a1, a2, a3, b1_0, b1_1);
    }
    const int c0 = uv_w0 + t * 2;
    *reinterpret_cast<uint32_t*>(u_dst + (r0 + g) * kWyVd + c0) = pack_f32x2_bf16(d0[0], d0[1]);
    *reinterpret_cast<uint32_t*>(u_dst + (r0 + g + 8) * kWyVd + c0) = pack_f32x2_bf16(d0[2], d0[3]);
    *reinterpret_cast<uint32_t*>(u_dst + (r0 + g) * kWyVd + c0 + 8) = pack_f32x2_bf16(d1[0], d1[1]);
    *reinterpret_cast<uint32_t*>(u_dst + (r0 + g + 8) * kWyVd + c0 + 8) = pack_f32x2_bf16(d1[2], d1[3]);
  }

  // 7. W_w [48, 128] = T [48, 48] @ K_scaled [48, 128] via BF16 TC m16n8k16 (4 warps x 4 n8 = 128 cols)
  bf16* w_dst = w_w_out + hc * kWyL * kWyQk;
  const int wk_w0 = warp * 32;
  #pragma unroll
  for (int iblk = 0; iblk < 3; ++iblk) {
    const int r0 = iblk * 16;
    const int k_end = (iblk + 1) * 16;
    float dw[4][4] = {{0.f}};
    #pragma unroll
    for (int k0 = 0; k0 < k_end; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g][k0 + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g + 8][k0 + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g][k0 + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sT[r0 + g + 8][k0 + t * 2 + 8]);
      #pragma unroll
      for (int nt_c = 0; nt_c < 4; ++nt_c) {
        const int col = wk_w0 + nt_c * 8 + g;
        const uint32_t b0 = pack_bf16x2(sK[k0 + t * 2][col], sK[k0 + t * 2 + 1][col]);
        const uint32_t b1 = pack_bf16x2(sK[k0 + t * 2 + 8][col], sK[k0 + t * 2 + 9][col]);
        mma_bf16_m16n8k16(dw[nt_c], a0, a1, a2, a3, b0, b1);
      }
    }
    #pragma unroll
    for (int nt_c = 0; nt_c < 4; ++nt_c) {
      const int c0 = wk_w0 + nt_c * 8 + t * 2;
      *reinterpret_cast<uint32_t*>(w_dst + (r0 + g) * kWyQk + c0) = pack_f32x2_bf16(dw[nt_c][0], dw[nt_c][1]);
      *reinterpret_cast<uint32_t*>(w_dst + (r0 + g + 8) * kWyQk + c0) = pack_f32x2_bf16(dw[nt_c][2], dw[nt_c][3]);
    }
  }
}

// Stage 2 v2: Inter-chunk state recurrence with FP32 register-resident S_sub[16, 128] + SM120 BF16 TC
// + 100% coalesced uint4 s_hist write + 4-warp balanced 6-tile V_new + transposed sVnewT.
__global__ void __launch_bounds__(128, 3)
gdp_wy_recur_v2_k(const bf16* __restrict__ k_norm,  // [H, NC, 48, 128]
                  const bf16* __restrict__ w_w,     // [H, NC, 48, 128]
                  bf16* __restrict__ u_w_io,        // [H, NC, 48, 64] -> overwritten in place with V_new
                  const float* __restrict__ g_cum,  // [H, NC, 48]
                  bf16* __restrict__ s_hist,        // [H, NC, 64, 128]
                  float* __restrict__ ssm_state,    // [H, 64, 128]
                  int H, int NC) {
  constexpr int kQkStr = kWyQk + 8;  // 136 bf16 (0-bank-conflict, 16B aligned)
  constexpr int kLStr  = kWyL + 8;   //  56 bf16 (16B aligned)
  const int h = blockIdx.x;
  const int v_blk = blockIdx.y;  // 0..3 -> 16 rows of VD
  const int v0 = v_blk * 16;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ __align__(16) bf16 sS[16][kQkStr];       //  4,352 B
  __shared__ __align__(16) bf16 sW[kWyL][kQkStr];     // 13,056 B (W_w then K_decay)
  __shared__ __align__(16) bf16 sVnewT[16][kLStr];    //  1,792 B (transposed V_new^T [16, 48])
  __shared__ __align__(16) bf16 sU[kWyL][24];         //  2,304 B (staged U_w / V_new [48, 16])

  float* st_h = ssm_state + (int64_t)h * kWyVd * kWyQk;
  float S_reg[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = warp * 32 + nt * 8 + t * 2;
    S_reg[nt][0] = st_h[(v0 + g) * kWyQk + col0];
    S_reg[nt][1] = st_h[(v0 + g) * kWyQk + col0 + 1];
    S_reg[nt][2] = st_h[(v0 + g + 8) * kWyQk + col0];
    S_reg[nt][3] = st_h[(v0 + g + 8) * kWyQk + col0 + 1];
  }

  for (int c = 0; c < NC; ++c) {
    const int64_t hc = (int64_t)h * NC + c;
    bf16* sh_dst = s_hist + (hc * kWyVd + v0) * kWyQk;

    // 1. Stage FP32 S_reg -> BF16 sS[16][128]
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col0 = warp * 32 + nt * 8 + t * 2;
      *reinterpret_cast<uint32_t*>(&sS[g][col0]) = pack_f32x2_bf16(S_reg[nt][0], S_reg[nt][1]);
      *reinterpret_cast<uint32_t*>(&sS[g + 8][col0]) = pack_f32x2_bf16(S_reg[nt][2], S_reg[nt][3]);
    }

    // 2. Load W_w[48, 128] (BF16) into sW (128 threads x uint4 = 1024 bf16/iter -> 6 iters!)
    const bf16* w_src = w_w + hc * kWyL * kWyQk;
    #pragma unroll
    for (int i = tid; i < kWyL * 16; i += 128) {
      const int r = i >> 4;
      const int c8 = i & 15;
      *reinterpret_cast<uint4*>(&sW[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(w_src + r * kWyQk) + c8);
    }

    // 2b. Load U_w[48, v0..v0+15] into sU (48 * 2 uint4 = 96 loads)
    bf16* u_ptr = u_w_io + hc * kWyL * kWyVd;
    if (tid < kWyL * 2) {
      const int r = tid >> 1;
      const int c8 = tid & 1;
      *reinterpret_cast<uint4*>(&sU[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(u_ptr + r * kWyVd + v0) + c8);
    }
    __syncthreads();

    // 1b. Coalesced uint4 store sS[16][128] -> s_hist (16 * 16 = 256 uint4 = 2 iters/thread!)
    #pragma unroll
    for (int i = tid; i < 16 * 16; i += 128) {
      const int r = i >> 4;
      const int c8 = i & 15;
      *(reinterpret_cast<uint4*>(sh_dst + r * kWyQk) + c8) = *reinterpret_cast<const uint4*>(&sS[r][c8 * 8]);
    }

    // 3. V_new[48, 16] = U_w - W_w[48, 128] @ S[16, 128]^T via BF16 TC m16n8k16.
    //    Distribute all 6 (mt in 0..2, nt in 0..1) tiles across all 4 warps (no idle warp!).
    for (int tile = warp; tile < 6; tile += 4) {
      const int mt = tile >> 1;   // 0..2
      const int nt = tile & 1;    // 0..1
      const int r0 = mt * 16;
      const int n0 = nt * 8;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k0 = 0; k0 < kWyQk; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g][k0 + t * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g + 8][k0 + t * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g][k0 + t * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g + 8][k0 + t * 2 + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[n0 + g][k0 + t * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[n0 + g][k0 + t * 2 + 8]);
        mma_bf16_m16n8k16(d, a0, a1, a2, a3, b0, b1);
      }
      const int c0 = n0 + t * 2;
      const bf16 v00 = f2bf(bf2f(sU[r0 + g][c0]) - d[0]);
      const bf16 v01 = f2bf(bf2f(sU[r0 + g][c0 + 1]) - d[1]);
      const bf16 v02 = f2bf(bf2f(sU[r0 + g + 8][c0]) - d[2]);
      const bf16 v03 = f2bf(bf2f(sU[r0 + g + 8][c0 + 1]) - d[3]);
      sVnewT[c0][r0 + g] = v00;
      sVnewT[c0 + 1][r0 + g] = v01;
      sVnewT[c0][r0 + g + 8] = v02;
      sVnewT[c0 + 1][r0 + g + 8] = v03;
      *reinterpret_cast<uint32_t*>(&sU[r0 + g][c0]) = pack_bf16x2(v00, v01);
      *reinterpret_cast<uint32_t*>(&sU[r0 + g + 8][c0]) = pack_bf16x2(v02, v03);
    }
    __syncthreads();

    // 3b. Coalesced store V_new[48, 16] back to u_w_io
    if (tid < kWyL * 2) {
      const int r = tid >> 1;
      const int c8 = tid & 1;
      *(reinterpret_cast<uint4*>(u_ptr + r * kWyVd + v0) + c8) = *reinterpret_cast<const uint4*>(&sU[r][c8 * 8]);
    }

    // 4. Load K_decay[48, 128] = exp(g_end - G[r]) * K_norm[r, :] into sW (BF16)
    __shared__ float sDec[kWyL];
    const float* g_ptr = g_cum + hc * kWyL;
    const float g_end = g_ptr[kWyL - 1];
    const float dec_end = expf(g_end);
    if (tid < kWyL) sDec[tid] = expf(g_end - g_ptr[tid]);
    __syncthreads();
    const bf16* k_src = k_norm + hc * kWyL * kWyQk;
    #pragma unroll
    for (int i = tid; i < kWyL * 16; i += 128) {
      const int r = i >> 4;
      const int c8 = i & 15;
      const float dec = sDec[r];
      const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_src + r * kWyQk) + c8);
      uint4 out4;
      out4.x = pack_f32x2_bf16(__uint_as_float(kv.x << 16) * dec, __uint_as_float(kv.x & 0xFFFF0000u) * dec);
      out4.y = pack_f32x2_bf16(__uint_as_float(kv.y << 16) * dec, __uint_as_float(kv.y & 0xFFFF0000u) * dec);
      out4.z = pack_f32x2_bf16(__uint_as_float(kv.z << 16) * dec, __uint_as_float(kv.z & 0xFFFF0000u) * dec);
      out4.w = pack_f32x2_bf16(__uint_as_float(kv.w << 16) * dec, __uint_as_float(kv.w & 0xFFFF0000u) * dec);
      *reinterpret_cast<uint4*>(&sW[r][c8 * 8]) = out4;
    }
    __syncthreads();

    // 5. FP32 S_reg = dec_end * S_reg + V_new^T [16, 48] @ K_decay [48, 128] via BF16 TC m16n8k16 (3 k-steps!)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      S_reg[nt][0] *= dec_end;
      S_reg[nt][1] *= dec_end;
      S_reg[nt][2] *= dec_end;
      S_reg[nt][3] *= dec_end;
    }
    #pragma unroll
    for (int k0 = 0; k0 < kWyL; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sVnewT[g][k0 + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sVnewT[g + 8][k0 + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sVnewT[g][k0 + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sVnewT[g + 8][k0 + t * 2 + 8]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int n_col = warp * 32 + nt * 8 + g;
        const uint32_t b0 = pack_bf16x2(sW[k0 + t * 2][n_col], sW[k0 + t * 2 + 1][n_col]);
        const uint32_t b1 = pack_bf16x2(sW[k0 + t * 2 + 8][n_col], sW[k0 + t * 2 + 9][n_col]);
        mma_bf16_m16n8k16(S_reg[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  // Store final FP32 S_reg back to ssm_state[h, v0..v0+15, 0..127]
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = warp * 32 + nt * 8 + t * 2;
    st_h[(v0 + g) * kWyQk + col0] = S_reg[nt][0];
    st_h[(v0 + g) * kWyQk + col0 + 1] = S_reg[nt][1];
    st_h[(v0 + g + 8) * kWyQk + col0] = S_reg[nt][2];
    st_h[(v0 + g + 8) * kWyQk + col0 + 1] = S_reg[nt][3];
  }
}

__device__ __forceinline__ void gdp_cp_async16(void* dst, const void* src) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void gdp_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void gdp_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void gdp_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

// Stage 2 v2 (8-way VD split): dim3(H, 8) = 192 CTAs -> saturates all 188 SM120 SMs (vs 96 CTAs = 51% in 4-way)!
// Pipelined cp.async overlap of W_w (sW) and K_norm (sK) + folds sDec into V_new^T (16x less scaling work, -1 barrier/chunk)
// + ldmatrix.x4.trans for zero-conflict BF16 TC state update S^T[128, 8] += K_norm^T[128, 48] @ (dec * V_new)[48, 8].
__global__ void __launch_bounds__(128, 3)
gdp_wy_recur_v2_split8_k(const bf16* __restrict__ k_norm,  // [H, NC, 48, 128]
                         const bf16* __restrict__ w_w,     // [H, NC, 48, 128]
                         bf16* __restrict__ u_w_io,        // [H, NC, 48, 64] -> overwritten in place with V_new
                         const float* __restrict__ g_cum,  // [H, NC, 48]
                         bf16* __restrict__ s_hist,        // [H, NC, 64, 128]
                         float* __restrict__ ssm_state,    // [H, 64, 128]
                         int H, int NC) {
  constexpr int kQkStr = kWyQk + 8;  // 136 bf16 (272 B, 16B aligned, bank-conflict free)
  constexpr int kLStr  = kWyL + 8;   //  56 bf16
  const int h = blockIdx.x;
  const int v_blk = blockIdx.y;  // 0..7 -> 8 rows of VD
  const int v0 = v_blk * 8;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;     // 0..3 -> owns 32 rows of QK (2 x m16 tiles)
  const int lane = tid & 31;
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3
  const int ldm_k = ((lane >> 4) << 3) + (lane & 7);
  const int ldm_q = ((lane >> 3) & 1) << 3;

  __shared__ __align__(16) bf16 sS[8][kQkStr];       //  2,176 B
  __shared__ __align__(16) bf16 sW[kWyL][kQkStr];    // 13,056 B (W_w)
  __shared__ __align__(16) bf16 sK[kWyL][kQkStr];    // 13,056 B (K_norm, cp.async overlapped with V_new!)
  __shared__ __align__(16) bf16 sVnewT[8][kLStr];    //    896 B (dec * V_new)^T [8, 48]
  __shared__ __align__(16) bf16 sU[kWyL][8];         //    768 B (staged U_w / unscaled V_new [48, 8])
  __shared__ float sDec[kWyL];                       //    192 B (total ~30.1 KB -> 3 CTAs/SM!)

  float* st_h = ssm_state + (int64_t)h * kWyVd * kWyQk;
  float S_T_reg[2][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int qka = warp * 32 + mt * 16 + g;
    const int qkb = qka + 8;
    S_T_reg[mt][0] = st_h[(v0 + t * 2) * kWyQk + qka];
    S_T_reg[mt][1] = st_h[(v0 + t * 2 + 1) * kWyQk + qka];
    S_T_reg[mt][2] = st_h[(v0 + t * 2) * kWyQk + qkb];
    S_T_reg[mt][3] = st_h[(v0 + t * 2 + 1) * kWyQk + qkb];
  }

  auto prefetch_w_u = [&](int chunk) {
    const int64_t hc = (int64_t)h * NC + chunk;
    const bf16* w_src = w_w + hc * kWyL * kWyQk;
    #pragma unroll
    for (int i = tid; i < kWyL * 16; i += 128) {
      const int r = i >> 4;
      const int c8 = i & 15;
      gdp_cp_async16(&sW[r][c8 * 8], w_src + r * kWyQk + c8 * 8);
    }
    if (tid < kWyL) {
      const bf16* u_ptr = u_w_io + hc * kWyL * kWyVd;
      gdp_cp_async16(&sU[tid][0], u_ptr + tid * kWyVd + v0);
    }
    gdp_cp_commit();
  };

  auto prefetch_k = [&](int chunk) {
    const int64_t hc = (int64_t)h * NC + chunk;
    const bf16* k_src = k_norm + hc * kWyL * kWyQk;
    #pragma unroll
    for (int i = tid; i < kWyL * 16; i += 128) {
      const int r = i >> 4;
      const int c8 = i & 15;
      gdp_cp_async16(&sK[r][c8 * 8], k_src + r * kWyQk + c8 * 8);
    }
    gdp_cp_commit();
  };

  if (NC > 0) prefetch_w_u(0);

  for (int c = 0; c < NC; ++c) {
    const int64_t hc = (int64_t)h * NC + c;
    bf16* sh_dst = s_hist + (hc * kWyVd + v0) * kWyQk;
    bf16* u_ptr = u_w_io + hc * kWyL * kWyVd;

    // 1. Stage FP32 S_T_reg -> BF16 sS[8][128] + precompute sDec[48] while waiting for sW/sU
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int qka = warp * 32 + mt * 16 + g;
      const int qkb = qka + 8;
      sS[t * 2][qka] = f2bf(S_T_reg[mt][0]);
      sS[t * 2 + 1][qka] = f2bf(S_T_reg[mt][1]);
      sS[t * 2][qkb] = f2bf(S_T_reg[mt][2]);
      sS[t * 2 + 1][qkb] = f2bf(S_T_reg[mt][3]);
    }
    const float* g_ptr = g_cum + hc * kWyL;
    const float g_end = g_ptr[kWyL - 1];
    const float dec_end = expf(g_end);
    if (tid < kWyL) sDec[tid] = expf(g_end - g_ptr[tid]);

    gdp_cp_wait<0>();
    __syncthreads();

    // Overlap: launch cp.async for K_norm[c] into sK while computing V_new[c] from sW!
    prefetch_k(c);

    // 1b. Coalesced uint4 store sS[8][128] -> s_hist (128 uint4 = 1 iter/thread!)
    {
      const int r = tid >> 4;
      const int c8 = tid & 15;
      *(reinterpret_cast<uint4*>(sh_dst + r * kWyQk) + c8) = *reinterpret_cast<const uint4*>(&sS[r][c8 * 8]);
    }

    // 3. V_new[48, 8] = U_w - W_w[48, 128] @ S[8, 128]^T via BF16 TC; fold sDec into sVnewT directly!
    if (warp < 3) {
      const int r0 = warp * 16;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int k0 = 0; k0 < kWyQk; k0 += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g][k0 + t * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g + 8][k0 + t * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g][k0 + t * 2 + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[r0 + g + 8][k0 + t * 2 + 8]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[g][k0 + t * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[g][k0 + t * 2 + 8]);
        mma_bf16_m16n8k16(d, a0, a1, a2, a3, b0, b1);
      }
      const int c0 = t * 2;
      const bf16 v00 = f2bf(bf2f(sU[r0 + g][c0]) - d[0]);
      const bf16 v01 = f2bf(bf2f(sU[r0 + g][c0 + 1]) - d[1]);
      const bf16 v02 = f2bf(bf2f(sU[r0 + g + 8][c0]) - d[2]);
      const bf16 v03 = f2bf(bf2f(sU[r0 + g + 8][c0 + 1]) - d[3]);
      const float dec_a = sDec[r0 + g];
      const float dec_b = sDec[r0 + g + 8];
      sVnewT[c0][r0 + g] = f2bf(bf2f(v00) * dec_a);
      sVnewT[c0 + 1][r0 + g] = f2bf(bf2f(v01) * dec_a);
      sVnewT[c0][r0 + g + 8] = f2bf(bf2f(v02) * dec_b);
      sVnewT[c0 + 1][r0 + g + 8] = f2bf(bf2f(v03) * dec_b);
      *reinterpret_cast<uint32_t*>(&sU[r0 + g][c0]) = pack_bf16x2(v00, v01);
      *reinterpret_cast<uint32_t*>(&sU[r0 + g + 8][c0]) = pack_bf16x2(v02, v03);
    }
    gdp_cp_wait<0>();
    __syncthreads();

    // 3b. Read unscaled V_new[48, 8] to register before prefetching next chunk's sU, then store to u_w_io
    uint4 v_save{};
    if (tid < kWyL) v_save = *reinterpret_cast<const uint4*>(&sU[tid][0]);
    if (c + 1 < NC) prefetch_w_u(c + 1);
    if (tid < kWyL) *reinterpret_cast<uint4*>(u_ptr + tid * kWyVd + v0) = v_save;

    // 5. FP32 S_T_reg[128, 8] = dec_end * S_T_reg + K_norm^T[128, 48] @ (dec * V_new)[48, 8] via ldmatrix.x4.trans + BF16 TC!
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      S_T_reg[mt][0] *= dec_end;
      S_T_reg[mt][1] *= dec_end;
      S_T_reg[mt][2] *= dec_end;
      S_T_reg[mt][3] *= dec_end;
    }
    #pragma unroll
    for (int k0 = 0; k0 < kWyL; k0 += 16) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sVnewT[g][k0 + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sVnewT[g][k0 + t * 2 + 8]);
      #pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int q0 = warp * 32 + mt * 16;
        uint32_t a[4];
        gdp_ldmatrix_x4_trans(a, &sK[k0 + ldm_k][q0 + ldm_q]);
        mma_bf16_m16n8k16(S_T_reg[mt], a[0], a[1], a[2], a[3], b0, b1);
      }
    }
    __syncthreads();
  }

  // Store final FP32 S_T_reg back to ssm_state[h, v0..v0+7, 0..127]
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int qka = warp * 32 + mt * 16 + g;
    const int qkb = qka + 8;
    st_h[(v0 + t * 2) * kWyQk + qka] = S_T_reg[mt][0];
    st_h[(v0 + t * 2 + 1) * kWyQk + qka] = S_T_reg[mt][1];
    st_h[(v0 + t * 2) * kWyQk + qkb] = S_T_reg[mt][2];
    st_h[(v0 + t * 2 + 1) * kWyQk + qkb] = S_T_reg[mt][3];
  }
}

// Stage 3 v2: Parallel chunk output with SM120 BF16 TC + SMEM-staged coalesced S_hist[64, 128].
__global__ void __launch_bounds__(128)
gdp_wy_out_v2_k(const bf16* __restrict__ mixed_qkv, int qkv_stride,
                const bf16* __restrict__ k_norm,   // [H, NC, 48, 128]
                const bf16* __restrict__ v_new,    // [H, NC, 48, 64]
                const float* __restrict__ g_cum,   // [H, NC, 48]
                const bf16* __restrict__ s_hist,   // [H, NC, 64, 128]
                bf16* __restrict__ out,            // [M, H, 64]
                int M, int H, int NC) {
  constexpr float kEps = 1e-6f;
  constexpr float kScale = 0.08838834764831845f;
  constexpr int kQkStr = kWyQk + 8;  // 136 bf16
  constexpr int kLStr  = kWyL + 8;   //  56 bf16
  const int c = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int t0 = c * kWyBt;
  const int nt = min(kWyBt, M - t0);
  const int64_t hc = (int64_t)h * NC + c;

  __shared__ __align__(16) bf16 sQ[kWyBt][kQkStr];  //  4,352 B
  __shared__ __align__(16) bf16 sP[kWyBt][kLStr];   //  1,792 B
  __shared__ __align__(16) bf16 sBuf[64][kQkStr];   // 17,408 B (reused: K_norm -> V_new -> S_hist)
  __shared__ float sG[kWyL];
  __shared__ float sExpG[kWyL];
  __shared__ float sInvExpG[kWyL];
  __shared__ int sFastExp;

  if (tid < kWyL) {
    const float gv = g_cum[hc * kWyL + tid];
    sG[tid] = gv;
    sExpG[tid] = expf(gv);
    sInvExpG[tid] = (gv > -40.0f) ? expf(-gv) : 0.0f;
  }
  if (tid == 0) sFastExp = (g_cum[hc * kWyL + kWyL - 1] > -40.0f) ? 1 : 0;

  // 1. Load & normalize Q[16, 128] (BF16) and load K_norm[48, 128] into sBuf
  for (int ti = warp; ti < kWyBt; ti += 4) {
    if (ti < nt) {
      const bf16* q_ptr = mixed_qkv + (int64_t)(t0 + ti) * qkv_stride + (int64_t)h * kWyQk + lane * 4;
      const uint2 qr = __ldg(reinterpret_cast<const uint2*>(q_ptr));
      float q0 = __uint_as_float(qr.x << 16);
      float q1 = __uint_as_float(qr.x & 0xFFFF0000u);
      float q2 = __uint_as_float(qr.y << 16);
      float q3 = __uint_as_float(qr.y & 0xFFFF0000u);
      float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) qn2 += __shfl_xor_sync(0xFFFFFFFFu, qn2, d);
      const float qi = rsqrtf(qn2 + kEps) * kScale;
      uint2 pq;
      pq.x = pack_f32x2_bf16(q0 * qi, q1 * qi);
      pq.y = pack_f32x2_bf16(q2 * qi, q3 * qi);
      *reinterpret_cast<uint2*>(&sQ[ti][lane * 4]) = pq;
    } else {
      *reinterpret_cast<uint2*>(&sQ[ti][lane * 4]) = make_uint2(0u, 0u);
    }
  }
  const bf16* k_src = k_norm + hc * kWyL * kWyQk;
  #pragma unroll
  for (int i = tid; i < kWyL * 16; i += 128) {
    const int r = i >> 4;
    const int c8 = i & 15;
    *reinterpret_cast<uint4*>(&sBuf[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(k_src + r * kWyQk) + c8);
  }
  __syncthreads();

  // 2. Causal intra-chunk scores P[16, 48] = Q @ K^T * exp(G[3t+2] - G[j]) via BF16 TC
  for (int jblk = warp; jblk < 6; jblk += 4) {
    const int j0 = jblk * 8;
    float dp[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < kWyQk; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g][k0 + t * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + t * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g][k0 + t * 2 + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + t * 2 + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sBuf[j0 + g][k0 + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sBuf[j0 + g][k0 + t * 2 + 8]);
      mma_bf16_m16n8k16(dp, a0, a1, a2, a3, b0, b1);
    }
    const int jA = j0 + t * 2, jB = jA + 1;
    const int ra = g, rb = g + 8;
    const int fa = ra * 3 + 2, fb = rb * 3 + 2;
    const bool fast_exp = (sFastExp != 0);
    const float ga = sG[fa], gb = sG[fb];
    const float ea = sExpG[fa], eb = sExpG[fb];
    const float pa0 = (jA <= fa) ? (dp[0] * (fast_exp ? (ea * sInvExpG[jA]) : expf(ga - sG[jA]))) : 0.0f;
    const float pa1 = (jB <= fa) ? (dp[1] * (fast_exp ? (ea * sInvExpG[jB]) : expf(ga - sG[jB]))) : 0.0f;
    const float pb0 = (jA <= fb) ? (dp[2] * (fast_exp ? (eb * sInvExpG[jA]) : expf(gb - sG[jA]))) : 0.0f;
    const float pb1 = (jB <= fb) ? (dp[3] * (fast_exp ? (eb * sInvExpG[jB]) : expf(gb - sG[jB]))) : 0.0f;
    *reinterpret_cast<uint32_t*>(&sP[ra][jA]) = pack_f32x2_bf16(pa0, pa1);
    *reinterpret_cast<uint32_t*>(&sP[rb][jA]) = pack_f32x2_bf16(pb0, pb1);
  }
  __syncthreads();

  // 3. Scale sQ[ti, :] by exp(G[3*ti+2]) and load V_new[48, 64] into sBuf[0..47][0..63]
  for (int ti = 0; ti < kWyBt; ++ti) {
    sQ[ti][tid] = f2bf(bf2f(sQ[ti][tid]) * sExpG[ti * 3 + 2]);
  }
  const bf16* vn_src = v_new + hc * kWyL * kWyVd;
  #pragma unroll
  for (int i = tid; i < kWyL * 8; i += 128) {
    const int r = i >> 3;
    const int c8 = i & 7;
    *reinterpret_cast<uint4*>(&sBuf[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(vn_src + r * kWyVd) + c8);
  }
  __syncthreads();

  float o0[4] = {0.f, 0.f, 0.f, 0.f};
  float o1[4] = {0.f, 0.f, 0.f, 0.f};
  const int v_w0 = warp * 16;

  // 4. Intra-chunk: P[16, 48] @ V_new[48, 16] via BF16 TC (3 k-steps!)
  #pragma unroll
  for (int k0 = 0; k0 < kWyL; k0 += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[g][k0 + t * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k0 + t * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[g][k0 + t * 2 + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[g + 8][k0 + t * 2 + 8]);
    const uint32_t b0_0 = pack_bf16x2(sBuf[k0 + t * 2][v_w0 + g], sBuf[k0 + t * 2 + 1][v_w0 + g]);
    const uint32_t b0_1 = pack_bf16x2(sBuf[k0 + t * 2 + 8][v_w0 + g], sBuf[k0 + t * 2 + 9][v_w0 + g]);
    mma_bf16_m16n8k16(o0, a0, a1, a2, a3, b0_0, b0_1);
    const uint32_t b1_0 = pack_bf16x2(sBuf[k0 + t * 2][v_w0 + 8 + g], sBuf[k0 + t * 2 + 1][v_w0 + 8 + g]);
    const uint32_t b1_1 = pack_bf16x2(sBuf[k0 + t * 2 + 8][v_w0 + 8 + g], sBuf[k0 + t * 2 + 9][v_w0 + 8 + g]);
    mma_bf16_m16n8k16(o1, a0, a1, a2, a3, b1_0, b1_1);
  }
  __syncthreads();

  // 5. Coalesced load S_hist[64, 128] into sBuf[64][136] (64 * 16 = 1024 uint4 -> 8 iters/thread!)
  const bf16* sh_src = s_hist + hc * kWyVd * kWyQk;
  #pragma unroll
  for (int i = tid; i < kWyVd * 16; i += 128) {
    const int r = i >> 4;
    const int c8 = i & 15;
    *reinterpret_cast<uint4*>(&sBuf[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(sh_src + r * kWyQk) + c8);
  }
  __syncthreads();

  // 6. Inter-chunk: Q_scaled[16, 128] @ S_hist[v_w0..+15, 128]^T via BF16 TC (8 k-steps!)
  #pragma unroll
  for (int k0 = 0; k0 < kWyQk; k0 += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[g][k0 + t * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + t * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[g][k0 + t * 2 + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[g + 8][k0 + t * 2 + 8]);
    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&sBuf[v_w0 + g][k0 + t * 2]);
    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&sBuf[v_w0 + g][k0 + t * 2 + 8]);
    mma_bf16_m16n8k16(o0, a0, a1, a2, a3, b0_0, b0_1);
    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sBuf[v_w0 + 8 + g][k0 + t * 2]);
    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sBuf[v_w0 + 8 + g][k0 + t * 2 + 8]);
    mma_bf16_m16n8k16(o1, a0, a1, a2, a3, b1_0, b1_1);
  }

  const int ra = g, rb = g + 8;
  const int c0 = v_w0 + t * 2;
  if (ra < nt) {
    bf16* dst = out + ((int64_t)(t0 + ra) * H + h) * kWyVd;
    *reinterpret_cast<uint32_t*>(dst + c0) = pack_f32x2_bf16(o0[0], o0[1]);
    *reinterpret_cast<uint32_t*>(dst + c0 + 8) = pack_f32x2_bf16(o1[0], o1[1]);
  }
  if (rb < nt) {
    bf16* dst = out + ((int64_t)(t0 + rb) * H + h) * kWyVd;
    *reinterpret_cast<uint32_t*>(dst + c0) = pack_f32x2_bf16(o0[2], o0[3]);
    *reinterpret_cast<uint32_t*>(dst + c0 + 8) = pack_f32x2_bf16(o1[2], o1[3]);
  }
}

GdpPrefillWs& gdp_ws() {
  static GdpPrefillWs ws;
  return ws;
}
inline bool gdp_wy_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_GDP_WY");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}
inline bool gdp_wy_v2_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_GDP_WY_V2");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}
inline bool gdp_wy_split8_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_GDP_WY_SPLIT8");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}
inline bool gdp_conv2d_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_GDP_CONV2D");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

}  // namespace

void ml5_gdp_conv1d_silu(bf16* mixed_qkv, const bf16* conv_w, bf16* conv_state,
                         int M, int C, int qkv_stride, int K_conv, cudaStream_t st,
                         bf16* conv_snaps) {
  if (M <= 0 || C <= 0) return;
  if (K_conv == 4) {
    if (gdp_conv2d_enabled() && M >= kConvTileM * 2 && conv_snaps == nullptr) {
      const int n_tiles = (M + kConvTileM - 1) / kConvTileM;
      const size_t need = (size_t)n_tiles * (size_t)C * 3 * sizeof(bf16);
      auto& ws = gdp_ws();
      if (ws.conv_halo.n < need) ws.conv_halo.alloc(need);
      if ((C & 7) == 0 && (qkv_stride & 7) == 0 &&
          ((reinterpret_cast<uintptr_t>(mixed_qkv) & 15u) == 0) &&
          ((reinterpret_cast<uintptr_t>(conv_w) & 7u) == 0)) {
        const int C8 = C >> 3;
        dim3 g((C8 + 255) / 256, n_tiles);
        gdp_conv1d_save_halo_vec8_k<<<g, 256, 0, st>>>(mixed_qkv, conv_state, static_cast<bf16*>(ws.conv_halo.p),
                                                       M, C, qkv_stride, n_tiles);
        gdp_conv1d_silu_2d_k4_vec8_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, static_cast<const bf16*>(ws.conv_halo.p),
                                                        M, C, qkv_stride);
        return;
      }
      if ((C & 3) == 0 && (qkv_stride & 3) == 0 &&
          ((reinterpret_cast<uintptr_t>(mixed_qkv) & 7u) == 0) &&
          ((reinterpret_cast<uintptr_t>(conv_w) & 7u) == 0)) {
        const int C4 = C >> 2;
        dim3 g((C4 + 255) / 256, n_tiles);
        gdp_conv1d_save_halo_vec4_k<<<g, 256, 0, st>>>(mixed_qkv, conv_state, static_cast<bf16*>(ws.conv_halo.p),
                                                       M, C, qkv_stride, n_tiles);
        gdp_conv1d_silu_2d_k4_vec4_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, static_cast<const bf16*>(ws.conv_halo.p),
                                                        M, C, qkv_stride);
        return;
      }
      dim3 g((C + 255) / 256, n_tiles);
      gdp_conv1d_save_halo_k<<<g, 256, 0, st>>>(mixed_qkv, conv_state, static_cast<bf16*>(ws.conv_halo.p),
                                               M, C, qkv_stride, n_tiles);
      gdp_conv1d_silu_2d_k4_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, static_cast<const bf16*>(ws.conv_halo.p),
                                                M, C, qkv_stride);
      return;
    }
    gdp_conv1d_silu_k4_k<<<(C + 255) / 256, 256, 0, st>>>(mixed_qkv, conv_w, conv_state, conv_snaps, M, C, qkv_stride);
  } else {
    gdp_conv1d_silu_k<<<(C + 255) / 256, 256, 0, st>>>(mixed_qkv, conv_w, conv_state, conv_snaps, M, C, qkv_stride, K_conv);
  }
}

void ml5_gdp_conv1d_silu_batch(bf16* mixed_qkv, const bf16* conv_w, bf16* const* state_ptrs,
                               int B, int C, int qkv_stride, int K_conv, cudaStream_t st) {
  if (B <= 0 || C <= 0) return;
  dim3 g((C + 255) / 256, B);
  if (K_conv == 4) {
    gdp_conv1d_silu_batch_k4_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, state_ptrs, B, C, qkv_stride);
  } else {
    gdp_conv1d_silu_batch_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, state_ptrs, B, C, qkv_stride, K_conv);
  }
}

void ml5_gdp_conv1d_silu_multi(bf16* mixed_qkv, const bf16* conv_w,
                               bf16* const* state_ptrs, bf16* const* snap_ptrs,
                               const int32_t* row_off_d, const int32_t* row_m_d,
                               int S, int C, int qkv_stride, int K_conv, cudaStream_t st) {
  if (S <= 0 || C <= 0) return;
  HIVE_CHECK(K_conv == 4, "ml5_gdp_conv1d_silu_multi requires K_conv == 4");
  dim3 g((C + 255) / 256, S);
  gdp_conv1d_silu_multi_k4_k<<<g, 256, 0, st>>>(
      mixed_qkv, conv_w, state_ptrs, snap_ptrs, row_off_d, row_m_d, S, C, qkv_stride);
}

void ml5_gdp_recur(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                   const float* A_log, const float* dt_bias,
                   bool has_lower_bound, float lower_bound,
                   float* ssm_state, bf16* out,
                   int M, int H, int num_hh, int qk_dim, int v_dim,
                   cudaStream_t st, float* ssm_snaps) {
  if (M <= 0) return;
  HIVE_CHECK(qk_dim == 128 && v_dim == 64, "ml5_gdp_recur requires qk_dim=128 and v_dim=64");
  if (gdp_wy_enabled() && M >= 64 && num_hh == 3 && ssm_snaps == nullptr) {
    const int NC = (M + kWyBt - 1) / kWyBt;
    const size_t hc = (size_t)H * (size_t)NC;
    auto& ws = gdp_ws();
    auto ensure = [](DevBuf& b, size_t bytes) {
      if (b.n < bytes) b.alloc(bytes);
    };
    ensure(ws.g_cum, hc * kWyL * sizeof(float));
    if (gdp_wy_v2_enabled()) {
      ensure(ws.k_norm_bf, hc * kWyL * kWyQk * sizeof(bf16));
      ensure(ws.w_w_bf, hc * kWyL * kWyQk * sizeof(bf16));
      ensure(ws.u_w_bf, hc * kWyL * kWyVd * sizeof(bf16));
      ensure(ws.s_hist_bf, hc * kWyVd * kWyQk * sizeof(bf16));

      gdp_wy_prep_v2_k<<<dim3(NC, H), 128, 0, st>>>(
          mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
          M, H, NC,
          static_cast<bf16*>(ws.k_norm_bf.p), static_cast<bf16*>(ws.w_w_bf.p),
          static_cast<bf16*>(ws.u_w_bf.p), static_cast<float*>(ws.g_cum.p));
      if (gdp_wy_split8_enabled()) {
        gdp_wy_recur_v2_split8_k<<<dim3(H, 8), 128, 0, st>>>(
            static_cast<const bf16*>(ws.k_norm_bf.p), static_cast<const bf16*>(ws.w_w_bf.p),
            static_cast<bf16*>(ws.u_w_bf.p), static_cast<const float*>(ws.g_cum.p),
            static_cast<bf16*>(ws.s_hist_bf.p), ssm_state, H, NC);
      } else {
        gdp_wy_recur_v2_k<<<dim3(H, 4), 128, 0, st>>>(
            static_cast<const bf16*>(ws.k_norm_bf.p), static_cast<const bf16*>(ws.w_w_bf.p),
            static_cast<bf16*>(ws.u_w_bf.p), static_cast<const float*>(ws.g_cum.p),
            static_cast<bf16*>(ws.s_hist_bf.p), ssm_state, H, NC);
      }
      gdp_wy_out_v2_k<<<dim3(NC, H), 128, 0, st>>>(
          mixed_qkv, qkv_stride,
          static_cast<const bf16*>(ws.k_norm_bf.p), static_cast<const bf16*>(ws.u_w_bf.p),
          static_cast<const float*>(ws.g_cum.p), static_cast<const bf16*>(ws.s_hist_bf.p),
          out, M, H, NC);
      return;
    }
    ensure(ws.k_norm, hc * kWyL * kWyQk * sizeof(float));
    ensure(ws.w_w, hc * kWyL * kWyQk * sizeof(float));
    ensure(ws.u_w, hc * kWyL * kWyVd * sizeof(float));
    ensure(ws.s_hist, hc * kWyVd * kWyQk * sizeof(float));

    gdp_wy_prep_k<<<dim3(NC, H), 128, 0, st>>>(
        mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
        M, H, NC,
        static_cast<float*>(ws.k_norm.p), static_cast<float*>(ws.w_w.p),
        static_cast<float*>(ws.u_w.p), static_cast<float*>(ws.g_cum.p));
    gdp_wy_recur_k<<<dim3(H, 4), 128, 0, st>>>(
        static_cast<const float*>(ws.k_norm.p), static_cast<const float*>(ws.w_w.p),
        static_cast<float*>(ws.u_w.p), static_cast<const float*>(ws.g_cum.p),
        static_cast<float*>(ws.s_hist.p), ssm_state, H, NC);
    gdp_wy_out_k<<<dim3(NC, H), 128, 0, st>>>(
        mixed_qkv, qkv_stride,
        static_cast<const float*>(ws.k_norm.p), static_cast<const float*>(ws.u_w.p),
        static_cast<const float*>(ws.g_cum.p), static_cast<const float*>(ws.s_hist.p),
        out, M, H, NC);
    return;
  }
  gdp_recur_splitv_k<0><<<dim3(H * 8, 1), 128, 0, st>>>(
      mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
      ssm_state, ssm_snaps, nullptr, nullptr, nullptr, nullptr, out, M, H, num_hh);
}

void ml5_gdp_recur_batch(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                         const float* A_log, const float* dt_bias,
                         bool has_lower_bound, float lower_bound,
                         float* const* ssm_ptrs, bf16* out,
                         int B, int H, int num_hh, int qk_dim, int v_dim,
                         cudaStream_t st) {
  if (B <= 0) return;
  HIVE_CHECK(qk_dim == 128 && v_dim == 64, "ml5_gdp_recur_batch requires qk_dim=128 and v_dim=64");
  gdp_recur_splitv_k<1><<<dim3(H * 8, B), 128, 0, st>>>(
      mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
      nullptr, nullptr, ssm_ptrs, nullptr, nullptr, nullptr, out, B, H, num_hh);
}

void ml5_gdp_recur_multi(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                         const float* A_log, const float* dt_bias,
                         bool has_lower_bound, float lower_bound,
                         float* const* ssm_ptrs, float* const* snap_ptrs,
                         const int32_t* row_off_d, const int32_t* row_m_d,
                         bf16* out, int S, int H, int num_hh, int qk_dim, int v_dim,
                         cudaStream_t st) {
  if (S <= 0) return;
  HIVE_CHECK(qk_dim == 128 && v_dim == 64, "ml5_gdp_recur_multi requires qk_dim=128 and v_dim=64");
  gdp_recur_splitv_k<2><<<dim3(H * 8, S), 128, 0, st>>>(
      mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
      nullptr, nullptr, ssm_ptrs, snap_ptrs, row_off_d, row_m_d, out, S, H, num_hh);
}

void ml5_gdp_o_norm(const bf16* x, const bf16* gate, int gate_stride, const bf16* weight, float eps,
                    int M, int H, int v_dim, bf16* out, cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(v_dim <= 64, "ml5_gdp_o_norm supports v_dim <= 64");
  const int total = M * H;
  if (v_dim == 64 && (gate_stride & 1) == 0 &&
      ((reinterpret_cast<uintptr_t>(x) & 3u) == 0) &&
      ((reinterpret_cast<uintptr_t>(gate) & 3u) == 0) &&
      ((reinterpret_cast<uintptr_t>(weight) & 3u) == 0) &&
      ((reinterpret_cast<uintptr_t>(out) & 3u) == 0)) {
    const int warps = (total <= 192) ? 2 : 4;
    gdp_o_norm_v64_vec2_k<<<(total + warps - 1) / warps, warps * 32, 0, st>>>(
        x, gate, gate_stride, weight, eps, M, H, out);
    return;
  }
  constexpr int kWarps = 8;
  gdp_o_norm_k<<<(total + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(
      x, gate, gate_stride, weight, eps, M, H, v_dim, out);
}

void ml5_gdp_prealloc_ws(int max_M, int H, int conv_dim, int num_hh) {
  if (max_M < 64 || H <= 0) return;
  auto& ws = gdp_ws();
  auto ensure = [](DevBuf& b, size_t bytes) {
    if (b.n < bytes) b.alloc(bytes);
  };
  if (gdp_conv2d_enabled() && max_M >= kConvTileM * 2 && conv_dim > 0) {
    const int n_tiles = (max_M + kConvTileM - 1) / kConvTileM;
    ensure(ws.conv_halo, (size_t)n_tiles * (size_t)conv_dim * 3 * sizeof(bf16));
  }
  if (gdp_wy_enabled() && num_hh == 3) {
    const int NC = (max_M + kWyBt - 1) / kWyBt;
    const size_t hc = (size_t)H * (size_t)NC;
    ensure(ws.g_cum, hc * kWyL * sizeof(float));
    if (gdp_wy_v2_enabled()) {
      ensure(ws.k_norm_bf, hc * kWyL * kWyQk * sizeof(bf16));
      ensure(ws.w_w_bf, hc * kWyL * kWyQk * sizeof(bf16));
      ensure(ws.u_w_bf, hc * kWyL * kWyVd * sizeof(bf16));
      ensure(ws.s_hist_bf, hc * kWyVd * kWyQk * sizeof(bf16));
    } else {
      ensure(ws.k_norm, hc * kWyL * kWyQk * sizeof(float));
      ensure(ws.w_w, hc * kWyL * kWyQk * sizeof(float));
      ensure(ws.u_w, hc * kWyL * kWyVd * sizeof(float));
      ensure(ws.s_hist, hc * kWyVd * kWyQk * sizeof(float));
    }
  }
}

}  // namespace hive::ml5
