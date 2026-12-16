// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Optimized SM120 CUDA kernels for the Gemma 4 NVFP4 System One decision engine (hive/decision/decision_kernels.h).
#include "hive/decision/decision_kernels.h"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "hive/common.h"

namespace hive::decision::k {

namespace {

constexpr int kNT = 256;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kFp4Max = 6.0f;
constexpr float kE4m3Max = 448.0f;

__device__ __forceinline__ float rnd_bf16(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i]     = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float block_sum(float v) {
  __shared__ float red[32];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = l < (int)(blockDim.x >> 5) ? red[l] : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ uint8_t f32_to_e2m1(float q) {
  const float a = fabsf(q);
  uint32_t code = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
                + (a > 2.50f) + (a >= 3.50f) + (a > 5.00f);
  const uint32_t sign = (__float_as_uint(q) >> 28) & 8u;
  return (uint8_t)(code | sign);
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t nibble) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nibble & 7u];
  return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_u8(float v) {
  __nv_fp8_e4m3 e(v);
  return *reinterpret_cast<const uint8_t*>(&e);
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t raw) {
  const __nv_fp8_e4m3 e = *reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
  return float(e);
}

__device__ __forceinline__ size_t swizzle_offset(int row, int g, int groups_padded) {
  const size_t tile_row = (size_t)(row / kTileRows);
  const size_t r_in = (size_t)(row % kTileRows);
  const size_t tile_col = (size_t)(g / kTileCols);
  const size_t c_in = (size_t)(g % kTileCols);
  const size_t run = r_in % kTileRuns;
  const size_t sub = r_in / kTileRuns;
  const size_t tiles_per_row = (size_t)(groups_padded / kTileCols);
  return (tile_row * tiles_per_row + tile_col) * 512 + run * 16 + sub * 4 + c_in;
}

// Quantize one group of 16 floats split across two adjacent lanes (even lane = elements 0..7, odd lane = elements 8..15).
// Achieves 100% contiguous 16-byte LDG.128 loads and 100% contiguous 4-byte STG.32 stores across every warp!
__device__ __forceinline__ void quantize_half_group16(const float (&v)[8], float global_scale,
                                                      uint32_t& packed4_out, uint8_t& scale_out) {
  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(v[i]));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
  const float gs_f = fminf(peak * (global_scale / kFp4Max), kE4m3Max);
  scale_out = f32_to_e4m3_u8(gs_f);
  const float wide = e4m3_u8_to_f32(scale_out);
  const float factor = (wide > 0.f) ? (global_scale / wide) : 0.f;
  uint32_t w = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = f32_to_e2m1(v[2 * i] * factor);
    const uint32_t hi = f32_to_e2m1(v[2 * i + 1] * factor);
    w |= (lo | (hi << 4)) << (8 * i);
  }
  packed4_out = w;
}

// ---- NVFP4 scale swizzle (weights) -----------------------------------------------------------------------------------------------

__global__ void nvfp4_swizzle_scales_kernel(const uint8_t* __restrict__ src, int rows, int groups, int groups_padded,
                                            uint8_t* __restrict__ dst) {
  const int row = blockIdx.x;
  for (int g = threadIdx.x; g < groups_padded; g += blockDim.x) {
    const uint8_t val = (row < rows && g < groups) ? src[(size_t)row * groups + g] : 0u;
    dst[swizzle_offset(row, g, groups_padded)] = val;
  }
}

// ---- Coalesced vectorized NVFP4 activation quantization (1 thread = 8 elements = 1 contiguous uint4 load -> 1 uint32 store) ------
// Adjacent thread pairs (2*g, 2*g+1) cooperate via 1 warp shuffle to compute each 16-element group's E4M3 scale.
// Mode 0: plain bf16 -> nvfp4
// Mode 1: Gemma4 RMSNorm(x, w, eps) -> bf16 -> nvfp4
// Mode 2: gelu_tanh(gate) * up -> bf16 -> nvfp4
template <int Mode>
__global__ void nvfp4_quantize_vec_kernel(const bf16* __restrict__ x, const bf16* __restrict__ second,
                                          int rows, int padded_rows, int K, float eps, float global_scale,
                                          uint8_t* __restrict__ packed, uint8_t* __restrict__ swizzled) {
  const int row = blockIdx.x;
  const int nv = K / 8;
  const int groups = K / kGroup;
  const int groups_padded = ((groups + kTileCols - 1) / kTileCols) * kTileCols;

  if (row >= rows) {
    if (row < padded_rows) {
      uint32_t* prow = reinterpret_cast<uint32_t*>(packed + (size_t)row * (K / 2));
      for (int i = threadIdx.x; i < nv; i += blockDim.x) prow[i] = 0u;
    }
    for (int g = threadIdx.x; g < groups_padded; g += blockDim.x)
      swizzled[swizzle_offset(row, g, groups_padded)] = 0u;
    return;
  }

  const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)row * K);
  const uint4* sv = (Mode == 2) ? reinterpret_cast<const uint4*>(second + (size_t)row * K)
                                : reinterpret_cast<const uint4*>(second);
  uint32_t* prow = reinterpret_cast<uint32_t*>(packed + (size_t)row * (K / 2));

  float inv_rms = 1.f;
  if constexpr (Mode == 1) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
      float v[8];
      unpack8(xv[i], v);
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += v[e] * v[e];
    }
    inv_rms = rsqrtf(block_sum(ss) / K + eps);
  }

  // Loop over nv = K / 8 (always even since K % 64 == 0), so adjacent lanes (2k, 2k+1) are always both active!
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float v[8];
    unpack8(xv[i], v);
    if constexpr (Mode == 1) {
      if (sv) {
        float w[8];
        unpack8(sv[i], w);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = rnd_bf16(v[e] * inv_rms * w[e]);
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = rnd_bf16(v[e] * inv_rms);
      }
    } else if constexpr (Mode == 2) {
      float u[8];
      unpack8(sv[i], u);
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = rnd_bf16(gelu_tanh(v[e]) * u[e]);
    }
    uint32_t pk4;
    uint8_t sc;
    quantize_half_group16(v, global_scale, pk4, sc);
    prow[i] = pk4;
    if ((i & 1) == 0) {
      swizzled[swizzle_offset(row, i >> 1, groups_padded)] = sc;
    }
  }
  for (int g = groups + threadIdx.x; g < groups_padded; g += blockDim.x) {
    swizzled[swizzle_offset(row, g, groups_padded)] = 0u;
  }
}

// Fused: h = bf16((h + bf16(rmsnorm(y)*post_w)) * scalar) + next-norm + NVFP4 quantize in ONE coalesced pass!
// Holds up to 3 uint4 chunks (24 elements) per thread in registers -> covers H <= 256 * 24 = 6144 (Gemma 4 31B H=5376: nv=672).
__global__ void add_postnorm_rmsnorm_nvfp4_kernel(bf16* __restrict__ h, const bf16* __restrict__ y,
                                                  const bf16* __restrict__ post_w, const bf16* __restrict__ scalar,
                                                  const bf16* __restrict__ next_w, int rows, int padded_rows, int H,
                                                  float eps, float next_global_scale,
                                                  uint8_t* __restrict__ packed, uint8_t* __restrict__ swizzled) {
  const int row = blockIdx.x;
  const int nv = H / 8;
  const int groups = H / kGroup;
  const int groups_padded = ((groups + kTileCols - 1) / kTileCols) * kTileCols;

  if (row >= rows) {
    if (row < padded_rows) {
      uint32_t* prow = reinterpret_cast<uint32_t*>(packed + (size_t)row * (H / 2));
      for (int i = threadIdx.x; i < nv; i += blockDim.x) prow[i] = 0u;
    }
    for (int g = threadIdx.x; g < groups_padded; g += blockDim.x)
      swizzled[swizzle_offset(row, g, groups_padded)] = 0u;
    return;
  }

  constexpr int kMaxV = 3;  // 256 * 3 * 8 = 6144 >= 5376
  const uint4* yv = reinterpret_cast<const uint4*>(y + (size_t)row * H);
  uint4* hv = reinterpret_cast<uint4*>(h + (size_t)row * H);
  const uint4* pw = reinterpret_cast<const uint4*>(post_w);
  const uint4* nw = reinterpret_cast<const uint4*>(next_w);
  uint32_t* prow = reinterpret_cast<uint32_t*>(packed + (size_t)row * (H / 2));

  float yreg[kMaxV][8];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < kMaxV; ++j) {
    const int i = threadIdx.x + j * kNT;
    if (i < nv) {
      unpack8(yv[i], yreg[j]);
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += yreg[j][e] * yreg[j][e];
    }
  }
  const float inv1 = rsqrtf(block_sum(ss) / H + eps);
  const float sc = scalar ? __bfloat162float(*scalar) : 1.f;

  float ss2 = 0.f;
#pragma unroll
  for (int j = 0; j < kMaxV; ++j) {
    const int i = threadIdx.x + j * kNT;
    if (i < nv) {
      float hr[8], pr[8];
      unpack8(hv[i], hr);
      unpack8(pw[i], pr);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float t = rnd_bf16(hr[e] + rnd_bf16(yreg[j][e] * inv1 * pr[e]));
        if (scalar) t = rnd_bf16(t * sc);
        yreg[j][e] = t;
        ss2 += t * t;
      }
      hv[i] = pack8(yreg[j]);
    }
  }
  const float inv2 = rsqrtf(block_sum(ss2) / H + eps);

#pragma unroll
  for (int j = 0; j < kMaxV; ++j) {
    const int i = threadIdx.x + j * kNT;
    if (i < nv) {
      float nr[8];
      unpack8(nw[i], nr);
#pragma unroll
      for (int e = 0; e < 8; ++e) yreg[j][e] = rnd_bf16(yreg[j][e] * inv2 * nr[e]);
      uint32_t pk4;
      uint8_t qsc;
      quantize_half_group16(yreg[j], next_global_scale, pk4, qsc);
      prow[i] = pk4;
      if ((i & 1) == 0) {
        swizzled[swizzle_offset(row, i >> 1, groups_padded)] = qsc;
      }
    }
  }
  for (int g = groups + threadIdx.x; g < groups_padded; g += blockDim.x) {
    swizzled[swizzle_offset(row, g, groups_padded)] = 0u;
  }
}

__global__ void nvfp4_dequant_bf16_kernel(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                          float inv_global, int N, int K, bf16* __restrict__ out) {
  const int row = blockIdx.x;
  const int groups = K / kGroup;
  const uint8_t* prow = packed + (size_t)row * (K / 2);
  const uint8_t* srow = scales + (size_t)row * groups;
  bf16* orow = out + (size_t)row * K;
  for (int i = threadIdx.x; i < K / 2; i += blockDim.x) {
    const uint8_t b = prow[i];
    const float sc = e4m3_u8_to_f32(srow[i >> 3]) * inv_global;
    orow[2 * i]     = __float2bfloat16(e2m1_to_f32(b & 0xFu) * sc);
    orow[2 * i + 1] = __float2bfloat16(e2m1_to_f32(b >> 4) * sc);
  }
}

// ---- Gemma 4 text ops (vectorized) -----------------------------------------------------------------------------------------------

__global__ void embed_kernel(const bf16* __restrict__ E, const int32_t* __restrict__ ids, int H, float scale, bf16* __restrict__ out) {
  const int row = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(E + (size_t)ids[row] * H);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)row * H);
  const int nv = H / 8;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float f[8];
    unpack8(src[i], f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= scale;
    dst[i] = pack8(f);
  }
}

__global__ void rmsnorm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, int H, float eps, bf16* __restrict__ out) {
  const int row = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)row * H);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)row * H);
  const int nv = H / 8;
  float ss = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float f[8];
    unpack8(src[i], f);
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += f[e] * f[e];
  }
  const float inv = rsqrtf(block_sum(ss) / H + eps);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float f[8], ww[8];
    unpack8(src[i], f);
    if (wv) unpack8(wv[i], ww);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] = wv ? (f[e] * inv * ww[e]) : (f[e] * inv);
    dst[i] = pack8(f);
  }
}

__global__ void add_postnorm_kernel(bf16* __restrict__ h, const bf16* __restrict__ y, const bf16* __restrict__ w, int H, float eps,
                                    const bf16* __restrict__ scalar) {
  const int row = blockIdx.x;
  uint4* hv = reinterpret_cast<uint4*>(h + (size_t)row * H);
  const uint4* yv = reinterpret_cast<const uint4*>(y + (size_t)row * H);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  const int nv = H / 8;
  float ss = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float f[8];
    unpack8(yv[i], f);
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += f[e] * f[e];
  }
  const float inv = rsqrtf(block_sum(ss) / H + eps);
  const float sc = scalar ? __bfloat162float(*scalar) : 1.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float hh[8], yy[8], ww[8];
    unpack8(hv[i], hh);
    unpack8(yv[i], yy);
    unpack8(wv[i], ww);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float t = rnd_bf16(hh[e] + rnd_bf16(yy[e] * inv * ww[e]));
      if (scalar) t = rnd_bf16(t * sc);
      hh[e] = t;
    }
    hv[i] = pack8(hh);
  }
}

__global__ void gelu_mul_kernel(const bf16* __restrict__ g, const bf16* __restrict__ u, int I, bf16* __restrict__ out) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < I / 8) {
    const uint4* gv = reinterpret_cast<const uint4*>(g + (size_t)row * I);
    const uint4* uv = reinterpret_cast<const uint4*>(u + (size_t)row * I);
    uint4* ov = reinterpret_cast<uint4*>(out + (size_t)row * I);
    float fg[8], fu[8];
    unpack8(gv[i], fg);
    unpack8(uv[i], fu);
#pragma unroll
    for (int e = 0; e < 8; ++e) fg[e] = gelu_tanh(fg[e]) * fu[e];
    ov[i] = pack8(fg);
  }
}

__global__ void head_norm_rope_kernel(const bf16* __restrict__ x, int heads, int D, const bf16* __restrict__ w, float eps,
                                      const float* __restrict__ inv_freq, const int32_t* __restrict__ pos, bf16* __restrict__ out) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int half = D / 2;
  const bf16* src = x + ((size_t)row * heads + h) * D;
  bf16* dst = out + ((size_t)row * heads + h) * D;
  const int i = threadIdx.x;
  float a = 0.f, b = 0.f;
  if (i < half) {
    a = __bfloat162float(src[i]);
    b = __bfloat162float(src[i + half]);
  }
  const float inv = rsqrtf(block_sum(a * a + b * b) / D + eps);
  if (i >= half) return;
  a *= inv;
  b *= inv;
  if (w) {
    a *= __bfloat162float(w[i]);
    b *= __bfloat162float(w[i + half]);
  }
  a = rnd_bf16(a);
  b = rnd_bf16(b);
  if (inv_freq) {
    const float f = inv_freq[i];
    if (f != 0.f) {
      float sn, cs;
      sincosf((float)pos[row] * f, &sn, &cs);
      const float a2 = a * cs - b * sn;
      const float b2 = b * cs + a * sn;
      a = a2;
      b = b2;
    }
  }
  dst[i] = __float2bfloat16(a);
  dst[i + half] = __float2bfloat16(b);
}

// Fused Q/K/V head_norm_rope: grid.y covers H + Hkv (+ Hkv when v_in != nullptr).
// When v_in == nullptr (k_eq_v = true), K blocks write BOTH k_out (k_norm + RoPE) AND v_out (v_norm, no weight) in one pass!
__global__ void head_norm_rope_qkv_kernel(bf16* __restrict__ q, bf16* __restrict__ k,
                                          const bf16* __restrict__ v_in, bf16* __restrict__ v_out,
                                          int H, int Hkv, int D,
                                          const bf16* __restrict__ q_w, const bf16* __restrict__ k_w,
                                          float eps, const float* __restrict__ inv_freq, const int32_t* __restrict__ pos) {
  const int row = blockIdx.x;
  const int hy = blockIdx.y;
  const int half = D / 2;
  const int i = threadIdx.x;

  if (hy < H) {
    // Q head
    bf16* ptr = q + ((size_t)row * H + hy) * D;
    float a = (i < half) ? __bfloat162float(ptr[i]) : 0.f;
    float b = (i < half) ? __bfloat162float(ptr[i + half]) : 0.f;
    const float inv = rsqrtf(block_sum(a * a + b * b) / D + eps);
    if (i >= half) return;
    a = rnd_bf16(a * inv * __bfloat162float(q_w[i]));
    b = rnd_bf16(b * inv * __bfloat162float(q_w[i + half]));
    const float f = inv_freq[i];
    if (f != 0.f) {
      float sn, cs;
      sincosf((float)pos[row] * f, &sn, &cs);
      const float a2 = a * cs - b * sn;
      b = b * cs + a * sn;
      a = a2;
    }
    ptr[i] = __float2bfloat16(a);
    ptr[i + half] = __float2bfloat16(b);
  } else if (hy < H + Hkv) {
    // K head (and V head when v_in == nullptr)
    const int kh = hy - H;
    bf16* kptr = k + ((size_t)row * Hkv + kh) * D;
    float a = (i < half) ? __bfloat162float(kptr[i]) : 0.f;
    float b = (i < half) ? __bfloat162float(kptr[i + half]) : 0.f;
    const float inv = rsqrtf(block_sum(a * a + b * b) / D + eps);
    if (i >= half) return;
    const float va = a * inv;
    const float vb = b * inv;
    if (!v_in) {
      bf16* vptr = v_out + ((size_t)row * Hkv + kh) * D;
      vptr[i] = __float2bfloat16(va);
      vptr[i + half] = __float2bfloat16(vb);
    }
    a = rnd_bf16(va * __bfloat162float(k_w[i]));
    b = rnd_bf16(vb * __bfloat162float(k_w[i + half]));
    const float f = inv_freq[i];
    if (f != 0.f) {
      float sn, cs;
      sincosf((float)pos[row] * f, &sn, &cs);
      const float a2 = a * cs - b * sn;
      b = b * cs + a * sn;
      a = a2;
    }
    kptr[i] = __float2bfloat16(a);
    kptr[i + half] = __float2bfloat16(b);
  } else {
    // Explicit V head (v_in != nullptr)
    const int vh = hy - H - Hkv;
    const bf16* src = v_in + ((size_t)row * Hkv + vh) * D;
    bf16* dst = v_out + ((size_t)row * Hkv + vh) * D;
    float a = (i < half) ? __bfloat162float(src[i]) : 0.f;
    float b = (i < half) ? __bfloat162float(src[i + half]) : 0.f;
    const float inv = rsqrtf(block_sum(a * a + b * b) / D + eps);
    if (i >= half) return;
    dst[i] = __float2bfloat16(a * inv);
    dst[i + half] = __float2bfloat16(b * inv);
  }
}

__global__ void gather_rows_kernel(const bf16* __restrict__ src, const int32_t* __restrict__ idx, int row_elems, bf16* __restrict__ dst) {
  const int out_row = blockIdx.x;
  const int src_row = idx[out_row];
  const uint4* s = reinterpret_cast<const uint4*>(src + (size_t)src_row * row_elems);
  uint4* d = reinterpret_cast<uint4*>(dst + (size_t)out_row * row_elems);
  const int nv = row_elems / 8;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) d[i] = s[i];
}

__global__ void bf16_to_f32_kernel(const bf16* __restrict__ src, size_t n, float* __restrict__ dst) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void softcap_f32_kernel(float* __restrict__ logits, size_t n, float cap) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

// ---- FlashAttention v2: SM120 BF16 Tensor Core + cp.async 16B + ldmatrix.x4(.trans) + zero-copy k_gather + flat worklist ---------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int D_REAL, int D_PAD, int M, int DS, int KT>
struct FaCfg {
  static constexpr int RG = M / 16;
  static constexpr int NW = RG * DS;
  static constexpr int NT = NW * 32;
  static constexpr int NQ = (KT / DS) / 8;         // 8-key tiles per warp in QK^T
  static constexpr int DW = D_PAD / DS;            // output cols per warp in PV
  static constexpr int NO = DW / 8;                // 8-col tiles per warp in PV (always even)
  static constexpr int QS = D_PAD + 8;             // bf16 stride (16B aligned, odd 16B multiple -> low bank conflicts)
  static constexpr int KS = D_PAD + 8;
  static constexpr int PS = KT + 8;
  static constexpr size_t Q_BYTES = (size_t)M * QS * 2;
  static constexpr size_t K_BYTES = (size_t)KT * KS * 2;
  static constexpr size_t V_BYTES = (size_t)KT * KS * 2;
  static constexpr size_t P_BYTES = (DS > 1) ? ((size_t)M * PS * 2) : 0;
  static constexpr size_t RED_BYTES = (DS > 1) ? ((size_t)RG * DS * 16 * 4) : 0;
  static constexpr size_t SMEM = Q_BYTES + K_BYTES + V_BYTES + P_BYTES + 2 * RED_BYTES;
  static_assert(D_REAL % 8 == 0 && D_PAD % 16 == 0 && M % 16 == 0, "FA alignment");
  static_assert(KT % (DS * 8) == 0 && KT % 16 == 0 && NO % 2 == 0, "FA tile dims");
  static_assert(SMEM <= 98304, "FA smem <= 96 KB");
};

template <int D_REAL, int D_PAD, int M, int DS, int KT>
__global__ void __launch_bounds__(FaCfg<D_REAL, D_PAD, M, DS, KT>::NT, 1)
flash_attn_v2_kernel(const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V, bf16* __restrict__ O,
                     const VSeq* __restrict__ seqs, const FaTile* __restrict__ tiles, int H, int Hkv,
                     const int32_t* __restrict__ k_gather, const int32_t* __restrict__ qlim) {
  using C = FaCfg<D_REAL, D_PAD, M, DS, KT>;
  extern __shared__ __align__(128) uint8_t smem[];
  bf16* sQ = reinterpret_cast<bf16*>(smem);
  bf16* sK = reinterpret_cast<bf16*>(smem + C::Q_BYTES);
  bf16* sV = reinterpret_cast<bf16*>(smem + C::Q_BYTES + C::K_BYTES);
  bf16* sP = (DS > 1) ? reinterpret_cast<bf16*>(smem + C::Q_BYTES + C::K_BYTES + C::V_BYTES) : nullptr;
  float* red_m = (DS > 1) ? reinterpret_cast<float*>(smem + C::Q_BYTES + C::K_BYTES + C::V_BYTES + C::P_BYTES) : nullptr;
  float* red_l = (DS > 1) ? (red_m + C::RG * DS * 16) : nullptr;

  const FaTile tl = tiles[blockIdx.x];
  const int g = blockIdx.y;
  const VSeq sq = seqs[tl.seq_i];
  const int ratio = H / Hkv;
  const int rows = sq.q_len * ratio;
  const int r0 = tl.mtile * M;
  if (r0 >= rows) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rg = warp / DS;
  const int ds = warp % DS;
  const int gq = lane >> 2;
  const int c = lane & 3;

  // Block-wide key tile range [k_min, k_max]
  const int offset = sq.k_len - sq.q_len;
  const int qi_first = r0 / ratio;
  const int qi_last = (min(rows, r0 + M) - 1) / ratio;
  int k_min = 0, k_max = sq.k_len - 1;
  if (sq.causal) {
    if (sq.window > 0) {
      const int lo0 = offset + qi_first - (sq.window - 1);
      k_min = lo0 > 0 ? lo0 : 0;
    }
    if (!qlim) {
      k_max = min(sq.k_len - 1, offset + qi_last);
    } else {
      int mx = offset + qi_last;
      for (int q = qi_first; q <= qi_last; ++q) {
        const int lim = qlim[sq.q_start + q];
        if (lim > mx) mx = lim;
      }
      k_max = min(sq.k_len - 1, mx);
    }
  }
  const int t_lo = k_min / KT;
  const int t_hi = (k_max >= k_min) ? (k_max / KT) : (t_lo - 1);

  // Helper: issue 16B cp.async for K or V tile t into sK or sV (D_REAL is multiple of 8 bf16 = 16 B)
  constexpr int kVecReal = D_REAL / 8;
  constexpr int kVecPad = D_PAD / 8;
  auto load_kv = [&](int t, bool is_v) {
    if (t <= t_hi) {
      const int j0 = t * KT;
      const bf16* src_base = is_v ? V : K;
      bf16* dst_base = is_v ? sV : sK;
      for (int x = tid; x < KT * kVecPad; x += C::NT) {
        const int kk = x / kVecPad;
        const int cv = x % kVecPad;
        const int j = j0 + kk;
        bf16* dst = dst_base + kk * C::KS + cv * 8;
        if (j < sq.k_len && cv < kVecReal) {
          const int row_k = k_gather ? k_gather[sq.k_start + j] : (sq.k_start + j);
          const bf16* src = src_base + ((size_t)row_k * Hkv + g) * D_REAL + cv * 8;
          cp_async16(dst, src);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    cp_async_commit();
  };

  // Load Q tile via 16B cp.async + prefetch K of first tile!
  for (int x = tid; x < M * kVecPad; x += C::NT) {
    const int row = x / kVecPad;
    const int cv = x % kVecPad;
    const int r = r0 + row;
    bf16* dst = sQ + row * C::QS + cv * 8;
    if (r < rows && cv < kVecReal) {
      const int qi = r / ratio;
      const int h = g * ratio + (r % ratio);
      const bf16* src = Q + ((size_t)(sq.q_start + qi) * H + h) * D_REAL + cv * 8;
      cp_async16(dst, src);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_async_commit();
  if (t_lo <= t_hi) load_kv(t_lo, false);

  // Per-lane query row bounds
  const int rowA = rg * 16 + gq;
  const int rowB = rowA + 8;
  const int rA = r0 + rowA;
  const int rB = r0 + rowB;
  const int qiA = rA / ratio;
  const int qiB = rB / ratio;

  auto row_lo = [&](int r, int qi) -> int {
    if (r >= rows) return sq.k_len;
    if (!sq.causal || sq.window <= 0) return 0;
    const int lo = offset + qi - (sq.window - 1);
    return lo > 0 ? lo : 0;
  };
  auto row_hi = [&](int r, int qi) -> int {
    if (r >= rows) return -1;
    if (!sq.causal) return sq.k_len - 1;
    if (qlim) {
      const int lim = qlim[sq.q_start + qi];
      return lim < sq.k_len ? lim : (sq.k_len - 1);
    }
    const int hi = offset + qi;
    return hi < sq.k_len ? hi : (sq.k_len - 1);
  };
  const int loA = row_lo(rA, qiA), hiA = row_hi(rA, qiA);
  const int loB = row_lo(rB, qiB), hiB = row_hi(rB, qiB);
  const int block_pmin = offset + qi_first;
  const int block_pmax = offset + qi_last;

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[C::NO][4];
#pragma unroll
  for (int no = 0; no < C::NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int kq0 = ds * (KT / DS);
  const int dbase = ds * C::DW;
  const int q_ld_row = rg * 16 + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  for (int t = t_lo; t <= t_hi; ++t) {
    const int j0 = t * KT;
    // Wait for K[t] (and Q on t == t_lo), then immediately issue V[t] to overlap with Q @ K[t]^T!
    cp_async_wait<0>();
    __syncthreads();
    load_kv(t, true);

    // 1. Q @ K^T via ldmatrix.x4 (Q) + ldmatrix.x2 (K)
    float s[C::NQ][4];
#pragma unroll
    for (int nt = 0; nt < C::NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

    for (int d0 = 0; d0 < D_PAD; d0 += 16) {
      uint32_t qa[4];
      ldmatrix_x4(qa, sQ + q_ld_row * C::QS + d0 + q_ld_col);
#pragma unroll
      for (int nt = 0; nt < C::NQ; ++nt) {
        uint32_t kb[2];
        ldmatrix_x2(kb, sK + (kq0 + nt * 8 + k_ld_row) * C::KS + d0 + k_ld_col);
        mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    // Fast-path mask check: when entire tile is visible to all rows in the block, skip per-key mask tests
    const bool full_vis = (j0 + KT <= sq.k_len) &&
                          (!sq.causal || ((j0 + KT - 1 <= block_pmin) && (sq.window <= 0 || j0 > block_pmax - sq.window)));

    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < C::NQ; ++nt) {
      if (full_vis) {
        s[nt][0] *= kLog2e; s[nt][1] *= kLog2e; s[nt][2] *= kLog2e; s[nt][3] *= kLog2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + kq0 + nt * 8 + 2 * c + (e & 1);
          float v = s[nt][e] * kLog2e;
          if (e < 2) {
            if (j < loA || j > hiA) v = -INFINITY;
            xA = fmaxf(xA, v);
          } else {
            if (j < loB || j > hiB) v = -INFINITY;
            xB = fmaxf(xB, v);
          }
          s[nt][e] = v;
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    if constexpr (DS > 1) {
      if (c == 0) {
        red_m[(rg * DS + ds) * 16 + gq] = xA;
        red_m[(rg * DS + ds) * 16 + gq + 8] = xB;
      }
      __syncthreads();
#pragma unroll
      for (int d2 = 0; d2 < DS; ++d2) {
        xA = fmaxf(xA, red_m[(rg * DS + d2) * 16 + gq]);
        xB = fmaxf(xB, red_m[(rg * DS + d2) * 16 + gq + 8]);
      }
    }

    const float nA = fmaxf(mA, xA);
    const float nB = fmaxf(mB, xB);
    const float scA = (mA == -INFINITY) ? 0.f : exp2f(mA - nA);
    const float scB = (mB == -INFINITY) ? 0.f : exp2f(mB - nB);
    mA = nA;
    mB = nB;

#pragma unroll
    for (int no = 0; no < C::NO; ++no) {
      acc[no][0] *= scA; acc[no][1] *= scA;
      acc[no][2] *= scB; acc[no][3] *= scB;
    }

    uint32_t pA_reg[C::NQ], pB_reg[C::NQ];
    float psumA = 0.f, psumB = 0.f;
#pragma unroll
    for (int nt = 0; nt < C::NQ; ++nt) {
      const float p0 = (s[nt][0] == -INFINITY) ? 0.f : exp2f(s[nt][0] - nA);
      const float p1 = (s[nt][1] == -INFINITY) ? 0.f : exp2f(s[nt][1] - nA);
      const float p2 = (s[nt][2] == -INFINITY) ? 0.f : exp2f(s[nt][2] - nB);
      const float p3 = (s[nt][3] == -INFINITY) ? 0.f : exp2f(s[nt][3] - nB);
      const uint32_t pkA = pack_bf16x2(p0, p1);
      const uint32_t pkB = pack_bf16x2(p2, p3);
      pA_reg[nt] = pkA;
      pB_reg[nt] = pkB;
      const __nv_bfloat162 bA = *reinterpret_cast<const __nv_bfloat162*>(&pkA);
      const __nv_bfloat162 bB = *reinterpret_cast<const __nv_bfloat162*>(&pkB);
      psumA += __bfloat162float(bA.x) + __bfloat162float(bA.y);
      psumB += __bfloat162float(bB.x) + __bfloat162float(bB.y);
      if constexpr (DS > 1) {
        const int kp = kq0 + nt * 8 + 2 * c;
        *reinterpret_cast<uint32_t*>(sP + rowA * C::PS + kp) = pkA;
        *reinterpret_cast<uint32_t*>(sP + rowB * C::PS + kp) = pkB;
      }
    }
    psumA += __shfl_xor_sync(0xffffffffu, psumA, 1);
    psumA += __shfl_xor_sync(0xffffffffu, psumA, 2);
    psumB += __shfl_xor_sync(0xffffffffu, psumB, 1);
    psumB += __shfl_xor_sync(0xffffffffu, psumB, 2);

    if constexpr (DS > 1) {
      if (c == 0) {
        red_l[(rg * DS + ds) * 16 + gq] = psumA;
        red_l[(rg * DS + ds) * 16 + gq + 8] = psumB;
      }
    }

    // Wait for V[t] to finish arriving (while sK is no longer needed), then immediately issue K[t+1] to overlap with P @ V[t]!
    cp_async_wait<0>();
    __syncthreads();
    if (t + 1 <= t_hi) load_kv(t + 1, false);

    if constexpr (DS > 1) {
      float totA = 0.f, totB = 0.f;
#pragma unroll
      for (int d2 = 0; d2 < DS; ++d2) {
        totA += red_l[(rg * DS + d2) * 16 + gq];
        totB += red_l[(rg * DS + d2) * 16 + gq + 8];
      }
      lA = lA * scA + totA;
      lB = lB * scB + totB;

      // 2. P @ V via ldmatrix.x4 (P from sP) + ldmatrix.x4.trans (2 x 8-col tiles of V per instruction)
      for (int kk = 0; kk < KT; kk += 16) {
        uint32_t pa[4];
        ldmatrix_x4(pa, sP + q_ld_row * C::PS + kk + q_ld_col);
#pragma unroll
        for (int no = 0; no < C::NO; no += 2) {
          uint32_t vb[4];
          ldmatrix_x4_trans(vb, sV + (kk + v_ld_row) * C::KS + dbase + no * 8 + v_ld_col);
          mma_bf16(acc[no],     pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
          mma_bf16(acc[no + 1], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
        }
      }
    } else {
      // DS == 1: P stays 100% in registers! Zero sP smem reads/writes!
      lA = lA * scA + psumA;
      lB = lB * scB + psumB;
#pragma unroll
      for (int k2 = 0; k2 < C::NQ; k2 += 2) {
        const int kk = k2 * 8;
        const uint32_t pa0 = pA_reg[k2], pa1 = pB_reg[k2], pa2 = pA_reg[k2 + 1], pa3 = pB_reg[k2 + 1];
#pragma unroll
        for (int no = 0; no < C::NO; no += 2) {
          uint32_t vb[4];
          ldmatrix_x4_trans(vb, sV + (kk + v_ld_row) * C::KS + dbase + no * 8 + v_ld_col);
          mma_bf16(acc[no],     pa0, pa1, pa2, pa3, vb[0], vb[1]);
          mma_bf16(acc[no + 1], pa0, pa1, pa2, pa3, vb[2], vb[3]);
        }
      }
    }
    __syncthreads();
  }

  // Normalize and store O
  const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
  const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
  if (rA < rows) {
    const int hA = g * ratio + (rA % ratio);
    bf16* dstA = O + ((size_t)(sq.q_start + qiA) * H + hA) * D_REAL;
#pragma unroll
    for (int no = 0; no < C::NO; ++no) {
      const int col0 = dbase + no * 8 + 2 * c;
      if (col0 + 1 < D_REAL) {
        *reinterpret_cast<uint32_t*>(dstA + col0) = pack_bf16x2(acc[no][0] * invA, acc[no][1] * invA);
      }
    }
  }
  if (rB < rows) {
    const int hB = g * ratio + (rB % ratio);
    bf16* dstB = O + ((size_t)(sq.q_start + qiB) * H + hB) * D_REAL;
#pragma unroll
    for (int no = 0; no < C::NO; ++no) {
      const int col0 = dbase + no * 8 + 2 * c;
      if (col0 + 1 < D_REAL) {
        *reinterpret_cast<uint32_t*>(dstB + col0) = pack_bf16x2(acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  }
}

// ---- Vision Tower kernels (gemma4_vision) ----------------------------------------------------------------------------------------

__global__ void vision_scale_pixels_kernel(const float* __restrict__ pv, size_t n, bf16* __restrict__ out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(2.0f * (pv[i] - 0.5f));
}

__global__ void vision_add_pos_emb_kernel(bf16* __restrict__ h, const bf16* __restrict__ pos_table, int pos_size,
                                          const int32_t* __restrict__ pos_xy, int H) {
  const int p = blockIdx.x;
  const int x = pos_xy[2 * p];
  const int y = pos_xy[2 * p + 1];
  if (x < 0 || y < 0) return;
  const uint4* ex = reinterpret_cast<const uint4*>(pos_table + (size_t)x * H);
  const uint4* ey = reinterpret_cast<const uint4*>(pos_table + (size_t)(pos_size + y) * H);
  uint4* dst = reinterpret_cast<uint4*>(h + (size_t)p * H);
  const int nv = H / 8;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    float hh[8], fx[8], fy[8];
    unpack8(dst[i], hh);
    unpack8(ex[i], fx);
    unpack8(ey[i], fy);
#pragma unroll
    for (int e = 0; e < 8; ++e) hh[e] += rnd_bf16(fx[e] + fy[e]);
    dst[i] = pack8(hh);
  }
}

__global__ void vision_head_norm_rope_2d_kernel(const bf16* __restrict__ q_in, const bf16* __restrict__ k_in,
                                                const bf16* __restrict__ v_in, const bf16* __restrict__ q_w,
                                                const bf16* __restrict__ k_w, const int32_t* __restrict__ pos_xy,
                                                int heads, int D, float eps, float theta,
                                                bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int which = blockIdx.z;
  const bf16* src = (which == 0 ? q_in : (which == 1 ? k_in : v_in)) + ((size_t)p * heads + h) * D;
  bf16* dst = (which == 0 ? q_out : (which == 1 ? k_out : v_out)) + ((size_t)p * heads + h) * D;
  const bf16* w = (which == 0 ? q_w : (which == 1 ? k_w : nullptr));

  const int i = threadIdx.x;
  float v = (i < D) ? __bfloat162float(src[i]) : 0.f;
  const float inv = rsqrtf(block_sum(v * v) / D + eps);
  __shared__ float sm[128];
  if (i < D) {
    float nv = v * inv;
    if (w) nv *= __bfloat162float(w[i]);
    sm[i] = rnd_bf16(nv);
  }
  __syncthreads();
  if (i >= D) return;
  if (which == 2) {
    dst[i] = __float2bfloat16(sm[i]);
    return;
  }
  const int spatial_dim = D / 2;
  const int quarter = spatial_dim / 2;
  const int axis = i / spatial_dim;
  const int local = i % spatial_dim;
  const int pair_idx = local % quarter;
  const bool second_half = local >= quarter;
  const int base = axis * spatial_dim;
  const float pos = (float)pos_xy[2 * p + axis];
  const float inv_freq = exp2f(-log2f(theta) * (2.0f * pair_idx) / (float)spatial_dim);
  float sn, cs;
  sincosf(pos * inv_freq, &sn, &cs);
  cs = rnd_bf16(cs);
  sn = rnd_bf16(sn);
  const float x0 = sm[base + pair_idx];
  const float x1 = sm[base + pair_idx + quarter];
  const float out_v = second_half ? (x1 * cs + x0 * sn) : (x0 * cs - x1 * sn);
  dst[i] = __float2bfloat16(out_v);
}

__global__ void vision_pool_standardize_norm_kernel(const bf16* __restrict__ h, const int32_t* __restrict__ pos_xy,
                                                    int num_patches, int grid_w, int pool_k, int soft_tokens, int H,
                                                    const bf16* __restrict__ std_bias, const bf16* __restrict__ std_scale,
                                                    float eps, bf16* __restrict__ out) {
  const int s = blockIdx.x;
  const int gw_out = grid_w / pool_k;
  const int cx = s % gw_out;
  const int cy = s / gw_out;
  const int k2 = pool_k * pool_k;
  const float root_h = sqrtf((float)H);

  __shared__ int patch_ids[16];
  if (threadIdx.x == 0) {
    int found = 0;
    for (int dy = 0; dy < pool_k; ++dy) {
      for (int dx = 0; dx < pool_k; ++dx) {
        const int px = cx * pool_k + dx;
        const int py = cy * pool_k + dy;
        const int guess = py * grid_w + px;
        if (guess >= 0 && guess < num_patches && pos_xy[2 * guess] == px && pos_xy[2 * guess + 1] == py) {
          patch_ids[found++] = guess;
        }
      }
    }
    if (found != k2) {
      found = 0;
      for (int p = 0; p < num_patches && found < k2; ++p) {
        const int px = pos_xy[2 * p], py = pos_xy[2 * p + 1];
        if (px >= 0 && py >= 0 && (px / pool_k) == cx && (py / pool_k) == cy) patch_ids[found++] = p;
      }
    }
    while (found < k2) patch_ids[found++] = -1;
  }
  __syncthreads();

  extern __shared__ float sm_row[];
  float ss = 0.f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float acc = 0.f;
    for (int m = 0; m < k2; ++m) {
      const int pid = patch_ids[m];
      if (pid >= 0) acc += __bfloat162float(h[(size_t)pid * H + i]);
    }
    float v = rnd_bf16(acc / (float)k2) * root_h;
    if (std_bias && std_scale) {
      v = (v - __bfloat162float(std_bias[i])) * __bfloat162float(std_scale[i]);
    }
    v = rnd_bf16(v);
    sm_row[i] = v;
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss) / H + eps);
  bf16* dst = out + (size_t)s * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dst[i] = __float2bfloat16(sm_row[i] * inv);
  }
}

}  // namespace

// ---- Host launch wrappers --------------------------------------------------------------------------------------------------------

void nvfp4_swizzle_scales(const uint8_t* src, int rows, int K, uint8_t* dst, cudaStream_t st) {
  HIVE_CHECK(K % kGroup == 0, "nvfp4_swizzle_scales: K not multiple of 16");
  const int groups = K / kGroup;
  const int groups_padded = ((groups + kTileCols - 1) / kTileCols) * kTileCols;
  const int rows_padded = ((rows + kTileRows - 1) / kTileRows) * kTileRows;
  if (rows_padded > 0) {
    nvfp4_swizzle_scales_kernel<<<rows_padded, kNT, 0, st>>>(src, rows, groups, groups_padded, dst);
    CUDA_CHECK(cudaGetLastError());
  }
}

void nvfp4_quantize(const bf16* x, int rows, int K, float global_scale, uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st) {
  HIVE_CHECK(K % 64 == 0, "nvfp4_quantize: K must be multiple of 64");
  const int padded_rows = nvfp4_padded_rows(rows);
  const int rows_128 = ((rows + kTileRows - 1) / kTileRows) * kTileRows;
  if (rows_128 > 0) {
    nvfp4_quantize_vec_kernel<0><<<rows_128, kNT, 0, st>>>(x, nullptr, rows, padded_rows, K, 0.f, global_scale, packed, swizzled_scales);
    CUDA_CHECK(cudaGetLastError());
  }
}

void nvfp4_rmsnorm_quantize(const bf16* x, const bf16* w, int rows, int K, float eps, float global_scale,
                            uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st) {
  HIVE_CHECK(K % 64 == 0, "nvfp4_rmsnorm_quantize: K must be multiple of 64");
  const int padded_rows = nvfp4_padded_rows(rows);
  const int rows_128 = ((rows + kTileRows - 1) / kTileRows) * kTileRows;
  if (rows_128 > 0) {
    nvfp4_quantize_vec_kernel<1><<<rows_128, kNT, 0, st>>>(x, w, rows, padded_rows, K, eps, global_scale, packed, swizzled_scales);
    CUDA_CHECK(cudaGetLastError());
  }
}

void nvfp4_gelu_mul_quantize(const bf16* gate, const bf16* up, int rows, int K, float global_scale,
                             uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st) {
  HIVE_CHECK(K % 64 == 0, "nvfp4_gelu_mul_quantize: K must be multiple of 64");
  const int padded_rows = nvfp4_padded_rows(rows);
  const int rows_128 = ((rows + kTileRows - 1) / kTileRows) * kTileRows;
  if (rows_128 > 0) {
    nvfp4_quantize_vec_kernel<2><<<rows_128, kNT, 0, st>>>(gate, up, rows, padded_rows, K, 0.f, global_scale, packed, swizzled_scales);
    CUDA_CHECK(cudaGetLastError());
  }
}

void add_postnorm_rmsnorm_nvfp4(bf16* h, const bf16* y, const bf16* post_w, const bf16* scalar,
                                const bf16* next_w, int rows, int H, float eps, float next_global_scale,
                                uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st) {
  HIVE_CHECK(H % 64 == 0 && H <= 6144, "add_postnorm_rmsnorm_nvfp4: H out of range");
  const int padded_rows = nvfp4_padded_rows(rows);
  const int rows_128 = ((rows + kTileRows - 1) / kTileRows) * kTileRows;
  if (rows_128 > 0) {
    add_postnorm_rmsnorm_nvfp4_kernel<<<rows_128, kNT, 0, st>>>(
        h, y, post_w, scalar, next_w, rows, padded_rows, H, eps, next_global_scale, packed, swizzled_scales);
    CUDA_CHECK(cudaGetLastError());
  }
}

void nvfp4_dequant_bf16(const uint8_t* packed, const uint8_t* scales, float global_scale, int N, int K, bf16* out, cudaStream_t st) {
  HIVE_CHECK(K % 16 == 0, "nvfp4_dequant_bf16: K must be multiple of 16");
  if (N > 0) {
    nvfp4_dequant_bf16_kernel<<<N, kNT, 0, st>>>(packed, scales, 1.0f / global_scale, N, K, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void embed(const bf16* E, const int32_t* ids, int rows, int H, float scale, bf16* out, cudaStream_t st) {
  HIVE_CHECK(H % 8 == 0, "embed: alignment");
  if (rows > 0) {
    embed_kernel<<<rows, kNT, 0, st>>>(E, ids, H, scale, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void rmsnorm(const bf16* x, const bf16* w, int rows, int H, float eps, bf16* out, cudaStream_t st) {
  HIVE_CHECK(H % 8 == 0, "rmsnorm: alignment");
  if (rows > 0) {
    rmsnorm_kernel<<<rows, kNT, 0, st>>>(x, w, H, eps, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void add_postnorm(bf16* h, const bf16* y, const bf16* w, int rows, int H, float eps, const bf16* scalar, cudaStream_t st) {
  HIVE_CHECK(H % 8 == 0, "add_postnorm: alignment");
  if (rows > 0) {
    add_postnorm_kernel<<<rows, kNT, 0, st>>>(h, y, w, H, eps, scalar);
    CUDA_CHECK(cudaGetLastError());
  }
}

void gelu_mul(const bf16* gate, const bf16* up, int rows, int I, bf16* out, cudaStream_t st) {
  HIVE_CHECK(I % 8 == 0, "gelu_mul: alignment");
  if (rows > 0) {
    gelu_mul_kernel<<<dim3((I / 8 + kNT - 1) / kNT, rows), kNT, 0, st>>>(gate, up, I, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void head_norm_rope(const bf16* x, int rows, int heads, int D, const bf16* w, float eps, const float* inv_freq,
                    const int32_t* pos, bf16* out, cudaStream_t st) {
  HIVE_CHECK(D % 2 == 0 && D <= 1024, "head_norm_rope: invalid D");
  if (rows > 0) {
    head_norm_rope_kernel<<<dim3(rows, heads), D / 2, 0, st>>>(x, heads, D, w, eps, inv_freq, pos, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void head_norm_rope_qkv(bf16* q, bf16* k, const bf16* v_in, bf16* v_out,
                        int rows, int H, int Hkv, int D,
                        const bf16* q_w, const bf16* k_w, float eps,
                        const float* inv_freq, const int32_t* pos, cudaStream_t st) {
  HIVE_CHECK(D % 2 == 0 && D <= 1024, "head_norm_rope_qkv: invalid D");
  const int total_h = H + Hkv + (v_in ? Hkv : 0);
  if (rows > 0) {
    head_norm_rope_qkv_kernel<<<dim3(rows, total_h), D / 2, 0, st>>>(
        q, k, v_in, v_out, H, Hkv, D, q_w, k_w, eps, inv_freq, pos);
    CUDA_CHECK(cudaGetLastError());
  }
}

void gather_rows(const bf16* src, const int32_t* indices, int n_idx, int row_elems, bf16* dst, cudaStream_t st) {
  HIVE_CHECK(row_elems % 8 == 0, "gather_rows: alignment");
  if (n_idx > 0) {
    gather_rows_kernel<<<n_idx, kNT, 0, st>>>(src, indices, row_elems, dst);
    CUDA_CHECK(cudaGetLastError());
  }
}

void bf16_to_f32(const bf16* src, size_t n, float* dst, cudaStream_t st) {
  if (n > 0) {
    bf16_to_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, n, dst);
    CUDA_CHECK(cudaGetLastError());
  }
}

void softcap_f32(float* logits, size_t n, float cap, cudaStream_t st) {
  if (n > 0) {
    softcap_f32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(logits, n, cap);
    CUDA_CHECK(cudaGetLastError());
  }
}

template <int D_REAL, int D_PAD, int M, int DS, int KT>
static void launch_fa_v2(const bf16* Q, const bf16* K, const bf16* V, bf16* O,
                         const VSeq* seqs_dev, const FaTile* tiles_dev, int n_tiles,
                         int H, int Hkv, const int32_t* k_gather_dev, const int32_t* qlim_dev, cudaStream_t st) {
  using C = FaCfg<D_REAL, D_PAD, M, DS, KT>;
  static bool attr_set = false;
  if (!attr_set && C::SMEM > 49152) {
    CUDA_CHECK(cudaFuncSetAttribute(flash_attn_v2_kernel<D_REAL, D_PAD, M, DS, KT>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM));
    attr_set = true;
  }
  if (n_tiles > 0) {
    flash_attn_v2_kernel<D_REAL, D_PAD, M, DS, KT><<<dim3(n_tiles, Hkv), C::NT, C::SMEM, st>>>(
        Q, K, V, O, seqs_dev, tiles_dev, H, Hkv, k_gather_dev, qlim_dev);
    CUDA_CHECK(cudaGetLastError());
  }
}

void flash_attn_bf16(const bf16* Q, const bf16* K, const bf16* V, bf16* O,
                     const VSeq* seqs_dev, const FaTile* tiles_dev, int n_tiles,
                     int H, int Hkv, int D,
                     const int32_t* k_gather_dev, const int32_t* qlim_dev, cudaStream_t st) {
  HIVE_CHECK(H % Hkv == 0, "flash_attn_bf16: H not divisible by Hkv");
  if (D == 256) {
    // M=64 (4 warps, DS=1: zero sP smem, zero reduction sync, register P), KT=32, 67.6 KB smem
    launch_fa_v2<256, 256, 64, 1, 32>(Q, K, V, O, seqs_dev, tiles_dev, n_tiles, H, Hkv, k_gather_dev, qlim_dev, st);
  } else if (D == 512) {
    // M=48 (6 warps: RG=3, DS=2 -> 3x K/V arithmetic intensity, 84.3 KB smem), KT=16
    launch_fa_v2<512, 512, 48, 2, 16>(Q, K, V, O, seqs_dev, tiles_dev, n_tiles, H, Hkv, k_gather_dev, qlim_dev, st);
  } else {
    HIVE_CHECK(false, "flash_attn_bf16: unsupported head_dim");
  }
}

void vision_scale_pixels(const float* pv_f32, int num_patches, int patch_dim, bf16* pv_bf16, cudaStream_t st) {
  const size_t n = (size_t)num_patches * patch_dim;
  if (n > 0) {
    vision_scale_pixels_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(pv_f32, n, pv_bf16);
    CUDA_CHECK(cudaGetLastError());
  }
}

void vision_add_pos_emb(bf16* h, const bf16* pos_table, int pos_size, const int32_t* pos_xy, int num_patches, int H, cudaStream_t st) {
  HIVE_CHECK(H % 8 == 0, "vision_add_pos_emb: alignment");
  if (num_patches > 0) {
    vision_add_pos_emb_kernel<<<num_patches, kNT, 0, st>>>(h, pos_table, pos_size, pos_xy, H);
    CUDA_CHECK(cudaGetLastError());
  }
}

void vision_head_norm_rope_2d(const bf16* q_in, const bf16* k_in, const bf16* v_in,
                              const bf16* q_w, const bf16* k_w, const int32_t* pos_xy,
                              int num_patches, int heads, int D, float eps, float theta,
                              bf16* q_out, bf16* k_out, bf16* v_out, cudaStream_t st) {
  HIVE_CHECK(D <= 128 && D % 4 == 0, "vision_head_norm_rope_2d: invalid D");
  if (num_patches > 0) {
    vision_head_norm_rope_2d_kernel<<<dim3(num_patches, heads, 3), 128, 0, st>>>(
        q_in, k_in, v_in, q_w, k_w, pos_xy, heads, D, eps, theta, q_out, k_out, v_out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void vision_flash_attn_bf16(const bf16* Q, const bf16* K, const bf16* V, bf16* O,
                            const VSeq* seq_dev, const FaTile* tiles_dev, int n_tiles,
                            int heads, int D, cudaStream_t st) {
  HIVE_CHECK(D == 72, "vision_flash_attn_bf16: expected head_dim 72");
  // M=64 (4 warps, DS=1: register P, zero sP, 40 floats/thread), KT=64, 33.8 KB smem!
  launch_fa_v2<72, 80, 64, 1, 64>(Q, K, V, O, seq_dev, tiles_dev, n_tiles, heads, heads, nullptr, nullptr, st);
}

void vision_pool_standardize_norm(const bf16* h, const int32_t* pos_xy, int num_patches, int grid_w, int pool_k,
                                  int soft_tokens, int H, const bf16* std_bias, const bf16* std_scale, float eps,
                                  bf16* out, cudaStream_t st) {
  if (soft_tokens > 0) {
    vision_pool_standardize_norm_kernel<<<soft_tokens, kNT, (size_t)H * sizeof(float), st>>>(
        h, pos_xy, num_patches, grid_w, pool_k, soft_tokens, H, std_bias, std_scale, eps, out);
    CUDA_CHECK(cudaGetLastError());
  }
}

}  // namespace hive::decision::k
