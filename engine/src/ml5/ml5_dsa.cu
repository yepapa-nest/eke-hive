// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256) with 528-byte FP8 KV cache and
// 132-byte FP8 Lightning Indexer for Mistral Large 5.
// Optimized for SM120 Blackwell:
//   - Hardware PTX cvt.rn.f16x2.e4m3x2 FP8 dequantization + coalesced uint32 loads
//   - Device-pointer pos0_d support for zero-sync CUDA Graph decode capture
//   - FlashDecoding Split-K (S=8) for M <= 4 long-context DSA attention
//   - Zero-sync batched indexer (host-supplied T_max)
#include "hive/ml5/ml5_kernels.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "hive/model_kernels.h"

namespace hive::ml5 {

namespace {

// Hardware SM89+/SM120 E4M3 -> FP32 conversion for 4 packed E4M3 bytes in a uint32_t.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t word, float& a0, float& a1, float& a2, float& a3) {
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(word & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(word >> 16)));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  a0 = f0.x;
  a1 = f0.y;
  a2 = f1.x;
  a3 = f1.y;
}

__device__ __forceinline__ float e4m3_fast_f32(uint8_t b) {
  uint32_t h0;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(b)));
  return __half2float(*reinterpret_cast<const __half*>(&h0));
}

// Upward power-of-two FP32 scale from amax (matches _ue8m0_scale_from_amax in reference).
__device__ __forceinline__ float ue8m0_scale_f32(float amax, float floor_v) {
  amax = fmaxf(amax, floor_v);
  const float raw = amax * (1.0f / 448.0f);
  const uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
  return __uint_as_float(bits);
}

// Write one 128-element slice (`part` in 0..3) of a token's 528-byte FP8 KV row in 1 barrier:
//   [K_e4m3 (256) | V_e4m3 (256) | 4 x fp32 scales (16)] (1 scale per 128 elements).
__device__ __forceinline__ void write_kv_slice_128(const bf16* src128, uint8_t* row, int part) {
  const int tid = threadIdx.x;  // 0..127
  const float x = bf2f(src128[tid]);
  float am = fabsf(x);
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
  __shared__ float warp_max[4];
  if ((tid & 31) == 0) warp_max[tid >> 5] = am;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
  const float sc = ue8m0_scale_f32(gmax, 0.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  row[part * 128 + tid] = f32_to_e4m3(x * inv);
  if (tid == 0) reinterpret_cast<float*>(row + 512)[part] = sc;
}

__global__ void dsa_write_kv_k(const bf16* __restrict__ qkv, int q_dim, int stride,
                               int64_t pos0, const int64_t* __restrict__ pos0_d,
                               uint8_t* __restrict__ kv_cache) {
  const int m = blockIdx.x;
  const int part = blockIdx.y;  // 0..3
  const int64_t base_pos = pos0_d ? pos0_d[0] : pos0;
  const bf16* row_qkv = qkv + (int64_t)m * stride;
  uint8_t* dst = kv_cache + (base_pos + m) * kMl5KvRowBytes;
  write_kv_slice_128(row_qkv + q_dim + part * 128, dst, part);
}

__global__ void dsa_write_kv_batch_k(const bf16* __restrict__ qkv, int q_dim, int stride,
                                     const int64_t* __restrict__ pos_d,
                                     uint8_t* const* __restrict__ kv_ptrs) {
  const int b = blockIdx.x;
  const int part = blockIdx.y;  // 0..3
  const bf16* row_qkv = qkv + (int64_t)b * stride;
  uint8_t* dst = kv_ptrs[b] + pos_d[b] * kMl5KvRowBytes;
  write_kv_slice_128(row_qkv + q_dim + part * 128, dst, part);
}

// Indexer K LayerNorm(128) + FP8 quant -> 132-byte row [128 e4m3 | 1 fp32 scale].
__device__ void write_idx_k_row_132(const bf16* k_src, const bf16* ln_w, const bf16* ln_b,
                                    float eps, uint8_t* dst) {
  const int tid = threadIdx.x;  // 0..127
  const float x = bf2f(k_src[tid]);
  __shared__ float warp_tmp[4];

  float s = x;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
  if ((tid & 31) == 0) warp_tmp[tid >> 5] = s;
  __syncthreads();
  const float mean = (warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3]) * (1.0f / 128.0f);

  const float diff = x - mean;
  float v = diff * diff;
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  if ((tid & 31) == 0) warp_tmp[tid >> 5] = v;
  __syncthreads();
  const float rstd = rsqrtf((warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3]) * (1.0f / 128.0f) + eps);

  const float normed = bf2f(f2bf(diff * rstd * bf2f(ln_w[tid]) + bf2f(ln_b[tid])));
  float am = fabsf(normed);
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
  if ((tid & 31) == 0) warp_tmp[tid >> 5] = am;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(warp_tmp[0], warp_tmp[1]), fmaxf(warp_tmp[2], warp_tmp[3]));
  const float sc = ue8m0_scale_f32(gmax, 1e-10f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  dst[tid] = f32_to_e4m3(normed * inv);
  if (tid == 0) *reinterpret_cast<float*>(dst + 128) = sc;
}

__global__ void dsa_idx_write_k_k(const bf16* __restrict__ k_raw, int k_stride,
                                  const bf16* __restrict__ ln_w,
                                  const bf16* __restrict__ ln_b, float eps,
                                  int64_t pos0, const int64_t* __restrict__ pos0_d,
                                  uint8_t* __restrict__ idx_cache) {
  const int m = blockIdx.x;
  const int64_t base_pos = pos0_d ? pos0_d[0] : pos0;
  write_idx_k_row_132(k_raw + (int64_t)m * k_stride, ln_w, ln_b, eps,
                      idx_cache + (base_pos + m) * kMl5IdxRowBytes);
}

__global__ void dsa_idx_write_k_batch_k(const bf16* __restrict__ k_raw, int k_stride,
                                        const bf16* __restrict__ ln_w,
                                        const bf16* __restrict__ ln_b, float eps,
                                        const int64_t* __restrict__ pos_d,
                                        uint8_t* const* __restrict__ idx_ptrs) {
  const int b = blockIdx.x;
  write_idx_k_row_132(k_raw + (int64_t)b * k_stride, ln_w, ln_b, eps,
                      idx_ptrs[b] + pos_d[b] * kMl5IdxRowBytes);
}

// Fused parallel 5-slice KV (blockIdx.y = 0..3) + Indexer K (blockIdx.y = 4) FP8 cache write in 1 launch.
__global__ void dsa_write_kv_and_idx_k(const bf16* __restrict__ qkv, int q_dim, int qkv_stride,
                                       int64_t pos0, const int64_t* __restrict__ pos0_d,
                                       uint8_t* __restrict__ kv_cache,
                                       const bf16* __restrict__ k_raw, int k_stride,
                                       const bf16* __restrict__ ln_w, const bf16* __restrict__ ln_b,
                                       float eps, uint8_t* __restrict__ idx_cache) {
  const int m = blockIdx.x;
  const int part = blockIdx.y;
  const int64_t base_pos = pos0_d ? pos0_d[0] : pos0;
  if (part < 4) {
    const bf16* row_qkv = qkv + (int64_t)m * qkv_stride;
    uint8_t* dst = kv_cache + (base_pos + m) * kMl5KvRowBytes;
    write_kv_slice_128(row_qkv + q_dim + part * 128, dst, part);
  } else if (idx_cache && k_raw) {
    write_idx_k_row_132(k_raw + (int64_t)m * k_stride, ln_w, ln_b, eps,
                        idx_cache + (base_pos + m) * kMl5IdxRowBytes);
  }
}

__global__ void dsa_write_kv_and_idx_batch_k(const bf16* __restrict__ qkv, int q_dim, int qkv_stride,
                                             const int64_t* __restrict__ pos_d,
                                             uint8_t* const* __restrict__ kv_ptrs,
                                             const bf16* __restrict__ k_raw, int k_stride,
                                             const bf16* __restrict__ ln_w, const bf16* __restrict__ ln_b,
                                             float eps, uint8_t* const* __restrict__ idx_ptrs) {
  const int b = blockIdx.x;
  const int part = blockIdx.y;
  const int64_t pos = pos_d[b];
  if (part < 4) {
    const bf16* row_qkv = qkv + (int64_t)b * qkv_stride;
    uint8_t* dst = kv_ptrs[b] + pos * kMl5KvRowBytes;
    write_kv_slice_128(row_qkv + q_dim + part * 128, dst, part);
  } else if (idx_ptrs && k_raw) {
    uint8_t* idx_dst = idx_ptrs[b];
    if (idx_dst) {
      write_idx_k_row_132(k_raw + (int64_t)b * k_stride, ln_w, ln_b, eps,
                          idx_dst + pos * kMl5IdxRowBytes);
    }
  }
}

// Compute causal DSA indexer scores using hardware PTX cvt.rn.f16x2.e4m3x2 + coalesced uint32 loads:
//   score[m, j] = sum_{h=0..Hi-1} (w[m,h] * w_scale) * ReLU(dot(q_deq[m,h], k_deq[j]))  for j <= vis,
//                 -INF for j > vis.
template <bool BATCHED>
__global__ void dsa_idx_scores_k(const bf16* __restrict__ q_idx,
                                 const bf16* __restrict__ w_idx, int w_stride,
                                 const uint8_t* __restrict__ single_k,
                                 const uint8_t* const* __restrict__ batch_k,
                                 int64_t pos0, const int64_t* __restrict__ pos_d,
                                 int Hi, int T_stride, float w_scale,
                                 float* __restrict__ scores) {
  const int m = blockIdx.y;
  const int64_t vis = BATCHED ? pos_d[m] : ((pos_d ? pos_d[0] : pos0) + m);
  const uint8_t* k_base = BATCHED ? batch_k[m] : single_k;

  __shared__ float q_sh[8][128];
  __shared__ float w_sh[8];
  __shared__ float wm[4];
  const int tid = threadIdx.x;  // 0..127
  for (int h = 0; h < Hi; ++h) {
    const float qv = bf2f(q_idx[((int64_t)m * Hi + h) * 128 + tid]);
    float am = fabsf(qv);
    for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
    if ((tid & 31) == 0) wm[tid >> 5] = am;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    const float sc = ue8m0_scale_f32(gmax, 1e-10f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    q_sh[h][tid] = e4m3_fast_f32(f32_to_e4m3(qv * inv));
    if (tid == 0) w_sh[h] = bf2f(w_idx[(int64_t)m * w_stride + h]) * sc * w_scale;
    __syncthreads();
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = blockIdx.x * 32 + warp * 8;
  for (int dj = 0; dj < 8; ++dj) {
    const int j = j0 + dj;
    if (j >= T_stride) continue;
    if (j > vis) {
      if (lane == 0) scores[(int64_t)m * T_stride + j] = -INFINITY;
      continue;
    }
    const uint8_t* krow = k_base + (int64_t)j * kMl5IdxRowBytes;
    const float k_sc = *reinterpret_cast<const float*>(krow + 128);
    // 1 coalesced 32-bit load per lane -> 128 bytes across the warp!
    const uint32_t kword = __ldg(reinterpret_cast<const uint32_t*>(krow) + lane);
    float k0, k1, k2, k3;
    e4m3x4_to_f32(kword, k0, k1, k2, k3);
    k0 *= k_sc; k1 *= k_sc; k2 *= k_sc; k3 *= k_sc;

    const int c0 = lane * 4;
    float total = 0.0f;
    for (int h = 0; h < Hi; ++h) {
      float dot = fmaf(q_sh[h][c0 + 0], k0,
                  fmaf(q_sh[h][c0 + 1], k1,
                  fmaf(q_sh[h][c0 + 2], k2, q_sh[h][c0 + 3] * k3)));
      for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
      if (lane == 0 && dot > 0.0f) total = fmaf(w_sh[h], dot, total);
    }
    if (lane == 0) scores[(int64_t)m * T_stride + j] = total;
  }
}

// Quantize indexer queries Q [M, Hi, 128] (BF16) -> E4M3 [M, Hi, 128] + effective head weights [M, Hi] (FP32) ONCE
// instead of re-quantizing Q inside every key-tile block.
__global__ void dsa_idx_quant_q_k(const bf16* __restrict__ q_idx,
                                  const bf16* __restrict__ w_idx, int w_stride,
                                  int M, int Hi, float w_scale,
                                  uint8_t* __restrict__ q_e4m3,
                                  float* __restrict__ w_eff) {
  const int mh = blockIdx.x;
  if (mh >= M * Hi) return;
  const int tid = threadIdx.x;  // 0..127
  const float qv = bf2f(q_idx[(int64_t)mh * 128 + tid]);
  float am = fabsf(qv);
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
  __shared__ float wm[4];
  if ((tid & 31) == 0) wm[tid >> 5] = am;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
  const float sc = ue8m0_scale_f32(gmax, 1e-10f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  q_e4m3[(int64_t)mh * 128 + tid] = f32_to_e4m3(qv * inv);
  if (tid == 0) {
    const int m = mh / Hi;
    const int h = mh - m * Hi;
    w_eff[mh] = bf2f(w_idx[(int64_t)m * w_stride + h]) * sc * w_scale;
  }
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void bf16x8_to_f32_scaled(uint4 v, float sc, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16) * sc;
  f[1] = __uint_as_float(v.x & 0xFFFF0000u) * sc;
  f[2] = __uint_as_float(v.y << 16) * sc;
  f[3] = __uint_as_float(v.y & 0xFFFF0000u) * sc;
  f[4] = __uint_as_float(v.z << 16) * sc;
  f[5] = __uint_as_float(v.z & 0xFFFF0000u) * sc;
  f[6] = __uint_as_float(v.w << 16) * sc;
  f[7] = __uint_as_float(v.w & 0xFFFF0000u) * sc;
}

__device__ __forceinline__ uint32_t dsa_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void dsa_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(dsa_smem_u32(p)));
}
__device__ __forceinline__ void dsa_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(dsa_smem_u32(p)));
}
__device__ __forceinline__ void dsa_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(dsa_smem_u32(p)));
}
__device__ __forceinline__ void dsa_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM120 BF16 Tensor Core 16-head Sparse MQA prefill kernel (n_heads == 16, head_dim == 256).
// 1 CTA = 1 query token covering ALL 16 heads simultaneously -> 2x less KV HBM traffic vs 8-head scalar + BF16 TC!
__global__ void __launch_bounds__(128, 2)
dsa_sparse_mqa_tc16_k(const bf16* __restrict__ qkv, int qkv_stride,
                      const uint8_t* __restrict__ kv_base,
                      const int32_t* __restrict__ topk_idx, int topk,
                      int64_t pos0, const int64_t* __restrict__ pos0_d,
                      float scale, bf16* __restrict__ out) {
  constexpr int HD = 256;
  constexpr int KT = 32;
  constexpr int QS = HD + 8;  // 264 bf16 = 528 B (16B aligned, low bank conflict)
  constexpr int PS = KT + 8;  // 40 bf16 = 80 B

  __shared__ __align__(128) bf16 sQ[16 * QS];      //  8,448 B
  __shared__ __align__(128) bf16 sK[KT * QS];      // 16,896 B
  __shared__ __align__(128) bf16 sV[KT * QS];      // 16,896 B
  __shared__ __align__(16) float sScore[16][KT];   //  2,048 B
  __shared__ __align__(16) bf16 sP[16 * PS];       //  1,280 B
  __shared__ float sAlpha[16];
  __shared__ float sInvL[16];
  __shared__ int sValid[KT];

  const int m = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;    // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  const int64_t vis = (pos0_d ? pos0_d[0] : pos0) + m;
  const bool use_topk = (topk_idx != nullptr) && ((vis + 1) > topk);
  const int n_cols = use_topk ? topk : (int)(vis + 1);
  const int32_t* idx_row = use_topk ? (topk_idx + (int64_t)m * topk) : nullptr;

  // Stage Q[16, 256] * scale into sQ once per query token
  const bf16* q_row = qkv + (int64_t)m * qkv_stride;
  for (int i = tid; i < 16 * (HD / 8); i += 128) {
    const int h = i >> 5;
    const int c8 = i & 31;
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_row + h * HD + c8 * 8));
    float f[8];
    bf16x8_to_f32_scaled(qv, scale, f);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
    *reinterpret_cast<uint4*>(sQ + h * QS + c8 * 8) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
        *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
  }
  __syncthreads();

  // Each warp tracks online softmax (m_max, l_sum) for 4 heads (warp*4 .. warp*4+3)
  float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_sum[4] = {0.f, 0.f, 0.f, 0.f};
  // Each warp owns 64 output dims (8 x n8 tiles: warp*64 .. warp*64+63) across all 16 heads
  float acc[8][4];
  #pragma unroll
  for (int no = 0; no < 8; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = lane & 15;
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  for (int c0 = 0; c0 < n_cols; c0 += KT) {
    // 1. Dequantize KT=32 FP8 KV rows into sK / sV BF16 (4 warps x 8 rows/warp; 32 lanes x 8 elems/row)
    for (int r = warp; r < KT; r += 4) {
      const int ci = c0 + r;
      const int pos = (ci < n_cols) ? (use_topk ? __ldg(idx_row + ci) : ci) : -1;
      const bool valid = (pos >= 0 && pos <= vis);
      if (lane == 0) sValid[r] = valid ? 1 : 0;
      bf16* kd = sK + r * QS;
      bf16* vd = sV + r * QS;
      if (valid) {
        const uint8_t* kv_row = kv_base + (int64_t)pos * kMl5KvRowBytes;
        const float* sc = reinterpret_cast<const float*>(kv_row + 512);
        const float sk0 = __ldg(sc + 0), sk1 = __ldg(sc + 1);
        const float sv0 = __ldg(sc + 2), sv1 = __ldg(sc + 3);
        const uint32_t kw0 = __ldg(reinterpret_cast<const uint32_t*>(kv_row) + lane);
        const uint32_t kw1 = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 128) + lane);
        const uint32_t vw0 = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 256) + lane);
        const uint32_t vw1 = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 384) + lane);
        float a0, a1, a2, a3;
        e4m3x4_to_f32(kw0, a0, a1, a2, a3);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(a0 * sk0, a1 * sk0);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(a2 * sk0, a3 * sk0);
        *reinterpret_cast<uint2*>(kd + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));

        e4m3x4_to_f32(kw1, a0, a1, a2, a3);
        h0 = __floats2bfloat162_rn(a0 * sk1, a1 * sk1);
        h1 = __floats2bfloat162_rn(a2 * sk1, a3 * sk1);
        *reinterpret_cast<uint2*>(kd + 128 + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));

        e4m3x4_to_f32(vw0, a0, a1, a2, a3);
        h0 = __floats2bfloat162_rn(a0 * sv0, a1 * sv0);
        h1 = __floats2bfloat162_rn(a2 * sv0, a3 * sv0);
        *reinterpret_cast<uint2*>(vd + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));

        e4m3x4_to_f32(vw1, a0, a1, a2, a3);
        h0 = __floats2bfloat162_rn(a0 * sv1, a1 * sv1);
        h1 = __floats2bfloat162_rn(a2 * sv1, a3 * sv1);
        *reinterpret_cast<uint2*>(vd + 128 + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
      } else {
        *reinterpret_cast<uint2*>(kd + lane * 4) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(kd + 128 + lane * 4) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(vd + lane * 4) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(vd + 128 + lane * 4) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    // 2. Q[16, 256] @ K[warp*8..+7, 256]^T via BF16 MMA (4 warps cover 32 keys)
    float sc_d[4] = {0.f, 0.f, 0.f, 0.f};
    const int k_row_base = warp * 8;
    #pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4], kb[2];
      dsa_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
      dsa_ldmatrix_x2(kb, sK + (k_row_base + k_ld_row) * QS + d0 + k_ld_col);
      dsa_mma_bf16(sc_d, qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
    }
    const int kA = k_row_base + t * 2;
    const int kB = kA + 1;
    const bool vA = (sValid[kA] != 0);
    const bool vB = (sValid[kB] != 0);
    sScore[g][kA] = vA ? sc_d[0] : -INFINITY;
    sScore[g][kB] = vB ? sc_d[1] : -INFINITY;
    sScore[g + 8][kA] = vA ? sc_d[2] : -INFINITY;
    sScore[g + 8][kB] = vB ? sc_d[3] : -INFINITY;
    __syncthreads();

    // 3. Online softmax: 4 warps x 4 heads/warp (32 lanes = 32 keys!)
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
      const int h = warp * 4 + hh;
      const float val = sScore[h][lane];
      float rmax = val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
      const float new_m = fmaxf(m_max[hh], rmax);
      const float alpha = (m_max[hh] == -INFINITY) ? 0.f : expf(m_max[hh] - new_m);
      const float p = (val == -INFINITY) ? 0.f : expf(val - new_m);
      float psum = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
      l_sum[hh] = fmaf(l_sum[hh], alpha, psum);
      m_max[hh] = new_m;
      sP[h * PS + lane] = f2bf(p);
      if (lane == 0) sAlpha[h] = alpha;
    }
    __syncthreads();

    // 4. Rescale acc + P[16, 32] @ V[32, warp*64..+63] via BF16 MMA
    const float alA = sAlpha[g];
    const float alB = sAlpha[g + 8];
    if (c0 > 0) {
      #pragma unroll
      for (int no = 0; no < 8; ++no) {
        acc[no][0] *= alA; acc[no][1] *= alA;
        acc[no][2] *= alB; acc[no][3] *= alB;
      }
    }
    const int v_col0 = warp * 64;
    #pragma unroll
    for (int k0 = 0; k0 < KT; k0 += 16) {
      uint32_t pa[4];
      dsa_ldmatrix_x4(pa, sP + q_ld_row * PS + k0 + q_ld_col);
      #pragma unroll
      for (int no = 0; no < 8; no += 2) {
        uint32_t vb[4];
        dsa_ldmatrix_x4_trans(vb, sV + (k0 + v_ld_row) * QS + v_col0 + no * 8 + v_ld_col);
        dsa_mma_bf16(acc[no], pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
        dsa_mma_bf16(acc[no + 1], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  if (lane == 0) {
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
      const int h = warp * 4 + hh;
      sInvL[h] = (l_sum[hh] > 0.f) ? (1.f / l_sum[hh]) : 0.f;
    }
  }
  __syncthreads();

  const float invA = sInvL[g];
  const float invB = sInvL[g + 8];
  bf16* o_base = out + (int64_t)m * 16 * HD;
  const int v_col0 = warp * 64;
  #pragma unroll
  for (int no = 0; no < 8; ++no) {
    const int d0 = v_col0 + no * 8 + t * 2;
    const __nv_bfloat162 rA = __floats2bfloat162_rn(acc[no][0] * invA, acc[no][1] * invA);
    const __nv_bfloat162 rB = __floats2bfloat162_rn(acc[no][2] * invB, acc[no][3] * invB);
    *reinterpret_cast<uint32_t*>(o_base + g * HD + d0) = *reinterpret_cast<const uint32_t*>(&rA);
    *reinterpret_cast<uint32_t*>(o_base + (g + 8) * HD + d0) = *reinterpret_cast<const uint32_t*>(&rB);
  }
}

// SM120 BF16 Tensor Core 4-query-per-CTA Dense Causal MQA prefill kernel (vis < topk, n_heads == 16, head_dim == 256).
// 512 threads = 4 groups of 4 warps (1 group/query) sharing sK[32,256] & sV[32,256] -> 4x less KV HBM reads & FP8 dequants!
constexpr int kDsaQ4SmemBytes =
    4 * 16 * (256 + 8) * 2 +       // sQ[4][16 * 264] = 33,792 B
    32 * (256 + 8) * 2 +           // sK[32 * 264]    = 16,896 B
    32 * (256 + 8) * 2 +           // sV[32 * 264]    = 16,896 B
    4 * 16 * 32 * 4 +              // sScore[4][16][32] = 8,192 B
    4 * 16 * (32 + 8) * 2 +        // sP[4][16 * 40]  =  5,120 B
    4 * 16 * 4 * 2;                // sAlpha + sInvL  =    512 B (total 81,408 B)

__global__ void __launch_bounds__(512, 1)
dsa_dense_mqa_tc16_q4_k(const bf16* __restrict__ qkv, int qkv_stride,
                        const uint8_t* __restrict__ kv_base,
                        int M_dense, int64_t pos0, float scale, bf16* __restrict__ out) {
  constexpr int HD = 256;
  constexpr int KT = 32;
  constexpr int QS = HD + 8;
  constexpr int PS = KT + 8;

  extern __shared__ __align__(128) uint8_t dsa_smem[];
  bf16* sQ_all = reinterpret_cast<bf16*>(dsa_smem);
  bf16* sK = sQ_all + 4 * 16 * QS;
  bf16* sV = sK + KT * QS;
  float* sScore_all = reinterpret_cast<float*>(sV + KT * QS);
  bf16* sP_all = reinterpret_cast<bf16*>(sScore_all + 4 * 16 * KT);
  float* sAlpha_all = reinterpret_cast<float*>(sP_all + 4 * 16 * PS);
  float* sInvL_all = sAlpha_all + 4 * 16;

  const int m0 = blockIdx.x * 4;
  const int q_cnt = min(4, M_dense - m0);
  if (q_cnt <= 0) return;

  const int tid = threadIdx.x;       // 0..511
  const int gwarp = tid >> 5;        // 0..15 (global warp in CTA)
  const int qg = tid >> 7;           // 0..3  (which of the 4 queries)
  const int ltid = tid & 127;        // 0..127
  const int warp = ltid >> 5;        // 0..3  (local warp within query group)
  const int lane = tid & 31;
  const int g = lane >> 2;           // 0..7
  const int t = lane & 3;            // 0..3

  const int m = m0 + qg;
  const bool q_active = (qg < q_cnt);
  const int64_t vis = pos0 + m;
  const int64_t vis_max = pos0 + m0 + q_cnt - 1;
  const int n_cols_max = (int)(vis_max + 1);

  bf16* sQ = sQ_all + qg * (16 * QS);
  float* sScore = sScore_all + qg * (16 * KT);
  bf16* sP = sP_all + qg * (16 * PS);
  float* sAlpha = sAlpha_all + qg * 16;
  float* sInvL = sInvL_all + qg * 16;

  // 1. Each 128-thread group stages its own query Q[16, 256] * scale into sQ
  if (q_active) {
    const bf16* q_row = qkv + (int64_t)m * qkv_stride;
    for (int i = ltid; i < 16 * (HD / 8); i += 128) {
      const int h = i >> 5;
      const int c8 = i & 31;
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_row + h * HD + c8 * 8));
      float f[8];
      bf16x8_to_f32_scaled(qv, scale, f);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
      *reinterpret_cast<uint4*>(sQ + h * QS + c8 * 8) = make_uint4(
          *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
          *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
    }
  }
  __syncthreads();

  float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_sum[4] = {0.f, 0.f, 0.f, 0.f};
  float acc[8][4];
  #pragma unroll
  for (int no = 0; no < 8; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = lane & 15;
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  for (int c0 = 0; c0 < n_cols_max; c0 += KT) {
    // All 16 warps collaboratively load & dequantize 32 KV rows -> only 2 rows/warp (4x less HBM & dequant)!
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int r = gwarp + step * 16;
      const int pos = c0 + r;
      bf16* kd = sK + r * QS;
      bf16* vd = sV + r * QS;
      if (pos < n_cols_max) {
        const uint8_t* kv_row = kv_base + (int64_t)pos * kMl5KvRowBytes;
        const float* sc = reinterpret_cast<const float*>(kv_row + 512);
        const float sk0 = __ldg(sc + 0), sk1 = __ldg(sc + 1);
        const float sv0 = __ldg(sc + 2), sv1 = __ldg(sc + 3);
        const uint32_t kw0 = __ldg(reinterpret_cast<const uint32_t*>(kv_row) + lane);
        const uint32_t kw1 = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 128) + lane);
        const uint32_t vw0 = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 256) + lane);
        const uint32_t vw1 = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 384) + lane);
        float a0, a1, a2, a3;
        e4m3x4_to_f32(kw0, a0, a1, a2, a3);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(a0 * sk0, a1 * sk0);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(a2 * sk0, a3 * sk0);
        *reinterpret_cast<uint2*>(kd + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));

        e4m3x4_to_f32(kw1, a0, a1, a2, a3);
        h0 = __floats2bfloat162_rn(a0 * sk1, a1 * sk1);
        h1 = __floats2bfloat162_rn(a2 * sk1, a3 * sk1);
        *reinterpret_cast<uint2*>(kd + 128 + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));

        e4m3x4_to_f32(vw0, a0, a1, a2, a3);
        h0 = __floats2bfloat162_rn(a0 * sv0, a1 * sv0);
        h1 = __floats2bfloat162_rn(a2 * sv0, a3 * sv0);
        *reinterpret_cast<uint2*>(vd + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));

        e4m3x4_to_f32(vw1, a0, a1, a2, a3);
        h0 = __floats2bfloat162_rn(a0 * sv1, a1 * sv1);
        h1 = __floats2bfloat162_rn(a2 * sv1, a3 * sv1);
        *reinterpret_cast<uint2*>(vd + 128 + lane * 4) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
      } else {
        *reinterpret_cast<uint2*>(kd + lane * 4) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(kd + 128 + lane * 4) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(vd + lane * 4) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(vd + 128 + lane * 4) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    if (q_active && c0 <= vis) {
      float sc_d[4] = {0.f, 0.f, 0.f, 0.f};
      const int k_row_base = warp * 8;
      #pragma unroll
      for (int d0 = 0; d0 < HD; d0 += 16) {
        uint32_t qa[4], kb[2];
        dsa_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
        dsa_ldmatrix_x2(kb, sK + (k_row_base + k_ld_row) * QS + d0 + k_ld_col);
        dsa_mma_bf16(sc_d, qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
      const int kA = k_row_base + t * 2;
      const int kB = kA + 1;
      const bool vA = ((c0 + kA) <= vis);
      const bool vB = ((c0 + kB) <= vis);
      sScore[g * KT + kA] = vA ? sc_d[0] : -INFINITY;
      sScore[g * KT + kB] = vB ? sc_d[1] : -INFINITY;
      sScore[(g + 8) * KT + kA] = vA ? sc_d[2] : -INFINITY;
      sScore[(g + 8) * KT + kB] = vB ? sc_d[3] : -INFINITY;
    }
    __syncthreads();

    if (q_active && c0 <= vis) {
      #pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const int h = warp * 4 + hh;
        const float val = sScore[h * KT + lane];
        float rmax = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        const float new_m = fmaxf(m_max[hh], rmax);
        const float alpha = (m_max[hh] == -INFINITY) ? 0.f : expf(m_max[hh] - new_m);
        const float p = (val == -INFINITY) ? 0.f : expf(val - new_m);
        float psum = p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, off);
        l_sum[hh] = fmaf(l_sum[hh], alpha, psum);
        m_max[hh] = new_m;
        sP[h * PS + lane] = f2bf(p);
        if (lane == 0) sAlpha[h] = alpha;
      }
    }
    __syncthreads();

    if (q_active && c0 <= vis) {
      const float alA = sAlpha[g];
      const float alB = sAlpha[g + 8];
      if (c0 > 0) {
        #pragma unroll
        for (int no = 0; no < 8; ++no) {
          acc[no][0] *= alA; acc[no][1] *= alA;
          acc[no][2] *= alB; acc[no][3] *= alB;
        }
      }
      const int v_col0 = warp * 64;
      #pragma unroll
      for (int k0 = 0; k0 < KT; k0 += 16) {
        uint32_t pa[4];
        dsa_ldmatrix_x4(pa, sP + q_ld_row * PS + k0 + q_ld_col);
        #pragma unroll
        for (int no = 0; no < 8; no += 2) {
          uint32_t vb[4];
          dsa_ldmatrix_x4_trans(vb, sV + (k0 + v_ld_row) * QS + v_col0 + no * 8 + v_ld_col);
          dsa_mma_bf16(acc[no], pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
          dsa_mma_bf16(acc[no + 1], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
        }
      }
    }
    __syncthreads();
  }

  if (q_active && lane == 0) {
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
      const int h = warp * 4 + hh;
      sInvL[h] = (l_sum[hh] > 0.f) ? (1.f / l_sum[hh]) : 0.f;
    }
  }
  __syncthreads();

  if (q_active) {
    const float invA = sInvL[g];
    const float invB = sInvL[g + 8];
    bf16* o_base = out + (int64_t)m * 16 * HD;
    const int v_col0 = warp * 64;
    #pragma unroll
    for (int no = 0; no < 8; ++no) {
      const int d0 = v_col0 + no * 8 + t * 2;
      const __nv_bfloat162 rA = __floats2bfloat162_rn(acc[no][0] * invA, acc[no][1] * invA);
      const __nv_bfloat162 rB = __floats2bfloat162_rn(acc[no][2] * invB, acc[no][3] * invB);
      *reinterpret_cast<uint32_t*>(o_base + g * HD + d0) = *reinterpret_cast<const uint32_t*>(&rA);
      *reinterpret_cast<uint32_t*>(o_base + (g + 8) * HD + d0) = *reinterpret_cast<const uint32_t*>(&rB);
    }
  }
}

inline bool dsa_mqa_tc_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_DSA_MQA_TC");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

// SM120 FP8 Tensor Core DSA indexer scorer for Hi == 4 (prefill / large M):
//   BM = 32 queries (128 E4M3 rows = 4 warps x 2 m16 tiles), BN = 32 keys (4 n8 tiles), N_CHUNK = 512 keys/CTA.
//   K cache rows are 132 B = [128 e4m3 | float k_sc] (odd 33-word stride -> 0-way SMEM bank conflicts!).
//   Uses ReLU(k_sc * dot(q_q, k_q)) == k_sc * ReLU(dot(q_q, k_q)) since k_sc >= 0 (UE8M0 power-of-two).
__global__ void __launch_bounds__(128, 3)
dsa_idx_scores_fp8_tc_prefill_k(const uint8_t* __restrict__ q_e4m3,
                                const float* __restrict__ w_eff,
                                const uint8_t* __restrict__ idx_k,
                                int M, int64_t pos0, const int64_t* __restrict__ pos0_d,
                                int T_stride, float* __restrict__ scores) {
  constexpr int BM = 32;
  constexpr int BN = 32;
  constexpr int N_CHUNK = 512;
  constexpr int STRIDE_B = 132;  // 33 x uint32 (odd -> conflict-free)

  const int m0 = blockIdx.y * BM;
  const int m_cnt = min(BM, M - m0);
  if (m_cnt <= 0) return;

  const int j_chunk0 = blockIdx.x * N_CHUNK;
  const int j_chunk1 = min(T_stride, j_chunk0 + N_CHUNK);
  if (j_chunk0 >= j_chunk1) return;

  const int64_t base_pos = pos0_d ? pos0_d[0] : pos0;
  const int64_t vis_max = base_pos + (m0 + m_cnt - 1);
  const int tid = threadIdx.x;  // 0..127

  // Fast causal skip: entire chunk is strictly above the last query's causal visibility -> fill -INF without reading K.
  if (j_chunk0 > vis_max) {
    const int n_cols = j_chunk1 - j_chunk0;
    for (int r = 0; r < m_cnt; ++r) {
      float* dst = scores + (int64_t)(m0 + r) * T_stride + j_chunk0;
      for (int c = tid; c < n_cols; c += 128) dst[c] = -INFINITY;
    }
    return;
  }

  __shared__ __align__(16) uint8_t sQ[BM * 4 * STRIDE_B];  // 128 x 132 B = 16,896 B
  __shared__ __align__(16) uint8_t sK[BN * STRIDE_B];      // 32 x 132 B = 4,224 B (includes k_sc at +128)
  __shared__ float sW[BM * 4];                             // 512 B

  // Stage Q_e4m3 [m_cnt * 4, 128] into sQ once for the entire N_CHUNK.
  const int q_rows = m_cnt * 4;
  for (int i = tid; i < BM * 4 * 32; i += 128) {
    const int r = i >> 5;
    const int w = i & 31;
    uint32_t v = 0u;
    if (r < q_rows) v = __ldg(reinterpret_cast<const uint32_t*>(q_e4m3 + (int64_t)(m0 * 4 + r) * 128) + w);
    *reinterpret_cast<uint32_t*>(sQ + r * STRIDE_B + w * 4) = v;
  }
  if (tid < BM * 4) {
    sW[tid] = (tid < q_rows) ? w_eff[m0 * 4 + tid] : 0.0f;
  }
  __syncthreads();

  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;     // 0..7
  const int t = lane & 3;      // 0..3
  const int w_m0 = warp * 8;   // each warp owns 8 queries = 2 x m16 tiles (32 E4M3 rows)

  const float w0_a = sW[(w_m0 + (g >> 2)) * 4 + (g & 3)];
  const float w0_b = sW[(w_m0 + 2 + (g >> 2)) * 4 + (g & 3)];
  const float w1_a = sW[(w_m0 + 4 + (g >> 2)) * 4 + (g & 3)];
  const float w1_b = sW[(w_m0 + 6 + (g >> 2)) * 4 + (g & 3)];

  for (int j0 = j_chunk0; j0 < j_chunk1; j0 += BN) {
    const int j_cnt = min(BN, j_chunk1 - j0);
    // Load BN x 132 B = BN x 33 uint32 (includes both 128B FP8 K and 4B FP32 scale).
    for (int i = tid; i < BN * 33; i += 128) {
      const int kr = i / 33;
      const int kw = i - kr * 33;
      uint32_t v = 0u;
      if (kr < j_cnt) v = __ldg(reinterpret_cast<const uint32_t*>(idx_k + (int64_t)(j0 + kr) * STRIDE_B) + kw);
      *reinterpret_cast<uint32_t*>(sK + kr * STRIDE_B + kw * 4) = v;
    }
    __syncthreads();

    float d0[4][4] = {};  // m-tile 0 (queries w_m0 + 0..3), 4 n8 tiles
    float d1[4][4] = {};  // m-tile 1 (queries w_m0 + 4..7), 4 n8 tiles

    const uint8_t* sq0 = sQ + (w_m0 * 4 + g) * STRIDE_B;
    const uint8_t* sq1 = sQ + ((w_m0 + 4) * 4 + g) * STRIDE_B;

    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 32) {
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(sq0 + k0 + t * 4);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(sq0 + 8 * STRIDE_B + k0 + t * 4);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(sq0 + k0 + 16 + t * 4);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(sq0 + 8 * STRIDE_B + k0 + 16 + t * 4);

      const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(sq1 + k0 + t * 4);
      const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(sq1 + 8 * STRIDE_B + k0 + t * 4);
      const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(sq1 + k0 + 16 + t * 4);
      const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(sq1 + 8 * STRIDE_B + k0 + 16 + t * 4);

      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint8_t* sk = sK + (nt * 8 + g) * STRIDE_B;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk + k0 + t * 4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk + k0 + 16 + t * 4);
        mma_e4m3_m16n8k32(d0[nt], a0_0, a0_1, a0_2, a0_3, b0, b1);
        mma_e4m3_m16n8k32(d1[nt], a1_0, a1_1, a1_2, a1_3, b0, b1);
      }
    }

    auto emit_mtile = [&](float (&dt)[4][4], int q_off, float wa, float wb) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float v0 = (dt[nt][0] > 0.0f) ? (wa * dt[nt][0]) : 0.0f;
        float v1 = (dt[nt][1] > 0.0f) ? (wa * dt[nt][1]) : 0.0f;
        float v2 = (dt[nt][2] > 0.0f) ? (wb * dt[nt][2]) : 0.0f;
        float v3 = (dt[nt][3] > 0.0f) ? (wb * dt[nt][3]) : 0.0f;
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);
        if ((g & 3) == 0) {
          const int col0 = nt * 8 + t * 2;
          const int col1 = col0 + 1;
          const int jA = j0 + col0;
          const int jB = j0 + col1;
          const float ksA = (col0 < j_cnt) ? *reinterpret_cast<const float*>(sK + col0 * STRIDE_B + 128) : 0.0f;
          const float ksB = (col1 < j_cnt) ? *reinterpret_cast<const float*>(sK + col1 * STRIDE_B + 128) : 0.0f;
          const int qa = q_off + (g >> 2);
          const int qb = qa + 2;
          if (qa < m_cnt) {
            const int64_t vis = base_pos + m0 + qa;
            if (col0 < j_cnt) scores[(int64_t)(m0 + qa) * T_stride + jA] = (jA <= vis) ? (v0 * ksA) : -INFINITY;
            if (col1 < j_cnt) scores[(int64_t)(m0 + qa) * T_stride + jB] = (jB <= vis) ? (v1 * ksB) : -INFINITY;
          }
          if (qb < m_cnt) {
            const int64_t vis = base_pos + m0 + qb;
            if (col0 < j_cnt) scores[(int64_t)(m0 + qb) * T_stride + jA] = (jA <= vis) ? (v2 * ksA) : -INFINITY;
            if (col1 < j_cnt) scores[(int64_t)(m0 + qb) * T_stride + jB] = (jB <= vis) ? (v3 * ksB) : -INFINITY;
          }
        }
      }
    };

    emit_mtile(d0, w_m0, w0_a, w0_b);
    emit_mtile(d1, w_m0 + 4, w1_a, w1_b);
    __syncthreads();
  }
}

// SM120 FP8 Tensor Core DSA indexer scorer for Hi == 4, small M (1..8 queries share one K stream -> up to 8x HBM reduction).
//   Supports both single-sequence (BATCHED=false, M<=8 sharing idx_k) and batched (BATCHED=true, 1 query per blockIdx.y).
template <bool BATCHED, bool TWO_M>
__global__ void __launch_bounds__(128, 4)
dsa_idx_scores_fp8_tc_small_k(const uint8_t* __restrict__ q_e4m3,
                              const float* __restrict__ w_eff,
                              const uint8_t* __restrict__ single_k,
                              const uint8_t* const* __restrict__ batch_k,
                              int M, int64_t pos0, const int64_t* __restrict__ pos_d,
                              int T_stride, float* __restrict__ scores) {
  constexpr int BN = 32;       // 4 warps x 8 keys/warp
  constexpr int N_CHUNK = 512;
  constexpr int STRIDE_B = 132;
  constexpr int MAX_Q = TWO_M ? 8 : 4;

  const int b = BATCHED ? blockIdx.y : 0;
  const int m0 = BATCHED ? b : 0;
  const int m_cnt = BATCHED ? 1 : M;
  const uint8_t* k_base = BATCHED ? batch_k[b] : single_k;
  const int64_t base_pos = BATCHED ? pos_d[b] : (pos_d ? pos_d[0] : pos0);

  const int j_chunk0 = blockIdx.x * N_CHUNK;
  const int j_chunk1 = min(T_stride, j_chunk0 + N_CHUNK);
  if (j_chunk0 >= j_chunk1) return;

  const int tid = threadIdx.x;
  const int64_t vis_max = base_pos + (m_cnt - 1);
  if (j_chunk0 > vis_max) {
    const int n_cols = j_chunk1 - j_chunk0;
    for (int r = 0; r < m_cnt; ++r) {
      float* dst = scores + (int64_t)(m0 + r) * T_stride + j_chunk0;
      for (int c = tid; c < n_cols; c += 128) dst[c] = -INFINITY;
    }
    return;
  }

  __shared__ __align__(16) uint8_t sQ[MAX_Q * 4 * STRIDE_B];
  __shared__ __align__(16) uint8_t sK[BN * STRIDE_B];
  __shared__ float sW[MAX_Q * 4];

  const int q_rows = m_cnt * 4;
  for (int i = tid; i < MAX_Q * 4 * 32; i += 128) {
    const int r = i >> 5;
    const int w = i & 31;
    uint32_t v = 0u;
    if (r < q_rows) v = __ldg(reinterpret_cast<const uint32_t*>(q_e4m3 + (int64_t)(m0 * 4 + r) * 128) + w);
    *reinterpret_cast<uint32_t*>(sQ + r * STRIDE_B + w * 4) = v;
  }
  if (tid < MAX_Q * 4) {
    sW[tid] = (tid < q_rows) ? w_eff[m0 * 4 + tid] : 0.0f;
  }
  __syncthreads();

  const int warp = tid >> 5;  // 0..3 -> key tile offset warp*8
  const int lane = tid & 31;
  const int g = lane >> 2;    // 0..7
  const int t = lane & 3;     // 0..3

  const float w0_a = sW[(g >> 2) * 4 + (g & 3)];
  const float w0_b = sW[(2 + (g >> 2)) * 4 + (g & 3)];
  float w1_a = 0.0f, w1_b = 0.0f;
  if constexpr (TWO_M) {
    w1_a = sW[(4 + (g >> 2)) * 4 + (g & 3)];
    w1_b = sW[(6 + (g >> 2)) * 4 + (g & 3)];
  }

  const uint8_t* sq0 = sQ + g * STRIDE_B;
  const uint8_t* sq1 = TWO_M ? (sQ + (16 + g) * STRIDE_B) : sq0;

  for (int j0 = j_chunk0; j0 < j_chunk1; j0 += BN) {
    const int j_cnt = min(BN, j_chunk1 - j0);
    for (int i = tid; i < BN * 33; i += 128) {
      const int kr = i / 33;
      const int kw = i - kr * 33;
      uint32_t v = 0u;
      if (kr < j_cnt && (int64_t)(j0 + kr) <= vis_max) {
        v = __ldg(reinterpret_cast<const uint32_t*>(k_base + (int64_t)(j0 + kr) * STRIDE_B) + kw);
      }
      *reinterpret_cast<uint32_t*>(sK + kr * STRIDE_B + kw * 4) = v;
    }
    __syncthreads();

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* sk = sK + (warp * 8 + g) * STRIDE_B;

    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 32) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sk + k0 + t * 4);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sk + k0 + 16 + t * 4);
      const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(sq0 + k0 + t * 4);
      const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(sq0 + 8 * STRIDE_B + k0 + t * 4);
      const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(sq0 + k0 + 16 + t * 4);
      const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(sq0 + 8 * STRIDE_B + k0 + 16 + t * 4);
      mma_e4m3_m16n8k32(d0, a0_0, a0_1, a0_2, a0_3, b0, b1);
      if constexpr (TWO_M) {
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(sq1 + k0 + t * 4);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(sq1 + 8 * STRIDE_B + k0 + t * 4);
        const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(sq1 + k0 + 16 + t * 4);
        const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(sq1 + 8 * STRIDE_B + k0 + 16 + t * 4);
        mma_e4m3_m16n8k32(d1, a1_0, a1_1, a1_2, a1_3, b0, b1);
      }
    }

    auto emit_small = [&](float (&dt)[4], int q_off, float wa, float wb) {
      float v0 = (dt[0] > 0.0f) ? (wa * dt[0]) : 0.0f;
      float v1 = (dt[1] > 0.0f) ? (wa * dt[1]) : 0.0f;
      float v2 = (dt[2] > 0.0f) ? (wb * dt[2]) : 0.0f;
      float v3 = (dt[3] > 0.0f) ? (wb * dt[3]) : 0.0f;
      v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
      v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
      v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
      v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
      v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
      v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);
      if ((g & 3) == 0) {
        const int col0 = warp * 8 + t * 2;
        const int col1 = col0 + 1;
        const int jA = j0 + col0;
        const int jB = j0 + col1;
        const float ksA = (col0 < j_cnt) ? *reinterpret_cast<const float*>(sK + col0 * STRIDE_B + 128) : 0.0f;
        const float ksB = (col1 < j_cnt) ? *reinterpret_cast<const float*>(sK + col1 * STRIDE_B + 128) : 0.0f;
        const int qa = q_off + (g >> 2);
        const int qb = qa + 2;
        if (qa < m_cnt) {
          const int64_t vis = base_pos + qa;
          if (col0 < j_cnt) scores[(int64_t)(m0 + qa) * T_stride + jA] = (jA <= vis) ? (v0 * ksA) : -INFINITY;
          if (col1 < j_cnt) scores[(int64_t)(m0 + qa) * T_stride + jB] = (jB <= vis) ? (v1 * ksB) : -INFINITY;
        }
        if (qb < m_cnt) {
          const int64_t vis = base_pos + qb;
          if (col0 < j_cnt) scores[(int64_t)(m0 + qb) * T_stride + jA] = (jA <= vis) ? (v2 * ksA) : -INFINITY;
          if (col1 < j_cnt) scores[(int64_t)(m0 + qb) * T_stride + jB] = (jB <= vis) ? (v3 * ksB) : -INFINITY;
        }
      }
    };

    emit_small(d0, 0, w0_a, w0_b);
    if constexpr (TWO_M) emit_small(d1, 4, w1_a, w1_b);
    __syncthreads();
  }
}

inline bool dsa_fp8_tc_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_DSA_FP8_TC");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

inline bool dsa_topk_fast_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_DSA_TOPK_FAST");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

inline bool dsa_adapt_splitk_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_DSA_ADAPT_SPLITK");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

__device__ __forceinline__ uint32_t dsa_f2ord(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Single-CTA 11-bit Radix + Ascending Ballot-Scan Top-K selector (replaces 5-kernel launch + 66-barrier bitonic sort).
// Produces bit-identical ascending indices [0..topk) (-1 padded, smaller-index tie-break) in 1 launch (0B spills).
template <bool BATCHED>
__global__ void __launch_bounds__(512, 2)
dsa_topk_fast_k(const float* __restrict__ scores, int T_stride, int topk,
                int64_t pos0, const int64_t* __restrict__ pos_d,
                int32_t* __restrict__ topk_out) {
  __shared__ int32_t sh_hist[2048];
  __shared__ uint32_t sh_cand[2048];
  __shared__ int32_t sh_wsum[16];
  __shared__ int32_t sh_weq[16];
  __shared__ int32_t sh_wkeep[16];
  __shared__ uint32_t sh_thr;
  __shared__ int32_t sh_bin11;
  __shared__ int32_t sh_need;
  __shared__ int32_t sh_b11_cnt;
  __shared__ int32_t sh_ncand;
  __shared__ int32_t sh_eq_rem;
  __shared__ int32_t sh_out_pos;

  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  const int64_t vis = BATCHED ? pos_d[m] : ((pos_d ? pos_d[0] : pos0) + m);
  const int T_vis = (vis < 0) ? 0 : min(T_stride, (int)(vis + 1));
  const float* kr = scores + (int64_t)m * T_stride;
  int32_t* out_row = topk_out + (int64_t)m * topk;

  if (T_vis <= topk) {
    if (tid == 0) sh_out_pos = 0;
    __syncthreads();
    for (int t0 = 0; t0 < T_vis; t0 += 512) {
      const int t = t0 + tid;
      const bool keep = (t < T_vis) && (kr[t] != -INFINITY);
      const uint32_t km = __ballot_sync(0xFFFFFFFFu, keep);
      if (lane == 0) sh_wkeep[warp] = __popc(km);
      __syncthreads();
      int koff = 0, tile_keep = 0;
      #pragma unroll
      for (int w = 0; w < 16; ++w) {
        const int wc = sh_wkeep[w];
        if (w < warp) koff += wc;
        tile_keep += wc;
      }
      const int base = sh_out_pos;
      if (keep) out_row[base + koff + __popc(km & lane_lt_mask)] = t;
      __syncthreads();
      if (tid == 0) sh_out_pos = base + tile_keep;
      __syncthreads();
    }
    for (int i = sh_out_pos + tid; i < topk; i += 512) out_row[i] = -1;
    return;
  }

  // 1. 11-bit top-digit histogram over visible range [0..T_vis)
  for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0;
  __syncthreads();

  const bool aligned4 = ((reinterpret_cast<uintptr_t>(kr) & 15u) == 0);
  if (aligned4) {
    const int n4 = T_vis >> 2;
    const float4* kr4 = reinterpret_cast<const float4*>(kr);
    for (int i = tid; i < n4; i += 512) {
      const float4 v = __ldg(kr4 + i);
      atomicAdd(&sh_hist[dsa_f2ord(v.x) >> 21], 1);
      atomicAdd(&sh_hist[dsa_f2ord(v.y) >> 21], 1);
      atomicAdd(&sh_hist[dsa_f2ord(v.z) >> 21], 1);
      atomicAdd(&sh_hist[dsa_f2ord(v.w) >> 21], 1);
    }
    for (int i = (n4 << 2) + tid; i < T_vis; i += 512) {
      atomicAdd(&sh_hist[dsa_f2ord(kr[i]) >> 21], 1);
    }
  } else {
    for (int i = tid; i < T_vis; i += 512) {
      atomicAdd(&sh_hist[dsa_f2ord(kr[i]) >> 21], 1);
    }
  }
  __syncthreads();

  int loc = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) loc += sh_hist[2047 - (tid * 4 + j)];
  int inc = loc;
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) sh_wsum[warp] = inc;
  __syncthreads();

  if (tid == 0) {
    int acc = 0, bw = 15;
    for (int w = 0; w < 16; ++w) {
      if (acc + sh_wsum[w] > topk - 1) { bw = w; break; }
      acc += sh_wsum[w];
    }
    int bin11 = 0, bcnt = 0;
    for (int r = bw * 128; r < 2048; ++r) {
      const int c = sh_hist[2047 - r];
      if (acc + c > topk - 1) { bin11 = 2047 - r; bcnt = c; break; }
      acc += c;
    }
    sh_bin11 = bin11;
    sh_need = (topk - 1) - acc;
    sh_b11_cnt = bcnt;
    sh_ncand = 0;
    sh_thr = ((uint32_t)bin11) << 21;
    sh_eq_rem = bcnt;
    sh_out_pos = 0;
  }
  __syncthreads();

  // 2. Refine remaining 21 bits only when boundary bin11 is partially selected
  if (sh_need + 1 < sh_b11_cnt) {
    const uint32_t b11 = (uint32_t)sh_bin11;
    const bool use_cand = (sh_b11_cnt <= 2048);
    if (use_cand) {
      if (aligned4) {
        const int n4 = T_vis >> 2;
        const float4* kr4 = reinterpret_cast<const float4*>(kr);
        for (int i = tid; i < n4; i += 512) {
          const float4 v = __ldg(kr4 + i);
          const uint32_t u0 = dsa_f2ord(v.x), u1 = dsa_f2ord(v.y);
          const uint32_t u2 = dsa_f2ord(v.z), u3 = dsa_f2ord(v.w);
          if ((u0 >> 21) == b11) { const int p = atomicAdd(&sh_ncand, 1); if (p < 2048) sh_cand[p] = u0; }
          if ((u1 >> 21) == b11) { const int p = atomicAdd(&sh_ncand, 1); if (p < 2048) sh_cand[p] = u1; }
          if ((u2 >> 21) == b11) { const int p = atomicAdd(&sh_ncand, 1); if (p < 2048) sh_cand[p] = u2; }
          if ((u3 >> 21) == b11) { const int p = atomicAdd(&sh_ncand, 1); if (p < 2048) sh_cand[p] = u3; }
        }
        for (int i = (n4 << 2) + tid; i < T_vis; i += 512) {
          const uint32_t u = dsa_f2ord(kr[i]);
          if ((u >> 21) == b11) { const int p = atomicAdd(&sh_ncand, 1); if (p < 2048) sh_cand[p] = u; }
        }
      } else {
        for (int i = tid; i < T_vis; i += 512) {
          const uint32_t u = dsa_f2ord(kr[i]);
          if ((u >> 21) == b11) { const int p = atomicAdd(&sh_ncand, 1); if (p < 2048) sh_cand[p] = u; }
        }
      }
      __syncthreads();
    }

    for (int pass = 0; pass < 3; ++pass) {
      const int shift = 14 - pass * 7;
      const uint32_t mask = 0xFFFFFFFFu << (shift + 7);
      const uint32_t cur_pfx = sh_thr;
      for (int i = tid; i < 2048; i += 512) sh_hist[i] = 0;
      __syncthreads();
      if (use_cand) {
        const int nc = min(sh_ncand, 2048);
        for (int c = tid; c < nc; c += 512) {
          const uint32_t u = sh_cand[c];
          if ((u & mask) == cur_pfx) atomicAdd(&sh_hist[warp * 128 + ((u >> shift) & 0x7Fu)], 1);
        }
      } else {
        for (int i = tid; i < T_vis; i += 512) {
          const uint32_t u = dsa_f2ord(kr[i]);
          if ((u & mask) == cur_pfx) atomicAdd(&sh_hist[warp * 128 + ((u >> shift) & 0x7Fu)], 1);
        }
      }
      __syncthreads();
      if (tid < 128) {
        int s = 0;
        #pragma unroll
        for (int w = 0; w < 16; ++w) s += sh_hist[w * 128 + tid];
        sh_hist[tid] = s;
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, bin = 0;
        const int nd = sh_need;
        for (int b = 127; b >= 0; --b) {
          const int c = sh_hist[b];
          if (acc + c > nd) { bin = b; break; }
          acc += c;
        }
        sh_need = nd - acc;
        sh_thr = cur_pfx | (((uint32_t)bin) << shift);
        if (pass == 2) sh_eq_rem = (nd - acc) + 1;
      }
      __syncthreads();
    }
  }

  // 3. Ascending ballot-scan emit pass (0 bitonic sort barriers!)
  const uint32_t thr = sh_thr;
  for (int t0 = 0; t0 < T_vis; t0 += 512) {
    const int t = t0 + tid;
    bool is_gt = false, is_eq = false;
    if (t < T_vis) {
      const float fv = kr[t];
      if (fv != -INFINITY) {
        const uint32_t u = dsa_f2ord(fv);
        is_gt = (u > thr);
        is_eq = (u == thr);
      }
    }
    const int eq_rem = sh_eq_rem;
    bool take_eq = false;
    int tile_eq = 0;
    if (eq_rem > 0) {
      const uint32_t em = __ballot_sync(0xFFFFFFFFu, is_eq);
      if (lane == 0) sh_weq[warp] = __popc(em);
      __syncthreads();
      int eq_off = 0;
      #pragma unroll
      for (int w = 0; w < 16; ++w) {
        const int wc = sh_weq[w];
        if (w < warp) eq_off += wc;
        tile_eq += wc;
      }
      take_eq = is_eq && ((eq_off + __popc(em & lane_lt_mask)) < eq_rem);
    }
    const bool keep = is_gt || take_eq;
    const uint32_t km = __ballot_sync(0xFFFFFFFFu, keep);
    if (lane == 0) sh_wkeep[warp] = __popc(km);
    __syncthreads();
    int koff = 0, tile_keep = 0;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
      const int wc = sh_wkeep[w];
      if (w < warp) koff += wc;
      tile_keep += wc;
    }
    const int base_out = sh_out_pos;
    const int dst_idx = base_out + koff + __popc(km & lane_lt_mask);
    if (keep && dst_idx < topk) out_row[dst_idx] = t;
    __syncthreads();
    if (tid == 0) {
      if (tile_eq > 0) sh_eq_rem = max(0, eq_rem - tile_eq);
      sh_out_pos = base_out + tile_keep;
    }
    __syncthreads();
  }
  for (int i = sh_out_pos + tid; i < topk; i += 512) out_row[i] = -1;
}

// Sparse MQA Attention (single-block per (m, h)) using hardware PTX E4M3 conversion.
template <bool BATCHED>
__global__ void dsa_sparse_mqa_k(const bf16* __restrict__ qkv, int qkv_stride,
                                 const uint8_t* __restrict__ single_kv,
                                 const uint8_t* const* __restrict__ batch_kv,
                                 const int32_t* __restrict__ topk_idx, int topk,
                                 int n_heads, int64_t pos0, const int64_t* __restrict__ pos_d,
                                 float scale, bf16* __restrict__ out) {
  const int m = blockIdx.y;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t vis = BATCHED ? pos_d[m] : ((pos_d ? pos_d[0] : pos0) + m);
  const uint8_t* kv_base = BATCHED ? batch_kv[m] : single_kv;
  const bf16* q_ptr = qkv + (int64_t)m * qkv_stride + (int64_t)h * 256;

  const float q0 = bf2f(q_ptr[tid]) * scale;
  const float q1 = bf2f(q_ptr[tid + 128]) * scale;

  const bool use_topk = (topk_idx != nullptr) && ((vis + 1) > topk);
  const int n_cols = use_topk ? topk : (int)(vis + 1);
  const int32_t* idx_row = use_topk ? (topk_idx + (int64_t)m * topk) : nullptr;

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  __shared__ float warp_dot[4];

  for (int ci = 0; ci < n_cols; ++ci) {
    const int pos = use_topk ? idx_row[ci] : ci;
    if (pos < 0 || pos > vis) continue;
    const uint8_t* kv_row = kv_base + (int64_t)pos * kMl5KvRowBytes;
    const float* sc = reinterpret_cast<const float*>(kv_row + 512);

    const float k0 = e4m3_fast_f32(__ldg(kv_row + tid)) * sc[0];
    const float k1 = e4m3_fast_f32(__ldg(kv_row + tid + 128)) * sc[1];
    float dot = fmaf(q0, k0, q1 * k1);
    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
    if (lane == 0) warp_dot[warp] = dot;
    __syncthreads();
    const float s = warp_dot[0] + warp_dot[1] + warp_dot[2] + warp_dot[3];

    const float v0 = e4m3_fast_f32(__ldg(kv_row + 256 + tid)) * sc[2];
    const float v1 = e4m3_fast_f32(__ldg(kv_row + 256 + tid + 128)) * sc[3];

    const float new_max = fmaxf(m_max, s);
    const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
    const float p = expf(s - new_max);
    l_sum = fmaf(l_sum, alpha, p);
    o0 = fmaf(o0, alpha, p * v0);
    o1 = fmaf(o1, alpha, p * v1);
    m_max = new_max;
    __syncthreads();
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  bf16* o_ptr = out + (int64_t)m * n_heads * 256 + (int64_t)h * 256;
  o_ptr[tid] = f2bf(o0 * inv_l);
  o_ptr[tid + 128] = f2bf(o1 * inv_l);
}

// FlashDecoding Split-K Sparse MQA for M <= 4 long-context decode:
//   Grid: (n_heads, M, S_splits). Each split processes a contiguous slice of n_cols keys,
//   writing partial (m_max, l_sum, o[256]) into splitk_scratch [M * n_heads * S_splits * 258].
__global__ void dsa_sparse_mqa_splitk_k(const bf16* __restrict__ qkv, int qkv_stride,
                                        const uint8_t* __restrict__ kv_base,
                                        const int32_t* __restrict__ topk_idx, int topk,
                                        int n_heads, int64_t pos0, const int64_t* __restrict__ pos0_d,
                                        float scale, int n_splits,
                                        float* __restrict__ split_buf) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int sp = blockIdx.z;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t vis = (pos0_d ? pos0_d[0] : pos0) + m;
  const bool use_topk = (topk_idx != nullptr) && ((vis + 1) > topk);
  const int n_cols = use_topk ? topk : (int)(vis + 1);
  const int32_t* idx_row = use_topk ? (topk_idx + (int64_t)m * topk) : nullptr;

  const int chunk = (n_cols + n_splits - 1) / n_splits;
  const int c0 = sp * chunk;
  const int c1 = min(n_cols, c0 + chunk);

  const bf16* q_ptr = qkv + (int64_t)m * qkv_stride + (int64_t)h * 256;
  const float q0 = bf2f(q_ptr[tid]) * scale;
  const float q1 = bf2f(q_ptr[tid + 128]) * scale;

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;
  __shared__ float warp_dot[4];

  for (int ci = c0; ci < c1; ++ci) {
    const int pos = use_topk ? idx_row[ci] : ci;
    if (pos < 0 || pos > vis) continue;
    const uint8_t* kv_row = kv_base + (int64_t)pos * kMl5KvRowBytes;
    const float* sc = reinterpret_cast<const float*>(kv_row + 512);

    const float k0 = e4m3_fast_f32(__ldg(kv_row + tid)) * sc[0];
    const float k1 = e4m3_fast_f32(__ldg(kv_row + tid + 128)) * sc[1];
    float dot = fmaf(q0, k0, q1 * k1);
    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
    if (lane == 0) warp_dot[warp] = dot;
    __syncthreads();
    const float s = warp_dot[0] + warp_dot[1] + warp_dot[2] + warp_dot[3];

    const float v0 = e4m3_fast_f32(__ldg(kv_row + 256 + tid)) * sc[2];
    const float v1 = e4m3_fast_f32(__ldg(kv_row + 256 + tid + 128)) * sc[3];

    const float new_max = fmaxf(m_max, s);
    const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
    const float p = expf(s - new_max);
    l_sum = fmaf(l_sum, alpha, p);
    o0 = fmaf(o0, alpha, p * v0);
    o1 = fmaf(o1, alpha, p * v1);
    m_max = new_max;
    __syncthreads();
  }

  // Layout per (m, h, sp): 260 floats (16-byte aligned) = [o[0..255], m_max, l_sum, pad, pad]
  float* dst = split_buf + (((int64_t)m * n_heads + h) * n_splits + sp) * 260;
  dst[tid] = o0;
  dst[tid + 128] = o1;
  if (tid == 0) {
    dst[256] = m_max;
    dst[257] = l_sum;
  }
}

// Shared-KV 8-head Sparse MQA kernel (1 warp = 1 head, 8 warps = 8 heads sharing SMEM K/V):
//   - Cuts global KV HBM traffic 8x vs single-head CTA (MQA n_kv_heads = 1)
//   - Loads 2 KV rows per barrier using coalesced uint32 e4m3x4_to_f32 across all 256 threads
//   - Pure warp-shuffle dot reduction (zero inter-warp sync inside softmax)
template <bool BATCHED, bool SPLITK>
__global__ void __launch_bounds__(256, 2)
dsa_sparse_mqa_mhead_k(const bf16* __restrict__ qkv, int qkv_stride,
                       const uint8_t* __restrict__ single_kv,
                       const uint8_t* const* __restrict__ batch_kv,
                       const int32_t* __restrict__ topk_idx, int topk,
                       int n_heads, int64_t pos0, const int64_t* __restrict__ pos_d,
                       float scale, int n_splits,
                       bf16* __restrict__ out, float* __restrict__ split_buf) {
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7 -> head offset
  const int lane = tid & 31;    // 0..31 -> 8 dims [lane*8 .. lane*8+7]
  const int h = blockIdx.x * 8 + warp;
  const int m = blockIdx.y;
  const int sp = SPLITK ? blockIdx.z : 0;

  const int64_t vis = BATCHED ? pos_d[m] : ((pos_d ? pos_d[0] : pos0) + m);
  const uint8_t* kv_base = BATCHED ? batch_kv[m] : single_kv;

  const bool use_topk = (topk_idx != nullptr) && ((vis + 1) > topk);
  const int n_cols = use_topk ? topk : (int)(vis + 1);
  const int32_t* idx_row = use_topk ? (topk_idx + (int64_t)m * topk) : nullptr;

  int c0 = 0;
  int c1 = n_cols;
  if constexpr (SPLITK) {
    const int chunk = (n_cols + n_splits - 1) / n_splits;
    c0 = sp * chunk;
    c1 = min(n_cols, c0 + chunk);
    if (c0 >= c1) {
      float* dst = split_buf + (((int64_t)m * n_heads + h) * n_splits + sp) * 260;
      *reinterpret_cast<float4*>(dst + lane * 8) = make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<float4*>(dst + lane * 8 + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (lane == 0) {
        dst[256] = -INFINITY;
        dst[257] = 0.0f;
      }
      return;
    }
  }

  const bf16* q_ptr = qkv + (int64_t)m * qkv_stride + (int64_t)h * 256;
  const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_ptr + lane * 8));
  float q[8];
  bf16x8_to_f32_scaled(qv, scale, q);

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ float sm_k[2][256];
  __shared__ float sm_v[2][256];
  __shared__ int sm_valid[2];

  const int sub = tid >> 7;   // 0 or 1 (which of the 2 rows)
  const int lt = tid & 127;   // 0..127
  const int is_v = lt >> 6;   // 0 = K, 1 = V
  const int widx = lt & 63;   // 0..63 -> 4 bytes each

  for (int ci = c0; ci < c1; ci += 2) {
    const int c_idx = ci + sub;
    const int pos = (c_idx < c1) ? (use_topk ? __ldg(idx_row + c_idx) : c_idx) : -1;
    const bool valid = (pos >= 0 && pos <= vis);
    if (lt == 0) sm_valid[sub] = valid ? 1 : 0;
    if (valid) {
      const uint8_t* kv_row = kv_base + (int64_t)pos * kMl5KvRowBytes;
      const float* sc = reinterpret_cast<const float*>(kv_row + 512);
      const uint32_t word = __ldg(reinterpret_cast<const uint32_t*>(kv_row + is_v * 256) + widx);
      float a0, a1, a2, a3;
      e4m3x4_to_f32(word, a0, a1, a2, a3);
      const float sv = __ldg(sc + is_v * 2 + (widx >> 5));
      float* dst_sm = (is_v ? sm_v[sub] : sm_k[sub]) + widx * 4;
      *reinterpret_cast<float4*>(dst_sm) = make_float4(a0 * sv, a1 * sv, a2 * sv, a3 * sv);
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      if (!sm_valid[s]) continue;
      const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[s][lane * 8]);
      const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[s][lane * 8 + 4]);
      float dot = fmaf(q[0], k0.x, fmaf(q[1], k0.y, fmaf(q[2], k0.z, q[3] * k0.w)));
      dot = fmaf(q[4], k1.x, fmaf(q[5], k1.y, fmaf(q[6], k1.z, fmaf(q[7], k1.w, dot))));
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);

      const float4 v0 = *reinterpret_cast<const float4*>(&sm_v[s][lane * 8]);
      const float4 v1 = *reinterpret_cast<const float4*>(&sm_v[s][lane * 8 + 4]);
      const float new_max = fmaxf(m_max, dot);
      const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
      const float p = expf(dot - new_max);
      l_sum = fmaf(l_sum, alpha, p);
      o[0] = fmaf(o[0], alpha, p * v0.x);
      o[1] = fmaf(o[1], alpha, p * v0.y);
      o[2] = fmaf(o[2], alpha, p * v0.z);
      o[3] = fmaf(o[3], alpha, p * v0.w);
      o[4] = fmaf(o[4], alpha, p * v1.x);
      o[5] = fmaf(o[5], alpha, p * v1.y);
      o[6] = fmaf(o[6], alpha, p * v1.z);
      o[7] = fmaf(o[7], alpha, p * v1.w);
      m_max = new_max;
    }
    __syncthreads();
  }

  if constexpr (SPLITK) {
    float* dst = split_buf + (((int64_t)m * n_heads + h) * n_splits + sp) * 260;
    *reinterpret_cast<float4*>(dst + lane * 8) = make_float4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<float4*>(dst + lane * 8 + 4) = make_float4(o[4], o[5], o[6], o[7]);
    if (lane == 0) {
      dst[256] = m_max;
      dst[257] = l_sum;
    }
  } else {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16* o_ptr = out + (int64_t)m * n_heads * 256 + (int64_t)h * 256 + lane * 8;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0] * inv_l, o[1] * inv_l);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[2] * inv_l, o[3] * inv_l);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4] * inv_l, o[5] * inv_l);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(o[6] * inv_l, o[7] * inv_l);
    *reinterpret_cast<uint4*>(o_ptr) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
        *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
  }
}

__global__ void dsa_sparse_mqa_reduce_k(const float* __restrict__ split_buf,
                                        int n_heads, int n_splits, bf16* __restrict__ out) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  const float* base = split_buf + ((int64_t)m * n_heads + h) * n_splits * 260;

  float gmax = -INFINITY;
  for (int sp = 0; sp < n_splits; ++sp) {
    gmax = fmaxf(gmax, base[sp * 260 + 256]);
  }
  float ltot = 0.0f;
  float o0 = 0.0f, o1 = 0.0f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float* row = base + sp * 260;
    const float ms = row[256];
    const float ls = row[257];
    if (ls <= 0.0f || ms == -INFINITY) continue;
    const float w = expf(ms - gmax);
    ltot = fmaf(ls, w, ltot);
    o0 = fmaf(row[tid], w, o0);
    o1 = fmaf(row[tid + 128], w, o1);
  }
  const float inv = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
  bf16* o_ptr = out + (int64_t)m * n_heads * 256 + (int64_t)h * 256;
  o_ptr[tid] = f2bf(o0 * inv);
  o_ptr[tid + 128] = f2bf(o1 * inv);
}

}  // namespace

void ml5_dsa_write_kv_fp8(const bf16* qkv, int q_dim, int M, int64_t pos0, const int64_t* pos0_d,
                          uint8_t* kv_cache, cudaStream_t st) {
  if (M <= 0) return;
  dsa_write_kv_k<<<dim3(M, 4), 128, 0, st>>>(qkv, q_dim, q_dim + 512, pos0, pos0_d, kv_cache);
}

void ml5_dsa_write_kv_fp8_batch(const bf16* qkv, int q_dim, int B, const int64_t* pos_d,
                                uint8_t* const* kv_ptrs, cudaStream_t st) {
  if (B <= 0) return;
  dsa_write_kv_batch_k<<<dim3(B, 4), 128, 0, st>>>(qkv, q_dim, q_dim + 512, pos_d, kv_ptrs);
}

void ml5_dsa_idx_write_k(const bf16* k_raw, const bf16* ln_w, const bf16* ln_b, float eps,
                         int M, int64_t pos0, const int64_t* pos0_d, uint8_t* idx_k_cache, cudaStream_t st,
                         int k_stride) {
  if (M <= 0) return;
  dsa_idx_write_k_k<<<M, 128, 0, st>>>(k_raw, k_stride > 0 ? k_stride : 128, ln_w, ln_b, eps, pos0, pos0_d, idx_k_cache);
}

void ml5_dsa_idx_write_k_batch(const bf16* k_raw, const bf16* ln_w, const bf16* ln_b, float eps,
                               int B, const int64_t* pos_d, uint8_t* const* idx_k_ptrs, cudaStream_t st,
                               int k_stride) {
  if (B <= 0) return;
  dsa_idx_write_k_batch_k<<<B, 128, 0, st>>>(k_raw, k_stride > 0 ? k_stride : 128, ln_w, ln_b, eps, pos_d, idx_k_ptrs);
}

void ml5_dsa_write_kv_and_idx(const bf16* qkv, int q_dim, int M, int64_t pos0, const int64_t* pos0_d,
                              uint8_t* kv_cache, const bf16* k_raw, int k_stride,
                              const bf16* ln_w, const bf16* ln_b, float eps, uint8_t* idx_k_cache,
                              cudaStream_t st) {
  if (M <= 0) return;
  const int ny = (idx_k_cache && k_raw) ? 5 : 4;
  dsa_write_kv_and_idx_k<<<dim3(M, ny), 128, 0, st>>>(
      qkv, q_dim, q_dim + 512, pos0, pos0_d, kv_cache,
      k_raw, k_stride > 0 ? k_stride : 128, ln_w, ln_b, eps, idx_k_cache);
}

void ml5_dsa_write_kv_and_idx_batch(const bf16* qkv, int q_dim, int B, const int64_t* pos_d,
                                    uint8_t* const* kv_ptrs, const bf16* k_raw, int k_stride,
                                    const bf16* ln_w, const bf16* ln_b, float eps, uint8_t* const* idx_k_ptrs,
                                    cudaStream_t st) {
  if (B <= 0) return;
  const int ny = (idx_k_ptrs && k_raw) ? 5 : 4;
  dsa_write_kv_and_idx_batch_k<<<dim3(B, ny), 128, 0, st>>>(
      qkv, q_dim, q_dim + 512, pos_d, kv_ptrs,
      k_raw, k_stride > 0 ? k_stride : 128, ln_w, ln_b, eps, idx_k_ptrs);
}

void ml5_dsa_indexer_topk(const bf16* q_idx, const bf16* w_idx, const uint8_t* idx_k_cache,
                          int M, int Hi, int64_t pos0, const int64_t* pos0_d, int T_stride, int topk,
                          float* score_scratch, int32_t* topk_out, cudaStream_t st,
                          void* topk_ws, size_t topk_ws_bytes,
                          uint8_t* q_fp8_ws, float* w_eff_ws,
                          int w_stride) {
  if (M <= 0 || T_stride <= topk) return;
  const int ws = (w_stride > 0) ? w_stride : Hi;
  const float w_scale = 1.0f / (sqrtf(128.0f) * sqrtf((float)Hi));
  if (dsa_fp8_tc_enabled() && Hi == 4 && q_fp8_ws && w_eff_ws) {
    dsa_idx_quant_q_k<<<M * Hi, 128, 0, st>>>(q_idx, w_idx, ws, M, Hi, w_scale, q_fp8_ws, w_eff_ws);
    if (M <= 4) {
      dim3 g((T_stride + 511) / 512, 1);
      dsa_idx_scores_fp8_tc_small_k<false, false><<<g, 128, 0, st>>>(
          q_fp8_ws, w_eff_ws, idx_k_cache, nullptr, M, pos0, pos0_d, T_stride, score_scratch);
    } else if (M <= 8) {
      dim3 g((T_stride + 511) / 512, 1);
      dsa_idx_scores_fp8_tc_small_k<false, true><<<g, 128, 0, st>>>(
          q_fp8_ws, w_eff_ws, idx_k_cache, nullptr, M, pos0, pos0_d, T_stride, score_scratch);
    } else {
      dim3 g((T_stride + 511) / 512, (M + 31) / 32);
      dsa_idx_scores_fp8_tc_prefill_k<<<g, 128, 0, st>>>(
          q_fp8_ws, w_eff_ws, idx_k_cache, M, pos0, pos0_d, T_stride, score_scratch);
    }
  } else {
    dim3 g((T_stride + 31) / 32, M);
    dsa_idx_scores_k<false><<<g, 128, 0, st>>>(
        q_idx, w_idx, ws, idx_k_cache, nullptr, pos0, pos0_d, Hi, T_stride, w_scale, score_scratch);
  }
  if (dsa_topk_fast_enabled() && topk <= 2048 && T_stride <= 262144) {
    dsa_topk_fast_k<false><<<M, 512, 0, st>>>(score_scratch, T_stride, topk, pos0, pos0_d, topk_out);
  } else if (topk_ws && topk_ws_bytes > 0 && M <= 512 && T_stride >= 8192) {
    k::topk_select_rows_t_ws(score_scratch, M, nullptr, T_stride, topk, T_stride, topk_out, topk,
                             topk_ws, topk_ws_bytes, st);
  } else {
    k::topk_select_rows(score_scratch, M, T_stride, topk, T_stride, topk_out, topk, st);
  }
}

void ml5_dsa_indexer_topk_batch(const bf16* q_idx, const bf16* w_idx,
                                const uint8_t* const* idx_k_ptrs, const int64_t* pos_d,
                                int B, int Hi, int T_max, int topk,
                                float* score_scratch, int32_t* topk_out, cudaStream_t st,
                                void* topk_ws, size_t topk_ws_bytes,
                                uint8_t* q_fp8_ws, float* w_eff_ws,
                                int w_stride) {
  if (B <= 0 || T_max <= topk) return;
  const int ws = (w_stride > 0) ? w_stride : Hi;
  const float w_scale = 1.0f / (sqrtf(128.0f) * sqrtf((float)Hi));
  if (dsa_fp8_tc_enabled() && Hi == 4 && q_fp8_ws && w_eff_ws) {
    dsa_idx_quant_q_k<<<B * Hi, 128, 0, st>>>(q_idx, w_idx, ws, B, Hi, w_scale, q_fp8_ws, w_eff_ws);
    dim3 g((T_max + 511) / 512, B);
    dsa_idx_scores_fp8_tc_small_k<true, false><<<g, 128, 0, st>>>(
        q_fp8_ws, w_eff_ws, nullptr, idx_k_ptrs, B, 0, pos_d, T_max, score_scratch);
  } else {
    dim3 g((T_max + 31) / 32, B);
    dsa_idx_scores_k<true><<<g, 128, 0, st>>>(
        q_idx, w_idx, ws, nullptr, idx_k_ptrs, 0, pos_d, Hi, T_max, w_scale, score_scratch);
  }
  if (dsa_topk_fast_enabled() && topk <= 2048 && T_max <= 262144) {
    dsa_topk_fast_k<true><<<B, 512, 0, st>>>(score_scratch, T_max, topk, 0, pos_d, topk_out);
  } else if (topk_ws && topk_ws_bytes > 0 && B <= 16 && T_max >= 8192) {
    k::topk_select_rows_t_ws(score_scratch, B, nullptr, T_max, topk, T_max, topk_out, topk,
                             topk_ws, topk_ws_bytes, st);
  } else {
    k::topk_select_rows(score_scratch, B, T_max, topk, T_max, topk_out, topk, st);
  }
}

void ml5_dsa_sparse_mqa(const bf16* qkv, int qkv_stride, const uint8_t* kv_cache,
                        const int32_t* topk_idx, int topk,
                        int M, int n_heads, int64_t pos0, const int64_t* pos0_d, float scale,
                        bf16* out, float* splitk_scratch, cudaStream_t st) {
  if (M <= 0) return;
  if (dsa_mqa_tc_enabled() && M > 8 && n_heads == 16) {
    static const bool use_dense_q4 = !(getenv("HIVE_ML5_DSA_DENSE_Q4") && strcmp(getenv("HIVE_ML5_DSA_DENSE_Q4"), "0") == 0);
    if (use_dense_q4 && pos0_d == nullptr) {
      const int dense_m = (topk_idx == nullptr)
                              ? M
                              : std::max(0, std::min(M, (int)((int64_t)topk - pos0)));
      if (dense_m >= 16) {
        static bool q4_cfg = false;
        if (!q4_cfg) {
          CUDA_CHECK(cudaFuncSetAttribute(dsa_dense_mqa_tc16_q4_k,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, kDsaQ4SmemBytes));
          q4_cfg = true;
        }
        dsa_dense_mqa_tc16_q4_k<<<(dense_m + 3) / 4, 512, kDsaQ4SmemBytes, st>>>(
            qkv, qkv_stride, kv_cache, dense_m, pos0, scale, out);
        const int rem_m = M - dense_m;
        if (rem_m > 0) {
          dsa_sparse_mqa_tc16_k<<<rem_m, 128, 0, st>>>(
              qkv + (int64_t)dense_m * qkv_stride, qkv_stride, kv_cache,
              topk_idx ? (topk_idx + (int64_t)dense_m * topk) : nullptr, topk,
              pos0 + dense_m, nullptr, scale, out + (int64_t)dense_m * 16 * 256);
        }
        return;
      }
    }
    dsa_sparse_mqa_tc16_k<<<M, 128, 0, st>>>(
        qkv, qkv_stride, kv_cache, topk_idx, topk, pos0, pos0_d, scale, out);
    return;
  }
  // Always use Split-K for small-M decode/verify when scratch is available: fills SMs even at short pos (<256)
  // and eliminates the pos=255->256 CUDA Graph T_bucket recapture boundary!
  const bool use_splitk = (splitk_scratch != nullptr) && (M <= 8) &&
                          (dsa_adapt_splitk_enabled() || topk_idx != nullptr || pos0 + M >= 256);
  const int S = (use_splitk && dsa_adapt_splitk_enabled())
                    ? ((M == 1) ? 32 : ((M <= 3) ? 16 : kMl5DsaSplitK))
                    : kMl5DsaSplitK;
  if ((n_heads & 7) == 0) {
    if (use_splitk) {
      dsa_sparse_mqa_mhead_k<false, true><<<dim3(n_heads / 8, M, S), 256, 0, st>>>(
          qkv, qkv_stride, kv_cache, nullptr, topk_idx, topk, n_heads, pos0, pos0_d, scale, S, nullptr, splitk_scratch);
      dsa_sparse_mqa_reduce_k<<<dim3(n_heads, M), 128, 0, st>>>(splitk_scratch, n_heads, S, out);
    } else {
      dsa_sparse_mqa_mhead_k<false, false><<<dim3(n_heads / 8, M), 256, 0, st>>>(
          qkv, qkv_stride, kv_cache, nullptr, topk_idx, topk, n_heads, pos0, pos0_d, scale, 1, out, nullptr);
    }
    return;
  }
  if (use_splitk) {
    dsa_sparse_mqa_splitk_k<<<dim3(n_heads, M, S), 128, 0, st>>>(
        qkv, qkv_stride, kv_cache, topk_idx, topk, n_heads, pos0, pos0_d, scale, S, splitk_scratch);
    dsa_sparse_mqa_reduce_k<<<dim3(n_heads, M), 128, 0, st>>>(splitk_scratch, n_heads, S, out);
  } else {
    dsa_sparse_mqa_k<false><<<dim3(n_heads, M), 128, 0, st>>>(
        qkv, qkv_stride, kv_cache, nullptr, topk_idx, topk, n_heads, pos0, pos0_d, scale, out);
  }
}

void ml5_dsa_sparse_mqa_batch(const bf16* qkv, int qkv_stride,
                              const uint8_t* const* kv_ptrs, const int64_t* pos_d,
                              const int32_t* topk_idx, int topk,
                              int B, int n_heads, float scale,
                              bf16* out, cudaStream_t st,
                              float* splitk_scratch, int T_max) {
  if (B <= 0) return;
  const bool use_splitk = dsa_adapt_splitk_enabled() && (splitk_scratch != nullptr) && (B <= 32);
  const int S = (B == 1) ? 32 : ((B <= 3) ? 16 : ((B <= 8) ? kMl5DsaSplitK : ((B <= 16) ? 4 : 2)));
  if ((n_heads & 7) == 0) {
    if (use_splitk) {
      dsa_sparse_mqa_mhead_k<true, true><<<dim3(n_heads / 8, B, S), 256, 0, st>>>(
          qkv, qkv_stride, nullptr, kv_ptrs, topk_idx, topk, n_heads, 0, pos_d, scale, S, nullptr, splitk_scratch);
      dsa_sparse_mqa_reduce_k<<<dim3(n_heads, B), 128, 0, st>>>(splitk_scratch, n_heads, S, out);
    } else {
      dsa_sparse_mqa_mhead_k<true, false><<<dim3(n_heads / 8, B), 256, 0, st>>>(
          qkv, qkv_stride, nullptr, kv_ptrs, topk_idx, topk, n_heads, 0, pos_d, scale, 1, out, nullptr);
    }
    return;
  }
  dsa_sparse_mqa_k<true><<<dim3(n_heads, B), 128, 0, st>>>(
      qkv, qkv_stride, nullptr, kv_ptrs, topk_idx, topk, n_heads, 0, pos_d, scale, out);
}

}  // namespace hive::ml5
