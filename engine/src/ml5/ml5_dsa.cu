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

// Write one token's K[256] and V[256] as a 528-byte FP8 row:
//   [K_e4m3 (256) | V_e4m3 (256) | 4 x fp32 scales (16)] (1 scale per 128 elements).
__device__ void write_kv_row_528(const bf16* k_src, const bf16* v_src, uint8_t* row) {
  const int tid = threadIdx.x;  // 0..127
  float* scales = reinterpret_cast<float*>(row + 512);
  __shared__ float warp_max[4];

  for (int part = 0; part < 4; ++part) {
    const bf16* src = (part < 2) ? (k_src + part * 128) : (v_src + (part - 2) * 128);
    const float x = bf2f(src[tid]);
    float am = fabsf(x);
    for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
    if ((tid & 31) == 0) warp_max[tid >> 5] = am;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
    const float sc = ue8m0_scale_f32(gmax, 0.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    row[part * 128 + tid] = f32_to_e4m3(x * inv);
    if (tid == 0) scales[part] = sc;
    __syncthreads();
  }
}

__global__ void dsa_write_kv_k(const bf16* __restrict__ qkv, int q_dim, int stride,
                               int64_t pos0, const int64_t* __restrict__ pos0_d,
                               uint8_t* __restrict__ kv_cache) {
  const int m = blockIdx.x;
  const int64_t base_pos = pos0_d ? pos0_d[0] : pos0;
  const bf16* row_qkv = qkv + (int64_t)m * stride;
  uint8_t* dst = kv_cache + (base_pos + m) * kMl5KvRowBytes;
  write_kv_row_528(row_qkv + q_dim, row_qkv + q_dim + 256, dst);
}

__global__ void dsa_write_kv_batch_k(const bf16* __restrict__ qkv, int q_dim, int stride,
                                     const int64_t* __restrict__ pos_d,
                                     uint8_t* const* __restrict__ kv_ptrs) {
  const int b = blockIdx.x;
  const bf16* row_qkv = qkv + (int64_t)b * stride;
  uint8_t* dst = kv_ptrs[b] + pos_d[b] * kMl5KvRowBytes;
  write_kv_row_528(row_qkv + q_dim, row_qkv + q_dim + 256, dst);
}

// Indexer K LayerNorm(128) + FP8 quant -> 132-byte row [128 e4m3 | 1 fp32 scale].
__device__ void write_idx_k_row_132(const bf16* k_src, const bf16* ln_w, const bf16* ln_b,
                                    float eps, uint8_t* dst) {
  const int tid = threadIdx.x;  // 0..127
  const float x = bf2f(k_src[tid]);
  __shared__ float warp_tmp[4];

  float s = x;
  for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
  if ((tid & 31) == 0) warp_tmp[tid >> 5] = s;
  __syncthreads();
  const float mean = (warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3]) * (1.0f / 128.0f);

  const float diff = x - mean;
  float v = diff * diff;
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  if ((tid & 31) == 0) warp_tmp[tid >> 5] = v;
  __syncthreads();
  const float rstd = rsqrtf((warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3]) * (1.0f / 128.0f) + eps);

  const float normed = bf2f(f2bf(diff * rstd * bf2f(ln_w[tid]) + bf2f(ln_b[tid])));
  float am = fabsf(normed);
  for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, d));
  if ((tid & 31) == 0) warp_tmp[tid >> 5] = am;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(warp_tmp[0], warp_tmp[1]), fmaxf(warp_tmp[2], warp_tmp[3]));
  const float sc = ue8m0_scale_f32(gmax, 1e-10f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  dst[tid] = f32_to_e4m3(normed * inv);
  if (tid == 0) *reinterpret_cast<float*>(dst + 128) = sc;
}

__global__ void dsa_idx_write_k_k(const bf16* __restrict__ k_raw,
                                  const bf16* __restrict__ ln_w,
                                  const bf16* __restrict__ ln_b, float eps,
                                  int64_t pos0, const int64_t* __restrict__ pos0_d,
                                  uint8_t* __restrict__ idx_cache) {
  const int m = blockIdx.x;
  const int64_t base_pos = pos0_d ? pos0_d[0] : pos0;
  write_idx_k_row_132(k_raw + (int64_t)m * 128, ln_w, ln_b, eps,
                      idx_cache + (base_pos + m) * kMl5IdxRowBytes);
}

__global__ void dsa_idx_write_k_batch_k(const bf16* __restrict__ k_raw,
                                        const bf16* __restrict__ ln_w,
                                        const bf16* __restrict__ ln_b, float eps,
                                        const int64_t* __restrict__ pos_d,
                                        uint8_t* const* __restrict__ idx_ptrs) {
  const int b = blockIdx.x;
  write_idx_k_row_132(k_raw + (int64_t)b * 128, ln_w, ln_b, eps,
                      idx_ptrs[b] + pos_d[b] * kMl5IdxRowBytes);
}

// Compute causal DSA indexer scores using hardware PTX cvt.rn.f16x2.e4m3x2 + coalesced uint32 loads:
//   score[m, j] = sum_{h=0..Hi-1} (w[m,h] * w_scale) * ReLU(dot(q_deq[m,h], k_deq[j]))  for j <= vis,
//                 -INF for j > vis.
template <bool BATCHED>
__global__ void dsa_idx_scores_k(const bf16* __restrict__ q_idx,
                                 const bf16* __restrict__ w_idx,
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
    if (tid == 0) w_sh[h] = bf2f(w_idx[(int64_t)m * Hi + h]) * sc * w_scale;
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
  dsa_write_kv_k<<<M, 128, 0, st>>>(qkv, q_dim, q_dim + 512, pos0, pos0_d, kv_cache);
}

void ml5_dsa_write_kv_fp8_batch(const bf16* qkv, int q_dim, int B, const int64_t* pos_d,
                                uint8_t* const* kv_ptrs, cudaStream_t st) {
  if (B <= 0) return;
  dsa_write_kv_batch_k<<<B, 128, 0, st>>>(qkv, q_dim, q_dim + 512, pos_d, kv_ptrs);
}

void ml5_dsa_idx_write_k(const bf16* k_raw, const bf16* ln_w, const bf16* ln_b, float eps,
                         int M, int64_t pos0, const int64_t* pos0_d, uint8_t* idx_k_cache, cudaStream_t st) {
  if (M <= 0) return;
  dsa_idx_write_k_k<<<M, 128, 0, st>>>(k_raw, ln_w, ln_b, eps, pos0, pos0_d, idx_k_cache);
}

void ml5_dsa_idx_write_k_batch(const bf16* k_raw, const bf16* ln_w, const bf16* ln_b, float eps,
                               int B, const int64_t* pos_d, uint8_t* const* idx_k_ptrs, cudaStream_t st) {
  if (B <= 0) return;
  dsa_idx_write_k_batch_k<<<B, 128, 0, st>>>(k_raw, ln_w, ln_b, eps, pos_d, idx_k_ptrs);
}

void ml5_dsa_indexer_topk(const bf16* q_idx, const bf16* w_idx, const uint8_t* idx_k_cache,
                          int M, int Hi, int64_t pos0, const int64_t* pos0_d, int T_stride, int topk,
                          float* score_scratch, int32_t* topk_out, cudaStream_t st,
                          void* topk_ws, size_t topk_ws_bytes) {
  if (M <= 0 || T_stride <= topk) return;
  const float w_scale = 1.0f / (sqrtf(128.0f) * sqrtf((float)Hi));
  dim3 g((T_stride + 31) / 32, M);
  dsa_idx_scores_k<false><<<g, 128, 0, st>>>(
      q_idx, w_idx, idx_k_cache, nullptr, pos0, pos0_d, Hi, T_stride, w_scale, score_scratch);
  if (topk_ws && topk_ws_bytes > 0 && M <= 16 && T_stride >= 8192) {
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
                                void* topk_ws, size_t topk_ws_bytes) {
  if (B <= 0 || T_max <= topk) return;
  const float w_scale = 1.0f / (sqrtf(128.0f) * sqrtf((float)Hi));
  dim3 g((T_max + 31) / 32, B);
  dsa_idx_scores_k<true><<<g, 128, 0, st>>>(
      q_idx, w_idx, nullptr, idx_k_ptrs, 0, pos_d, Hi, T_max, w_scale, score_scratch);
  if (topk_ws && topk_ws_bytes > 0 && B <= 16 && T_max >= 8192) {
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
  const bool use_splitk = (splitk_scratch != nullptr) && (M <= 8) &&
                          (topk_idx != nullptr || pos0 + M >= 256);
  if ((n_heads & 7) == 0) {
    if (use_splitk) {
      constexpr int S = kMl5DsaSplitK;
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
    constexpr int S = kMl5DsaSplitK;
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
                              bf16* out, cudaStream_t st) {
  if (B <= 0) return;
  if ((n_heads & 7) == 0) {
    dsa_sparse_mqa_mhead_k<true, false><<<dim3(n_heads / 8, B), 256, 0, st>>>(
        qkv, qkv_stride, nullptr, kv_ptrs, topk_idx, topk, n_heads, 0, pos_d, scale, 1, out, nullptr);
    return;
  }
  dsa_sparse_mqa_k<true><<<dim3(n_heads, B), 128, 0, st>>>(
      qkv, qkv_stride, nullptr, kv_ptrs, topk_idx, topk, n_heads, 0, pos_d, scale, out);
}

}  // namespace hive::ml5
