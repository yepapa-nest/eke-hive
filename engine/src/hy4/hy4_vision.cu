// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash Vision Encoder (`vit.*`): 27-layer SigLIP2-So400m + bilinear position-embedding
// interpolation + optional 2D RoPE + 2x2 perceive patch merger with per-row image_newline.
#include "hive/hy4/hy4_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "hive/common.h"
#include "hive/hy4/hy4_kernels.h"
#include "nlohmann/json.hpp"

namespace hive::hy4 {

namespace {

inline int grid_1d(size_t n, int threads = 256, int max_blocks = 65535) {
  if (n == 0) return 0;
  return static_cast<int>(std::min<size_t>((n + threads - 1) / threads, static_cast<size_t>(max_blocks)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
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

// Add patch_b [H] and bilinear-interpolated pos_emb [pos_edge, pos_edge, H] (F32) to x [gh*gw, H] (BF16).
// Matches F.interpolate(..., scale_factor=((gh+0.1)/pos_edge, (gw+0.1)/pos_edge), mode='bilinear', align_corners=False).
__global__ void vit_add_patch_bias_and_pos_k(bf16* __restrict__ x, const bf16* __restrict__ patch_b,
                                             const float* __restrict__ pos_emb,
                                             int gh, int gw, int pos_edge, int H) {
  const int p = static_cast<int>(blockIdx.x);
  const int r = p / gw;
  const int c = p % gw;

  const double scale_h = static_cast<double>(pos_edge) / (static_cast<double>(gh) + 0.1);
  const double scale_w = static_cast<double>(pos_edge) / (static_cast<double>(gw) + 0.1);
  double sy = (static_cast<double>(r) + 0.5) * scale_h - 0.5;
  double sx = (static_cast<double>(c) + 0.5) * scale_w - 0.5;
  const double max_coord = static_cast<double>(pos_edge - 1);
  if (sy < 0.0) sy = 0.0;
  if (sy > max_coord) sy = max_coord;
  if (sx < 0.0) sx = 0.0;
  if (sx > max_coord) sx = max_coord;

  const int y0 = static_cast<int>(floor(sy));
  const int x0 = static_cast<int>(floor(sx));
  const int y1 = (y0 + 1 < pos_edge) ? (y0 + 1) : y0;
  const int x1 = (x0 + 1 < pos_edge) ? (x0 + 1) : x0;
  const float wy = static_cast<float>(sy - static_cast<double>(y0));
  const float wx = static_cast<float>(sx - static_cast<double>(x0));
  const float w00 = (1.0f - wy) * (1.0f - wx);
  const float w01 = (1.0f - wy) * wx;
  const float w10 = wy * (1.0f - wx);
  const float w11 = wy * wx;

  const float* p00 = pos_emb + (static_cast<size_t>(y0) * pos_edge + x0) * H;
  const float* p01 = pos_emb + (static_cast<size_t>(y0) * pos_edge + x1) * H;
  const float* p10 = pos_emb + (static_cast<size_t>(y1) * pos_edge + x0) * H;
  const float* p11 = pos_emb + (static_cast<size_t>(y1) * pos_edge + x1) * H;
  bf16* row = x + static_cast<size_t>(p) * H;

  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float patch_val = bf2f(f2bf(bf2f(row[d]) + bf2f(patch_b[d])));
    const float pos_val = bf2f(f2bf(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]));
    row[d] = f2bf(patch_val + pos_val);
  }
}

// Two-pass FP32 LayerNorm (numerically stable variance) for ViT hidden size H (1152, divisible by 8).
__global__ void vit_layernorm_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                const bf16* __restrict__ b, bf16* __restrict__ y, int H, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const bf16* xr = x + row * H;
  bf16* yr = y + row * H;
  __shared__ float red[32];

  const int h8 = H >> 3;
  const uint4* xr8 = reinterpret_cast<const uint4*>(xr);
  const uint4* w8 = reinterpret_cast<const uint4*>(w);
  const uint4* b8 = reinterpret_cast<const uint4*>(b);
  uint4* yr8 = reinterpret_cast<uint4*>(yr);

  float sum = 0.0f;
  for (int i = threadIdx.x; i < h8; i += blockDim.x) {
    const uint4 v = xr8[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
  }
  const float mean = block_sum(sum, red) / static_cast<float>(H);

  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < h8; i += blockDim.x) {
    const uint4 v = xr8[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
              fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, fmaf(d7, d7, var_sum))))))));
  }
  const float inv = rsqrtf(block_sum(var_sum, red) / static_cast<float>(H) + eps);

  for (int i = threadIdx.x; i < h8; i += blockDim.x) {
    const uint4 v = xr8[i];
    const uint4 ww = __ldg(w8 + i);
    const uint4 bb = __ldg(b8 + i);
    auto norm2 = [&](uint32_t xv, uint32_t wv, uint32_t bv) -> uint32_t {
      const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv));
      const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv));
      const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv));
      const __nv_bfloat162 out = __floats2bfloat162_rn(
          fmaf((xf.x - mean) * inv, wf.x, bf.x),
          fmaf((xf.y - mean) * inv, wf.y, bf.y));
      return *reinterpret_cast<const uint32_t*>(&out);
    };
    yr8[i] = make_uint4(norm2(v.x, ww.x, bb.x), norm2(v.y, ww.y, bb.y),
                        norm2(v.z, ww.z, bb.z), norm2(v.w, ww.w, bb.w));
  }
}

// Optional full 2D RoPE on Q and K stored in fused QKV [N, 3*H] (stride 3*H, Q at +0, K at +H).
__global__ void vit_rope_2d_qkv_k(bf16* __restrict__ qkv,
                                  int gw, int heads, int hd, int H, float theta) {
  const int p = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int j = threadIdx.x;
  const int half = hd >> 1;
  if (j >= half) return;

  const int axis_freqs = half >> 1;
  const int r = p / gw;
  const int c = p % gw;
  const int pos = (j < axis_freqs) ? r : c;
  const int fi = (j < axis_freqs) ? j : (j - axis_freqs);

  const double inv_freq = 1.0 / pow(static_cast<double>(theta), (2.0 * static_cast<double>(fi)) / static_cast<double>(half));
  const double angle = static_cast<double>(pos) * inv_freq;
  double ds, dc;
  sincos(angle, &ds, &dc);
  const float cs = static_cast<float>(dc);
  const float sn = static_cast<float>(ds);

  const size_t base = static_cast<size_t>(p) * (3 * H) + static_cast<size_t>(h) * hd;
  bf16* qr = qkv + base;
  const float q0 = bf2f(qr[j]);
  const float q1 = bf2f(qr[j + half]);
  qr[j]        = f2bf(q0 * cs - q1 * sn);
  qr[j + half] = f2bf(q1 * cs + q0 * sn);

  bf16* kr = qkv + base + H;
  const float k0 = bf2f(kr[j]);
  const float k1 = bf2f(kr[j + half]);
  kr[j]        = f2bf(k0 * cs - k1 * sn);
  kr[j + half] = f2bf(k1 * cs + k0 * sn);
}

// Tiled bidirectional self-attention for head_dim = 72 reading Q, K, V from fused QKV [N, 3*H].
constexpr int kVitBQ = 8;
constexpr int kVitBK = 32;
constexpr int kVitHD = 72;

__device__ __forceinline__ void vit_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t vit_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t vit_pack_bf16_pair(bf16 a, bf16 b) {
  uint16_t lo, hi;
  std::memcpy(&lo, &a, 2);
  std::memcpy(&hi, &b, 2);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Tensor Core BF16 FlashAttention for ViT (head_dim = 72, padded to 80 = 5*16 in SMEM).
// 4 warps (128 threads) per block handle BQ = 64 queries (16 queries/warp), BK = 32 keys/values.
// Uses register-resident Q and register-packed P -> zero SMEM round-trip for attention probabilities.
constexpr int kVitTcBQ = 64;
constexpr int kVitTcBK = 32;
constexpr int kVitTcStride = 88;  // bank-conflict-free padding

__global__ void __launch_bounds__(128, 4) vit_flash_attn_tc_k(const bf16* __restrict__ qkv,
                                                              bf16* __restrict__ out,
                                                              int N, int H, float scale) {
  const int q_block = static_cast<int>(blockIdx.x) * kVitTcBQ;
  const int h = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;   // 0..7
  const int q = lane & 3;    // 0..3
  const int m0 = q_block + warp * 16 + r;
  const int m1 = m0 + 8;
  const int h_off = h * kVitHD;
  const size_t qkv_stride = static_cast<size_t>(H) * 3;

  __shared__ alignas(16) bf16 s_K[kVitTcBK][kVitTcStride];
  __shared__ alignas(16) bf16 s_V[kVitTcBK][kVitTcStride];

  // Load Q[16, 80] directly into m16n8k16 A-fragments (zero-padded for d >= 72).
  uint32_t qa[5][4];
  const bf16* qr0 = (m0 < N) ? (qkv + static_cast<size_t>(m0) * qkv_stride + h_off) : nullptr;
  const bf16* qr1 = (m1 < N) ? (qkv + static_cast<size_t>(m1) * qkv_stride + h_off) : nullptr;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c0 = k * 16 + 2 * q;
    const int c1 = c0 + 8;
    qa[k][0] = (qr0 && c0 < kVitHD) ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
    qa[k][1] = (qr1 && c0 < kVitHD) ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
    qa[k][2] = (qr0 && c1 < kVitHD) ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
    qa[k][3] = (qr1 && c1 < kVitHD) ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
  }

  float O[9][4] = {};  // 9 * 8 = 72 output dims!
  float mx0 = -1e30f, mx1 = -1e30f;
  float den0 = 0.0f, den1 = 0.0f;

  // 32 rows * 9 uint4 chunks (72 BF16 = 144 B = 9 * 16 B) = 288 chunks per tile.
  for (int k0 = 0; k0 < N; k0 += kVitTcBK) {
    const int bk = (N - k0 < kVitTcBK) ? (N - k0) : kVitTcBK;
    for (int idx = tid; idx < kVitTcBK * 10; idx += 128) {
      const int j = idx / 10;
      const int c8 = idx - j * 10;
      uint4 kv_val = make_uint4(0, 0, 0, 0);
      uint4 vv_val = make_uint4(0, 0, 0, 0);
      if (j < bk && c8 < 9) {
        const size_t base = static_cast<size_t>(k0 + j) * qkv_stride + h_off + c8 * 8;
        kv_val = __ldg(reinterpret_cast<const uint4*>(qkv + base + H));
        vv_val = __ldg(reinterpret_cast<const uint4*>(qkv + base + 2 * H));
      }
      *reinterpret_cast<uint4*>(&s_K[j][c8 * 8]) = kv_val;
      *reinterpret_cast<uint4*>(&s_V[j][c8 * 8]) = vv_val;
    }
    __syncthreads();

    // 1) QK^T: [16, 80] @ [32, 80]^T -> S[4][4] (4 x n=8 = 32 keys)
    float S[4][4] = {};
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int kr = ns * 8 + r;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int c0 = k * 16 + 2 * q;
        const uint32_t b[2] = {
            *reinterpret_cast<const uint32_t*>(&s_K[kr][c0]),
            *reinterpret_cast<const uint32_t*>(&s_K[kr][c0 + 8]),
        };
        vit_mma_bf16_m16n8k16(S[ns], qa[k], b);
      }
    }

    // 2) Mask OOB keys, scale, and compute online softmax in registers
    float t_mx0 = -1e30f, t_mx1 = -1e30f;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int j0 = ns * 8 + 2 * q;
      const int j1 = j0 + 1;
      S[ns][0] = (j0 < bk) ? (S[ns][0] * scale) : -INFINITY;
      S[ns][1] = (j1 < bk) ? (S[ns][1] * scale) : -INFINITY;
      S[ns][2] = (j0 < bk) ? (S[ns][2] * scale) : -INFINITY;
      S[ns][3] = (j1 < bk) ? (S[ns][3] * scale) : -INFINITY;
      t_mx0 = fmaxf(t_mx0, fmaxf(S[ns][0], S[ns][1]));
      t_mx1 = fmaxf(t_mx1, fmaxf(S[ns][2], S[ns][3]));
    }
    t_mx0 = fmaxf(t_mx0, __shfl_xor_sync(0xffffffffu, t_mx0, 1));
    t_mx0 = fmaxf(t_mx0, __shfl_xor_sync(0xffffffffu, t_mx0, 2));
    t_mx1 = fmaxf(t_mx1, __shfl_xor_sync(0xffffffffu, t_mx1, 1));
    t_mx1 = fmaxf(t_mx1, __shfl_xor_sync(0xffffffffu, t_mx1, 2));

    const float m_new0 = fmaxf(mx0, t_mx0);
    const float m_new1 = fmaxf(mx1, t_mx1);
    const float a0 = expf(mx0 - m_new0);
    const float a1 = expf(mx1 - m_new1);

    float p[4][4];
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      p[ns][0] = expf(S[ns][0] - m_new0);
      p[ns][1] = expf(S[ns][1] - m_new0);
      p[ns][2] = expf(S[ns][2] - m_new1);
      p[ns][3] = expf(S[ns][3] - m_new1);
      s0 += p[ns][0] + p[ns][1];
      s1 += p[ns][2] + p[ns][3];
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    den0 = den0 * a0 + s0;
    den1 = den1 * a1 + s1;
    mx0 = m_new0;
    mx1 = m_new1;

#pragma unroll
    for (int nd = 0; nd < 9; ++nd) {
      O[nd][0] *= a0;
      O[nd][1] *= a0;
      O[nd][2] *= a1;
      O[nd][3] *= a1;
    }

    // 3) PV: [16, 32] @ [32, 72] -> O[9][4] (register-packed P0 [0..15], P1 [16..31])
    const uint32_t P0[4] = {
        vit_pack_bf16x2(p[0][0], p[0][1]), vit_pack_bf16x2(p[0][2], p[0][3]),
        vit_pack_bf16x2(p[1][0], p[1][1]), vit_pack_bf16x2(p[1][2], p[1][3]),
    };
    const uint32_t P1[4] = {
        vit_pack_bf16x2(p[2][0], p[2][1]), vit_pack_bf16x2(p[2][2], p[2][3]),
        vit_pack_bf16x2(p[3][0], p[3][1]), vit_pack_bf16x2(p[3][2], p[3][3]),
    };
#pragma unroll
    for (int nd = 0; nd < 9; ++nd) {
      const int dc = nd * 8 + r;
      const uint32_t b0[2] = {
          vit_pack_bf16_pair(s_V[2 * q][dc], s_V[2 * q + 1][dc]),
          vit_pack_bf16_pair(s_V[2 * q + 8][dc], s_V[2 * q + 9][dc]),
      };
      vit_mma_bf16_m16n8k16(O[nd], P0, b0);
      const uint32_t b1[2] = {
          vit_pack_bf16_pair(s_V[16 + 2 * q][dc], s_V[16 + 2 * q + 1][dc]),
          vit_pack_bf16_pair(s_V[16 + 2 * q + 8][dc], s_V[16 + 2 * q + 9][dc]),
      };
      vit_mma_bf16_m16n8k16(O[nd], P1, b1);
    }
    __syncthreads();
  }

  const float inv0 = (den0 > 0.0f) ? (1.0f / den0) : 0.0f;
  const float inv1 = (den1 > 0.0f) ? (1.0f / den1) : 0.0f;
  if (m0 < N) {
    bf16* dst0 = out + static_cast<size_t>(m0) * H + h_off;
#pragma unroll
    for (int nd = 0; nd < 9; ++nd) {
      *reinterpret_cast<uint32_t*>(dst0 + nd * 8 + 2 * q) = vit_pack_bf16x2(O[nd][0] * inv0, O[nd][1] * inv0);
    }
  }
  if (m1 < N) {
    bf16* dst1 = out + static_cast<size_t>(m1) * H + h_off;
#pragma unroll
    for (int nd = 0; nd < 9; ++nd) {
      *reinterpret_cast<uint32_t*>(dst1 + nd * 8 + 2 * q) = vit_pack_bf16x2(O[nd][2] * inv1, O[nd][3] * inv1);
    }
  }
}

// Reference scalar FlashAttention-style bidirectional self-attention (escape hatch HIVE_HY4_VIT_TC=0).
__global__ void __launch_bounds__(256) vit_flash_attn_k(const bf16* __restrict__ qkv,
                                                        bf16* __restrict__ out,
                                                        int N, int H, float scale) {
  const int q_base = static_cast<int>(blockIdx.x) * kVitBQ;
  const int h = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_idx = q_base + warp;
  const int h_off = h * kVitHD;
  const size_t qkv_stride = static_cast<size_t>(H) * 3;

  __shared__ float s_K[kVitBK][kVitHD];
  __shared__ float s_V[kVitBK][kVitHD];
  __shared__ float s_scores[kVitBQ][kVitBK];

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_idx < N) {
    const bf16* qr = qkv + static_cast<size_t>(q_idx) * qkv_stride + h_off;
    q0 = bf2f(qr[lane]);
    q1 = bf2f(qr[lane + 32]);
    if (lane < kVitHD - 64) q2 = bf2f(qr[lane + 64]);
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
  float m_max = -INFINITY;
  float l_sum = 0.0f;

  for (int k0 = 0; k0 < N; k0 += kVitBK) {
    const int bk = (N - k0 < kVitBK) ? (N - k0) : kVitBK;
    const int tile_elems = bk * kVitHD;
    for (int idx = threadIdx.x; idx < tile_elems; idx += 256) {
      const int j = idx / kVitHD;
      const int d = idx % kVitHD;
      const size_t g_off = static_cast<size_t>(k0 + j) * qkv_stride + h_off + d;
      s_K[j][d] = bf2f(qkv[g_off + H]);
      s_V[j][d] = bf2f(qkv[g_off + 2 * H]);
    }
    __syncthreads();

    if (q_idx < N) {
      for (int j = 0; j < bk; ++j) {
        float dot = fmaf(q0, s_K[j][lane], q1 * s_K[j][lane + 32]);
        if (lane < kVitHD - 64) dot = fmaf(q2, s_K[j][lane + 64], dot);
        dot = warp_sum(dot);
        if (lane == 0) s_scores[warp][j] = dot * scale;
      }
      __syncwarp();

      const float my_sc = (lane < bk) ? s_scores[warp][lane] : -INFINITY;
      float tile_max = my_sc;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, o));

      const float m_new = fmaxf(m_max, tile_max);
      const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
      const float my_p = (lane < bk) ? expf(my_sc - m_new) : 0.0f;
      s_scores[warp][lane] = my_p;
      const float tile_sum = warp_sum(my_p);
      __syncwarp();

      l_sum = l_sum * alpha + tile_sum;
      a0 *= alpha;
      a1 *= alpha;
      a2 *= alpha;
      m_max = m_new;

      for (int j = 0; j < bk; ++j) {
        const float p = s_scores[warp][j];
        a0 = fmaf(p, s_V[j][lane], a0);
        a1 = fmaf(p, s_V[j][lane + 32], a1);
        if (lane < kVitHD - 64) a2 = fmaf(p, s_V[j][lane + 64], a2);
      }
    }
    __syncthreads();
  }

  if (q_idx < N) {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16* dst = out + static_cast<size_t>(q_idx) * H + h_off;
    dst[lane] = f2bf(a0 * inv_l);
    dst[lane + 32] = f2bf(a1 * inv_l);
    if (lane < kVitHD - 64) dst[lane + 64] = f2bf(a2 * inv_l);
  }
}

// Fused x += bf16(proj_out + bias)
__global__ void vit_add_bias_residual_k(bf16* __restrict__ x, const bf16* __restrict__ proj_out,
                                        const bf16* __restrict__ bias, size_t total, int H) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = bf2f(f2bf(bf2f(proj_out[i]) + bf2f(bias[i % static_cast<size_t>(H)])));
    x[i] = f2bf(bf2f(x[i]) + v);
  }
}

// Fused bias + exact (erf) GELU in-place
__global__ void vit_bias_gelu_inplace_k(bf16* __restrict__ x, const bf16* __restrict__ bias, size_t total, int N) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = bf2f(f2bf(bf2f(x[i]) + bf2f(bias[i % static_cast<size_t>(N)])));
    x[i] = f2bf(0.5f * v * (1.0f + erff(v * kInvSqrt2)));
  }
}

// Gather 2x2 spatial patches from [gh, gw, H] into [mh * mw, 4 * H] in row-major (dr, dc) order.
__global__ void vit_gather_2x2_k(const bf16* __restrict__ src, bf16* __restrict__ dst,
                                 int gw, int mw, int H) {
  const int cell = static_cast<int>(blockIdx.x);
  const int mr = cell / mw;
  const int mc = cell % mw;
  bf16* out_row = dst + static_cast<size_t>(cell) * (4 * H);

#pragma unroll
  for (int dr = 0; dr < 2; ++dr) {
#pragma unroll
    for (int dc = 0; dc < 2; ++dc) {
      const bf16* in_row = src + (static_cast<size_t>(2 * mr + dr) * gw + (2 * mc + dc)) * H;
      bf16* dst_slot = out_row + static_cast<size_t>(dr * 2 + dc) * H;
      for (int d = threadIdx.x; d < H; d += blockDim.x) dst_slot[d] = in_row[d];
    }
  }
}

// Add proj.2 bias and interleave image_newline at column `mw` of each merged row -> [mh * (mw + 1), out_H].
__global__ void vit_interleave_newline_k(const bf16* __restrict__ merged_out,
                                         const bf16* __restrict__ c2_bias,
                                         const bf16* __restrict__ img_newline,
                                         bf16* __restrict__ out_dev,
                                         int mw, int out_H) {
  const int out_row = static_cast<int>(blockIdx.x);
  const int row_stride = mw + 1;
  const int mr = out_row / row_stride;
  const int col = out_row % row_stride;
  bf16* dst = out_dev + static_cast<size_t>(out_row) * out_H;

  if (col < mw) {
    const bf16* src = merged_out + (static_cast<size_t>(mr) * mw + col) * out_H;
    for (int d = threadIdx.x; d < out_H; d += blockDim.x) {
      dst[d] = f2bf(bf2f(src[d]) + bf2f(c2_bias[d]));
    }
  } else {
    for (int d = threadIdx.x; d < out_H; d += blockDim.x) {
      dst[d] = img_newline[d];
    }
  }
}

inline uint16_t f32_to_bf16_bits_host(float v) {
  const bf16 b = f2bf(v);
  uint16_t u = 0;
  std::memcpy(&u, &b, sizeof(u));
  return u;
}

inline float bf16_bits_to_f32_host(uint16_t u) {
  bf16 b;
  std::memcpy(&b, &u, sizeof(u));
  return bf2f(b);
}

bool config_enables_vit_2d_rope(const std::string& ckpt_dir) {
  std::ifstream ifs(ckpt_dir + "/config.json");
  if (!ifs.is_open()) return false;
  try {
    nlohmann::json j;
    ifs >> j;
    if (j.contains("vision_config") && j["vision_config"].is_object()) {
      const auto& vc = j["vision_config"];
      if (vc.contains("use_2d_rope") && vc["use_2d_rope"].is_boolean()) {
        return vc["use_2d_rope"].get<bool>();
      }
    }
  } catch (...) {
  }
  return false;
}

}  // namespace

Hy4Vision::Hy4Vision(Hy4Model& model) {
  const Hy4Config& c = model.cfg();
  H_ = c.vit_hidden;
  heads_ = c.vit_heads;
  hd_ = H_ / heads_;
  inter_ = c.vit_inter;
  out_H_ = c.hidden;
  pos_edge_ = c.vit_max_image_size / c.vit_patch;
  eps_ = c.vit_eps;
  // Published Hy4 Flash checkpoints omit `use_2d_rope` (defaults to false in both HF and vLLM).
  rope_theta_ = config_enables_vit_2d_rope(model.ckpt().dir()) ? c.vit_rope_theta : 0.0f;

  HIVE_CHECK(hd_ == kVitHD && c.vit_patch == 16 && c.vit_merge == 2,
             "Hy4Vision: unsupported ViT head_dim/patch/merge geometry");

  auto& ckpt = model.ckpt();
  const std::vector<std::string> open_before_v = ckpt.open_shards();
  std::set<std::string> open_before(open_before_v.begin(), open_before_v.end());

  // Patch embedding: [1152, 3, 16, 16] == flat [1152, 768] BF16
  patch_w_ = model.load_bf16_dev("vit.embeddings.patch_embedding.weight");
  patch_b_ = model.load_bf16_dev("vit.embeddings.patch_embedding.bias");

  // Position embedding: [pos_edge^2 + 1, H] -> drop CLS row 0 -> [pos_edge^2, H] FP32
  {
    const TensorInfo& pt = ckpt.get("vit.embeddings.position_embedding.weight");
    const size_t grid_rows = static_cast<size_t>(pos_edge_) * pos_edge_;
    HIVE_CHECK(static_cast<size_t>(pt.numel()) == (grid_rows + 1) * static_cast<size_t>(H_),
               "Hy4Vision: unexpected position_embedding.weight numel");
    const size_t keep_elems = grid_rows * static_cast<size_t>(H_);
    std::vector<float> pos_f32(keep_elems);
    if (pt.dtype == "F32") {
      std::memcpy(pos_f32.data(), pt.data + static_cast<size_t>(H_) * sizeof(float), keep_elems * sizeof(float));
    } else if (pt.dtype == "BF16") {
      const auto* src = reinterpret_cast<const uint16_t*>(pt.data) + H_;
      for (size_t i = 0; i < keep_elems; ++i) pos_f32[i] = bf16_bits_to_f32_host(src[i]);
    } else {
      HIVE_CHECK(false, "Hy4Vision: unsupported position_embedding dtype: " + pt.dtype);
    }
    pos_emb_.alloc(keep_elems * sizeof(float));
    CUDA_CHECK(cudaMemcpy(pos_emb_.p, pos_f32.data(), pos_emb_.n, cudaMemcpyHostToDevice));
  }

  // 27 transformer blocks
  layers_.resize(c.vit_layers);
  for (int i = 0; i < c.vit_layers; ++i) {
    const std::string p = "vit.layers." + std::to_string(i) + ".";
    Hy4VitBlockWeights& L = layers_[i];
    L.ln1_w = model.load_bf16_dev(p + "input_layernorm.weight");
    L.ln1_b = model.load_bf16_dev(p + "input_layernorm.bias");
    L.ln2_w = model.load_bf16_dev(p + "post_attention_layernorm.weight");
    L.ln2_b = model.load_bf16_dev(p + "post_attention_layernorm.bias");
    DevBuf qw = model.load_bf16_dev(p + "self_attn.q_proj.weight");
    DevBuf qb = model.load_bf16_dev(p + "self_attn.q_proj.bias");
    DevBuf kw = model.load_bf16_dev(p + "self_attn.k_proj.weight");
    DevBuf kb = model.load_bf16_dev(p + "self_attn.k_proj.bias");
    DevBuf vw = model.load_bf16_dev(p + "self_attn.v_proj.weight");
    DevBuf vb = model.load_bf16_dev(p + "self_attn.v_proj.bias");
    const size_t w_sz = qw.n;
    const size_t b_sz = qb.n;
    L.qkv_w.alloc(w_sz * 3);
    L.qkv_b.alloc(b_sz * 3);
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(L.qkv_w.p) + 0 * w_sz, qw.p, w_sz, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(L.qkv_w.p) + 1 * w_sz, kw.p, w_sz, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(L.qkv_w.p) + 2 * w_sz, vw.p, w_sz, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(L.qkv_b.p) + 0 * b_sz, qb.p, b_sz, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(L.qkv_b.p) + 1 * b_sz, kb.p, b_sz, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(L.qkv_b.p) + 2 * b_sz, vb.p, b_sz, cudaMemcpyDeviceToDevice));
    L.o_w = model.load_bf16_dev(p + "self_attn.o_proj.weight");
    L.o_b = model.load_bf16_dev(p + "self_attn.o_proj.bias");
    L.fc1_w = model.load_bf16_dev(p + "mlp.dense_h_to_4h.weight");
    L.fc1_b = model.load_bf16_dev(p + "mlp.dense_h_to_4h.bias");
    L.fc2_w = model.load_bf16_dev(p + "mlp.dense_4h_to_h.weight");
    L.fc2_b = model.load_bf16_dev(p + "mlp.dense_4h_to_h.bias");
  }

  // vit.perceive patch merger
  perc_norm_ = model.load_bf16_dev("vit.perceive.norm.weight");
  img_newline_ = model.load_bf16_dev("vit.perceive.image_newline");
  perc_c0_b_ = model.load_bf16_dev("vit.perceive.proj.0.bias");
  perc_c2_w_ = model.load_bf16_dev("vit.perceive.proj.2.weight");
  perc_c2_b_ = model.load_bf16_dev("vit.perceive.proj.2.bias");

  // Reorder Conv2d weight [O=4608, C=1152, kh=2, kw=2] -> [4608, 4 * 1152] with inner index (dr*2+dc)*C + c.
  {
    const TensorInfo& t = ckpt.get("vit.perceive.proj.0.weight");
    const int O = 4 * H_;
    const size_t total = static_cast<size_t>(O) * static_cast<size_t>(H_) * 4;
    HIVE_CHECK(static_cast<size_t>(t.numel()) == total, "Hy4Vision: unexpected perceive.proj.0.weight shape");
    std::vector<uint16_t> dst(total);
    if (t.dtype == "BF16") {
      const auto* src = reinterpret_cast<const uint16_t*>(t.data);
      for (int o = 0; o < O; ++o) {
        for (int ch = 0; ch < H_; ++ch) {
          for (int ij = 0; ij < 4; ++ij) {
            dst[static_cast<size_t>(o) * (4 * H_) + static_cast<size_t>(ij) * H_ + ch] =
                src[(static_cast<size_t>(o) * H_ + ch) * 4 + ij];
          }
        }
      }
    } else if (t.dtype == "F32") {
      const auto* src = reinterpret_cast<const float*>(t.data);
      for (int o = 0; o < O; ++o) {
        for (int ch = 0; ch < H_; ++ch) {
          for (int ij = 0; ij < 4; ++ij) {
            dst[static_cast<size_t>(o) * (4 * H_) + static_cast<size_t>(ij) * H_ + ch] =
                f32_to_bf16_bits_host(src[(static_cast<size_t>(o) * H_ + ch) * 4 + ij]);
          }
        }
      }
    } else {
      HIVE_CHECK(false, "Hy4Vision: unsupported perceive.proj.0.weight dtype: " + t.dtype);
    }
    perc_c0_w_.alloc(total * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpy(perc_c0_w_.p, dst.data(), perc_c0_w_.n, cudaMemcpyHostToDevice));
  }

  // Release any checkpoint shards opened solely for vision weight loading.
  for (const std::string& shard : ckpt.open_shards()) {
    if (open_before.find(shard) == open_before.end()) {
      ckpt.close_open_shard(shard);
    }
  }
}

void Hy4Vision::ensure_scratch(int n_patches) {
  if (n_patches <= scratch_cap_) return;
  const size_t N = static_cast<size_t>(n_patches);
  const size_t NM = static_cast<size_t>((n_patches + 3) / 4);
  x_buf_.alloc(N * H_ * sizeof(bf16));
  ln_buf_.alloc(N * H_ * sizeof(bf16));
  qkv_buf_.alloc(N * (3 * H_) * sizeof(bf16));
  attn_buf_.alloc(N * H_ * sizeof(bf16));
  o_buf_.alloc(N * H_ * sizeof(bf16));
  mlp_buf_.alloc(N * inter_ * sizeof(bf16));
  merged_in_.alloc(NM * (4 * H_) * sizeof(bf16));
  merged_mid_.alloc(NM * (4 * H_) * sizeof(bf16));
  merged_out_.alloc(NM * out_H_ * sizeof(bf16));
  scratch_cap_ = n_patches;
}

void Hy4Vision::encode(const bf16* patches_dev, int gh, int gw, bf16* out_dev, Blas& blas, cudaStream_t st) {
  HIVE_CHECK(gh > 0 && gw > 0 && (gh % 2 == 0) && (gw % 2 == 0), "Hy4Vision::encode: gh and gw must be positive even");
  const int N = gh * gw;
  ensure_scratch(N);
  blas.set_stream(st);

  bf16* X = x_buf_.as<bf16>();
  bf16* LN = ln_buf_.as<bf16>();
  bf16* QKV = qkv_buf_.as<bf16>();
  bf16* ATT = attn_buf_.as<bf16>();
  bf16* O = o_buf_.as<bf16>();
  bf16* MLP = mlp_buf_.as<bf16>();

  // 1. Patch linear projection + bias + bilinear interpolated position embeddings
  blas.gemm_bf16(patches_dev, patch_w_.as<bf16>(), X, N, H_, kPatchDim);
  vit_add_patch_bias_and_pos_k<<<N, 256, 0, st>>>(X, patch_b_.as<bf16>(), pos_emb_.as<float>(), gh, gw, pos_edge_, H_);
  CUDA_CHECK(cudaGetLastError());

  // 2. 27 ViT layers
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd_));
  static const bool vit_tc = !(getenv("HIVE_HY4_VIT_TC") && strcmp(getenv("HIVE_HY4_VIT_TC"), "0") == 0);
  const int attn_gx_tc = (N + kVitTcBQ - 1) / kVitTcBQ;
  const int attn_gx_ref = (N + kVitBQ - 1) / kVitBQ;
  const size_t nh = static_cast<size_t>(N) * H_;
  const size_t ni = static_cast<size_t>(N) * inter_;

  for (const Hy4VitBlockWeights& L : layers_) {
    // Pre-attention LayerNorm
    vit_layernorm_k<<<N, 128, 0, st>>>(X, L.ln1_w.as<bf16>(), L.ln1_b.as<bf16>(), LN, H_, eps_);
    CUDA_CHECK(cudaGetLastError());

    // Fused QKV projection + bias (1 GEMM + 1 bias launch instead of 3 + 3)
    blas.gemm_bf16(LN, L.qkv_w.as<bf16>(), QKV, N, 3 * H_, H_);
    hy4_add_bias_inplace(QKV, L.qkv_b.as<bf16>(), N, 3 * H_, st);

    // Optional 2D RoPE (enabled only when vision_config.use_2d_rope == true)
    if (rope_theta_ > 0.0f) {
      vit_rope_2d_qkv_k<<<dim3(N, heads_), 64, 0, st>>>(QKV, gw, heads_, hd_, H_, rope_theta_);
      CUDA_CHECK(cudaGetLastError());
    }

    // Bidirectional multi-head self-attention (Tensor Core BF16 MMA default; HIVE_HY4_VIT_TC=0 for scalar ref)
    if (vit_tc) {
      vit_flash_attn_tc_k<<<dim3(attn_gx_tc, heads_), 128, 0, st>>>(QKV, ATT, N, H_, attn_scale);
    } else {
      vit_flash_attn_k<<<dim3(attn_gx_ref, heads_), 256, 0, st>>>(QKV, ATT, N, H_, attn_scale);
    }
    CUDA_CHECK(cudaGetLastError());

    // Output projection + bias + residual
    blas.gemm_bf16(ATT, L.o_w.as<bf16>(), O, N, H_, H_);
    vit_add_bias_residual_k<<<grid_1d(nh), 256, 0, st>>>(X, O, L.o_b.as<bf16>(), nh, H_);
    CUDA_CHECK(cudaGetLastError());

    // Post-attention LayerNorm + MLP (exact GELU) + residual
    vit_layernorm_k<<<N, 128, 0, st>>>(X, L.ln2_w.as<bf16>(), L.ln2_b.as<bf16>(), LN, H_, eps_);
    CUDA_CHECK(cudaGetLastError());
    blas.gemm_bf16(LN, L.fc1_w.as<bf16>(), MLP, N, inter_, H_);
    vit_bias_gelu_inplace_k<<<grid_1d(ni), 256, 0, st>>>(MLP, L.fc1_b.as<bf16>(), ni, inter_);
    CUDA_CHECK(cudaGetLastError());
    blas.gemm_bf16(MLP, L.fc2_w.as<bf16>(), O, N, H_, inter_);
    vit_add_bias_residual_k<<<grid_1d(nh), 256, 0, st>>>(X, O, L.fc2_b.as<bf16>(), nh, H_);
    CUDA_CHECK(cudaGetLastError());
  }

  // 3. vit.perceive: RMSNorm -> 2x2 spatial gather -> Conv2d(k=2,s=2) -> GELU -> Conv2d(k=1) -> append image_newline per row
  const int mh = gh / 2;
  const int mw = gw / 2;
  const int M_merged = mh * mw;
  const int C0 = 4 * H_;

  hy4_rmsnorm(X, perc_norm_.as<bf16>(), LN, N, H_, eps_, st);
  vit_gather_2x2_k<<<M_merged, 256, 0, st>>>(LN, merged_in_.as<bf16>(), gw, mw, H_);
  CUDA_CHECK(cudaGetLastError());

  blas.gemm_bf16(merged_in_.as<bf16>(), perc_c0_w_.as<bf16>(), merged_mid_.as<bf16>(), M_merged, C0, C0);
  const size_t mid_n = static_cast<size_t>(M_merged) * C0;
  vit_bias_gelu_inplace_k<<<grid_1d(mid_n), 256, 0, st>>>(merged_mid_.as<bf16>(), perc_c0_b_.as<bf16>(), mid_n, C0);
  CUDA_CHECK(cudaGetLastError());

  blas.gemm_bf16(merged_mid_.as<bf16>(), perc_c2_w_.as<bf16>(), merged_out_.as<bf16>(), M_merged, out_H_, C0);
  const int total_out_rows = mh * (mw + 1);
  vit_interleave_newline_k<<<total_out_rows, 256, 0, st>>>(
      merged_out_.as<bf16>(), perc_c2_b_.as<bf16>(), img_newline_.as<bf16>(), out_dev, mw, out_H_);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
