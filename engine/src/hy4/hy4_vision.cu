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

constexpr float kVitLog2E = 1.4426950408889634f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ unsigned vit_shared_addr(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void vit_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(vit_shared_addr(dst)), "l"(src));
}

__device__ __forceinline__ void vit_cp_commit() {
  asm volatile("cp.async.commit_group;" ::);
}

__device__ __forceinline__ void vit_cp_wait0() {
  asm volatile("cp.async.wait_group 0;" ::);
}

__device__ __forceinline__ float vit_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void vit_load4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(vit_shared_addr(p)));
}

__device__ __forceinline__ void vit_load4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(vit_shared_addr(p)));
}

__device__ __forceinline__ void vit_load2_trans(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(vit_shared_addr(p)));
}

__device__ __forceinline__ void vit_unpack_u4(uint4 v, float (&f)[8]) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
  f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ uint4 vit_pack_u4(const float (&f)[8]) {
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f[4], f[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(f[6], f[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

// Add patch_b [H] and bilinear-interpolated pos_emb [pos_edge, pos_edge, H] (F32) to x [gh*gw, H] (BF16).
// Vectorized 128-bit uint4/float4 loads while preserving exact intermediate BF16 rounding boundaries.
__global__ void __launch_bounds__(256) vit_add_patch_bias_and_pos_k(bf16* __restrict__ x, const bf16* __restrict__ patch_b,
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

  const int h8 = H >> 3;
  uint4* row8 = reinterpret_cast<uint4*>(row);
  const uint4* pb8 = reinterpret_cast<const uint4*>(patch_b);
  const float4* p00_4 = reinterpret_cast<const float4*>(p00);
  const float4* p01_4 = reinterpret_cast<const float4*>(p01);
  const float4* p10_4 = reinterpret_cast<const float4*>(p10);
  const float4* p11_4 = reinterpret_cast<const float4*>(p11);

  for (int i = threadIdx.x; i < h8; i += blockDim.x) {
    float xf[8], bf[8], out[8];
    vit_unpack_u4(row8[i], xf);
    vit_unpack_u4(__ldg(pb8 + i), bf);
    const float4 a0 = __ldg(p00_4 + 2 * i + 0), a1 = __ldg(p00_4 + 2 * i + 1);
    const float4 b0 = __ldg(p01_4 + 2 * i + 0), b1 = __ldg(p01_4 + 2 * i + 1);
    const float4 c0 = __ldg(p10_4 + 2 * i + 0), c1 = __ldg(p10_4 + 2 * i + 1);
    const float4 d0 = __ldg(p11_4 + 2 * i + 0), d1 = __ldg(p11_4 + 2 * i + 1);
    const float pa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const float pb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const float pc[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float pd[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float patch_val = bf2f(f2bf(xf[u] + bf[u]));
      const float pos_val = bf2f(f2bf(w00 * pa[u] + w01 * pb[u] + w10 * pc[u] + w11 * pd[u]));
      out[u] = patch_val + pos_val;
    }
    row8[i] = vit_pack_u4(out);
  }
}

// Register-resident 1-read FP32 LayerNorm for H <= 2048 (160 threads = 5 warps for H = 1152 = 144 * 8):
//   1 global read of x (down from 3), 2 __syncthreads() total (down from 6).
__global__ void __launch_bounds__(256) vit_layernorm_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                                       const bf16* __restrict__ b, bf16* __restrict__ y,
                                                       int H, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const int h8 = H >> 3;
  __shared__ float s_red[2][8];

  float xf[8] = {};
  float sum = 0.0f;
  if (tid < h8) {
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(x + row * H) + tid), xf);
    sum = (xf[0] + xf[1]) + (xf[2] + xf[3]) + (xf[4] + xf[5]) + (xf[6] + xf[7]);
  }
  sum = warp_sum(sum);
  if (lane == 0) s_red[0][warp] = sum;
  __syncthreads();

  float total_sum = 0.0f;
#pragma unroll
  for (int wi = 0; wi < 8; ++wi) {
    if (wi < nwarps) total_sum += s_red[0][wi];
  }
  const float mean = total_sum / static_cast<float>(H);

  float var_sum = 0.0f;
  if (tid < h8) {
    const float d0 = xf[0] - mean, d1 = xf[1] - mean, d2 = xf[2] - mean, d3 = xf[3] - mean;
    const float d4 = xf[4] - mean, d5 = xf[5] - mean, d6 = xf[6] - mean, d7 = xf[7] - mean;
    var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
              fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
  }
  var_sum = warp_sum(var_sum);
  if (lane == 0) s_red[1][warp] = var_sum;
  __syncthreads();

  float total_var = 0.0f;
#pragma unroll
  for (int wi = 0; wi < 8; ++wi) {
    if (wi < nwarps) total_var += s_red[1][wi];
  }
  const float inv = rsqrtf(total_var / static_cast<float>(H) + eps);

  if (tid < h8) {
    float wf[8], bf[8], out[8];
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(w) + tid), wf);
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(b) + tid), bf);
#pragma unroll
    for (int u = 0; u < 8; ++u) out[u] = fmaf((xf[u] - mean) * inv, wf[u], bf[u]);
    reinterpret_cast<uint4*>(y + row * H)[tid] = vit_pack_u4(out);
  }
}

// Fused `x += bf16(proj_out + proj_bias)` + register-resident FP32 LayerNorm -> `y` (bit-identical rounding!).
// Eliminates 53 kernel launches & 53 full [N, H] DRAM round-trips across 27 ViT layers.
__global__ void __launch_bounds__(256) vit_add_bias_residual_layernorm_k(
    bf16* __restrict__ x, const bf16* __restrict__ proj_out, const bf16* __restrict__ proj_bias,
    const bf16* __restrict__ ln_w, const bf16* __restrict__ ln_b, bf16* __restrict__ y, int H, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const int h8 = H >> 3;
  __shared__ float s_red[2][8];

  float xf[8] = {};
  float sum = 0.0f;
  if (tid < h8) {
    uint4* xr8 = reinterpret_cast<uint4*>(x + row * H);
    float x_old[8], pf[8], pb[8];
    vit_unpack_u4(xr8[tid], x_old);
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(proj_out + row * H) + tid), pf);
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(proj_bias) + tid), pb);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float pv = bf2f(f2bf(pf[u] + pb[u]));
      xf[u] = bf2f(f2bf(x_old[u] + pv));
    }
    xr8[tid] = vit_pack_u4(xf);
    sum = (xf[0] + xf[1]) + (xf[2] + xf[3]) + (xf[4] + xf[5]) + (xf[6] + xf[7]);
  }
  sum = warp_sum(sum);
  if (lane == 0) s_red[0][warp] = sum;
  __syncthreads();

  float total_sum = 0.0f;
#pragma unroll
  for (int wi = 0; wi < 8; ++wi) {
    if (wi < nwarps) total_sum += s_red[0][wi];
  }
  const float mean = total_sum / static_cast<float>(H);

  float var_sum = 0.0f;
  if (tid < h8) {
    const float d0 = xf[0] - mean, d1 = xf[1] - mean, d2 = xf[2] - mean, d3 = xf[3] - mean;
    const float d4 = xf[4] - mean, d5 = xf[5] - mean, d6 = xf[6] - mean, d7 = xf[7] - mean;
    var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
              fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
  }
  var_sum = warp_sum(var_sum);
  if (lane == 0) s_red[1][warp] = var_sum;
  __syncthreads();

  float total_var = 0.0f;
#pragma unroll
  for (int wi = 0; wi < 8; ++wi) {
    if (wi < nwarps) total_var += s_red[1][wi];
  }
  const float inv = rsqrtf(total_var / static_cast<float>(H) + eps);

  if (tid < h8) {
    float wf[8], bf[8], out[8];
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(ln_w) + tid), wf);
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(ln_b) + tid), bf);
#pragma unroll
    for (int u = 0; u < 8; ++u) out[u] = fmaf((xf[u] - mean) * inv, wf[u], bf[u]);
    reinterpret_cast<uint4*>(y + row * H)[tid] = vit_pack_u4(out);
  }
}

// Fused final layer `x_new = bf16(x + bf16(proj_out + proj_bias))` + `vit.perceive.norm` RMSNorm -> `y`.
// Eliminates both the final residual launch AND the dead write-back to `x_buf_`.
__global__ void __launch_bounds__(256) vit_add_bias_residual_rmsnorm_k(
    const bf16* __restrict__ x, const bf16* __restrict__ proj_out, const bf16* __restrict__ proj_bias,
    const bf16* __restrict__ rms_w, bf16* __restrict__ y, int H, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const int h8 = H >> 3;
  __shared__ float s_red[8];

  float xf[8] = {};
  float sq_sum = 0.0f;
  if (tid < h8) {
    float x_old[8], pf[8], pb[8];
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(x + row * H) + tid), x_old);
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(proj_out + row * H) + tid), pf);
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(proj_bias) + tid), pb);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float pv = bf2f(f2bf(pf[u] + pb[u]));
      xf[u] = bf2f(f2bf(x_old[u] + pv));
    }
    sq_sum = fmaf(xf[0], xf[0], fmaf(xf[1], xf[1], fmaf(xf[2], xf[2], fmaf(xf[3], xf[3],
             fmaf(xf[4], xf[4], fmaf(xf[5], xf[5], fmaf(xf[6], xf[6], xf[7] * xf[7])))))));
  }
  sq_sum = warp_sum(sq_sum);
  if (lane == 0) s_red[warp] = sq_sum;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int wi = 0; wi < 8; ++wi) {
    if (wi < nwarps) total_sq += s_red[wi];
  }
  const float inv = rsqrtf(total_sq / static_cast<float>(H) + eps);

  if (tid < h8) {
    float wf[8], out[8];
    vit_unpack_u4(__ldg(reinterpret_cast<const uint4*>(rms_w) + tid), wf);
#pragma unroll
    for (int u = 0; u < 8; ++u) out[u] = xf[u] * inv * wf[u];
    reinterpret_cast<uint4*>(y + row * H)[tid] = vit_pack_u4(out);
  }
}

// Optional full 2D RoPE on Q and K stored in fused QKV [N, 3*H] (stride 3*H, Q at +0, K at +H).
// 1 block per patch computes FP64 pow+sincos ONCE and rotates all heads (16x fewer FP64 trig ops, bit-identical).
__global__ void __launch_bounds__(64) vit_rope_2d_qkv_k(bf16* __restrict__ qkv,
                                                        int gw, int heads, int hd, int H, float theta) {
  const int p = static_cast<int>(blockIdx.x);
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

  bf16* row_base = qkv + static_cast<size_t>(p) * (3 * H);
  for (int h = 0; h < heads; ++h) {
    bf16* qr = row_base + static_cast<size_t>(h) * hd;
    const float q0 = bf2f(qr[j]);
    const float q1 = bf2f(qr[j + half]);
    qr[j]        = f2bf(q0 * cs - q1 * sn);
    qr[j + half] = f2bf(q1 * cs + q0 * sn);

    bf16* kr = qr + H;
    const float k0 = bf2f(kr[j]);
    const float k1 = bf2f(kr[j + half]);
    kr[j]        = f2bf(k0 * cs - k1 * sn);
    kr[j + half] = f2bf(k1 * cs + k0 * sn);
  }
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

// Tensor Core BF16 FlashAttention for ViT (head_dim = 72, padded to 80 = 5*16 in SMEM).
//   - 4 warps (128 threads), BQ = 64 queries (16/warp), BK = 32 keys/values
//   - 2-buffer 1-sync cp.async.cg.shared.global pipeline (22 KiB SMEM -> 4 CTAs/SM on SM120!)
//   - ldmatrix.m8n8.x4 for Q@K^T & ldmatrix.m8n8.x{4,2}.trans for P@V (10 vs 108 instructions/tile!)
//   - Log2-space ex2.approx.ftz.f32 online softmax with conditional O rescale-skip.
constexpr int kVitTcBQ = 64;
constexpr int kVitTcBK = 32;
constexpr int kVitTcStride = 88;  // bank-conflict-free padding (176 B stride = 16 B aligned)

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
  const float scale_l2 = scale * kVitLog2E;

  __shared__ alignas(16) bf16 s_K[2][kVitTcBK][kVitTcStride];  // 11,264 B
  __shared__ alignas(16) bf16 s_V[2][kVitTcBK][kVitTcStride];  // 11,264 B

  // Pre-zero padding columns 72..79 of both buffers ONCE (eliminates 32 redundant zero stores per tile).
  if (tid < 2 * kVitTcBK) {
    const int b = tid >> 5;
    const int row = tid & 31;
    *reinterpret_cast<uint4*>(&s_K[b][row][kVitHD]) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_V[b][row][kVitHD]) = make_uint4(0u, 0u, 0u, 0u);
  }

  // Load Q[16, 80] directly into m16n8k16 A-fragments (zero-padded for d >= 72) via __ldg.
  uint32_t qa[5][4];
  const bf16* qr0 = (m0 < N) ? (qkv + static_cast<size_t>(m0) * qkv_stride + h_off) : nullptr;
  const bf16* qr1 = (m1 < N) ? (qkv + static_cast<size_t>(m1) * qkv_stride + h_off) : nullptr;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int c0 = k * 16 + 2 * q;
    const int c1 = c0 + 8;
    qa[k][0] = (qr0 && c0 < kVitHD) ? __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0)) : 0u;
    qa[k][1] = (qr1 && c0 < kVitHD) ? __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0)) : 0u;
    qa[k][2] = (qr0 && c1 < kVitHD) ? __ldg(reinterpret_cast<const uint32_t*>(qr0 + c1)) : 0u;
    qa[k][3] = (qr1 && c1 < kVitHD) ? __ldg(reinterpret_cast<const uint32_t*>(qr1 + c1)) : 0u;
  }

  float O[9][4] = {};  // 9 * 8 = 72 output dims!
  float mx0 = -1e30f, mx1 = -1e30f;
  float den0 = 0.0f, den1 = 0.0f;

  // Stage 32 rows x 9 uint4 chunks (72 BF16 = 144 B = 9 * 16 B) = 288 chunks via cp.async.
  auto stage = [&](int tile_idx, int buf) {
    const int k0 = tile_idx * kVitTcBK;
    const int bk = (N - k0 < kVitTcBK) ? (N - k0) : kVitTcBK;
    for (int idx = tid; idx < kVitTcBK * 9; idx += 128) {
      const int j = idx / 9;
      const int c8 = idx - j * 9;
      bf16* kd = &s_K[buf][j][c8 * 8];
      bf16* vd = &s_V[buf][j][c8 * 8];
      if (j < bk) {
        const size_t base = static_cast<size_t>(k0 + j) * qkv_stride + h_off + c8 * 8;
        vit_cp16(kd, qkv + base + H);
        vit_cp16(vd, qkv + base + 2 * H);
      } else {
        *reinterpret_cast<uint4*>(kd) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(vd) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const int n_tiles = (N + kVitTcBK - 1) / kVitTcBK;
  const int ld_k_row = (lane & 7) + 8 * (lane >> 4);
  const int ld_k_col = 8 * ((lane >> 3) & 1);
  const int ld_v_row = lane & 15;
  const int ld_v_col = 8 * (lane >> 4);

  if (n_tiles > 0) {
    stage(0, 0);
    vit_cp_commit();
  }
  for (int t = 0; t < n_tiles; ++t) {
    const int buf = t & 1;
    const int k0 = t * kVitTcBK;
    const int bk = (N - k0 < kVitTcBK) ? (N - k0) : kVitTcBK;

    vit_cp_wait0();
    __syncthreads();  // (1) buf ready (and pre-zero complete at t==0); (2) prior compute(buf^1) done
    if (t + 1 < n_tiles) {
      stage(t + 1, buf ^ 1);
      vit_cp_commit();
    }

    // 1) QK^T: [16, 80] @ [32, 80]^T -> S[4][4] via ldmatrix.m8n8.x4 (16 keys per step)
    float S[4][4] = {};
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int kr = np * 16 + ld_k_row;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        uint32_t b[4];
        vit_load4(b, &s_K[buf][kr][k * 16 + ld_k_col]);
        const uint32_t b0[2] = {b[0], b[1]};
        const uint32_t b1[2] = {b[2], b[3]};
        vit_mma_bf16_m16n8k16(S[np * 2 + 0], qa[k], b0);
        vit_mma_bf16_m16n8k16(S[np * 2 + 1], qa[k], b1);
      }
    }

    // 2) Mask OOB keys, scale to log2-space, and compute online softmax in registers
    float t_mx0 = -1e30f, t_mx1 = -1e30f;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int j0 = ns * 8 + 2 * q;
      const int j1 = j0 + 1;
      S[ns][0] = (j0 < bk) ? (S[ns][0] * scale_l2) : -INFINITY;
      S[ns][1] = (j1 < bk) ? (S[ns][1] * scale_l2) : -INFINITY;
      S[ns][2] = (j0 < bk) ? (S[ns][2] * scale_l2) : -INFINITY;
      S[ns][3] = (j1 < bk) ? (S[ns][3] * scale_l2) : -INFINITY;
      t_mx0 = fmaxf(t_mx0, fmaxf(S[ns][0], S[ns][1]));
      t_mx1 = fmaxf(t_mx1, fmaxf(S[ns][2], S[ns][3]));
    }
    t_mx0 = fmaxf(t_mx0, __shfl_xor_sync(0xffffffffu, t_mx0, 1));
    t_mx0 = fmaxf(t_mx0, __shfl_xor_sync(0xffffffffu, t_mx0, 2));
    t_mx1 = fmaxf(t_mx1, __shfl_xor_sync(0xffffffffu, t_mx1, 1));
    t_mx1 = fmaxf(t_mx1, __shfl_xor_sync(0xffffffffu, t_mx1, 2));

    const float m_new0 = fmaxf(mx0, t_mx0);
    const float m_new1 = fmaxf(mx1, t_mx1);
    const float a0 = (m_new0 > mx0) ? vit_exp2f(mx0 - m_new0) : 1.0f;
    const float a1 = (m_new1 > mx1) ? vit_exp2f(mx1 - m_new1) : 1.0f;

    float p[4][4];
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      p[ns][0] = vit_exp2f(S[ns][0] - m_new0);
      p[ns][1] = vit_exp2f(S[ns][1] - m_new0);
      p[ns][2] = vit_exp2f(S[ns][2] - m_new1);
      p[ns][3] = vit_exp2f(S[ns][3] - m_new1);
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

    if (a0 != 1.0f) {
#pragma unroll
      for (int nd = 0; nd < 9; ++nd) {
        O[nd][0] *= a0;
        O[nd][1] *= a0;
      }
    }
    if (a1 != 1.0f) {
#pragma unroll
      for (int nd = 0; nd < 9; ++nd) {
        O[nd][2] *= a1;
        O[nd][3] *= a1;
      }
    }

    // 3) PV: [16, 32] @ [32, 72] -> O[9][4] via ldmatrix.m8n8.x{4,2}.trans (hardware SMEM transpose!)
    const uint32_t P0[4] = {
        vit_pack_bf16x2(p[0][0], p[0][1]), vit_pack_bf16x2(p[0][2], p[0][3]),
        vit_pack_bf16x2(p[1][0], p[1][1]), vit_pack_bf16x2(p[1][2], p[1][3]),
    };
    const uint32_t P1[4] = {
        vit_pack_bf16x2(p[2][0], p[2][1]), vit_pack_bf16x2(p[2][2], p[2][3]),
        vit_pack_bf16x2(p[3][0], p[3][1]), vit_pack_bf16x2(p[3][2], p[3][3]),
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t b[4];
      vit_load4_trans(b, &s_V[buf][ld_v_row][i * 16 + ld_v_col]);
      const uint32_t b00[2] = {b[0], b[1]};
      const uint32_t b01[2] = {b[2], b[3]};
      vit_mma_bf16_m16n8k16(O[2 * i + 0], P0, b00);
      vit_mma_bf16_m16n8k16(O[2 * i + 1], P0, b01);

      vit_load4_trans(b, &s_V[buf][16 + ld_v_row][i * 16 + ld_v_col]);
      const uint32_t b10[2] = {b[0], b[1]};
      const uint32_t b11[2] = {b[2], b[3]};
      vit_mma_bf16_m16n8k16(O[2 * i + 0], P1, b10);
      vit_mma_bf16_m16n8k16(O[2 * i + 1], P1, b11);
    }
    {
      uint32_t b0[2], b1[2];
      vit_load2_trans(b0, &s_V[buf][ld_v_row][64]);
      vit_mma_bf16_m16n8k16(O[8], P0, b0);
      vit_load2_trans(b1, &s_V[buf][16 + ld_v_row][64]);
      vit_mma_bf16_m16n8k16(O[8], P1, b1);
    }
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

// Vectorized 128-bit fused bias + exact (erf) GELU in-place (1 block per row, zero 64-bit modulo).
__global__ void __launch_bounds__(256) vit_bias_gelu_inplace_u4_k(bf16* __restrict__ x, const bf16* __restrict__ bias, int D8) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  const size_t row = static_cast<size_t>(blockIdx.x);
  uint4* xr8 = reinterpret_cast<uint4*>(x) + row * D8;
  const uint4* b8 = reinterpret_cast<const uint4*>(bias);
  for (int i = threadIdx.x; i < D8; i += 256) {
    float xf[8], bf[8], out[8];
    vit_unpack_u4(xr8[i], xf);
    vit_unpack_u4(__ldg(b8 + i), bf);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const float v = bf2f(f2bf(xf[u] + bf[u]));
      out[u] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
    xr8[i] = vit_pack_u4(out);
  }
}

// Vectorized 128-bit gather of 2x2 spatial patches from [gh, gw, H] into [mh * mw, 4 * H] in row-major (dr, dc) order.
__global__ void __launch_bounds__(256) vit_gather_2x2_k(const bf16* __restrict__ src, bf16* __restrict__ dst,
                                                        int gw, int mw, int H) {
  const int cell = static_cast<int>(blockIdx.x);
  const int mr = cell / mw;
  const int mc = cell % mw;
  const int h8 = H >> 3;
  uint4* out_row = reinterpret_cast<uint4*>(dst + static_cast<size_t>(cell) * (4 * H));

#pragma unroll
  for (int dr = 0; dr < 2; ++dr) {
#pragma unroll
    for (int dc = 0; dc < 2; ++dc) {
      const uint4* in_row = reinterpret_cast<const uint4*>(
          src + (static_cast<size_t>(2 * mr + dr) * gw + (2 * mc + dc)) * H);
      uint4* dst_slot = out_row + static_cast<size_t>(dr * 2 + dc) * h8;
      for (int d = threadIdx.x; d < h8; d += blockDim.x) dst_slot[d] = __ldg(in_row + d);
    }
  }
}

// Vectorized 128-bit proj.2 bias add and image_newline interleaving at column `mw` -> [mh * (mw + 1), out_H].
__global__ void __launch_bounds__(256) vit_interleave_newline_k(const bf16* __restrict__ merged_out,
                                                                const bf16* __restrict__ c2_bias,
                                                                const bf16* __restrict__ img_newline,
                                                                bf16* __restrict__ out_dev,
                                                                int mw, int out_H) {
  const int out_row = static_cast<int>(blockIdx.x);
  const int row_stride = mw + 1;
  const int mr = out_row / row_stride;
  const int col = out_row % row_stride;
  const int d8 = out_H >> 3;
  uint4* dst8 = reinterpret_cast<uint4*>(out_dev + static_cast<size_t>(out_row) * out_H);

  if (col < mw) {
    const uint4* src8 = reinterpret_cast<const uint4*>(
        merged_out + (static_cast<size_t>(mr) * mw + col) * out_H);
    const uint4* b8 = reinterpret_cast<const uint4*>(c2_bias);
    for (int d = threadIdx.x; d < d8; d += 256) {
      float sf[8], bf[8], out[8];
      vit_unpack_u4(__ldg(src8 + d), sf);
      vit_unpack_u4(__ldg(b8 + d), bf);
#pragma unroll
      for (int u = 0; u < 8; ++u) out[u] = sf[u] + bf[u];
      dst8[d] = vit_pack_u4(out);
    }
  } else {
    const uint4* nl8 = reinterpret_cast<const uint4*>(img_newline);
    for (int d = threadIdx.x; d < d8; d += 256) {
      dst8[d] = __ldg(nl8 + d);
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

  HIVE_CHECK(hd_ == kVitHD && c.vit_patch == 16 && c.vit_merge == 2 && (H_ % 8 == 0) && H_ <= 2048 &&
                 (inter_ % 8 == 0) && (out_H_ % 8 == 0),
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

  const int ln_threads = (((H_ >> 3) + 31) / 32) * 32;  // 160 threads (5 warps) for H = 1152

  // 1. Patch linear projection + bias + bilinear interpolated position embeddings
  blas.gemm_bf16(patches_dev, patch_w_.as<bf16>(), X, N, H_, kPatchDim);
  vit_add_patch_bias_and_pos_k<<<N, ln_threads, 0, st>>>(X, patch_b_.as<bf16>(), pos_emb_.as<float>(), gh, gw, pos_edge_, H_);
  CUDA_CHECK(cudaGetLastError());

  // 2. 27 ViT layers with fused residual + LayerNorm across every sub-block and final RMSNorm boundary
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd_));
  static const bool vit_tc = !(getenv("HIVE_HY4_VIT_TC") && strcmp(getenv("HIVE_HY4_VIT_TC"), "0") == 0);
  const int attn_gx_tc = (N + kVitTcBQ - 1) / kVitTcBQ;
  const int attn_gx_ref = (N + kVitBQ - 1) / kVitBQ;
  const int n_layers = static_cast<int>(layers_.size());

  if (n_layers > 0) {
    vit_layernorm_k<<<N, ln_threads, 0, st>>>(X, layers_[0].ln1_w.as<bf16>(), layers_[0].ln1_b.as<bf16>(), LN, H_, eps_);
    CUDA_CHECK(cudaGetLastError());
  } else {
    hy4_rmsnorm(X, perc_norm_.as<bf16>(), LN, N, H_, eps_, st);
  }

  for (int li = 0; li < n_layers; ++li) {
    const Hy4VitBlockWeights& L = layers_[li];

    // Fused QKV projection + bias
    blas.gemm_bf16(LN, L.qkv_w.as<bf16>(), QKV, N, 3 * H_, H_);
    hy4_add_bias_inplace(QKV, L.qkv_b.as<bf16>(), N, 3 * H_, st);

    // Optional 2D RoPE (1 block/patch, 16x fewer FP64 trig ops)
    if (rope_theta_ > 0.0f) {
      vit_rope_2d_qkv_k<<<N, 64, 0, st>>>(QKV, gw, heads_, hd_, H_, rope_theta_);
      CUDA_CHECK(cudaGetLastError());
    }

    // Bidirectional multi-head self-attention (2-buffer cp.async + ldmatrix TC default; HIVE_HY4_VIT_TC=0 for scalar ref)
    if (vit_tc) {
      vit_flash_attn_tc_k<<<dim3(attn_gx_tc, heads_), 128, 0, st>>>(QKV, ATT, N, H_, attn_scale);
    } else {
      vit_flash_attn_k<<<dim3(attn_gx_ref, heads_), 256, 0, st>>>(QKV, ATT, N, H_, attn_scale);
    }
    CUDA_CHECK(cudaGetLastError());

    // Output projection + fused (bias + residual + post-attention LayerNorm)
    blas.gemm_bf16(ATT, L.o_w.as<bf16>(), O, N, H_, H_);
    vit_add_bias_residual_layernorm_k<<<N, ln_threads, 0, st>>>(
        X, O, L.o_b.as<bf16>(), L.ln2_w.as<bf16>(), L.ln2_b.as<bf16>(), LN, H_, eps_);
    CUDA_CHECK(cudaGetLastError());

    // MLP (exact GELU) + fused (bias + residual + next layer input LayerNorm OR final perceive RMSNorm)
    blas.gemm_bf16(LN, L.fc1_w.as<bf16>(), MLP, N, inter_, H_);
    vit_bias_gelu_inplace_u4_k<<<N, 256, 0, st>>>(MLP, L.fc1_b.as<bf16>(), inter_ >> 3);
    CUDA_CHECK(cudaGetLastError());
    blas.gemm_bf16(MLP, L.fc2_w.as<bf16>(), O, N, H_, inter_);
    if (li + 1 < n_layers) {
      vit_add_bias_residual_layernorm_k<<<N, ln_threads, 0, st>>>(
          X, O, L.fc2_b.as<bf16>(), layers_[li + 1].ln1_w.as<bf16>(), layers_[li + 1].ln1_b.as<bf16>(), LN, H_, eps_);
    } else {
      vit_add_bias_residual_rmsnorm_k<<<N, ln_threads, 0, st>>>(
          X, O, L.fc2_b.as<bf16>(), perc_norm_.as<bf16>(), LN, H_, eps_);
    }
    CUDA_CHECK(cudaGetLastError());
  }

  // 3. vit.perceive: 2x2 spatial gather (LN already RMSNorm'd) -> Conv2d(k=2,s=2) -> GELU -> Conv2d(k=1) -> image_newline
  const int mh = gh / 2;
  const int mw = gw / 2;
  const int M_merged = mh * mw;
  const int C0 = 4 * H_;

  vit_gather_2x2_k<<<M_merged, ln_threads, 0, st>>>(LN, merged_in_.as<bf16>(), gw, mw, H_);
  CUDA_CHECK(cudaGetLastError());

  blas.gemm_bf16(merged_in_.as<bf16>(), perc_c0_w_.as<bf16>(), merged_mid_.as<bf16>(), M_merged, C0, C0);
  vit_bias_gelu_inplace_u4_k<<<M_merged, 256, 0, st>>>(merged_mid_.as<bf16>(), perc_c0_b_.as<bf16>(), C0 >> 3);
  CUDA_CHECK(cudaGetLastError());

  blas.gemm_bf16(merged_mid_.as<bf16>(), perc_c2_w_.as<bf16>(), merged_out_.as<bf16>(), M_merged, out_H_, C0);
  const int total_out_rows = mh * (mw + 1);
  vit_interleave_newline_k<<<total_out_rows, 256, 0, st>>>(
      merged_out_.as<bf16>(), perc_c2_b_.as<bf16>(), img_newline_.as<bf16>(), out_dev, mw, out_H_);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
