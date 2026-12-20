// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Pixtral 30-layer Vision Encoder for Mistral Large 5.
#include "hive/ml5/ml5_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "hive/ckpt_quant.h"
#include "hive/cublas_ops.h"
#include "hive/kernels.h"
#include "hive/ml5/ml5_kernels.h"

namespace hive::ml5 {

namespace {

// 2D RoPE on Pixtral Q/K [N, H, hd] (hd=128):
//   freqs = 1 / theta^(2k/hd) for k=0..63; even k -> height (32 freqs), odd k -> width (32 freqs).
//   Complex adjacent pairs (2*i, 2*i+1) rotated by freqs_h[i] for i<32 and freqs_w[i-32] for i>=32.
__global__ void pixtral_rope2d_k(bf16* __restrict__ q, bf16* __restrict__ k,
                                 int N, int gh, int gw, int n_heads, int hd, float theta) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int pair = threadIdx.x;  // 0..hd/2 - 1 (0..63)
  if (p >= N || pair >= hd / 2) return;
  const int y = p / gw;
  const int x = p % gw;
  const int half = hd / 4;  // 32
  const bool is_h = (pair < half);
  const int k_idx = is_h ? (2 * pair) : (2 * (pair - half) + 1);
  const float freq = 1.0f / powf(theta, (float)(2 * k_idx) / (float)hd);
  const float ang = (is_h ? (float)y : (float)x) * freq;
  const float cs = cosf(ang);
  const float sn = sinf(ang);

  const int64_t base = ((int64_t)p * n_heads + h) * hd + 2 * pair;
  const float q0 = bf2f(q[base]), q1 = bf2f(q[base + 1]);
  q[base] = f2bf(q0 * cs - q1 * sn);
  q[base + 1] = f2bf(q0 * sn + q1 * cs);

  const float k0 = bf2f(k[base]), k1 = bf2f(k[base + 1]);
  k[base] = f2bf(k0 * cs - k1 * sn);
  k[base + 1] = f2bf(k0 * sn + k1 * cs);
}

inline bool ml5_vision_fa_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_VISION_FA");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

__device__ __forceinline__ uint32_t pvit_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void pvit_cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(pvit_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void pvit_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void pvit_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}
__device__ __forceinline__ void pvit_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(pvit_smem_u32(p)));
}
__device__ __forceinline__ void pvit_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(pvit_smem_u32(p)));
}
__device__ __forceinline__ void pvit_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(pvit_smem_u32(p)));
}
__device__ __forceinline__ void pvit_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pvit_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// SM120 BF16 Tensor Core Bidirectional FlashAttention for Pixtral ViT (HD=128, M=64, KT=32, 4 warps, 34.8 KB smem).
// Zero HBM score materialization; overlaps V[t] cp.async with Q @ K[t]^T and K[t+1] cp.async with P @ V[t].
__global__ void __launch_bounds__(128, 2)
pixtral_flash_attn_tc_k(const bf16* __restrict__ q, const bf16* __restrict__ k,
                        const bf16* __restrict__ v, int N, int n_heads,
                        float scale_log2e, bf16* __restrict__ out) {
  constexpr int HD = 128;
  constexpr int M = 64;
  constexpr int KT = 32;
  constexpr int NT = 128;
  constexpr int NQ = KT / 8;    // 4 (4 x 8-key tiles)
  constexpr int NO = HD / 8;    // 16 (8 pairs of ldmatrix.x4.trans)
  constexpr int QS = HD + 8;    // 136 bf16 = 272 B (16B aligned, low bank conflict)
  constexpr int KS = HD + 8;
  constexpr int kVec = HD / 8;  // 16 x 16B

  __shared__ __align__(128) bf16 sQ[M * QS];
  __shared__ __align__(128) bf16 sK[KT * KS];
  __shared__ __align__(128) bf16 sV[KT * KS];

  const int r0 = blockIdx.x * M;
  const int h = blockIdx.y;
  if (r0 >= N) return;

  const size_t stride = (size_t)n_heads * HD;
  const bf16* Q_base = q + (size_t)h * HD;
  const bf16* K_base = k + (size_t)h * HD;
  const bf16* V_base = v + (size_t)h * HD;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = warp * 16 + gq;
  const int rowB = rowA + 8;

  for (int x = tid; x < M * kVec; x += NT) {
    const int rr = x / kVec;
    const int cv = x % kVec;
    const int row = r0 + rr;
    bf16* dst = sQ + rr * QS + cv * 8;
    if (row < N) {
      pvit_cp_async16(dst, Q_base + (size_t)row * stride + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  pvit_cp_async_commit();

  const int n_kt = (N + KT - 1) / KT;
  auto load_kv = [&](int t, bool is_v) {
    const int j0 = t * KT;
    const bf16* src_base = is_v ? V_base : K_base;
    bf16* dst_base = is_v ? sV : sK;
    for (int x = tid; x < KT * kVec; x += NT) {
      const int kk = x / kVec;
      const int cv = x % kVec;
      const int j = j0 + kk;
      bf16* dst = dst_base + kk * KS + cv * 8;
      if (j < N) {
        pvit_cp_async16(dst, src_base + (size_t)j * stride + cv * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    pvit_cp_async_commit();
  };

  if (n_kt > 0) load_kv(0, false);

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
  #pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * 16 + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  for (int t = 0; t < n_kt; ++t) {
    const int j0 = t * KT;
    pvit_cp_async_wait<0>();
    __syncthreads();
    load_kv(t, true);

    float s[NQ][4];
    #pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

    #pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      pvit_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
      #pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        pvit_ldmatrix_x2(kb, sK + (nt * 8 + k_ld_row) * KS + d0 + k_ld_col);
        pvit_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 + KT <= N);
    float xA = -INFINITY, xB = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < NQ; ++nt) {
      if (full_vis) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      } else {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const float val = (j < N) ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    const float nA = fmaxf(mA, xA);
    const float nB = fmaxf(mB, xB);
    const float scA = (mA == -INFINITY) ? 0.f : exp2f(mA - nA);
    const float scB = (mB == -INFINITY) ? 0.f : exp2f(mB - nB);
    mA = nA;
    mB = nB;

    if (t > 0) {
      lA *= scA;
      lB *= scB;
      #pragma unroll
      for (int no = 0; no < NO; ++no) {
        acc[no][0] *= scA; acc[no][1] *= scA;
        acc[no][2] *= scB; acc[no][3] *= scB;
      }
    }

    uint32_t pa[NQ / 2][4];
    float sA = 0.f, sB = 0.f;
    #pragma unroll
    for (int ng = 0; ng < NQ / 2; ++ng) {
      const int n0 = ng * 2;
      const int n1 = n0 + 1;
      const float p00 = (s[n0][0] == -INFINITY) ? 0.f : exp2f(s[n0][0] - mA);
      const float p01 = (s[n0][1] == -INFINITY) ? 0.f : exp2f(s[n0][1] - mA);
      const float p02 = (s[n0][2] == -INFINITY) ? 0.f : exp2f(s[n0][2] - mB);
      const float p03 = (s[n0][3] == -INFINITY) ? 0.f : exp2f(s[n0][3] - mB);
      const float p10 = (s[n1][0] == -INFINITY) ? 0.f : exp2f(s[n1][0] - mA);
      const float p11 = (s[n1][1] == -INFINITY) ? 0.f : exp2f(s[n1][1] - mA);
      const float p12 = (s[n1][2] == -INFINITY) ? 0.f : exp2f(s[n1][2] - mB);
      const float p13 = (s[n1][3] == -INFINITY) ? 0.f : exp2f(s[n1][3] - mB);
      sA += (p00 + p01) + (p10 + p11);
      sB += (p02 + p03) + (p12 + p13);
      pa[ng][0] = pvit_pack_bf16x2(p00, p01);
      pa[ng][1] = pvit_pack_bf16x2(p02, p03);
      pa[ng][2] = pvit_pack_bf16x2(p10, p11);
      pa[ng][3] = pvit_pack_bf16x2(p12, p13);
    }
    sA += __shfl_xor_sync(0xffffffffu, sA, 1);
    sA += __shfl_xor_sync(0xffffffffu, sA, 2);
    sB += __shfl_xor_sync(0xffffffffu, sB, 1);
    sB += __shfl_xor_sync(0xffffffffu, sB, 2);
    lA += sA;
    lB += sB;

    // Wait for V[t], then overlap K[t+1] prefetch with P @ V[t].
    pvit_cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < n_kt) load_kv(t + 1, false);

    #pragma unroll
    for (int ng = 0; ng < NQ / 2; ++ng) {
      const int k_row0 = ng * 16;
      #pragma unroll
      for (int no = 0; no < NO; no += 2) {
        uint32_t vb[4];
        pvit_ldmatrix_x4_trans(vb, sV + (k_row0 + v_ld_row) * KS + no * 8 + v_ld_col);
        pvit_mma_bf16(acc[no], pa[ng][0], pa[ng][1], pa[ng][2], pa[ng][3], vb[0], vb[1]);
        pvit_mma_bf16(acc[no + 1], pa[ng][0], pa[ng][1], pa[ng][2], pa[ng][3], vb[2], vb[3]);
      }
    }
  }

  const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
  const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
  const int gRowA = r0 + rowA;
  const int gRowB = r0 + rowB;
  bf16* O_base = out + (size_t)h * HD;
  #pragma unroll
  for (int no = 0; no < NO; ++no) {
    const int d0 = no * 8 + 2 * c;
    if (gRowA < N) {
      *reinterpret_cast<uint32_t*>(O_base + (size_t)gRowA * stride + d0) =
          pvit_pack_bf16x2(acc[no][0] * invA, acc[no][1] * invA);
    }
    if (gRowB < N) {
      *reinterpret_cast<uint32_t*>(O_base + (size_t)gRowB * stride + d0) =
          pvit_pack_bf16x2(acc[no][2] * invB, acc[no][3] * invB);
    }
  }
}

// Tiled Shared-Memory FlashAttention for Pixtral ViT (hd == 128):
//   Block = 256 threads = 8 warps (BR = 8 queries per CTA, 1 query per warp, 4 dims per lane).
//   Co-loads BC = 32 keys & values into 16 KiB SMEM via coalesced uint2 loads (8x global KV reuse).
__global__ void __launch_bounds__(256)
pixtral_flash_attn_k(const bf16* __restrict__ q, const bf16* __restrict__ k,
                     const bf16* __restrict__ v, int N, int n_heads,
                     float scale, bf16* __restrict__ out) {
  constexpr int HD = 128;
  constexpr int BR = 8;
  constexpr int BC = 32;

  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int p = blockIdx.x * BR + warp;
  const int64_t row_stride = (int64_t)n_heads * HD;
  const int64_t h_off = (int64_t)h * HD;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (p < N) {
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + (int64_t)p * row_stride + h_off + lane * 4));
    q0 = __uint_as_float(qv.x << 16) * scale;
    q1 = __uint_as_float(qv.x & 0xFFFF0000u) * scale;
    q2 = __uint_as_float(qv.y << 16) * scale;
    q3 = __uint_as_float(qv.y & 0xFFFF0000u) * scale;
  }

  __shared__ uint2 sK[BC][32];  // 32 * 32 * 8B = 8 KiB (32 rows x 128 bf16)
  __shared__ uint2 sV[BC][32];  // 8 KiB

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int j0 = 0; j0 < N; j0 += BC) {
    // 8 warps collaboratively load 32 rows (4 rows per warp, 1 uint2 per lane = 128 bf16 per row)
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = step * 8 + warp;
      const int j = j0 + r;
      if (j < N) {
        const int64_t base = (int64_t)j * row_stride + h_off + lane * 4;
        sK[r][lane] = __ldg(reinterpret_cast<const uint2*>(k + base));
        sV[r][lane] = __ldg(reinterpret_cast<const uint2*>(v + base));
      } else {
        sK[r][lane] = make_uint2(0u, 0u);
        sV[r][lane] = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    if (p < N) {
      const int j_lim = min(BC, N - j0);
      for (int r = 0; r < j_lim; ++r) {
        const uint2 kv = sK[r][lane];
        const float k0 = __uint_as_float(kv.x << 16);
        const float k1 = __uint_as_float(kv.x & 0xFFFF0000u);
        const float k2 = __uint_as_float(kv.y << 16);
        const float k3 = __uint_as_float(kv.y & 0xFFFF0000u);
        float s = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);

        const float new_max = fmaxf(m_max, s);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        const float w = expf(s - new_max);
        l_sum = fmaf(l_sum, alpha, w);

        const uint2 vv = sV[r][lane];
        o0 = fmaf(o0, alpha, w * __uint_as_float(vv.x << 16));
        o1 = fmaf(o1, alpha, w * __uint_as_float(vv.x & 0xFFFF0000u));
        o2 = fmaf(o2, alpha, w * __uint_as_float(vv.y << 16));
        o3 = fmaf(o3, alpha, w * __uint_as_float(vv.y & 0xFFFF0000u));
        m_max = new_max;
      }
    }
    __syncthreads();
  }

  if (p < N) {
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16* op = out + (int64_t)p * row_stride + h_off + lane * 4;
    op[0] = f2bf(o0 * inv);
    op[1] = f2bf(o1 * inv);
    op[2] = f2bf(o2 * inv);
    op[3] = f2bf(o3 * inv);
  }
}

// General fallback for non-128 head_dim.
__global__ void pixtral_attn_k(const bf16* __restrict__ q, const bf16* __restrict__ k,
                               const bf16* __restrict__ v, int N, int n_heads, int hd,
                               float scale, bf16* __restrict__ out) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  const int warp = d >> 5;
  const int lane = d & 31;

  const float qv = bf2f(q[((int64_t)p * n_heads + h) * hd + d]) * scale;
  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc = 0.0f;
  __shared__ float wdot[4];

  for (int j = 0; j < N; ++j) {
    const int64_t kbase = ((int64_t)j * n_heads + h) * hd + d;
    float dot = qv * bf2f(k[kbase]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) wdot[warp] = dot;
    __syncthreads();
    const float s = wdot[0] + wdot[1] + wdot[2] + wdot[3];
    const float new_max = fmaxf(m_max, s);
    const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
    const float w = expf(s - new_max);
    l_sum = fmaf(l_sum, alpha, w);
    acc = fmaf(acc, alpha, w * bf2f(v[kbase]));
    m_max = new_max;
    __syncthreads();
  }
  const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  out[((int64_t)p * n_heads + h) * hd + d] = f2bf(acc * inv);
}

__global__ void swiglu_k(const bf16* __restrict__ g, const bf16* __restrict__ u,
                         bf16* __restrict__ out, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gv = bf2f(g[i]);
  const float sg = gv / (1.0f + expf(-gv));
  out[i] = f2bf(sg * bf2f(u[i]));
}

// Pixtral PatchMerger permute (matches F.unfold channel-first order):
//   Input x: [gh * gw, H], Output y: [(gh/2) * (gw/2), H * 4]
//   y[by * (gw/2) + bx, c * 4 + dy * 2 + dx] = x[(by * 2 + dy) * gw + (bx * 2 + dx), c]
__global__ void pixtral_patch_merge_permute_k(const bf16* __restrict__ x, int gh, int gw, int H,
                                              bf16* __restrict__ out) {
  const int mh = gh / 2;
  const int mw = gw / 2;
  const int64_t total = (int64_t)mh * mw * H * 4;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int out_w = H * 4;
  const int p = (int)(idx / out_w);
  const int col = (int)(idx % out_w);
  const int by = p / mw;
  const int bx = p % mw;
  const int c = col >> 2;
  const int sub = col & 3;
  const int dy = sub >> 1;
  const int dx = sub & 1;
  const int src_p = (by * 2 + dy) * gw + (bx * 2 + dx);
  out[idx] = x[(int64_t)src_p * H + c];
}

__global__ void gelu_k(bf16* __restrict__ x, int64_t n, bool tanh_approx) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = bf2f(x[i]);
  float r;
  if (tanh_approx) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    r = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
  } else {
    r = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  }
  x[i] = f2bf(r);
}

}  // namespace

void* Ml5Vision::alloc_dev(size_t bytes) {
  const size_t aligned = (bytes + 255u) & ~size_t(255u);
  constexpr size_t kSlab = 256ull << 20;
  if (slabs_.empty() || slab_pos_ + aligned > slabs_.back().n) {
    DevBuf slab;
    slab.alloc(std::max(kSlab, aligned));
    slabs_.push_back(std::move(slab));
    slab_pos_ = 0;
  }
  uint8_t* p = static_cast<uint8_t*>(slabs_.back().p) + slab_pos_;
  slab_pos_ += aligned;
  return p;
}

bf16* Ml5Vision::upload_bf16(const std::string& name) {
  const TensorInfo& t = model_.ckpt().get(name);
  const size_t n = (size_t)t.numel();
  std::vector<bf16> host(n);
  if (t.dtype == "BF16") {
    std::memcpy(host.data(), t.data, n * 2);
  } else if (t.dtype == "F32") {
    const float* src = reinterpret_cast<const float*>(t.data);
    uint16_t* dst = reinterpret_cast<uint16_t*>(host.data());
    for (size_t i = 0; i < n; ++i) dst[i] = ckq::f32_bf16(src[i]);
  } else {
    throw std::runtime_error("Unsupported vision tensor dtype: " + t.dtype);
  }
  bf16* d = static_cast<bf16*>(alloc_dev(n * 2));
  CUDA_CHECK(cudaMemcpy(d, host.data(), n * 2, cudaMemcpyHostToDevice));
  return d;
}

Ml5Vision::Ml5Vision(Ml5Model& model) : model_(model) {
  const auto& c = model.cfg();
  H_ = c.vis_hidden_size;
  I_ = c.vis_intermediate_size;
  n_layers_ = c.vis_num_layers;
  n_heads_ = c.vis_num_heads;
  hd_ = H_ / n_heads_;
  merge_ = c.vis_spatial_merge_size;
  text_dim_ = c.dim;
  eps_ = c.norm_eps;
  rope_theta_ = c.vis_rope_theta;
  gelu_tanh_ = c.vis_gelu_tanh;

  auto& ck = model_.ckpt();
  const std::string vp = ck.has("vision_encoder.patch_conv.weight") ? "" : "mm_embeddings.";
  patch_conv_w_ = upload_bf16(vp + "vision_encoder.patch_conv.weight");
  ln_pre_w_ = upload_bf16(vp + "vision_encoder.ln_pre.weight");

  layers_.resize(n_layers_);
  for (int i = 0; i < n_layers_; ++i) {
    const std::string lp = vp + "vision_encoder.transformer.layers." + std::to_string(i);
    layers_[i].attn_norm = upload_bf16(lp + ".attention_norm.weight");
    layers_[i].wq = upload_bf16(lp + ".attention.wq.weight");
    layers_[i].wk = upload_bf16(lp + ".attention.wk.weight");
    layers_[i].wv = upload_bf16(lp + ".attention.wv.weight");
    layers_[i].wo = upload_bf16(lp + ".attention.wo.weight");
    layers_[i].ffn_norm = upload_bf16(lp + ".ffn_norm.weight");
    layers_[i].w1 = upload_bf16(lp + ".feed_forward.w1.weight");
    layers_[i].w2 = upload_bf16(lp + ".feed_forward.w2.weight");
    layers_[i].w3 = upload_bf16(lp + ".feed_forward.w3.weight");
  }
  if (ck.has(vp + "pre_mm_projector_norm.weight")) {
    pre_proj_norm_w_ = upload_bf16(vp + "pre_mm_projector_norm.weight");
  }
  merge_w_ = upload_bf16(vp + "patch_merger.merging_layer.weight");
  const std::string ap = ck.has(vp + "vision_language_adapter.w_in.weight")
                             ? (vp + "vision_language_adapter.")
                             : (vp + "vision_language_projection.");
  adapter_in_w_ = upload_bf16(ck.has(ap + "w_in.weight") ? (ap + "w_in.weight") : (ap + "0.weight"));
  adapter_out_w_ = upload_bf16(ck.has(ap + "w_out.weight") ? (ap + "w_out.weight") : (ap + "2.weight"));
  fprintf(stderr, "[ml5] loaded Pixtral vision encoder (%d layers, H=%d -> dim=%d)\n", n_layers_, H_, text_dim_);
}

Ml5Vision::~Ml5Vision() = default;

void Ml5Vision::encode(const bf16* patches_dev, int gh, int gw, bf16* out_dev, cudaStream_t st,
                       const std::function<bool()>& kv_reclaim) {
  const int N = gh * gw;
  const int M_merged = (gh / merge_) * (gw / merge_);
  HIVE_CHECK(gh % merge_ == 0 && gw % merge_ == 0 && N > 0, "Pixtral grid must be divisible by spatial_merge_size");

  // Scratch allocation: x[N,H], norm[N,H], q[N,H], k[N,H], v[N,H], attn[N,H], f1[N,I], f3[N,I], merged[M_merged, H*4], m_proj[M_merged, H], ad[M_merged, text_dim]
  auto up = [](size_t n) { return (n + 127u) & ~size_t(127u); };
  const size_t s_nh = up((size_t)N * H_);
  const size_t s_ni = up((size_t)N * I_);
  const size_t s_m4 = up((size_t)M_merged * H_ * 4);
  const size_t s_mh = up((size_t)M_merged * H_);
  const size_t s_md = up((size_t)M_merged * text_dim_);
  const size_t total_elems = s_nh * 6 + s_ni * 2 + s_m4 + s_mh + s_md;
  const size_t need_bytes = total_elems * sizeof(bf16);
  if (scratch_.n < need_bytes) {
    scratch_.free();
    while (true) {
      try {
        scratch_.alloc(need_bytes);
        break;
      } catch (const DeviceOutOfMemory&) {
        if (kv_reclaim && kv_reclaim()) continue;
        throw;
      }
    }
  }

  bf16* p = static_cast<bf16*>(scratch_.p);
  bf16* x = p; p += s_nh;
  bf16* xn = p; p += s_nh;
  bf16* q = p; p += s_nh;
  bf16* k = p; p += s_nh;
  bf16* v = p; p += s_nh;
  bf16* ao = p; p += s_nh;
  bf16* f1 = p; p += s_ni;
  bf16* f3 = p; p += s_ni;
  bf16* m_in = p; p += s_m4;
  bf16* m_out = p; p += s_mh;
  bf16* ad_mid = p;

  static thread_local Blas blas(st);
  blas.set_stream(st);
  // 1. patch_conv: [N, 588] x [H, 588]^T -> [N, H], then ln_pre RMSNorm(1e-5)
  blas.gemm_bf16(patches_dev, patch_conv_w_, xn, N, H_, kPatchDim);
  k::rmsnorm(xn, ln_pre_w_, 1e-5f, N, H_, x, st);

  // 2. 30 Transformer layers (RMSNorm + 2D RoPE full attention + SwiGLU FFN)
  const float attn_scale = 1.0f / sqrtf((float)hd_);
  for (int i = 0; i < n_layers_; ++i) {
    const auto& L = layers_[i];
    k::rmsnorm(x, L.attn_norm, 1e-5f, N, H_, xn, st);
    blas.gemm_bf16(xn, L.wq, q, N, H_, H_);
    blas.gemm_bf16(xn, L.wk, k, N, H_, H_);
    blas.gemm_bf16(xn, L.wv, v, N, H_, H_);
    pixtral_rope2d_k<<<dim3(N, n_heads_), hd_ / 2, 0, st>>>(q, k, N, gh, gw, n_heads_, hd_, rope_theta_);
    if (hd_ == 128) {
      if (ml5_vision_fa_enabled()) {
        constexpr float kLog2E = 1.4426950408889634f;
        pixtral_flash_attn_tc_k<<<dim3((N + 63) / 64, n_heads_), 128, 0, st>>>(
            q, k, v, N, n_heads_, attn_scale * kLog2E, ao);
      } else {
        pixtral_flash_attn_k<<<dim3((N + 7) / 8, n_heads_), 256, 0, st>>>(q, k, v, N, n_heads_, attn_scale, ao);
      }
    } else {
      pixtral_attn_k<<<dim3(N, n_heads_), hd_, 0, st>>>(q, k, v, N, n_heads_, hd_, attn_scale, ao);
    }
    blas.gemm_bf16(ao, L.wo, xn, N, H_, H_);
    ml5_add_bf16(x, xn, x, (int64_t)N * H_, st);

    k::rmsnorm(x, L.ffn_norm, 1e-5f, N, H_, xn, st);
    blas.gemm_bf16(xn, L.w1, f1, N, I_, H_);
    blas.gemm_bf16(xn, L.w3, f3, N, I_, H_);
    const int64_t ni = (int64_t)N * I_;
    swiglu_k<<<(int)((ni + 255) / 256), 256, 0, st>>>(f1, f3, f1, ni);
    blas.gemm_bf16(f1, L.w2, xn, N, H_, I_);
    ml5_add_bf16(x, xn, x, (int64_t)N * H_, st);
  }

  // 3. pre_mm_projector_norm -> PatchMerger -> VisionLanguageAdapter
  bf16* feats = x;
  if (pre_proj_norm_w_) {
    k::rmsnorm(x, pre_proj_norm_w_, eps_, N, H_, xn, st);
    feats = xn;
  }
  const int64_t m4_n = (int64_t)M_merged * H_ * 4;
  pixtral_patch_merge_permute_k<<<(int)((m4_n + 255) / 256), 256, 0, st>>>(feats, gh, gw, H_, m_in);
  blas.gemm_bf16(m_in, merge_w_, m_out, M_merged, H_, H_ * 4);
  blas.gemm_bf16(m_out, adapter_in_w_, ad_mid, M_merged, text_dim_, H_);
  const int64_t md_n = (int64_t)M_merged * text_dim_;
  gelu_k<<<(int)((md_n + 255) / 256), 256, 0, st>>>(ad_mid, md_n, gelu_tanh_);
  blas.gemm_bf16(ad_mid, adapter_out_w_, out_dev, M_merged, text_dim_, text_dim_);
}

}  // namespace hive::ml5
