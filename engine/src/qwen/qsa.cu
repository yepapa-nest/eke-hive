// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Full-attention + QSA indexer kernels of Qwen3.8-Flash-Next — see hive/qwen/qsa.h for the math contract.
//
// Kernels (all row-table driven: every query row carries its own cache pointers and position, so prefill chunks, verify rows and
//   decode rows of several sequences use the same code):
//   qsa_prep_kernel      block per row, one warp per head unit (24 q heads, 2 k heads, 4 indexer heads): (1 + w) RMS norm, bf16 round,
//                        NeoX rope on dims 0..63, bf16 round → q / iq outputs and k into the cache; v and the raw indexer key are copied.
//   qsa_compress_kernel  warp per row whose token completes a 4-token group: fp32 mean of the 4 raw keys (bf16 round), (1 + w) norm (bf16
//                        round), rope at the group's first token's coordinates (bf16 round) → gk[G]. A separate launch, so the members
//                        written by qsa_prep_kernel in the same call are visible.
//   qsa_score_kernel     (8-row tile, 1024-group chunk) blocks, warp per group: score = Σ_h relu(iq_h · gk_G) / sqrt(128) in fp32
//                        (warp-reduced in a fixed order — deterministic). Rows with ≤ 512 visible groups are skipped (dense).
//   top-k                hive::k::topk_select_rows_t (radix select, ascending ids, −1 padded, ties → smaller id).
//   qsa_expand_kernel    group ids → token positions + the open group's tail; dense rows get every token ≤ pos.
//   qsa_attn_kernel      block per (row, kv head): the 12 query heads of that kv head, one warp each; selected positions are gathered in
//                        tiles of 32 into shared memory (K rows padded to an odd word stride → conflict-free per-token dot products), fp32
//                        online softmax, P·V with each lane owning 8 output dims; out = bf16(bf16(attn) · sigmoid(gate)).
//                        CUDA-core version: a tensor-core variant (mma over a [16 heads × 32 tokens] tile, K/V staged with cp.async) is the
//                        obvious next step for long prefills.
// Rounding points follow the reference's bf16 module boundaries: norm output bf16, rope output bf16, pooled mean bf16; scores, softmax and
//   P·V accumulate in fp32.
// RoPE angles: (float)coordinate · inv_freq in fp32, then sincosf (the accurate libm version, not __sincosf — the fast intrinsic loses
//   accuracy for the large arguments of 262K-token positions); inv_freq = 1 / θ^(2i/64) computed in fp32 on the host (powf), as a
//   framework would build its cos/sin cache.
#include "hive/qwen/qsa.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_fp8.h>

#include "hive/common.h"
#include "hive/qwen/fn_pdl.h"
#include "hive/model_kernels.h"

namespace hive::qwen {

namespace {

constexpr int D = kQsaDim, DI = kQsaIdxDim, R2 = kQsaRot / 2;
constexpr int kHeadsPerKv = kQsaHeads / kQsaKvHeads;   // 12
constexpr int kKvW = kQsaKvHeads * kQsaDim;            // 512
constexpr float kIdxScale = 11.313708498984761f;       // sqrt(128) (divided, as the reference does)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }

// Pack one 256-dim KV head held lane-strided across a 32-lane warp (d = lane + 32*j, j = 0..7) into [256 E4M3 | 4 FP32 scales].
// Group grp covers dims [64*grp, 64*grp + 63], which equals (j = 2*grp, 2*grp + 1) across all 32 lanes.
__device__ __forceinline__ void store_fp8_head_warp(uint8_t* __restrict__ dst, const float (&x)[8], int lane) {
  float* scales = reinterpret_cast<float*>(dst + D);
#pragma unroll
  for (int grp = 0; grp < D / kQsaFp8Group; ++grp) {
    const float v0 = x[2 * grp], v1 = x[2 * grp + 1];
    const float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float scale = amax > 0.f ? fmaxf(amax / 448.f, 1e-30f) : 1.f;
    dst[lane + 32 * (2 * grp)] = __nv_fp8_e4m3(v0 / scale).__x;
    dst[lane + 32 * (2 * grp + 1)] = __nv_fp8_e4m3(v1 / scale).__x;
    if (lane == 0) scales[grp] = scale;
  }
}

__device__ __forceinline__ void dequant_fp8_4(const uint8_t* __restrict__ head, int w4, bf16* __restrict__ dst) {
  const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(head) + w4);
  const float scale = __ldg(reinterpret_cast<const float*>(head + D) + (w4 >> 4));
  __nv_fp8_e4m3 b0, b1, b2, b3;
  b0.__x = (uint8_t)(packed & 0xffu);
  b1.__x = (uint8_t)((packed >> 8) & 0xffu);
  b2.__x = (uint8_t)((packed >> 16) & 0xffu);
  b3.__x = (uint8_t)((packed >> 24) & 0xffu);
  reinterpret_cast<__nv_bfloat162*>(dst)[0] = __floats2bfloat162_rn(float(b0) * scale, float(b1) * scale);
  reinterpret_cast<__nv_bfloat162*>(dst)[1] = __floats2bfloat162_rn(float(b2) * scale, float(b3) * scale);
}

__device__ __forceinline__ void dequant_fp8_8(const uint8_t* __restrict__ head, int c8, bf16* __restrict__ dst) {
  const uint2 packed = __ldg(reinterpret_cast<const uint2*>(head) + c8);
  const float scale = __ldg(reinterpret_cast<const float*>(head + D) + (c8 >> 3));
  __nv_fp8_e4m3 b[8];
  b[0].__x = (uint8_t)(packed.x & 0xffu);
  b[1].__x = (uint8_t)((packed.x >> 8) & 0xffu);
  b[2].__x = (uint8_t)((packed.x >> 16) & 0xffu);
  b[3].__x = (uint8_t)((packed.x >> 24) & 0xffu);
  b[4].__x = (uint8_t)(packed.y & 0xffu);
  b[5].__x = (uint8_t)((packed.y >> 8) & 0xffu);
  b[6].__x = (uint8_t)((packed.y >> 16) & 0xffu);
  b[7].__x = (uint8_t)((packed.y >> 24) & 0xffu);
  __nv_bfloat162 out[4];
  out[0] = __floats2bfloat162_rn(float(b[0]) * scale, float(b[1]) * scale);
  out[1] = __floats2bfloat162_rn(float(b[2]) * scale, float(b[3]) * scale);
  out[2] = __floats2bfloat162_rn(float(b[4]) * scale, float(b[5]) * scale);
  out[3] = __floats2bfloat162_rn(float(b[6]) * scale, float(b[7]) * scale);
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(out);
}

// (1 + w) RMS norm of a head held lane-strided (element d = lane + 32·j, J values per lane), rounded to bf16.
template <int J>
__device__ __forceinline__ void norm_head(float (&x)[J], const bf16* __restrict__ w, float eps, int lane) {
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < J; ++j) ss = fmaf(x[j], x[j], ss);
  ss = warp_sum(ss);
  const float r = 1.0f / sqrtf(ss / (float)(32 * J) + eps);
#pragma unroll
  for (int j = 0; j < J; ++j) x[j] = rb(x[j] * r * (1.0f + __bfloat162float(w[lane + 32 * j])));
}
// NeoX rope on dims 0..63 (pairs (i, i + 32), i = lane): x[0] = dim lane, x[1] = dim lane + 32. Rounded to bf16.
template <int J>
__device__ __forceinline__ void rope_head(float (&x)[J], const QsaRope& rp, const int32_t* __restrict__ coord3, int lane) {
  const float ang = (float)coord3[rp.axis[lane]] * rp.inv_freq[lane];
  float s, c;
  sincosf(ang, &s, &c);
  const float a = x[0], b = x[1];
  x[0] = rb(a * c - b * s);
  x[1] = rb(b * c + a * s);
}

// ---- prep --------------------------------------------------------------------------------------------------------------------------
template <int QH>
struct QsaGeom {
  static constexpr int kQGW = 2 * QH * D;
  static constexpr int kKOff = kQGW;
  static constexpr int kVOff = kKOff + kKvW;
  static constexpr int kIqOff = kVOff + kKvW;
  static constexpr int kIkOff = kIqOff + kQsaIdxHeads * DI;
  static constexpr int kProjWidth = kIkOff + DI;
};

template <int QH>
__global__ void __launch_bounds__(256) qsa_prep_kernel(QsaWeights w, QsaRope rp, const QsaRow* __restrict__ rows, const bf16* __restrict__ proj, int ld,
                                                       bf16* __restrict__ q, bf16* __restrict__ iq) {
  using G = QsaGeom<QH>;
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const QsaRow row = rows[r];
  const bf16* pr = proj + (size_t)r * ld;
  const int32_t* coord = row.c.rope + (size_t)row.pos * 3;
  // v and the raw indexer key
  if (row.c.v_fp8) {
    if (warp < kQsaKvHeads) {
      const bf16* src = pr + G::kVOff + (size_t)warp * D;
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = __bfloat162float(src[lane + 32 * j]);
      store_fp8_head_warp(row.c.v_fp8 + (size_t)row.pos * kQsaFp8RowBytes + (size_t)warp * kQsaFp8HeadBytes, x, lane);
    }
  } else {
    for (int i = tid; i < kKvW; i += blockDim.x) row.c.v[(size_t)row.pos * kKvW + i] = pr[G::kVOff + i];
  }
  for (int i = tid; i < DI; i += blockDim.x) row.c.ik[(size_t)row.pos * DI + i] = pr[G::kIkOff + i];
  // head units: 0..QH-1 query heads, QH..QH+1 key heads, QH+2..QH+5 indexer query heads
  for (int u = warp; u < QH + kQsaKvHeads + kQsaIdxHeads; u += 8) {
    if (u < QH + kQsaKvHeads) {
      const bool isq = u < QH;
      const bf16* src = isq ? pr + (size_t)u * 2 * D : pr + G::kKOff + (size_t)(u - QH) * D;
      float x[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] = __bfloat162float(src[lane + 32 * j]);
      norm_head<8>(x, isq ? w.q_norm : w.k_norm, w.eps, lane);
      rope_head<8>(x, rp, coord, lane);
      if (isq) {
        bf16* dst = q + ((size_t)r * QH + u) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane + 32 * j] = __float2bfloat16(x[j]);
      } else if (row.c.k_fp8) {
        store_fp8_head_warp(row.c.k_fp8 + (size_t)row.pos * kQsaFp8RowBytes + (size_t)(u - QH) * kQsaFp8HeadBytes, x, lane);
      } else {
        bf16* dst = row.c.k + ((size_t)row.pos * kQsaKvHeads + (u - QH)) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[lane + 32 * j] = __float2bfloat16(x[j]);
      }
    } else {
      const int hi = u - QH - kQsaKvHeads;
      const bf16* src = pr + G::kIqOff + (size_t)hi * DI;
      float x[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(src[lane + 32 * j]);
      norm_head<4>(x, w.iq_norm, w.eps, lane);
      rope_head<4>(x, rp, coord, lane);
      bf16* dst = iq + ((size_t)r * kQsaIdxHeads + hi) * DI;
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2bfloat16(x[j]);
    }
  }
}

__global__ void __launch_bounds__(256) qsa_compress_kernel(QsaWeights w, QsaRope rp, const QsaRow* __restrict__ rows, int n) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= n) return;
  const QsaRow row = rows[r];
  if ((row.pos & 3) != 3) return;
  const int G = row.pos >> 2;
  const bf16* ik = row.c.ik + (size_t)(4 * G) * DI;
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    float s = __bfloat162float(ik[d]);
    s += __bfloat162float(ik[DI + d]);
    s += __bfloat162float(ik[2 * DI + d]);
    s += __bfloat162float(ik[3 * DI + d]);
    x[j] = rb(s * 0.25f);
  }
  norm_head<4>(x, w.ik_norm, w.eps, lane);
  rope_head<4>(x, rp, row.c.rope + (size_t)(4 * G) * 3, lane);
  bf16* dst = row.c.gk + (size_t)G * DI;
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2bfloat16(x[j]);
}

// ---- select ------------------------------------------------------------------------------------------------------------------------
constexpr int kScoreRows = 8, kScoreChunk = 1024;

// T_rows[i] = visible groups of row r0 + i when it needs scoring (> 512), else 0
__global__ void qsa_visible_kernel(const QsaRow* __restrict__ rows, int r0, int nb, int32_t* __restrict__ T_rows) {
  pdl_trigger();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nb) return;
  const int V = (rows[r0 + i].pos + 1) / kQsaRatio;
  T_rows[i] = V > kQsaTopBlocks ? V : 0;
}

__global__ void __launch_bounds__(256) qsa_score_kernel(const QsaRow* __restrict__ rows, int r0, int nb, const bf16* __restrict__ iq, float* __restrict__ score,
                                                        int Gs, int chunk) {
  pdl_wait();
  __shared__ float sq[kScoreRows][kQsaIdxHeads][DI];
  __shared__ int sV[kScoreRows];
  __shared__ const bf16* sgk[kScoreRows];
  const int tile0 = blockIdx.x * kScoreRows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nt = min(kScoreRows, nb - tile0);
  if (tid < kScoreRows) {
    if (tid < nt) {
      const QsaRow row = rows[r0 + tile0 + tid];
      const int V = (row.pos + 1) / kQsaRatio;
      sV[tid] = V > kQsaTopBlocks ? V : 0;
      sgk[tid] = row.c.gk;
    } else { sV[tid] = 0; sgk[tid] = nullptr; }
  }
  for (int i = tid; i < nt * kQsaIdxHeads * DI; i += blockDim.x)
    (&sq[0][0][0])[i] = __bfloat162float(iq[(size_t)(r0 + tile0) * kQsaIdxHeads * DI + i]);
  __syncthreads();
  int vmax = 0;
  for (int t = 0; t < nt; ++t) vmax = max(vmax, sV[t]);
  const int g0 = blockIdx.y * chunk;
  if (g0 >= vmax) return;
  const int g1 = min(g0 + chunk, vmax);
  for (int G = g0 + warp; G < g1; G += 8) {
    const bf16* prev = nullptr;
    float k[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < nt; ++t) {
      if (G >= sV[t]) continue;
      if (sgk[t] != prev) {  // rows of one sequence share the group keys: load once per tile run
        prev = sgk[t];
        const bf16* g = prev + (size_t)G * DI;
#pragma unroll
        for (int j = 0; j < 4; ++j) k[j] = __bfloat162float(g[lane + 32 * j]);
      }
      float tot = 0.f;
#pragma unroll
      for (int h = 0; h < kQsaIdxHeads; ++h) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) s = fmaf(sq[t][h][lane + 32 * j], k[j], s);
        s = warp_sum(s);
        tot += fmaxf(s, 0.f);
      }
      if (lane == 0) score[(size_t)(tile0 + t) * Gs + G] = tot / kIdxScale;
    }
  }
}

// idx row (width kQsaSel): dense rows → 0..pos; scored rows → expanded top groups + open-group tail
__global__ void qsa_expand_kernel(const QsaRow* __restrict__ rows, int r0, int nb, const int32_t* __restrict__ top, int32_t* __restrict__ idx) {
  pdl_trigger();
  pdl_wait();
  const int i = blockIdx.x, tid = threadIdx.x;
  if (i >= nb) return;
  const int pos = rows[r0 + i].pos;
  const int V = (pos + 1) / kQsaRatio;
  int32_t* out = idx + (size_t)(r0 + i) * kQsaSel;
  if (V <= kQsaTopBlocks) {
    for (int j = tid; j < kQsaSel; j += blockDim.x) out[j] = j <= pos ? j : -1;
    return;
  }
  const int32_t* tp = top + (size_t)i * kQsaTopBlocks;
  for (int j = tid; j < kQsaTopBlocks * kQsaRatio; j += blockDim.x) {
    const int G = tp[j / kQsaRatio];
    out[j] = G >= 0 ? G * kQsaRatio + (j % kQsaRatio) : -1;
  }
  if (tid < kQsaRatio - 1) {
    const int t = V * kQsaRatio + tid;
    out[kQsaTopBlocks * kQsaRatio + tid] = t <= pos ? t : -1;
  }
}

struct SelLayout { size_t score, trows, top, topk_ws, topk_ws_bytes, total; int Gs; };
// Decode / verify scoring (<= 8 rows of one sequence): SM120 Tensor Core (mma.m16n8k16) + 100% coalesced cp.async over 32 group keys per block.
//   4 warps x 8 groups/warp; nt <= 4 runs one m16 tile (16 = 4 rows x 4 heads), nt = 5..8 runs two m16 tiles (32 = 8 rows x 4 heads).
//   Same BF16xBF16->FP32 MMA and (h0+h1)+(h2+h3) head reduction as qsa_score_tc_kernel.
constexpr int kSdG = 32, kSdS = DI + 8;

__device__ __forceinline__ void qsa_sd_issue(bf16* sb_dst, const bf16* gk, int g0, int vmax, int tid) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int i = tid + p * 128;
    const int gr = i >> 4, c = (i & 15) * 8, G = g0 + gr;
    const unsigned dst = (unsigned)__cvta_generic_to_shared(sb_dst + gr * kSdS + c);
    const bf16* src = gk + (size_t)(G < vmax ? G : g0) * DI + c;
    const int nbytes = G < vmax ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(nbytes));
  }
  asm volatile("cp.async.commit_group;\n" ::);
}

template <bool TWO_M>
__device__ __forceinline__ void qsa_sd_mma_tile(const bf16* sa, const bf16* sb_buf, float (&c0)[4], float (&c1)[4], int warp, int lane) {
  c0[0] = c0[1] = c0[2] = c0[3] = 0.f;
  if constexpr (TWO_M) c1[0] = c1[1] = c1[2] = c1[3] = 0.f;
  const bf16* sb_w = sb_buf + (warp * 8 + (lane & 7)) * kSdS;
  const int a_row = lane & 15, a_col = (lane >> 4) * 8;
  const int b_koff = (lane >> 4), b_coff = ((lane >> 3) & 1) * 8;
#pragma unroll
  for (int ks = 0; ks < 8; ks += 2) {
    unsigned b[4];
    const unsigned bp = (unsigned)__cvta_generic_to_shared(sb_w + (ks + b_koff) * 16 + b_coff);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(bp));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      unsigned a0[4];
      const unsigned ap0 = (unsigned)__cvta_generic_to_shared(sa + a_row * kSdS + (ks + kk) * 16 + a_col);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(ap0));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                   : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(b[kk * 2]), "r"(b[kk * 2 + 1]));
      if constexpr (TWO_M) {
        unsigned a1[4];
        const unsigned ap1 = (unsigned)__cvta_generic_to_shared(sa + (16 + a_row) * kSdS + (ks + kk) * 16 + a_col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(ap1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                     : "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "r"(b[kk * 2]), "r"(b[kk * 2 + 1]));
      }
    }
  }
}

// Double-buffered multi-tile decode / verify TC scorer (one_seq, <= 8 rows): loads iq once per block and overlaps cp.async across tiles.
template <bool TWO_M>
__global__ void __launch_bounds__(128, 3) qsa_score_dec_v2_kernel(const QsaRow* __restrict__ rows, int r0, int nb, const bf16* __restrict__ iq,
                                                                  float* __restrict__ score, int Gs, int chunk) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) bf16 sa[(TWO_M ? 32 : 16) * kSdS];
  __shared__ __align__(16) bf16 sb[2][kSdG * kSdS];
  __shared__ int sV[kScoreRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nt = min(kScoreRows, nb);
  const int g0 = (int)blockIdx.x * chunk;
  if (tid < kScoreRows) {
    int V = 0;
    if (tid < nt) { V = (rows[r0 + tid].pos + 1) / kQsaRatio; V = V > kQsaTopBlocks ? V : 0; }
    sV[tid] = V;
  }
  __syncthreads();
  int vmax = 0;
#pragma unroll
  for (int t = 0; t < kScoreRows; ++t) if (t < nt) vmax = max(vmax, sV[t]);
  if (g0 >= vmax) return;
  const int g1 = min(g0 + chunk, vmax);
  const int ntile = (g1 - g0 + kSdG - 1) / kSdG;
  const bf16* gk = rows[r0].c.gk;

  // Issue first group-key tile while staging query rows once for all tiles in this block.
  qsa_sd_issue(sb[0], gk, g0, g1, tid);
  constexpr int m_rows = TWO_M ? 32 : 16;
  const int q_chunks = m_rows * (DI / 8);
  for (int i = tid; i < q_chunks; i += 128) {
    const int r = i >> 4, c = (i & 15) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < nt * kQsaIdxHeads) v = *reinterpret_cast<const uint4*>(iq + ((size_t)r0 * kQsaIdxHeads + r) * DI + c);
    *reinterpret_cast<uint4*>(sa + r * kSdS + c) = v;
  }

  const int g = lane >> 2, q2 = (lane & 3) * 2;
  for (int ti = 0; ti < ntile; ++ti) {
    const int buf = ti & 1;
    const int Gbase = g0 + ti * kSdG;
    if (ti + 1 < ntile) {
      qsa_sd_issue(sb[buf ^ 1], gk, Gbase + kSdG, g1, tid);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();
    float c0[4], c1[4];
    qsa_sd_mma_tile<TWO_M>(sa, sb[buf], c0, c1, warp, lane);
    auto emit_tile = [&](float (&c)[4], int row_base) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v = fmaxf(c[j], 0.f);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        c[j] = v;
      }
      if ((g & 3) == 0) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int rr = row_base + (g >> 2) + hi * 2;
          if (rr >= nt) continue;
          const int V = sV[rr];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int G = Gbase + warp * 8 + q2 + j;
            if (G < V) score[(size_t)rr * Gs + G] = c[hi * 2 + j] / kIdxScale;
          }
        }
      }
    };
    emit_tile(c0, 0);
    if constexpr (TWO_M) emit_tile(c1, 4);
    __syncthreads();
  }
}

// Multi-sequence batched verify / draft TC scorer (!one_seq, <= 64 rows): groups rows in each 8-row tile by their gk pointer
//   and runs double-buffered cp.async + mma.m16n8k16 per unique sequence (works dynamically inside CUDA graphs).
__global__ void __launch_bounds__(128, 2) qsa_score_multi_tc_kernel(const QsaRow* __restrict__ rows, int r0, int nb, const bf16* __restrict__ iq,
                                                                    float* __restrict__ score, int Gs, int chunk) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) bf16 sa[kScoreRows * kQsaIdxHeads * kSdS];
  __shared__ __align__(16) bf16 sb[2][kSdG * kSdS];
  __shared__ int sV[kScoreRows];
  __shared__ const bf16* sgk[kScoreRows];
  __shared__ const bf16* ugk[kScoreRows];
  __shared__ int uvmax[kScoreRows];
  __shared__ int ucnt[kScoreRows];
  __shared__ int uro[kScoreRows][kScoreRows];
  __shared__ int nu_sm;
  const int tile0 = (int)blockIdx.x * kScoreRows;
  const int nt = min(kScoreRows, nb - tile0);
  const int g0 = (int)blockIdx.y * chunk;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < kScoreRows) {
    if (tid < nt) {
      const QsaRow row = rows[r0 + tile0 + tid];
      const int V = (row.pos + 1) / kQsaRatio;
      sV[tid] = V > kQsaTopBlocks ? V : 0;
      sgk[tid] = row.c.gk;
    } else {
      sV[tid] = 0;
      sgk[tid] = nullptr;
    }
  }
  __syncthreads();
  if (tid == 0) {
    int nu = 0;
    for (int t = 0; t < nt; ++t) {
      if (sV[t] <= g0) continue;
      int u = 0;
      for (; u < nu; ++u) if (ugk[u] == sgk[t]) break;
      if (u == nu) {
        ugk[nu] = sgk[t];
        uvmax[nu] = sV[t];
        ucnt[nu] = 0;
        ++nu;
      } else {
        if (sV[t] > uvmax[u]) uvmax[u] = sV[t];
      }
      uro[u][ucnt[u]++] = t;
    }
    nu_sm = nu;
  }
  __syncthreads();
  const int nu = nu_sm;
  if (nu == 0) return;

  const int g = lane >> 2, q2 = (lane & 3) * 2;
  for (int u = 0; u < nu; ++u) {
    const int u_nt = ucnt[u];
    const int g1 = min(g0 + chunk, uvmax[u]);
    const int ntile = (g1 - g0 + kSdG - 1) / kSdG;
    const bf16* gk = ugk[u];
    const bool two_m = u_nt > 4;
    const int m_rows = two_m ? 32 : 16;

    qsa_sd_issue(sb[0], gk, g0, g1, tid);
    const int q_chunks = m_rows * (DI / 8);
    for (int i = tid; i < q_chunks; i += 128) {
      const int r = i >> 4, c = (i & 15) * 8;
      const int lr = r >> 2, hi = r & 3;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (lr < u_nt) {
        const int orig_r = tile0 + uro[u][lr];
        v = *reinterpret_cast<const uint4*>(iq + ((size_t)(r0 + orig_r) * kQsaIdxHeads + hi) * DI + c);
      }
      *reinterpret_cast<uint4*>(sa + r * kSdS + c) = v;
    }

    for (int ti = 0; ti < ntile; ++ti) {
      const int buf = ti & 1;
      const int Gbase = g0 + ti * kSdG;
      if (ti + 1 < ntile) {
        qsa_sd_issue(sb[buf ^ 1], gk, Gbase + kSdG, g1, tid);
        asm volatile("cp.async.wait_group 1;\n" ::);
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::);
      }
      __syncthreads();
      float c0[4], c1[4];
      if (two_m) qsa_sd_mma_tile<true>(sa, sb[buf], c0, c1, warp, lane);
      else qsa_sd_mma_tile<false>(sa, sb[buf], c0, c1, warp, lane);
      auto emit_tile = [&](float (&c)[4], int row_base) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float v = fmaxf(c[j], 0.f);
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          c[j] = v;
        }
        if ((g & 3) == 0) {
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int lr = row_base + (g >> 2) + hi * 2;
            if (lr >= u_nt) continue;
            const int t_orig = uro[u][lr];
            const int V = sV[t_orig];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int G = Gbase + warp * 8 + q2 + j;
              if (G < V) score[(size_t)(tile0 + t_orig) * Gs + G] = c[hi * 2 + j] / kIdxScale;
            }
          }
        }
      };
      emit_tile(c0, 0);
      if (two_m) emit_tile(c1, 4);
      __syncthreads();
    }
  }
}
__global__ void __launch_bounds__(128) qsa_score_dec_kernel(const QsaRow* __restrict__ rows, int r0, int nb, const bf16* __restrict__ iq,
                                                            float* __restrict__ score, int Gs) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) bf16 sa[kScoreRows * kQsaIdxHeads * kSdS];
  __shared__ __align__(16) bf16 sb[kSdG * kSdS];
  __shared__ int sV[kScoreRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nt = min(kScoreRows, nb);
  const int g0 = blockIdx.x * kSdG;
  if (tid < kScoreRows) {
    int V = 0;
    if (tid < nt) { V = (rows[r0 + tid].pos + 1) / kQsaRatio; V = V > kQsaTopBlocks ? V : 0; }
    sV[tid] = V;
  }
  __syncthreads();
  int vmax = 0;
#pragma unroll
  for (int t = 0; t < kScoreRows; ++t) if (t < nt) vmax = max(vmax, sV[t]);
  if (g0 >= vmax) return;

  // 100% coalesced 16B cp.async of 32 group keys (512 uint4 / 128 threads = 4 per thread; warp reads 2 full 256B rows contiguously).
  const bf16* gk = rows[r0].c.gk;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int i = tid + p * 128;
    const int gr = i >> 4, c = (i & 15) * 8, G = g0 + gr;
    const unsigned dst = (unsigned)__cvta_generic_to_shared(sb + gr * kSdS + c);
    const bf16* src = gk + (size_t)(G < vmax ? G : g0) * DI + c;
    const int nbytes = G < vmax ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(nbytes));
  }
  asm volatile("cp.async.commit_group;\n" ::);

  // Stage query rows into sa[0 .. (mt_cnt*16 - 1)] while gk cp.async is in flight.
  const int m_rows = nt > 4 ? 32 : 16;
  const int q_chunks = m_rows * (DI / 8);
  for (int i = tid; i < q_chunks; i += 128) {
    const int r = i >> 4, c = (i & 15) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < nt * kQsaIdxHeads) v = *reinterpret_cast<const uint4*>(iq + ((size_t)r0 * kQsaIdxHeads + r) * DI + c);
    *reinterpret_cast<uint4*>(sa + r * kSdS + c) = v;
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  float c0[4] = {0.f, 0.f, 0.f, 0.f};
  float c1[4] = {0.f, 0.f, 0.f, 0.f};
  const bf16* sb_w = sb + (warp * 8 + (lane & 7)) * kSdS;
  const int a_row = lane & 15, a_col = (lane >> 4) * 8;
  const int b_koff = (lane >> 4), b_coff = ((lane >> 3) & 1) * 8;
#pragma unroll
  for (int ks = 0; ks < 8; ks += 2) {
    unsigned b[4];
    const unsigned bp = (unsigned)__cvta_generic_to_shared(sb_w + (ks + b_koff) * 16 + b_coff);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(bp));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      unsigned a0[4];
      const unsigned ap0 = (unsigned)__cvta_generic_to_shared(sa + a_row * kSdS + (ks + kk) * 16 + a_col);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(ap0));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                   : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(b[kk * 2]), "r"(b[kk * 2 + 1]));
      if (nt > 4) {
        unsigned a1[4];
        const unsigned ap1 = (unsigned)__cvta_generic_to_shared(sa + (16 + a_row) * kSdS + (ks + kk) * 16 + a_col);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(ap1));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                     : "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "r"(b[kk * 2]), "r"(b[kk * 2 + 1]));
      }
    }
  }

  const int g = lane >> 2, q2 = (lane & 3) * 2;
  auto emit_tile = [&](float (&c)[4], int row_base) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = fmaxf(c[j], 0.f);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      c[j] = v;
    }
    if ((g & 3) == 0) {
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int rr = row_base + (g >> 2) + hi * 2;
        if (rr >= nt) continue;
        const int V = sV[rr];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int G = g0 + warp * 8 + q2 + j;
          if (G < V) score[(size_t)rr * Gs + G] = c[hi * 2 + j] / kIdxScale;
        }
      }
    }
  };
  emit_tile(c0, 0);
  if (nt > 4) emit_tile(c1, 4);
}

// Tensor-core scoring (prefill: 16 rows per block, all of one sequence): A = the 16 rows' indexer queries as 64 rows (row·4 + head) × 128,
//   B = 64 group keys × 128 per tile (cp.async, double buffered), S = A·Bᵀ by mma.m16n8k16 (warp w: rows 4w..4w+3, all 4 heads); then
//   score = Σ_h relu(S) / sqrt(128) (heads added as (h0 + h1) + (h2 + h3)). The CUDA-core kernel adds the heads in order and its dot
//   products in a warp-reduction order: scores differ in the last bits, which can only reorder near-equal groups at the top-512 boundary.
constexpr int kScR = 16, kScG = 64, kScChunk = 2048, kScS = DI + 8;
__global__ void __launch_bounds__(128) qsa_score_tc_kernel(const QsaRow* __restrict__ rows, int r0, int nb, const bf16* __restrict__ iq,
                                                           float* __restrict__ score, int Gs, int chunk) {
  pdl_wait();
  __shared__ __align__(16) bf16 sa[kScR * 4 * kScS];
  __shared__ __align__(16) bf16 sb[2][kScG * kScS];
  __shared__ int sV[kScR];
  __shared__ const bf16* sgk;
  const int tile0 = blockIdx.x * kScR, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nt = min(kScR, nb - tile0);
  if (tid < kScR) {
    int V = 0;
    if (tid < nt) { const QsaRow row = rows[r0 + tile0 + tid]; V = (row.pos + 1) / kQsaRatio; V = V > kQsaTopBlocks ? V : 0; if (tid == 0) sgk = row.c.gk; }
    sV[tid] = V;
  }
  for (int i = tid; i < kScR * 4 * (DI / 8); i += 128) {
    const int r = i / (DI / 8), c = (i % (DI / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r / 4 < nt) v = *reinterpret_cast<const uint4*>(iq + ((size_t)(r0 + tile0) * kQsaIdxHeads + r) * DI + c);
    *reinterpret_cast<uint4*>(sa + r * kScS + c) = v;
  }
  __syncthreads();
  int vmax = 0;
  for (int t = 0; t < nt; ++t) vmax = max(vmax, sV[t]);
  const int g0 = blockIdx.y * chunk;
  if (g0 >= vmax) return;
  const int g1 = min(g0 + chunk, vmax);
  const bf16* gk = sgk;
  unsigned af[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(sa + (warp * 16 + (lane & 15)) * kScS + ks * 16 + (lane >> 4) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3]) : "r"(a));
  }
  auto issue = [&](int G0, int buf) {
    for (int i = tid; i < kScG * (DI / 8); i += 128) {
      const int gr = i / (DI / 8), c = (i % (DI / 8)) * 8, G = G0 + gr;
      const unsigned d = (unsigned)__cvta_generic_to_shared(sb[buf] + gr * kScS + c);
      const bf16* src = gk + (size_t)(G < g1 ? G : g0) * DI + c;
      const int n = G < g1 ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  const int ntile = (g1 - g0 + kScG - 1) / kScG;
  issue(g0, 0);
  const int g = lane >> 2, q2 = (lane & 3) * 2;
  for (int t = 0; t < ntile; ++t) {
    const int buf = t & 1, G0 = g0 + t * kScG;
    if (t + 1 < ntile) { issue(G0 + kScG, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
    else asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
#pragma unroll
    for (int np = 0; np < 4; ++np) {   // 16 groups per pass
      float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int ks = 0; ks < 8; ks += 2) {
        unsigned b[4], b2[4];
        const bf16* base = sb[buf] + (np * 16 + (lane & 7)) * kScS;
        const unsigned a0 = (unsigned)__cvta_generic_to_shared(base + (ks + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8);
        const unsigned a1 = (unsigned)__cvta_generic_to_shared(base + 8 * kScS + (ks + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(a0));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b2[0]), "=r"(b2[1]), "=r"(b2[2]), "=r"(b2[3]) : "r"(a1));
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                       : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3])
                       : "r"(af[ks + kk][0]), "r"(af[ks + kk][1]), "r"(af[ks + kk][2]), "r"(af[ks + kk][3]), "r"(b[kk * 2]), "r"(b[kk * 2 + 1]));
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                       : "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3])
                       : "r"(af[ks + kk][0]), "r"(af[ks + kk][1]), "r"(af[ks + kk][2]), "r"(af[ks + kk][3]), "r"(b2[kk * 2]), "r"(b2[kk * 2 + 1]));
        }
      }
      // relu, then the 4 heads (lane bits 2..3 of g) summed by two shuffles
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float v = fmaxf(c[h][j], 0.f);
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          c[h][j] = v;
        }
      if ((g & 3) == 0) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int rr = warp * 4 + g / 4 + hi * 2;   // M row g (+8) → query row 4w + g/4 (+2)
            if (rr >= nt) continue;
            const int V = sV[rr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int G = G0 + np * 16 + h * 8 + q2 + j;
              if (G < V) score[(size_t)(tile0 + rr) * Gs + G] = c[h][hi * 2 + j] / kIdxScale;
            }
          }
      }
    }
    __syncthreads();
  }
}

SelLayout sel_layout(int n, int ctx) {
  SelLayout L{};
  L.Gs = std::max(1, ctx / kQsaRatio + 1);
  auto al = [](size_t x) { return (x + 255) / 256 * 256; };
  L.score = 0;
  L.trows = al((size_t)n * L.Gs * 4);
  L.top = L.trows + al((size_t)n * 4);
  L.topk_ws = L.top + al((size_t)n * kQsaTopBlocks * 4);
  L.topk_ws_bytes = (n <= 16 && L.Gs >= 8192) ? hive::k::topk_select_ws_bytes(n) : 0;
  L.total = L.topk_ws + al(L.topk_ws_bytes) + 256;
  return L;
}

// ---- attention ---------------------------------------------------------------------------------------------------------------------
constexpr int kTile = 32, kKS = D + 2;   // K row stride (bf16): 258 = 129 words → consecutive rows start on different banks
constexpr int kAttnThreads = kHeadsPerKv * 32;

template <int QH>
__global__ void __launch_bounds__((QH / kQsaKvHeads) * 32) qsa_attn_kernel(const QsaRow* __restrict__ rows, const bf16* __restrict__ q,
                                                                           const bf16* __restrict__ proj, int ld, const int32_t* __restrict__ idx,
                                                                           bf16* __restrict__ out) {
  constexpr int HPK = QH / kQsaKvHeads;
  pdl_wait();
  __shared__ float sq[HPK][D];
  __shared__ __align__(16) bf16 sk[kTile * kKS];
  __shared__ __align__(16) bf16 sv[kTile * D];
  __shared__ int sidx[kTile];
  __shared__ int sany;
  const int r = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const QsaRow row = rows[r];
  const int h = g * HPK + warp;   // this warp's query head
  for (int i = tid; i < HPK * D; i += blockDim.x)
    (&sq[0][0])[i] = __bfloat162float(q[((size_t)r * QH + g * HPK) * D + i]);
  const int32_t* ir = idx + (size_t)r * kQsaSel;
  float m = -INFINITY, l = 0.f, o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = 0.f;
  for (int t0 = 0; t0 < kQsaSel; t0 += kTile) {
    __syncthreads();  // previous tile consumed (and sq loaded on the first pass)
    if (tid == 0) sany = 0;
    __syncthreads();
    if (tid < kTile) {
      const int p = t0 + tid < kQsaSel ? ir[t0 + tid] : -1;
      sidx[tid] = p;
      if (p >= 0) sany = 1;
    }
    __syncthreads();
    if (!sany) continue;  // an all-empty tile (the −1 tail of a dense row) is skipped
    // gather K / V rows of kv head g: 32 tokens × 256
    if (row.c.k_fp8) {
      for (int i = tid; i < kTile * (D / 4); i += blockDim.x) {
        const int t = i / (D / 4), w4 = i % (D / 4);
        const int p = sidx[t];
        bf16* kd = sk + t * kKS + w4 * 4;
        bf16* vd = sv + t * D + w4 * 4;
        if (p >= 0) {
          const size_t off = (size_t)p * kQsaFp8RowBytes + (size_t)g * kQsaFp8HeadBytes;
          dequant_fp8_4(row.c.k_fp8 + off, w4, kd);
          dequant_fp8_4(row.c.v_fp8 + off, w4, vd);
        } else {
          reinterpret_cast<uint32_t*>(kd)[0] = 0; reinterpret_cast<uint32_t*>(kd)[1] = 0;
          reinterpret_cast<uint32_t*>(vd)[0] = 0; reinterpret_cast<uint32_t*>(vd)[1] = 0;
        }
      }
    } else {
      for (int i = tid; i < kTile * (D / 2); i += blockDim.x) {
        const int t = i / (D / 2), w2 = i % (D / 2);
        const int p = sidx[t];
        uint32_t kw = 0, vw = 0;
        if (p >= 0) {
          kw = reinterpret_cast<const uint32_t*>(row.c.k + ((size_t)p * kQsaKvHeads + g) * D)[w2];
          vw = reinterpret_cast<const uint32_t*>(row.c.v + ((size_t)p * kQsaKvHeads + g) * D)[w2];
        }
        reinterpret_cast<uint32_t*>(sk + t * kKS)[w2] = kw;
        reinterpret_cast<uint32_t*>(sv + t * D)[w2] = vw;
      }
    }
    __syncthreads();
    // scores: lane = token of the tile
    float s = -INFINITY;
    if (sidx[lane] >= 0) {
      const bf16* kr = sk + lane * kKS;
      float acc = 0.f;
      for (int d = 0; d < D; d += 2) {
        const __nv_bfloat162 kk = *reinterpret_cast<const __nv_bfloat162*>(kr + d);
        acc = fmaf(sq[warp][d], __bfloat162float(kk.x), acc);
        acc = fmaf(sq[warp][d + 1], __bfloat162float(kk.y), acc);
      }
      s = acc * (1.0f / 16.0f);
    }
    const float mt = warp_max(s);
    if (mt == -INFINITY) continue;
    const float mn = fmaxf(m, mt);
    const float corr = m == -INFINITY ? 0.f : __expf(m - mn);
    const float p = s == -INFINITY ? 0.f : __expf(s - mn);
    l = l * corr + warp_sum(p);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] *= corr;
    for (int t = 0; t < kTile; ++t) {
      const float pt = __shfl_sync(0xffffffffu, p, t);
      if (pt == 0.f) continue;
      const bf16* vr = sv + t * D;
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = fmaf(pt, __bfloat162float(vr[lane + 32 * j]), o[j]);
    }
    m = mn;
  }
  const bf16* gate = proj + (size_t)r * ld + (size_t)h * 2 * D + D;
  bf16* dst = out + ((size_t)r * QH + h) * D;
  const float inv = l > 0.f ? 1.0f / l : 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d = lane + 32 * j;
    const float a = rb(o[j] * inv);
    const float gt = __bfloat162float(gate[d]);
    dst[d] = __float2bfloat16(a * (1.0f / (1.0f + expf(-gt))));
  }
}


// ---- attention, tensor cores (prefill rows) -------------------------------------------------------------------------------------------
// block = (row, kv head), 4 warps; the 12 query heads of the kv head are the M = 16 rows of mma.m16n8k16 (rows 12..15 zero); selected
//   positions in tiles of 32, K / V rows gathered with cp.async (double buffered; a −1 position is zero-filled and masked).
//   S = Q·Kᵀ: warp w owns tokens 8w..8w+7 (16 k-steps over the 256 dims, Q fragments held in registers) → fp32 S / 16 in shared memory;
//   warp 0 runs the online softmax (fp32 max / Σexp, __expf as the CUDA-core kernel) and writes P in bf16; O += P·V: warp w owns dims
//   64w..64w+63 (V fragments by ldmatrix.trans). Differences from qsa_attn_kernel: P enters the P·V product rounded to bf16 and the
//   dot products accumulate in the mma order — validated against the oracle like every other path.
constexpr int kTT = 32, kQS = D + 8, kSS = kTT + 4, kPS = kTT + 8;
struct TcSmem {
  bf16 q[16 * kQS];
  bf16 k[2][kTT * kQS];
  bf16 v[2][kTT * kQS];
  float s[16 * kSS];
  bf16 p[16 * kPS];
  int idx[2][kTT];
  float m[16], l[16], corr[16];
};
__device__ __forceinline__ void tc_cp16(void* dst, const void* src, bool valid) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void tc_ldm4(unsigned (&r)[4], const void* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void tc_ldm4t(unsigned (&r)[4], const void* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void tc_mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int QH>
__global__ void __launch_bounds__(128) qsa_attn_tc_kernel(const QsaRow* __restrict__ rows, const bf16* __restrict__ q, const bf16* __restrict__ proj,
                                                          int ld, const int32_t* __restrict__ idx, bf16* __restrict__ out, int splits, float* __restrict__ part) {
  pdl_trigger();
  pdl_wait();
  constexpr int HPK = QH / kQsaKvHeads;
  extern __shared__ __align__(16) unsigned char tc_raw[];
  TcSmem& S = *reinterpret_cast<TcSmem*>(tc_raw);
  const int r = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const QsaRow row = rows[r];
  const int32_t* ir = idx + (size_t)r * kQsaSel;
  const bool fp8 = row.c.k_fp8 != nullptr;
  const bf16* kb = fp8 ? nullptr : row.c.k + (size_t)g * D;
  const bf16* vb = fp8 ? nullptr : row.c.v + (size_t)g * D;
  const uint8_t* kb8 = fp8 ? row.c.k_fp8 + (size_t)g * kQsaFp8HeadBytes : nullptr;
  const uint8_t* vb8 = fp8 ? row.c.v_fp8 + (size_t)g * kQsaFp8HeadBytes : nullptr;
  const int eff_sel = min(kQsaSel, (int)row.pos + 1);
  const int ntiles_all = (eff_sel + kTT - 1) / kTT;
  // split-KV (decode / verify rows: few blocks otherwise): block z takes tiles [t_lo, t_hi) and writes partial (m, l, o) for the combine
  const int t_lo = (int)((long)blockIdx.z * ntiles_all / splits), t_hi = (int)((long)(blockIdx.z + 1) * ntiles_all / splits);
  const int ntiles = t_hi - t_lo;
  if (ntiles <= 0 && splits > 1) {
    float* pp = part + (((size_t)r * kQsaKvHeads + g) * splits + blockIdx.z) * (32 + 16 * D);
    if (tid < 16) { pp[tid] = -INFINITY; pp[16 + tid] = 0.f; }
    return;
  }
  // Q: HPK heads × 256 (rows HPK..15 zero)
  for (int i = tid; i < 16 * (D / 8); i += 128) {
    const int hr = i / (D / 8), c = (i % (D / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (hr < HPK) v = *reinterpret_cast<const uint4*>(q + ((size_t)r * QH + g * HPK + hr) * D + c);
    *reinterpret_cast<uint4*>(S.q + hr * kQS + c) = v;
  }
  if (tid < 16) { S.m[tid] = -INFINITY; S.l[tid] = 0.f; }
  // tile loader: 32 tokens × (K, V) × 32 chunks of 16 B = 2048 chunks, 16 per thread
  auto issue = [&](int t, int buf) {
    const int t0 = t * kTT;
    if (tid < kTT) S.idx[buf][tid] = t0 + tid < kQsaSel ? ir[t0 + tid] : -1;
#pragma unroll 4
    for (int i = tid; i < kTT * 64; i += 128) {
      const int tok = i >> 6, part = (i >> 5) & 1, c = (i & 31) * 8;
      const int pp = t0 + tok < kQsaSel ? __ldg(ir + t0 + tok) : -1;
      const bf16* src = (part ? vb : kb) + (size_t)(pp >= 0 ? pp : 0) * kKvW + c;
      tc_cp16((part ? S.v[buf] : S.k[buf]) + tok * kQS + c, src, pp >= 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  auto load_fp8 = [&](int t, int buf) {
    const int t0 = t * kTT;
    if (tid < kTT) S.idx[buf][tid] = t0 + tid < kQsaSel ? ir[t0 + tid] : -1;
#pragma unroll 4
    for (int i = tid; i < kTT * 64; i += 128) {
      const int tok = i >> 6, part = (i >> 5) & 1, c8 = i & 31;
      const int pp = t0 + tok < kQsaSel ? __ldg(ir + t0 + tok) : -1;
      bf16* dst = (part ? S.v[buf] : S.k[buf]) + tok * kQS + c8 * 8;
      if (pp >= 0) dequant_fp8_8((part ? vb8 : kb8) + (size_t)pp * kQsaFp8RowBytes, c8, dst);
      else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
  };
  if (!fp8 && ntiles > 0) issue(t_lo, 0);
  __syncthreads();   // Q staged
  unsigned qa[16][4];
#pragma unroll
  for (int ks = 0; ks < 16; ++ks) tc_ldm4(qa[ks], S.q + (lane & 15) * kQS + ks * 16 + (lane >> 4) * 8);
  float o[8][4];
#pragma unroll
  for (int a = 0; a < 8; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) o[a][b] = 0.f;
  const int gq = lane >> 2, q2 = (lane & 3) * 2;
  for (int t = 0; t < ntiles; ++t) {
    const int buf = t & 1;
    if (fp8) {
      load_fp8(t_lo + t, buf);
      __syncthreads();
    } else {
      if (t + 1 < ntiles) { issue(t_lo + t + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
      else asm volatile("cp.async.wait_group 0;\n" ::);
      __syncthreads();
    }
    const int any = __syncthreads_or(tid < kTT && S.idx[buf][tid] >= 0);
    if (!any) continue;
    // S = Q · Kᵀ for this warp's 8 tokens
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
    const bf16* kt = S.k[buf] + (size_t)(warp * 8) * kQS;
#pragma unroll
    for (int ks = 0; ks < 16; ks += 2) {
      unsigned b[4];
      tc_ldm4(b, kt + (lane & 7) * kQS + (ks + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8);
      tc_mma(sc, qa[ks], b[0], b[1]);
      tc_mma(sc, qa[ks + 1], b[2], b[3]);
    }
    {
      const int c = warp * 8 + q2;
      S.s[gq * kSS + c] = sc[0] * (1.0f / 16.0f); S.s[gq * kSS + c + 1] = sc[1] * (1.0f / 16.0f);
      S.s[(gq + 8) * kSS + c] = sc[2] * (1.0f / 16.0f); S.s[(gq + 8) * kSS + c + 1] = sc[3] * (1.0f / 16.0f);
    }
    __syncthreads();
    if (warp == 0) {   // lane: row lane / 2, tokens 16·(lane & 1) … + 15
      const int hr = lane >> 1, h0 = (lane & 1) * 16;
      float mt = -INFINITY;
#pragma unroll
      for (int j = 0; j < 16; ++j) if (S.idx[buf][h0 + j] >= 0) mt = fmaxf(mt, S.s[hr * kSS + h0 + j]);
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
      const float mo = S.m[hr], mn = fmaxf(mo, mt);
      const float corr = mo == -INFINITY ? 0.f : __expf(mo - mn);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 16; j += 2) {
        const bool v0 = S.idx[buf][h0 + j] >= 0, v1 = S.idx[buf][h0 + j + 1] >= 0;
        const float p0 = v0 ? __expf(S.s[hr * kSS + h0 + j] - mn) : 0.f, p1 = v1 ? __expf(S.s[hr * kSS + h0 + j + 1] - mn) : 0.f;
        sum += p0 + p1;
        *reinterpret_cast<__nv_bfloat162*>(S.p + hr * kPS + h0 + j) = __floats2bfloat162_rn(p0, p1);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      __syncwarp();
      if ((lane & 1) == 0) { S.l[hr] = S.l[hr] * corr + sum; S.m[hr] = mn; S.corr[hr] = corr; }
    }
    __syncthreads();
    const float c0 = S.corr[gq], c1 = S.corr[gq + 8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1; }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned pa[4];
      tc_ldm4(pa, S.p + (lane & 15) * kPS + ks * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        unsigned b[4];
        tc_ldm4t(b, S.v[buf] + (size_t)(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kQS + warp * 64 + np * 16 + (lane >> 4) * 8);
        tc_mma(o[np * 2], pa, b[0], b[1]);
        tc_mma(o[np * 2 + 1], pa, b[2], b[3]);
      }
    }
    __syncthreads();   // the buffer is refilled by the issue two tiles on, S / P by the next tile
  }
  if (splits > 1) {   // partial: per (row, kv head, split) m[16], l[16], o[16][256] (unnormalised)
    float* pp = part + (((size_t)r * kQsaKvHeads + g) * splits + blockIdx.z) * (32 + 16 * D);
    if (tid < 16) { pp[tid] = S.m[tid]; pp[16 + tid] = S.l[tid]; }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int d = warp * 64 + nt * 8 + q2;
        pp[32 + (size_t)(gq + hh * 8) * D + d] = o[nt][hh * 2];
        pp[32 + (size_t)(gq + hh * 8) * D + d + 1] = o[nt][hh * 2 + 1];
      }
    return;
  }
  // out = bf16(bf16(o / l) · sigmoid(gate)) for the HPK real heads
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int hr = gq + hh * 8;
    if (hr >= HPK) continue;
    const float L = S.l[hr], inv = L > 0.f ? 1.0f / L : 0.f;
    const int h = g * HPK + hr;
    const bf16* gate = proj + (size_t)r * ld + (size_t)h * 2 * D + D;
    bf16* dst = out + ((size_t)r * QH + h) * D;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int d = warp * 64 + nt * 8 + q2;
      const float a0 = rb(o[nt][hh * 2] * inv), a1 = rb(o[nt][hh * 2 + 1] * inv);
      const float g0 = __bfloat162float(gate[d]), g1 = __bfloat162float(gate[d + 1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + d) = __floats2bfloat162_rn(a0 * (1.0f / (1.0f + __expf(-g0))), a1 * (1.0f / (1.0f + __expf(-g1))));
    }
  }
}
// ---- attention, several query rows per block (prefill chunks of one sequence) ---------------------------------------------------------
// qsa_attn_tc_kernel runs one block per (row, kv head): the 12 query heads fill 12 of the 16 mma rows, every row gathers its 2,051 K / V
//   rows on its own, and one warp runs the softmax while the others wait — nsys 2026-10-30: 246 ms of a 16K-token prefill (1.51 s of
//   kernels), 1.01 s of a 64K one (6.0 s), ~40 TFLOP/s. Consecutive rows of a chunk select mostly the same groups, so here a block takes
//   kMrRows rows (48 mma rows = 3 m16 tiles) and walks the union of their selected groups once:
//   qsa_union_kernel  per row group: the selected groups of its rows (group = position / 4 of every idx entry) in a bitmap → the sorted
//                     union list and, per union group, the bit mask of the rows that selected it. Token t of group G belongs to row ρ's
//                     selection iff ρ's bit is set and t ≤ pos_ρ — the same set as the row's idx (selected groups are complete groups,
//                     the open group and the dense rows' groups end at pos).
//   qsa_attn_mr_kernel block = (row group, kv head), 6 warps = (m16 tile, half of the 256 output dims); 32 tokens (8 union groups) per tile,
//                     K / V gathered with cp.async (double buffered, tokens past the last row zero-filled), S = Q·Kᵀ with Q fragments in
//                     registers (both warps of an m tile compute the same S), masked, online softmax in registers (FA2 layout: the S
//                     accumulators become the P operand), O += P·V for the warp's 128 dims. Same math as the per-row kernel; the fp32
//                     sums run in another order and P is rounded to bf16 against another running max.
constexpr int kMrTT = 32, kMrG = kMrTT / kQsaRatio;          // tokens / groups per tile
template <int QH> struct MrCfg;
template <> struct MrCfg<24> {
  static constexpr int Hpk = 12, Rows = 4, M = 48, Threads = 192, Cap = 4 * (kQsaTopBlocks + 1);
};
template <> struct MrCfg<16> {
  static constexpr int Hpk = 8, Rows = 8, M = 64, Threads = 256, Cap = 8 * (kQsaTopBlocks + 1);
};
constexpr int kMrRows = 4, kMrCap = 4 * (kQsaTopBlocks + 1);   // workspace sizing invariant: Rows * 513 per Rows rows

template <int M>
struct MrSmem {
  bf16 k[2][kMrTT * kQS];
  bf16 v[2][kMrTT * kQS];
  int grp[2][kMrG];
  unsigned msk[2][kMrG];
  float sx[M / 16][16][kMrTT + 4];   // S of an m tile: each warp of the pair computes half of the tile's tokens and reads the other half
};
static_assert(sizeof(bf16) * MrCfg<24>::M * kQS <= sizeof(bf16) * 2 * kMrTT * kQS * 2, "Q staging fits the K / V buffers (24)");
static_assert(sizeof(bf16) * MrCfg<16>::M * kQS <= sizeof(bf16) * 2 * kMrTT * kQS * 2, "Q staging fits the K / V buffers (16)");

// block = row group (rows r0 .. r0 + Rows − 1 of one sequence); dynamic smem: bitmap + prefix (2 · W words) + masks (Cap words)
template <int Rows, int Cap>
__global__ void __launch_bounds__(256) qsa_union_kernel(const QsaRow* __restrict__ rows, int n, const int32_t* __restrict__ idx, int W,
                                                        int32_t* __restrict__ ulist, uint8_t* __restrict__ umask, int32_t* __restrict__ ucnt) {
  extern __shared__ unsigned un_sm[];
  unsigned* bm = un_sm;
  unsigned* pre = un_sm + W;
  unsigned* ms = un_sm + 2 * W;
  __shared__ unsigned wsum[8];
  const int rg = blockIdx.x, r0 = rg * Rows, nr = min(Rows, n - r0), tid = threadIdx.x;
  for (int w = tid; w < W; w += blockDim.x) bm[w] = 0u;
  for (int i = tid; i < Cap; i += blockDim.x) ms[i] = 0u;
  __syncthreads();
  for (int i = tid; i < nr * kQsaSel; i += blockDim.x) {
    const int p = idx[(size_t)(r0 + i / kQsaSel) * kQsaSel + i % kQsaSel];
    if (p >= 0) { const int G = p / kQsaRatio; atomicOr(&bm[G >> 5], 1u << (G & 31)); }
  }
  __syncthreads();
  const int per = (W + blockDim.x - 1) / blockDim.x, w0 = tid * per, w1 = min(W, w0 + per);
  unsigned run = 0;
  for (int w = w0; w < w1; ++w) run += __popc(bm[w]);
  unsigned inc = run;
  const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
  if (lane == 31) wsum[warp] = inc;
  __syncthreads();
  unsigned base = 0;
  for (int k = 0; k < warp; ++k) base += wsum[k];
  unsigned acc = base + inc - run;
  for (int w = w0; w < w1; ++w) { pre[w] = acc; acc += __popc(bm[w]); }
  __syncthreads();
  if (tid == blockDim.x - 1) ucnt[rg] = (int)acc;
  int32_t* ul = ulist + (size_t)rg * Cap;
  for (int w = tid; w < W; w += blockDim.x) {
    unsigned b = bm[w], k = pre[w];
    while (b) { const int bit = __ffs(b) - 1; b &= b - 1; ul[k++] = w * 32 + bit; }
  }
  for (int i = tid; i < nr * kQsaSel; i += blockDim.x) {
    const int p = idx[(size_t)(r0 + i / kQsaSel) * kQsaSel + i % kQsaSel];
    if (p < 0) continue;
    const int G = p / kQsaRatio, w = G >> 5;
    const unsigned rank = pre[w] + __popc(bm[w] & ((1u << (G & 31)) - 1u));
    atomicOr(&ms[rank], 1u << (i / kQsaSel));
  }
  __syncthreads();
  const int cnt = (int)(pre[W - 1] + __popc(bm[W - 1]));
  for (int i = tid; i < cnt; i += blockDim.x) umask[(size_t)rg * Cap + i] = (uint8_t)ms[i];
}

template <int QH>
__global__ void __launch_bounds__(MrCfg<QH>::Threads, 1) qsa_attn_mr_kernel(const QsaRow* __restrict__ rows, int n, const bf16* __restrict__ q,
                                                                            const bf16* __restrict__ proj, int ld, const int32_t* __restrict__ ulist,
                                                                            const uint8_t* __restrict__ umask, const int32_t* __restrict__ ucnt,
                                                                            bf16* __restrict__ out) {
  using Cfg = MrCfg<QH>;
  extern __shared__ __align__(16) unsigned char mr_raw[];
  MrSmem<Cfg::M>& S = *reinterpret_cast<MrSmem<Cfg::M>*>(mr_raw);
  const int rg = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = rg * Cfg::Rows, nr = min(Cfg::Rows, n - r0);
  const int mt = warp >> 1, dh = warp & 1;
  const QsaRow row0 = rows[r0];
  int pos[Cfg::Rows];
  int maxpos = 0;
#pragma unroll
  for (int i = 0; i < Cfg::Rows; ++i) { pos[i] = i < nr ? rows[r0 + i].pos : -1; maxpos = max(maxpos, pos[i]); }
  const bool fp8 = row0.c.k_fp8 != nullptr;
  const bf16* kb = fp8 ? nullptr : row0.c.k + (size_t)g * D;
  const bf16* vb = fp8 ? nullptr : row0.c.v + (size_t)g * D;
  const uint8_t* kb8 = fp8 ? row0.c.k_fp8 + (size_t)g * kQsaFp8HeadBytes : nullptr;
  const uint8_t* vb8 = fp8 ? row0.c.v_fp8 + (size_t)g * kQsaFp8HeadBytes : nullptr;
  bf16* qs = &S.k[0][0];
  for (int i = tid; i < Cfg::M * (D / 8); i += Cfg::Threads) {
    const int f = i / (D / 8), c = (i % (D / 8)) * 8, rho = f / Cfg::Hpk, h = f % Cfg::Hpk;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (rho < nr) v = *reinterpret_cast<const uint4*>(q + ((size_t)(r0 + rho) * QH + g * Cfg::Hpk + h) * D + c);
    *reinterpret_cast<uint4*>(qs + f * kQS + c) = v;
  }
  __syncthreads();
  unsigned qa[16][4];
#pragma unroll
  for (int ks = 0; ks < 16; ++ks) tc_ldm4(qa[ks], qs + (mt * 16 + (lane & 15)) * kQS + ks * 16 + (lane >> 4) * 8);
  __syncthreads();
  const int cnt = ucnt[rg], ntiles = (cnt + kMrG - 1) / kMrG;
  const int32_t* ul = ulist + (size_t)rg * Cfg::Cap;
  const uint8_t* um = umask + (size_t)rg * Cfg::Cap;
  auto issue = [&](int t, int buf) {
    const int k0 = t * kMrG;
    if (tid < kMrG) { const int k = k0 + tid; S.grp[buf][tid] = k < cnt ? ul[k] : -1; S.msk[buf][tid] = k < cnt ? um[k] : 0u; }
    for (int i = tid; i < kMrTT * 64; i += Cfg::Threads) {
      const int tok = i >> 6, part = (i >> 5) & 1, c = (i & 31) * 8, k = k0 + tok / kQsaRatio;
      const int G = k < cnt ? __ldg(ul + k) : -1, p = G * kQsaRatio + tok % kQsaRatio;
      const bool ok = G >= 0 && p <= maxpos;
      tc_cp16((part ? S.v[buf] : S.k[buf]) + tok * kQS + c, (part ? vb : kb) + (size_t)(ok ? p : 0) * kKvW + c, ok);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  auto load_fp8 = [&](int t, int buf) {
    const int k0 = t * kMrG;
    if (tid < kMrG) { const int k = k0 + tid; S.grp[buf][tid] = k < cnt ? ul[k] : -1; S.msk[buf][tid] = k < cnt ? um[k] : 0u; }
    for (int i = tid; i < kMrTT * 64; i += Cfg::Threads) {
      const int tok = i >> 6, part = (i >> 5) & 1, c8 = i & 31, k = k0 + tok / kQsaRatio;
      const int G = k < cnt ? __ldg(ul + k) : -1, p = G * kQsaRatio + tok % kQsaRatio;
      const bool ok = G >= 0 && p <= maxpos;
      bf16* dst = (part ? S.v[buf] : S.k[buf]) + tok * kQS + c8 * 8;
      if (ok) dequant_fp8_8((part ? vb8 : kb8) + (size_t)p * kQsaFp8RowBytes, c8, dst);
      else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
  };
  const int gq = lane >> 2, tq = lane & 3;
  const int f0 = mt * 16 + gq, f1 = f0 + 8, rho0 = f0 / Cfg::Hpk, rho1 = f1 / Cfg::Hpk;
  const int p0 = pos[rho0], p1 = pos[rho1];
  float o[16][4];
#pragma unroll
  for (int a = 0; a < 16; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) o[a][b] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  if (!fp8 && ntiles > 0) issue(0, 0);
  for (int t = 0; t < ntiles; ++t) {
    const int buf = t & 1;
    if (fp8) {
      load_fp8(t, buf);
      __syncthreads();
    } else {
      if (t + 1 < ntiles) { issue(t + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
      else asm volatile("cp.async.wait_group 0;\n" ::);
      __syncthreads();
    }
    float sc[4][4];
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int nt = dh * 2 + h2;
#pragma unroll
      for (int c = 0; c < 4; ++c) sc[nt][c] = 0.f;
      const bf16* kt = S.k[buf] + (size_t)(nt * 8) * kQS;
#pragma unroll
      for (int ks = 0; ks < 16; ks += 2) {
        unsigned b[4];
        tc_ldm4(b, kt + (lane & 7) * kQS + (ks + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8);
        tc_mma(sc[nt], qa[ks], b[0], b[1]);
        tc_mma(sc[nt], qa[ks + 1], b[2], b[3]);
      }
      *reinterpret_cast<float2*>(&S.sx[mt][gq][nt * 8 + tq * 2]) = make_float2(sc[nt][0], sc[nt][1]);
      *reinterpret_cast<float2*>(&S.sx[mt][gq + 8][nt * 8 + tq * 2]) = make_float2(sc[nt][2], sc[nt][3]);
    }
    asm volatile("bar.sync %0, %1;\n" ::"r"(1 + mt), "r"(64));
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int nt = (1 - dh) * 2 + h2;
      const float2 u = *reinterpret_cast<const float2*>(&S.sx[mt][gq][nt * 8 + tq * 2]);
      const float2 w = *reinterpret_cast<const float2*>(&S.sx[mt][gq + 8][nt * 8 + tq * 2]);
      sc[nt][0] = u.x; sc[nt][1] = u.y; sc[nt][2] = w.x; sc[nt][3] = w.y;
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = nt * 8 + tq * 2, j = c / kQsaRatio, G = S.grp[buf][j];
      const unsigned mk = S.msk[buf][j];
      const int tok = G * kQsaRatio + (c % kQsaRatio);
      const bool a0 = G >= 0 && ((mk >> rho0) & 1u) && tok <= p0, a1 = G >= 0 && ((mk >> rho0) & 1u) && tok + 1 <= p0;
      const bool b0 = G >= 0 && ((mk >> rho1) & 1u) && tok <= p1, b1 = G >= 0 && ((mk >> rho1) & 1u) && tok + 1 <= p1;
      sc[nt][0] = a0 ? sc[nt][0] * (1.0f / 16.0f) : -INFINITY; sc[nt][1] = a1 ? sc[nt][1] * (1.0f / 16.0f) : -INFINITY;
      sc[nt][2] = b0 ? sc[nt][2] * (1.0f / 16.0f) : -INFINITY; sc[nt][3] = b1 ? sc[nt][3] * (1.0f / 16.0f) : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1])); mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    const float c0 = m0 == -INFINITY ? 0.f : __expf(m0 - n0), c1 = m1 == -INFINITY ? 0.f : __expf(m1 - n1);
    m0 = n0; m1 = n1;
    l0 *= c0; l1 *= c1;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1; }
    unsigned pa[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float e0 = sc[nt][0] == -INFINITY ? 0.f : __expf(sc[nt][0] - n0), e1 = sc[nt][1] == -INFINITY ? 0.f : __expf(sc[nt][1] - n0);
      const float e2 = sc[nt][2] == -INFINITY ? 0.f : __expf(sc[nt][2] - n1), e3 = sc[nt][3] == -INFINITY ? 0.f : __expf(sc[nt][3] - n1);
      l0 += e0 + e1; l1 += e2 + e3;
      const __nv_bfloat162 x01 = __floats2bfloat162_rn(e0, e1), x23 = __floats2bfloat162_rn(e2, e3);
      pa[nt >> 1][(nt & 1) * 2] = *reinterpret_cast<const unsigned*>(&x01);
      pa[nt >> 1][(nt & 1) * 2 + 1] = *reinterpret_cast<const unsigned*>(&x23);
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        unsigned b[4];
        tc_ldm4t(b, S.v[buf] + (size_t)(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kQS + dh * 128 + np * 16 + (lane >> 4) * 8);
        tc_mma(o[np * 2], pa[ks], b[0], b[1]);
        tc_mma(o[np * 2 + 1], pa[ks], b[2], b[3]);
      }
    }
    __syncthreads();
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int f = hh ? f1 : f0, rho = f / Cfg::Hpk;
    if (rho >= nr) continue;
    const float L = hh ? l1 : l0, inv = L > 0.f ? 1.0f / L : 0.f;
    const int h = g * Cfg::Hpk + f % Cfg::Hpk, r = r0 + rho;
    const bf16* gate = proj + (size_t)r * ld + (size_t)h * 2 * D + D;
    bf16* dst = out + ((size_t)r * QH + h) * D;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = dh * 128 + nt * 8 + tq * 2;
      const float a0 = rb(o[nt][hh * 2] * inv), a1 = rb(o[nt][hh * 2 + 1] * inv);
      const float g0 = __bfloat162float(gate[d]), g1 = __bfloat162float(gate[d + 1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + d) = __floats2bfloat162_rn(a0 * (1.0f / (1.0f + __expf(-g0))), a1 * (1.0f / (1.0f + __expf(-g1))));
    }
  }
}

// combine of the split-KV partials, splits in order: block = (row, head), 128 threads x float2 (256 dims), shared active-split compaction (STACK:0).
template <int QH>
__global__ void __launch_bounds__(128, 6) qsa_attn_combine_kernel(const float* __restrict__ part, int splits, const bf16* __restrict__ proj, int ld, bf16* __restrict__ out) {
  pdl_trigger();
  pdl_wait();
  constexpr int HPK = QH / kQsaKvHeads;
  constexpr size_t kStride = 32 + 16 * D;
  const int r = blockIdx.x, h = blockIdx.y, g = h / HPK, hr = h % HPK;
  const float* base = part + ((size_t)r * kQsaKvHeads + g) * splits * kStride;
  __shared__ int s_act[32];
  __shared__ float s_mv[32];
  __shared__ float s_w[32];
  __shared__ int s_nact;
  __shared__ float s_inv;
  if (threadIdx.x == 0) {
    float M = -INFINITY;
    int n_act = 0;
    const int nsp = min(splits, 32);
    for (int s2 = 0; s2 < nsp; ++s2) {
      const float mv = base[(size_t)s2 * kStride + hr];
      if (mv != -INFINITY) {
        s_act[n_act] = s2;
        s_mv[n_act] = mv;
        ++n_act;
        M = fmaxf(M, mv);
      }
    }
    float L = 0.f;
    for (int i = 0; i < n_act; ++i) {
      const int s2 = s_act[i];
      const float wi = __expf(s_mv[i] - M);
      s_w[i] = wi;
      L += base[(size_t)s2 * kStride + 16 + hr] * wi;
    }
    s_nact = n_act;
    s_inv = L > 0.f ? 1.0f / L : 0.f;
  }
  __syncthreads();
  const int n_act = s_nact;
  const float inv = s_inv;
  const int d = threadIdx.x * 2;
  float o0 = 0.f, o1 = 0.f;
  for (int i = 0; i < n_act; ++i) {
    const float2 fv = *reinterpret_cast<const float2*>(base + (size_t)s_act[i] * kStride + 32 + (size_t)hr * D + d);
    const float wi = s_w[i];
    o0 = fmaf(fv.x, wi, o0);
    o1 = fmaf(fv.y, wi, o1);
  }
  const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(proj + (size_t)r * ld + (size_t)h * 2 * D + D + d));
  const float a0 = rb(o0 * inv), a1 = rb(o1 * inv);
  *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)r * QH + h) * D + d) =
      __floats2bfloat162_rn(a0 * (1.0f / (1.0f + __expf(-gt.x))), a1 * (1.0f / (1.0f + __expf(-gt.y))));
}

}  // namespace

void qsa_rope_tables(float theta, const int* section, bool interleaved, float* inv_freq_dev, int32_t* axis_dev, cudaStream_t st) {
  float inv[R2];
  int32_t ax[R2];
  for (int i = 0; i < R2; ++i) {
    inv[i] = 1.0f / powf(theta, (float)(2 * i) / (float)kQsaRot);
    if (interleaved) ax[i] = (i % 3 == 1 && i < 3 * section[1]) ? 1 : (i % 3 == 2 && i < 3 * section[2]) ? 2 : 0;
    else ax[i] = i < section[0] ? 0 : i < section[0] + section[1] ? 1 : 2;
  }
  CUDA_CHECK(cudaMemcpyAsync(inv_freq_dev, inv, sizeof inv, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(axis_dev, ax, sizeof ax, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));  // the host arrays are on this stack frame
}

void qsa_prep(const QsaWeights& w, const QsaRope& rope, const QsaRow* rows, int n, const bf16* proj, int ld, bf16* q, bf16* iq, cudaStream_t st) {
  if (n <= 0) return;
  if (w.n_heads == 16) {
    HIVE_CHECK(ld >= QsaGeom<16>::kProjWidth && ld % 2 == 0, "qsa_prep: projection row stride");
    launch_pdl(qsa_prep_kernel<16>, dim3(n), dim3(256), 0, st, w, rope, rows, proj, ld, q, iq);
  } else {
    HIVE_CHECK(w.n_heads == 24 && ld >= QsaGeom<24>::kProjWidth && ld % 2 == 0, "qsa_prep: projection row stride");
    launch_pdl(qsa_prep_kernel<24>, dim3(n), dim3(256), 0, st, w, rope, rows, proj, ld, q, iq);
  }
  CUDA_CHECK(cudaGetLastError());
  launch_pdl(qsa_compress_kernel, dim3((n + 7) / 8), dim3(256), 0, st, w, rope, rows, n);
  CUDA_CHECK(cudaGetLastError());
}

size_t qsa_select_ws_bytes(int n, int ctx) { return sel_layout(std::max(n, 1), ctx).total; }

void qsa_select(const QsaRow* rows, int n, int max_pos, const bf16* iq, int32_t* idx, void* ws, size_t ws_bytes, cudaStream_t st, int ctx_cap, bool one_seq) {
  if (n <= 0) return;
  const int ctx = std::max(max_pos + 1, ctx_cap);
  int nb = n;
  while (nb > 1 && sel_layout(nb, ctx).total > ws_bytes) nb = std::max(1, std::min(nb - 1, (int)((double)nb * ws_bytes / sel_layout(nb, ctx).total)));
  SelLayout L = sel_layout(nb, ctx);
  if (L.total > ws_bytes && L.topk_ws_bytes > 0) {
    L.topk_ws_bytes = 0;
    L.total = L.topk_ws + 256;
  }
  HIVE_CHECK(L.total <= ws_bytes, "qsa_select: workspace below qsa_select_ws_bytes(1, ctx)");
  uint8_t* w8 = static_cast<uint8_t*>(ws);
  float* score = reinterpret_cast<float*>(w8 + L.score);
  int32_t* trows = reinterpret_cast<int32_t*>(w8 + L.trows);
  int32_t* top = reinterpret_cast<int32_t*>(w8 + L.top);
  // Scoring is launched when some row sees more than 512 groups — or always under a context cap (ctx_cap > 0: the launches are being
  //   captured into a CUDA graph that is replayed at later positions up to the cap). 2026-11-11: the MTP draft chain is one graph keyed by
  //   its LAST step (qwen_mtp.cpp: scoring / context bucket of position p + k − 1), while each step called this with its own max_pos; a chain
  //   captured across the 2,048-token boundary (first steps ≤ 2050, last ≥ 2051) therefore held those steps without the visible / score /
  //   top-k launches, and every later replay of the key (positions up to the bucket) ran qsa_expand_kernel on rows with V > 512 over a
  //   `top` nobody had written for them (stale ids or score bits of another call → wrong groups, possibly positions outside the cache).
  //   With the launches always in such a graph, rows with V ≤ 512 are unchanged: qsa_visible_kernel gives them T = 0, the score kernels
  //   skip them, topk_select reads no key for T = 0, and qsa_expand_kernel takes its dense branch without reading `top`.
  const bool scoring = ctx_cap > 0 || (max_pos + 1) / kQsaRatio > kQsaTopBlocks;  // otherwise every row is dense
  for (int r0 = 0; r0 < n; r0 += nb) {
    const int m = std::min(nb, n - r0);
    if (scoring) {
      launch_pdl(qsa_visible_kernel, dim3((m + 255) / 256), dim3(256), 0, st, rows, r0, m, trows);
      // groups per block: 1024, or 32 for calls of ≤ 8 rows (decode / verify: one row tile — 16 blocks at 64K context with 1024; 128 still
      //   left 122 µs per call, a warp walking 16 groups back to back — nsys 2026-10-10)
      const int sch = m <= kScoreRows ? 128 : kScoreChunk;
      // HIVE_QWEN_QSA_TC also moves the scoring of prefill calls (> 64 rows of one sequence) to tensor cores
      static const bool tc = !(getenv("HIVE_QWEN_QSA_TC") && strcmp(getenv("HIVE_QWEN_QSA_TC"), "0") == 0);
      static const bool dec_v2 = [] { const char* v = getenv("HIVE_QWEN_QSA_DEC_V2"); return !(v && *v && atoi(v) == 0); }();
      if (tc && one_seq && n > 64) {   // prefill chunks only — on verify rows (4 of the 16 rows used) the tensor-core scorer made the
        //   64K-context decode slower (hived TPOT 19.2 → 33.6 ms, 2026-10-10)
        const int ch = kScChunk;
        launch_pdl(qsa_score_tc_kernel, dim3((m + kScR - 1) / kScR, (L.Gs + ch - 1) / ch), dim3(128), 0, st, rows, r0, m, iq, score, L.Gs, ch);
      } else if (one_seq && m <= kScoreRows) {
        if (dec_v2) {
          const int ch = std::max(kSdG, std::min(512, (((L.Gs + 191) / 192) + kSdG - 1) / kSdG * kSdG));
          const int nb_g = (L.Gs + ch - 1) / ch;
          if (m <= 4) launch_pdl(qsa_score_dec_v2_kernel<false>, dim3(nb_g), dim3(128), 0, st, rows, r0, m, iq, score, L.Gs, ch);
          else launch_pdl(qsa_score_dec_v2_kernel<true>, dim3(nb_g), dim3(128), 0, st, rows, r0, m, iq, score, L.Gs, ch);
        } else {
          launch_pdl(qsa_score_dec_kernel, dim3((L.Gs + kSdG - 1) / kSdG), dim3(128), 0, st, rows, r0, m, iq, score, L.Gs);
        }
      } else if (dec_v2 && m <= 64) {
        const int nx = (m + kScoreRows - 1) / kScoreRows;
        const int ny_tgt = std::max(1, 256 / nx);
        const int ch = std::max(kSdG, std::min(512, (((L.Gs + ny_tgt - 1) / ny_tgt) + kSdG - 1) / kSdG * kSdG));
        launch_pdl(qsa_score_multi_tc_kernel, dim3(nx, (L.Gs + ch - 1) / ch), dim3(128), 0, st, rows, r0, m, iq, score, L.Gs, ch);
      } else {
        launch_pdl(qsa_score_kernel, dim3(dim3((m + kScoreRows - 1) / kScoreRows, (L.Gs + sch - 1) / sch)), dim3(256), 0, st, rows, r0, m, iq, score, L.Gs, sch);
      }
      CUDA_CHECK(cudaGetLastError());
      hive::k::topk_select_rows_t_ws(score, m, trows, L.Gs, kQsaTopBlocks, L.Gs, top, kQsaTopBlocks,
                                     L.topk_ws_bytes ? (w8 + L.topk_ws) : nullptr, L.topk_ws_bytes, st);
      CUDA_CHECK(cudaGetLastError());
    }
    launch_pdl(qsa_expand_kernel, dim3(m), dim3(256), 0, st, rows, r0, m, top, idx);
    CUDA_CHECK(cudaGetLastError());
  }
}

void qsa_attention(const QsaRow* rows, int n, const bf16* q, const bf16* proj, int ld, const int32_t* idx, bf16* out, cudaStream_t st, int n_heads) {
  if (n <= 0) return;
  static const bool tc = !(getenv("HIVE_QWEN_QSA_TC") && strcmp(getenv("HIVE_QWEN_QSA_TC"), "0") == 0);
  if (n_heads == 16) {
    if (tc && n > 64) {
      static bool attr16 = false;
      if (!attr16) { CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_tc_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(TcSmem))); attr16 = true; }
      qsa_attn_tc_kernel<16><<<dim3(n, kQsaKvHeads, 1), 128, sizeof(TcSmem), st>>>(rows, q, proj, ld, idx, out, 1, nullptr);
    } else {
      launch_pdl(qsa_attn_kernel<16>, dim3(dim3(n, kQsaKvHeads)), dim3((16 / kQsaKvHeads) * 32), 0, st, rows, q, proj, ld, idx, out);
    }
  } else {
    HIVE_CHECK(n_heads == 24, "qsa_attention: unsupported n_heads");
    if (tc && n > 64) {
      static bool attr24 = false;
      if (!attr24) { CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_tc_kernel<24>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(TcSmem))); attr24 = true; }
      qsa_attn_tc_kernel<24><<<dim3(n, kQsaKvHeads, 1), 128, sizeof(TcSmem), st>>>(rows, q, proj, ld, idx, out, 1, nullptr);
    } else {
      launch_pdl(qsa_attn_kernel<24>, dim3(dim3(n, kQsaKvHeads)), dim3(kAttnThreads), 0, st, rows, q, proj, ld, idx, out);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

// several rows per block (qsa_attn_mr_kernel): ws = union lists [row groups][kMrCap] int32 + masks uint8 + counts
size_t qsa_attention_mr_ws_bytes(int n) {
  const size_t g24 = (size_t)(n + MrCfg<24>::Rows - 1) / MrCfg<24>::Rows;
  const size_t g16 = (size_t)(n + MrCfg<16>::Rows - 1) / MrCfg<16>::Rows;
  const size_t b24 = g24 * MrCfg<24>::Cap * 4 + (g24 * MrCfg<24>::Cap + 255) / 256 * 256 + g24 * 4 + 256;
  const size_t b16 = g16 * MrCfg<16>::Cap * 4 + (g16 * MrCfg<16>::Cap + 255) / 256 * 256 + g16 * 4 + 256;
  return std::max(b24, b16);
}
template <int QH>
bool qsa_attention_mr_impl(const QsaRow* rows, int n, int max_pos, const bf16* q, const bf16* proj, int ld, const int32_t* idx, bf16* out, void* ws,
                           size_t ws_bytes, cudaStream_t st) {
  using Cfg = MrCfg<QH>;
  const int W = max_pos / kQsaRatio / 32 + 1;
  const size_t un_smem = (size_t)(2 * W + Cfg::Cap) * 4;
  const int ng = (n + Cfg::Rows - 1) / Cfg::Rows;
  const size_t need = (size_t)ng * Cfg::Cap * 4 + ((size_t)ng * Cfg::Cap + 255) / 256 * 256 + (size_t)ng * 4 + 256;
  if (n <= 64 || need > ws_bytes || un_smem > 96 * 1024) return false;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_mr_kernel<QH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(MrSmem<Cfg::M>)));
    CUDA_CHECK(cudaFuncSetAttribute(qsa_union_kernel<Cfg::Rows, Cfg::Cap>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    attr = true;
  }
  uint8_t* w8 = static_cast<uint8_t*>(ws);
  int32_t* ulist = reinterpret_cast<int32_t*>(w8);
  uint8_t* umask = w8 + (size_t)ng * Cfg::Cap * 4;
  int32_t* ucnt = reinterpret_cast<int32_t*>(umask + ((size_t)ng * Cfg::Cap + 255) / 256 * 256);
  qsa_union_kernel<Cfg::Rows, Cfg::Cap><<<ng, 256, un_smem, st>>>(rows, n, idx, W, ulist, umask, ucnt);
  qsa_attn_mr_kernel<QH><<<dim3(ng, kQsaKvHeads), Cfg::Threads, sizeof(MrSmem<Cfg::M>), st>>>(rows, n, q, proj, ld, ulist, umask, ucnt, out);
  CUDA_CHECK(cudaGetLastError());
  return true;
}
bool qsa_attention_mr(const QsaRow* rows, int n, int max_pos, const bf16* q, const bf16* proj, int ld, const int32_t* idx, bf16* out, void* ws,
                      size_t ws_bytes, cudaStream_t st, int n_heads) {
  static const bool on = !(getenv("HIVE_QWEN_QSA_MR") && atoi(getenv("HIVE_QWEN_QSA_MR")) == 0);
  if (!on) return false;
  if (n_heads == 16) return qsa_attention_mr_impl<16>(rows, n, max_pos, q, proj, ld, idx, out, ws, ws_bytes, st);
  if (n_heads == 24) return qsa_attention_mr_impl<24>(rows, n, max_pos, q, proj, ld, idx, out, ws, ws_bytes, st);
  return false;
}

size_t qsa_attention_split_ws_bytes(int n, int splits) { return (size_t)n * kQsaKvHeads * splits * (32 + 16 * D) * 4; }

void qsa_attention_split(const QsaRow* rows, int n, const bf16* q, const bf16* proj, int ld, const int32_t* idx, bf16* out, int splits, void* ws,
                         cudaStream_t st, int n_heads) {
  if (n <= 0) return;
  HIVE_CHECK(splits >= 2 && splits <= 32, "qsa_attention_split: splits");
  if (n_heads == 16) {
    static bool attr16 = false;
    if (!attr16) { CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_tc_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(TcSmem))); attr16 = true; }
    launch_pdl(qsa_attn_tc_kernel<16>, dim3(n, kQsaKvHeads, splits), dim3(128), sizeof(TcSmem), st, rows, q, proj, ld, idx, out, splits, static_cast<float*>(ws));
    launch_pdl(qsa_attn_combine_kernel<16>, dim3(n, 16), dim3(128), 0, st, static_cast<const float*>(ws), splits, proj, ld, out);
  } else {
    HIVE_CHECK(n_heads == 24, "qsa_attention_split: unsupported n_heads");
    static bool attr24 = false;
    if (!attr24) { CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_tc_kernel<24>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(TcSmem))); attr24 = true; }
    launch_pdl(qsa_attn_tc_kernel<24>, dim3(n, kQsaKvHeads, splits), dim3(128), sizeof(TcSmem), st, rows, q, proj, ld, idx, out, splits, static_cast<float*>(ws));
    launch_pdl(qsa_attn_combine_kernel<24>, dim3(n, 24), dim3(128), 0, st, static_cast<const float*>(ws), splits, proj, ld, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::qwen
