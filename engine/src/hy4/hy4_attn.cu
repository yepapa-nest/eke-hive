// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash attention kernels:
//   1. Compressed Lightning Indexer (4:1 FP32 gated softmax pooling + group M-RoPE + radix top-k selection)
//   2. Absorbed Gated MLA with Learnable Attention Sinks (Sparse, SWA ring, batched decode, DFly2 draft)
//   3. Linear, ring, and batched KV cache write kernels.
#include "hive/hy4/hy4_attn.h"
#include "hive/hy4/hy4_kv.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "hy4_mma.cuh"

#include <cub/cub.cuh>

#include "hive/common.h"

namespace hive::hy4 {

namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 16;
constexpr int kIdxPool = 4;
constexpr int kKvLat = 512;
constexpr int kRopeDim = 64;

constexpr int kMlaHeadsPerBlk = 8;
constexpr int kMlaTileK = 8;
constexpr int kMaxSplits = 48;
static_assert(kMaxSplits <= 64, "fused split-k merge covers up to 64 splits per warp");
constexpr int kMaxSplitSlots = 4096;  // <= 8 MiB static scratch (4096 * 512 * 4 B)

constexpr int kMaxSelRows = 32;
constexpr int kMaxSelChunksPerRow = 32;
constexpr int kMaxSelChunkSlots = 512;
constexpr int kMaxSelBudget = 1024;

constexpr float kLog2E = 1.4426950408889634f;
[[maybe_unused]] constexpr float kLn2 = 0.6931471805599453f;

#include "hy4_mla_flash.cuh"

__device__ __forceinline__ void pdl_wait() { pdl::wait(); }
__device__ __forceinline__ void pdl_trigger() { pdl::trigger(); }

template <class... KArgs, class... Args>
void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
  pdl::launch(kern, grid, block, smem, st, std::forward<Args>(args)...);
}

inline int hy4_sm_count() {
  static const int sms = [] {
    int dev = 0, v = 188;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      int attr = 0;
      if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) v = attr;
    }
    return v;
  }();
  return sms;
}

inline bool stream_capturing(cudaStream_t st) {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone;
}

__device__ __forceinline__ float hy4_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ldcg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float4 ldcg_f32x4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ldcg_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ int32_t ldcg_s32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// =================================================================================================
// 1. Compressed Indexer: 4:1 FP32 gated softmax pooling + RMSNorm + trailing-64 group M-RoPE
// =================================================================================================
// One block of 128 threads per complete group g in [g_start, g_end).
template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(128) indexer_pool_groups_k(const bf16* __restrict__ ring_tok_k,
                                                             const bf16* __restrict__ cur_tok_k, int cur_pos0, int cur_len, int ring_cap,
                                                             const float* __restrict__ kv_proj,
                                                             const float* __restrict__ kg_proj,
                                                             const float* __restrict__ ape,
                                                             const float* __restrict__ key_norm,
                                                             const int32_t* __restrict__ pos_3d_cache,
                                                             int g_start, float rms_eps, float rope_theta,
                                                             int sec1, int sec2,
                                                             uint8_t* __restrict__ grp_k_cache, const float2* coefficients, int coeff_group0) {
  pdl_wait();
  const int g = g_start + static_cast<int>(blockIdx.x);
  const int d = threadIdx.x;  // 0..127

  __shared__ float s_tok[kIdxPool][kIdxDim];
  __shared__ float s_pool[kIdxDim];
  __shared__ float s_red[4];

#pragma unroll
  for (int r = 0; r < kIdxPool; ++r) {
    const int t = g * kIdxPool + r;
    const bool current = cur_tok_k && t >= cur_pos0 && t - cur_pos0 < cur_len;
    const bf16* src = current ? cur_tok_k + (size_t)(t - cur_pos0) * kIdxDim
                             : ring_tok_k + (size_t)(ring_cap ? t % ring_cap : t) * kIdxDim;
    s_tok[r][d] = bf2f(__ldg(src + d));
  }
  __syncthreads();

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float g0 = __ldg(ape + 0 * kIdxDim + d);
  float g1 = __ldg(ape + 1 * kIdxDim + d);
  float g2 = __ldg(ape + 2 * kIdxDim + d);
  float g3 = __ldg(ape + 3 * kIdxDim + d);

  // Vectorized 128-bit weight loads preserving exact ascending k=0..127 FP32 FMA order.
  const float4* kv_row4 = reinterpret_cast<const float4*>(kv_proj + d * kIdxDim);
  const float4* kg_row4 = reinterpret_cast<const float4*>(kg_proj + d * kIdxDim);
  for (int k4 = 0; k4 < kIdxDim / 4; ++k4) {
    const float4 wv4 = __ldg(kv_row4 + k4);
    const float4 wg4 = __ldg(kg_row4 + k4);
    const float wv[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
    const float wg[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
    const int k0 = k4 * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k = k0 + u;
      const float t0 = s_tok[0][k];
      const float t1 = s_tok[1][k];
      const float t2 = s_tok[2][k];
      const float t3 = s_tok[3][k];
      v0 = fmaf(t0, wv[u], v0);
      v1 = fmaf(t1, wv[u], v1);
      v2 = fmaf(t2, wv[u], v2);
      v3 = fmaf(t3, wv[u], v3);
      g0 = fmaf(t0, wg[u], g0);
      g1 = fmaf(t1, wg[u], g1);
      g2 = fmaf(t2, wg[u], g2);
      g3 = fmaf(t3, wg[u], g3);
    }
  }

  const float mx = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
  const float e0 = expf(g0 - mx);
  const float e1 = expf(g1 - mx);
  const float e2 = expf(g2 - mx);
  const float e3 = expf(g3 - mx);
  const float inv_e = 1.0f / (e0 + e1 + e2 + e3);
  const float pooled = (e0 * v0 + e1 * v1 + e2 * v2 + e3 * v3) * inv_e;

  // RMSNorm over 128 channels in FP32, then round to BF16 before RoPE (matches reference).
  float sq = warp_sum(pooled * pooled);
  if ((d & 31) == 0) s_red[d >> 5] = sq;
  __syncthreads();
  const float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(kIdxDim) + rms_eps);
  s_pool[d] = bf2f(f2bf(pooled * inv_rms * __ldg(key_norm + d)));
  __syncthreads();

  float out_val = s_pool[d];
  if (d >= 64) {
    const int local = d - 64;
    const int p = local >> 1;
    int axis = 0;
    if ((p % 3) == 1 && p < sec1 * 3) {
      axis = 1;
    } else if ((p % 3) == 2 && p < sec2 * 3) {
      axis = 2;
    }
    float cs, sn;
    if (coefficients) {
      const float2 v = __ldg(coefficients + static_cast<size_t>(g - coeff_group0) * 32 + p);
      cs = v.x;
      sn = v.y;
    } else {
      const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), (2.0 * static_cast<double>(p)) / 64.0);
      const double angle = static_cast<double>(__ldg(pos_3d_cache + (static_cast<size_t>(g) * kIdxPool) * 3 + axis)) * inv_freq;
      double ds, dc;
      sincos(angle, &ds, &dc);
      cs = static_cast<float>(dc);
      sn = static_cast<float>(ds);
    }
    const float x0 = s_pool[64 + 2 * p];
    const float x1 = s_pool[64 + 2 * p + 1];
    out_val = (local & 1) ? (x1 * cs + x0 * sn) : (x0 * cs - x1 * sn);
  }
  pdl_trigger();
  // Retain the original post-RoPE BF16 rounding boundary before compression.
  store_kv_dim<FMT, true>(grp_k_cache + (size_t)g * hy4_idx_grp_row_bytes(FMT), d, bf2f(f2bf(out_val)));
}

// =================================================================================================
// 2. Compressed Indexer scoring & deterministic radix top-k selection
// =================================================================================================
constexpr int kScoreTileG = 64;

// Grid: (M, ceil(num_groups / kScoreTileG)), 256 threads (8 warps).
// Caches q_rot[m, 16, 128] and scaled head_w[m, 16] in shared memory; each warp scores groups in the tile.
template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256) indexer_score_k(const bf16* __restrict__ q_rot,
                                                       const bf16* __restrict__ head_w,
                                                       const uint8_t* __restrict__ grp_k_cache,
                                                       const int32_t* __restrict__ q_slots_d,
                                                       int num_groups,
                                                       float* __restrict__ scores_scratch_d) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int g_base = static_cast<int>(blockIdx.y) * kScoreTileG;
  const int qg = q_slots_d[m] / kIdxPool;

  __shared__ float s_q[kIdxHeads][kIdxDim];
  __shared__ float s_hw[kIdxHeads];

  // Cooperative load of q_rot[m] (16 * 128 = 2048 elements = 8 per thread).
  const bf16* qm = q_rot + m * (kIdxHeads * kIdxDim);
  for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += 256) {
    s_q[i >> 7][i & 127] = bf2f(qm[i]);
  }
  if (threadIdx.x < kIdxHeads) {
    constexpr float kWeightScale = 0.02209708691207961f;  // 1 / sqrt(16 * 128)
    s_hw[threadIdx.x] = bf2f(head_w[m * kIdxHeads + threadIdx.x]) * kWeightScale;
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float* out_row = scores_scratch_d + m * static_cast<size_t>(num_groups);

  for (int off = warp; off < kScoreTileG; off += 8) {
    const int g = g_base + off;
    if (g >= num_groups) break;
    if (g >= qg) {
      if (lane == 0) out_row[g] = -INFINITY;
      continue;
    }

    const uint2 k_raw = load_idx_u2<FMT>(grp_k_cache, (size_t)g, lane);
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
    const float2 kf0 = __bfloat1622float2(k2[0]);
    const float2 kf1 = __bfloat1622float2(k2[1]);

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
      const float* qr = s_q[h] + lane * 4;
      float d = fmaf(qr[0], kf0.x, fmaf(qr[1], kf0.y, fmaf(qr[2], kf1.x, qr[3] * kf1.y)));
      d = warp_sum(d);
      if (lane == 0) total = fmaf(s_hw[h], fmaxf(0.0f, d), total);
    }
    if (lane == 0) out_row[g] = total;
  }
}

// Eight queries share one 32-group key tile. One warp owns each query and
// retains the reference's lane products, XOR reduction, and head FMA order.
constexpr int kScoreQueries = 8, kScoreGroups = 32;
static_assert((kScoreQueries * kIdxHeads + kScoreGroups) * kIdxDim * sizeof(bf16) +
                  kScoreQueries * kIdxHeads * sizeof(float) <= 49152, "indexer shared-memory bound");
template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256) indexer_score_tiled_k(
    const bf16* q_rot, const bf16* head_w, const uint8_t* keys, const int32_t* slots,
    int M, int num_groups, float* scores) {
  __shared__ bf16 sq[kScoreQueries][kIdxHeads][kIdxDim];
  __shared__ __align__(16) bf16 sk[kScoreGroups][kIdxDim];
  __shared__ float sw[kScoreQueries][kIdxHeads];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int m0 = blockIdx.x * kScoreQueries, g0 = blockIdx.y * kScoreGroups;
  for (int i = tid; i < kScoreQueries * kIdxHeads * kIdxDim; i += 256) {
    const int q = i / (kIdxHeads * kIdxDim), d = i % (kIdxHeads * kIdxDim);
    reinterpret_cast<bf16*>(sq)[i] = m0 + q < M ? q_rot[(size_t)(m0 + q) * kIdxHeads * kIdxDim + d] : f2bf(0.f);
  }
  for (int i = tid; i < kScoreGroups * kIdxDim; i += 256) {
    const int g = g0 + i / kIdxDim;
    reinterpret_cast<bf16*>(sk)[i] = g < num_groups ? load_kv_dim<FMT, true>(keys + (size_t)g * hy4_idx_grp_row_bytes(FMT), i % kIdxDim) : f2bf(0.f);
  }
  if (tid < kScoreQueries * kIdxHeads) {
    const int q = tid / kIdxHeads, h = tid % kIdxHeads;
    constexpr float kWeightScale = 0.02209708691207961f;
    sw[q][h] = m0 + q < M ? bf2f(head_w[(size_t)(m0 + q) * kIdxHeads + h]) * kWeightScale : 0.f;
  }
  __syncthreads();
  const int m = m0 + warp;
  if (m >= M) return;  // no block barriers below this point
  const int qg = slots[m] / kIdxPool;
  for (int off = 0; off < kScoreGroups && g0 + off < num_groups; ++off) {
    const int g = g0 + off;
    if (g >= qg) {
      if (lane == 0) scores[(size_t)m * num_groups + g] = -INFINITY;
      continue;
    }
    const uint2 raw = reinterpret_cast<const uint2*>(sk[off])[lane];
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
    float total = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
      const bf16* qr = sq[warp][h] + lane * 4;
      float d = fmaf(bf2f(qr[0]), kf0.x, fmaf(bf2f(qr[1]), kf0.y, fmaf(bf2f(qr[2]), kf1.x, bf2f(qr[3]) * kf1.y)));
      d = warp_sum(d);
      if (lane == 0) total = fmaf(sw[warp][h], fmaxf(0.f, d), total);
    }
    if (lane == 0) scores[(size_t)m * num_groups + g] = total;
  }
}

// Tensor-core scores. One warp owns one query: its 16 heads are the 16 rows of an m16n8k16 MMA and eight groups are the
// columns, so the 128-dimension dot products of 16 x 8 (head, group) pairs take eight MMAs. Eight queries share one decoded
// 128-group key tile. The keys are the same BF16 values the reference kernel decodes and the BF16 products are exact in FP32;
// only the FP32 accumulation order differs (tensor-core dot products, then a fixed tree over the heads), so scores agree to
// rounding and the selected set can differ only between groups whose scores tie to that rounding.
// Reference cost at depth: one warp per (query, group) pair with 16 shuffle reductions and a key decode per pair. Production log
// 2026-12-03, 134K-token prefill, same 32,768-row chunk at increasing depth: 6.09 s (0-32K) / 7.79 s (32-64K) / 9.46 s (64-98K).
constexpr int kTcQueries = 8, kTcGroups = 128, kTcIdxStride = kIdxDim + 8;
static_assert(kIdxHeads == 16 && kIdxDim == 128, "tensor-core indexer scores: one MMA row per head, eight k16 steps");
static_assert(kTcGroups * kTcIdxStride * sizeof(bf16) <= 49152, "padded TC indexer tile must fit 2 CTAs/SM");
template <Hy4KvFmt FMT, int QPT = kTcQueries>
__global__ void __launch_bounds__(256) indexer_score_tc_k(
    const bf16* __restrict__ q_rot, const bf16* __restrict__ head_w, const uint8_t* __restrict__ keys,
    const int32_t* __restrict__ slots, int M, int num_groups, float* __restrict__ scores) {
  static_assert(QPT == 1 || QPT == 2 || QPT == 4 || QPT == 8, "QPT must divide 8 warps");
  constexpr int WPQ = kTcQueries / QPT;
  pdl_wait();
  // +8 BF16 padding (272 B row stride) eliminates 8-way SMEM bank conflicts on ldmatrix.m8n8.x4.
  __shared__ __align__(16) bf16 sk[kTcGroups][kTcIdxStride];  // 34 KiB
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q_loc = warp / WPQ, g_sub = warp % WPQ;
  const int m = blockIdx.x * QPT + q_loc;
  const int g0 = blockIdx.y * kTcGroups;
  const int qg = (m < M && __ldg(slots + m) > 0) ? (__ldg(slots + m) / kIdxPool) : 0;
  // The tile is decoded only if some query of this block sees it (uniform per block: the barrier below is unconditional).
  int qg_max = 0;
#pragma unroll
  for (int w = 0; w < QPT; ++w) {
    const int mw = blockIdx.x * QPT + w;
    if (mw < M) {
      const int sl = __ldg(slots + mw);
      if (sl > 0) qg_max = max(qg_max, sl / kIdxPool);
    }
  }
  const bool tile_visible = g0 < qg_max;
  if (tile_visible) {
    for (int i = tid; i < kTcGroups * (kIdxDim / 4); i += 256) {
      const int gl = i >> 5;
      const int c4 = i & 31;
      const int g = g0 + gl;
      reinterpret_cast<uint2*>(sk[gl])[c4] =
          (g < num_groups) ? load_idx_u2<FMT>(keys, (size_t)g, c4) : make_uint2(0u, 0u);
    }
  }
  __syncthreads();
  pdl_trigger();
  if (m >= M) return;  // no block barriers below this point
  float* out_row = scores + (size_t)m * num_groups;
  if (!tile_visible || g0 >= qg) {
    for (int i = g_sub * 32 + lane; i < kTcGroups; i += WPQ * 32)
      if (g0 + i < num_groups) out_row[g0 + i] = -INFINITY;
    return;
  }
  const int r = lane >> 2, c = lane & 3;  // MMA fragment coordinates: head rows r and r + 8, column / k pair c
  const bf16* qm = q_rot + (size_t)m * (kIdxHeads * kIdxDim);
  uint32_t a[kIdxDim / 16][4];
#pragma unroll
  for (int s = 0; s < kIdxDim / 16; ++s) {
    a[s][0] = mla_flash::ldg_pair(qm + r * kIdxDim + s * 16 + 2 * c);
    a[s][1] = mla_flash::ldg_pair(qm + (r + 8) * kIdxDim + s * 16 + 2 * c);
    a[s][2] = mla_flash::ldg_pair(qm + r * kIdxDim + s * 16 + 8 + 2 * c);
    a[s][3] = mla_flash::ldg_pair(qm + (r + 8) * kIdxDim + s * 16 + 8 + 2 * c);
  }
  constexpr float kWeightScale = 0.02209708691207961f;  // 1 / sqrt(16 * 128)
  const float w_lo = bf2f(__ldg(head_w + (size_t)m * kIdxHeads + r)) * kWeightScale;
  const float w_hi = bf2f(__ldg(head_w + (size_t)m * kIdxHeads + r + 8)) * kWeightScale;
  const int ld_row_off = (lane & 7) + 8 * (lane >> 4);
  const int ld_col_off = 8 * ((lane >> 3) & 1);
  // Process 16 groups per step via ldmatrix.m8n8.x4 (two m16n8k16 MMAs per load4; bit-identical to 8-group loop).
  for (int o = g_sub; o < kTcGroups / 16; o += WPQ) {
    const int gb = g0 + o * 16;
    if (gb >= num_groups) break;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const int ld_row = o * 16 + ld_row_off;
#pragma unroll
    for (int s = 0; s < kIdxDim / 16; ++s) {
      uint32_t b[4];
      mla_flash::load4<false>(b, &sk[ld_row][s * 16 + ld_col_off]);
      const uint32_t b0[2] = {b[0], b[1]};
      const uint32_t b1[2] = {b[2], b[3]};
      tc::mma(acc0, a[s], b0);
      tc::mma(acc1, a[s], b1);
    }
    // acc0/acc1 = dots of heads (r, r, r + 8, r + 8) with groups (gb + {0,8} + 2c, gb + {0,8} + 2c + 1)
    float p0 = fmaf(w_hi, fmaxf(0.f, acc0[2]), w_lo * fmaxf(0.f, acc0[0]));
    float p1 = fmaf(w_hi, fmaxf(0.f, acc0[3]), w_lo * fmaxf(0.f, acc0[1]));
    float p2 = fmaf(w_hi, fmaxf(0.f, acc1[2]), w_lo * fmaxf(0.f, acc1[0]));
    float p3 = fmaf(w_hi, fmaxf(0.f, acc1[3]), w_lo * fmaxf(0.f, acc1[1]));
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
      p0 += __shfl_xor_sync(0xffffffffu, p0, x);
      p1 += __shfl_xor_sync(0xffffffffu, p1, x);
      p2 += __shfl_xor_sync(0xffffffffu, p2, x);
      p3 += __shfl_xor_sync(0xffffffffu, p3, x);
    }
    if (r == 0) {
      const int g_lo = gb + 2 * c;
      if (g_lo < num_groups) out_row[g_lo] = g_lo < qg ? p0 : -INFINITY;
      if (g_lo + 1 < num_groups) out_row[g_lo + 1] = g_lo + 1 < qg ? p1 : -INFINITY;
      const int g_hi = gb + 8 + 2 * c;
      if (g_hi < num_groups) out_row[g_hi] = g_hi < qg ? p2 : -INFINITY;
      if (g_hi + 1 < num_groups) out_row[g_hi + 1] = g_hi + 1 < qg ? p3 : -INFINITY;
    }
  }
}

__device__ __forceinline__ uint32_t float_order_key(float f) {
  if (isnan(f)) f = -INFINITY;
  if (f == 0.0f) f = 0.0f;
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kSelThreads = 256;
constexpr uint32_t kZeroKey = 0x80000000u;

// Warp-aggregated shared-memory histogram increment (safe under partial-warp masks).
__device__ __forceinline__ void warp_hist_add(uint32_t* hist, bool matched, uint32_t bucket, int tid) {
  const uint32_t act = __activemask();
  const uint32_t m_mask = __ballot_sync(act, matched);
  if (!matched) return;
  const uint32_t peers = __match_any_sync(m_mask, bucket);
  if ((tid & 31) == (__ffs(peers) - 1)) {
    atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
  }
}

// 1-warp parallel descending prefix scan over hist[255..0] with exact zero-threshold early exit.
__device__ __forceinline__ void radix_pick_bucket(const uint32_t* hist, uint32_t prefix, uint32_t krem,
                                                  int shift, bool zero_matches, uint32_t zero_total, int tid,
                                                  uint32_t& s_prefix, uint32_t& s_krem, int& s_done) {
  if (tid < 32) {
    const int b_hi = 255 - tid * 8;
    const int zero_b = static_cast<int>((kZeroKey >> shift) & 255u);
    uint32_t h8[8];
    uint32_t wsum = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t c = hist[b_hi - j];
      if (zero_matches && (b_hi - j) == zero_b) c += zero_total;
      h8[j] = c;
      wsum += c;
    }
    uint32_t pref = wsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, pref, off);
      if (tid >= off) pref += v;
    }
    const uint32_t excl = pref - wsum;
    const bool hit = (excl < krem && krem <= pref) || (tid == 31 && pref < krem);
    if (hit) {
      uint32_t cum = excl;
      int b = b_hi;
      int hit_j = 7;
      for (int j = 0; j < 8; ++j) {
        b = b_hi - j;
        hit_j = j;
        if (cum + h8[j] >= krem) break;
        cum += h8[j];
      }
      s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
      s_krem = krem - cum;
      s_done = 0;
      if (shift > 0 && zero_matches && b == zero_b && zero_total > 0u) {
        const uint32_t non_zero = h8[hit_j] - zero_total;
        if (cum + non_zero < krem) {
          s_prefix = kZeroKey;
          s_krem = krem - (cum + non_zero);
          s_done = 1;
        }
      }
    }
  }
}

__device__ __forceinline__ void emit_group_tokens(int32_t* out, int out_grp, int grp_id, int index_topk) {
  const int o = out_grp * kIdxPool;
  const int tok0 = grp_id * kIdxPool;
  if (o + 3 < index_topk && ((reinterpret_cast<uintptr_t>(out + o) & 15u) == 0u)) {
    *reinterpret_cast<int4*>(out + o) = make_int4(tok0, tok0 + 1, tok0 + 2, tok0 + 3);
  } else {
#pragma unroll
    for (int j = 0; j < kIdxPool; ++j) {
      if (o + j < index_topk) out[o + j] = tok0 + j;
    }
  }
}

// One block per query row m: radix-selects top `group_topk - 1` complete groups in [0, min(qg, num_groups)),
// appends own group `qg`, expands to sorted token slots (<= q_slots[m]), and pads with -1.
__global__ void __launch_bounds__(kSelThreads) indexer_select_expand_k(const float* __restrict__ scores_scratch_d,
                                                                       const int32_t* __restrict__ q_slots_d,
                                                                       int num_groups, int group_topk, int index_topk,
                                                                       int32_t* __restrict__ topk_idx_d,
                                                                       int32_t* __restrict__ topk_cnt_d) {
  pdl_wait();
  using Scan = cub::BlockScan<int, kSelThreads>;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix, s_krem, s_zero_total;
  __shared__ int s_done, s_base_sel, s_base_eq;

  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int slot = __ldg(q_slots_d + m);
  int32_t* out = topk_idx_d + m * static_cast<size_t>(index_topk);

  if (slot < 0) {
    pdl_trigger();
    for (int i = tid; i < index_topk; i += kSelThreads) out[i] = -1;
    if (tid == 0) topk_cnt_d[m] = 0;
    return;
  }

  const int qg = slot / kIdxPool;
  const int n_avail = (qg < num_groups) ? qg : num_groups;
  const int budget = (group_topk > 1) ? (group_topk - 1) : 0;
  const int n_tail = slot - qg * kIdxPool + 1;  // 1..4

  // Fast path: all available complete groups + own group fit within budget (or budget == 0).
  if (budget == 0 || n_avail <= budget) {
    pdl_trigger();
    const int n_hist = (budget == 0) ? 0 : (n_avail * kIdxPool);
    const int cnt = (n_hist + n_tail < index_topk) ? (n_hist + n_tail) : index_topk;
    for (int i = tid; i < index_topk; i += kSelThreads) {
      if (i < n_hist && i < cnt) {
        out[i] = i;
      } else if (i < cnt) {
        out[i] = qg * kIdxPool + (i - n_hist);
      } else {
        out[i] = -1;
      }
    }
    if (tid == 0) topk_cnt_d[m] = cnt;
    return;
  }

  const float* row = scores_scratch_d + m * static_cast<size_t>(num_groups);
  const uintptr_t row_addr = reinterpret_cast<uintptr_t>(row);
  const int head = ((row_addr & 15u) == 0u)
                       ? 0
                       : ((n_avail < static_cast<int>((16u - (row_addr & 15u)) >> 2))
                              ? n_avail
                              : static_cast<int>((16u - (row_addr & 15u)) >> 2));
  const int body_n4 = (n_avail - head) >> 2;
  const int tail_start = head + (body_n4 << 2);
  const float4* row4 = reinterpret_cast<const float4*>(row + head);

  uint32_t prefix = 0;
  uint32_t mask = 0;
  uint32_t krem = static_cast<uint32_t>(budget);
  if (tid == 0) s_zero_total = 0u;

  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
    const bool zero_matches = ((kZeroKey & mask) == prefix);
    uint32_t zero_cnt = 0u;
    auto accum_val = [&](float v) {
      const uint32_t k = float_order_key(v);
      const bool is_z = (k == kZeroKey);
      if (shift == 24 && is_z) ++zero_cnt;
      const bool matched = (!is_z) && ((k & mask) == prefix);
      warp_hist_add(hist, matched, (k >> shift) & 255u, tid);
    };
    if (tid < head) accum_val(__ldg(row + tid));
    for (int i4 = tid; i4 < body_n4; i4 += kSelThreads) {
      const float4 v4 = __ldg(row4 + i4);
      accum_val(v4.x);
      accum_val(v4.y);
      accum_val(v4.z);
      accum_val(v4.w);
    }
    if (tail_start + tid < n_avail) accum_val(__ldg(row + tail_start + tid));
    if (shift == 24) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
      }
      if ((tid & 31) == 0 && zero_cnt > 0u) atomicAdd(&s_zero_total, zero_cnt);
    }
    __syncthreads();
    radix_pick_bucket(hist, prefix, krem, shift, zero_matches, s_zero_total, tid, s_prefix, s_krem, s_done);
    __syncthreads();
    prefix = s_prefix;
    krem = s_krem;
    mask |= (255u << shift);
    if (s_done) break;
  }

  pdl_trigger();
  if (tid == 0) {
    s_base_sel = 0;
    s_base_eq = 0;
  }
  __syncthreads();

  constexpr int kCompStep = kSelThreads * 4;
  for (int base = 0; base < n_avail; base += kCompStep) {
    const int e0 = base + tid * 4;
    int gt[4] = {0, 0, 0, 0};
    int eq[4] = {0, 0, 0, 0};
    if (e0 + 3 < n_avail && (((row_addr + static_cast<size_t>(e0) * sizeof(float)) & 15u) == 0u)) {
      const float4 v4 = __ldg(reinterpret_cast<const float4*>(row + e0));
      const uint32_t k0 = float_order_key(v4.x), k1 = float_order_key(v4.y);
      const uint32_t k2 = float_order_key(v4.z), k3 = float_order_key(v4.w);
      gt[0] = (k0 > prefix); eq[0] = (k0 == prefix);
      gt[1] = (k1 > prefix); eq[1] = (k1 == prefix);
      gt[2] = (k2 > prefix); eq[2] = (k2 == prefix);
      gt[3] = (k3 > prefix); eq[3] = (k3 == prefix);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (e0 + i < n_avail) {
          const uint32_t k = float_order_key(__ldg(row + e0 + i));
          gt[i] = (k > prefix);
          eq[i] = (k == prefix);
        }
      }
    }
    const int my_gt = gt[0] + gt[1] + gt[2] + gt[3];
    const int my_eq = eq[0] + eq[1] + eq[2] + eq[3];
    if (!__syncthreads_or((my_gt | my_eq) != 0)) continue;

    int eq_ex = 0, eq_tot = 0;
    if (__syncthreads_or(my_eq != 0)) {
      Scan(scan_tmp).ExclusiveSum(my_eq, eq_ex, eq_tot);
      __syncthreads();
    }

    int sel[4];
    int eq_run = s_base_eq + eq_ex;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sel[i] = (gt[i] || (eq[i] && static_cast<uint32_t>(eq_run) < krem)) ? 1 : 0;
      eq_run += eq[i];
    }
    const int my_sel = sel[0] + sel[1] + sel[2] + sel[3];
    int sel_ex = 0, sel_tot = 0;
    Scan(scan_tmp).ExclusiveSum(my_sel, sel_ex, sel_tot);

    int out_grp = s_base_sel + sel_ex;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (sel[i]) {
        emit_group_tokens(out, out_grp, e0 + i, index_topk);
        ++out_grp;
      }
    }
    __syncthreads();
    if (tid == 0) {
      s_base_eq += eq_tot;
      s_base_sel += sel_tot;
    }
    __syncthreads();
    if (s_base_sel >= budget) break;
  }

  // Append own group's valid tokens and pad remaining slots with -1.
  const int hist_tokens = budget * kIdxPool;
  const int cnt = (hist_tokens + n_tail < index_topk) ? (hist_tokens + n_tail) : index_topk;
  for (int i = hist_tokens + tid; i < index_topk; i += kSelThreads) {
    out[i] = (i < cnt) ? (qg * kIdxPool + (i - hist_tokens)) : -1;
  }
  if (tid == 0) topk_cnt_d[m] = cnt;
}

// Multi-CTA Split-TopK selector for long context (bit-identical to single-CTA indexer_select_expand_k).
// Grid: (M, nc). Each CTA selects top-min(budget, c_len) groups from its contiguous slice in ascending group order;
// the last CTA (via atomicAdd + atomicExch reset for CUDA Graph replay safety) merges the union in ascending chunk order.
__global__ void __launch_bounds__(kSelThreads) indexer_select_split_k(
    const float* __restrict__ scores_scratch_d, const int32_t* __restrict__ q_slots_d,
    int num_groups, int group_topk, int index_topk, int nc,
    int32_t* __restrict__ topk_idx_d, int32_t* __restrict__ topk_cnt_d,
    uint32_t* __restrict__ sel_keys, int32_t* __restrict__ sel_idx,
    int32_t* __restrict__ sel_len, int32_t* __restrict__ sel_cnt) {
  pdl_wait();
  using Scan = cub::BlockScan<int, kSelThreads>;
  constexpr int kSelSmemMax = 4096;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_keys[kSelSmemMax];
  __shared__ uint32_t s_prefix, s_krem, s_zero_total;
  __shared__ int s_done, s_base_sel, s_base_eq, s_is_last;
  __shared__ int s_clen[kMaxSelChunksPerRow];

  const int m = static_cast<int>(blockIdx.x);
  const int ch = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int slot = __ldg(q_slots_d + m);
  int32_t* out = topk_idx_d + static_cast<size_t>(m) * index_topk;

  if (slot < 0) {
    if (ch == 0) {
      pdl_trigger();
      for (int i = tid; i < index_topk; i += kSelThreads) out[i] = -1;
      if (tid == 0) topk_cnt_d[m] = 0;
    }
    return;
  }

  const int qg = slot / kIdxPool;
  const int n_avail = (qg < num_groups) ? qg : num_groups;
  const int budget = group_topk - 1;
  const int n_tail = slot - qg * kIdxPool + 1;

  if (n_avail <= budget) {
    if (ch == 0) {
      pdl_trigger();
      const int n_hist = n_avail * kIdxPool;
      const int cnt = (n_hist + n_tail < index_topk) ? (n_hist + n_tail) : index_topk;
      for (int i = tid; i < index_topk; i += kSelThreads) {
        if (i < n_hist && i < cnt) out[i] = i;
        else if (i < cnt) out[i] = qg * kIdxPool + (i - n_hist);
        else out[i] = -1;
      }
      if (tid == 0) topk_cnt_d[m] = cnt;
    }
    return;
  }

  const float* row = scores_scratch_d + static_cast<size_t>(m) * num_groups;
  const int per = (n_avail + nc - 1) / nc;
  const int c_beg = ch * per;
  const int c_end = (c_beg + per < n_avail) ? (c_beg + per) : n_avail;
  const int c_len = (c_end > c_beg) ? (c_end - c_beg) : 0;
  const size_t my_slot = static_cast<size_t>(m) * nc + ch;
  uint32_t* ck_out = sel_keys + my_slot * kMaxSelBudget;
  int32_t* ci_out = sel_idx + my_slot * kMaxSelBudget;

  if (c_len == 0) {
    if (tid == 0) sel_len[my_slot] = 0;
  } else if (c_len <= budget) {
    for (int i = tid; i < c_len; i += kSelThreads) {
      ck_out[i] = float_order_key(__ldg(row + c_beg + i));
      ci_out[i] = c_beg + i;
    }
    if (tid == 0) sel_len[my_slot] = c_len;
  } else {
    const float* row_c = row + c_beg;
    const uintptr_t row_addr = reinterpret_cast<uintptr_t>(row_c);
    const int head = ((row_addr & 15u) == 0u)
                         ? 0
                         : ((c_len < static_cast<int>((16u - (row_addr & 15u)) >> 2))
                                ? c_len
                                : static_cast<int>((16u - (row_addr & 15u)) >> 2));
    const int body_n4 = (c_len - head) >> 2;
    const int tail_start = head + (body_n4 << 2);
    const float4* row4 = reinterpret_cast<const float4*>(row_c + head);

    uint32_t prefix = 0;
    uint32_t mask = 0;
    uint32_t krem = static_cast<uint32_t>(budget);
    const bool use_smem = (c_len <= kSelSmemMax);
    if (tid == 0) s_zero_total = 0u;

    for (int shift = 24; shift >= 0; shift -= 8) {
      hist[tid] = 0u;
      __syncthreads();
      const bool zero_matches = ((kZeroKey & mask) == prefix);
      uint32_t zero_cnt = 0u;
      if (use_smem && shift < 24) {
        for (int i = tid; i < c_len; i += kSelThreads) {
          const uint32_t k = s_keys[i];
          const bool matched = (k != kZeroKey) && ((k & mask) == prefix);
          warp_hist_add(hist, matched, (k >> shift) & 255u, tid);
        }
      } else {
        auto accum_val = [&](float v, int idx) {
          const uint32_t k = float_order_key(v);
          if (use_smem) s_keys[idx] = k;
          const bool is_z = (k == kZeroKey);
          if (shift == 24 && is_z) ++zero_cnt;
          const bool matched = (!is_z) && ((k & mask) == prefix);
          warp_hist_add(hist, matched, (k >> shift) & 255u, tid);
        };
        if (tid < head) accum_val(__ldg(row_c + tid), tid);
        for (int i4 = tid; i4 < body_n4; i4 += kSelThreads) {
          const float4 v4 = __ldg(row4 + i4);
          const int b4 = head + (i4 << 2);
          accum_val(v4.x, b4 + 0);
          accum_val(v4.y, b4 + 1);
          accum_val(v4.z, b4 + 2);
          accum_val(v4.w, b4 + 3);
        }
        if (tail_start + tid < c_len) accum_val(__ldg(row_c + tail_start + tid), tail_start + tid);
      }
      if (shift == 24) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
        if ((tid & 31) == 0 && zero_cnt > 0u) atomicAdd(&s_zero_total, zero_cnt);
      }
      __syncthreads();
      radix_pick_bucket(hist, prefix, krem, shift, zero_matches, s_zero_total, tid, s_prefix, s_krem, s_done);
      __syncthreads();
      prefix = s_prefix;
      krem = s_krem;
      mask |= (255u << shift);
      if (s_done) break;
    }

    if (tid == 0) {
      s_base_sel = 0;
      s_base_eq = 0;
    }
    __syncthreads();

    constexpr int kCompStep = kSelThreads * 4;
    for (int base = 0; base < c_len; base += kCompStep) {
      const int e0 = base + tid * 4;
      uint32_t kv[4] = {0u, 0u, 0u, 0u};
      int gt[4] = {0, 0, 0, 0};
      int eq[4] = {0, 0, 0, 0};
      if (use_smem) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (e0 + i < c_len) {
            kv[i] = s_keys[e0 + i];
            gt[i] = (kv[i] > prefix);
            eq[i] = (kv[i] == prefix);
          }
        }
      } else if (e0 + 3 < c_len && (((row_addr + static_cast<size_t>(e0) * sizeof(float)) & 15u) == 0u)) {
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(row_c + e0));
        kv[0] = float_order_key(v4.x); kv[1] = float_order_key(v4.y);
        kv[2] = float_order_key(v4.z); kv[3] = float_order_key(v4.w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          gt[i] = (kv[i] > prefix);
          eq[i] = (kv[i] == prefix);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (e0 + i < c_len) {
            kv[i] = float_order_key(__ldg(row_c + e0 + i));
            gt[i] = (kv[i] > prefix);
            eq[i] = (kv[i] == prefix);
          }
        }
      }
      const int my_gt = gt[0] + gt[1] + gt[2] + gt[3];
      const int my_eq = eq[0] + eq[1] + eq[2] + eq[3];
      if (!__syncthreads_or((my_gt | my_eq) != 0)) continue;

      int eq_ex = 0, eq_tot = 0;
      if (__syncthreads_or(my_eq != 0)) {
        Scan(scan_tmp).ExclusiveSum(my_eq, eq_ex, eq_tot);
        __syncthreads();
      }
      int sel[4];
      int eq_run = s_base_eq + eq_ex;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sel[i] = (gt[i] || (eq[i] && static_cast<uint32_t>(eq_run) < krem)) ? 1 : 0;
        eq_run += eq[i];
      }
      const int my_sel = sel[0] + sel[1] + sel[2] + sel[3];
      int sel_ex = 0, sel_tot = 0;
      Scan(scan_tmp).ExclusiveSum(my_sel, sel_ex, sel_tot);
      int out_pos = s_base_sel + sel_ex;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (sel[i]) {
          ck_out[out_pos] = kv[i];
          ci_out[out_pos] = c_beg + e0 + i;
          ++out_pos;
        }
      }
      __syncthreads();
      if (tid == 0) {
        s_base_eq += eq_tot;
        s_base_sel += sel_tot;
      }
      __syncthreads();
      if (s_base_sel >= budget) break;
    }
    if (tid == 0) sel_len[my_slot] = budget;
  }

  // Publish chunk results to L2 and elect the last CTA for row m.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const int prev = atomicAdd(&sel_cnt[m], 1);
    const int last = (prev == nc - 1) ? 1 : 0;
    if (last) atomicExch(&sel_cnt[m], 0);
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  pdl_trigger();
  if (tid < nc) s_clen[tid] = ldcg_s32(&sel_len[static_cast<size_t>(m) * nc + tid]);
  if (tid == 0) s_zero_total = 0u;
  __syncthreads();

  // Merge union of all nc sorted chunks (already in strictly ascending group_id order).
  uint32_t prefix = 0;
  uint32_t mask = 0;
  uint32_t krem = static_cast<uint32_t>(budget);

  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
    const bool zero_matches = ((kZeroKey & mask) == prefix);
    uint32_t zero_cnt = 0u;
    for (int c = 0; c < nc; ++c) {
      const int clen = s_clen[c];
      const uint32_t* ck_c = sel_keys + (static_cast<size_t>(m) * nc + c) * kMaxSelBudget;
      for (int i = tid; i < clen; i += kSelThreads) {
        const uint32_t k = ldcg_u32(ck_c + i);
        const bool is_z = (k == kZeroKey);
        if (shift == 24 && is_z) ++zero_cnt;
        const bool matched = (!is_z) && ((k & mask) == prefix);
        warp_hist_add(hist, matched, (k >> shift) & 255u, tid);
      }
    }
    if (shift == 24) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
      if ((tid & 31) == 0 && zero_cnt > 0u) atomicAdd(&s_zero_total, zero_cnt);
    }
    __syncthreads();
    radix_pick_bucket(hist, prefix, krem, shift, zero_matches, s_zero_total, tid, s_prefix, s_krem, s_done);
    __syncthreads();
    prefix = s_prefix;
    krem = s_krem;
    mask |= (255u << shift);
    if (s_done) break;
  }

  if (tid == 0) {
    s_base_sel = 0;
    s_base_eq = 0;
  }
  __syncthreads();

  constexpr int kCompStep = kSelThreads * 4;
  for (int c = 0; c < nc && s_base_sel < budget; ++c) {
    const int clen = s_clen[c];
    const size_t c_slot = static_cast<size_t>(m) * nc + c;
    const uint32_t* ck_c = sel_keys + c_slot * kMaxSelBudget;
    const int32_t* ci_c = sel_idx + c_slot * kMaxSelBudget;
    for (int base = 0; base < clen && s_base_sel < budget; base += kCompStep) {
      const int e0 = base + tid * 4;
      int gt[4] = {0, 0, 0, 0};
      int eq[4] = {0, 0, 0, 0};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (e0 + i < clen) {
          const uint32_t k = ldcg_u32(ck_c + e0 + i);
          gt[i] = (k > prefix);
          eq[i] = (k == prefix);
        }
      }
      const int my_gt = gt[0] + gt[1] + gt[2] + gt[3];
      const int my_eq = eq[0] + eq[1] + eq[2] + eq[3];
      if (!__syncthreads_or((my_gt | my_eq) != 0)) continue;

      int eq_ex = 0, eq_tot = 0;
      if (__syncthreads_or(my_eq != 0)) {
        Scan(scan_tmp).ExclusiveSum(my_eq, eq_ex, eq_tot);
        __syncthreads();
      }
      int sel[4];
      int eq_run = s_base_eq + eq_ex;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sel[i] = (gt[i] || (eq[i] && static_cast<uint32_t>(eq_run) < krem)) ? 1 : 0;
        eq_run += eq[i];
      }
      const int my_sel = sel[0] + sel[1] + sel[2] + sel[3];
      int sel_ex = 0, sel_tot = 0;
      Scan(scan_tmp).ExclusiveSum(my_sel, sel_ex, sel_tot);
      int out_grp = s_base_sel + sel_ex;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (sel[i]) {
          emit_group_tokens(out, out_grp, ldcg_s32(ci_c + e0 + i), index_topk);
          ++out_grp;
        }
      }
      __syncthreads();
      if (tid == 0) {
        s_base_eq += eq_tot;
        s_base_sel += sel_tot;
      }
      __syncthreads();
    }
  }

  const int hist_tokens = budget * kIdxPool;
  const int cnt = (hist_tokens + n_tail < index_topk) ? (hist_tokens + n_tail) : index_topk;
  for (int i = hist_tokens + tid; i < index_topk; i += kSelThreads) {
    out[i] = (i < cnt) ? (qg * kIdxPool + (i - hist_tokens)) : -1;
  }
  if (tid == 0) topk_cnt_d[m] = cnt;
}

// =================================================================================================
// 3. High-Throughput Absorbed Gated MLA with Learnable Attention Sinks
//    - 1 warp (32 lanes) per head, 8 heads per block (256 threads, >= 2 CTAs/SM)
//    - 2-buffer 1-sync SMEM pipeline (cp.async for BF16, register-prefetch + HW cvt for FP4/FP8)
//    - Exact log2-space warp-uniform rescale-skip softmax (ex2.approx.ftz.f32)
//    - Wave-aligned Split-K with fused last-block atomic L2 reduction (eliminates 47 merge launches/step!)
// =================================================================================================
struct SplitKScratch {
  float* part_o = nullptr;       // [kMaxSplitSlots, 512]
  float* part_ml = nullptr;      // [kMaxSplitSlots, 2]
  int32_t* split_cnt = nullptr;  // [kMaxSplitSlots] (zero-init once, reset via atomicExch by last CTA)
  uint32_t* sel_keys = nullptr;  // [kMaxSelChunkSlots, kMaxSelBudget]
  int32_t* sel_idx = nullptr;    // [kMaxSelChunkSlots, kMaxSelBudget]
  int32_t* sel_len = nullptr;    // [kMaxSelChunkSlots]
  int32_t* sel_cnt = nullptr;    // [kMaxSelRows] (zero-init once, reset via atomicExch by last CTA)

  bool ready() const { return part_o != nullptr; }

  void ensure() {
    if (!part_o) {
      CUDA_CHECK(cudaMalloc(&part_o, static_cast<size_t>(kMaxSplitSlots) * kKvLat * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&part_ml, static_cast<size_t>(kMaxSplitSlots) * 2 * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&split_cnt, static_cast<size_t>(kMaxSplitSlots) * sizeof(int32_t)));
      CUDA_CHECK(cudaMemset(split_cnt, 0, static_cast<size_t>(kMaxSplitSlots) * sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&sel_keys, static_cast<size_t>(kMaxSelChunkSlots) * kMaxSelBudget * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&sel_idx, static_cast<size_t>(kMaxSelChunkSlots) * kMaxSelBudget * sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&sel_len, static_cast<size_t>(kMaxSelChunkSlots) * sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&sel_cnt, static_cast<size_t>(kMaxSelRows) * sizeof(int32_t)));
      CUDA_CHECK(cudaMemset(sel_cnt, 0, static_cast<size_t>(kMaxSelRows) * sizeof(int32_t)));
    }
  }
};

SplitKScratch& splitk_scratch_raw() {
  static SplitKScratch s;
  return s;
}

SplitKScratch& splitk_scratch() {
  auto& s = splitk_scratch_raw();
  s.ensure();
  return s;
}

inline int choose_splits(int M, int n_heads, int est_kv_len) {
  if (M <= 0 || n_heads <= 0 || est_kv_len < 64) return 1;
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  const int base = M * n_hg;
  const int sms = hy4_sm_count();
  // Floor aligns to exact 1-wave SM count (e.g. M=1 SWA base=8 -> sp=23 = 184 CTAs on 188 SMs;
  // M=1 Sparse base=4 -> sp=47 = 188 CTAs). Allow 2x split when base sits just above sms/2
  // (e.g. B=24 Sparse base=96 -> 192 CTAs vs 96 CTAs leaving half the GPU idle).
  int want = sms / base;
  if (want == 1 && base * 2 <= sms + 8 && est_kv_len >= 256) want = 2;
  if (want <= 1) return 1;
  const int max_by_len = (est_kv_len + 21) / 22;
  const int max_by_buf = kMaxSplitSlots / std::max(1, M * n_heads);
  const int s = std::min({want, max_by_len, max_by_buf, kMaxSplits});
  return std::max(1, s);
}

inline void resolve_split_scratch(int& n_splits, int M, int n_heads, cudaStream_t st,
                                  float*& po, float*& pml, int32_t*& cnt) {
  const int max_by_buf = std::max(1, kMaxSplitSlots / std::max(1, M * n_heads));
  n_splits = std::min({std::max(1, n_splits), kMaxSplits, max_by_buf});
  po = nullptr;
  pml = nullptr;
  cnt = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch_raw();
    if (!sc.ready() && stream_capturing(st)) {
      n_splits = 1;
      return;
    }
    sc.ensure();
    po = sc.part_o;
    pml = sc.part_ml;
    cnt = sc.split_cnt;
  }
}

__device__ __forceinline__ void bf16x8_from_u4(const uint4 v, float* dst) {
  const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[2 * i + 0] = __uint_as_float(u[i] << 16);
    dst[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack_f8_to_u4(const float* src) {
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(src[4], src[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(src[6], src[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

template <Hy4KvFmt FMT>
struct KvRawHalf {
  uint4 raw;     // FP4: raw.x = nibs; FP8: (raw.x, raw.y) = fp8x8; direct BF16: full uint4
  uint4 kp;      // valid when c < 8
  uint8_t sb;    // scale byte for compressed FMT
  uint8_t mode;  // 0 = invalid, 1 = compressed FMT, 2 = direct BF16
};

template <Hy4KvFmt FMT>
__device__ __forceinline__ void fetch_compressed_slot(KvRawHalf<FMT>& dst, const uint8_t* kc_base,
                                                      const bf16* kp_base, size_t tok, int c) {
  const uint8_t* row = kc_base + tok * hy4_kv_c_row_bytes(FMT);
  if constexpr (FMT == Hy4KvFmt::FP4) {
    dst.raw.x = __ldg(reinterpret_cast<const uint32_t*>(row + kvp::COMP_SCALES) + c);
    dst.sb = __ldg(row + (c >> 1));
  } else {
    const uint2 r2 = __ldg(reinterpret_cast<const uint2*>(row + 16) + c);
    dst.raw.x = r2.x;
    dst.raw.y = r2.y;
    dst.sb = __ldg(row + (c >> 2));
  }
  if (c < 8) dst.kp = __ldg(reinterpret_cast<const uint4*>(kp_base + tok * kRopeDim) + c);
  dst.mode = 1;
}

template <Hy4KvFmt FMT>
__device__ __forceinline__ void fetch_direct_bf16_slot(KvRawHalf<FMT>& dst, const bf16* kc_base,
                                                       const bf16* kp_base, size_t tok, int c) {
  dst.raw = __ldg(reinterpret_cast<const uint4*>(kc_base + tok * kKvLat) + c);
  if (c < 8) dst.kp = __ldg(reinterpret_cast<const uint4*>(kp_base + tok * kRopeDim) + c);
  dst.mode = 2;
}

template <Hy4KvFmt FMT>
__device__ __forceinline__ void store_unpacked_slot(const KvRawHalf<FMT>& src, uint4* s_kc_row,
                                                    uint4* s_kp_row, uint8_t* s_ok_slot, int c) {
  if (c == 0) *s_ok_slot = (src.mode != 0) ? 1 : 0;
  if (src.mode == 1) {
    if constexpr (FMT == Hy4KvFmt::FP4) {
      s_kc_row[c] = hy4_unpack_fp4_u4(src.raw.x, src.sb);
    } else {
      s_kc_row[c] = hy4_unpack_fp8_u4(make_uint2(src.raw.x, src.raw.y), src.sb);
    }
    if (c < 8) s_kp_row[c] = src.kp;
  } else if (src.mode == 2) {
    s_kc_row[c] = src.raw;
    if (c < 8) s_kp_row[c] = src.kp;
  }
}

struct MlaWarpState {
  float q[16];     // [0..7] = dims [lane*8 .. lane*8+7], [8..15] = dims [256 + lane*8 .. 256 + lane*8+7]
  float qp0, qp1;  // dims [lane*2, lane*2+1]
  float a[16];
  float m_max;     // maintained in log2-space (logit * kLog2E)
  float l_sum;
  float scale_l2;  // scale * kLog2E
};

__device__ __forceinline__ void mla_warp_init(MlaWarpState& st, const bf16* q_abs_row, const bf16* q_pe_row,
                                              const float* sinks, int h, float scale, int lane, bool apply_sink) {
  const uint4* q4 = reinterpret_cast<const uint4*>(q_abs_row);
  bf16x8_from_u4(__ldg(q4 + lane), st.q);
  bf16x8_from_u4(__ldg(q4 + 32 + lane), st.q + 8);
  const float2 qp = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_pe_row) + lane));
  st.qp0 = qp.x;
  st.qp1 = qp.y;
#pragma unroll
  for (int i = 0; i < 16; ++i) st.a[i] = 0.0f;
  if (apply_sink && sinks != nullptr) {
    st.m_max = __ldg(sinks + h) * kLog2E;
    st.l_sum = 1.0f;
  } else {
    st.m_max = -INFINITY;
    st.l_sum = 0.0f;
  }
  st.scale_l2 = scale * kLog2E;
}

__device__ __forceinline__ void mla_warp_step_smem(MlaWarpState& st, const uint4* s_kc_row, const uint4* s_kp_row, int lane) {
  float kf[16];
  bf16x8_from_u4(s_kc_row[lane], kf);
  bf16x8_from_u4(s_kc_row[32 + lane], kf + 8);
  const uint32_t kp_raw = reinterpret_cast<const uint32_t*>(s_kp_row)[lane];
  const float2 kpf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp_raw));

  // 2-way ILP FMA chains hide 4-cycle FFMA latency.
  float d0 = st.qp0 * kpf.x;
  float d1 = st.qp1 * kpf.y;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    d0 = fmaf(st.q[2 * i + 0], kf[2 * i + 0], d0);
    d1 = fmaf(st.q[2 * i + 1], kf[2 * i + 1], d1);
  }
  const float dot = warp_sum(d0 + d1);

  // Exact warp-uniform rescale-skip in log2-space:
  // ~95% of tokens hit logit_l2 <= m_max (1 SFU ex2, 0 rescale FMULs); new-max tokens skip p=1 ex2.
  const float logit_l2 = dot * st.scale_l2;
  if (logit_l2 > st.m_max) {
    const float alpha = (st.m_max == -INFINITY) ? 0.0f : hy4_exp2f(st.m_max - logit_l2);
    st.l_sum = st.l_sum * alpha + 1.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) st.a[i] = fmaf(st.a[i], alpha, kf[i]);
    st.m_max = logit_l2;
  } else if (st.m_max > -INFINITY) {
    const float p = hy4_exp2f(logit_l2 - st.m_max);
    st.l_sum += p;
#pragma unroll
    for (int i = 0; i < 16; ++i) st.a[i] = fmaf(p, kf[i], st.a[i]);
  }
}

// Fused epilogue + last-block atomic Split-K merge (called by ALL 256 threads of the CTA).
// Reuses dead SMEM `s_w_buf` (>= kMlaHeadsPerBlk * kMaxSplits * sizeof(float) = 1536 B).
__device__ __forceinline__ void mla_warp_finish_fused(
    const MlaWarpState& st, bool active, int m, int h, int n_heads, int sp, int n_splits,
    int warp, int lane, int tid, const float* sinks, bf16* o_lat,
    float* part_o, float* part_ml, int32_t* split_cnt, float* s_w_buf) {
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);
  if (n_splits == 1) {
    pdl_trigger();
    if (active) {
      const float inv_l = (st.l_sum > 0.0f) ? (1.0f / st.l_sum) : 0.0f;
      float o0[8], o1[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o0[i] = st.a[i] * inv_l;
        o1[i] = st.a[8 + i] * inv_l;
      }
      uint4* out4 = reinterpret_cast<uint4*>(o_lat + qh * kKvLat);
      out4[lane] = pack_f8_to_u4(o0);
      out4[32 + lane] = pack_f8_to_u4(o1);
    }
    return;
  }

  if (active) {
    const size_t slot = qh * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
    if (lane == 0) {
      part_ml[slot * 2 + 0] = st.m_max;
      part_ml[slot * 2 + 1] = st.l_sum;
    }
    float4* po4 = reinterpret_cast<float4*>(part_o + slot * kKvLat);
    po4[lane * 2 + 0] = make_float4(st.a[0], st.a[1], st.a[2], st.a[3]);
    po4[lane * 2 + 1] = make_float4(st.a[4], st.a[5], st.a[6], st.a[7]);
    po4[64 + lane * 2 + 0] = make_float4(st.a[8], st.a[9], st.a[10], st.a[11]);
    po4[64 + lane * 2 + 1] = make_float4(st.a[12], st.a[13], st.a[14], st.a[15]);
  }

  // Every thread flushes its own stores to L2 BEFORE block barrier + atomic arrival signal.
  __threadfence();
  __syncthreads();

  __shared__ int s_is_last;
  if (tid == 0) {
    const int grp_id = m * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y);
    const int prev = atomicAdd(&split_cnt[grp_id], 1);
    const int last = (prev == n_splits - 1) ? 1 : 0;
    if (last) atomicExch(&split_cnt[grp_id], 0);
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;

  pdl_trigger();
  if (!active) return;

  // Deterministic ascending sp = 0..n_splits-1 reduction using L2-coherent loads (__ldcg).
  const size_t base = qh * static_cast<size_t>(n_splits);
  const float sink_l2 = (sinks != nullptr) ? (__ldg(sinks + h) * kLog2E) : -INFINITY;
  float* w_row = s_w_buf + warp * kMaxSplits;

  float gm = sink_l2;
  float m0 = -INFINITY, l0 = 0.0f;
  float m1 = -INFINITY, l1 = 0.0f;
  if (lane < n_splits) {
    l0 = ldcg_f32(&part_ml[(base + lane) * 2 + 1]);
    if (l0 > 0.0f) {
      m0 = ldcg_f32(&part_ml[(base + lane) * 2 + 0]);
      gm = fmaxf(gm, m0);
    }
  }
  if (lane + 32 < n_splits) {
    l1 = ldcg_f32(&part_ml[(base + lane + 32) * 2 + 1]);
    if (l1 > 0.0f) {
      m1 = ldcg_f32(&part_ml[(base + lane + 32) * 2 + 0]);
      gm = fmaxf(gm, m1);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));

  float my_l = 0.0f;
  if (lane < n_splits) {
    const float w = (l0 > 0.0f) ? hy4_exp2f(m0 - gm) : 0.0f;
    w_row[lane] = w;
    my_l += l0 * w;
  }
  if (lane + 32 < n_splits) {
    const float w = (l1 > 0.0f) ? hy4_exp2f(m1 - gm) : 0.0f;
    w_row[lane + 32] = w;
    my_l += l1 * w;
  }
  const float tot_l = warp_sum(my_l) + ((sinks != nullptr) ? hy4_exp2f(sink_l2 - gm) : 0.0f);
  __syncwarp();

  float a[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < n_splits; ++s) {
    const float w = w_row[s];
    if (w == 0.0f) continue;
    const float4* po4 = reinterpret_cast<const float4*>(part_o + (base + s) * kKvLat);
    const float4 v0 = ldcg_f32x4(po4 + lane * 2 + 0);
    const float4 v1 = ldcg_f32x4(po4 + lane * 2 + 1);
    const float4 v2 = ldcg_f32x4(po4 + 64 + lane * 2 + 0);
    const float4 v3 = ldcg_f32x4(po4 + 64 + lane * 2 + 1);
    a[0] = fmaf(w, v0.x, a[0]); a[1] = fmaf(w, v0.y, a[1]);
    a[2] = fmaf(w, v0.z, a[2]); a[3] = fmaf(w, v0.w, a[3]);
    a[4] = fmaf(w, v1.x, a[4]); a[5] = fmaf(w, v1.y, a[5]);
    a[6] = fmaf(w, v1.z, a[6]); a[7] = fmaf(w, v1.w, a[7]);
    a[8] = fmaf(w, v2.x, a[8]); a[9] = fmaf(w, v2.y, a[9]);
    a[10] = fmaf(w, v2.z, a[10]); a[11] = fmaf(w, v2.w, a[11]);
    a[12] = fmaf(w, v3.x, a[12]); a[13] = fmaf(w, v3.y, a[13]);
    a[14] = fmaf(w, v3.z, a[14]); a[15] = fmaf(w, v3.w, a[15]);
  }

  const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
  float o0[8], o1[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o0[i] = a[i] * inv_l;
    o1[i] = a[8 + i] * inv_l;
  }
  uint4* out4 = reinterpret_cast<uint4*>(o_lat + qh * kKvLat);
  out4[lane] = pack_f8_to_u4(o0);
  out4[32 + lane] = pack_f8_to_u4(o1);
}

// Unified SWA / Sparse / Batched / DFly2 warp-per-head 2-buffer 1-sync Split-K kernels.
// Grid: (M, ceil(n_heads / 8), n_splits), Block: 256 threads (8 warps = 8 heads, >= 2 CTAs/SM).

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256, 2) mla_sparse_attn_v2_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const uint8_t* __restrict__ kv_c, const bf16* __restrict__ k_pe,
    const float* __restrict__ sinks, const int32_t* __restrict__ topk_idx,
    int index_topk, int pos0, int n_heads, float scale, int n_splits,
    bf16* __restrict__ o_lat, float* __restrict__ part_o, float* __restrict__ part_ml,
    int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int slot = pos0 + m;
  const int total = (topk_idx != nullptr) ? index_topk : (slot + 1);
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;
  const int32_t* idx_row = (topk_idx != nullptr) ? (topk_idx + static_cast<size_t>(m) * index_topk) : nullptr;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];
  __shared__ uint8_t s_ok[2][kMlaTileK];

  const int k0 = tid >> 6;
  const int c = tid & 63;
  auto resolve_slot = [&](int j, int tk_lim) -> int {
    if (j >= tk_lim) return -1;
    const int s = (idx_row != nullptr) ? __ldg(idx_row + j) : j;
    return (s >= 0 && s <= slot) ? s : -1;
  };

  if constexpr (FMT == Hy4KvFmt::BF16) {
    const bf16* kc_bf = reinterpret_cast<const bf16*>(kv_c);
    auto stage_bf16 = [&](int t, int buf) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int s = resolve_slot(j0 + k, end);
        if (c == 0) s_ok[buf][k] = (s >= 0) ? 1 : 0;
        if (s >= 0) {
          mla_flash::copy16(&s_kc[buf][k][c], kc_bf + static_cast<size_t>(s) * kKvLat + c * 8);
          if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], k_pe + static_cast<size_t>(s) * kRopeDim + c * 8);
        }
      }
    };
    if (n_tiles > 0) {
      stage_bf16(0, 0);
      mla_flash::commit();
    }
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
      mla_flash::wait<0>();
      __syncthreads();
      if (t + 1 < n_tiles) {
        stage_bf16(t + 1, buf ^ 1);
        mla_flash::commit();
      }
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  } else {
    KvRawHalf<FMT> raw[2];
    auto fetch_tile = [&](int t) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int s = resolve_slot(j0 + k, end);
        if (s >= 0) fetch_compressed_slot<FMT>(raw[pass], kv_c, k_pe, static_cast<size_t>(s), c);
        else raw[pass].mode = 0;
      }
    };
    if (n_tiles > 0) fetch_tile(0);
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        store_unpacked_slot<FMT>(raw[pass], s_kc[buf][k], s_kp[buf][k], &s_ok[buf][k], c);
      }
      if (t + 1 < n_tiles) fetch_tile(t + 1);
      __syncthreads();
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256, 2) mla_sparse_decode_batch_v2_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const void* const* __restrict__ kv_c_ptrs_d, const bf16* const* __restrict__ k_pe_ptrs_d,
    const int32_t* __restrict__ seq_pos_d, const uint8_t* __restrict__ topk_used_d,
    const int32_t* __restrict__ topk_idx_d, int index_topk, const float* __restrict__ sinks,
    int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
    float* __restrict__ part_o, float* __restrict__ part_ml, int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const uint8_t* kc = static_cast<const uint8_t*>(kv_c_ptrs_d[m]);
  const bf16* kp = k_pe_ptrs_d[m];
  const int slot = __ldg(seq_pos_d + m);
  const bool use_topk = (topk_used_d != nullptr && __ldg(topk_used_d + m) != 0 && topk_idx_d != nullptr);
  const int total = use_topk ? index_topk : (slot + 1);
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;
  const int32_t* idx_row = use_topk ? (topk_idx_d + static_cast<size_t>(m) * index_topk) : nullptr;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];
  __shared__ uint8_t s_ok[2][kMlaTileK];

  const int k0 = tid >> 6;
  const int c = tid & 63;
  auto resolve_slot = [&](int j, int tk_lim) -> int {
    if (j >= tk_lim) return -1;
    const int s = (idx_row != nullptr) ? __ldg(idx_row + j) : j;
    return (s >= 0 && s <= slot) ? s : -1;
  };

  if constexpr (FMT == Hy4KvFmt::BF16) {
    const bf16* kc_bf = reinterpret_cast<const bf16*>(kc);
    auto stage_bf16 = [&](int t, int buf) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int s = resolve_slot(j0 + k, end);
        if (c == 0) s_ok[buf][k] = (s >= 0) ? 1 : 0;
        if (s >= 0) {
          mla_flash::copy16(&s_kc[buf][k][c], kc_bf + static_cast<size_t>(s) * kKvLat + c * 8);
          if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], kp + static_cast<size_t>(s) * kRopeDim + c * 8);
        }
      }
    };
    if (n_tiles > 0) {
      stage_bf16(0, 0);
      mla_flash::commit();
    }
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
      mla_flash::wait<0>();
      __syncthreads();
      if (t + 1 < n_tiles) {
        stage_bf16(t + 1, buf ^ 1);
        mla_flash::commit();
      }
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  } else {
    KvRawHalf<FMT> raw[2];
    auto fetch_tile = [&](int t) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int s = resolve_slot(j0 + k, end);
        if (s >= 0) fetch_compressed_slot<FMT>(raw[pass], kc, kp, static_cast<size_t>(s), c);
        else raw[pass].mode = 0;
      }
    };
    if (n_tiles > 0) fetch_tile(0);
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        store_unpacked_slot<FMT>(raw[pass], s_kc[buf][k], s_kp[buf][k], &s_ok[buf][k], c);
      }
      if (t + 1 < n_tiles) fetch_tile(t + 1);
      __syncthreads();
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

__global__ void __launch_bounds__(256, 2) mla_swa_attn_v2_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const bf16* __restrict__ ring_kv_c, const bf16* __restrict__ ring_k_pe,
    const bf16* __restrict__ cur_kv_c, const bf16* __restrict__ cur_k_pe,
    const float* __restrict__ sinks, int pos0, int ring_cap, int window,
    int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
    float* __restrict__ part_o, float* __restrict__ part_ml, int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int slot = pos0 + m;
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int total = slot - s_start + 1;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;
  const int r_hist0 = s_start % ring_cap;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];

  const int k0 = tid >> 6;
  const int c = tid & 63;
  auto stage_swa = [&](int t, int buf) {
    const int j0 = beg + t * kMlaTileK;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int k = k0 + pass * 4;
      const int j = j0 + k;
      if (j < end) {
        const int s = s_start + j;
        if (cur_kv_c != nullptr && s >= pos0) {
          const size_t cur_r = static_cast<size_t>(s - pos0);
          mla_flash::copy16(&s_kc[buf][k][c], cur_kv_c + cur_r * kKvLat + c * 8);
          if (c < 8) {
            const bf16* kp_src = (cur_k_pe != nullptr) ? (cur_k_pe + cur_r * kRopeDim)
                                                       : (ring_k_pe + static_cast<size_t>((r_hist0 + j >= ring_cap) ? (r_hist0 + j - ring_cap) : (r_hist0 + j)) * kRopeDim);
            mla_flash::copy16(&s_kp[buf][k][c], kp_src + c * 8);
          }
        } else {
          int r = r_hist0 + j;
          if (r >= ring_cap) r -= ring_cap;
          mla_flash::copy16(&s_kc[buf][k][c], ring_kv_c + static_cast<size_t>(r) * kKvLat + c * 8);
          if (c < 8) {
            const bf16* kp_src = (cur_k_pe != nullptr && s >= pos0)
                                     ? (cur_k_pe + static_cast<size_t>(s - pos0) * kRopeDim)
                                     : (ring_k_pe + static_cast<size_t>(r) * kRopeDim);
            mla_flash::copy16(&s_kp[buf][k][c], kp_src + c * 8);
          }
        }
      }
    }
  };

  if (n_tiles > 0) {
    stage_swa(0, 0);
    mla_flash::commit();
  }
  for (int t = 0; t < n_tiles; ++t) {
    const int buf = t & 1;
    mla_flash::wait<0>();
    __syncthreads();
    if (t + 1 < n_tiles) {
      stage_swa(t + 1, buf ^ 1);
      mla_flash::commit();
    }
    if (active) {
      const int j0 = beg + t * kMlaTileK;
      const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
      for (int k = 0; k < tk; ++k) {
        mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

__global__ void __launch_bounds__(256, 2) mla_swa_decode_batch_v2_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const void* const* __restrict__ ring_kv_c_ptrs_d, const bf16* const* __restrict__ ring_k_pe_ptrs_d,
    const int32_t* __restrict__ seq_pos_d, const float* __restrict__ sinks,
    int ring_cap, int window, int n_heads, float scale, int n_splits,
    bf16* __restrict__ o_lat, float* __restrict__ part_o, float* __restrict__ part_ml,
    int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const bf16* kc = static_cast<const bf16*>(ring_kv_c_ptrs_d[m]);
  const bf16* kp = ring_k_pe_ptrs_d[m];
  const int slot = __ldg(seq_pos_d + m);
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int total = slot - s_start + 1;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;
  const int r_hist0 = s_start % ring_cap;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];

  const int k0 = tid >> 6;
  const int c = tid & 63;
  auto stage_swa = [&](int t, int buf) {
    const int j0 = beg + t * kMlaTileK;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int k = k0 + pass * 4;
      const int j = j0 + k;
      if (j < end) {
        int r = r_hist0 + j;
        if (r >= ring_cap) r -= ring_cap;
        mla_flash::copy16(&s_kc[buf][k][c], kc + static_cast<size_t>(r) * kKvLat + c * 8);
        if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], kp + static_cast<size_t>(r) * kRopeDim + c * 8);
      }
    }
  };

  if (n_tiles > 0) {
    stage_swa(0, 0);
    mla_flash::commit();
  }
  for (int t = 0; t < n_tiles; ++t) {
    const int buf = t & 1;
    mla_flash::wait<0>();
    __syncthreads();
    if (t + 1 < n_tiles) {
      stage_swa(t + 1, buf ^ 1);
      mla_flash::commit();
    }
    if (active) {
      const int j0 = beg + t * kMlaTileK;
      const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
      for (int k = 0; k < tk; ++k) {
        mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256, 2) dfly_mla_attn_v2_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const uint8_t* __restrict__ tgt_kv_c, const bf16* __restrict__ tgt_k_pe,
    const int32_t* __restrict__ hist_idx, int hist_n, bool dense_hist,
    const bf16* __restrict__ draft_kv_c, const bf16* __restrict__ draft_k_pe,
    const float* __restrict__ sinks, int n_heads, float scale, int n_splits,
    bf16* __restrict__ o_lat, float* __restrict__ part_o, float* __restrict__ part_ml,
    int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int q = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(q) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int total = hist_n + q + 1;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];
  __shared__ uint8_t s_ok[2][kMlaTileK];

  const int k0 = tid >> 6;
  const int c = tid & 63;

  if constexpr (FMT == Hy4KvFmt::BF16) {
    const bf16* tgt_kc_bf = reinterpret_cast<const bf16*>(tgt_kv_c);
    auto stage_bf16 = [&](int t, int buf) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int j = j0 + k;
        uint8_t ok = 0;
        if (j < end) {
          if (j >= hist_n) {
            const size_t d = static_cast<size_t>(j - hist_n);
            mla_flash::copy16(&s_kc[buf][k][c], draft_kv_c + d * kKvLat + c * 8);
            if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], draft_k_pe + d * kRopeDim + c * 8);
            ok = 1;
          } else {
            const int s = dense_hist ? j : ((hist_idx != nullptr) ? __ldg(hist_idx + j) : -1);
            if (s >= 0) {
              mla_flash::copy16(&s_kc[buf][k][c], tgt_kc_bf + static_cast<size_t>(s) * kKvLat + c * 8);
              if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], tgt_k_pe + static_cast<size_t>(s) * kRopeDim + c * 8);
              ok = 1;
            }
          }
        }
        if (c == 0) s_ok[buf][k] = ok;
      }
    };
    if (n_tiles > 0) {
      stage_bf16(0, 0);
      mla_flash::commit();
    }
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
      mla_flash::wait<0>();
      __syncthreads();
      if (t + 1 < n_tiles) {
        stage_bf16(t + 1, buf ^ 1);
        mla_flash::commit();
      }
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  } else {
    KvRawHalf<FMT> raw[2];
    auto fetch_tile = [&](int t) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int j = j0 + k;
        raw[pass].mode = 0;
        if (j < end) {
          if (j >= hist_n) {
            fetch_direct_bf16_slot<FMT>(raw[pass], draft_kv_c, draft_k_pe, static_cast<size_t>(j - hist_n), c);
          } else {
            const int s = dense_hist ? j : ((hist_idx != nullptr) ? __ldg(hist_idx + j) : -1);
            if (s >= 0) fetch_compressed_slot<FMT>(raw[pass], tgt_kv_c, tgt_k_pe, static_cast<size_t>(s), c);
          }
        }
      }
    };
    if (n_tiles > 0) fetch_tile(0);
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        store_unpacked_slot<FMT>(raw[pass], s_kc[buf][k], s_kp[buf][k], &s_ok[buf][k], c);
      }
      if (t + 1 < n_tiles) fetch_tile(t + 1);
      __syncthreads();
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  }

  mla_warp_finish_fused(st, active, q, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256, 2) dfly_mla_attn_batch_v2_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const void* const* __restrict__ tgt_kv_c_ptrs_d, const bf16* const* __restrict__ tgt_k_pe_ptrs_d,
    const int32_t* const* __restrict__ hist_idx_ptrs_d, const int32_t* __restrict__ hist_n_d,
    const uint8_t* __restrict__ dense_hist_d, const bf16* __restrict__ draft_kv_c,
    const bf16* __restrict__ draft_k_pe, const float* __restrict__ sinks,
    int Q, int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
    float* __restrict__ part_o, float* __restrict__ part_ml, int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int row = static_cast<int>(blockIdx.x);
  const int seq_i = row / Q;
  const int q = row - seq_i * Q;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(row) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const uint8_t* tgt_kv_c = static_cast<const uint8_t*>(tgt_kv_c_ptrs_d[seq_i]);
  const bf16* tgt_k_pe = tgt_k_pe_ptrs_d[seq_i];
  const int32_t* hist_idx = hist_idx_ptrs_d[seq_i];
  const int hist_n = __ldg(hist_n_d + seq_i);
  const bool dense_hist = (__ldg(dense_hist_d + seq_i) != 0);
  const bf16* seq_dkc = draft_kv_c + static_cast<size_t>(seq_i) * Q * kKvLat;
  const bf16* seq_dkp = draft_k_pe + static_cast<size_t>(seq_i) * Q * kRopeDim;

  const int total = hist_n + q + 1;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];
  __shared__ uint8_t s_ok[2][kMlaTileK];

  const int k0 = tid >> 6;
  const int c = tid & 63;

  if constexpr (FMT == Hy4KvFmt::BF16) {
    const bf16* tgt_kc_bf = reinterpret_cast<const bf16*>(tgt_kv_c);
    auto stage_bf16 = [&](int t, int buf) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int j = j0 + k;
        uint8_t ok = 0;
        if (j < end) {
          if (j >= hist_n) {
            const size_t d = static_cast<size_t>(j - hist_n);
            mla_flash::copy16(&s_kc[buf][k][c], seq_dkc + d * kKvLat + c * 8);
            if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], seq_dkp + d * kRopeDim + c * 8);
            ok = 1;
          } else {
            const int s = dense_hist ? j : ((hist_idx != nullptr) ? __ldg(hist_idx + j) : -1);
            if (s >= 0) {
              mla_flash::copy16(&s_kc[buf][k][c], tgt_kc_bf + static_cast<size_t>(s) * kKvLat + c * 8);
              if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], tgt_k_pe + static_cast<size_t>(s) * kRopeDim + c * 8);
              ok = 1;
            }
          }
        }
        if (c == 0) s_ok[buf][k] = ok;
      }
    };
    if (n_tiles > 0) {
      stage_bf16(0, 0);
      mla_flash::commit();
    }
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
      mla_flash::wait<0>();
      __syncthreads();
      if (t + 1 < n_tiles) {
        stage_bf16(t + 1, buf ^ 1);
        mla_flash::commit();
      }
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  } else {
    KvRawHalf<FMT> raw[2];
    auto fetch_tile = [&](int t) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        const int j = j0 + k;
        raw[pass].mode = 0;
        if (j < end) {
          if (j >= hist_n) {
            fetch_direct_bf16_slot<FMT>(raw[pass], seq_dkc, seq_dkp, static_cast<size_t>(j - hist_n), c);
          } else {
            const int s = dense_hist ? j : ((hist_idx != nullptr) ? __ldg(hist_idx + j) : -1);
            if (s >= 0) fetch_compressed_slot<FMT>(raw[pass], tgt_kv_c, tgt_k_pe, static_cast<size_t>(s), c);
          }
        }
      }
    };
    if (n_tiles > 0) fetch_tile(0);
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        store_unpacked_slot<FMT>(raw[pass], s_kc[buf][k], s_kp[buf][k], &s_ok[buf][k], c);
      }
      if (t + 1 < n_tiles) fetch_tile(t + 1);
      __syncthreads();
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  }

  mla_warp_finish_fused(st, active, row, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

// =================================================================================================
// 4. KV cache write kernels (128 threads/block: 128-bit uint4 parallel kv_c + k_pe for BF16)
// =================================================================================================
template <Hy4KvFmt FMT>
__device__ __forceinline__ void write_kv_row(const bf16* src, uint8_t* dst, int t) {
  if constexpr (FMT == Hy4KvFmt::BF16) {
    if (t < 64) reinterpret_cast<uint4*>(dst)[t] = __ldg(reinterpret_cast<const uint4*>(src) + t);
  } else {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int d = t + pass * 128;
      store_kv_dim<FMT, false>(dst, d, bf2f(__ldg(src + d)));
    }
  }
}

__global__ void __launch_bounds__(32) indexer_write_ring_k(const bf16* __restrict__ src, bf16* __restrict__ ring,
                                                           int off, int pos0, int cap) {
  pdl_wait();
  const int m = off + static_cast<int>(blockIdx.x);
  const size_t slot = static_cast<size_t>((pos0 + m) % cap);
  pdl_trigger();
  if (threadIdx.x < 16) {
    reinterpret_cast<uint4*>(ring + slot * kIdxDim)[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(src + static_cast<size_t>(m) * kIdxDim) + threadIdx.x);
  }
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(128) kv_write_linear_k(const bf16* __restrict__ kv_c_in, const bf16* __restrict__ k_pe_in,
                                                         uint8_t* __restrict__ kv_c_cache, bf16* __restrict__ k_pe_cache, int pos0) {
  pdl_wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t dst_slot = static_cast<size_t>(pos0) + m;
  const int t = threadIdx.x;
  pdl_trigger();
  if constexpr (FMT == Hy4KvFmt::BF16) {
    if (t < 64) {
      reinterpret_cast<uint4*>(kv_c_cache + dst_slot * hy4_kv_c_row_bytes(FMT))[t] =
          __ldg(reinterpret_cast<const uint4*>(kv_c_in + m * kKvLat) + t);
    } else if (t < 72) {
      const int c = t - 64;
      reinterpret_cast<uint4*>(k_pe_cache + dst_slot * kRopeDim)[c] =
          __ldg(reinterpret_cast<const uint4*>(k_pe_in + m * kRopeDim) + c);
    }
  } else {
    write_kv_row<FMT>(kv_c_in + m * kKvLat, kv_c_cache + dst_slot * hy4_kv_c_row_bytes(FMT), t);
    if (t < 8) {
      reinterpret_cast<uint4*>(k_pe_cache + dst_slot * kRopeDim)[t] =
          __ldg(reinterpret_cast<const uint4*>(k_pe_in + m * kRopeDim) + t);
    }
  }
}

__global__ void __launch_bounds__(128) kv_write_ring_k(const bf16* __restrict__ kv_c_in, const bf16* __restrict__ k_pe_in,
                                                       bf16* __restrict__ ring_kv_c, bf16* __restrict__ ring_k_pe,
                                                       int pos0, int ring_cap) {
  pdl_wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t dst_slot = static_cast<size_t>((pos0 + static_cast<int>(m)) % ring_cap);
  const int t = threadIdx.x;
  pdl_trigger();
  if (t < 64) {
    reinterpret_cast<uint4*>(ring_kv_c + dst_slot * kKvLat)[t] =
        __ldg(reinterpret_cast<const uint4*>(kv_c_in + m * kKvLat) + t);
  } else if (t < 72) {
    const int c = t - 64;
    reinterpret_cast<uint4*>(ring_k_pe + dst_slot * kRopeDim)[c] =
        __ldg(reinterpret_cast<const uint4*>(k_pe_in + m * kRopeDim) + c);
  }
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(128) kv_write_batch_k(const bf16* __restrict__ kv_c_in, const bf16* __restrict__ k_pe_in,
                                                        void* const* __restrict__ kv_c_ptrs_d, bf16* const* __restrict__ k_pe_ptrs_d,
                                                        const int32_t* __restrict__ seq_pos_d, int ring_cap_or_0) {
  pdl_wait();
  const size_t m = static_cast<size_t>(blockIdx.x);
  int slot = __ldg(seq_pos_d + m);
  if (ring_cap_or_0 > 0) slot %= ring_cap_or_0;
  const size_t dst_slot = static_cast<size_t>(slot);
  const int t = threadIdx.x;
  uint8_t* dst_kc = static_cast<uint8_t*>(kv_c_ptrs_d[m]) + dst_slot * hy4_kv_c_row_bytes(FMT);
  bf16* dst_kp = k_pe_ptrs_d[m] + dst_slot * kRopeDim;
  pdl_trigger();
  if constexpr (FMT == Hy4KvFmt::BF16) {
    if (t < 64) {
      reinterpret_cast<uint4*>(dst_kc)[t] = __ldg(reinterpret_cast<const uint4*>(kv_c_in + m * kKvLat) + t);
    } else if (t < 72) {
      const int c = t - 64;
      reinterpret_cast<uint4*>(dst_kp)[c] = __ldg(reinterpret_cast<const uint4*>(k_pe_in + m * kRopeDim) + c);
    }
  } else {
    write_kv_row<FMT>(kv_c_in + m * kKvLat, dst_kc, t);
    if (t < 8) {
      reinterpret_cast<uint4*>(dst_kp)[t] = __ldg(reinterpret_cast<const uint4*>(k_pe_in + m * kRopeDim) + t);
    }
  }
}

// Contiguous Multi-Query Tensor-Core SWA FlashAttention Prefill (16 query rows x 32 keys, 1 head/CTA, 2 CTAs/SM):
//   - Preloads Q [16, 576] into SMEM ONCE via cp.async (eliminates 17x redundant global Q loads per block!)
//   - Reuses every 512-window KV row across 16 adjacent queries in SMEM (16x global KV bandwidth reduction vs 1-query CTA!)
//   - Uses BF16 Tensor Core mma.m16n8k16 + ldmatrix.trans for BOTH QK^T and PV (58.8 KiB dynamic SMEM -> 2 CTAs/SM on SM120!).
constexpr int kTcQ = 16, kTcK = 32, kTcCStride = 520, kTcPStride = 72;
struct alignas(16) SwaTcSmem {
  bf16 q_c[kTcQ][kTcCStride];     // 16,640 B
  bf16 q_p[kTcQ][kTcPStride];     //  2,304 B
  bf16 k_c[kTcK][kTcCStride];     // 33,280 B
  bf16 k_p[kTcK][kTcPStride];     //  4,608 B
  union {
    float scores[kTcQ][kTcK];     //  2,048 B
    bf16 probs[kTcQ][kTcK];       //  1,024 B
  } sp;
  float alpha[kTcQ];              //     64 B
  float norm[kTcQ];               //     64 B
};
static_assert(sizeof(SwaTcSmem) <= 64 * 1024, "SWA TC prefill SMEM must fit 2 CTAs/SM on SM120 (<= 64 KiB)");

__global__ void __launch_bounds__(128, 2) mla_swa_prefill_tc_k(
    const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
    const bf16* __restrict__ ring_c, const bf16* __restrict__ ring_pe,
    const bf16* __restrict__ cur_c, const bf16* __restrict__ cur_pe,
    const float* __restrict__ sinks,
    int M, int pos0, int ring_cap, int n_heads, float scale, bf16* __restrict__ out) {
  extern __shared__ __align__(16) uint8_t swa_dyn_mem[];
  SwaTcSmem& S = *reinterpret_cast<SwaTcSmem*>(swa_dyn_mem);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int m0 = static_cast<int>(blockIdx.x) * kTcQ;
  const int head = static_cast<int>(blockIdx.y);
  const int d0 = warp * 128;

  // 1. Preload Q [16, 512] + Q_pe [16, 64] ONCE into shared memory via 16-byte cp.async.
  for (int i = tid; i < kTcQ * (kKvLat / 8); i += 128) {
    const int qr = i >> 6, c8 = (i & 63) << 3;
    bf16* dst = &S.q_c[qr][c8];
    if (m0 + qr < M) {
      mla_flash::copy16(dst, q_abs + ((size_t)(m0 + qr) * n_heads + head) * kKvLat + c8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kTcQ * (kRopeDim / 8)) {
    const int qr = tid >> 3, c8 = (tid & 7) << 3;
    bf16* dst = &S.q_p[qr][c8];
    if (m0 + qr < M) {
      mla_flash::copy16(dst, q_pe + ((size_t)(m0 + qr) * n_heads + head) * kRopeDim + c8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  mla_flash::commit();
  mla_flash::wait<0>();
  __syncthreads();

  // Each warp accumulates 128 latent output columns (`16` tiles of n=8 x m=16 queries).
  float acc[16][4] = {};
  float mx[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float den[4] = {};

  const int first = max(0, pos0 + m0 - 511);
  const int last = pos0 + min(M, m0 + kTcQ) - 1;
  const int r0 = first % ring_cap;
  const float scale_l2 = scale * kLog2E;

  for (int base = first; base <= last; base += kTcK) {
    // Stage 32 keys (kv_c [32, 512] + k_pe [32, 64]) into SMEM via 16-byte cp.async.
    for (int i = tid; i < kTcK * (kKvLat / 8); i += 128) {
      const int kr = i >> 6, c8 = (i & 63) << 3;
      const int token = base + kr;
      bf16* dst = &S.k_c[kr][c8];
      if (token <= last) {
        const bool current = (token >= pos0);
        int row = current ? (token - pos0) : (r0 + (token - first));
        if (!current && row >= ring_cap) row -= ring_cap;
        const bf16* src = (current ? cur_c : ring_c) + (size_t)row * kKvLat + c8;
        mla_flash::copy16(dst, src);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    for (int i = tid; i < kTcK * (kRopeDim / 8); i += 128) {
      const int kr = i >> 3, c8 = (i & 7) << 3;
      const int token = base + kr;
      bf16* dst = &S.k_p[kr][c8];
      if (token <= last) {
        const bool current = (token >= pos0);
        int row = current ? (token - pos0) : (r0 + (token - first));
        if (!current && row >= ring_cap) row -= ring_cap;
        const bf16* src = (current ? cur_pe : ring_pe) + (size_t)row * kRopeDim + c8;
        mla_flash::copy16(dst, src);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    mla_flash::commit();
    mla_flash::wait<0>();
    __syncthreads();

    // QK^T: each warp computes 16 queries x 8 keys (`warp * 8 .. warp * 8 + 7`) across all 576 dims.
    float dot[4] = {};
#pragma unroll
    for (int d = 0; d < kKvLat; d += 16) {
      const uint32_t a[4] = {
          tc::pair(&S.q_c[r][d + 2 * q]),
          tc::pair(&S.q_c[r + 8][d + 2 * q]),
          tc::pair(&S.q_c[r][d + 8 + 2 * q]),
          tc::pair(&S.q_c[r + 8][d + 8 + 2 * q]),
      };
      const uint32_t b[2] = {
          tc::pair(&S.k_c[warp * 8 + r][d + 2 * q]),
          tc::pair(&S.k_c[warp * 8 + r][d + 8 + 2 * q]),
      };
      tc::mma(dot, a, b);
    }
#pragma unroll
    for (int d = 0; d < kRopeDim; d += 16) {
      const uint32_t a[4] = {
          tc::pair(&S.q_p[r][d + 2 * q]),
          tc::pair(&S.q_p[r + 8][d + 2 * q]),
          tc::pair(&S.q_p[r][d + 8 + 2 * q]),
          tc::pair(&S.q_p[r + 8][d + 8 + 2 * q]),
      };
      const uint32_t b[2] = {
          tc::pair(&S.k_p[warp * 8 + r][d + 2 * q]),
          tc::pair(&S.k_p[warp * 8 + r][d + 8 + 2 * q]),
      };
      tc::mma(dot, a, b);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int qr = r + (j >> 1) * 8;
      const int kr = warp * 8 + 2 * q + (j & 1);
      const int pos = pos0 + m0 + qr;
      const int key = base + kr;
      S.sp.scores[qr][kr] = (m0 + qr < M && key <= pos && key >= pos - 511) ? (dot[j] * scale_l2) : -INFINITY;
    }
    __syncthreads();

    // Online softmax over 32 keys in log2-space -> BF16 probs[16][32] + per-query alpha[16].
    float p_reg[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      const int qr = warp + qi * 4;
      const float v = S.sp.scores[qr][lane];
      float tile_max = v;
#pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1) {
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, shift));
      }
      const float next_max = fmaxf(mx[qi], tile_max);
      const float alpha = hy4_exp2f(mx[qi] - next_max);
      const float p = (v > -1e29f) ? hy4_exp2f(v - next_max) : 0.f;
      den[qi] = den[qi] * alpha + warp_sum(p);
      mx[qi] = next_max;
      p_reg[qi] = p;
      if (lane == 0) S.alpha[qr] = alpha;
    }
    __syncthreads();  // all warps finished reading S.sp.scores before overwriting S.sp.probs
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      S.sp.probs[warp + qi * 4][lane] = f2bf(p_reg[qi]);
    }
    __syncthreads();

    // Rescale Warp's PV accumulators (top row = r, bottom row = r + 8) and execute BF16 Tensor Core PV MMAs!
    const float a_top = S.alpha[r];
    const float a_bot = S.alpha[r + 8];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      acc[t][0] *= a_top; acc[t][1] *= a_top;
      acc[t][2] *= a_bot; acc[t][3] *= a_bot;
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 16;
      const uint32_t P[4] = {
          tc::pair(&S.sp.probs[r][k_off + 2 * q]),
          tc::pair(&S.sp.probs[r + 8][k_off + 2 * q]),
          tc::pair(&S.sp.probs[r][k_off + 8 + 2 * q]),
          tc::pair(&S.sp.probs[r + 8][k_off + 8 + 2 * q]),
      };
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint32_t b[4];
        mla_flash::load4<true>(b, &S.k_c[k_off + (lane & 15)][d0 + i * 16 + 8 * (lane >> 4)]);
        const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
        tc::mma(acc[2 * i], P, b0);
        tc::mma(acc[2 * i + 1], P, b1);
      }
    }
    __syncthreads();
  }

  // Overflow-safe sink normalization and coalesced BF16 output store.
  const float sink = sinks ? (__ldg(sinks + head) * kLog2E) : -INFINITY;
  if (lane == 0) {
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      const int qr = warp + qi * 4;
      const float m_fin = fmaxf(mx[qi], sink);
      const float alpha = hy4_exp2f(mx[qi] - m_fin);
      const float z = den[qi] * alpha + (sinks ? hy4_exp2f(sink - m_fin) : 0.f);
      S.norm[qr] = (z > 0.f) ? (alpha / z) : 0.f;
    }
  }
  __syncthreads();

  const float n_top = S.norm[r];
  const float n_bot = S.norm[r + 8];
  if (m0 + r < M) {
    bf16* dst = out + ((size_t)(m0 + r) * n_heads + head) * kKvLat + d0 + 2 * q;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      *reinterpret_cast<uint32_t*>(dst + i * 8) = mla_flash::pack(acc[i][0] * n_top, acc[i][1] * n_top);
    }
  }
  if (m0 + r + 8 < M) {
    bf16* dst = out + ((size_t)(m0 + r + 8) * n_heads + head) * kKvLat + d0 + 2 * q;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      *reinterpret_cast<uint32_t*>(dst + i * 8) = mla_flash::pack(acc[i][2] * n_bot, acc[i][3] * n_bot);
    }
  }
}

}  // namespace

// =================================================================================================
// Public launch wrappers
// =================================================================================================

void hy4_indexer_pool_groups(const bf16* tok_k_cache, const Hy4IndexerWeights& w, const int32_t* pos_3d_cache,
                             int g_start, int g_end, float rms_eps, float rope_theta,
                             int sec0, int sec1, int sec2, void* grp_k_cache, cudaStream_t st,
                             const float2* coefficients, int coeff_group0,
                             const bf16* cur_tok_k, int cur_pos0, int cur_len, int ring_cap, Hy4KvFmt kv_fmt) {
  (void)sec0;
  if (g_end <= g_start) return;
  const int n_groups = g_end - g_start;
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(indexer_pool_groups_k<FMT>, dim3(n_groups), dim3(kIdxDim), 0, st,
               tok_k_cache, cur_tok_k, cur_pos0, cur_len, ring_cap, w.kv_proj.as<float>(), w.kg_proj.as<float>(),
               w.ape.as<float>(), w.key_norm.as<float>(), pos_3d_cache, g_start, rms_eps, rope_theta, sec1, sec2,
               static_cast<uint8_t*>(grp_k_cache), coefficients, coeff_group0);
  });
}

void hy4_indexer_write_ring(const bf16* cur_tok_k, bf16* ring_tok_k, int M, int pos0, int ring_cap, cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(ring_cap > 0 && pos0 >= 0, "Hy4 indexer ring: invalid shape");
  const int count = std::min(M, ring_cap);
  launch_pdl(indexer_write_ring_k, dim3(count), dim3(32), 0, st, cur_tok_k, ring_tok_k, M - count, pos0, ring_cap);
}

void hy4_indexer_scores(const bf16* q_rot, const bf16* head_w, const void* grp_k_cache,
                        const int32_t* q_slots_d, int M, int num_groups, float* scores_scratch_d,
                        bool optimized, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || num_groups <= 0) return;
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    if (optimized && M >= kScoreQueries) {
      indexer_score_tiled_k<FMT><<<dim3((M + kScoreQueries - 1) / kScoreQueries,
                                      (num_groups + kScoreGroups - 1) / kScoreGroups), 256, 0, st>>>(
          q_rot, head_w, static_cast<const uint8_t*>(grp_k_cache), q_slots_d, M, num_groups, scores_scratch_d);
    } else {
      indexer_score_k<FMT><<<dim3(M, (num_groups + kScoreTileG - 1) / kScoreTileG), 256, 0, st>>>(
          q_rot, head_w, static_cast<const uint8_t*>(grp_k_cache), q_slots_d, num_groups, scores_scratch_d);
    }
  });
  CUDA_CHECK(cudaGetLastError());
}

void hy4_indexer_scores_tc(const bf16* q_rot, const bf16* head_w, const void* grp_k_cache,
                           const int32_t* q_slots_d, int M, int num_groups, float* scores_scratch_d,
                           cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || num_groups <= 0) return;
  const int gy = (num_groups + kTcGroups - 1) / kTcGroups;
  const uint8_t* kp = static_cast<const uint8_t*>(grp_k_cache);
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    if (M == 1) {
      launch_pdl(indexer_score_tc_k<FMT, 1>, dim3(1, gy), dim3(256), 0, st, q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    } else if (M == 2) {
      launch_pdl(indexer_score_tc_k<FMT, 2>, dim3(1, gy), dim3(256), 0, st, q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    } else if (M <= 4) {
      launch_pdl(indexer_score_tc_k<FMT, 4>, dim3(1, gy), dim3(256), 0, st, q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    } else {
      launch_pdl(indexer_score_tc_k<FMT, 8>, dim3((M + kTcQueries - 1) / kTcQueries, gy), dim3(256), 0, st,
                 q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    }
  });
}

void hy4_indexer_score_select(const bf16* q_rot, const bf16* head_w, const void* grp_k_cache,
                              const int32_t* q_slots_d, int M, int num_groups, int group_topk, int index_topk,
                              float* scores_scratch_d, int32_t* topk_idx_d, int32_t* topk_cnt_d, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || index_topk <= 0) return;
  // Opt-in 8-query tiled indexer (default off: slower than indexer_score_k at 16K on SM120).
  static const bool opt = getenv("HIVE_HY4_INDEXER_OPT") && strcmp(getenv("HIVE_HY4_INDEXER_OPT"), "0") != 0;
  // HIVE_HY4_INDEXER_TC=0 disables tensor-core scores (default ON for num_groups >= 128 across all M >= 1, including decode/verify).
  static const bool tc = !(getenv("HIVE_HY4_INDEXER_TC") && strcmp(getenv("HIVE_HY4_INDEXER_TC"), "0") == 0);
  // While every complete group fits the budget, the selection below takes all of them and reads no score (its fast path:
  // n_avail = min(own group, num_groups) <= group_topk - 1 for every row), so the score launch is skipped. Same output bytes.
  // HIVE_HY4_INDEXER_SKIP=0 keeps the launch.
  static const bool skip = !(getenv("HIVE_HY4_INDEXER_SKIP") && strcmp(getenv("HIVE_HY4_INDEXER_SKIP"), "0") == 0);
  const bool unread = group_topk <= 1 || num_groups <= group_topk - 1;
  if (skip && unread) {
  } else if (tc && num_groups >= kTcGroups) {
    hy4_indexer_scores_tc(q_rot, head_w, grp_k_cache, q_slots_d, M, num_groups, scores_scratch_d, st, kv_fmt);
  } else {
    hy4_indexer_scores(q_rot, head_w, grp_k_cache, q_slots_d, M, num_groups, scores_scratch_d, opt, st, kv_fmt);
  }
  hy4_indexer_select_only(scores_scratch_d, q_slots_d, M, num_groups, group_topk, index_topk, topk_idx_d, topk_cnt_d, st);
}

void hy4_indexer_select_only(const float* scores_d, const int32_t* q_slots_d, int M, int num_groups, int group_topk,
                             int index_topk, int32_t* topk_idx_d, int32_t* topk_cnt_d, cudaStream_t st) {
  if (M <= 0 || index_topk <= 0) return;
  const int budget = (group_topk > 1) ? (group_topk - 1) : 0;
  if (M <= kMaxSelRows && num_groups >= 4096 && budget >= 1 && budget <= kMaxSelBudget) {
    auto& sc = splitk_scratch_raw();
    if (sc.ready() || !stream_capturing(st)) {
      sc.ensure();
      const int ch_min = std::max(num_groups <= 32768 ? 1024 : 2048, 2 * budget);
      const int by_len = num_groups / ch_min;
      const int by_sm = std::max(1, hy4_sm_count() / M);
      const int by_buf = kMaxSelChunkSlots / M;
      const int nc = std::min({by_len, by_sm, by_buf, kMaxSelChunksPerRow});
      if (nc >= 2) {
        launch_pdl(indexer_select_split_k, dim3(M, nc), dim3(kSelThreads), 0, st,
                   scores_d, q_slots_d, num_groups, group_topk, index_topk, nc,
                   topk_idx_d, topk_cnt_d, sc.sel_keys, sc.sel_idx, sc.sel_len, sc.sel_cnt);
        return;
      }
    }
  }
  launch_pdl(indexer_select_expand_k, dim3(M), dim3(kSelThreads), 0, st,
             scores_d, q_slots_d, num_groups, group_topk, index_topk, topk_idx_d, topk_cnt_d);
}

void hy4_mla_sparse_attn_reference(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                         const float* sinks, const int32_t* topk_idx, int index_topk,
                         int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || n_heads <= 0) return;
  const int est_len = (topk_idx != nullptr) ? index_topk : (pos0 + M);
  int n_splits = choose_splits(M, n_heads, est_len);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, M, n_heads, st, po, pml, cnt);
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(mla_sparse_attn_v2_k<FMT>, dim3(M, n_hg, n_splits), dim3(256), 0, st,
               q_abs, q_pe, static_cast<const uint8_t*>(kv_c), k_pe, sinks, topk_idx, index_topk,
               pos0, n_heads, scale, n_splits, o_lat, po, pml, cnt);
  });
}

void hy4_mla_sparse_decode_batch(const bf16* q_abs, const bf16* q_pe, const void* const* kv_c_ptrs_d,
                                 const bf16* const* k_pe_ptrs_d, const int32_t* seq_pos_d,
                                 const uint8_t* topk_used_d, const int32_t* topk_idx_d, int index_topk,
                                 const float* sinks, int M, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || n_heads <= 0) return;
  int n_splits = choose_splits(M, n_heads, index_topk);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, M, n_heads, st, po, pml, cnt);
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(mla_sparse_decode_batch_v2_k<FMT>, dim3(M, n_hg, n_splits), dim3(256), 0, st,
               q_abs, q_pe, kv_c_ptrs_d, k_pe_ptrs_d, seq_pos_d, topk_used_d, topk_idx_d, index_topk,
               sinks, n_heads, scale, n_splits, o_lat, po, pml, cnt);
  });
}

void hy4_mla_swa_prefill_tc(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                            const float* sinks, int M, int pos0, int ring_cap, int n_heads, float scale,
                            bf16* o_lat, cudaStream_t st, const bf16* cur_kv_c, const bf16* cur_k_pe) {
  HIVE_CHECK(M > 0 && pos0 >= 0 && ring_cap >= 512 && n_heads > 0 && cur_kv_c && cur_k_pe,
             "hy4_mla_swa_prefill_tc: invalid shape or current chunk");
  static const bool configured = [] {
    CUDA_CHECK(cudaFuncSetAttribute(mla_swa_prefill_tc_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SwaTcSmem)));
    return true;
  }();
  (void)configured;
  mla_swa_prefill_tc_k<<<dim3((M + kTcQ - 1) / kTcQ, n_heads), 128, sizeof(SwaTcSmem), st>>>(
      q_abs, q_pe, ring_kv_c, ring_k_pe, cur_kv_c, cur_k_pe, sinks, M, pos0, ring_cap, n_heads, scale, o_lat);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mla_swa_attn_reference(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                      const float* sinks, int M, int pos0, int ring_cap, int window, int n_heads, float scale,
                      bf16* o_lat, cudaStream_t st,
                      const bf16* cur_kv_c, const bf16* cur_k_pe) {
  if (M <= 0 || n_heads <= 0) return;
  const int est_len = std::min(pos0 + M, window);
  int n_splits = choose_splits(M, n_heads, est_len);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, M, n_heads, st, po, pml, cnt);
  launch_pdl(mla_swa_attn_v2_k, dim3(M, n_hg, n_splits), dim3(256), 0, st,
             q_abs, q_pe, ring_kv_c, ring_k_pe, cur_kv_c, cur_k_pe, sinks, pos0, ring_cap, window,
             n_heads, scale, n_splits, o_lat, po, pml, cnt);
}

void hy4_mla_sparse_flash(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                           const float* sinks, const int32_t* topk_idx, int index_topk,
                           int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0) return;
  HIVE_CHECK(pos0 >= 0 && n_heads > 0 && n_heads % 32 == 0 && index_topk >= 0,
             "Hy4 sparse flash: invalid shape");
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    mla_flash::launch<false, 32, FMT>(q_abs, q_pe, kv_c, k_pe, nullptr, nullptr, sinks, topk_idx,
      index_topk, M, pos0, 0, 0, n_heads, scale, o_lat, st);
  });
}

void hy4_mla_swa_flash(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                        const float* sinks, int M, int pos0, int ring_cap, int window, int n_heads, float scale,
                        bf16* o_lat, cudaStream_t st, const bf16* cur_kv_c, const bf16* cur_k_pe) {
  if (M <= 0) return;
  HIVE_CHECK(pos0 >= 0 && window > 0 && ring_cap >= window && n_heads > 0 && n_heads % 32 == 0 &&
                 ((cur_kv_c == nullptr) == (cur_k_pe == nullptr)), "Hy4 SWA flash: invalid shape");
  static const bool force_hg32 = (getenv("HIVE_HY4_SWA_HG32") && strcmp(getenv("HIVE_HY4_SWA_HG32"), "0") != 0);
  // HG=32 doubles grid parallelism (2x SM occupancy) when M < SM count; HG=64 maximizes KV reuse at M >= SM count.
  if (!force_hg32 && n_heads % 64 == 0 && M >= hy4_sm_count())
    mla_flash::launch<true, 64, Hy4KvFmt::BF16>(q_abs, q_pe, ring_kv_c, ring_k_pe, cur_kv_c, cur_k_pe, sinks, nullptr,
        0, M, pos0, ring_cap, window, n_heads, scale, o_lat, st);
  else
    mla_flash::launch<true, 32, Hy4KvFmt::BF16>(q_abs, q_pe, ring_kv_c, ring_k_pe, cur_kv_c, cur_k_pe, sinks, nullptr,
        0, M, pos0, ring_cap, window, n_heads, scale, o_lat, st);
}

static bool flash_attn_on() {
  static const bool on = !(getenv("HIVE_HY4_FLASH_ATTN") && strcmp(getenv("HIVE_HY4_FLASH_ATTN"), "0") == 0);
  return on;
}

void hy4_mla_sparse_attn(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                         const float* sinks, const int32_t* topk_idx, int index_topk,
                         int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (flash_attn_on() && M >= 16 && n_heads > 0 && n_heads % 32 == 0)
    hy4_mla_sparse_flash(q_abs, q_pe, kv_c, k_pe, sinks, topk_idx, index_topk, M, pos0, n_heads, scale, o_lat, st, kv_fmt);
  else hy4_mla_sparse_attn_reference(q_abs, q_pe, kv_c, k_pe, sinks, topk_idx, index_topk, M, pos0, n_heads, scale, o_lat, st, kv_fmt);
}

void hy4_mla_swa_attn(const bf16* q_abs, const bf16* q_pe, const bf16* ring_kv_c, const bf16* ring_k_pe,
                      const float* sinks, int M, int pos0, int ring_cap, int window, int n_heads, float scale,
                      bf16* o_lat, cudaStream_t st, const bf16* cur_kv_c, const bf16* cur_k_pe) {
  if (flash_attn_on() && M >= 16 && n_heads > 0 && n_heads % 32 == 0)
    hy4_mla_swa_flash(q_abs, q_pe, ring_kv_c, ring_k_pe, sinks, M, pos0, ring_cap, window, n_heads, scale,
                       o_lat, st, cur_kv_c, cur_k_pe);
  else hy4_mla_swa_attn_reference(q_abs, q_pe, ring_kv_c, ring_k_pe, sinks, M, pos0, ring_cap, window, n_heads, scale,
                                  o_lat, st, cur_kv_c, cur_k_pe);
}

void hy4_mla_swa_decode_batch(const bf16* q_abs, const bf16* q_pe, const void* const* ring_kv_c_ptrs_d,
                              const bf16* const* ring_k_pe_ptrs_d, const int32_t* seq_pos_d,
                              const float* sinks, int M, int ring_cap, int window, int n_heads, float scale,
                              bf16* o_lat, cudaStream_t st) {
  if (M <= 0 || n_heads <= 0) return;
  int n_splits = choose_splits(M, n_heads, window);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, M, n_heads, st, po, pml, cnt);
  launch_pdl(mla_swa_decode_batch_v2_k, dim3(M, n_hg, n_splits), dim3(256), 0, st,
             q_abs, q_pe, ring_kv_c_ptrs_d, ring_k_pe_ptrs_d, seq_pos_d, sinks, ring_cap, window,
             n_heads, scale, n_splits, o_lat, po, pml, cnt);
}

void hy4_kv_write_linear(const bf16* kv_c_in, const bf16* k_pe_in, void* kv_c_cache, bf16* k_pe_cache,
                         int M, int pos0, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0) return;
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(kv_write_linear_k<FMT>, dim3(M), dim3(128), 0, st,
               kv_c_in, k_pe_in, static_cast<uint8_t*>(kv_c_cache), k_pe_cache, pos0);
  });
}

void hy4_kv_write_ring(const bf16* kv_c_in, const bf16* k_pe_in, bf16* ring_kv_c, bf16* ring_k_pe,
                       int M, int pos0, int ring_cap, cudaStream_t st) {
  if (M <= 0) return;
  launch_pdl(kv_write_ring_k, dim3(M), dim3(128), 0, st, kv_c_in, k_pe_in, ring_kv_c, ring_k_pe, pos0, ring_cap);
}

void hy4_kv_write_batch(const bf16* kv_c_in, const bf16* k_pe_in, void* const* kv_c_ptrs_d,
                        bf16* const* k_pe_ptrs_d, const int32_t* seq_pos_d, int M, int ring_cap_or_0,
                        cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0) return;
  hy4_dispatch_kv_fmt(ring_cap_or_0 ? Hy4KvFmt::BF16 : kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(kv_write_batch_k<FMT>, dim3(M), dim3(128), 0, st,
               kv_c_in, k_pe_in, kv_c_ptrs_d, k_pe_ptrs_d, seq_pos_d, ring_cap_or_0);
  });
}

void hy4_dfly_mla_attn(const bf16* q_abs, const bf16* q_pe,
                       const void* tgt_kv_c, const bf16* tgt_k_pe,
                       const int32_t* hist_idx, int hist_n, bool dense_hist,
                       const bf16* draft_kv_c, const bf16* draft_k_pe,
                       const float* sinks, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (Q <= 0 || n_heads <= 0) return;
  int n_splits = choose_splits(Q, n_heads, hist_n + Q);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, Q, n_heads, st, po, pml, cnt);
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(dfly_mla_attn_v2_k<FMT>, dim3(Q, n_hg, n_splits), dim3(256), 0, st,
               q_abs, q_pe, static_cast<const uint8_t*>(tgt_kv_c), tgt_k_pe, hist_idx, hist_n, dense_hist,
               draft_kv_c, draft_k_pe, sinks, n_heads, scale, n_splits, o_lat, po, pml, cnt);
  });
}

int hy4_dfly_mla_splits(int S, int Q, int n_heads, int max_hist_n) {
  if (S <= 0 || Q <= 0 || n_heads <= 0) return 1;
  const int n_splits = choose_splits(S * Q, n_heads, max_hist_n + Q);
  // Pre-allocate split-K and split-topk scratch outside CUDA Graph capture.
  (void)splitk_scratch();
  return n_splits;
}

void hy4_dfly_mla_attn_batch_splits(const bf16* q_abs, const bf16* q_pe,
                                    const void* const* tgt_kv_c_ptrs_d, const bf16* const* tgt_k_pe_ptrs_d,
                                    const int32_t* const* hist_idx_ptrs_d, const int32_t* hist_n_d,
                                    const uint8_t* dense_hist_d, int n_splits,
                                    const bf16* draft_kv_c, const bf16* draft_k_pe,
                                    const float* sinks, int S, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (S <= 0 || Q <= 0 || n_heads <= 0) return;
  const int M = S * Q;
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, M, n_heads, st, po, pml, cnt);
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(dfly_mla_attn_batch_v2_k<FMT>, dim3(M, n_hg, n_splits), dim3(256), 0, st,
               q_abs, q_pe, tgt_kv_c_ptrs_d, tgt_k_pe_ptrs_d, hist_idx_ptrs_d, hist_n_d, dense_hist_d,
               draft_kv_c, draft_k_pe, sinks, Q, n_heads, scale, n_splits, o_lat, po, pml, cnt);
  });
}

void hy4_dfly_mla_attn_batch(const bf16* q_abs, const bf16* q_pe,
                             const void* const* tgt_kv_c_ptrs_d, const bf16* const* tgt_k_pe_ptrs_d,
                             const int32_t* const* hist_idx_ptrs_d, const int32_t* hist_n_d,
                             const uint8_t* dense_hist_d, int max_hist_n,
                             const bf16* draft_kv_c, const bf16* draft_k_pe,
                             const float* sinks, int S, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  const int n_splits = hy4_dfly_mla_splits(S, Q, n_heads, max_hist_n);
  hy4_dfly_mla_attn_batch_splits(q_abs, q_pe, tgt_kv_c_ptrs_d, tgt_k_pe_ptrs_d,
                                 hist_idx_ptrs_d, hist_n_d, dense_hist_d, n_splits,
                                 draft_kv_c, draft_k_pe, sinks, S, Q, n_heads, scale, o_lat, st, kv_fmt);
}

namespace {

__global__ void __launch_bounds__(256, 2)
mla_swa_tree_attn_k(const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
                    const bf16* __restrict__ ring_kv_c, const bf16* __restrict__ ring_k_pe,
                    const bf16* __restrict__ tree_kv_c, const bf16* __restrict__ tree_k_pe,
                    const int16_t* __restrict__ tree_depth_d, const uint64_t* __restrict__ tree_anc_mask_d,
                    const float* __restrict__ sinks, int pos0, int ring_cap, int window,
                    int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
                    float* __restrict__ part_o, float* __restrict__ part_ml, int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int d = static_cast<int>(__ldg(tree_depth_d + m));
  const uint64_t anc = tree_anc_mask_d[m];
  const int slot = pos0 + d;
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int n_hist = (pos0 > s_start) ? (pos0 - s_start) : 0;
  const int r_hist0 = s_start % ring_cap;

  // Compact valid tree ancestors via __ffsll: skips ~19 non-ancestor tree nodes on B=24 trees!
  __shared__ int8_t s_anc[64];
  __shared__ int s_n_anc;
  if (tid == 0) {
    uint64_t mask = (m >= 63) ? anc : (anc & ((1ULL << (m + 1)) - 1ULL));
    int cnt = 0;
    while (mask != 0ULL) {
      const int j = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ULL);
      if (pos0 + static_cast<int>(__ldg(tree_depth_d + j)) >= s_start) {
        s_anc[cnt++] = static_cast<int8_t>(j);
      }
    }
    s_n_anc = cnt;
  }
  __syncthreads();

  const int total = n_hist + s_n_anc;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];

  const int k0 = tid >> 6;
  const int c = tid & 63;
  auto stage_swa_tree = [&](int t, int buf) {
    const int j0 = beg + t * kMlaTileK;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int k = k0 + pass * 4;
      const int vidx = j0 + k;
      if (vidx < end) {
        if (vidx < n_hist) {
          int r = r_hist0 + vidx;
          if (r >= ring_cap) r -= ring_cap;
          mla_flash::copy16(&s_kc[buf][k][c], ring_kv_c + static_cast<size_t>(r) * kKvLat + c * 8);
          if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], ring_k_pe + static_cast<size_t>(r) * kRopeDim + c * 8);
        } else {
          const int tj = static_cast<int>(s_anc[vidx - n_hist]);
          mla_flash::copy16(&s_kc[buf][k][c], tree_kv_c + static_cast<size_t>(tj) * kKvLat + c * 8);
          if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], tree_k_pe + static_cast<size_t>(tj) * kRopeDim + c * 8);
        }
      }
    }
  };

  if (n_tiles > 0) {
    stage_swa_tree(0, 0);
    mla_flash::commit();
  }
  for (int t = 0; t < n_tiles; ++t) {
    const int buf = t & 1;
    mla_flash::wait<0>();
    __syncthreads();
    if (t + 1 < n_tiles) {
      stage_swa_tree(t + 1, buf ^ 1);
      mla_flash::commit();
    }
    if (active) {
      const int j0 = beg + t * kMlaTileK;
      const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
      for (int k = 0; k < tk; ++k) {
        mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

__global__ void __launch_bounds__(256, 2)
mla_swa_tree_attn_graphed_k(const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
                            const void* const* __restrict__ ring_kv_c_ptrs_d,
                            const bf16* const* __restrict__ ring_k_pe_ptrs_d,
                            const bf16* __restrict__ tree_kv_c, const bf16* __restrict__ tree_k_pe,
                            const int32_t* __restrict__ pos0_d,
                            const int16_t* __restrict__ tree_depth_d, const uint64_t* __restrict__ tree_anc_mask_d,
                            const float* __restrict__ sinks, int ring_cap, int window,
                            int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
                            float* __restrict__ part_o, float* __restrict__ part_ml, int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const bf16* ring_kv_c = static_cast<const bf16*>(ring_kv_c_ptrs_d[0]);
  const bf16* ring_k_pe = ring_k_pe_ptrs_d[0];
  const int pos0 = __ldg(pos0_d);

  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int d = static_cast<int>(__ldg(tree_depth_d + m));
  const uint64_t anc = tree_anc_mask_d[m];
  const int slot = pos0 + d;
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int n_hist = (pos0 > s_start) ? (pos0 - s_start) : 0;
  const int r_hist0 = s_start % ring_cap;

  __shared__ int8_t s_anc[64];
  __shared__ int s_n_anc;
  if (tid == 0) {
    uint64_t mask = (m >= 63) ? anc : (anc & ((1ULL << (m + 1)) - 1ULL));
    int cnt = 0;
    while (mask != 0ULL) {
      const int j = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ULL);
      if (pos0 + static_cast<int>(__ldg(tree_depth_d + j)) >= s_start) {
        s_anc[cnt++] = static_cast<int8_t>(j);
      }
    }
    s_n_anc = cnt;
  }
  __syncthreads();

  const int total = n_hist + s_n_anc;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];

  const int k0 = tid >> 6;
  const int c = tid & 63;
  auto stage_swa_tree = [&](int t, int buf) {
    const int j0 = beg + t * kMlaTileK;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int k = k0 + pass * 4;
      const int vidx = j0 + k;
      if (vidx < end) {
        if (vidx < n_hist) {
          int r = r_hist0 + vidx;
          if (r >= ring_cap) r -= ring_cap;
          mla_flash::copy16(&s_kc[buf][k][c], ring_kv_c + static_cast<size_t>(r) * kKvLat + c * 8);
          if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], ring_k_pe + static_cast<size_t>(r) * kRopeDim + c * 8);
        } else {
          const int tj = static_cast<int>(s_anc[vidx - n_hist]);
          mla_flash::copy16(&s_kc[buf][k][c], tree_kv_c + static_cast<size_t>(tj) * kKvLat + c * 8);
          if (c < 8) mla_flash::copy16(&s_kp[buf][k][c], tree_k_pe + static_cast<size_t>(tj) * kRopeDim + c * 8);
        }
      }
    }
  };

  if (n_tiles > 0) {
    stage_swa_tree(0, 0);
    mla_flash::commit();
  }
  for (int t = 0; t < n_tiles; ++t) {
    const int buf = t & 1;
    mla_flash::wait<0>();
    __syncthreads();
    if (t + 1 < n_tiles) {
      stage_swa_tree(t + 1, buf ^ 1);
      mla_flash::commit();
    }
    if (active) {
      const int j0 = beg + t * kMlaTileK;
      const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
      for (int k = 0; k < tk; ++k) {
        mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256, 2)
mla_sparse_tree_attn_k(const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
                       const uint8_t* __restrict__ hist_kv_c, const bf16* __restrict__ hist_k_pe,
                       const bf16* __restrict__ tree_kv_c, const bf16* __restrict__ tree_k_pe,
                       const uint64_t* __restrict__ tree_anc_mask_d,
                       const float* __restrict__ sinks, const int32_t* __restrict__ topk_idx,
                       int index_topk, int hist_grouped_end, int pos0,
                       int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
                       float* __restrict__ part_o, float* __restrict__ part_ml, int32_t* __restrict__ split_cnt) {
  pdl_wait();
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const uint64_t anc = tree_anc_mask_d[m];
  __shared__ int8_t s_anc[64];
  __shared__ int s_n_anc;
  if (tid == 0) {
    uint64_t mask = (m >= 63) ? anc : (anc & ((1ULL << (m + 1)) - 1ULL));
    int cnt = 0;
    while (mask != 0ULL) {
      const int j = __ffsll(static_cast<long long>(mask)) - 1;
      mask &= (mask - 1ULL);
      s_anc[cnt++] = static_cast<int8_t>(j);
    }
    s_n_anc = cnt;
  }
  __syncthreads();

  const bool has_topk = (topk_idx != nullptr);
  const int n_seg0 = has_topk ? index_topk : pos0;
  const int n_seg1 = has_topk ? ((pos0 > hist_grouped_end) ? (pos0 - hist_grouped_end) : 0) : 0;
  const int n_seg01 = n_seg0 + n_seg1;
  const int total = n_seg01 + s_n_anc;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int n_tiles = (end > beg) ? ((end - beg + kMlaTileK - 1) / kMlaTileK) : 0;
  const int32_t* idx_row = has_topk ? (topk_idx + static_cast<size_t>(m) * index_topk) : nullptr;

  __shared__ uint4 s_kc[2][kMlaTileK][64];
  __shared__ uint4 s_kp[2][kMlaTileK][8];
  __shared__ uint8_t s_ok[2][kMlaTileK];

  const int k0 = tid >> 6;
  const int c = tid & 63;

  auto resolve = [&](int vidx, bool& is_tree, int& idx_out) -> bool {
    if (vidx >= end) return false;
    if (vidx < n_seg0) {
      is_tree = false;
      const int s = has_topk ? __ldg(idx_row + vidx) : vidx;
      idx_out = s;
      return has_topk ? (s >= 0 && s < hist_grouped_end) : (s >= 0 && s < pos0);
    }
    if (vidx < n_seg01) {
      is_tree = false;
      idx_out = hist_grouped_end + (vidx - n_seg0);
      return true;
    }
    is_tree = true;
    idx_out = static_cast<int>(s_anc[vidx - n_seg01]);
    return true;
  };

  if constexpr (FMT == Hy4KvFmt::BF16) {
    const bf16* hist_kc_bf = reinterpret_cast<const bf16*>(hist_kv_c);
    auto stage_bf16 = [&](int t, int buf) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        bool is_t = false;
        int idx_o = 0;
        const bool ok = resolve(j0 + k, is_t, idx_o);
        if (c == 0) s_ok[buf][k] = ok ? 1 : 0;
        if (ok) {
          const bf16* kc_src = is_t ? (tree_kv_c + static_cast<size_t>(idx_o) * kKvLat)
                                    : (hist_kc_bf + static_cast<size_t>(idx_o) * kKvLat);
          mla_flash::copy16(&s_kc[buf][k][c], kc_src + c * 8);
          if (c < 8) {
            const bf16* kp_src = is_t ? (tree_k_pe + static_cast<size_t>(idx_o) * kRopeDim)
                                      : (hist_k_pe + static_cast<size_t>(idx_o) * kRopeDim);
            mla_flash::copy16(&s_kp[buf][k][c], kp_src + c * 8);
          }
        }
      }
    };
    if (n_tiles > 0) {
      stage_bf16(0, 0);
      mla_flash::commit();
    }
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
      mla_flash::wait<0>();
      __syncthreads();
      if (t + 1 < n_tiles) {
        stage_bf16(t + 1, buf ^ 1);
        mla_flash::commit();
      }
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  } else {
    KvRawHalf<FMT> raw[2];
    auto fetch_tile = [&](int t) {
      const int j0 = beg + t * kMlaTileK;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        bool is_t = false;
        int idx_o = 0;
        raw[pass].mode = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          if (is_t) fetch_direct_bf16_slot<FMT>(raw[pass], tree_kv_c, tree_k_pe, static_cast<size_t>(idx_o), c);
          else fetch_compressed_slot<FMT>(raw[pass], hist_kv_c, hist_k_pe, static_cast<size_t>(idx_o), c);
        }
      }
    };
    if (n_tiles > 0) fetch_tile(0);
    for (int t = 0; t < n_tiles; ++t) {
      const int buf = t & 1;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int k = k0 + pass * 4;
        store_unpacked_slot<FMT>(raw[pass], s_kc[buf][k], s_kp[buf][k], &s_ok[buf][k], c);
      }
      if (t + 1 < n_tiles) fetch_tile(t + 1);
      __syncthreads();
      if (active) {
        const int j0 = beg + t * kMlaTileK;
        const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
        for (int k = 0; k < tk; ++k) {
          if (s_ok[buf][k]) mla_warp_step_smem(st, s_kc[buf][k], s_kp[buf][k], lane);
        }
      }
    }
  }

  mla_warp_finish_fused(st, active, m, h, n_heads, sp, n_splits, warp, lane, tid, sinks,
                        o_lat, part_o, part_ml, split_cnt, reinterpret_cast<float*>(s_kc));
}

__global__ void __launch_bounds__(128)
tree_gather_bf16_k(const bf16* __restrict__ src, const int16_t* __restrict__ acc_nodes_d,
                   int D_u4, bf16* __restrict__ dst) {
  pdl_wait();
  const int k = static_cast<int>(blockIdx.x);
  const int ni = static_cast<int>(__ldg(acc_nodes_d + k));
  const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(ni) * (D_u4 << 3));
  uint4* d4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(k) * (D_u4 << 3));
  pdl_trigger();
  for (int c = threadIdx.x; c < D_u4; c += 128) {
    d4[c] = __ldg(s4 + c);
  }
}

}  // namespace

void hy4_mla_swa_tree_attn(const bf16* q_abs, const bf16* q_pe,
                           const bf16* ring_kv_c, const bf16* ring_k_pe,
                           const bf16* tree_kv_c, const bf16* tree_k_pe,
                           const int16_t* tree_depth_d, const uint64_t* tree_anc_mask_d,
                           const float* sinks, int B, int pos0, int ring_cap, int window,
                           int n_heads, float scale, bf16* o_lat, cudaStream_t st) {
  if (B <= 0 || n_heads <= 0) return;
  const int max_kv = std::min(pos0, window) + B;
  int n_splits = choose_splits(B, n_heads, max_kv);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, B, n_heads, st, po, pml, cnt);
  launch_pdl(mla_swa_tree_attn_k, dim3(B, n_hg, n_splits), dim3(256), 0, st,
             q_abs, q_pe, ring_kv_c, ring_k_pe, tree_kv_c, tree_k_pe, tree_depth_d, tree_anc_mask_d,
             sinks, pos0, ring_cap, window, n_heads, scale, n_splits, o_lat, po, pml, cnt);
}

void hy4_mla_sparse_tree_attn(const bf16* q_abs, const bf16* q_pe,
                              const void* hist_kv_c, const bf16* hist_k_pe,
                              const bf16* tree_kv_c, const bf16* tree_k_pe,
                              const int16_t* /*tree_depth_d*/, const uint64_t* tree_anc_mask_d,
                              const float* sinks, const int32_t* topk_idx, int index_topk,
                              int hist_grouped_end, int B, int pos0, int n_heads, float scale,
                              bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (B <= 0 || n_heads <= 0) return;
  const int max_kv = (topk_idx != nullptr ? (index_topk + 4) : pos0) + B;
  int n_splits = choose_splits(B, n_heads, max_kv);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, B, n_heads, st, po, pml, cnt);
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    launch_pdl(mla_sparse_tree_attn_k<FMT>, dim3(B, n_hg, n_splits), dim3(256), 0, st,
               q_abs, q_pe, static_cast<const uint8_t*>(hist_kv_c), hist_k_pe, tree_kv_c, tree_k_pe,
               tree_anc_mask_d, sinks, topk_idx, index_topk, hist_grouped_end, pos0,
               n_heads, scale, n_splits, o_lat, po, pml, cnt);
  });
}


void hy4_mla_swa_tree_attn_graphed(const bf16* q_abs, const bf16* q_pe,
                                   const void* const* ring_kv_c_ptrs_d, const bf16* const* ring_k_pe_ptrs_d,
                                   const bf16* tree_kv_c, const bf16* tree_k_pe,
                                   const int32_t* pos0_d,
                                   const int16_t* tree_depth_d, const uint64_t* tree_anc_mask_d,
                                   const float* sinks, int B, int ring_cap, int window,
                                   int n_heads, float scale, bf16* o_lat, cudaStream_t st) {
  if (B <= 0 || n_heads <= 0) return;
  const int max_kv = window + B;
  int n_splits = choose_splits(B, n_heads, max_kv);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float *po = nullptr, *pml = nullptr;
  int32_t* cnt = nullptr;
  resolve_split_scratch(n_splits, B, n_heads, st, po, pml, cnt);
  launch_pdl(mla_swa_tree_attn_graphed_k, dim3(B, n_hg, n_splits), dim3(256), 0, st,
             q_abs, q_pe, ring_kv_c_ptrs_d, ring_k_pe_ptrs_d, tree_kv_c, tree_k_pe, pos0_d,
             tree_depth_d, tree_anc_mask_d, sinks, ring_cap, window, n_heads, scale, n_splits, o_lat, po, pml, cnt);
}

void hy4_tree_gather_bf16(const bf16* src, const int16_t* acc_nodes_d, int K, int D, bf16* dst, cudaStream_t st) {
  if (K <= 0 || D <= 0) return;
  HIVE_CHECK(D % 8 == 0, "hy4_tree_gather_bf16: D must be divisible by 8");
  launch_pdl(tree_gather_bf16_k, dim3(K), dim3(128), 0, st, src, acc_nodes_d, D >> 3, dst);
}

}  // namespace hive::hy4
