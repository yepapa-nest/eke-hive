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

#include "hy4_mla_flash.cuh"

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
__global__ void indexer_pool_groups_k(const bf16* __restrict__ ring_tok_k,
                                      const bf16* __restrict__ cur_tok_k, int cur_pos0, int cur_len, int ring_cap,
                                      const float* __restrict__ kv_proj,
                                      const float* __restrict__ kg_proj,
                                      const float* __restrict__ ape,
                                      const float* __restrict__ key_norm,
                                      const int32_t* __restrict__ pos_3d_cache,
                                      int g_start, float rms_eps, float rope_theta,
                                      int sec1, int sec2,
                                      uint8_t* __restrict__ grp_k_cache, const float2* coefficients, int coeff_group0) {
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
    s_tok[r][d] = bf2f(src[d]);
  }
  __syncthreads();

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float g0 = ape[0 * kIdxDim + d];
  float g1 = ape[1 * kIdxDim + d];
  float g2 = ape[2 * kIdxDim + d];
  float g3 = ape[3 * kIdxDim + d];

  const float* kv_row = kv_proj + d * kIdxDim;
  const float* kg_row = kg_proj + d * kIdxDim;
  for (int k = 0; k < kIdxDim; ++k) {
    const float wv = kv_row[k];
    const float wg = kg_row[k];
    const float t0 = s_tok[0][k];
    const float t1 = s_tok[1][k];
    const float t2 = s_tok[2][k];
    const float t3 = s_tok[3][k];
    v0 = fmaf(t0, wv, v0);
    v1 = fmaf(t1, wv, v1);
    v2 = fmaf(t2, wv, v2);
    v3 = fmaf(t3, wv, v3);
    g0 = fmaf(t0, wg, g0);
    g1 = fmaf(t1, wg, g1);
    g2 = fmaf(t2, wg, g2);
    g3 = fmaf(t3, wg, g3);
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
  s_pool[d] = bf2f(f2bf(pooled * inv_rms * key_norm[d]));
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
      const float2 v = coefficients[static_cast<size_t>(g - coeff_group0) * 32 + p];
      cs = v.x;
      sn = v.y;
    } else {
      const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), (2.0 * static_cast<double>(p)) / 64.0);
      const double angle = static_cast<double>(pos_3d_cache[(static_cast<size_t>(g) * kIdxPool) * 3 + axis]) * inv_freq;
      double ds, dc;
      sincos(angle, &ds, &dc);
      cs = static_cast<float>(dc);
      sn = static_cast<float>(ds);
    }
    const float x0 = s_pool[64 + 2 * p];
    const float x1 = s_pool[64 + 2 * p + 1];
    out_val = (local & 1) ? (x1 * cs + x0 * sn) : (x0 * cs - x1 * sn);
  }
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
constexpr int kTcQueries = 8, kTcGroups = 128;
static_assert(kIdxHeads == 16 && kIdxDim == 128, "tensor-core indexer scores: one MMA row per head, eight k16 steps");
template <Hy4KvFmt FMT, int QPT = kTcQueries>
__global__ void __launch_bounds__(256) indexer_score_tc_k(
    const bf16* __restrict__ q_rot, const bf16* __restrict__ head_w, const uint8_t* __restrict__ keys,
    const int32_t* __restrict__ slots, int M, int num_groups, float* __restrict__ scores) {
  static_assert(QPT == 1 || QPT == 2 || QPT == 4 || QPT == 8, "QPT must divide 8 warps");
  constexpr int WPQ = kTcQueries / QPT;
  __shared__ __align__(16) bf16 sk[kTcGroups][kIdxDim];  // 32 KiB
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q_loc = warp / WPQ, g_sub = warp % WPQ;
  const int m = blockIdx.x * QPT + q_loc;
  const int g0 = blockIdx.y * kTcGroups;
  const int qg = (m < M && slots[m] > 0) ? (slots[m] / kIdxPool) : 0;
  // The tile is decoded only if some query of this block sees it (uniform per block: the barrier below is unconditional).
  int qg_max = 0;
#pragma unroll
  for (int w = 0; w < QPT; ++w) {
    const int mw = blockIdx.x * QPT + w;
    if (mw < M && slots[mw] > 0) qg_max = max(qg_max, slots[mw] / kIdxPool);
  }
  const bool tile_visible = g0 < qg_max;
  if (tile_visible) {
    for (int i = tid; i < kTcGroups * (kIdxDim / 4); i += 256) {
      const int g = g0 + i / (kIdxDim / 4);
      reinterpret_cast<uint2*>(sk)[i] = g < num_groups ? load_idx_u2<FMT>(keys, (size_t)g, i % (kIdxDim / 4)) : make_uint2(0u, 0u);
    }
  }
  __syncthreads();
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
    a[s][0] = tc::pair(qm + r * kIdxDim + s * 16 + 2 * c);
    a[s][1] = tc::pair(qm + (r + 8) * kIdxDim + s * 16 + 2 * c);
    a[s][2] = tc::pair(qm + r * kIdxDim + s * 16 + 8 + 2 * c);
    a[s][3] = tc::pair(qm + (r + 8) * kIdxDim + s * 16 + 8 + 2 * c);
  }
  constexpr float kWeightScale = 0.02209708691207961f;  // 1 / sqrt(16 * 128)
  const float w_lo = bf2f(head_w[(size_t)m * kIdxHeads + r]) * kWeightScale;
  const float w_hi = bf2f(head_w[(size_t)m * kIdxHeads + r + 8]) * kWeightScale;
  for (int o = g_sub; o < kTcGroups / 8; o += WPQ) {
    const int gb = g0 + o * 8;
    if (gb >= num_groups) break;
    const bf16* key = sk[o * 8 + r];  // column r of this MMA = group gb + r
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kIdxDim / 16; ++s) {
      const uint32_t b[2] = {tc::pair(key + s * 16 + 2 * c), tc::pair(key + s * 16 + 8 + 2 * c)};
      tc::mma(acc, a[s], b);
    }
    // acc = dots of heads (r, r, r + 8, r + 8) with groups (gb + 2c, gb + 2c + 1, gb + 2c, gb + 2c + 1)
    float p0 = fmaf(w_hi, fmaxf(0.f, acc[2]), w_lo * fmaxf(0.f, acc[0]));
    float p1 = fmaf(w_hi, fmaxf(0.f, acc[3]), w_lo * fmaxf(0.f, acc[1]));
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
      p0 += __shfl_xor_sync(0xffffffffu, p0, x);
      p1 += __shfl_xor_sync(0xffffffffu, p1, x);
    }
    if (r == 0) {
      const int g = gb + 2 * c;
      if (g < num_groups) out_row[g] = g < qg ? p0 : -INFINITY;
      if (g + 1 < num_groups) out_row[g + 1] = g + 1 < qg ? p1 : -INFINITY;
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

// One block per query row m: radix-selects top `group_topk - 1` complete groups in [0, min(qg, num_groups)),
// appends own group `qg`, expands to sorted token slots (<= q_slots[m]), and pads with -1.
__global__ void __launch_bounds__(kSelThreads) indexer_select_expand_k(const float* __restrict__ scores_scratch_d,
                                                                       const int32_t* __restrict__ q_slots_d,
                                                                       int num_groups, int group_topk, int index_topk,
                                                                       int32_t* __restrict__ topk_idx_d,
                                                                       int32_t* __restrict__ topk_cnt_d) {
  using Scan = cub::BlockScan<int, kSelThreads>;
  __shared__ typename Scan::TempStorage scan_tmp;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix, s_krem;
  __shared__ int s_base_sel, s_base_eq;

  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int slot = q_slots_d[m];
  int32_t* out = topk_idx_d + m * static_cast<size_t>(index_topk);

  if (slot < 0) {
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

  // Radix-select the `budget`-th largest score key among [0, n_avail).
  // ReLU dot products leave ~70-90% of groups at exact 0.0f (key 0x80000000u); accumulate zero keys in registers
  // and warp-reduce once per pass to eliminate 32-way shared-memory atomic serialization on hist[128].
  constexpr uint32_t kZeroKey = 0x80000000u;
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

  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
    const bool zero_matches = ((kZeroKey & mask) == prefix);
    uint32_t zero_cnt = 0u;
    auto accum_val = [&](float v) {
      const uint32_t k = float_order_key(v);
      if (k == kZeroKey) {
        ++zero_cnt;
      } else if ((k & mask) == prefix) {
        atomicAdd(&hist[(k >> shift) & 255u], 1u);
      }
    };
    if (tid < head) accum_val(row[tid]);
    for (int i4 = tid; i4 < body_n4; i4 += kSelThreads) {
      const float4 v4 = row4[i4];
      accum_val(v4.x);
      accum_val(v4.y);
      accum_val(v4.z);
      accum_val(v4.w);
    }
    if (tail_start + tid < n_avail) accum_val(row[tail_start + tid]);
    if (zero_matches) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
      }
      if ((tid & 31) == 0 && zero_cnt > 0u) {
        atomicAdd(&hist[(kZeroKey >> shift) & 255u], zero_cnt);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      int b = 255;
      for (; b > 0; --b) {
        if (cum + hist[b] >= krem) break;
        cum += hist[b];
      }
      s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
      s_krem = krem - cum;
    }
    __syncthreads();
    prefix = s_prefix;
    krem = s_krem;
    mask |= (255u << shift);
  }

  // Ordered compaction: emit selected groups in ascending group order (ties broken by lowest group id).
  // Process 4 consecutive groups per thread (1024 groups/tile), fast-skipping empty tiles and tie-free scans.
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
      const float4 v4 = *reinterpret_cast<const float4*>(row + e0);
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
          const uint32_t k = float_order_key(row[e0 + i]);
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
        const int o = out_grp * kIdxPool;
        const int tok0 = (e0 + i) * kIdxPool;
#pragma unroll
        for (int j = 0; j < kIdxPool; ++j) {
          if (o + j < index_topk) out[o + j] = tok0 + j;
        }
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

// =================================================================================================
// 3. High-Throughput Absorbed Gated MLA with Learnable Attention Sinks
//    - 1 warp (32 lanes) per head, 8 heads per block (256 threads)
//    - 8 heads cooperatively share 1 SMEM KV tile (`TILE_K = 8`, 9 KiB SMEM) -> 8x lower KV DRAM traffic
//      and ZERO __syncthreads() for dot products!
//    - Dynamic Split-K for M <= 8 decode / verify / DFly2 -> saturates all 188 SMs on Blackwell!
// =================================================================================================
constexpr int kMlaHeadsPerBlk = 8;
constexpr int kMlaTileK = 8;
constexpr int kMaxSplitSlots = 4096;  // <= 8 MiB static scratch (4096 * 512 * 4 B)

struct SplitKScratch {
  float* part_o = nullptr;   // [kMaxSplitSlots, 512]
  float* part_ml = nullptr;  // [kMaxSplitSlots, 2]
  void ensure() {
    if (!part_o) {
      CUDA_CHECK(cudaMalloc(&part_o, static_cast<size_t>(kMaxSplitSlots) * kKvLat * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&part_ml, static_cast<size_t>(kMaxSplitSlots) * 2 * sizeof(float)));
    }
  }
};

SplitKScratch& splitk_scratch() {
  static SplitKScratch s;
  s.ensure();
  return s;
}

inline int choose_splits(int M, int n_heads, int est_kv_len) {
  if (M >= 16 || est_kv_len < 64) return 1;
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  const int want = (192 + M * n_hg - 1) / (M * n_hg);
  const int max_by_len = (est_kv_len + 31) / 32;
  const int max_by_buf = kMaxSplitSlots / std::max(1, M * n_heads);
  const int s = std::min({want, max_by_len, max_by_buf, 32});
  return std::max(1, s);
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

struct MlaWarpState {
  float q[16];     // [0..7] = dims [lane*8 .. lane*8+7], [8..15] = dims [256 + lane*8 .. 256 + lane*8+7]
  float qp0, qp1;  // dims [lane*2, lane*2+1]
  float a[16];
  float m_max;
  float l_sum;
  float scale;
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
    st.m_max = sinks[h];
    st.l_sum = 1.0f;
  } else {
    st.m_max = -INFINITY;
    st.l_sum = 0.0f;
  }
  st.scale = scale;
}

__device__ __forceinline__ void mla_warp_step_smem(MlaWarpState& st, const uint4* s_kc_row, const uint4* s_kp_row, int lane) {
  float kf[16];
  bf16x8_from_u4(s_kc_row[lane], kf);
  bf16x8_from_u4(s_kc_row[32 + lane], kf + 8);
  const uint32_t kp_raw = reinterpret_cast<const uint32_t*>(s_kp_row)[lane];
  const float2 kpf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp_raw));

  float dot = fmaf(st.qp0, kpf.x, st.qp1 * kpf.y);
#pragma unroll
  for (int i = 0; i < 16; ++i) dot = fmaf(st.q[i], kf[i], dot);
  dot = warp_sum(dot);

  const float logit = dot * st.scale;
  const float m_new = fmaxf(st.m_max, logit);
  const float alpha = (st.m_max == -INFINITY) ? 0.0f : expf(st.m_max - m_new);
  const float p = expf(logit - m_new);
  st.l_sum = st.l_sum * alpha + p;
#pragma unroll
  for (int i = 0; i < 16; ++i) st.a[i] = fmaf(p, kf[i], st.a[i] * alpha);
  st.m_max = m_new;
}

__device__ __forceinline__ void mla_warp_finish(const MlaWarpState& st, size_t qh, int sp, int n_splits, int lane,
                                                bf16* o_lat, float* part_o, float* part_ml) {
  if (n_splits == 1) {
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
  } else {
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
}

// Split-K final reduction across `n_splits` partials with exact learnable attention sink folding.
// Grid: (M, n_heads), Block: 128 threads (4 dims per thread).
__global__ void __launch_bounds__(128) mla_splitk_reduce_k(const float* __restrict__ part_o,
                                                           const float* __restrict__ part_ml,
                                                           const float* __restrict__ sinks,
                                                           int n_heads, int n_splits,
                                                           bf16* __restrict__ o_lat) {
  const int m = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int t = threadIdx.x;
  const size_t qh = static_cast<size_t>(m) * n_heads + h;
  const size_t base = qh * static_cast<size_t>(n_splits);

  float gm = (sinks != nullptr) ? sinks[h] : -INFINITY;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float lsp = part_ml[(base + sp) * 2 + 1];
    if (lsp > 0.0f) gm = fmaxf(gm, part_ml[(base + sp) * 2 + 0]);
  }

  float tot_l = (sinks != nullptr) ? expf(sinks[h] - gm) : 0.0f;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int sp = 0; sp < n_splits; ++sp) {
    const float lsp = part_ml[(base + sp) * 2 + 1];
    if (lsp > 0.0f) {
      const float msp = part_ml[(base + sp) * 2 + 0];
      const float w = expf(msp - gm);
      tot_l += lsp * w;
      const float4 po = reinterpret_cast<const float4*>(part_o + (base + sp) * kKvLat)[t];
      a0 = fmaf(w, po.x, a0);
      a1 = fmaf(w, po.y, a1);
      a2 = fmaf(w, po.z, a2);
      a3 = fmaf(w, po.w, a3);
    }
  }
  const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
  __nv_bfloat162 o[2];
  o[0] = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
  o[1] = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
  reinterpret_cast<uint2*>(o_lat + qh * kKvLat)[t] = *reinterpret_cast<const uint2*>(o);
}

// Unified SWA / Sparse / Batched / DFly2 warp-per-head SMEM-shared Split-K kernels.
// Grid: (M, ceil(n_heads / 8), n_splits), Block: 256 threads (8 warps = 8 heads).

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256) mla_sparse_attn_v2_k(const bf16* __restrict__ q_abs,
                                                            const bf16* __restrict__ q_pe,
                                                            const uint8_t* __restrict__ kv_c,
                                                            const bf16* __restrict__ k_pe,
                                                            const float* __restrict__ sinks,
                                                            const int32_t* __restrict__ topk_idx,
                                                            int index_topk, int pos0, int n_heads, float scale,
                                                            int n_splits, bf16* __restrict__ o_lat,
                                                            float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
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
  const int32_t* idx_row = (topk_idx != nullptr) ? (topk_idx + static_cast<size_t>(m) * index_topk) : nullptr;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    // Cooperative load of up to 8 KV tokens (256 threads x 2 uint4s = 512 uint4s = 8 * 64)
    if (tid < kMlaTileK) {
      int s = -1;
      if (tid < tk) {
        s = (idx_row != nullptr) ? __ldg(idx_row + j0 + tid) : (j0 + tid);
        if (s > slot) s = -1;
      }
      s_ok[tid] = (s >= 0) ? 1 : 0;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        const int s = (idx_row != nullptr) ? __ldg(idx_row + j0 + k) : (j0 + k);
        if (s >= 0 && s <= slot) {
          s_kc[k][c] = load_kv_c_u4<FMT>(kv_c, (size_t)s, c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        const int s = (idx_row != nullptr) ? __ldg(idx_row + j0 + k) : (j0 + k);
        if (s >= 0 && s <= slot) {
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(k_pe + static_cast<size_t>(s) * kRopeDim) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256) mla_sparse_decode_batch_v2_k(const bf16* __restrict__ q_abs,
                                                                    const bf16* __restrict__ q_pe,
                                                                    const void* const* __restrict__ kv_c_ptrs_d,
                                                                    const bf16* const* __restrict__ k_pe_ptrs_d,
                                                                    const int32_t* __restrict__ seq_pos_d,
                                                                    const uint8_t* __restrict__ topk_used_d,
                                                                    const int32_t* __restrict__ topk_idx_d,
                                                                    int index_topk, const float* __restrict__ sinks,
                                                                    int n_heads, float scale, int n_splits,
                                                                    bf16* __restrict__ o_lat,
                                                                    float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const uint8_t* kc = static_cast<const uint8_t*>(kv_c_ptrs_d[m]);
  const bf16* kp = k_pe_ptrs_d[m];
  const int slot = seq_pos_d[m];
  const bool use_topk = (topk_used_d != nullptr && topk_used_d[m] != 0 && topk_idx_d != nullptr);
  const int total = use_topk ? index_topk : (slot + 1);
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int32_t* idx_row = use_topk ? (topk_idx_d + static_cast<size_t>(m) * index_topk) : nullptr;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    if (tid < kMlaTileK) {
      int s = -1;
      if (tid < tk) {
        s = (idx_row != nullptr) ? __ldg(idx_row + j0 + tid) : (j0 + tid);
        if (s > slot) s = -1;
      }
      s_ok[tid] = (s >= 0) ? 1 : 0;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        const int s = (idx_row != nullptr) ? __ldg(idx_row + j0 + k) : (j0 + k);
        if (s >= 0 && s <= slot) {
          s_kc[k][c] = load_kv_c_u4<FMT>(kc, (size_t)s, c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        const int s = (idx_row != nullptr) ? __ldg(idx_row + j0 + k) : (j0 + k);
        if (s >= 0 && s <= slot) {
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(kp + static_cast<size_t>(s) * kRopeDim) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

__global__ void __launch_bounds__(256) mla_swa_attn_v2_k(const bf16* __restrict__ q_abs,
                                                         const bf16* __restrict__ q_pe,
                                                         const bf16* __restrict__ ring_kv_c,
                                                         const bf16* __restrict__ ring_k_pe,
                                                         const bf16* __restrict__ cur_kv_c,
                                                         const bf16* __restrict__ cur_k_pe,
                                                         const float* __restrict__ sinks,
                                                         int pos0, int ring_cap, int window, int n_heads, float scale,
                                                         int n_splits, bf16* __restrict__ o_lat,
                                                         float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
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

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        const int s = s_start + j0 + k;
        if (cur_kv_c != nullptr && s >= pos0) {
          s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(cur_kv_c + static_cast<size_t>(s - pos0) * kKvLat) + c);
        } else {
          const int r = s % ring_cap;
          s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(ring_kv_c + static_cast<size_t>(r) * kKvLat) + c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        const int s = s_start + j0 + k;
        if (cur_k_pe != nullptr && s >= pos0) {
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(cur_k_pe + static_cast<size_t>(s - pos0) * kRopeDim) + c);
        } else {
          const int r = s % ring_cap;
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(ring_k_pe + static_cast<size_t>(r) * kRopeDim) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

__global__ void __launch_bounds__(256) mla_swa_decode_batch_v2_k(const bf16* __restrict__ q_abs,
                                                                 const bf16* __restrict__ q_pe,
                                                                 const void* const* __restrict__ ring_kv_c_ptrs_d,
                                                                 const bf16* const* __restrict__ ring_k_pe_ptrs_d,
                                                                 const int32_t* __restrict__ seq_pos_d,
                                                                 const float* __restrict__ sinks,
                                                                 int ring_cap, int window, int n_heads, float scale,
                                                                 int n_splits, bf16* __restrict__ o_lat,
                                                                 float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const bf16* kc = static_cast<const bf16*>(ring_kv_c_ptrs_d[m]);
  const bf16* kp = ring_k_pe_ptrs_d[m];
  const int slot = seq_pos_d[m];
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int total = slot - s_start + 1;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        const int r = (s_start + j0 + k) % ring_cap;
        s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(kc + static_cast<size_t>(r) * kKvLat) + c);
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        const int r = (s_start + j0 + k) % ring_cap;
        s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(kp + static_cast<size_t>(r) * kRopeDim) + c);
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256) dfly_mla_attn_v2_k(const bf16* __restrict__ q_abs,
                                                          const bf16* __restrict__ q_pe,
                                                          const uint8_t* __restrict__ tgt_kv_c,
                                                          const bf16* __restrict__ tgt_k_pe,
                                                          const int32_t* __restrict__ hist_idx,
                                                          int hist_n, bool dense_hist,
                                                          const bf16* __restrict__ draft_kv_c,
                                                          const bf16* __restrict__ draft_k_pe,
                                                          const float* __restrict__ sinks,
                                                          int n_heads, float scale, int n_splits,
                                                          bf16* __restrict__ o_lat,
                                                          float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int q = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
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

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    if (tid < kMlaTileK) {
      uint8_t ok = 0;
      if (tid < tk) {
        const int j = j0 + tid;
        if (j >= hist_n) {
          ok = 1;
        } else if (dense_hist) {
          ok = 1;
        } else if (hist_idx != nullptr && __ldg(hist_idx + j) >= 0) {
          ok = 1;
        }
      }
      s_ok[tid] = ok;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        const int j = j0 + k;
        if (j >= hist_n) {
          const int d = j - hist_n;
          s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(draft_kv_c + static_cast<size_t>(d) * kKvLat) + c);
        } else if (dense_hist) {
          s_kc[k][c] = load_kv_c_u4<FMT>(tgt_kv_c, (size_t)j, c);
        } else if (hist_idx != nullptr) {
          const int s = __ldg(hist_idx + j);
          if (s >= 0) s_kc[k][c] = load_kv_c_u4<FMT>(tgt_kv_c, (size_t)s, c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        const int j = j0 + k;
        if (j >= hist_n) {
          const int d = j - hist_n;
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(draft_k_pe + static_cast<size_t>(d) * kRopeDim) + c);
        } else if (dense_hist) {
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(tgt_k_pe + static_cast<size_t>(j) * kRopeDim) + c);
        } else if (hist_idx != nullptr) {
          const int s = __ldg(hist_idx + j);
          if (s >= 0) s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(tgt_k_pe + static_cast<size_t>(s) * kRopeDim) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256) dfly_mla_attn_batch_v2_k(const bf16* __restrict__ q_abs,
                                                                const bf16* __restrict__ q_pe,
                                                                const void* const* __restrict__ tgt_kv_c_ptrs_d,
                                                                const bf16* const* __restrict__ tgt_k_pe_ptrs_d,
                                                                const int32_t* const* __restrict__ hist_idx_ptrs_d,
                                                                const int32_t* __restrict__ hist_n_d,
                                                                const uint8_t* __restrict__ dense_hist_d,
                                                                const bf16* __restrict__ draft_kv_c,
                                                                const bf16* __restrict__ draft_k_pe,
                                                                const float* __restrict__ sinks,
                                                                int Q, int n_heads, float scale, int n_splits,
                                                                bf16* __restrict__ o_lat,
                                                                float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int row = static_cast<int>(blockIdx.x);
  const int seq_i = row / Q;
  const int q = row - seq_i * Q;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(row) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const uint8_t* tgt_kv_c = static_cast<const uint8_t*>(tgt_kv_c_ptrs_d[seq_i]);
  const bf16* tgt_k_pe = tgt_k_pe_ptrs_d[seq_i];
  const int32_t* hist_idx = hist_idx_ptrs_d[seq_i];
  const int hist_n = hist_n_d[seq_i];
  const bool dense_hist = (dense_hist_d[seq_i] != 0);
  const bf16* seq_dkc = draft_kv_c + static_cast<size_t>(seq_i) * Q * kKvLat;
  const bf16* seq_dkp = draft_k_pe + static_cast<size_t>(seq_i) * Q * kRopeDim;

  const int total = hist_n + q + 1;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    if (tid < kMlaTileK) {
      uint8_t ok = 0;
      if (tid < tk) {
        const int j = j0 + tid;
        if (j >= hist_n) {
          ok = 1;
        } else if (dense_hist) {
          ok = 1;
        } else if (hist_idx != nullptr && __ldg(hist_idx + j) >= 0) {
          ok = 1;
        }
      }
      s_ok[tid] = ok;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        const int j = j0 + k;
        if (j >= hist_n) {
          const int d = j - hist_n;
          s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(seq_dkc + static_cast<size_t>(d) * kKvLat) + c);
        } else if (dense_hist) {
          s_kc[k][c] = load_kv_c_u4<FMT>(tgt_kv_c, (size_t)j, c);
        } else if (hist_idx != nullptr) {
          const int s = __ldg(hist_idx + j);
          if (s >= 0) s_kc[k][c] = load_kv_c_u4<FMT>(tgt_kv_c, (size_t)s, c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        const int j = j0 + k;
        if (j >= hist_n) {
          const int d = j - hist_n;
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(seq_dkp + static_cast<size_t>(d) * kRopeDim) + c);
        } else if (dense_hist) {
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(tgt_k_pe + static_cast<size_t>(j) * kRopeDim) + c);
        } else if (hist_idx != nullptr) {
          const int s = __ldg(hist_idx + j);
          if (s >= 0) s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(tgt_k_pe + static_cast<size_t>(s) * kRopeDim) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

// =================================================================================================
// 4. KV cache write kernels (128 threads/block = 1024 B kv_c + 128 B k_pe via uint2)
// =================================================================================================
template <Hy4KvFmt FMT>
__device__ __forceinline__ void write_kv_row(const bf16* src, uint8_t* dst, int t) {
  if constexpr (FMT == Hy4KvFmt::BF16)
    reinterpret_cast<uint2*>(dst)[t] = reinterpret_cast<const uint2*>(src)[t];
  else {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int d = t + pass * 128;
      store_kv_dim<FMT, false>(dst, d, bf2f(src[d]));
    }
  }
}

__global__ void indexer_write_ring_k(const bf16* src, bf16* ring, int off, int pos0, int cap) {
  const int m = off + blockIdx.x;
  const size_t slot = (size_t)(pos0 + m) % cap;
  reinterpret_cast<uint2*>(ring + slot * kIdxDim)[threadIdx.x] =
      reinterpret_cast<const uint2*>(src + (size_t)m * kIdxDim)[threadIdx.x];
}

template <Hy4KvFmt FMT>
__global__ void kv_write_linear_k(const bf16* __restrict__ kv_c_in, const bf16* __restrict__ k_pe_in,
                                  uint8_t* __restrict__ kv_c_cache, bf16* __restrict__ k_pe_cache, int pos0) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t dst_slot = static_cast<size_t>(pos0) + m;
  const int t = threadIdx.x;
  write_kv_row<FMT>(kv_c_in + m * kKvLat, kv_c_cache + dst_slot * hy4_kv_c_row_bytes(FMT), t);
  if (t < 16) {
    reinterpret_cast<uint2*>(k_pe_cache + dst_slot * kRopeDim)[t] =
        reinterpret_cast<const uint2*>(k_pe_in + m * kRopeDim)[t];
  }
}

__global__ void kv_write_ring_k(const bf16* __restrict__ kv_c_in, const bf16* __restrict__ k_pe_in,
                                bf16* __restrict__ ring_kv_c, bf16* __restrict__ ring_k_pe,
                                int pos0, int ring_cap) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t dst_slot = static_cast<size_t>((pos0 + static_cast<int>(m)) % ring_cap);
  const int t = threadIdx.x;
  reinterpret_cast<uint2*>(ring_kv_c + dst_slot * kKvLat)[t] =
      reinterpret_cast<const uint2*>(kv_c_in + m * kKvLat)[t];
  if (t < 16) {
    reinterpret_cast<uint2*>(ring_k_pe + dst_slot * kRopeDim)[t] =
        reinterpret_cast<const uint2*>(k_pe_in + m * kRopeDim)[t];
  }
}

template <Hy4KvFmt FMT>
__global__ void kv_write_batch_k(const bf16* __restrict__ kv_c_in, const bf16* __restrict__ k_pe_in,
                                 void* const* __restrict__ kv_c_ptrs_d, bf16* const* __restrict__ k_pe_ptrs_d,
                                 const int32_t* __restrict__ seq_pos_d, int ring_cap_or_0) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  int slot = seq_pos_d[m];
  if (ring_cap_or_0 > 0) slot %= ring_cap_or_0;
  const size_t dst_slot = static_cast<size_t>(slot);
  const int t = threadIdx.x;
  write_kv_row<FMT>(kv_c_in + m * kKvLat,
                    static_cast<uint8_t*>(kv_c_ptrs_d[m]) + dst_slot * hy4_kv_c_row_bytes(FMT), t);
  if (t < 16) {
    reinterpret_cast<uint2*>(k_pe_ptrs_d[m] + dst_slot * kRopeDim)[t] =
        reinterpret_cast<const uint2*>(k_pe_in + m * kRopeDim)[t];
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

  for (int base = first; base <= last; base += kTcK) {
    // Stage 32 keys (kv_c [32, 512] + k_pe [32, 64]) into SMEM via 16-byte cp.async.
    for (int i = tid; i < kTcK * (kKvLat / 8); i += 128) {
      const int kr = i >> 6, c8 = (i & 63) << 3;
      const int token = base + kr;
      bf16* dst = &S.k_c[kr][c8];
      if (token <= last) {
        const bool current = (token >= pos0);
        const int row = current ? (token - pos0) : (token % ring_cap);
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
        const int row = current ? (token - pos0) : (token % ring_cap);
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
      S.sp.scores[qr][kr] = (m0 + qr < M && key <= pos && key >= pos - 511) ? (dot[j] * scale) : -INFINITY;
    }
    __syncthreads();

    // Online softmax over 32 keys (4 queries/warp, 1 lane/key) -> BF16 probs[16][32] + per-query alpha[16].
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
      const float alpha = __expf(mx[qi] - next_max);
      const float p = (v > -1e29f) ? __expf(v - next_max) : 0.f;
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
  const float sink = sinks ? sinks[head] : -INFINITY;
  if (lane == 0) {
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      const int qr = warp + qi * 4;
      const float m_fin = fmaxf(mx[qi], sink);
      const float alpha = __expf(mx[qi] - m_fin);
      const float z = den[qi] * alpha + (sinks ? __expf(sink - m_fin) : 0.f);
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
    indexer_pool_groups_k<FMT><<<n_groups, kIdxDim, 0, st>>>(
      tok_k_cache, cur_tok_k, cur_pos0, cur_len, ring_cap, w.kv_proj.as<float>(), w.kg_proj.as<float>(), w.ape.as<float>(), w.key_norm.as<float>(),
      pos_3d_cache, g_start, rms_eps, rope_theta, sec1, sec2, static_cast<uint8_t*>(grp_k_cache), coefficients, coeff_group0);
  });
  CUDA_CHECK(cudaGetLastError());
}

void hy4_indexer_write_ring(const bf16* cur_tok_k, bf16* ring_tok_k, int M, int pos0, int ring_cap, cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(ring_cap > 0 && pos0 >= 0, "Hy4 indexer ring: invalid shape");
  const int count = std::min(M, ring_cap);
  indexer_write_ring_k<<<count, 32, 0, st>>>(cur_tok_k, ring_tok_k, M - count, pos0, ring_cap);
  CUDA_CHECK(cudaGetLastError());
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
      indexer_score_tc_k<FMT, 1><<<dim3(1, gy), 256, 0, st>>>(q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    } else if (M == 2) {
      indexer_score_tc_k<FMT, 2><<<dim3(1, gy), 256, 0, st>>>(q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    } else if (M <= 4) {
      indexer_score_tc_k<FMT, 4><<<dim3(1, gy), 256, 0, st>>>(q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    } else {
      indexer_score_tc_k<FMT, 8><<<dim3((M + kTcQueries - 1) / kTcQueries, gy), 256, 0, st>>>(
          q_rot, head_w, kp, q_slots_d, M, num_groups, scores_scratch_d);
    }
  });
  CUDA_CHECK(cudaGetLastError());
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
  indexer_select_expand_k<<<M, kSelThreads, 0, st>>>(
      scores_d, q_slots_d, num_groups, group_topk, index_topk, topk_idx_d, topk_cnt_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mla_sparse_attn_reference(const bf16* q_abs, const bf16* q_pe, const void* kv_c, const bf16* k_pe,
                         const float* sinks, const int32_t* topk_idx, int index_topk,
                         int M, int pos0, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || n_heads <= 0) return;
  const int est_len = (topk_idx != nullptr) ? index_topk : (pos0 + M);
  const int n_splits = choose_splits(M, n_heads, est_len);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    mla_sparse_attn_v2_k<FMT><<<dim3(M, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, static_cast<const uint8_t*>(kv_c), k_pe, sinks, topk_idx, index_topk, pos0, n_heads, scale, n_splits, o_lat, po, pml);
  });
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(M, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mla_sparse_decode_batch(const bf16* q_abs, const bf16* q_pe, const void* const* kv_c_ptrs_d,
                                 const bf16* const* k_pe_ptrs_d, const int32_t* seq_pos_d,
                                 const uint8_t* topk_used_d, const int32_t* topk_idx_d, int index_topk,
                                 const float* sinks, int M, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0 || n_heads <= 0) return;
  const int n_splits = choose_splits(M, n_heads, index_topk);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    mla_sparse_decode_batch_v2_k<FMT><<<dim3(M, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, kv_c_ptrs_d, k_pe_ptrs_d, seq_pos_d, topk_used_d, topk_idx_d, index_topk,
      sinks, n_heads, scale, n_splits, o_lat, po, pml);
  });
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(M, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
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
  const int n_splits = choose_splits(M, n_heads, est_len);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  mla_swa_attn_v2_k<<<dim3(M, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, ring_kv_c, ring_k_pe, cur_kv_c, cur_k_pe, sinks, pos0, ring_cap, window, n_heads, scale, n_splits, o_lat, po, pml);
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(M, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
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
  if (!force_hg32 && n_heads % 64 == 0)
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
  const int n_splits = choose_splits(M, n_heads, window);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  mla_swa_decode_batch_v2_k<<<dim3(M, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, ring_kv_c_ptrs_d, ring_k_pe_ptrs_d, seq_pos_d, sinks, ring_cap, window, n_heads, scale,
      n_splits, o_lat, po, pml);
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(M, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_kv_write_linear(const bf16* kv_c_in, const bf16* k_pe_in, void* kv_c_cache, bf16* k_pe_cache,
                         int M, int pos0, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0) return;
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    kv_write_linear_k<FMT><<<M, 128, 0, st>>>(kv_c_in, k_pe_in, static_cast<uint8_t*>(kv_c_cache), k_pe_cache, pos0);
  });
  CUDA_CHECK(cudaGetLastError());
}

void hy4_kv_write_ring(const bf16* kv_c_in, const bf16* k_pe_in, bf16* ring_kv_c, bf16* ring_k_pe,
                       int M, int pos0, int ring_cap, cudaStream_t st) {
  if (M <= 0) return;
  kv_write_ring_k<<<M, 128, 0, st>>>(kv_c_in, k_pe_in, ring_kv_c, ring_k_pe, pos0, ring_cap);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_kv_write_batch(const bf16* kv_c_in, const bf16* k_pe_in, void* const* kv_c_ptrs_d,
                        bf16* const* k_pe_ptrs_d, const int32_t* seq_pos_d, int M, int ring_cap_or_0,
                        cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (M <= 0) return;
  hy4_dispatch_kv_fmt(ring_cap_or_0 ? Hy4KvFmt::BF16 : kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    kv_write_batch_k<FMT><<<M, 128, 0, st>>>(kv_c_in, k_pe_in, kv_c_ptrs_d, k_pe_ptrs_d, seq_pos_d, ring_cap_or_0);
  });
  CUDA_CHECK(cudaGetLastError());
}

void hy4_dfly_mla_attn(const bf16* q_abs, const bf16* q_pe,
                       const void* tgt_kv_c, const bf16* tgt_k_pe,
                       const int32_t* hist_idx, int hist_n, bool dense_hist,
                       const bf16* draft_kv_c, const bf16* draft_k_pe,
                       const float* sinks, int Q, int n_heads, float scale, bf16* o_lat, cudaStream_t st, Hy4KvFmt kv_fmt) {
  if (Q <= 0 || n_heads <= 0) return;
  const int n_splits = choose_splits(Q, n_heads, hist_n + Q);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    dfly_mla_attn_v2_k<FMT><<<dim3(Q, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, static_cast<const uint8_t*>(tgt_kv_c), tgt_k_pe, hist_idx, hist_n, dense_hist,
      draft_kv_c, draft_k_pe, sinks, n_heads, scale, n_splits, o_lat, po, pml);
  });
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(Q, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
}

int hy4_dfly_mla_splits(int S, int Q, int n_heads, int max_hist_n) {
  if (S <= 0 || Q <= 0 || n_heads <= 0) return 1;
  const int n_splits = choose_splits(S * Q, n_heads, max_hist_n + Q);
  // Pre-allocate split-K scratch outside CUDA Graph capture.
  if (n_splits > 1) (void)splitk_scratch();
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
  n_splits = std::max(1, n_splits);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    dfly_mla_attn_batch_v2_k<FMT><<<dim3(M, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, tgt_kv_c_ptrs_d, tgt_k_pe_ptrs_d, hist_idx_ptrs_d, hist_n_d, dense_hist_d,
      draft_kv_c, draft_k_pe, sinks, Q, n_heads, scale, n_splits, o_lat, po, pml);
  });
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(M, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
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

__global__ void __launch_bounds__(256)
mla_swa_tree_attn_k(const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
                    const bf16* __restrict__ ring_kv_c, const bf16* __restrict__ ring_k_pe,
                    const bf16* __restrict__ tree_kv_c, const bf16* __restrict__ tree_k_pe,
                    const int16_t* __restrict__ tree_depth_d, const uint64_t* __restrict__ tree_anc_mask_d,
                    const float* __restrict__ sinks, int pos0, int ring_cap, int window,
                    int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
                    float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int d = static_cast<int>(tree_depth_d[m]);
  const uint64_t anc = tree_anc_mask_d[m];
  const int slot = pos0 + d;
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int n_hist = (pos0 > s_start) ? (pos0 - s_start) : 0;
  const int total = n_hist + (m + 1);
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  auto resolve = [&](int vidx, bool& is_tree, int& idx_out) -> bool {
    if (vidx < n_hist) {
      is_tree = false;
      idx_out = (s_start + vidx) % ring_cap;
      return true;
    }
    is_tree = true;
    const int j = vidx - n_hist;
    idx_out = j;
    return (j >= 0 && j <= m) && (((anc >> j) & 1ULL) != 0) &&
           (pos0 + static_cast<int>(tree_depth_d[j]) >= s_start);
  };

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    if (tid < kMlaTileK) {
      bool is_t = false;
      int idx_o = 0;
      s_ok[tid] = (tid < tk && resolve(j0 + tid, is_t, idx_o)) ? 1 : 0;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        bool is_t = false;
        int idx_o = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          const bf16* src = is_t ? (tree_kv_c + static_cast<size_t>(idx_o) * kKvLat)
                                 : (ring_kv_c + static_cast<size_t>(idx_o) * kKvLat);
          s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(src) + c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        bool is_t = false;
        int idx_o = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          const bf16* src = is_t ? (tree_k_pe + static_cast<size_t>(idx_o) * kRopeDim)
                                 : (ring_k_pe + static_cast<size_t>(idx_o) * kRopeDim);
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(src) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

__global__ void __launch_bounds__(256)
mla_swa_tree_attn_graphed_k(const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
                            const void* const* __restrict__ ring_kv_c_ptrs_d,
                            const bf16* const* __restrict__ ring_k_pe_ptrs_d,
                            const bf16* __restrict__ tree_kv_c, const bf16* __restrict__ tree_k_pe,
                            const int32_t* __restrict__ pos0_d,
                            const int16_t* __restrict__ tree_depth_d, const uint64_t* __restrict__ tree_anc_mask_d,
                            const float* __restrict__ sinks, int ring_cap, int window,
                            int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
                            float* __restrict__ part_o, float* __restrict__ part_ml) {
  const bf16* ring_kv_c = static_cast<const bf16*>(ring_kv_c_ptrs_d[0]);
  const bf16* ring_k_pe = ring_k_pe_ptrs_d[0];
  const int pos0 = pos0_d[0];

  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const int d = static_cast<int>(tree_depth_d[m]);
  const uint64_t anc = tree_anc_mask_d[m];
  const int slot = pos0 + d;
  const int s_start = (slot - window + 1 > 0) ? (slot - window + 1) : 0;
  const int n_hist = (pos0 > s_start) ? (pos0 - s_start) : 0;
  const int total = n_hist + (m + 1);
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  auto resolve = [&](int vidx, bool& is_tree, int& idx_out) -> bool {
    if (vidx < n_hist) {
      is_tree = false;
      idx_out = (s_start + vidx) % ring_cap;
      return true;
    }
    is_tree = true;
    const int j = vidx - n_hist;
    idx_out = j;
    return (j >= 0 && j <= m) && (((anc >> j) & 1ULL) != 0) &&
           (pos0 + static_cast<int>(tree_depth_d[j]) >= s_start);
  };

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    if (tid < kMlaTileK) {
      bool is_t = false;
      int idx_o = 0;
      s_ok[tid] = (tid < tk && resolve(j0 + tid, is_t, idx_o)) ? 1 : 0;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        bool is_t = false;
        int idx_o = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          const bf16* src = is_t ? (tree_kv_c + static_cast<size_t>(idx_o) * kKvLat)
                                 : (ring_kv_c + static_cast<size_t>(idx_o) * kKvLat);
          s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(src) + c);
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        bool is_t = false;
        int idx_o = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          const bf16* src = is_t ? (tree_k_pe + static_cast<size_t>(idx_o) * kRopeDim)
                                 : (ring_k_pe + static_cast<size_t>(idx_o) * kRopeDim);
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(src) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

template <Hy4KvFmt FMT>
__global__ void __launch_bounds__(256)
mla_sparse_tree_attn_k(const bf16* __restrict__ q_abs, const bf16* __restrict__ q_pe,
                       const uint8_t* __restrict__ hist_kv_c, const bf16* __restrict__ hist_k_pe,
                       const bf16* __restrict__ tree_kv_c, const bf16* __restrict__ tree_k_pe,
                       const uint64_t* __restrict__ tree_anc_mask_d,
                       const float* __restrict__ sinks, const int32_t* __restrict__ topk_idx,
                       int index_topk, int hist_grouped_end, int pos0,
                       int n_heads, float scale, int n_splits, bf16* __restrict__ o_lat,
                       float* __restrict__ part_o, float* __restrict__ part_ml) {
  const int m = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tid = threadIdx.x;
  const int h = static_cast<int>(blockIdx.y) * kMlaHeadsPerBlk + warp;
  const int sp = static_cast<int>(blockIdx.z);
  const bool active = (h < n_heads);
  const size_t qh = static_cast<size_t>(m) * n_heads + (active ? h : 0);

  MlaWarpState st;
  if (active) mla_warp_init(st, q_abs + qh * kKvLat, q_pe + qh * kRopeDim, sinks, h, scale, lane, n_splits == 1);

  const uint64_t anc = tree_anc_mask_d[m];
  const bool has_topk = (topk_idx != nullptr);
  const int n_seg0 = has_topk ? index_topk : pos0;
  const int n_seg1 = has_topk ? ((pos0 > hist_grouped_end) ? (pos0 - hist_grouped_end) : 0) : 0;
  const int n_seg2 = m + 1;
  const int total = n_seg0 + n_seg1 + n_seg2;
  const int per = (total + n_splits - 1) / n_splits;
  const int beg = sp * per;
  const int end = (beg + per < total) ? (beg + per) : total;
  const int32_t* idx_row = has_topk ? (topk_idx + static_cast<size_t>(m) * index_topk) : nullptr;

  __shared__ uint4 s_kc[kMlaTileK][64];
  __shared__ uint4 s_kp[kMlaTileK][8];
  __shared__ uint8_t s_ok[kMlaTileK];

  auto resolve = [&](int vidx, bool& is_tree, int& idx_out) -> bool {
    if (vidx < n_seg0) {
      is_tree = false;
      const int s = has_topk ? __ldg(idx_row + vidx) : vidx;
      idx_out = s;
      return has_topk ? (s >= 0 && s < hist_grouped_end) : (s >= 0 && s < pos0);
    }
    if (vidx < n_seg0 + n_seg1) {
      is_tree = false;
      idx_out = hist_grouped_end + (vidx - n_seg0);
      return true;
    }
    is_tree = true;
    const int j = vidx - (n_seg0 + n_seg1);
    idx_out = j;
    return (j >= 0 && j <= m) && (((anc >> j) & 1ULL) != 0);
  };

  for (int j0 = beg; j0 < end; j0 += kMlaTileK) {
    const int tk = (j0 + kMlaTileK <= end) ? kMlaTileK : (end - j0);
    if (tid < kMlaTileK) {
      bool is_t = false;
      int idx_o = 0;
      s_ok[tid] = (tid < tk && resolve(j0 + tid, is_t, idx_o)) ? 1 : 0;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 256 + tid;
      const int k = idx >> 6;
      const int c = idx & 63;
      if (k < tk) {
        bool is_t = false;
        int idx_o = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          if (is_t) {
            s_kc[k][c] = __ldg(reinterpret_cast<const uint4*>(tree_kv_c + static_cast<size_t>(idx_o) * kKvLat) + c);
          } else {
            s_kc[k][c] = load_kv_c_u4<FMT>(hist_kv_c, static_cast<size_t>(idx_o), c);
          }
        }
      }
    }
    if (tid < 64) {
      const int k = tid >> 3;
      const int c = tid & 7;
      if (k < tk) {
        bool is_t = false;
        int idx_o = 0;
        if (resolve(j0 + k, is_t, idx_o)) {
          const bf16* src = is_t ? (tree_k_pe + static_cast<size_t>(idx_o) * kRopeDim)
                                 : (hist_k_pe + static_cast<size_t>(idx_o) * kRopeDim);
          s_kp[k][c] = __ldg(reinterpret_cast<const uint4*>(src) + c);
        }
      }
    }
    __syncthreads();

    if (active) {
      for (int k = 0; k < tk; ++k) {
        if (!s_ok[k]) continue;
        mla_warp_step_smem(st, s_kc[k], s_kp[k], lane);
      }
    }
    __syncthreads();
  }

  if (active) mla_warp_finish(st, qh, sp, n_splits, lane, o_lat, part_o, part_ml);
}

__global__ void __launch_bounds__(128)
tree_gather_bf16_k(const bf16* __restrict__ src, const int16_t* __restrict__ acc_nodes_d,
                   int D_u4, bf16* __restrict__ dst) {
  const int k = static_cast<int>(blockIdx.x);
  const int ni = static_cast<int>(acc_nodes_d[k]);
  const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(ni) * (D_u4 << 3));
  uint4* d4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(k) * (D_u4 << 3));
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
  const int n_splits = choose_splits(B, n_heads, max_kv);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  mla_swa_tree_attn_k<<<dim3(B, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, ring_kv_c, ring_k_pe, tree_kv_c, tree_k_pe, tree_depth_d, tree_anc_mask_d,
      sinks, pos0, ring_cap, window, n_heads, scale, n_splits, o_lat, po, pml);
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(B, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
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
  const int n_splits = choose_splits(B, n_heads, max_kv);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  hy4_dispatch_kv_fmt(kv_fmt, [&](auto tag) {
    constexpr Hy4KvFmt FMT = decltype(tag)::value;
    mla_sparse_tree_attn_k<FMT><<<dim3(B, n_hg, n_splits), 256, 0, st>>>(
        q_abs, q_pe, static_cast<const uint8_t*>(hist_kv_c), hist_k_pe, tree_kv_c, tree_k_pe,
        tree_anc_mask_d, sinks, topk_idx, index_topk, hist_grouped_end, pos0,
        n_heads, scale, n_splits, o_lat, po, pml);
  });
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(B, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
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
  const int n_splits = choose_splits(B, n_heads, max_kv);
  const int n_hg = (n_heads + kMlaHeadsPerBlk - 1) / kMlaHeadsPerBlk;
  float* po = nullptr;
  float* pml = nullptr;
  if (n_splits > 1) {
    auto& sc = splitk_scratch();
    po = sc.part_o;
    pml = sc.part_ml;
  }
  mla_swa_tree_attn_graphed_k<<<dim3(B, n_hg, n_splits), 256, 0, st>>>(
      q_abs, q_pe, ring_kv_c_ptrs_d, ring_k_pe_ptrs_d, tree_kv_c, tree_k_pe, pos0_d,
      tree_depth_d, tree_anc_mask_d, sinks, ring_cap, window, n_heads, scale, n_splits, o_lat, po, pml);
  if (n_splits > 1) {
    mla_splitk_reduce_k<<<dim3(B, n_heads), 128, 0, st>>>(po, pml, sinks, n_heads, n_splits, o_lat);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_tree_gather_bf16(const bf16* src, const int16_t* acc_nodes_d, int K, int D, bf16* dst, cudaStream_t st) {
  if (K <= 0 || D <= 0) return;
  HIVE_CHECK(D % 8 == 0, "hy4_tree_gather_bf16: D must be divisible by 8");
  tree_gather_bf16_k<<<K, 128, 0, st>>>(src, acc_nodes_d, D >> 3, dst);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
