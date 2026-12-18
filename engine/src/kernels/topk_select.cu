// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Per-row top-k v2 — single-block radix select (fp32 keys). Avoids a full CUB sort for decode (M=1, large T), and can be put into a
// CUDA graph when the kernel arguments come from mapped memory. Result = top-k indices in ascending order (padded with -1 when a row has
// fewer than k valid candidates). Ties go to the smaller index.
//   (1) map keys to sortable uint32 (sign flip) (2) four 8-bit digit histograms determine the digits of the k-th value
//   (3) collect everything above the threshold (values equal to the threshold from the front) (4) in-block sort (bitonic, k <= 2048)
#include "hive/model_kernels.h"

#include <algorithm>
#include <cstdlib>

namespace hive::k {

namespace {
constexpr int TPK_THREADS = 1024;
constexpr int kFastBins = 2048;       // 11-bit top digit (sign + full exponent + top 2 mantissa bits)
constexpr int kFastCandCap = 16384;   // compacted candidate cap per row (11-bit bin typically holds ~100..2,000 items even at T=262K)
constexpr int kFastMaxK = 2048;
constexpr int kFastMaxM = 512;

__device__ inline uint32_t f2ord(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // so that larger values become larger integers
}

struct TopkMeta {
  int32_t bin11;
  int32_t need;
  int32_t gt_cnt;
  int32_t cand_cnt;
  int32_t T;
  int32_t keff;
  int32_t overflow;
  int32_t pad;
};

struct TopkWsView {
  int32_t* hist;      // [M, kFastBins]
  TopkMeta* meta;     // [M]
  int32_t* gt_idx;    // [M, kFastMaxK]
  int32_t* cand_idx;  // [M, kFastCandCap]
  uint32_t* cand_ord; // [M, kFastCandCap]
};

inline size_t topk_al256(size_t x) { return (x + 255) & ~size_t(255); }

inline TopkWsView topk_ws_view(void* ws, int M) {
  uint8_t* p = static_cast<uint8_t*>(ws);
  TopkWsView v{};
  v.hist = reinterpret_cast<int32_t*>(p);
  p += topk_al256((size_t)M * kFastBins * sizeof(int32_t));
  v.meta = reinterpret_cast<TopkMeta*>(p);
  p += topk_al256((size_t)M * sizeof(TopkMeta));
  v.gt_idx = reinterpret_cast<int32_t*>(p);
  p += topk_al256((size_t)M * kFastMaxK * sizeof(int32_t));
  v.cand_idx = reinterpret_cast<int32_t*>(p);
  p += topk_al256((size_t)M * kFastCandCap * sizeof(int32_t));
  v.cand_ord = reinterpret_cast<uint32_t*>(p);
  return v;
}

__global__ void __launch_bounds__(256) topk_hist11_kernel(const float* __restrict__ keys, const int32_t* __restrict__ T_rows,
                                                          int T_in, int k, int row_stride, int P, int32_t* __restrict__ g_hist) {
  __shared__ int32_t sh[kFastBins];
  const int row = blockIdx.y;
  const int T = T_rows ? min(T_rows[row], T_in) : T_in;
  if (T <= k) return;
  const int slice = (T + P - 1) / P;
  const int t0 = (int)blockIdx.x * slice;
  const int t1 = min(T, t0 + slice);
  if (t0 >= t1) return;
  const int tid = threadIdx.x;
  for (int b = tid; b < kFastBins; b += 256) sh[b] = 0;
  __syncthreads();
  const float* kr = keys + (size_t)row * row_stride;
  int t = t0;
  // Vectorized float4 scan when aligned on 16-byte boundary.
  const uintptr_t addr0 = reinterpret_cast<uintptr_t>(kr + t0);
  const int mis = (int)((addr0 >> 2) & 3);
  const int head_end = mis ? min(t1, t0 + (4 - mis)) : t0;
  for (int i = t0 + tid; i < head_end; i += 256) atomicAdd(&sh[f2ord(kr[i]) >> 21], 1);
  t = head_end;
  const int n4 = (t1 - t) >> 2;
  const float4* kr4 = reinterpret_cast<const float4*>(kr + t);
  for (int i = tid; i < n4; i += 256) {
    const float4 v = __ldg(kr4 + i);
    atomicAdd(&sh[f2ord(v.x) >> 21], 1);
    atomicAdd(&sh[f2ord(v.y) >> 21], 1);
    atomicAdd(&sh[f2ord(v.z) >> 21], 1);
    atomicAdd(&sh[f2ord(v.w) >> 21], 1);
  }
  const int tail0 = t + (n4 << 2);
  for (int i = tail0 + tid; i < t1; i += 256) atomicAdd(&sh[f2ord(kr[i]) >> 21], 1);
  __syncthreads();
  int32_t* gh = g_hist + (size_t)row * kFastBins;
  for (int b = tid; b < kFastBins; b += 256) {
    const int c = sh[b];
    if (c) atomicAdd(gh + b, c);
  }
}

__global__ void __launch_bounds__(256) topk_thresh11_kernel(const int32_t* __restrict__ T_rows, int T_in, int k,
                                                            const int32_t* __restrict__ g_hist, TopkMeta* __restrict__ metas) {
  __shared__ int32_t sh[kFastBins];
  __shared__ int32_t wsum[8];
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int T = T_rows ? min(T_rows[row], T_in) : T_in;
  const int keff = min(k, T);
  if (T <= k) {
    if (tid == 0) metas[row] = TopkMeta{0, 0, 0, 0, T, keff, 0, 0};
    return;
  }
  const int32_t* gh = g_hist + (size_t)row * kFastBins;
  // Reverse order (r = 2047 - b) so descending cumulative sum becomes a forward prefix scan.
  for (int i = tid; i < kFastBins; i += 256) sh[i] = gh[kFastBins - 1 - i];
  __syncthreads();
  // Each thread sums 8 reversed bins.
  const int base = tid * 8;
  int loc = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) loc += sh[base + j];
  int inc = loc;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) wsum[warp] = inc;
  __syncthreads();
  if (tid == 0) {
    int acc = 0;
    int bw = 0;
    for (int w = 0; w < 8; ++w) {
      if (acc + wsum[w] > keff - 1) { bw = w; break; }
      acc += wsum[w];
    }
    const int need_r = keff - 1;
    int r = bw * 256;
    for (; r < kFastBins; ++r) {
      const int c = sh[r];
      if (acc + c > need_r) {
        const int bin11 = kFastBins - 1 - r;
        metas[row] = TopkMeta{bin11, need_r - acc, 0, 0, T, keff, c > kFastCandCap ? 1 : 0, 0};
        return;
      }
      acc += c;
    }
    metas[row] = TopkMeta{0, 0, 0, 0, T, keff, 1, 0};
  }
}

__global__ void __launch_bounds__(256) topk_compact11_kernel(const float* __restrict__ keys, int row_stride, int P,
                                                             TopkMeta* __restrict__ metas, int32_t* __restrict__ gt_idx,
                                                             int32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_ord) {
  const int row = blockIdx.y;
  const TopkMeta m = metas[row];
  if (m.T <= m.keff || m.overflow) return;
  const int T = m.T;
  const int slice = (T + P - 1) / P;
  const int t0 = (int)blockIdx.x * slice;
  const int t1 = min(T, t0 + slice);
  if (t0 >= t1) return;
  const uint32_t b11 = (uint32_t)m.bin11;
  const int keff = m.keff;
  const float* kr = keys + (size_t)row * row_stride;
  int32_t* gt_row = gt_idx + (size_t)row * kFastMaxK;
  int32_t* ci_row = cand_idx + (size_t)row * kFastCandCap;
  uint32_t* co_row = cand_ord + (size_t)row * kFastCandCap;
  const int tid = threadIdx.x;
  auto emit = [&](int idx, float val) {
    const uint32_t u = f2ord(val);
    const uint32_t d = u >> 21;
    if (d > b11) {
      const int p = atomicAdd(&metas[row].gt_cnt, 1);
      if (p < keff) gt_row[p] = idx;
    } else if (d == b11) {
      const int p = atomicAdd(&metas[row].cand_cnt, 1);
      if (p < kFastCandCap) {
        ci_row[p] = idx;
        co_row[p] = u;
      }
    }
  };
  const uintptr_t addr0 = reinterpret_cast<uintptr_t>(kr + t0);
  const int mis = (int)((addr0 >> 2) & 3);
  const int head_end = mis ? min(t1, t0 + (4 - mis)) : t0;
  for (int i = t0 + tid; i < head_end; i += 256) emit(i, kr[i]);
  const int t = head_end;
  const int n4 = (t1 - t) >> 2;
  const float4* kr4 = reinterpret_cast<const float4*>(kr + t);
  for (int i = tid; i < n4; i += 256) {
    const float4 v = __ldg(kr4 + i);
    const int base = t + (i << 2);
    emit(base + 0, v.x);
    emit(base + 1, v.y);
    emit(base + 2, v.z);
    emit(base + 3, v.w);
  }
  const int tail0 = t + (n4 << 2);
  for (int i = tail0 + tid; i < t1; i += 256) emit(i, kr[i]);
}

__global__ void __launch_bounds__(TPK_THREADS) topk_finish11_kernel(const float* __restrict__ keys, int k, int row_stride,
                                                                    const TopkMeta* __restrict__ metas,
                                                                    const int32_t* __restrict__ gt_idx,
                                                                    const int32_t* __restrict__ cand_idx,
                                                                    const uint32_t* __restrict__ cand_ord,
                                                                    int32_t* __restrict__ out, int out_stride) {
  __shared__ int32_t hist[32][128];   // 16 KB: 7-bit digit histogram per warp
  __shared__ int32_t sel[kFastMaxK];  // 8 KB
  __shared__ int32_t eqbuf[1024];     // 4 KB
  __shared__ uint32_t prefix;
  __shared__ int32_t need;
  __shared__ int32_t cursor;
  __shared__ int32_t eq_cursor;
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
  const TopkMeta m = metas[row];
  const int T = m.T, keff = m.keff;
  const float* kr = keys + (size_t)row * row_stride;
  int K2 = 1;
  while (K2 < k) K2 <<= 1;

  if (T <= k) {
    for (int i = tid; i < K2; i += TPK_THREADS) {
      if (i < T && kr[i] != -INFINITY) sel[i] = i;
      else sel[i] = 0x7FFFFFFF;
    }
    __syncthreads();
    for (int size = 2; size <= K2; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        for (int i = tid; i < K2; i += TPK_THREADS) {
          const int j = i ^ stride;
          if (j > i) {
            const bool up = ((i & size) == 0);
            const int32_t a = sel[i], b2 = sel[j];
            if ((a > b2) == up) { sel[i] = b2; sel[j] = a; }
          }
        }
        __syncthreads();
      }
    }
    for (int i = tid; i < k; i += TPK_THREADS) out[(size_t)row * out_stride + i] = sel[i] == 0x7FFFFFFF ? -1 : sel[i];
    return;
  }

  const bool use_cand = !m.overflow && m.cand_cnt <= kFastCandCap;
  const int ncand = m.cand_cnt;
  const int32_t* gt_row = gt_idx + (size_t)row * kFastMaxK;
  const int32_t* ci_row = cand_idx + (size_t)row * kFastCandCap;
  const uint32_t* co_row = cand_ord + (size_t)row * kFastCandCap;

  if (tid == 0) {
    prefix = ((uint32_t)m.bin11) << 21;
    need = m.need;
    cursor = use_cand ? min(m.gt_cnt, keff) : 0;
    eq_cursor = 0;
  }
  if (use_cand) {
    const int ng = min(m.gt_cnt, keff);
    for (int i = tid; i < ng; i += TPK_THREADS) sel[i] = gt_row[i];
  }
  __syncthreads();

  // 3 passes of 7 bits each covering bits [20..14], [13..7], [6..0].
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = 14 - pass * 7;
    const uint32_t mask = 0xFFFFFFFFu << (shift + 7);
    for (int i = tid; i < 32 * 128; i += TPK_THREADS) (&hist[0][0])[i] = 0;
    __syncthreads();
    if (use_cand) {
      for (int c = tid; c < ncand; c += TPK_THREADS) {
        const uint32_t u = co_row[c];
        if ((u & mask) == prefix) atomicAdd(&hist[warp][(u >> shift) & 0x7Fu], 1);
      }
    } else {
      for (int t = tid; t < T; t += TPK_THREADS) {
        const uint32_t u = f2ord(kr[t]);
        if ((u & mask) == prefix) atomicAdd(&hist[warp][(u >> shift) & 0x7Fu], 1);
      }
    }
    __syncthreads();
    if (tid < 128) {
      int sum = 0;
      for (int w = 0; w < 32; ++w) sum += hist[w][tid];
      hist[0][tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
      int acc = 0, bin = 0;
      for (int b = 127; b >= 0; --b) {
        if (acc + hist[0][b] > need) { bin = b; break; }
        acc += hist[0][b];
      }
      need -= acc;
      prefix |= ((uint32_t)bin) << shift;
    }
    __syncthreads();
  }

  const uint32_t thr = prefix;
  if (use_cand) {
    for (int c = tid; c < ncand; c += TPK_THREADS) {
      const uint32_t u = co_row[c];
      if (u > thr) {
        const int p = atomicAdd(&cursor, 1);
        if (p < keff) sel[p] = ci_row[c];
      } else if (u == thr) {
        const int p = atomicAdd(&eq_cursor, 1);
        if (p < 1024) eqbuf[p] = ci_row[c];
      }
    }
  } else {
    for (int t = tid; t < T; t += TPK_THREADS) {
      const uint32_t u = f2ord(kr[t]);
      if (u > thr) {
        const int p = atomicAdd(&cursor, 1);
        if (p < keff) sel[p] = t;
      } else if (u == thr) {
        const int p = atomicAdd(&eq_cursor, 1);
        if (p < 1024) eqbuf[p] = t;
      }
    }
  }
  __syncthreads();
  const int count_gt = cursor;
  if (tid == 0) {
    int want = keff - count_gt;
    int p = count_gt;
    const int neq = eq_cursor <= 1024 ? eq_cursor : -1;
    if (neq >= 0) {
      for (int rep = 0; rep < want; ++rep) {
        int best = 0x7FFFFFFF, bi = -1;
        for (int c = 0; c < neq; ++c) if (eqbuf[c] >= 0 && eqbuf[c] < best) { best = eqbuf[c]; bi = c; }
        if (bi < 0) break;
        sel[p++] = best;
        eqbuf[bi] = -1;
      }
    } else {
      for (int t = 0; t < T && want > 0; ++t) if (f2ord(kr[t]) == thr) { sel[p++] = t; --want; }
    }
    cursor = p;
  }
  __syncthreads();
  const int n = cursor;
  for (int i = tid; i < K2; i += TPK_THREADS) {
    if (i >= n) sel[i] = 0x7FFFFFFF;
    else if (kr[sel[i]] == -INFINITY) sel[i] = 0x7FFFFFFF;
  }
  __syncthreads();
  for (int size = 2; size <= K2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < K2; i += TPK_THREADS) {
        const int j = i ^ stride;
        if (j > i) {
          const bool up = ((i & size) == 0);
          const int32_t a = sel[i], b2 = sel[j];
          if ((a > b2) == up) { sel[i] = b2; sel[j] = a; }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < k; i += TPK_THREADS) out[(size_t)row * out_stride + i] = sel[i] == 0x7FFFFFFF ? -1 : sel[i];
}

constexpr int CAND_CAP = 8192;  // compaction buffer for candidates after pass 0 (same top 8 bits)

__global__ void __launch_bounds__(TPK_THREADS) topk_select_kernel(const float* __restrict__ keys, const int32_t* __restrict__ T_rows, int T_in,
                                                                  int k, int row_stride, int32_t* __restrict__ out, int out_stride) {
  const int T = T_rows ? min(T_rows[blockIdx.x], T_in) : T_in;
  const int keff = min(k, T);  // rows with fewer than k candidates emit only what exists (rest -1)
  __shared__ int hist[32][256];   // per-warp histograms (32x less atomic contention)
  __shared__ uint32_t prefix;
  __shared__ int need;
  __shared__ int cursor;
  __shared__ int ncand;           // number of candidates (-1 if above CAND_CAP = fall back to a full scan)
  extern __shared__ int32_t dyn[];  // [CAND_CAP] candidate indices + [K2] selection
  int32_t* cand = dyn;
  int32_t* sel = dyn + CAND_CAP;
  const int row = blockIdx.x;
  const float* kr = keys + (size_t)row * row_stride;
  const int tid = threadIdx.x, warp = tid >> 5;
  if (tid == 0) { prefix = 0; need = keff - 1; cursor = 0; ncand = -1; }
  __syncthreads();
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t mask = pass == 0 ? 0u : (0xFFFFFFFFu << (32 - pass * 8));
    for (int i = tid; i < 32 * 256; i += TPK_THREADS) (&hist[0][0])[i] = 0;
    __syncthreads();
    if (ncand >= 0) {  // candidates only
      for (int c = tid; c < ncand; c += TPK_THREADS) {
        uint32_t u = f2ord(kr[cand[c]]);
        if ((u & mask) == prefix) atomicAdd(&hist[warp][(u >> shift) & 0xFF], 1);
      }
    } else {
      for (int t = tid; t < T; t += TPK_THREADS) {
        uint32_t u = f2ord(kr[t]);
        if ((u & mask) == prefix) atomicAdd(&hist[warp][(u >> shift) & 0xFF], 1);
      }
    }
    __syncthreads();
    for (int b = tid; b < 256; b += TPK_THREADS) {
      int sum = 0;
      for (int w = 0; w < 32; ++w) sum += hist[w][b];
      hist[0][b] = sum;
    }
    __syncthreads();
    if (tid == 0) {
      int acc = 0, bin = 0;
      for (int b = 255; b >= 0; --b) {
        if (acc + hist[0][b] > need) { bin = b; break; }
        acc += hist[0][b];
      }
      need -= acc;
      prefix |= ((uint32_t)bin) << shift;
      cursor = 0;
    }
    __syncthreads();
    if (pass == 0) {  // top 8 bits are fixed -> compact the elements with that prefix into candidates
      const uint32_t m8 = 0xFF000000u;
      for (int t = tid; t < T; t += TPK_THREADS) {
        uint32_t u = f2ord(kr[t]);
        if ((u & m8) == prefix) { int p = atomicAdd(&cursor, 1); if (p < CAND_CAP) cand[p] = t; }
      }
      __syncthreads();
      if (tid == 0) { ncand = cursor <= CAND_CAP ? cursor : -1; cursor = 0; }
      __syncthreads();
    }
  }
  const uint32_t thr = prefix;
  // Collect: elements strictly greater than the threshold + elements equal to it in ONE pass (avoids scanning T twice).
  __shared__ int eq_cursor;
  __shared__ int eqbuf[1024];
  if (tid == 0) eq_cursor = 0;
  __syncthreads();
  for (int t = tid; t < T; t += TPK_THREADS) {
    uint32_t u = f2ord(kr[t]);
    if (u > thr) { int p = atomicAdd(&cursor, 1); if (p < keff) sel[p] = t; }
    else if (u == thr) { int p = atomicAdd(&eq_cursor, 1); if (p < 1024) eqbuf[p] = t; }
  }
  __syncthreads();
  const int count_gt = cursor;
  if (tid == 0) {
    int want = keff - count_gt;
    int p = count_gt;
    const int neq = eq_cursor <= 1024 ? eq_cursor : -1;
    if (neq >= 0) {
      for (int rep = 0; rep < want; ++rep) {
        int best = 0x7FFFFFFF, bi = -1;
        for (int c = 0; c < neq; ++c) if (eqbuf[c] >= 0 && eqbuf[c] < best) { best = eqbuf[c]; bi = c; }
        if (bi < 0) break;
        sel[p++] = best;
        eqbuf[bi] = -1;
      }
    } else {
      for (int t = 0; t < T && want > 0; ++t) if (f2ord(kr[t]) == thr) { sel[p++] = t; --want; }
    }
    cursor = p;
  }
  __syncthreads();
  const int n = cursor;
  int K2 = 1;
  while (K2 < k) K2 <<= 1;
  int32_t* arr = sel;
  for (int i = tid; i < K2; i += TPK_THREADS) {
    if (i >= n) arr[i] = 0x7FFFFFFF;
    else if (kr[arr[i]] == -INFINITY) arr[i] = 0x7FFFFFFF;
  }
  __syncthreads();
  for (int size = 2; size <= K2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = tid; i < K2; i += TPK_THREADS) {
        int j = i ^ stride;
        if (j > i) {
          bool up = ((i & size) == 0);
          int32_t a = arr[i], b2 = arr[j];
          if ((a > b2) == up) { arr[i] = b2; arr[j] = a; }
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < k; i += TPK_THREADS) out[(size_t)row * out_stride + i] = arr[i] == 0x7FFFFFFF ? -1 : arr[i];
}
}  // namespace

size_t topk_select_ws_bytes(int max_M) {
  const int M = std::max(1, std::min(max_M, kFastMaxM));
  return topk_al256((size_t)M * kFastBins * sizeof(int32_t)) +
         topk_al256((size_t)M * sizeof(TopkMeta)) +
         topk_al256((size_t)M * kFastMaxK * sizeof(int32_t)) +
         topk_al256((size_t)M * kFastCandCap * sizeof(int32_t)) +
         topk_al256((size_t)M * kFastCandCap * sizeof(uint32_t));
}

void topk_select_rows_t_ws(const float* keys, int M, const int32_t* T_rows, int T, int k, int row_stride, int32_t* out, int out_stride,
                           void* ws, size_t ws_bytes, cudaStream_t st) {
  HIVE_CHECK(k >= 1 && k <= kFastMaxK, "topk_select k");
  static const bool fast = [] { const char* v = getenv("HIVE_TOPK_FAST"); return !(v && *v && atoi(v) == 0); }();
  if (fast && ws && M >= 1 && M <= kFastMaxM && T >= 8192 && ws_bytes >= topk_select_ws_bytes(M)) {
    const TopkWsView v = topk_ws_view(ws, M);
    const int P = (M >= 64) ? 4 : std::max(4, std::min(32, (T + 1023) / 1024));
    CUDA_CHECK(cudaMemsetAsync(v.hist, 0, (size_t)M * kFastBins * sizeof(int32_t), st));
    topk_hist11_kernel<<<dim3(P, M), 256, 0, st>>>(keys, T_rows, T, k, row_stride, P, v.hist);
    topk_thresh11_kernel<<<M, 256, 0, st>>>(T_rows, T, k, v.hist, v.meta);
    topk_compact11_kernel<<<dim3(P, M), 256, 0, st>>>(keys, row_stride, P, v.meta, v.gt_idx, v.cand_idx, v.cand_ord);
    topk_finish11_kernel<<<M, TPK_THREADS, 0, st>>>(keys, k, row_stride, v.meta, v.gt_idx, v.cand_idx, v.cand_ord, out, out_stride);
    return;
  }
  topk_select_rows_t(keys, M, T_rows, T, k, row_stride, out, out_stride, st);
}

void topk_select_rows_t(const float* keys, int M, const int32_t* T_rows, int T, int k, int row_stride, int32_t* out, int out_stride,
                        cudaStream_t st) {
  HIVE_CHECK(k >= 1 && k <= 2048, "topk_select k");
  int K2 = 1;
  while (K2 < k) K2 <<= 1;
  size_t smem = (size_t)(CAND_CAP + K2) * 4 + 64;
  static bool configured = false;
  if (!configured) {
    CUDA_CHECK(cudaFuncSetAttribute(topk_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((CAND_CAP + 2048) * 4 + 64)));
    configured = true;
  }
  topk_select_kernel<<<M, TPK_THREADS, smem, st>>>(keys, T_rows, T, k, row_stride, out, out_stride);
}

void topk_select_rows(const float* keys, int M, int T, int k, int row_stride, int32_t* out, int out_stride, cudaStream_t st) {
  HIVE_CHECK(k >= 1 && k <= 2048 && k <= T, "topk_select k");
  int K2 = 1;
  while (K2 < k) K2 <<= 1;
  size_t smem = (size_t)(CAND_CAP + K2) * 4 + 64;
  static bool configured = false;
  if (!configured) {
    CUDA_CHECK(cudaFuncSetAttribute(topk_select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((CAND_CAP + 2048) * 4 + 64)));
    configured = true;
  }
  topk_select_kernel<<<M, TPK_THREADS, smem, st>>>(keys, nullptr, T, k, row_stride, out, out_stride);
}

__global__ void __launch_bounds__(256) copy_rows_i32_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

void copy_rows_i32(const int32_t* src, int32_t* dst, int n, cudaStream_t st) {
  if (n <= 0) return;
  copy_rows_i32_kernel<<<(n + 255) / 256, 256, 0, st>>>(src, dst, n);
}

}  // namespace hive::k
