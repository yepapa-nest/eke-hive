// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Optimized CUDA kernels for Hy4 Flash LatentMoE FP8 E4M3 block-128 routed experts:
//   - Unique-slot grouped decode GEMV (`hy4_moe_fp8_decode_grouped`) streaming each expert's 6.75 MiB ONCE across all rows
//   - Single-expert direct FP8 small-R GEMV (`hy4_moe_fp8_single_small`, R <= 8) for prefill without dequant/cuBLAS overhead
//   - Fast vectorized PTX dequant wrapper (`hy4_moe_fp8_dequant_rec`) for R > 8 prefill GEMMs.
#include "hive/hy4/hy4_experts.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

#include "hive/common.h"
#include "hy4_mma.cuh"
#include "hive/glm/fp8b.h"
#include "hive/hy4/hy4_kernels.h"

namespace hive::hy4 {

namespace {

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ void e4m3x4(uint32_t word, float (&w)[4]) {
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<uint16_t>(word & 0xFFFFu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<uint16_t>(word >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  w[0] = a.x;
  w[1] = a.y;
  w[2] = b.x;
  w[3] = b.y;
}

__device__ __forceinline__ void e4m3x16(const uint4 q, float (&w)[16]) {
  const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float t[4];
    e4m3x4(words[j], t);
    w[4 * j + 0] = t[0];
    w[4 * j + 1] = t[1];
    w[4 * j + 2] = t[2];
    w[4 * j + 3] = t[3];
  }
}

// Same E4M3 -> FP32 scale multiply -> BF16 round-to-nearest sequence as
// hy4_fp8_dequant_vec16_k. The grid's y/z axes select expert/matrix.
__global__ void __launch_bounds__(256) hy4_moe_fp8_dequant_batch_k(const uint8_t* const* recs, Hy4ExpertLayout L,
                                           bf16* gate, bf16* up, bf16* down) {
  const int matrix = blockIdx.z;
  const int K = matrix == 2 ? L.I : L.H;
  const int N = matrix == 2 ? L.H : L.I;
  const int cpr = K / 16, sb = (K + 127) / 128;
  const uint8_t* rec = recs[blockIdx.y];
  const uint4* w = reinterpret_cast<const uint4*>(rec + (matrix == 0 ? L.off_gw : matrix == 1 ? L.off_uw : L.off_dw));
  const float* scales = reinterpret_cast<const float*>(rec + (matrix == 0 ? L.off_gs : matrix == 1 ? L.off_us : L.off_ds));
  bf16* out = (matrix == 0 ? gate : matrix == 1 ? up : down) + (size_t)blockIdx.y * N * K;
  const size_t total = (size_t)N * cpr;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    size_t row, col;
    if (total <= 0xffffffffull) {
      const uint32_t q = (uint32_t)i, r = q / (uint32_t)cpr;
      row = r; col = q - r * (uint32_t)cpr;
    } else {
      row = i / cpr; col = i - row * cpr;
    }
    const float scale = __ldg(scales + (row / 128) * sb + col / 8);
    float f[16];
    e4m3x16(ld_stream(w + i), f);
    uint32_t packed[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const __nv_bfloat162 v = __floats2bfloat162_rn(f[2 * j] * scale, f[2 * j + 1] * scale);
      packed[j] = *reinterpret_cast<const uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(out) + 2 * i;
    dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  }
}

__global__ void hy4_moe_scatter_ordered_k(const bf16* y, const Hy4MoeDest* dests,
                                         const int32_t* contrib, const float* weights, int H, float* out) {
  const Hy4MoeDest dest = dests[blockIdx.x];
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    float v = out[(size_t)dest.row * H + c];
    for (int i = dest.off; i < dest.off + dest.count; ++i) {
      // The legacy atomicAdd rounds the product before adding it. Explicit
      // intrinsics prevent contraction into FMA, preserving that boundary.
      v = __fadd_rn(v, __fmul_rn(bf2f(y[(size_t)contrib[i] * H + c]), weights[i]));
    }
    out[(size_t)dest.row * H + c] = v;
  }
}

__device__ __forceinline__ void bf16x4_to_f(const uint2 v, float (&f)[4]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

__device__ __forceinline__ void bf16x8_to_f(const uint4 v, float* f) {
  const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    f[2 * k + 0] = __uint_as_float(u[k] << 16);
    f[2 * k + 1] = __uint_as_float(u[k] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ float clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return (g / (1.f + __expf(-g))) * u;
}

// ---- Grouped Multi-Row FP8 Gate+Up+ClampedSwiGLU ----
// Grid: (ceil(I / 8), n_groups), Block: 256 (8 warps, 1 warp per output row i of I).
// Streams each unique expert's gate_w and up_w ONCE for all `cnt <= 8` rows sharing that expert!
template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_fp8_gu_grouped_k(const uint8_t* const* __restrict__ grp_rec_ptrs_d,
                         const int32_t* __restrict__ grp_off_d,
                         const int32_t* __restrict__ grp_cnt_d,
                         Hy4ExpertLayout L,
                         const int32_t* __restrict__ pair_row_d,
                         const bf16* __restrict__ x_d,
                         float swiglu_limit,
                         bf16* __restrict__ mid_buf_d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + warp;
  if (i >= L.I) return;

  const int g = blockIdx.y;
  const int off = __ldg(grp_off_d + g);
  const int cnt = __ldg(grp_cnt_d + g);
  const uint8_t* rec = grp_rec_ptrs_d[g];

  int rows[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) rows[r] = (r < cnt) ? __ldg(pair_row_d + off + r) : 0;

  const uint4* wg = reinterpret_cast<const uint4*>(rec + L.off_gw + static_cast<size_t>(i) * L.H);
  const uint4* wu = reinterpret_cast<const uint4*>(rec + L.off_uw + static_cast<size_t>(i) * L.H);
  const float* sgr = reinterpret_cast<const float*>(rec + L.off_gs) + static_cast<size_t>(i / 128) * L.sb_h;
  const float* sur = reinterpret_cast<const float*>(rec + L.off_us) + static_cast<size_t>(i / 128) * L.sb_h;

  float ag[MAX_R], au[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) { ag[r] = 0.f; au[r] = 0.f; }

  const int n_chunks = L.H >> 4;
  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qg = ld_stream(wg + c);
    const uint4 qu = ld_stream(wu + c);
    const float sg = __ldg(sgr + (c >> 3));
    const float su = __ldg(sur + (c >> 3));
    const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
    const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};

    float dg[MAX_R], du[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) { dg[r] = 0.f; du[r] = 0.f; }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fg[4], fu[4];
      e4m3x4(gw[j], fg);
      e4m3x4(uw[j], fu);
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r >= cnt) break;
        const uint2 xr = __ldg(reinterpret_cast<const uint2*>(x_d + static_cast<size_t>(rows[r]) * L.H + c * 16 + j * 4));
        float xf[4];
        bf16x4_to_f(xr, xf);
        dg[r] = fmaf(fg[0], xf[0], fmaf(fg[1], xf[1], fmaf(fg[2], xf[2], fmaf(fg[3], xf[3], dg[r]))));
        du[r] = fmaf(fu[0], xf[0], fmaf(fu[1], xf[1], fmaf(fu[2], xf[2], fmaf(fu[3], xf[3], du[r]))));
      }
    }
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r >= cnt) break;
      ag[r] = fmaf(dg[r], sg, ag[r]);
      au[r] = fmaf(du[r], su, au[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    if (r >= cnt) break;
    const float gsum = warp_sum(ag[r]);
    const float usum = warp_sum(au[r]);
    if (lane == 0) {
      mid_buf_d[static_cast<size_t>(off + r) * L.I + i] = f2bf(clamped_swiglu(gsum, usum, swiglu_limit));
    }
  }
}

// ---- Grouped Multi-Row FP8 Down + Weighted Atomic FP32 Accumulate ----
template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_fp8_down_grouped_k(const uint8_t* const* __restrict__ grp_rec_ptrs_d,
                           const int32_t* __restrict__ grp_off_d,
                           const int32_t* __restrict__ grp_cnt_d,
                           Hy4ExpertLayout L,
                           const int32_t* __restrict__ pair_row_d,
                           const float* __restrict__ pair_w_d,
                           const bf16* __restrict__ mid_buf_d,
                           float* __restrict__ out_f32_d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + warp;
  if (h >= L.H) return;

  const int g = blockIdx.y;
  const int off = __ldg(grp_off_d + g);
  const int cnt = __ldg(grp_cnt_d + g);
  const uint8_t* rec = grp_rec_ptrs_d[g];

  const uint4* wd = reinterpret_cast<const uint4*>(rec + L.off_dw + static_cast<size_t>(h) * L.I);
  const float* sdr = reinterpret_cast<const float*>(rec + L.off_ds) + static_cast<size_t>(h / 128) * L.sb_i;

  float acc[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) acc[r] = 0.f;

  const int n_chunks = L.I >> 4;
  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qd = ld_stream(wd + c);
    const float sd = __ldg(sdr + (c >> 3));
    const uint32_t dw[4] = {qd.x, qd.y, qd.z, qd.w};
    float dd[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) dd[r] = 0.f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fd[4];
      e4m3x4(dw[j], fd);
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r >= cnt) break;
        const uint2 mr = __ldg(reinterpret_cast<const uint2*>(mid_buf_d + static_cast<size_t>(off + r) * L.I + c * 16 + j * 4));
        float mf[4];
        bf16x4_to_f(mr, mf);
        dd[r] = fmaf(fd[0], mf[0], fmaf(fd[1], mf[1], fmaf(fd[2], mf[2], fmaf(fd[3], mf[3], dd[r]))));
      }
    }
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r >= cnt) break;
      acc[r] = fmaf(dd[r], sd, acc[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    if (r >= cnt) break;
    const float sum = warp_sum(acc[r]);
    if (lane == 0) {
      const int row = __ldg(pair_row_d + off + r);
      const float wt = __ldg(pair_w_d + off + r);
      atomicAdd(out_f32_d + static_cast<size_t>(row) * L.H + h, sum * wt);
    }
  }
}

// ---- Single-Expert Direct FP8 GEMV for R <= 8 rows (Prefill fast path, zero dequant!) ----
template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_fp8_single_gu_k(const uint8_t* __restrict__ rec, Hy4ExpertLayout L,
                        const int32_t* __restrict__ rows_d, int R,
                        const bf16* __restrict__ x_d, float swiglu_limit, bf16* __restrict__ mid_buf_d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + warp;
  if (i >= L.I) return;

  int rows[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) rows[r] = (r < R) ? __ldg(rows_d + r) : 0;

  const uint4* wg = reinterpret_cast<const uint4*>(rec + L.off_gw + static_cast<size_t>(i) * L.H);
  const uint4* wu = reinterpret_cast<const uint4*>(rec + L.off_uw + static_cast<size_t>(i) * L.H);
  const float* sgr = reinterpret_cast<const float*>(rec + L.off_gs) + static_cast<size_t>(i / 128) * L.sb_h;
  const float* sur = reinterpret_cast<const float*>(rec + L.off_us) + static_cast<size_t>(i / 128) * L.sb_h;

  float ag[MAX_R], au[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) { ag[r] = 0.f; au[r] = 0.f; }

  const int n_chunks = L.H >> 4;
  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qg = ld_stream(wg + c);
    const uint4 qu = ld_stream(wu + c);
    const float sg = __ldg(sgr + (c >> 3));
    const float su = __ldg(sur + (c >> 3));
    float fg[16], fu[16];
    e4m3x16(qg, fg);
    e4m3x16(qu, fu);

#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r >= R) break;
      const uint4* xp = reinterpret_cast<const uint4*>(x_d + static_cast<size_t>(rows[r]) * L.H + c * 16);
      float xf[16];
      bf16x8_to_f(__ldg(xp), xf);
      bf16x8_to_f(__ldg(xp + 1), xf + 8);
      float dg = 0.f, du = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        dg = fmaf(fg[k], xf[k], dg);
        du = fmaf(fu[k], xf[k], du);
      }
      ag[r] = fmaf(dg, sg, ag[r]);
      au[r] = fmaf(du, su, au[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    if (r >= R) break;
    const float gs = warp_sum(ag[r]);
    const float us = warp_sum(au[r]);
    if (lane == 0) mid_buf_d[static_cast<size_t>(r) * L.I + i] = f2bf(clamped_swiglu(gs, us, swiglu_limit));
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_fp8_single_down_k(const uint8_t* __restrict__ rec, Hy4ExpertLayout L,
                          const int32_t* __restrict__ rows_d, const float* __restrict__ weights_d, int R,
                          const bf16* __restrict__ mid_buf_d, float* __restrict__ out_f32_d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + warp;
  if (h >= L.H) return;

  const uint4* wd = reinterpret_cast<const uint4*>(rec + L.off_dw + static_cast<size_t>(h) * L.I);
  const float* sdr = reinterpret_cast<const float*>(rec + L.off_ds) + static_cast<size_t>(h / 128) * L.sb_i;

  float acc[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) acc[r] = 0.f;

  const int n_chunks = L.I >> 4;
  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qd = ld_stream(wd + c);
    const float sd = __ldg(sdr + (c >> 3));
    float fd[16];
    e4m3x16(qd, fd);

#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r >= R) break;
      const uint4* mp = reinterpret_cast<const uint4*>(mid_buf_d + static_cast<size_t>(r) * L.I + c * 16);
      float mf[16];
      bf16x8_to_f(__ldg(mp), mf);
      bf16x8_to_f(__ldg(mp + 1), mf + 8);
      float dd = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) dd = fmaf(fd[k], mf[k], dd);
      acc[r] = fmaf(dd, sd, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    if (r >= R) break;
    const float sum = warp_sum(acc[r]);
    if (lane == 0) {
      atomicAdd(out_f32_d + static_cast<size_t>(__ldg(rows_d + r)) * L.H + h, sum * __ldg(weights_d + r));
    }
  }
}

// Legacy per-pair decode kernels (kept for hy4_moe_fp8_decode compatibility)
__global__ void __launch_bounds__(256)
hy4_moe_fp8_gu_kernel(const uint8_t* __restrict__ slots_base, Hy4ExpertLayout L,
                      const int32_t* __restrict__ pair_row_d, const int32_t* __restrict__ pair_slot_d,
                      const bf16* __restrict__ x_d, float swiglu_limit, bf16* __restrict__ mid_buf_d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + warp;
  if (i >= L.I) return;
  const int p = blockIdx.y;
  const int row = __ldg(pair_row_d + p);
  const int slot = __ldg(pair_slot_d + p);
  const uint8_t* rec = slots_base + static_cast<size_t>(slot) * L.total;
  const uint4* wg = reinterpret_cast<const uint4*>(rec + L.off_gw + static_cast<size_t>(i) * L.H);
  const uint4* wu = reinterpret_cast<const uint4*>(rec + L.off_uw + static_cast<size_t>(i) * L.H);
  const float* sgr = reinterpret_cast<const float*>(rec + L.off_gs) + static_cast<size_t>(i / 128) * L.sb_h;
  const float* sur = reinterpret_cast<const float*>(rec + L.off_us) + static_cast<size_t>(i / 128) * L.sb_h;
  const bf16* x_row = x_d + static_cast<size_t>(row) * L.H;
  float ag = 0.f, au = 0.f;
  for (int c = lane; c < (L.H >> 4); c += 32) {
    const uint4* xp = reinterpret_cast<const uint4*>(x_row + c * 16);
    float xf[16], fg[16], fu[16];
    bf16x8_to_f(__ldg(xp), xf);
    bf16x8_to_f(__ldg(xp + 1), xf + 8);
    e4m3x16(ld_stream(wg + c), fg);
    e4m3x16(ld_stream(wu + c), fu);
    float dg = 0.f, du = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) { dg = fmaf(fg[k], xf[k], dg); du = fmaf(fu[k], xf[k], du); }
    ag = fmaf(dg, __ldg(sgr + (c >> 3)), ag);
    au = fmaf(du, __ldg(sur + (c >> 3)), au);
  }
  ag = warp_sum(ag);
  au = warp_sum(au);
  if (lane == 0) mid_buf_d[static_cast<size_t>(p) * L.I + i] = f2bf(clamped_swiglu(ag, au, swiglu_limit));
}

__global__ void __launch_bounds__(256)
hy4_moe_fp8_down_kernel(const uint8_t* __restrict__ slots_base, Hy4ExpertLayout L,
                        const int32_t* __restrict__ pair_row_d, const int32_t* __restrict__ pair_slot_d,
                        const float* __restrict__ pair_w_d, const bf16* __restrict__ mid_buf_d,
                        float* __restrict__ out_f32_d) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.x * 8 + warp;
  if (h >= L.H) return;
  const int p = blockIdx.y;
  const int row = __ldg(pair_row_d + p);
  const int slot = __ldg(pair_slot_d + p);
  const float wt = __ldg(pair_w_d + p);
  const uint8_t* rec = slots_base + static_cast<size_t>(slot) * L.total;
  const uint4* wd = reinterpret_cast<const uint4*>(rec + L.off_dw + static_cast<size_t>(h) * L.I);
  const float* sdr = reinterpret_cast<const float*>(rec + L.off_ds) + static_cast<size_t>(h / 128) * L.sb_i;
  const bf16* mid_row = mid_buf_d + static_cast<size_t>(p) * L.I;
  float acc = 0.f;
  for (int c = lane; c < (L.I >> 4); c += 32) {
    const uint4* mp = reinterpret_cast<const uint4*>(mid_row + c * 16);
    float mf[16], fd[16];
    bf16x8_to_f(__ldg(mp), mf);
    bf16x8_to_f(__ldg(mp + 1), mf + 8);
    e4m3x16(ld_stream(wd + c), fd);
    float dd = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) dd = fmaf(fd[k], mf[k], dd);
    acc = fmaf(dd, __ldg(sdr + (c >> 3)), acc);
  }
  acc = warp_sum(acc);
  if (lane == 0) atomicAdd(out_f32_d + static_cast<size_t>(row) * L.H + h, acc * wt);
}

__global__ void hy4_gather_rows_vec8_kernel(const bf16* __restrict__ x_d, const int32_t* __restrict__ rows_d,
                                            int n_rows, int H8, bf16* __restrict__ out_d) {
  const uint4* x4 = reinterpret_cast<const uint4*>(x_d);
  uint4* o4 = reinterpret_cast<uint4*>(out_d);
  for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
    const int src_row = rows_d[r];
    const uint4* sr = x4 + static_cast<size_t>(src_row) * H8;
    uint4* dr = o4 + static_cast<size_t>(r) * H8;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < H8; c += gridDim.x * blockDim.x) dr[c] = sr[c];
  }
}

__global__ void hy4_gather_rows_scalar_kernel(const bf16* __restrict__ x_d, const int32_t* __restrict__ rows_d,
                                              int n_rows, int H, bf16* __restrict__ out_d) {
  for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
    const int src_row = rows_d[r];
    const bf16* sr = x_d + static_cast<size_t>(src_row) * H;
    bf16* dr = out_d + static_cast<size_t>(r) * H;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < H; c += gridDim.x * blockDim.x) dr[c] = sr[c];
  }
}

__global__ void hy4_swiglu_clamped_vec2_kernel(const __nv_bfloat162* __restrict__ g2,
                                               const __nv_bfloat162* __restrict__ u2,
                                               __nv_bfloat162* __restrict__ o2, size_t n2, float limit) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n2;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float2 gv = __bfloat1622float2(g2[i]);
    const float2 uv = __bfloat1622float2(u2[i]);
    o2[i] = __floats2bfloat162_rn(clamped_swiglu(gv.x, uv.x, limit), clamped_swiglu(gv.y, uv.y, limit));
  }
}

__global__ void hy4_swiglu_clamped_scalar_kernel(const bf16* __restrict__ g, const bf16* __restrict__ u,
                                                 bf16* __restrict__ o, size_t n, float limit) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    o[i] = f2bf(clamped_swiglu(bf2f(g[i]), bf2f(u[i]), limit));
  }
}

__global__ void hy4_scatter_add_kernel(const bf16* __restrict__ y_d, const int32_t* __restrict__ rows_d,
                                       const float* __restrict__ weights_d, int n_rows, int H,
                                       float* __restrict__ out_f32_d) {
  for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
    const int dst_row = rows_d[r];
    const float wt = weights_d[r];
    const bf16* sr = y_d + static_cast<size_t>(r) * H;
    float* dr = out_f32_d + static_cast<size_t>(dst_row) * H;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < H; c += gridDim.x * blockDim.x) {
      atomicAdd(dr + c, bf2f(sr[c]) * wt);
    }
  }
}

__global__ void hy4_scatter_add_f32_kernel(const float* __restrict__ y_f32, const int32_t* __restrict__ rows_d,
                                           int n_rows, int H, float* __restrict__ out_f32_d) {
  for (int r = blockIdx.y; r < n_rows; r += gridDim.y) {
    const int dst_row = rows_d[r];
    const float* sr = y_f32 + static_cast<size_t>(r) * H;
    float* dr = out_f32_d + static_cast<size_t>(dst_row) * H;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < H; c += gridDim.x * blockDim.x) {
      dr[c] += sr[c];
    }
  }
}

// Prefill tiles: 16 routed rows x 32 output channels, four warp MMAs.
// FP8 weights are scaled in FP32 and rounded to BF16 in shared memory, exactly
// as in dequant_rec. Activations never pass through FP8. Gate and up are each
// rounded to BF16 before clamping/SwiGLU, and down is rounded before weighting.
// The only numerical change is the GEMM accumulation order (A/B fallback).
template <bool GateUp>
__global__ void __launch_bounds__(128) moe_prefill_tc_k(
    const uint8_t* rec, Hy4ExpertLayout L, const int32_t* rows, const float* weights,
    int R, const bf16* x, float limit, bf16* mid, float* out) {
  constexpr int BK = 64, BN = 32, BM = 16;
  __shared__ bf16 a_tile[BM][BK];
  __shared__ bf16 b_tile[BN][BK];
  __shared__ bf16 u_tile[GateUp ? BN : 1][BK];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int r = lane / 4, q = lane % 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int K = GateUp ? L.H : L.I, N = GateUp ? L.I : L.H;
  const int sb = GateUp ? L.sb_h : L.sb_i;
  const uint8_t* w = rec + (GateUp ? L.off_gw : L.off_dw);
  const float* scales = reinterpret_cast<const float*>(rec + (GateUp ? L.off_gs : L.off_ds));
  float acc[4] = {}, up[4] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * (BK / 2); i += 128) {
      const int mr = i / (BK / 2), k = 2 * (i % (BK / 2));
      uint32_t v = 0;
      if (m0 + mr < R && k0 + k < K) {
        const int row = GateUp ? rows[m0 + mr] : m0 + mr;
        v = tc::pair(x + (size_t)row * K + k0 + k);
      }
      *reinterpret_cast<uint32_t*>(&a_tile[mr][k]) = v;
    }
    for (int i = tid; i < BN * (BK / 4); i += 128) {
      const int nr = i / (BK / 4), k = 4 * (i % (BK / 4));
      float v[4] = {}, u[4] = {};
      float scale = 0.f, us = 0.f;
      if (n0 + nr < N && k0 + k < K) {
        const size_t wi = (size_t)(n0 + nr) * K + k0 + k;
        const size_t si = (size_t)((n0 + nr) / 128) * sb + (k0 + k) / 128;
        e4m3x4(*reinterpret_cast<const uint32_t*>(w + wi), v);
        scale = scales[si];
        if constexpr (GateUp) {
          e4m3x4(*reinterpret_cast<const uint32_t*>(rec + L.off_uw + wi), u);
          us = reinterpret_cast<const float*>(rec + L.off_us)[si];
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        b_tile[nr][k + j] = f2bf(v[j] * scale);
        if constexpr (GateUp) u_tile[nr][k + j] = f2bf(u[j] * us);
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      const uint32_t a[4] = {tc::pair(&a_tile[r][k + 2 * q]), tc::pair(&a_tile[r + 8][k + 2 * q]),
                              tc::pair(&a_tile[r][k + 2 * q + 8]), tc::pair(&a_tile[r + 8][k + 2 * q + 8])};
      const uint32_t b[2] = {tc::pair(&b_tile[warp * 8 + r][k + 2 * q]), tc::pair(&b_tile[warp * 8 + r][k + 2 * q + 8])};
      tc::mma(acc, a, b);
      if constexpr (GateUp) {
        const uint32_t u[2] = {tc::pair(&u_tile[warp * 8 + r][k + 2 * q]), tc::pair(&u_tile[warp * 8 + r][k + 2 * q + 8])};
        tc::mma(up, a, u);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int mr = m0 + r + (j / 2) * 8;
    const int nr = n0 + warp * 8 + 2 * q + j % 2;
    if (mr < R && nr < N) {
      if constexpr (GateUp) mid[(size_t)mr * N + nr] = f2bf(clamped_swiglu(bf2f(f2bf(acc[j])), bf2f(f2bf(up[j])), limit));
      else atomicAdd(out + (size_t)rows[mr] * N + nr, bf2f(f2bf(acc[j])) * weights[mr]);
    }
  }
}

}  // namespace

void hy4_moe_fp8_decode(const uint8_t* slots_base, const Hy4ExpertLayout& L, int M, int np,
                        const int32_t* pair_row_d, const int32_t* pair_slot_d, const float* pair_w_d,
                        const bf16* x_d, float swiglu_limit, bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (np <= 0 || M <= 0) return;
  HIVE_CHECK(L.H % 16 == 0 && L.I % 16 == 0, "hy4_moe_fp8_decode: H and I must be multiples of 16");
  hy4_moe_fp8_gu_kernel<<<dim3((L.I + 7) / 8, np), 256, 0, st>>>(
      slots_base, L, pair_row_d, pair_slot_d, x_d, swiglu_limit, mid_buf_d);
  CUDA_CHECK(cudaGetLastError());
  hy4_moe_fp8_down_kernel<<<dim3((L.H + 7) / 8, np), 256, 0, st>>>(
      slots_base, L, pair_row_d, pair_slot_d, pair_w_d, mid_buf_d, out_f32_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_fp8_decode_grouped(const uint8_t* const* grp_rec_ptrs_d, const int32_t* grp_off_d,
                                const int32_t* grp_cnt_d, int n_groups, int max_cnt, const Hy4ExpertLayout& L,
                                const int32_t* pair_row_d, const float* pair_w_d,
                                const bf16* x_d, float swiglu_limit, bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (n_groups <= 0) return;
  HIVE_CHECK(max_cnt >= 1 && max_cnt <= 8 && L.H % 16 == 0 && L.I % 16 == 0,
             "hy4_moe_fp8_decode_grouped: invalid max_cnt or shape");
  const dim3 g1((L.I + 7) / 8, n_groups);
  const dim3 g2((L.H + 7) / 8, n_groups);
  if (max_cnt == 1) {
    hy4_moe_fp8_gu_grouped_k<1><<<g1, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, x_d,
                                                    swiglu_limit, mid_buf_d);
    hy4_moe_fp8_down_grouped_k<1><<<g2, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, pair_w_d,
                                                      mid_buf_d, out_f32_d);
  } else if (max_cnt <= 2) {
    hy4_moe_fp8_gu_grouped_k<2><<<g1, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, x_d,
                                                    swiglu_limit, mid_buf_d);
    hy4_moe_fp8_down_grouped_k<2><<<g2, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, pair_w_d,
                                                      mid_buf_d, out_f32_d);
  } else if (max_cnt <= 4) {
    hy4_moe_fp8_gu_grouped_k<4><<<g1, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, x_d,
                                                    swiglu_limit, mid_buf_d);
    hy4_moe_fp8_down_grouped_k<4><<<g2, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, pair_w_d,
                                                      mid_buf_d, out_f32_d);
  } else {
    hy4_moe_fp8_gu_grouped_k<8><<<g1, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, x_d,
                                                    swiglu_limit, mid_buf_d);
    hy4_moe_fp8_down_grouped_k<8><<<g2, 256, 0, st>>>(grp_rec_ptrs_d, grp_off_d, grp_cnt_d, L, pair_row_d, pair_w_d,
                                                      mid_buf_d, out_f32_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_fp8_single_small(const uint8_t* rec_d, const Hy4ExpertLayout& L,
                              const int32_t* rows_d, const float* weights_d, int R,
                              const bf16* x_d, float swiglu_limit, bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (R <= 0) return;
  HIVE_CHECK(R <= 8 && L.H % 16 == 0 && L.I % 16 == 0, "hy4_moe_fp8_single_small: invalid R/shape");
  const dim3 g1((L.I + 7) / 8), g2((L.H + 7) / 8);
  if (R == 1) {
    hy4_moe_fp8_single_gu_k<1><<<g1, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_fp8_single_down_k<1><<<g2, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  } else if (R <= 2) {
    hy4_moe_fp8_single_gu_k<2><<<g1, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_fp8_single_down_k<2><<<g2, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  } else if (R <= 4) {
    hy4_moe_fp8_single_gu_k<4><<<g1, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_fp8_single_down_k<4><<<g2, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  } else {
    hy4_moe_fp8_single_gu_k<8><<<g1, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_fp8_single_down_k<8><<<g2, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_fp8_prefill_fused(const uint8_t* rec_d, const Hy4ExpertLayout& L,
                               const int32_t* rows_d, const float* weights_d, int R,
                               const bf16* x_d, float limit, bf16* mid_d, float* out_d, cudaStream_t st) {
  if (R <= 0) return;
  HIVE_CHECK(L.H % 16 == 0 && L.I % 16 == 0, "hy4_moe_fp8_prefill_fused: unsupported shape");
  moe_prefill_tc_k<true><<<dim3((L.I + 31) / 32, (R + 15) / 16), 128, 0, st>>>(
      rec_d, L, rows_d, weights_d, R, x_d, limit, mid_d, out_d);
  CUDA_CHECK(cudaGetLastError());
  moe_prefill_tc_k<false><<<dim3((L.H + 31) / 32, (R + 15) / 16), 128, 0, st>>>(
      rec_d, L, rows_d, weights_d, R, mid_d, limit, nullptr, out_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_fp8_dequant_rec(const uint8_t* rec_d, const Hy4ExpertLayout& L, bf16* g_out, bf16* u_out, bf16* d_out,
                             cudaStream_t st) {
  const hive::glm::Fp8BMat gw{rec_d + L.off_gw, reinterpret_cast<const float*>(rec_d + L.off_gs), L.I, L.H};
  const hive::glm::Fp8BMat uw{rec_d + L.off_uw, reinterpret_cast<const float*>(rec_d + L.off_us), L.I, L.H};
  const hive::glm::Fp8BMat dw{rec_d + L.off_dw, reinterpret_cast<const float*>(rec_d + L.off_ds), L.H, L.I};
  hy4_fp8_dequant(gw, g_out, st);
  hy4_fp8_dequant(uw, u_out, st);
  hy4_fp8_dequant(dw, d_out, st);
}

void hy4_moe_fp8_dequant_batch(const uint8_t* const* recs_d, int B, const Hy4ExpertLayout& L,
                              bf16* g_out, bf16* u_out, bf16* d_out, cudaStream_t st) {
  if (B <= 0) return;
  HIVE_CHECK(B <= 32 && L.H > 0 && L.I > 0 && L.H % 16 == 0 && L.I % 16 == 0,
             "hy4_moe_fp8_dequant_batch: invalid shape");
  const size_t chunks = (size_t)L.H * L.I / 16;
  const int blocks = (int)std::min<size_t>((chunks + 255) / 256, 65535);
  hy4_moe_fp8_dequant_batch_k<<<dim3(blocks, B, 3), 256, 0, st>>>(recs_d, L, g_out, u_out, d_out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_scatter_add_ordered(const bf16* y_d, const Hy4MoeDest* dests_d, int n_dest,
                                const int32_t* contrib_idx_d, const float* contrib_w_d,
                                int H, float* out_f32_d, cudaStream_t st) {
  if (n_dest <= 0 || H <= 0) return;
  hy4_moe_scatter_ordered_k<<<n_dest, 256, 0, st>>>(y_d, dests_d, contrib_idx_d, contrib_w_d, H, out_f32_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_gather_rows(const bf16* x_d, const int32_t* rows_d, int n_rows, int H, bf16* out_d, cudaStream_t st) {
  if (n_rows <= 0 || H <= 0) return;
  const int gy = std::min(n_rows, 65535);
  if ((H & 7) == 0 && (reinterpret_cast<uintptr_t>(x_d) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_d) & 15u) == 0) {
    const int H8 = H >> 3;
    const int gx = std::max(1, std::min((H8 + 255) / 256, 65535));
    hy4_gather_rows_vec8_kernel<<<dim3(gx, gy), 256, 0, st>>>(x_d, rows_d, n_rows, H8, out_d);
  } else {
    const int gx = std::max(1, std::min((H + 255) / 256, 65535));
    hy4_gather_rows_scalar_kernel<<<dim3(gx, gy), 256, 0, st>>>(x_d, rows_d, n_rows, H, out_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_swiglu_clamped(const bf16* gate_d, const bf16* up_d, bf16* out_d, int n_rows, int I, float limit,
                            cudaStream_t st) {
  const size_t n = static_cast<size_t>(n_rows) * static_cast<size_t>(I);
  if (n == 0) return;
  if ((n & 1u) == 0 && (reinterpret_cast<uintptr_t>(gate_d) & 3u) == 0 &&
      (reinterpret_cast<uintptr_t>(up_d) & 3u) == 0 && (reinterpret_cast<uintptr_t>(out_d) & 3u) == 0) {
    const size_t n2 = n >> 1;
    const int blocks = static_cast<int>(std::min<size_t>((n2 + 255) / 256, 65535 * 4));
    hy4_swiglu_clamped_vec2_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __nv_bfloat162*>(gate_d),
                                                           reinterpret_cast<const __nv_bfloat162*>(up_d),
                                                           reinterpret_cast<__nv_bfloat162*>(out_d), n2, limit);
  } else {
    const int blocks = static_cast<int>(std::min<size_t>((n + 255) / 256, 65535 * 4));
    hy4_swiglu_clamped_scalar_kernel<<<blocks, 256, 0, st>>>(gate_d, up_d, out_d, n, limit);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_scatter_add(const bf16* y_d, const int32_t* rows_d, const float* weights_d, int n_rows, int H,
                         float* out_f32_d, cudaStream_t st) {
  if (n_rows <= 0 || H <= 0) return;
  const int gy = std::min(n_rows, 65535);
  const int gx = std::max(1, std::min((H + 255) / 256, 65535));
  hy4_scatter_add_kernel<<<dim3(gx, gy), 256, 0, st>>>(y_d, rows_d, weights_d, n_rows, H, out_f32_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_scatter_add_f32(const float* y_f32, const int32_t* rows_d, int n_rows, int H,
                             float* out_f32_d, cudaStream_t st) {
  if (n_rows <= 0 || H <= 0) return;
  const int gy = std::min(n_rows, 65535);
  const int gx = std::max(1, std::min((H + 255) / 256, 65535));
  hy4_scatter_add_f32_kernel<<<dim3(gx, gy), 256, 0, st>>>(y_f32, rows_d, n_rows, H, out_f32_d);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void __launch_bounds__(256)
hy4_mx_direct_group_k(const int32_t* __restrict__ ids_d, const float* __restrict__ w_d,
                      const uint8_t* __restrict__ layer_slots_base, Hy4ExpertLayout L,
                      int M, int K, int E,
                      k::GroupDesc* __restrict__ desc_out, int32_t* __restrict__ rows_out,
                      float* __restrict__ rw_out, int32_t* __restrict__ counts_out,
                      float* __restrict__ zero_out_d, int zero_elems) {
  constexpr int kMaxPairs = 128;
  constexpr int kMaxE = 1024;
  __shared__ int32_t s_ids[kMaxPairs];
  __shared__ float s_w[kMaxPairs];
  __shared__ int32_t s_cnt[kMaxE];
  __shared__ int32_t s_off[kMaxE];
  __shared__ int32_t s_wrow[8];
  __shared__ int32_t s_wgrp[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total = M * K;

  if (tid < total) {
    s_ids[tid] = ids_d[tid];
    s_w[tid] = w_d[tid];
  }
  for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
  __syncthreads();

  if (tid < total) {
    const int e = s_ids[tid];
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int pass_row_base = 0;
  int pass_grp_base = 0;
  for (int base_e = 0; base_e < E; base_e += 256) {
    const int e = base_e + tid;
    const int c = (e < E) ? s_cnt[e] : 0;
    const int g = (c > 0) ? 1 : 0;

    int rc = c;
    int gc = g;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nr = __shfl_up_sync(0xffffffffu, rc, off);
      const int ng = __shfl_up_sync(0xffffffffu, gc, off);
      if (lane >= off) {
        rc += nr;
        gc += ng;
      }
    }
    if (lane == 31) {
      s_wrow[warp] = rc;
      s_wgrp[warp] = gc;
    }
    __syncthreads();

    if (warp == 0) {
      int wr = (lane < 8) ? s_wrow[lane] : 0;
      int wg = (lane < 8) ? s_wgrp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nr = __shfl_up_sync(0xffffffffu, wr, off);
        const int ng = __shfl_up_sync(0xffffffffu, wg, off);
        if (lane >= off) {
          wr += nr;
          wg += ng;
        }
      }
      if (lane < 8) {
        s_wrow[lane] = wr;
        s_wgrp[lane] = wg;
      }
    }
    __syncthreads();

    const int warp_row_off = (warp > 0) ? s_wrow[warp - 1] : 0;
    const int warp_grp_off = (warp > 0) ? s_wgrp[warp - 1] : 0;
    const int row_excl = pass_row_base + warp_row_off + (rc - c);
    const int grp_excl = pass_grp_base + warp_grp_off + (gc - g);

    if (e < E) {
      s_off[e] = row_excl;
      if (c > 0) {
        const uint8_t* rec = layer_slots_base + static_cast<size_t>(e) * L.total;
        desc_out[grp_excl] = {rec + L.off_gw, rec + L.off_gs, rec + L.off_uw, rec + L.off_us,
                              rec + L.off_dw, rec + L.off_ds, row_excl, c};
      }
    }
    pass_row_base += s_wrow[7];
    pass_grp_base += s_wgrp[7];
    __syncthreads();
  }

  if (tid == 0) {
    counts_out[0] = pass_grp_base;
    counts_out[1] = pass_row_base;
    for (int i = 0; i < total; ++i) {
      const int e = s_ids[i];
      if (e >= 0 && e < E) {
        const int pos = s_off[e]++;
        rows_out[pos] = i / K;
        rw_out[pos] = s_w[i];
      }
    }
  }
  if (zero_out_d != nullptr && zero_elems > 0) {
    const int n4 = zero_elems >> 2;
    float4* z4 = reinterpret_cast<float4*>(zero_out_d);
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = tid; i < n4; i += 256) z4[i] = z;
    for (int i = (n4 << 2) + tid; i < zero_elems; i += 256) zero_out_d[i] = 0.f;
  }
}

}  // namespace

void hy4_mx_direct_group_zero(const int32_t* ids_d, const float* w_d,
                              const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                              int M, int K, int E,
                              k::GroupDesc* desc_out, int32_t* rows_out, float* rw_out,
                              int32_t* counts_out, float* zero_out_d, int zero_elems, cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 8 && K >= 1 && M * K <= 128 && E >= 1 && E <= 1024,
             "hy4_mx_direct_group: invalid shape");
  hy4_mx_direct_group_k<<<1, 256, 0, st>>>(ids_d, w_d, layer_slots_base, L, M, K, E,
                                           desc_out, rows_out, rw_out, counts_out, zero_out_d, zero_elems);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mx_direct_group(const int32_t* ids_d, const float* w_d,
                         const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                         int M, int K, int E,
                         k::GroupDesc* desc_out, int32_t* rows_out, float* rw_out,
                         int32_t* counts_out, cudaStream_t st) {
  hy4_mx_direct_group_zero(ids_d, w_d, layer_slots_base, L, M, K, E,
                           desc_out, rows_out, rw_out, counts_out, nullptr, 0, st);
}

}  // namespace hive::hy4
