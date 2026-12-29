// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// SM120 native compressed-tensors uint4b8 (group_size = 128) LatentMoE & DFly2.1 logit-correction kernels:
//   - Bit-exact IEEE FP16 0x6400 2-instruction INT4 unpack: (u4 | 0x6400) - 0x6408 == u4 - 8 in [-8, +7]
//   - Half-warp (16 threads/row) 0%-tail-idle fused Gate+Up+ClampedSwiGLU and Down+Scatter kernels for H=I=1536
//   - Zero-sync GPU-direct grouping + CUDA-graph-safe fixed-grid dispatch for 100%-resident INT4 MoE (M <= 64)
//   - Batched INT4 -> BF16 dequantization for high-row-count prefill grouped cuBLAS GEMMs
//   - DFly2.1 logit_correction native INT4 kernels (fused gate+up+silu, scaled down_proj, fused out_proj + logits add).
#include "hive/hy4/hy4_experts.h"
#include "hive/hy4/hy4_kernels.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "hive/common.h"
#include "hy4_mma.cuh"

namespace hive::hy4 {

namespace {

__device__ __forceinline__ uint4 ld_stream(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

// Bit-exact uint4b8 unpack of 8 nibbles in `q` into 8 floats `[-8.0f, +7.0f]`:
//   nibbles (0,4), (1,5), (2,6), (3,7) are extracted as 4 half2 pairs via (u4 | 0x6400) - 0x6408.
__device__ __forceinline__ void unpack_u4b8_x8(uint32_t q, float (&w)[8]) {
  constexpr uint32_t kMask = 0x000F000Fu;
  constexpr uint32_t kBias = 0x64006400u;
  constexpr uint32_t kSub  = 0x64086408u;
  const __half2 hsub = *reinterpret_cast<const __half2*>(&kSub);

  const uint32_t p04 = (q & kMask) | kBias;
  const uint32_t p15 = ((q >> 4) & kMask) | kBias;
  const uint32_t p26 = ((q >> 8) & kMask) | kBias;
  const uint32_t p37 = ((q >> 12) & kMask) | kBias;

  const float2 f04 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p04), hsub));
  const float2 f15 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p15), hsub));
  const float2 f26 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p26), hsub));
  const float2 f37 = __half22float2(__hsub2(*reinterpret_cast<const __half2*>(&p37), hsub));

  w[0] = f04.x; w[4] = f04.y;
  w[1] = f15.x; w[5] = f15.y;
  w[2] = f26.x; w[6] = f26.y;
  w[3] = f37.x; w[7] = f37.y;
}

__device__ __forceinline__ void bf16x8_to_f(const uint4 v, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
  f[4] = __uint_as_float(v.z << 16);
  f[5] = __uint_as_float(v.z & 0xFFFF0000u);
  f[6] = __uint_as_float(v.w << 16);
  f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ float dot8(const float (&w)[8], const float (&x)[8]) {
  return fmaf(w[0], x[0], fmaf(w[1], x[1], fmaf(w[2], x[2], fmaf(w[3], x[3],
         fmaf(w[4], x[4], fmaf(w[5], x[5], fmaf(w[6], x[6], w[7] * x[7])))))));
}

__device__ __forceinline__ float halfwarp_sum(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return (g / (1.f + __expf(-g))) * u;
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

// =================================================================================================
// 1. Zero-Sync Parallel GPU-Direct Grouping for 100%-Resident INT4 LatentMoE (M <= 128, K = 16, E <= 512)
//    All 512 threads participate in histogramming, 16-warp shared-memory prefix scan, and scatter!
// =================================================================================================
__global__ void __launch_bounds__(512)
hy4_int4_direct_group_k(const int32_t* __restrict__ ids_d, const float* __restrict__ w_d,
                        const uint8_t* __restrict__ layer_slots_base, size_t rec_stride,
                        int M, int K, int E,
                        Hy4Int4Group* __restrict__ groups_out,
                        int32_t* __restrict__ pair_row_out,
                        float* __restrict__ pair_w_out,
                        int32_t* __restrict__ counts_out,
                        float* __restrict__ zero_out_d,
                        int zero_elems) {
  pdl::wait();
  __shared__ int32_t cnt[512];
  __shared__ int32_t cur[512];
  __shared__ int32_t warp_c[16];
  __shared__ int32_t warp_g[16];

  const int tid = threadIdx.x;
  if (zero_out_d != nullptr && zero_elems > 0) {
    const int n4 = zero_elems >> 2;
    float4* z4 = reinterpret_cast<float4*>(zero_out_d);
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = tid; i < n4; i += 512) z4[i] = z;
    for (int i = (n4 << 2) + tid; i < zero_elems; i += 512) zero_out_d[i] = 0.f;
  }
  cnt[tid] = 0;
  cur[tid] = 0;
  __syncthreads();

  const int np = M * K;
  for (int p = tid; p < np; p += 512) {
    const int e = ids_d[p];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();

  const int c = (tid < E) ? cnt[tid] : 0;
  const int g = (c > 0) ? 1 : 0;
  int sc = c;
  int sg = g;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up_sync(0xffffffffu, sc, d);
    const int ng = __shfl_up_sync(0xffffffffu, sg, d);
    if (lane >= d) {
      sc += nc;
      sg += ng;
    }
  }
  if (lane == 31) {
    warp_c[warp] = sc;
    warp_g[warp] = sg;
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 16) ? warp_c[lane] : 0;
    int wg = (lane < 16) ? warp_g[lane] : 0;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, wc, d);
      const int ng = __shfl_up_sync(0xffffffffu, wg, d);
      if (lane >= d) {
        wc += nc;
        wg += ng;
      }
    }
    if (lane < 16) {
      warp_c[lane] = wc;
      warp_g[lane] = wg;
    }
  }
  __syncthreads();

  const int base_c = (warp > 0) ? warp_c[warp - 1] : 0;
  const int base_g = (warp > 0) ? warp_g[warp - 1] : 0;
  const int off_e = base_c + sc - c;
  const int grp_e = base_g + sg - g;
  if (c > 0) {
    cur[tid] = off_e;
    groups_out[grp_e] = {layer_slots_base + static_cast<size_t>(tid) * rec_stride, off_e, c};
  }
  if (tid == 511) {
    counts_out[0] = warp_g[15];
    counts_out[1] = warp_c[15];
  }
  __syncthreads();

  for (int p = tid; p < np; p += 512) {
    const int e = ids_d[p];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int dst = atomicAdd(&cur[e], 1);
      pair_row_out[dst] = p / K;
      pair_w_out[dst] = w_d[p];
    }
  }
  pdl::trigger();
}

// Zero-Sync 16-Segment L2-Sorted Parallel GPU-Direct Prefill Grouping + 64-Row Tile Emitter (K = 16, E <= 512).
// Partitions `sub_T` into 16 contiguous token segments (1 warp per segment, private SMEM row `seg_cnt[warp][512]` ->
// 16x lower SMEM atomic contention and 16-way monotonic token ordering in `pair_row_out` for L2 locality!).
__global__ void __launch_bounds__(512)
hy4_int4_prefill_group_k(const int32_t* __restrict__ ids_d, const float* __restrict__ w_d,
                         const uint8_t* __restrict__ layer_slots_base, size_t rec_stride,
                         int sub_T, int row_base, int K, int E,
                         Hy4Int4Tile* __restrict__ tiles_out,
                         int32_t* __restrict__ n_tiles_out,
                         int32_t* __restrict__ pair_row_out,
                         float* __restrict__ pair_w_out) {
  __shared__ int32_t seg_cnt[16][512];  // 32 KiB
  __shared__ int32_t warp_c[16];
  __shared__ int32_t warp_t[16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int s = 0; s < 16; ++s) seg_cnt[s][tid] = 0;
  __syncthreads();

  // Partition sub_T tokens into 16 contiguous segments so each warp histograms only its own token range.
  const int t_beg = (sub_T * warp) >> 4;
  const int t_end = (sub_T * (warp + 1)) >> 4;
  const int p_beg = t_beg * K;
  const int p_end = t_end * K;
  for (int p = p_beg + lane; p < p_end; p += 32) {
    const int e = ids_d[p];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicAdd(&seg_cnt[warp][e], 1);
  }
  __syncthreads();

  int c = 0;
  if (tid < E) {
#pragma unroll
    for (int s = 0; s < 16; ++s) c += seg_cnt[s][tid];
  }
  const int nt = (c + 63) >> 6;
  int sc = c;
  int st = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up_sync(0xffffffffu, sc, d);
    const int ntv = __shfl_up_sync(0xffffffffu, st, d);
    if (lane >= d) {
      sc += nc;
      st += ntv;
    }
  }
  if (lane == 31) {
    warp_c[warp] = sc;
    warp_t[warp] = st;
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 16) ? warp_c[lane] : 0;
    int wt = (lane < 16) ? warp_t[lane] : 0;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, wc, d);
      const int ntv = __shfl_up_sync(0xffffffffu, wt, d);
      if (lane >= d) {
        wc += nc;
        wt += ntv;
      }
    }
    if (lane < 16) {
      warp_c[lane] = wc;
      warp_t[lane] = wt;
    }
  }
  __syncthreads();

  const int base_c = (warp > 0) ? warp_c[warp - 1] : 0;
  const int base_t = (warp > 0) ? warp_t[warp - 1] : 0;
  const int off_e  = base_c + sc - c;
  const int tile_e = base_t + st - nt;
  if (c > 0) {
    int run = off_e;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cnt_s = seg_cnt[s][tid];
      seg_cnt[s][tid] = run;
      run += cnt_s;
    }
    const uint8_t* rec = layer_slots_base + static_cast<size_t>(tid) * rec_stride;
    for (int t = 0; t < nt; ++t) {
      const int first = t << 6;
      const int rem = c - first;
      const int tc = (rem < 64) ? rem : 64;
      tiles_out[tile_e + t] = {rec, off_e + first, tc};
    }
  }
  if (tid == 511) {
    n_tiles_out[0] = warp_t[15];
  }
  __syncthreads();

  for (int p = p_beg + lane; p < p_end; p += 32) {
    const int e = ids_d[p];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int dst = atomicAdd(&seg_cnt[warp][e], 1);
      pair_row_out[dst] = row_base + (p / K);
      pair_w_out[dst]   = w_d[p];
    }
  }
}

// =================================================================================================
// 2. Half-Warp (16 threads/row) Direct INT4 Fused Gate+Up+ClampedSwiGLU & Down+Scatter
//    For H=1536, I=1536: 1536/8 = 192 uint32 = 48 uint4 -> 48/16 = 3 full iterations, 0% tail idle!
// =================================================================================================
template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_int4_gu_direct_k(const Hy4Int4Group* __restrict__ groups,
                         const int32_t* __restrict__ counts_d,
                         Hy4ExpertLayout L,
                         const int32_t* __restrict__ pair_row_d,
                         const bf16* __restrict__ x_d,
                         float swiglu_limit,
                         bf16* __restrict__ mid_buf_d) {
  // Bank-conflict-free padded activation cache for cnt == 1 (48 * 36 * 4 = 6.75 KiB -> full 6 CTAs/SM on SM120).
  __shared__ float sx[48][36];
  pdl::wait();
  const int g = blockIdx.y;
  if (g >= __ldg(counts_d)) return;

  const int hw = threadIdx.x >> 4;    // 0..15 half-warps per block
  const int lane = threadIdx.x & 15;  // 0..15 lanes per row
  const int i = blockIdx.x * 16 + hw;

  const Hy4Int4Group grp = groups[g];
  const uint8_t* rec = grp.rec;
  const int off = grp.off;
  const int cnt = grp.cnt;
  const int k_u4 = L.H >> 5;  // 1536 / 32 = 48 uint4 per row (32 INT4 per uint4)

  // Block-uniform fast path for cnt == 1 (100% of M=1 decode, 80-95% of M=2..8 verify):
  // cooperatively unpack x_d[row] ONCE into padded SMEM (16x fewer global/L1 loads & bf16 shifts, 0 bank conflicts).
  if (cnt == 1 && k_u4 <= 48) {
    const int row = __ldg(pair_row_d + off);
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(x_d + static_cast<size_t>(row) * L.H);
    const int n_u4 = L.H >> 3;
    for (int u = threadIdx.x; u < n_u4; u += 256) {
      float xf[8];
      bf16x8_to_f(__ldg(xr_u4 + u), xf);
      const int c = u >> 2;
      const int j8 = (u & 3) << 3;
      *reinterpret_cast<float4*>(&sx[c][j8]) = make_float4(xf[0], xf[1], xf[2], xf[3]);
      *reinterpret_cast<float4*>(&sx[c][j8 + 4]) = make_float4(xf[4], xf[5], xf[6], xf[7]);
    }
    __syncthreads();
    if (i >= L.I) return;

    const uint4* wg = reinterpret_cast<const uint4*>(rec + L.off_gw + static_cast<size_t>(i) * (L.H / 2));
    const uint4* wu = reinterpret_cast<const uint4*>(rec + L.off_uw + static_cast<size_t>(i) * (L.H / 2));
    const bf16* sgr = reinterpret_cast<const bf16*>(rec + L.off_gs) + static_cast<size_t>(i) * L.sb_h;
    const bf16* sur = reinterpret_cast<const bf16*>(rec + L.off_us) + static_cast<size_t>(i) * L.sb_h;

    float ag0 = 0.f, au0 = 0.f;
    for (int c = lane; c < k_u4; c += 16) {
      const uint4 qg = ld_stream(wg + c);
      const uint4 qu = ld_stream(wu + c);
      const float sg = bf2f(__ldg(sgr + (c >> 2)));
      const float su = bf2f(__ldg(sur + (c >> 2)));
      const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
      const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 x0 = *reinterpret_cast<const float4*>(&sx[c][j * 8]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sx[c][j * 8 + 4]);
        const float xf[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float fw[8];
        unpack_u4b8_x8(gw[j], fw);
        ag0 = fmaf(dot8(fw, xf), sg, ag0);
        unpack_u4b8_x8(uw[j], fw);
        au0 = fmaf(dot8(fw, xf), su, au0);
      }
    }
    pdl::trigger();
    const float gs = halfwarp_sum(ag0);
    const float us = halfwarp_sum(au0);
    if (lane == 0) mid_buf_d[static_cast<size_t>(off) * L.I + i] = f2bf(clamped_swiglu(gs, us, swiglu_limit));
    return;
  }

  if (i >= L.I) return;
  const uint4* wg = reinterpret_cast<const uint4*>(rec + L.off_gw + static_cast<size_t>(i) * (L.H / 2));
  const uint4* wu = reinterpret_cast<const uint4*>(rec + L.off_uw + static_cast<size_t>(i) * (L.H / 2));
  const bf16* sgr = reinterpret_cast<const bf16*>(rec + L.off_gs) + static_cast<size_t>(i) * L.sb_h;
  const bf16* sur = reinterpret_cast<const bf16*>(rec + L.off_us) + static_cast<size_t>(i) * L.sb_h;

  if (cnt == 1) {
    float ag0 = 0.f, au0 = 0.f;
    const int row = __ldg(pair_row_d + off);
    const bf16* xr_base = x_d + static_cast<size_t>(row) * L.H;
    for (int c = lane; c < k_u4; c += 16) {
      const uint4 qg = ld_stream(wg + c);
      const uint4 qu = ld_stream(wu + c);
      const float sg = bf2f(__ldg(sgr + (c >> 2)));
      const float su = bf2f(__ldg(sur + (c >> 2)));
      const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
      const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = (c * 4 + j) * 8;
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(xr_base + col));
        float xf[8], fw[8];
        bf16x8_to_f(xr, xf);
        unpack_u4b8_x8(gw[j], fw);
        ag0 = fmaf(dot8(fw, xf), sg, ag0);
        unpack_u4b8_x8(uw[j], fw);
        au0 = fmaf(dot8(fw, xf), su, au0);
      }
    }
    pdl::trigger();
    const float gs = halfwarp_sum(ag0);
    const float us = halfwarp_sum(au0);
    if (lane == 0) mid_buf_d[static_cast<size_t>(off) * L.I + i] = f2bf(clamped_swiglu(gs, us, swiglu_limit));
    return;
  }

  if constexpr (MAX_R > 1) {
    // Dedicated cnt == 2 single-pass fast path (common in M=2..24 verify): hoisted row indices, 1x x_d load, 0 spill.
    if (cnt == 2) {
      const int row0 = __ldg(pair_row_d + off);
      const int row1 = __ldg(pair_row_d + off + 1);
      const bf16* xb0 = x_d + static_cast<size_t>(row0) * L.H;
      const bf16* xb1 = x_d + static_cast<size_t>(row1) * L.H;
      float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
      for (int c = lane; c < k_u4; c += 16) {
        const uint4 qg = ld_stream(wg + c);
        const uint4 qu = ld_stream(wu + c);
        const float sg = bf2f(__ldg(sgr + (c >> 2)));
        const float su = bf2f(__ldg(sur + (c >> 2)));
        const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
        const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = (c * 4 + j) * 8;
          float fg[8], fu[8], xf0[8], xf1[8];
          unpack_u4b8_x8(gw[j], fg);
          unpack_u4b8_x8(uw[j], fu);
          bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(xb0 + col)), xf0);
          bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(xb1 + col)), xf1);
          ag0 = fmaf(dot8(fg, xf0), sg, ag0);
          au0 = fmaf(dot8(fu, xf0), su, au0);
          ag1 = fmaf(dot8(fg, xf1), sg, ag1);
          au1 = fmaf(dot8(fu, xf1), su, au1);
        }
      }
      pdl::trigger();
      const float gs0 = halfwarp_sum(ag0), us0 = halfwarp_sum(au0);
      const float gs1 = halfwarp_sum(ag1), us1 = halfwarp_sum(au1);
      if (lane == 0) {
        mid_buf_d[static_cast<size_t>(off) * L.I + i] = f2bf(clamped_swiglu(gs0, us0, swiglu_limit));
        mid_buf_d[static_cast<size_t>(off + 1) * L.I + i] = f2bf(clamped_swiglu(gs1, us1, swiglu_limit));
      }
      return;
    }

    for (int r0 = 0; r0 < cnt; r0 += MAX_R) {
      const int rb = min(MAX_R, cnt - r0);
      int rows[MAX_R];
      float ag[MAX_R], au[MAX_R];
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        rows[r] = (r < rb) ? __ldg(pair_row_d + off + r0 + r) : 0;
        ag[r] = 0.f;
        au[r] = 0.f;
      }

      for (int c = lane; c < k_u4; c += 16) {
        const uint4 qg = ld_stream(wg + c);
        const uint4 qu = ld_stream(wu + c);
        const float sg = bf2f(__ldg(sgr + (c >> 2)));
        const float su = bf2f(__ldg(sur + (c >> 2)));
        const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
        const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float fg[8], fu[8];
          unpack_u4b8_x8(gw[j], fg);
          unpack_u4b8_x8(uw[j], fu);
          const int col = (c * 4 + j) * 8;
#pragma unroll
          for (int r = 0; r < MAX_R; ++r) {
            if (r >= rb) break;
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x_d + static_cast<size_t>(rows[r]) * L.H + col));
            float xf[8];
            bf16x8_to_f(xr, xf);
            ag[r] = fmaf(dot8(fg, xf), sg, ag[r]);
            au[r] = fmaf(dot8(fu, xf), su, au[r]);
          }
        }
      }

      if (r0 + MAX_R >= cnt) pdl::trigger();
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r >= rb) break;
        const float gs = halfwarp_sum(ag[r]);
        const float us = halfwarp_sum(au[r]);
        if (lane == 0) {
          mid_buf_d[static_cast<size_t>(off + r0 + r) * L.I + i] = f2bf(clamped_swiglu(gs, us, swiglu_limit));
        }
      }
    }
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_int4_down_direct_k(const Hy4Int4Group* __restrict__ groups,
                           const int32_t* __restrict__ counts_d,
                           Hy4ExpertLayout L,
                           const int32_t* __restrict__ pair_row_d,
                           const float* __restrict__ pair_w_d,
                           const bf16* __restrict__ mid_buf_d,
                           float* __restrict__ out_f32_d) {
  __shared__ float sm[48][36];
  // Safe pre-wait weight prefetch: `gu_direct_k` executed `pdl::wait()` on `direct_group_k` before any CTA could
  // exit or trigger, so `counts_d` and `groups` are guaranteed globally visible before `down_direct_k` starts.
  const int g = blockIdx.y;
  if (g >= __ldg(counts_d)) {
    pdl::wait();
    return;
  }

  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int h = blockIdx.x * 16 + hw;
  const Hy4Int4Group grp = groups[g];
  const uint8_t* rec = grp.rec;
  const int off = grp.off;
  const int cnt = grp.cnt;
  const int k_u4 = L.I >> 5;

  const uint4* wd = (h < L.H) ? reinterpret_cast<const uint4*>(rec + L.off_dw + static_cast<size_t>(h) * (L.I / 2)) : nullptr;
  const bf16* sdr = (h < L.H) ? (reinterpret_cast<const bf16*>(rec + L.off_ds) + static_cast<size_t>(h) * L.sb_i) : nullptr;
  uint4 qd0 = make_uint4(0u, 0u, 0u, 0u);
  float sd0 = 0.f;
  if (h < L.H && lane < k_u4) {
    qd0 = ld_stream(wd + lane);
    sd0 = bf2f(__ldg(sdr + (lane >> 2)));
  }

  pdl::wait();

  if (cnt == 1 && k_u4 <= 48) {
    const uint4* mb_u4 = reinterpret_cast<const uint4*>(mid_buf_d + static_cast<size_t>(off) * L.I);
    const int n_u4 = L.I >> 3;
    for (int u = threadIdx.x; u < n_u4; u += 256) {
      float mf[8];
      bf16x8_to_f(__ldg(mb_u4 + u), mf);
      const int c = u >> 2;
      const int j8 = (u & 3) << 3;
      *reinterpret_cast<float4*>(&sm[c][j8]) = make_float4(mf[0], mf[1], mf[2], mf[3]);
      *reinterpret_cast<float4*>(&sm[c][j8 + 4]) = make_float4(mf[4], mf[5], mf[6], mf[7]);
    }
    __syncthreads();
    if (h >= L.H) return;

    float acc0 = 0.f;
    for (int c = lane; c < k_u4; c += 16) {
      const uint4 qd = (c == lane) ? qd0 : ld_stream(wd + c);
      const float sd = (c == lane) ? sd0 : bf2f(__ldg(sdr + (c >> 2)));
      const uint32_t dw[4] = {qd.x, qd.y, qd.z, qd.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 m0 = *reinterpret_cast<const float4*>(&sm[c][j * 8]);
        const float4 m1 = *reinterpret_cast<const float4*>(&sm[c][j * 8 + 4]);
        const float mf[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        float fd[8];
        unpack_u4b8_x8(dw[j], fd);
        acc0 = fmaf(dot8(fd, mf), sd, acc0);
      }
    }
    pdl::trigger();
    const float sum = halfwarp_sum(acc0);
    if (lane == 0) {
      const int row = __ldg(pair_row_d + off);
      const float wt = __ldg(pair_w_d + off);
      atomicAdd(out_f32_d + static_cast<size_t>(row) * L.H + h, sum * wt);
    }
    return;
  }

  if (h >= L.H) return;

  if (cnt == 1) {
    float acc0 = 0.f;
    const bf16* mb = mid_buf_d + static_cast<size_t>(off) * L.I;
    for (int c = lane; c < k_u4; c += 16) {
      const uint4 qd = (c == lane) ? qd0 : ld_stream(wd + c);
      const float sd = (c == lane) ? sd0 : bf2f(__ldg(sdr + (c >> 2)));
      const uint32_t dw[4] = {qd.x, qd.y, qd.z, qd.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float fd[8], mf[8];
        unpack_u4b8_x8(dw[j], fd);
        const int col = (c * 4 + j) * 8;
        bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(mb + col)), mf);
        acc0 = fmaf(dot8(fd, mf), sd, acc0);
      }
    }
    pdl::trigger();
    const float sum = halfwarp_sum(acc0);
    if (lane == 0) {
      const int row = __ldg(pair_row_d + off);
      const float wt = __ldg(pair_w_d + off);
      atomicAdd(out_f32_d + static_cast<size_t>(row) * L.H + h, sum * wt);
    }
    return;
  }

  if constexpr (MAX_R > 1) {
    if (cnt == 2) {
      const bf16* mb0 = mid_buf_d + static_cast<size_t>(off) * L.I;
      const bf16* mb1 = mid_buf_d + static_cast<size_t>(off + 1) * L.I;
      float acc0 = 0.f, acc1 = 0.f;
      for (int c = lane; c < k_u4; c += 16) {
        const uint4 qd = (c == lane) ? qd0 : ld_stream(wd + c);
        const float sd = (c == lane) ? sd0 : bf2f(__ldg(sdr + (c >> 2)));
        const uint32_t dw[4] = {qd.x, qd.y, qd.z, qd.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float fd[8], mf0[8], mf1[8];
          unpack_u4b8_x8(dw[j], fd);
          const int col = (c * 4 + j) * 8;
          bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(mb0 + col)), mf0);
          bf16x8_to_f(__ldg(reinterpret_cast<const uint4*>(mb1 + col)), mf1);
          acc0 = fmaf(dot8(fd, mf0), sd, acc0);
          acc1 = fmaf(dot8(fd, mf1), sd, acc1);
        }
      }
      pdl::trigger();
      const float sum0 = halfwarp_sum(acc0);
      const float sum1 = halfwarp_sum(acc1);
      if (lane == 0) {
        const int row0 = __ldg(pair_row_d + off);
        const int row1 = __ldg(pair_row_d + off + 1);
        const float wt0 = __ldg(pair_w_d + off);
        const float wt1 = __ldg(pair_w_d + off + 1);
        atomicAdd(out_f32_d + static_cast<size_t>(row0) * L.H + h, sum0 * wt0);
        atomicAdd(out_f32_d + static_cast<size_t>(row1) * L.H + h, sum1 * wt1);
      }
      return;
    }

    for (int r0 = 0; r0 < cnt; r0 += MAX_R) {
      const int rb = min(MAX_R, cnt - r0);
      float acc[MAX_R];
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) acc[r] = 0.f;

      for (int c = lane; c < k_u4; c += 16) {
        const uint4 qd = (r0 == 0 && c == lane) ? qd0 : ld_stream(wd + c);
        const float sd = (r0 == 0 && c == lane) ? sd0 : bf2f(__ldg(sdr + (c >> 2)));
        const uint32_t dw[4] = {qd.x, qd.y, qd.z, qd.w};

#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float fd[8];
          unpack_u4b8_x8(dw[j], fd);
          const int col = (c * 4 + j) * 8;
#pragma unroll
          for (int r = 0; r < MAX_R; ++r) {
            if (r >= rb) break;
            const uint4 mr = __ldg(reinterpret_cast<const uint4*>(mid_buf_d + static_cast<size_t>(off + r0 + r) * L.I + col));
            float mf[8];
            bf16x8_to_f(mr, mf);
            acc[r] = fmaf(dot8(fd, mf), sd, acc[r]);
          }
        }
      }

      if (r0 + MAX_R >= cnt) pdl::trigger();
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r >= rb) break;
        const float sum = halfwarp_sum(acc[r]);
        if (lane == 0) {
          const int row = __ldg(pair_row_d + off + r0 + r);
          const float wt = __ldg(pair_w_d + off + r0 + r);
          atomicAdd(out_f32_d + static_cast<size_t>(row) * L.H + h, sum * wt);
        }
      }
    }
  }
}

// =================================================================================================
// 3. Single-Expert Direct INT4 Small-R Prefill (R <= 8, zero dequant overhead)
// =================================================================================================
template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_int4_single_gu_k(const uint8_t* __restrict__ rec, Hy4ExpertLayout L,
                         const int32_t* __restrict__ rows_d, int R,
                         const bf16* __restrict__ x_d, float swiglu_limit, bf16* __restrict__ mid_buf_d) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int i = blockIdx.x * 16 + hw;
  if (i >= L.I) return;

  int rows[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) rows[r] = (r < R) ? __ldg(rows_d + r) : 0;

  const int k_u4 = L.H >> 5;
  const uint4* wg = reinterpret_cast<const uint4*>(rec + L.off_gw + static_cast<size_t>(i) * (L.H / 2));
  const uint4* wu = reinterpret_cast<const uint4*>(rec + L.off_uw + static_cast<size_t>(i) * (L.H / 2));
  const bf16* sgr = reinterpret_cast<const bf16*>(rec + L.off_gs) + static_cast<size_t>(i) * L.sb_h;
  const bf16* sur = reinterpret_cast<const bf16*>(rec + L.off_us) + static_cast<size_t>(i) * L.sb_h;

  float ag[MAX_R], au[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) { ag[r] = 0.f; au[r] = 0.f; }

  for (int c = lane; c < k_u4; c += 16) {
    const uint4 qg = ld_stream(wg + c);
    const uint4 qu = ld_stream(wu + c);
    const float sg = bf2f(__ldg(sgr + (c >> 2)));
    const float su = bf2f(__ldg(sur + (c >> 2)));
    const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
    const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
    float dg[MAX_R], du[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) { dg[r] = 0.f; du[r] = 0.f; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fg[8], fu[8];
      unpack_u4b8_x8(gw[j], fg);
      unpack_u4b8_x8(uw[j], fu);
      const int col = (c * 4 + j) * 8;
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r >= R) break;
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x_d + static_cast<size_t>(rows[r]) * L.H + col));
        float xf[8];
        bf16x8_to_f(xr, xf);
        dg[r] += dot8(fg, xf);
        du[r] += dot8(fu, xf);
      }
    }
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r >= R) break;
      ag[r] = fmaf(dg[r], sg, ag[r]);
      au[r] = fmaf(du[r], su, au[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    if (r >= R) break;
    const float gs = halfwarp_sum(ag[r]);
    const float us = halfwarp_sum(au[r]);
    if (lane == 0) mid_buf_d[static_cast<size_t>(r) * L.I + i] = f2bf(clamped_swiglu(gs, us, swiglu_limit));
  }
}

template <int MAX_R>
__global__ void __launch_bounds__(256)
hy4_moe_int4_single_down_k(const uint8_t* __restrict__ rec, Hy4ExpertLayout L,
                           const int32_t* __restrict__ rows_d, const float* __restrict__ weights_d, int R,
                           const bf16* __restrict__ mid_buf_d, float* __restrict__ out_f32_d) {
  const int hw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const int h = blockIdx.x * 16 + hw;
  if (h >= L.H) return;

  const int k_u4 = L.I >> 5;
  const uint4* wd = reinterpret_cast<const uint4*>(rec + L.off_dw + static_cast<size_t>(h) * (L.I / 2));
  const bf16* sdr = reinterpret_cast<const bf16*>(rec + L.off_ds) + static_cast<size_t>(h) * L.sb_i;

  float acc[MAX_R];
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) acc[r] = 0.f;

  for (int c = lane; c < k_u4; c += 16) {
    const uint4 qd = ld_stream(wd + c);
    const float sd = bf2f(__ldg(sdr + (c >> 2)));
    const uint32_t dw[4] = {qd.x, qd.y, qd.z, qd.w};
    float dd[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) dd[r] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fd[8];
      unpack_u4b8_x8(dw[j], fd);
      const int col = (c * 4 + j) * 8;
#pragma unroll
      for (int r = 0; r < MAX_R; ++r) {
        if (r >= R) break;
        const uint4 mr = __ldg(reinterpret_cast<const uint4*>(mid_buf_d + static_cast<size_t>(r) * L.I + col));
        float mf[8];
        bf16x8_to_f(mr, mf);
        dd[r] += dot8(fd, mf);
      }
    }
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
      if (r >= R) break;
      acc[r] = fmaf(dd[r], sd, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < MAX_R; ++r) {
    if (r >= R) break;
    const float sum = halfwarp_sum(acc[r]);
    if (lane == 0) {
      const int row = __ldg(rows_d + r);
      const float wt = __ldg(weights_d + r);
      atomicAdd(out_f32_d + static_cast<size_t>(row) * L.H + h, sum * wt);
    }
  }
}

// =================================================================================================
// 4. Batched INT4 -> BF16 Vectorized Dequantization for Prefill Grouped cuBLAS GEMM
//    Each thread decodes one uint4 (32 INT4 = 1/4 group) into 4 x uint4 BF16 stores.
// =================================================================================================
__global__ void __launch_bounds__(256)
hy4_moe_int4_dequant_batch_k(const uint8_t* const* __restrict__ recs, Hy4ExpertLayout L,
                             bf16* __restrict__ gate, bf16* __restrict__ up, bf16* __restrict__ down) {
  const int matrix = blockIdx.z;
  const int K = (matrix == 2) ? L.I : L.H;
  const int N = (matrix == 2) ? L.H : L.I;
  const int cpr = K >> 5;  // uint4 chunks per row (32 INT4 each)
  const int sb = K >> 7;   // group-128 scales per row
  const uint8_t* rec = recs[blockIdx.y];
  const uint4* w = reinterpret_cast<const uint4*>(rec + (matrix == 0 ? L.off_gw : matrix == 1 ? L.off_uw : L.off_dw));
  const bf16* scales = reinterpret_cast<const bf16*>(rec + (matrix == 0 ? L.off_gs : matrix == 1 ? L.off_us : L.off_ds));
  uint4* dst_base = reinterpret_cast<uint4*>((matrix == 0 ? gate : matrix == 1 ? up : down) +
                                             static_cast<size_t>(blockIdx.y) * N * K);

  const size_t total = static_cast<size_t>(N) * static_cast<size_t>(cpr);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint32_t iu = static_cast<uint32_t>(i);
    const uint32_t row = iu / static_cast<uint32_t>(cpr);
    const uint32_t col = iu - row * static_cast<uint32_t>(cpr);
    const float sc = bf2f(__ldg(scales + static_cast<size_t>(row) * sb + (col >> 2)));
    const uint4 q = ld_stream(w + i);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    uint4* out = dst_base + 4 * i;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float f[8];
      unpack_u4b8_x8(words[j], f);
      out[j] = make_uint4(pack_bf16x2_u32(f[0] * sc, f[1] * sc),
                          pack_bf16x2_u32(f[2] * sc, f[3] * sc),
                          pack_bf16x2_u32(f[4] * sc, f[5] * sc),
                          pack_bf16x2_u32(f[6] * sc, f[7] * sc));
    }
  }
}

// =================================================================================================
// 4b. SM120 Native FP8 (m16n8k32.e4m3.e4m3) + Dynamic Row-Gated Direct INT4 MoE Prefill
//     - Exact __byte_perm LUT INT4->E4M3 weight unpack + on-chip group-128 BF16->E4M3 activation quant
//     - Dynamic warp partitioning by tile.cnt (<=16 -> 1x8, <=32 -> 2x4, <=64 -> 4x2 warps)
//     - Verified REG:126/128 STACK:0 LOCAL:0 (zero spill!)
// =================================================================================================
__device__ __forceinline__ void mma_moe_fp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint16_t moe_f32x2_to_e4m3x2(float x0, float x1) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x0), "f"(x1));
  return out;
}

__device__ __forceinline__ uint32_t moe_f32x4_to_e4m3x4(float x0, float x1, float x2, float x3) {
  const uint32_t lo = moe_f32x2_to_e4m3x2(x0, x1);
  const uint32_t hi = moe_f32x2_to_e4m3x2(x2, x3);
  return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t unpack_int4x4_to_e4m3x4(uint32_t nib4) {
  const uint32_t sel = nib4 & 0x7777u;
  const uint32_t lo = __byte_perm(0xCACCCED0u, 0xB8C0C4C8u, sel);  // -8..-1
  const uint32_t hi = __byte_perm(0x44403800u, 0x4E4C4A48u, sel);  //  0..+7
  const uint32_t m_even = ((nib4 & 0x0808u) >> 3) * 0xFFu;
  const uint32_t m_odd  = ((nib4 & 0x8080u) >> 7) * 0xFFu;
  const uint32_t mask   = __byte_perm(m_even, m_odd, 0x5140u);
  return (hi & mask) | (lo & ~mask);
}

__device__ __forceinline__ uint4 unpack_int4x16_to_e4m3x16(uint32_t w0, uint32_t w1) {
  return make_uint4(unpack_int4x4_to_e4m3x4(w0),
                    unpack_int4x4_to_e4m3x4(w0 >> 16),
                    unpack_int4x4_to_e4m3x4(w1),
                    unpack_int4x4_to_e4m3x4(w1 >> 16));
}

__device__ __forceinline__ void quant_row_chunk16_bf16_to_smem(
    const bf16* __restrict__ src_row, bool valid_row, int c16,
    uint8_t (&A_row_smem)[128], float* As_row_smem, int row_idx) {
  float xf[16];
  float amax = 0.f;
  if (valid_row) {
    const uint4* xp = reinterpret_cast<const uint4*>(src_row + (c16 << 4));
    const uint4 v0 = __ldg(xp);
    const uint4 v1 = __ldg(xp + 1);
    const uint32_t u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      xf[2 * j + 0] = __uint_as_float(u[j] << 16);
      xf[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
      amax = fmaxf(amax, fmaxf(fabsf(xf[2 * j + 0]), fabsf(xf[2 * j + 1])));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j) xf[j] = 0.f;
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

  const float scale = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 0.f;
  const float inv   = (amax > 1e-30f) ? (448.0f / amax) : 0.f;

  uint4 q16;
  if (valid_row && amax > 1e-30f) {
    q16.x = moe_f32x4_to_e4m3x4(xf[0] * inv,  xf[1] * inv,  xf[2] * inv,  xf[3] * inv);
    q16.y = moe_f32x4_to_e4m3x4(xf[4] * inv,  xf[5] * inv,  xf[6] * inv,  xf[7] * inv);
    q16.z = moe_f32x4_to_e4m3x4(xf[8] * inv,  xf[9] * inv,  xf[10] * inv, xf[11] * inv);
    q16.w = moe_f32x4_to_e4m3x4(xf[12] * inv, xf[13] * inv, xf[14] * inv, xf[15] * inv);
  } else {
    q16 = make_uint4(0, 0, 0, 0);
  }
  *reinterpret_cast<uint4*>(&A_row_smem[(c16 ^ (row_idx & 7)) << 4]) = q16;
  if (c16 == 0) *As_row_smem = scale;
}

__global__ void __launch_bounds__(256, 2)
sm120_moe_int4_tc_gu_k(const Hy4Int4Tile* __restrict__ tiles, Hy4ExpertLayout L,
                       const int32_t* __restrict__ pair_row_d, const bf16* __restrict__ x_d,
                       float swiglu_limit, bf16* __restrict__ mid_buf_d,
                       const int32_t* __restrict__ n_tiles_d = nullptr) {
  if (n_tiles_d != nullptr && static_cast<int>(blockIdx.y) >= __ldg(n_tiles_d)) return;
  __shared__ alignas(16) uint8_t A_s[64][128];
  __shared__ alignas(16) uint8_t Bg_s[64][128];
  __shared__ alignas(16) uint8_t Bu_s[64][128];
  __shared__ float As_s[64];
  __shared__ float Bgs_s[64];
  __shared__ float Bus_s[64];
  __shared__ int32_t s_row[64];

  const Hy4Int4Tile tile = tiles[blockIdx.y];
  const int row_cnt = tile.cnt;
  const int n0 = blockIdx.x * 64;
  if (row_cnt <= 0 || n0 >= L.I) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  if (tid < 64) s_row[tid] = (tid < row_cnt) ? __ldg(pair_row_d + tile.off + tid) : -1;
  __syncthreads();

  int wm0, wn0, n_wtiles;
  if (row_cnt <= 16) {
    wm0 = 0; wn0 = warp * 8; n_wtiles = 1;
  } else if (row_cnt <= 32) {
    wm0 = (warp >> 2) * 16; wn0 = (warp & 3) * 16; n_wtiles = 2;
  } else {
    wm0 = (warp >> 1) * 16; wn0 = (warp & 1) * 32; n_wtiles = 4;
  }

  float acc_g[4][4] = {};
  float acc_u[4][4] = {};

  const int K = L.H;
  const int sb = L.sb_h;
  const int row_bytes = K >> 1;

  const int is_up  = tid >> 7;
  const int w_nr   = (tid & 127) >> 1;
  const int half_k = tid & 1;
  const bool w_ok  = (n0 + w_nr < L.I);
  const uint8_t* w_base = tile.rec + (is_up ? L.off_uw : L.off_gw) +
                          static_cast<size_t>(n0 + w_nr) * row_bytes + (half_k * 32);
  const bf16* s_base = reinterpret_cast<const bf16*>(tile.rec + (is_up ? L.off_us : L.off_gs)) +
                       static_cast<size_t>(n0 + w_nr) * sb;
  uint8_t (*Bw_dst)[128] = is_up ? Bu_s : Bg_s;
  float* Bs_dst = is_up ? Bus_s : Bgs_s;

  const int a_r0  = tid >> 3;
  const int a_c16 = tid & 7;

  for (int kb = 0; kb < sb; ++kb) {
    const int k0 = kb << 7;
    if (row_cnt <= 16) {
      if (a_r0 < 16) {
        const int sr = s_row[a_r0];
        quant_row_chunk16_bf16_to_smem(
            (sr >= 0) ? (x_d + static_cast<size_t>(sr) * K + k0) : x_d,
            (sr >= 0), a_c16, A_s[a_r0], &As_s[a_r0], a_r0);
      }
    } else {
      const int sr0 = s_row[a_r0];
      quant_row_chunk16_bf16_to_smem(
          (sr0 >= 0) ? (x_d + static_cast<size_t>(sr0) * K + k0) : x_d,
          (sr0 >= 0), a_c16, A_s[a_r0], &As_s[a_r0], a_r0);
      if (row_cnt > 32) {
        const int a_r1 = a_r0 + 32;
        const int sr1 = s_row[a_r1];
        quant_row_chunk16_bf16_to_smem(
            (sr1 >= 0) ? (x_d + static_cast<size_t>(sr1) * K + k0) : x_d,
            (sr1 >= 0), a_c16, A_s[a_r1], &As_s[a_r1], a_r1);
      }
    }

    uint4 q0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    uint4 q1 = q0;
    if (w_ok) {
      const uint8_t* wp = w_base + (kb * 64);
      q0 = ld_stream(wp);
      q1 = ld_stream(wp + 16);
      if (half_k == 0) Bs_dst[w_nr] = bf2f(__ldg(s_base + kb));
    } else if (half_k == 0) {
      Bs_dst[w_nr] = 0.f;
    }

    const int c_base = half_k * 4;
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 0) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q0.x, q0.y);
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 1) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q0.z, q0.w);
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 2) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q1.x, q1.y);
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 3) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q1.z, q1.w);
    __syncthreads();

    if (wm0 < row_cnt) {
      float sub_g[4][4] = {};
      float sub_u[4][4] = {};
      const int r0 = wm0 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int swz0 = ((ks * 2 + 0) ^ g) << 4;
        const int swz1 = ((ks * 2 + 1) ^ g) << 4;
        const uint32_t af[4] = {
            *reinterpret_cast<const uint32_t*>(&A_s[r0][swz0 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz0 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0][swz1 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz1 + t * 4]),
        };
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          if (ni >= n_wtiles) break;
          const int nr = wn0 + ni * 8 + g;
          const uint32_t bg[2] = {
              *reinterpret_cast<const uint32_t*>(&Bg_s[nr][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&Bg_s[nr][swz1 + t * 4]),
          };
          const uint32_t bu[2] = {
              *reinterpret_cast<const uint32_t*>(&Bu_s[nr][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&Bu_s[nr][swz1 + t * 4]),
          };
          mma_moe_fp8_m16n8k32(sub_g[ni], af, bg);
          mma_moe_fp8_m16n8k32(sub_u[ni], af, bu);
        }
      }

      const float sx0 = As_s[r0];
      const float sx1 = As_s[r0 + 8];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_wtiles) break;
        const int nc = wn0 + ni * 8 + t * 2;
        const float sg0 = Bgs_s[nc + 0], sg1 = Bgs_s[nc + 1];
        const float su0 = Bus_s[nc + 0], su1 = Bus_s[nc + 1];
        acc_g[ni][0] = fmaf(sub_g[ni][0], sx0 * sg0, acc_g[ni][0]);
        acc_g[ni][1] = fmaf(sub_g[ni][1], sx0 * sg1, acc_g[ni][1]);
        acc_g[ni][2] = fmaf(sub_g[ni][2], sx1 * sg0, acc_g[ni][2]);
        acc_g[ni][3] = fmaf(sub_g[ni][3], sx1 * sg1, acc_g[ni][3]);
        acc_u[ni][0] = fmaf(sub_u[ni][0], sx0 * su0, acc_u[ni][0]);
        acc_u[ni][1] = fmaf(sub_u[ni][1], sx0 * su1, acc_u[ni][1]);
        acc_u[ni][2] = fmaf(sub_u[ni][2], sx1 * su0, acc_u[ni][2]);
        acc_u[ni][3] = fmaf(sub_u[ni][3], sx1 * su1, acc_u[ni][3]);
      }
    }
    __syncthreads();
  }

  if (wm0 < row_cnt) {
    const int m_top = wm0 + g;
    const int m_bot = m_top + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      if (ni >= n_wtiles) break;
      const int gn = n0 + wn0 + ni * 8 + t * 2;
      if (gn >= L.I) continue;
      const bool pair_ok = (gn + 1 < L.I);
      if (m_top < row_cnt) {
        const float o0 = clamped_swiglu(bf2f(f2bf(acc_g[ni][0])), bf2f(f2bf(acc_u[ni][0])), swiglu_limit);
        bf16* dst = mid_buf_d + static_cast<size_t>(tile.off + m_top) * L.I + gn;
        if (pair_ok) {
          const float o1 = clamped_swiglu(bf2f(f2bf(acc_g[ni][1])), bf2f(f2bf(acc_u[ni][1])), swiglu_limit);
          *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(o0, o1);
        } else {
          *dst = f2bf(o0);
        }
      }
      if (m_bot < row_cnt) {
        const float o0 = clamped_swiglu(bf2f(f2bf(acc_g[ni][2])), bf2f(f2bf(acc_u[ni][2])), swiglu_limit);
        bf16* dst = mid_buf_d + static_cast<size_t>(tile.off + m_bot) * L.I + gn;
        if (pair_ok) {
          const float o1 = clamped_swiglu(bf2f(f2bf(acc_g[ni][3])), bf2f(f2bf(acc_u[ni][3])), swiglu_limit);
          *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(o0, o1);
        } else {
          *dst = f2bf(o0);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256, 2)
sm120_moe_int4_tc_down_k(const Hy4Int4Tile* __restrict__ tiles, Hy4ExpertLayout L,
                         const int32_t* __restrict__ pair_row_d, const float* __restrict__ pair_w_d,
                         const bf16* __restrict__ mid_buf_d, float* __restrict__ out_f32_d,
                         const int32_t* __restrict__ n_tiles_d = nullptr) {
  if (n_tiles_d != nullptr && static_cast<int>(blockIdx.y) >= __ldg(n_tiles_d)) return;
  __shared__ alignas(16) uint8_t A_s[64][128];
  __shared__ alignas(16) uint8_t Bd_s[128][128];
  __shared__ float As_s[64];
  __shared__ float Bds_s[128];
  __shared__ int32_t s_row[64];
  __shared__ float s_w[64];

  const Hy4Int4Tile tile = tiles[blockIdx.y];
  const int row_cnt = tile.cnt;
  const int n0 = blockIdx.x * 128;
  if (row_cnt <= 0 || n0 >= L.H) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  if (tid < 64) {
    if (tid < row_cnt) {
      s_row[tid] = __ldg(pair_row_d + tile.off + tid);
      s_w[tid]   = __ldg(pair_w_d + tile.off + tid);
    } else {
      s_row[tid] = -1;
      s_w[tid]   = 0.f;
    }
  }
  __syncthreads();

  int wm0, wn0, n_wtiles;
  if (row_cnt <= 16) {
    wm0 = 0; wn0 = warp * 16; n_wtiles = 2;
  } else if (row_cnt <= 32) {
    wm0 = (warp >> 2) * 16; wn0 = (warp & 3) * 32; n_wtiles = 4;
  } else {
    wm0 = (warp >> 1) * 16; wn0 = (warp & 1) * 64; n_wtiles = 8;
  }

  float acc_d[8][4] = {};

  const int K = L.I;
  const int sb = L.sb_i;
  const int row_bytes = K >> 1;

  const int w_nr   = tid >> 1;
  const int half_k = tid & 1;
  const bool w_ok  = (n0 + w_nr < L.H);
  const uint8_t* w_base = tile.rec + L.off_dw + static_cast<size_t>(n0 + w_nr) * row_bytes + (half_k * 32);
  const bf16* s_base = reinterpret_cast<const bf16*>(tile.rec + L.off_ds) + static_cast<size_t>(n0 + w_nr) * sb;

  const int a_r0  = tid >> 3;
  const int a_c16 = tid & 7;

  for (int kb = 0; kb < sb; ++kb) {
    const int k0 = kb << 7;
    if (row_cnt <= 16) {
      if (a_r0 < 16) {
        const bool ok = (a_r0 < row_cnt);
        quant_row_chunk16_bf16_to_smem(
            ok ? (mid_buf_d + static_cast<size_t>(tile.off + a_r0) * K + k0) : mid_buf_d,
            ok, a_c16, A_s[a_r0], &As_s[a_r0], a_r0);
      }
    } else {
      const bool ok0 = (a_r0 < row_cnt);
      quant_row_chunk16_bf16_to_smem(
          ok0 ? (mid_buf_d + static_cast<size_t>(tile.off + a_r0) * K + k0) : mid_buf_d,
          ok0, a_c16, A_s[a_r0], &As_s[a_r0], a_r0);
      if (row_cnt > 32) {
        const int a_r1 = a_r0 + 32;
        const bool ok1 = (a_r1 < row_cnt);
        quant_row_chunk16_bf16_to_smem(
            ok1 ? (mid_buf_d + static_cast<size_t>(tile.off + a_r1) * K + k0) : mid_buf_d,
            ok1, a_c16, A_s[a_r1], &As_s[a_r1], a_r1);
      }
    }

    uint4 q0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    uint4 q1 = q0;
    if (w_ok) {
      const uint8_t* wp = w_base + (kb * 64);
      q0 = ld_stream(wp);
      q1 = ld_stream(wp + 16);
      if (half_k == 0) Bds_s[w_nr] = bf2f(__ldg(s_base + kb));
    } else if (half_k == 0) {
      Bds_s[w_nr] = 0.f;
    }

    const int c_base = half_k * 4;
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 0) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q0.x, q0.y);
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 1) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q0.z, q0.w);
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 2) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q1.x, q1.y);
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 3) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(q1.z, q1.w);
    __syncthreads();

    if (wm0 < row_cnt) {
      float sub_d[8][4] = {};
      const int r0 = wm0 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int swz0 = ((ks * 2 + 0) ^ g) << 4;
        const int swz1 = ((ks * 2 + 1) ^ g) << 4;
        const uint32_t af[4] = {
            *reinterpret_cast<const uint32_t*>(&A_s[r0][swz0 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz0 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0][swz1 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz1 + t * 4]),
        };
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          if (ni >= n_wtiles) break;
          const int nr = wn0 + ni * 8 + g;
          const uint32_t bd[2] = {
              *reinterpret_cast<const uint32_t*>(&Bd_s[nr][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&Bd_s[nr][swz1 + t * 4]),
          };
          mma_moe_fp8_m16n8k32(sub_d[ni], af, bd);
        }
      }

      const float sx0 = As_s[r0];
      const float sx1 = As_s[r0 + 8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        if (ni >= n_wtiles) break;
        const int nc = wn0 + ni * 8 + t * 2;
        const float sd0 = Bds_s[nc + 0], sd1 = Bds_s[nc + 1];
        acc_d[ni][0] = fmaf(sub_d[ni][0], sx0 * sd0, acc_d[ni][0]);
        acc_d[ni][1] = fmaf(sub_d[ni][1], sx0 * sd1, acc_d[ni][1]);
        acc_d[ni][2] = fmaf(sub_d[ni][2], sx1 * sd0, acc_d[ni][2]);
        acc_d[ni][3] = fmaf(sub_d[ni][3], sx1 * sd1, acc_d[ni][3]);
      }
    }
    __syncthreads();
  }

  if (wm0 < row_cnt) {
    const int m_top = wm0 + g;
    const int m_bot = m_top + 8;
    const int dst_top = (m_top < row_cnt) ? s_row[m_top] : -1;
    const int dst_bot = (m_bot < row_cnt) ? s_row[m_bot] : -1;
    const float wt_top = (m_top < row_cnt) ? s_w[m_top] : 0.f;
    const float wt_bot = (m_bot < row_cnt) ? s_w[m_bot] : 0.f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      if (ni >= n_wtiles) break;
      const int gn = n0 + wn0 + ni * 8 + t * 2;
      if (gn >= L.H) continue;
      if (dst_top >= 0) {
        atomicAdd(out_f32_d + static_cast<size_t>(dst_top) * L.H + gn, bf2f(f2bf(acc_d[ni][0])) * wt_top);
        if (gn + 1 < L.H) atomicAdd(out_f32_d + static_cast<size_t>(dst_top) * L.H + gn + 1, bf2f(f2bf(acc_d[ni][1])) * wt_top);
      }
      if (dst_bot >= 0) {
        atomicAdd(out_f32_d + static_cast<size_t>(dst_bot) * L.H + gn, bf2f(f2bf(acc_d[ni][2])) * wt_bot);
        if (gn + 1 < L.H) atomicAdd(out_f32_d + static_cast<size_t>(dst_bot) * L.H + gn + 1, bf2f(f2bf(acc_d[ni][3])) * wt_bot);
      }
    }
  }
}

// Pre-quantize MoE latent input x_d [T, K] ONCE per layer into FP8 E4M3 group-128 (eliminates 24x redundant quantize in GU).
__global__ void __launch_bounds__(256)
moe_quant_x_g128_k(const bf16* __restrict__ X, uint8_t* __restrict__ X_q, float* __restrict__ X_s,
                   int T, int K, int sb_k) {
  const int warp_global = (blockIdx.x * 8) + (threadIdx.x >> 5);
  const int total_groups = T * sb_k;
  if (warp_global >= total_groups) return;
  const int lane = threadIdx.x & 31;
  const int m = warp_global / sb_k;
  const int kb = warp_global - m * sb_k;
  const size_t base = static_cast<size_t>(m) * K + (kb << 7) + (lane << 2);

  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(X + base));
  const float x0 = __uint_as_float(raw.x << 16);
  const float x1 = __uint_as_float(raw.x & 0xFFFF0000u);
  const float x2 = __uint_as_float(raw.y << 16);
  const float x3 = __uint_as_float(raw.y & 0xFFFF0000u);

  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  const float scale = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  const float inv   = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
  *reinterpret_cast<uint32_t*>(X_q + base) = moe_f32x4_to_e4m3x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
  if (lane == 0) X_s[warp_global] = scale;
}

// SM120 INT4 MoE Gate+Up+ClampedSwiGLU reading pre-quantized FP8 x_q_d and writing coalesced FP8 E4M3 mid_q_d (per-64 scale).
__global__ void __launch_bounds__(256, 2)
sm120_moe_int4_tc_gu_fp8mid_k(const Hy4Int4Tile* __restrict__ tiles, Hy4ExpertLayout L,
                              const int32_t* __restrict__ pair_row_d,
                              const uint8_t* __restrict__ x_q_d, const float* __restrict__ x_s_d,
                              float swiglu_limit,
                              uint8_t* __restrict__ mid_q_d, float* __restrict__ mid_s_d,
                              const int32_t* __restrict__ n_tiles_d) {
  if (n_tiles_d != nullptr && static_cast<int>(blockIdx.y) >= __ldg(n_tiles_d)) return;
  __shared__ alignas(16) uint8_t A_s[64][128];
  __shared__ union {
    struct {
      alignas(16) uint8_t Bg[64][128];
      alignas(16) uint8_t Bu[64][128];
    } w;
    alignas(16) float ep[64][64];
  } smem_b;
  __shared__ float As_s[64];
  __shared__ float Bgs_s[64];
  __shared__ float Bus_s[64];
  __shared__ int32_t s_row[64];

  const Hy4Int4Tile tile = tiles[blockIdx.y];
  const int row_cnt = tile.cnt;
  const int n0 = blockIdx.x * 64;
  if (row_cnt <= 0 || n0 >= L.I) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  if (tid < 64) s_row[tid] = (tid < row_cnt) ? __ldg(pair_row_d + tile.off + tid) : -1;
  __syncthreads();

  int wm0, wn0, n_wtiles;
  if (row_cnt <= 16) {
    wm0 = 0; wn0 = warp * 8; n_wtiles = 1;
  } else if (row_cnt <= 32) {
    wm0 = (warp >> 2) * 16; wn0 = (warp & 3) * 16; n_wtiles = 2;
  } else {
    wm0 = (warp >> 1) * 16; wn0 = (warp & 1) * 32; n_wtiles = 4;
  }

  float acc_g[4][4] = {};
  float acc_u[4][4] = {};

  const int K = L.H;
  const int sb = L.sb_h;
  const int row_bytes = K >> 1;

  const int is_up  = tid >> 7;
  const int w_nr   = (tid & 127) >> 1;
  const int half_k = tid & 1;
  const bool w_ok  = (n0 + w_nr < L.I);
  const uint8_t* w_base = tile.rec + (is_up ? L.off_uw : L.off_gw) +
                          static_cast<size_t>(n0 + w_nr) * row_bytes + (half_k * 32);
  const bf16* s_base = reinterpret_cast<const bf16*>(tile.rec + (is_up ? L.off_us : L.off_gs)) +
                       static_cast<size_t>(n0 + w_nr) * sb;
  uint8_t (*Bw_dst)[128] = is_up ? smem_b.w.Bu : smem_b.w.Bg;
  float* Bs_dst = is_up ? Bus_s : Bgs_s;

  const int a_r0  = tid >> 3;
  const int a_c16 = tid & 7;
  const int c_base = half_k * 4;

  // 2-stage register-prefetched software pipeline: overlap HBM weight/activation loads of `kb + 1`
  // with FP8 Tensor Core MMAs of `kb` using zero extra shared memory (preserving 2 CTAs/SM).
  uint4 pf_a0 = make_uint4(0u, 0u, 0u, 0u), pf_a1 = make_uint4(0u, 0u, 0u, 0u);
  float pf_as0 = 0.f, pf_as1 = 0.f;
  uint4 pf_q0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
  uint4 pf_q1 = pf_q0;
  float pf_bs = 0.f;

  auto fetch_stage_regs = [&](int kb_idx) {
    const int k0 = kb_idx << 7;
    if (row_cnt > 16 || a_r0 < 16) {
      const int sr0 = s_row[a_r0];
      pf_a0 = (sr0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_q_d + static_cast<size_t>(sr0) * K + k0 + (a_c16 << 4)))
                         : make_uint4(0u, 0u, 0u, 0u);
      if (a_c16 == 0) pf_as0 = (sr0 >= 0) ? __ldg(x_s_d + static_cast<size_t>(sr0) * sb + kb_idx) : 0.f;
    }
    if (row_cnt > 32) {
      const int sr1 = s_row[a_r0 + 32];
      pf_a1 = (sr1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_q_d + static_cast<size_t>(sr1) * K + k0 + (a_c16 << 4)))
                         : make_uint4(0u, 0u, 0u, 0u);
      if (a_c16 == 0) pf_as1 = (sr1 >= 0) ? __ldg(x_s_d + static_cast<size_t>(sr1) * sb + kb_idx) : 0.f;
    }
    if (w_ok) {
      const uint8_t* wp = w_base + (kb_idx * 64);
      pf_q0 = ld_stream(wp);
      pf_q1 = ld_stream(wp + 16);
      if (half_k == 0) pf_bs = bf2f(__ldg(s_base + kb_idx));
    } else {
      pf_q0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
      pf_q1 = pf_q0;
      if (half_k == 0) pf_bs = 0.f;
    }
  };

  auto commit_stage_smem = [&]() {
    if (row_cnt > 16 || a_r0 < 16) {
      *reinterpret_cast<uint4*>(&A_s[a_r0][(a_c16 ^ (a_r0 & 7)) << 4]) = pf_a0;
      if (a_c16 == 0) As_s[a_r0] = pf_as0;
    }
    if (row_cnt > 32) {
      const int r1 = a_r0 + 32;
      *reinterpret_cast<uint4*>(&A_s[r1][(a_c16 ^ (r1 & 7)) << 4]) = pf_a1;
      if (a_c16 == 0) As_s[r1] = pf_as1;
    }
    if (half_k == 0) Bs_dst[w_nr] = pf_bs;
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 0) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q0.x, pf_q0.y);
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 1) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q0.z, pf_q0.w);
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 2) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q1.x, pf_q1.y);
    *reinterpret_cast<uint4*>(&Bw_dst[w_nr][((c_base + 3) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q1.z, pf_q1.w);
  };

  if (sb > 0) {
    fetch_stage_regs(0);
    commit_stage_smem();
    __syncthreads();
  }

  for (int kb = 0; kb < sb; ++kb) {
    if (kb + 1 < sb) fetch_stage_regs(kb + 1);

    if (wm0 < row_cnt) {
      float sub_g[4][4] = {};
      float sub_u[4][4] = {};
      const int r0 = wm0 + g;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int swz0 = ((ks * 2 + 0) ^ g) << 4;
        const int swz1 = ((ks * 2 + 1) ^ g) << 4;
        const uint32_t af[4] = {
            *reinterpret_cast<const uint32_t*>(&A_s[r0][swz0 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz0 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0][swz1 + t * 4]),
            *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz1 + t * 4]),
        };
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          if (ni >= n_wtiles) break;
          const int nr = wn0 + ni * 8 + g;
          const uint32_t bg[2] = {
              *reinterpret_cast<const uint32_t*>(&smem_b.w.Bg[nr][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&smem_b.w.Bg[nr][swz1 + t * 4]),
          };
          const uint32_t bu[2] = {
              *reinterpret_cast<const uint32_t*>(&smem_b.w.Bu[nr][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&smem_b.w.Bu[nr][swz1 + t * 4]),
          };
          mma_moe_fp8_m16n8k32(sub_g[ni], af, bg);
          mma_moe_fp8_m16n8k32(sub_u[ni], af, bu);
        }
      }

      const float sx0 = As_s[r0];
      const float sx1 = As_s[r0 + 8];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        if (ni >= n_wtiles) break;
        const int nc = wn0 + ni * 8 + t * 2;
        const float sg0 = Bgs_s[nc + 0], sg1 = Bgs_s[nc + 1];
        const float su0 = Bus_s[nc + 0], su1 = Bus_s[nc + 1];
        acc_g[ni][0] = fmaf(sub_g[ni][0], sx0 * sg0, acc_g[ni][0]);
        acc_g[ni][1] = fmaf(sub_g[ni][1], sx0 * sg1, acc_g[ni][1]);
        acc_g[ni][2] = fmaf(sub_g[ni][2], sx1 * sg0, acc_g[ni][2]);
        acc_g[ni][3] = fmaf(sub_g[ni][3], sx1 * sg1, acc_g[ni][3]);
        acc_u[ni][0] = fmaf(sub_u[ni][0], sx0 * su0, acc_u[ni][0]);
        acc_u[ni][1] = fmaf(sub_u[ni][1], sx0 * su1, acc_u[ni][1]);
        acc_u[ni][2] = fmaf(sub_u[ni][2], sx1 * su0, acc_u[ni][2]);
        acc_u[ni][3] = fmaf(sub_u[ni][3], sx1 * su1, acc_u[ni][3]);
      }
    }
    __syncthreads();
    if (kb + 1 < sb) {
      commit_stage_smem();
      __syncthreads();
    }
  }

  // Stage clamped SwiGLU outputs into smem_b.ep[64][64], then quantize each 64-col row to coalesced FP8 E4M3.
  if (wm0 < row_cnt) {
    const int m_top = wm0 + g;
    const int m_bot = m_top + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      if (ni >= n_wtiles) break;
      const int ln = wn0 + ni * 8 + t * 2;
      if (m_top < row_cnt) {
        smem_b.ep[m_top][ln + 0] = clamped_swiglu(bf2f(f2bf(acc_g[ni][0])), bf2f(f2bf(acc_u[ni][0])), swiglu_limit);
        smem_b.ep[m_top][ln + 1] = clamped_swiglu(bf2f(f2bf(acc_g[ni][1])), bf2f(f2bf(acc_u[ni][1])), swiglu_limit);
      }
      if (m_bot < row_cnt) {
        smem_b.ep[m_bot][ln + 0] = clamped_swiglu(bf2f(f2bf(acc_g[ni][2])), bf2f(f2bf(acc_u[ni][2])), swiglu_limit);
        smem_b.ep[m_bot][ln + 1] = clamped_swiglu(bf2f(f2bf(acc_g[ni][3])), bf2f(f2bf(acc_u[ni][3])), swiglu_limit);
      }
    }
  }
  __syncthreads();

  // 256 threads = 64 rows x 4 threads/row (16 contiguous cols per thread).
  const int r = tid >> 2;
  const int q = tid & 3;
  float v[16];
  float amax = 0.f;
  if (r < row_cnt) {
    const float* src = &smem_b.ep[r][q << 4];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = src[i];
      amax = fmaxf(amax, fabsf(v[i]));
    }
  }
  // Unconditional quad-shuffle across lanes 4k..4k+3 (same row r).
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (r < row_cnt) {
    const float scale = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv   = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
    uint4 out16;
    out16.x = moe_f32x4_to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    out16.y = moe_f32x4_to_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    out16.z = moe_f32x4_to_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv);
    out16.w = moe_f32x4_to_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    *reinterpret_cast<uint4*>(mid_q_d + static_cast<size_t>(tile.off + r) * L.I + n0 + (q << 4)) = out16;
    if (q == 0) {
      mid_s_d[static_cast<size_t>(tile.off + r) * (L.I >> 6) + (n0 >> 6)] = scale;
    }
  }
}

// SM120 INT4 MoE Down+Scatter reading pre-quantized FP8 E4M3 mid_q_d (per-64 scale) directly into SMEM.
__global__ void __launch_bounds__(256, 2)
sm120_moe_int4_tc_down_fp8mid_k(const Hy4Int4Tile* __restrict__ tiles, Hy4ExpertLayout L,
                                const int32_t* __restrict__ pair_row_d, const float* __restrict__ pair_w_d,
                                const uint8_t* __restrict__ mid_q_d, const float* __restrict__ mid_s_d,
                                float* __restrict__ out_f32_d,
                                const int32_t* __restrict__ n_tiles_d) {
  if (n_tiles_d != nullptr && static_cast<int>(blockIdx.y) >= __ldg(n_tiles_d)) return;
  __shared__ alignas(16) uint8_t A_s[64][128];
  __shared__ alignas(16) uint8_t Bd_s[128][128];
  __shared__ float As_lo[64];
  __shared__ float As_hi[64];
  __shared__ float Bds_s[128];
  __shared__ int32_t s_row[64];
  __shared__ float s_w[64];

  const Hy4Int4Tile tile = tiles[blockIdx.y];
  const int row_cnt = tile.cnt;
  const int n0 = blockIdx.x * 128;
  if (row_cnt <= 0 || n0 >= L.H) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g    = lane >> 2;
  const int t    = lane & 3;

  if (tid < 64) {
    if (tid < row_cnt) {
      s_row[tid] = __ldg(pair_row_d + tile.off + tid);
      s_w[tid]   = __ldg(pair_w_d + tile.off + tid);
    } else {
      s_row[tid] = -1;
      s_w[tid]   = 0.f;
    }
  }
  __syncthreads();

  int wm0, wn0, n_wtiles;
  if (row_cnt <= 16) {
    wm0 = 0; wn0 = warp * 16; n_wtiles = 2;
  } else if (row_cnt <= 32) {
    wm0 = (warp >> 2) * 16; wn0 = (warp & 3) * 32; n_wtiles = 4;
  } else {
    wm0 = (warp >> 1) * 16; wn0 = (warp & 1) * 64; n_wtiles = 8;
  }

  float acc_d[8][4] = {};

  const int K = L.I;
  const int sb = L.sb_i;
  const int sb64 = sb << 1;
  const int row_bytes = K >> 1;

  const int w_nr   = tid >> 1;
  const int half_k = tid & 1;
  const bool w_ok  = (n0 + w_nr < L.H);
  const uint8_t* w_base = tile.rec + L.off_dw + static_cast<size_t>(n0 + w_nr) * row_bytes + (half_k * 32);
  const bf16* s_base = reinterpret_cast<const bf16*>(tile.rec + L.off_ds) + static_cast<size_t>(n0 + w_nr) * sb;

  const int a_r0  = tid >> 3;
  const int a_c16 = tid & 7;
  const int c_base = half_k * 4;

  // Weight-only register prefetch keeps register usage well under 128 regs/thread (0 local-memory spills at 2 CTAs/SM),
  // while mid_q_d activations are already hot in the 96 MiB L2 cache from gu_fp8mid_k.
  uint4 pf_q0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
  uint4 pf_q1 = pf_q0;
  float pf_bs = 0.f;

  auto fetch_down_w_regs = [&](int kb_idx) {
    if (w_ok) {
      const uint8_t* wp = w_base + (kb_idx * 64);
      pf_q0 = ld_stream(wp);
      pf_q1 = ld_stream(wp + 16);
      if (half_k == 0) pf_bs = bf2f(__ldg(s_base + kb_idx));
    } else {
      pf_q0 = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
      pf_q1 = pf_q0;
      if (half_k == 0) pf_bs = 0.f;
    }
  };

  auto load_down_smem = [&](int kb_idx) {
    const int k0 = kb_idx << 7;
    if (row_cnt > 16 || a_r0 < 16) {
      const bool ok0 = (a_r0 < row_cnt);
      const uint4 v = ok0 ? __ldg(reinterpret_cast<const uint4*>(mid_q_d + static_cast<size_t>(tile.off + a_r0) * K + k0 + (a_c16 << 4)))
                          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&A_s[a_r0][(a_c16 ^ (a_r0 & 7)) << 4]) = v;
      if (a_c16 == 0) {
        if (ok0) {
          const size_t sidx = static_cast<size_t>(tile.off + a_r0) * sb64 + (kb_idx << 1);
          As_lo[a_r0] = __ldg(mid_s_d + sidx);
          As_hi[a_r0] = __ldg(mid_s_d + sidx + 1);
        } else {
          As_lo[a_r0] = 0.f; As_hi[a_r0] = 0.f;
        }
      }
    }
    if (row_cnt > 32) {
      const int r1 = a_r0 + 32;
      const bool ok1 = (r1 < row_cnt);
      const uint4 v = ok1 ? __ldg(reinterpret_cast<const uint4*>(mid_q_d + static_cast<size_t>(tile.off + r1) * K + k0 + (a_c16 << 4)))
                          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&A_s[r1][(a_c16 ^ (r1 & 7)) << 4]) = v;
      if (a_c16 == 0) {
        if (ok1) {
          const size_t sidx = static_cast<size_t>(tile.off + r1) * sb64 + (kb_idx << 1);
          As_lo[r1] = __ldg(mid_s_d + sidx);
          As_hi[r1] = __ldg(mid_s_d + sidx + 1);
        } else {
          As_lo[r1] = 0.f; As_hi[r1] = 0.f;
        }
      }
    }
    if (half_k == 0) Bds_s[w_nr] = pf_bs;
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 0) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q0.x, pf_q0.y);
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 1) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q0.z, pf_q0.w);
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 2) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q1.x, pf_q1.y);
    *reinterpret_cast<uint4*>(&Bd_s[w_nr][((c_base + 3) ^ (w_nr & 7)) << 4]) = unpack_int4x16_to_e4m3x16(pf_q1.z, pf_q1.w);
  };

  if (sb > 0) {
    fetch_down_w_regs(0);
    load_down_smem(0);
    __syncthreads();
  }

  for (int kb = 0; kb < sb; ++kb) {
    if (kb + 1 < sb) fetch_down_w_regs(kb + 1);
    if (wm0 < row_cnt) {
      const int r0 = wm0 + g;
      // First 64 K-elements (ks = 0, 1) with scale As_lo
      {
        float sub_d[8][4] = {};
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int swz0 = ((ks * 2 + 0) ^ g) << 4;
          const int swz1 = ((ks * 2 + 1) ^ g) << 4;
          const uint32_t af[4] = {
              *reinterpret_cast<const uint32_t*>(&A_s[r0][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&A_s[r0][swz1 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz1 + t * 4]),
          };
#pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            if (ni >= n_wtiles) break;
            const int nr = wn0 + ni * 8 + g;
            const uint32_t bd[2] = {
                *reinterpret_cast<const uint32_t*>(&Bd_s[nr][swz0 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&Bd_s[nr][swz1 + t * 4]),
            };
            mma_moe_fp8_m16n8k32(sub_d[ni], af, bd);
          }
        }
        const float sx0 = As_lo[r0];
        const float sx1 = As_lo[r0 + 8];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          if (ni >= n_wtiles) break;
          const int nc = wn0 + ni * 8 + t * 2;
          const float sd0 = Bds_s[nc + 0], sd1 = Bds_s[nc + 1];
          acc_d[ni][0] = fmaf(sub_d[ni][0], sx0 * sd0, acc_d[ni][0]);
          acc_d[ni][1] = fmaf(sub_d[ni][1], sx0 * sd1, acc_d[ni][1]);
          acc_d[ni][2] = fmaf(sub_d[ni][2], sx1 * sd0, acc_d[ni][2]);
          acc_d[ni][3] = fmaf(sub_d[ni][3], sx1 * sd1, acc_d[ni][3]);
        }
      }
      // Second 64 K-elements (ks = 2, 3) with scale As_hi
      {
        float sub_d[8][4] = {};
#pragma unroll
        for (int ks = 2; ks < 4; ++ks) {
          const int swz0 = ((ks * 2 + 0) ^ g) << 4;
          const int swz1 = ((ks * 2 + 1) ^ g) << 4;
          const uint32_t af[4] = {
              *reinterpret_cast<const uint32_t*>(&A_s[r0][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz0 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&A_s[r0][swz1 + t * 4]),
              *reinterpret_cast<const uint32_t*>(&A_s[r0 + 8][swz1 + t * 4]),
          };
#pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            if (ni >= n_wtiles) break;
            const int nr = wn0 + ni * 8 + g;
            const uint32_t bd[2] = {
                *reinterpret_cast<const uint32_t*>(&Bd_s[nr][swz0 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&Bd_s[nr][swz1 + t * 4]),
            };
            mma_moe_fp8_m16n8k32(sub_d[ni], af, bd);
          }
        }
        const float sx0 = As_hi[r0];
        const float sx1 = As_hi[r0 + 8];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          if (ni >= n_wtiles) break;
          const int nc = wn0 + ni * 8 + t * 2;
          const float sd0 = Bds_s[nc + 0], sd1 = Bds_s[nc + 1];
          acc_d[ni][0] = fmaf(sub_d[ni][0], sx0 * sd0, acc_d[ni][0]);
          acc_d[ni][1] = fmaf(sub_d[ni][1], sx0 * sd1, acc_d[ni][1]);
          acc_d[ni][2] = fmaf(sub_d[ni][2], sx1 * sd0, acc_d[ni][2]);
          acc_d[ni][3] = fmaf(sub_d[ni][3], sx1 * sd1, acc_d[ni][3]);
        }
      }
    }
    __syncthreads();
    if (kb + 1 < sb) {
      load_down_smem(kb + 1);
      __syncthreads();
    }
  }

  if (wm0 < row_cnt) {
    const int m_top = wm0 + g;
    const int m_bot = m_top + 8;
    const int dst_top = (m_top < row_cnt) ? s_row[m_top] : -1;
    const int dst_bot = (m_bot < row_cnt) ? s_row[m_bot] : -1;
    const float wt_top = (m_top < row_cnt) ? s_w[m_top] : 0.f;
    const float wt_bot = (m_bot < row_cnt) ? s_w[m_bot] : 0.f;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      if (ni >= n_wtiles) break;
      const int gn = n0 + wn0 + ni * 8 + t * 2;
      if (gn >= L.H) continue;
      if (dst_top >= 0) {
        atomicAdd(out_f32_d + static_cast<size_t>(dst_top) * L.H + gn, bf2f(f2bf(acc_d[ni][0])) * wt_top);
        if (gn + 1 < L.H) atomicAdd(out_f32_d + static_cast<size_t>(dst_top) * L.H + gn + 1, bf2f(f2bf(acc_d[ni][1])) * wt_top);
      }
      if (dst_bot >= 0) {
        atomicAdd(out_f32_d + static_cast<size_t>(dst_bot) * L.H + gn, bf2f(f2bf(acc_d[ni][2])) * wt_bot);
        if (gn + 1 < L.H) atomicAdd(out_f32_d + static_cast<size_t>(dst_bot) * L.H + gn + 1, bf2f(f2bf(acc_d[ni][3])) * wt_bot);
      }
    }
  }
}

__device__ __forceinline__ void store_u4b8_x8_bf16(uint32_t word, float sc, bf16* dst) {
  float f[8];
  unpack_u4b8_x8(word, f);
  *reinterpret_cast<uint4*>(dst) = make_uint4(
      pack_bf16x2_u32(f[0] * sc, f[1] * sc),
      pack_bf16x2_u32(f[2] * sc, f[3] * sc),
      pack_bf16x2_u32(f[4] * sc, f[5] * sc),
      pack_bf16x2_u32(f[6] * sc, f[7] * sc));
}

__global__ void __launch_bounds__(256)
hy4_moe_int4_tc_gu_k(const Hy4Int4Tile* __restrict__ tiles, Hy4ExpertLayout L,
                     const int32_t* __restrict__ pair_row_d, const bf16* __restrict__ x_d,
                     float swiglu_limit, bf16* __restrict__ mid_buf_d,
                     const int32_t* __restrict__ n_tiles_d = nullptr) {
  if (n_tiles_d != nullptr && static_cast<int>(blockIdx.y) >= __ldg(n_tiles_d)) return;
  constexpr int BM = 64, BN = 64, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 bg_s[BN][PAD];
  __shared__ bf16 bu_s[BN][PAD];
  __shared__ int32_t s_row[BM];

  const Hy4Int4Tile tile = tiles[blockIdx.y];
  const uint8_t* rec = tile.rec;
  const int off = tile.off;
  const int cnt = tile.cnt;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x;

  if (tid < BM) s_row[tid] = (tid < cnt) ? __ldg(pair_row_d + off + tid) : -1;
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 (16 rows each -> 64 rows)
  const int wn = warp & 1;   // 0..1 (32 cols each = 4 x 8)
  const int r = lane >> 2;
  const int q = lane & 3;

  const uint8_t* gw_base = rec + L.off_gw;
  const uint8_t* uw_base = rec + L.off_uw;
  const bf16* gs_base = reinterpret_cast<const bf16*>(rec + L.off_gs);
  const bf16* us_base = reinterpret_cast<const bf16*>(rec + L.off_us);

  float ag[4][4] = {{0.f}};
  float au[4][4] = {{0.f}};

  for (int k0 = 0; k0 < L.H; k0 += BK) {
    // Load A [64, 64] BF16 directly from x_d via s_row[mr]: 256 threads x 2 uint4 (8 BF16 each)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int mr = idx >> 3;
      const int kc = (idx & 7) << 3;
      const int row = s_row[mr];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (row >= 0) {
        v = __ldg(reinterpret_cast<const uint4*>(x_d + static_cast<size_t>(row) * L.H + k0 + kc));
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    // Load & unpack Gate (tid 0..127) and Up (tid 128..255) in parallel: 1 uint4 (32 INT4) per thread!
    {
      const bool is_up = (tid >= 128);
      const int idx = tid & 127;
      const int nr = idx >> 1;
      const int half = idx & 1;
      const int kc = half * 32;
      const int gn = n0 + nr;
      bf16* dst_row = is_up ? &bu_s[nr][kc] : &bg_s[nr][kc];
      if (gn < L.I) {
        const uint8_t* wbase = is_up ? uw_base : gw_base;
        const bf16* sbase = is_up ? us_base : gs_base;
        const uint4 qv = ld_stream(wbase + static_cast<size_t>(gn) * (L.H >> 1) + ((k0 + kc) >> 1));
        const float sc = bf2f(__ldg(sbase + static_cast<size_t>(gn) * L.sb_h + (k0 >> 7)));
        store_u4b8_x8_bf16(qv.x, sc, dst_row + 0);
        store_u4b8_x8_bf16(qv.y, sc, dst_row + 8);
        store_u4b8_x8_bf16(qv.z, sc, dst_row + 16);
        store_u4b8_x8_bf16(qv.w, sc, dst_row + 24);
      } else {
        *reinterpret_cast<uint4*>(dst_row + 0) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst_row + 8) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst_row + 16) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst_row + 24) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int am = wm * 16;
    const int bn = wn * 32;
    if (am < cnt) {
#pragma unroll
      for (int k = 0; k < BK; k += 16) {
        const uint32_t a[4] = {tc::pair(&a_s[am + r][k + 2 * q]), tc::pair(&a_s[am + r + 8][k + 2 * q]),
                               tc::pair(&a_s[am + r][k + 2 * q + 8]), tc::pair(&a_s[am + r + 8][k + 2 * q + 8])};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const uint32_t bg[2] = {tc::pair(&bg_s[bn + t * 8 + r][k + 2 * q]),
                                  tc::pair(&bg_s[bn + t * 8 + r][k + 2 * q + 8])};
          tc::mma(ag[t], a, bg);
          const uint32_t bu[2] = {tc::pair(&bu_s[bn + t * 8 + r][k + 2 * q]),
                                  tc::pair(&bu_s[bn + t * 8 + r][k + 2 * q + 8])};
          tc::mma(au[t], a, bu);
        }
      }
    }
    __syncthreads();
  }

  const int am = wm * 16;
  const int bn = wn * 32;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int mr = am + r + (j >> 1) * 8;
      const int nr = n0 + bn + t * 8 + 2 * q + (j & 1);
      if (mr < cnt && nr < L.I) {
        mid_buf_d[static_cast<size_t>(off + mr) * L.I + nr] =
            f2bf(clamped_swiglu(bf2f(f2bf(ag[t][j])), bf2f(f2bf(au[t][j])), swiglu_limit));
      }
    }
  }
}

__global__ void __launch_bounds__(256)
hy4_moe_int4_tc_down_k(const Hy4Int4Tile* __restrict__ tiles, Hy4ExpertLayout L,
                       const int32_t* __restrict__ pair_row_d, const float* __restrict__ pair_w_d,
                       const bf16* __restrict__ mid_buf_d, float* __restrict__ out_f32_d,
                       const int32_t* __restrict__ n_tiles_d = nullptr) {
  if (n_tiles_d != nullptr && static_cast<int>(blockIdx.y) >= __ldg(n_tiles_d)) return;
  constexpr int BM = 64, BN = 128, BK = 64, PAD = 72;
  __shared__ bf16 a_s[BM][PAD];
  __shared__ bf16 bd_s[BN][PAD];
  __shared__ int32_t s_row[BM];
  __shared__ float s_w[BM];

  const Hy4Int4Tile tile = tiles[blockIdx.y];
  const uint8_t* rec = tile.rec;
  const int off = tile.off;
  const int cnt = tile.cnt;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x;

  if (tid < BM) {
    if (tid < cnt) {
      s_row[tid] = __ldg(pair_row_d + off + tid);
      s_w[tid] = __ldg(pair_w_d + off + tid);
    } else {
      s_row[tid] = -1;
      s_w[tid] = 0.f;
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 (16 rows each -> 64 rows)
  const int wn = warp & 1;   // 0..1 (64 cols each -> 128 cols = 8 x 8 tiles)
  const int r = lane >> 2;
  const int q = lane & 3;

  const uint8_t* dw_base = rec + L.off_dw;
  const bf16* ds_base = reinterpret_cast<const bf16*>(rec + L.off_ds);

  float acc[8][4] = {{0.f}};

  for (int k0 = 0; k0 < L.I; k0 += BK) {
    // Load A [64, 64] BF16 from mid_buf_d: 256 threads x 2 uint4 (8 BF16 each)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int mr = idx >> 3;
      const int kc = (idx & 7) << 3;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (mr < cnt) {
        v = __ldg(reinterpret_cast<const uint4*>(mid_buf_d + static_cast<size_t>(off + mr) * L.I + k0 + kc));
      }
      *reinterpret_cast<uint4*>(&a_s[mr][kc]) = v;
    }
    // Load & unpack Down [128, 64] INT4: ALL 256 threads x 1 uint4 (32 INT4) ld_stream (16-byte coalesced!)
    {
      const int nr = tid >> 1;
      const int half = tid & 1;
      const int kc = half * 32;
      const int gn = n0 + nr;
      bf16* dst = &bd_s[nr][kc];
      if (gn < L.H) {
        const uint4 qv = ld_stream(dw_base + static_cast<size_t>(gn) * (L.I >> 1) + ((k0 + kc) >> 1));
        const float sc = bf2f(__ldg(ds_base + static_cast<size_t>(gn) * L.sb_i + (k0 >> 7)));
        store_u4b8_x8_bf16(qv.x, sc, dst + 0);
        store_u4b8_x8_bf16(qv.y, sc, dst + 8);
        store_u4b8_x8_bf16(qv.z, sc, dst + 16);
        store_u4b8_x8_bf16(qv.w, sc, dst + 24);
      } else {
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 16) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 24) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    const int am = wm * 16;
    const int bn = wn * 64;
    if (am < cnt) {
#pragma unroll
      for (int k = 0; k < BK; k += 16) {
        const uint32_t a[4] = {tc::pair(&a_s[am + r][k + 2 * q]), tc::pair(&a_s[am + r + 8][k + 2 * q]),
                               tc::pair(&a_s[am + r][k + 2 * q + 8]), tc::pair(&a_s[am + r + 8][k + 2 * q + 8])};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const uint32_t b[2] = {tc::pair(&bd_s[bn + t * 8 + r][k + 2 * q]),
                                 tc::pair(&bd_s[bn + t * 8 + r][k + 2 * q + 8])};
          tc::mma(acc[t], a, b);
        }
      }
    }
    __syncthreads();
  }

  const int am = wm * 16;
  const int bn = wn * 64;
  if (am < cnt) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int mr = am + r + (j >> 1) * 8;
        const int nr = n0 + bn + t * 8 + 2 * q + (j & 1);
        if (mr < cnt && nr < L.H) {
          atomicAdd(out_f32_d + static_cast<size_t>(s_row[mr]) * L.H + nr, bf2f(f2bf(acc[t][j])) * s_w[mr]);
        }
      }
    }
  }
}

// =================================================================================================
// 5. DFly2.1 Logit-Correction Native INT4 Kernels (group_size = 128, uint4b8)
// =================================================================================================

// Fused INT4 Gate + Up + plain SiLU-Mul GEMV (K = 6144, N = 3072, M <= 8): 1 warp per output row.
template <int MM>
__global__ void __launch_bounds__(256)
hy4_int4_gu_silu_gemv_k(const uint32_t* __restrict__ Wg, const bf16* __restrict__ Sg,
                        const uint32_t* __restrict__ Wu, const bf16* __restrict__ Su,
                        int N, int K, const bf16* __restrict__ x, int M, bf16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const int k_u4 = K >> 5;  // 6144 / 32 = 192 uint4 -> 6 iterations per lane
  const int sb = K >> 7;
  const uint4* wgr = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(n) * (K / 8));
  const uint4* wur = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(n) * (K / 8));
  const bf16* sgr = Sg + static_cast<size_t>(n) * sb;
  const bf16* sur = Su + static_cast<size_t>(n) * sb;

  float ag[MM], au[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) { ag[m] = 0.f; au[m] = 0.f; }

  for (int c = lane; c < k_u4; c += 32) {
    const uint4 qg = ld_stream(wgr + c);
    const uint4 qu = ld_stream(wur + c);
    const float sg = bf2f(__ldg(sgr + (c >> 2)));
    const float su = bf2f(__ldg(sur + (c >> 2)));
    const uint32_t gw[4] = {qg.x, qg.y, qg.z, qg.w};
    const uint32_t uw[4] = {qu.x, qu.y, qu.z, qu.w};
    float dg[MM], du[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) { dg[m] = 0.f; du[m] = 0.f; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fg[8], fu[8];
      unpack_u4b8_x8(gw[j], fg);
      unpack_u4b8_x8(uw[j], fu);
      const int col = (c * 4 + j) * 8;
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + col));
        float xf[8];
        bf16x8_to_f(xr, xf);
        dg[m] += dot8(fg, xf);
        du[m] += dot8(fu, xf);
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      ag[m] = fmaf(dg[m], sg, ag[m]);
      au[m] = fmaf(du[m], su, au[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float g = warp_sum(ag[m]);
    const float u = warp_sum(au[m]);
    if (lane == 0) {
      const float sg = g / (1.0f + expf(-g));
      out[static_cast<size_t>(m) * N + n] = f2bf(sg * u);
    }
  }
}

// INT4 GEMV with optional slot_scale[slot_idx] (down_proj: N = 128, K = 3072): 1 warp per output row, 4 warps/block.
template <int MM>
__global__ void __launch_bounds__(128)
hy4_int4_gemv_scaled_k(const uint32_t* __restrict__ W, const bf16* __restrict__ S,
                       int N, int K, const bf16* __restrict__ x, int M,
                       const float* __restrict__ slot_scale_d, int slot_idx, bf16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const int k_u4 = K >> 5;  // 3072 / 32 = 96 uint4 -> 3 iterations per lane
  const int sb = K >> 7;
  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * (K / 8));
  const bf16* sr = S + static_cast<size_t>(n) * sb;
  const float sl_sc = (slot_scale_d != nullptr && slot_idx >= 0) ? __ldg(slot_scale_d + slot_idx) : 1.0f;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.f;

  for (int c = lane; c < k_u4; c += 32) {
    const uint4 q = ld_stream(wr + c);
    const float sc = bf2f(__ldg(sr + (c >> 2)));
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float d[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) d[m] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fw[8];
      unpack_u4b8_x8(words[j], fw);
      const int col = (c * 4 + j) * 8;
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + col));
        float xf[8];
        bf16x8_to_f(xr, xf);
        d[m] += dot8(fw, xf);
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      acc[m] = fmaf(d[m], sc, acc[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) out[static_cast<size_t>(m) * N + n] = f2bf(sum * sl_sc);
  }
}

// Fused INT4 low-rank out_proj (K = 128, N = V = 120832, 7.38 MiB) added in-place to FP32 logits [M, V].
// Caches x [M, 128] in shared memory; 1 thread per vocab row reads 4 x uint4 (64B) + 1 BF16 scale -> ~5 us!
template <int MM>
__global__ void __launch_bounds__(256)
hy4_int4_out_proj_add_k128_k(const uint32_t* __restrict__ W, const bf16* __restrict__ S,
                             int N, const bf16* __restrict__ x, int M, float* __restrict__ logits_inout) {
  __shared__ float sx[MM][128];
  const int tid = threadIdx.x;
  for (int i = tid; i < M * 128; i += 256) {
    sx[i >> 7][i & 127] = bf2f(x[i]);
  }
  __syncthreads();

  const int n = blockIdx.x * 256 + tid;
  if (n >= N) return;

  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 16);
  const float sc = bf2f(__ldg(S + n));
  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.f;

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 q = ld_stream(wr + c);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fw[8];
      unpack_u4b8_x8(words[j], fw);
      const int col = (c * 4 + j) * 8;
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const float* xr = sx[m] + col;
        acc[m] += fmaf(fw[0], xr[0], fmaf(fw[1], xr[1], fmaf(fw[2], xr[2], fmaf(fw[3], xr[3],
                  fmaf(fw[4], xr[4], fmaf(fw[5], xr[5], fmaf(fw[6], xr[6], fw[7] * xr[7])))))));
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    logits_inout[static_cast<size_t>(m) * N + n] += acc[m] * sc;
  }
}

// Fused INT4 low-rank out_proj (K = 128, N = V) + base_logits add + block-level argmax (Stage 1 of 2).
// When WriteLogits == false (greedy), eliminates writing 483 KiB logits to DRAM and re-reading them.
// When WriteLogits == true (sampled), updates logits in-place AND computes exact block (max, argmax) in one pass!
template <int MM, bool WriteLogits = false>
__global__ void __launch_bounds__(256)
hy4_int4_out_proj_add_argmax_s1_k(const uint32_t* __restrict__ W, const bf16* __restrict__ S,
                                  int N, const bf16* __restrict__ x, int M,
                                  float* __restrict__ logits_inout,
                                  float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sx[MM][128];
  __shared__ float wv[8];
  __shared__ int32_t wi[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int i = tid; i < M * 128; i += 256) {
    sx[i >> 7][i & 127] = bf2f(x[i]);
  }
  __syncthreads();

  const int n = blockIdx.x * 256 + tid;
  const bool valid = (n < N);
  float vals[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) vals[m] = -INFINITY;

  if (valid) {
    const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 16);
    const float sc = bf2f(__ldg(S + n));
    float acc[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 q = ld_stream(wr + c);
      const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float fw[8];
        unpack_u4b8_x8(words[j], fw);
        const int col = (c * 4 + j) * 8;
#pragma unroll
        for (int m = 0; m < MM; ++m) {
          if constexpr (MM > 1) { if (m >= M) break; }
          const float* xr = sx[m] + col;
          acc[m] += fmaf(fw[0], xr[0], fmaf(fw[1], xr[1], fmaf(fw[2], xr[2], fmaf(fw[3], xr[3],
                    fmaf(fw[4], xr[4], fmaf(fw[5], xr[5], fmaf(fw[6], xr[6], fw[7] * xr[7])))))));
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      const size_t off = static_cast<size_t>(m) * N + n;
      const float v = __ldg(logits_inout + off) + acc[m] * sc;
      vals[m] = v;
      if constexpr (WriteLogits) logits_inout[off] = v;
    }
  }

  const int n_blocks = gridDim.x;
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    float bv = vals[m];
    int32_t bi = valid ? n : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float best_v = wv[0];
      int32_t best_i = wi[0];
#pragma unroll
      for (int q = 1; q < 8; ++q) {
        if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) { best_v = wv[q]; best_i = wi[q]; }
      }
      blk_val[static_cast<size_t>(m) * n_blocks + blockIdx.x] = best_v;
      blk_idx[static_cast<size_t>(m) * n_blocks + blockIdx.x] = best_i;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(512)
hy4_argmax_blk_reduce_k(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                        int n_blocks, int32_t* __restrict__ argmax_out, float* __restrict__ max_out) {
  __shared__ float wv[16];
  __shared__ int32_t wi[16];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  for (int i = tid; i < n_blocks; i += 512) {
    const float v = blk_val[static_cast<size_t>(m) * n_blocks + i];
    const int32_t idx = blk_idx[static_cast<size_t>(m) * n_blocks + i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float best_v = wv[0];
    int32_t best_i = wi[0];
#pragma unroll
    for (int q = 1; q < 16; ++q) {
      if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) { best_v = wv[q]; best_i = wi[q]; }
    }
    argmax_out[m] = best_i;
    if (max_out) max_out[m] = best_v;
  }
}

template <int MM>
__global__ void __launch_bounds__(256)
hy4_int4_out_proj_branch_top8_s1_k(const uint32_t* __restrict__ W, const bf16* __restrict__ S,
                                   int N, const bf16* __restrict__ x, int M,
                                   const float* __restrict__ base_logits,
                                   float* __restrict__ blk_val8, int32_t* __restrict__ blk_idx8) {
  __shared__ float sx[MM][128];
  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int i = tid; i < M * 128; i += 256) {
    sx[i >> 7][i & 127] = bf2f(x[i]);
  }
  __syncthreads();

  const int n = blockIdx.x * 256 + tid;
  const bool valid = (n < N);
  float vals[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) vals[m] = -INFINITY;

  if (valid) {
    const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * 16);
    const float sc = bf2f(__ldg(S + n));
    const float base_v = __ldg(base_logits + n);
    float acc[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) acc[m] = 0.f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 q = ld_stream(wr + c);
      const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float fw[8];
        unpack_u4b8_x8(words[j], fw);
        const int col = (c * 4 + j) * 8;
#pragma unroll
        for (int m = 0; m < MM; ++m) {
          if constexpr (MM > 1) { if (m >= M) break; }
          const float* xr = sx[m] + col;
          acc[m] += fmaf(fw[0], xr[0], fmaf(fw[1], xr[1], fmaf(fw[2], xr[2], fmaf(fw[3], xr[3],
                    fmaf(fw[4], xr[4], fmaf(fw[5], xr[5], fmaf(fw[6], xr[6], fw[7] * xr[7])))))));
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      vals[m] = base_v + acc[m] * sc;
    }
  }

  const int n_blocks = gridDim.x;
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    float cur_v = vals[m];
    int32_t cur_i = valid ? n : 0x7fffffff;
    const size_t base_out = (static_cast<size_t>(m) * n_blocks + blockIdx.x) * 8u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bv = cur_v;
      int32_t bi = cur_i;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
      __syncthreads();
      if (tid == 0) {
        float best_v = wv[0];
        int32_t best_i = wi[0];
#pragma unroll
        for (int q = 1; q < 8; ++q) {
          if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) { best_v = wv[q]; best_i = wi[q]; }
        }
        blk_val8[base_out + k] = best_v;
        blk_idx8[base_out + k] = (best_i < N) ? best_i : 0;
        s_win = best_i;
      }
      __syncthreads();
      if (cur_i == s_win) {
        cur_v = -INFINITY;
        cur_i = 0x7fffffff;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
hy4_branch_top16_reduce_k(const float* __restrict__ blk_val8, const int32_t* __restrict__ blk_idx8,
                          int n_cands, int V, int32_t* __restrict__ out_ids16, float* __restrict__ out_vals16) {
  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win;

  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* v_row = blk_val8 + static_cast<size_t>(m) * n_cands;
  const int32_t* i_row = blk_idx8 + static_cast<size_t>(m) * n_cands;

  float rv[16];
  int32_t ri[16];
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int idx = tid + it * 256;
    if (idx < n_cands) {
      rv[it] = v_row[idx];
      ri[it] = i_row[idx];
    } else {
      rv[it] = -INFINITY;
      ri[it] = 0x7fffffff;
    }
  }

  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      if (rv[it] > bv || (rv[it] == bv && ri[it] < bi)) {
        bv = rv[it];
        bi = ri[it];
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float best_v = wv[0];
      int32_t best_i = wi[0];
#pragma unroll
      for (int q = 1; q < 8; ++q) {
        if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) { best_v = wv[q]; best_i = wi[q]; }
      }
      out_ids16[m * 16 + k] = (best_i < V) ? best_i : 0;
      out_vals16[m * 16 + k] = best_v;
      s_win = best_i;
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      if (ri[it] == s_win) {
        rv[it] = -INFINITY;
        ri[it] = 0x7fffffff;
      }
    }
  }
}

// Generic fallback for out_proj when K != 128 (K % 128 == 0): 1 warp per vocab row.
template <int MM>
__global__ void __launch_bounds__(256)
hy4_int4_out_proj_add_gen_k(const uint32_t* __restrict__ W, const bf16* __restrict__ S,
                            int N, int K, const bf16* __restrict__ x, int M, float* __restrict__ logits_inout) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const int k_u4 = K >> 5;
  const int sb = K >> 7;
  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * (K / 8));
  const bf16* sr = S + static_cast<size_t>(n) * sb;
  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.f;

  for (int c = lane; c < k_u4; c += 32) {
    const uint4 q = ld_stream(wr + c);
    const float sc = bf2f(__ldg(sr + (c >> 2)));
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float d[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) d[m] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float fw[8];
      unpack_u4b8_x8(words[j], fw);
      const int col = (c * 4 + j) * 8;
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) { if (m >= M) break; }
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + col));
        float xf[8];
        bf16x8_to_f(xr, xf);
        d[m] += dot8(fw, xf);
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) { if (m >= M) break; }
      acc[m] = fmaf(d[m], sc, acc[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) { if (m >= M) break; }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) logits_inout[static_cast<size_t>(m) * N + n] += sum;
  }
}

}  // namespace

// =================================================================================================
// Public launch wrappers
// =================================================================================================

void hy4_int4_direct_group_zero(const int32_t* ids_d, const float* w_d,
                                const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                                int M, int K, int E,
                                Hy4Int4Group* groups_out, int32_t* pair_row_out, float* pair_w_out,
                                int32_t* counts_out, float* zero_out_d, int zero_elems, cudaStream_t st) {
  HIVE_CHECK(M > 0 && M <= 128 && E > 0 && E <= 512, "hy4_int4_direct_group: dimensions out of range");
  pdl::launch(hy4_int4_direct_group_k, dim3(1), dim3(512), 0, st,
              ids_d, w_d, layer_slots_base, L.total, M, K, E,
              groups_out, pair_row_out, pair_w_out, counts_out, zero_out_d, zero_elems);
}

void hy4_int4_direct_group(const int32_t* ids_d, const float* w_d,
                           const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                           int M, int K, int E,
                           Hy4Int4Group* groups_out, int32_t* pair_row_out, float* pair_w_out,
                           int32_t* counts_out, cudaStream_t st) {
  hy4_int4_direct_group_zero(ids_d, w_d, layer_slots_base, L, M, K, E,
                             groups_out, pair_row_out, pair_w_out, counts_out, nullptr, 0, st);
}

void hy4_moe_int4_decode_direct(const Hy4Int4Group* groups_d, const int32_t* counts_d,
                                int max_groups, int M, const Hy4ExpertLayout& L,
                                const int32_t* pair_row_d, const float* pair_w_d,
                                const bf16* x_d, float swiglu_limit,
                                bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (max_groups <= 0 || M <= 0) return;
  HIVE_CHECK((L.H % 128 == 0) && (L.I % 128 == 0), "hy4_moe_int4_decode_direct: H and I must be divisible by 128");
  const dim3 grid_gu((L.I + 15) / 16, max_groups);
  const dim3 grid_dn((L.H + 15) / 16, max_groups);
  if (M == 1) {
    pdl::launch(hy4_moe_int4_gu_direct_k<1>, grid_gu, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d);
    pdl::launch(hy4_moe_int4_down_direct_k<1>, grid_dn, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else if (M == 2) {
    pdl::launch(hy4_moe_int4_gu_direct_k<2>, grid_gu, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d);
    pdl::launch(hy4_moe_int4_down_direct_k<2>, grid_dn, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else if (M <= 4) {
    pdl::launch(hy4_moe_int4_gu_direct_k<4>, grid_gu, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d);
    pdl::launch(hy4_moe_int4_down_direct_k<4>, grid_dn, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else {
    pdl::launch(hy4_moe_int4_gu_direct_k<8>, grid_gu, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d);
    pdl::launch(hy4_moe_int4_down_direct_k<8>, grid_dn, dim3(256), 0, st, groups_d, counts_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_int4_single_small(const uint8_t* rec_d, const Hy4ExpertLayout& L,
                               const int32_t* rows_d, const float* weights_d, int R,
                               const bf16* x_d, float swiglu_limit,
                               bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (R <= 0) return;
  HIVE_CHECK(R <= 8 && (L.H % 128 == 0) && (L.I % 128 == 0), "hy4_moe_int4_single_small: invalid geometry");
  const int blk_gu = (L.I + 15) / 16;
  const int blk_dn = (L.H + 15) / 16;
  if (R == 1) {
    hy4_moe_int4_single_gu_k<1><<<blk_gu, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_int4_single_down_k<1><<<blk_dn, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  } else if (R == 2) {
    hy4_moe_int4_single_gu_k<2><<<blk_gu, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_int4_single_down_k<2><<<blk_dn, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  } else if (R <= 4) {
    hy4_moe_int4_single_gu_k<4><<<blk_gu, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_int4_single_down_k<4><<<blk_dn, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  } else {
    hy4_moe_int4_single_gu_k<8><<<blk_gu, 256, 0, st>>>(rec_d, L, rows_d, R, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_int4_single_down_k<8><<<blk_dn, 256, 0, st>>>(rec_d, L, rows_d, weights_d, R, mid_buf_d, out_f32_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_int4_dequant_batch(const uint8_t* const* recs_d, int B, const Hy4ExpertLayout& L,
                                bf16* g_out, bf16* u_out, bf16* d_out, cudaStream_t st) {
  if (B <= 0) return;
  HIVE_CHECK((L.H % 128 == 0) && (L.I % 128 == 0), "hy4_moe_int4_dequant_batch: H and I must be divisible by 128");
  const size_t max_chunks = std::max(static_cast<size_t>(L.I) * (L.H >> 5), static_cast<size_t>(L.H) * (L.I >> 5));
  const int bx = static_cast<int>(std::min<size_t>((max_chunks + 255) / 256, 65535));
  hy4_moe_int4_dequant_batch_k<<<dim3(bx, B, 3), 256, 0, st>>>(recs_d, L, g_out, u_out, d_out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_int4_tc_prefill(const Hy4Int4Tile* tiles_d, int n_tiles, const Hy4ExpertLayout& L,
                             const int32_t* pair_row_d, const float* pair_w_d,
                             const bf16* x_d, float swiglu_limit,
                             bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (n_tiles <= 0) return;
  HIVE_CHECK((L.H % 128 == 0) && (L.I % 128 == 0), "hy4_moe_int4_tc_prefill: H and I must be divisible by 128");
  static const bool sm120_moe = !(getenv("HIVE_HY4_SM120_MOE") && strcmp(getenv("HIVE_HY4_SM120_MOE"), "0") == 0);
  if (sm120_moe) {
    sm120_moe_int4_tc_gu_k<<<dim3((L.I + 63) / 64, n_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d);
    sm120_moe_int4_tc_down_k<<<dim3((L.H + 127) / 128, n_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  } else {
    hy4_moe_int4_tc_gu_k<<<dim3((L.I + 63) / 64, n_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d);
    hy4_moe_int4_tc_down_k<<<dim3((L.H + 127) / 128, n_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_prefill_group(const int32_t* ids_d, const float* w_d,
                            const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                            int sub_T, int row_base, int K, int E,
                            Hy4Int4Tile* tiles_out, int32_t* n_tiles_out,
                            int32_t* pair_row_out, float* pair_w_out, cudaStream_t st) {
  if (sub_T <= 0) return;
  HIVE_CHECK(E > 0 && E <= 512 && K > 0, "hy4_int4_prefill_group: dimensions out of range");
  hy4_int4_prefill_group_k<<<1, 512, 0, st>>>(ids_d, w_d, layer_slots_base, L.total, sub_T, row_base, K, E,
                                              tiles_out, n_tiles_out, pair_row_out, pair_w_out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_int4_tc_prefill_indirect(const Hy4Int4Tile* tiles_d, const int32_t* n_tiles_d, int max_tiles,
                                      const Hy4ExpertLayout& L,
                                      const int32_t* pair_row_d, const float* pair_w_d,
                                      const bf16* x_d, float swiglu_limit,
                                      bf16* mid_buf_d, float* out_f32_d, cudaStream_t st) {
  if (max_tiles <= 0) return;
  HIVE_CHECK((L.H % 128 == 0) && (L.I % 128 == 0), "hy4_moe_int4_tc_prefill_indirect: H and I must be divisible by 128");
  static const bool sm120_moe = !(getenv("HIVE_HY4_SM120_MOE") && strcmp(getenv("HIVE_HY4_SM120_MOE"), "0") == 0);
  if (sm120_moe) {
    sm120_moe_int4_tc_gu_k<<<dim3((L.I + 63) / 64, max_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d, n_tiles_d);
    sm120_moe_int4_tc_down_k<<<dim3((L.H + 127) / 128, max_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d, n_tiles_d);
  } else {
    hy4_moe_int4_tc_gu_k<<<dim3((L.I + 63) / 64, max_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, x_d, swiglu_limit, mid_buf_d, n_tiles_d);
    hy4_moe_int4_tc_down_k<<<dim3((L.H + 127) / 128, max_tiles), 256, 0, st>>>(
        tiles_d, L, pair_row_d, pair_w_d, mid_buf_d, out_f32_d, n_tiles_d);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_moe_int4_tc_prefill_fp8mid(const Hy4Int4Tile* tiles_d, const int32_t* n_tiles_d, int max_tiles,
                                    const Hy4ExpertLayout& L, int T,
                                    const int32_t* pair_row_d, const float* pair_w_d,
                                    const bf16* x_d, uint8_t* x_q_d, float* x_s_d,
                                    float swiglu_limit,
                                    uint8_t* mid_q_d, float* mid_s_d,
                                    float* out_f32_d, cudaStream_t st) {
  if (max_tiles <= 0 || T <= 0) return;
  HIVE_CHECK((L.H % 128 == 0) && (L.I % 128 == 0), "hy4_moe_int4_tc_prefill_fp8mid: H and I must be divisible by 128");
  const int total_groups = T * L.sb_h;
  moe_quant_x_g128_k<<<(total_groups + 7) / 8, 256, 0, st>>>(x_d, x_q_d, x_s_d, T, L.H, L.sb_h);
  sm120_moe_int4_tc_gu_fp8mid_k<<<dim3((L.I + 63) / 64, max_tiles), 256, 0, st>>>(
      tiles_d, L, pair_row_d, x_q_d, x_s_d, swiglu_limit, mid_q_d, mid_s_d, n_tiles_d);
  sm120_moe_int4_tc_down_fp8mid_k<<<dim3((L.H + 127) / 128, max_tiles), 256, 0, st>>>(
      tiles_d, L, pair_row_d, pair_w_d, mid_q_d, mid_s_d, out_f32_d, n_tiles_d);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_gu_silu_gemv(const bf16* x, const Hy4Int4Linear& Wg, const Hy4Int4Linear& Wu,
                           int M, bf16* out, cudaStream_t st) {
  if (M <= 0 || Wg.N <= 0 || Wg.K <= 0) return;
  HIVE_CHECK(Wg.N == Wu.N && Wg.K == Wu.K && (Wg.K % 128 == 0), "hy4_int4_gu_silu_gemv: invalid shapes");
  const int blocks = (Wg.N + 7) / 8;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mb = std::min(8, M - m0);
    const bf16* xs = x + static_cast<size_t>(m0) * Wg.K;
    bf16* os = out + static_cast<size_t>(m0) * Wg.N;
    if (mb == 1) {
      hy4_int4_gu_silu_gemv_k<1><<<blocks, 256, 0, st>>>(Wg.q_u32(), Wg.s_bf16(), Wu.q_u32(), Wu.s_bf16(), Wg.N, Wg.K, xs, mb, os);
    } else if (mb <= 4) {
      hy4_int4_gu_silu_gemv_k<4><<<blocks, 256, 0, st>>>(Wg.q_u32(), Wg.s_bf16(), Wu.q_u32(), Wu.s_bf16(), Wg.N, Wg.K, xs, mb, os);
    } else {
      hy4_int4_gu_silu_gemv_k<8><<<blocks, 256, 0, st>>>(Wg.q_u32(), Wg.s_bf16(), Wu.q_u32(), Wu.s_bf16(), Wg.N, Wg.K, xs, mb, os);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_gemv_scaled(const bf16* x, const Hy4Int4Linear& W, int M, const float* slot_scale_d,
                          int slot_idx, bf16* out, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  HIVE_CHECK(W.K % 128 == 0, "hy4_int4_gemv_scaled: K must be divisible by 128");
  const int blocks = (W.N + 3) / 4;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mb = std::min(8, M - m0);
    const bf16* xs = x + static_cast<size_t>(m0) * W.K;
    bf16* os = out + static_cast<size_t>(m0) * W.N;
    if (mb == 1) {
      hy4_int4_gemv_scaled_k<1><<<blocks, 128, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, W.K, xs, mb, slot_scale_d, slot_idx, os);
    } else if (mb <= 4) {
      hy4_int4_gemv_scaled_k<4><<<blocks, 128, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, W.K, xs, mb, slot_scale_d, slot_idx, os);
    } else {
      hy4_int4_gemv_scaled_k<8><<<blocks, 128, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, W.K, xs, mb, slot_scale_d, slot_idx, os);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_out_proj_add(const bf16* x, const Hy4Int4Linear& W, int M, float* logits_inout, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  HIVE_CHECK(W.K % 128 == 0, "hy4_int4_out_proj_add: K must be divisible by 128");
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mb = std::min(8, M - m0);
    const bf16* xs = x + static_cast<size_t>(m0) * W.K;
    float* ls = logits_inout + static_cast<size_t>(m0) * W.N;
    if (W.K == 128) {
      const int blocks = (W.N + 255) / 256;
      if (mb == 1) {
        hy4_int4_out_proj_add_k128_k<1><<<blocks, 256, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, xs, mb, ls);
      } else if (mb <= 4) {
        hy4_int4_out_proj_add_k128_k<4><<<blocks, 256, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, xs, mb, ls);
      } else {
        hy4_int4_out_proj_add_k128_k<8><<<blocks, 256, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, xs, mb, ls);
      }
    } else {
      const int blocks = (W.N + 7) / 8;
      if (mb == 1) {
        hy4_int4_out_proj_add_gen_k<1><<<blocks, 256, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, W.K, xs, mb, ls);
      } else if (mb <= 4) {
        hy4_int4_out_proj_add_gen_k<4><<<blocks, 256, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, W.K, xs, mb, ls);
      } else {
        hy4_int4_out_proj_add_gen_k<8><<<blocks, 256, 0, st>>>(W.q_u32(), W.s_bf16(), W.N, W.K, xs, mb, ls);
      }
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_out_proj_add_argmax(const bf16* x, const Hy4Int4Linear& W, int M, const float* base_logits,
                                  int32_t* argmax_out, float* blk_val_ws, int32_t* blk_idx_ws, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  HIVE_CHECK(W.K == 128, "hy4_int4_out_proj_add_argmax: K must be 128");
  const int n_blocks = (W.N + 255) / 256;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mb = std::min(8, M - m0);
    const bf16* xs = x + static_cast<size_t>(m0) * W.K;
    float* bs = const_cast<float*>(base_logits) + static_cast<size_t>(m0) * W.N;
    if (mb == 1) {
      hy4_int4_out_proj_add_argmax_s1_k<1, false><<<n_blocks, 256, 0, st>>>(
          W.q_u32(), W.s_bf16(), W.N, xs, mb, bs, blk_val_ws, blk_idx_ws);
    } else if (mb <= 4) {
      hy4_int4_out_proj_add_argmax_s1_k<4, false><<<n_blocks, 256, 0, st>>>(
          W.q_u32(), W.s_bf16(), W.N, xs, mb, bs, blk_val_ws, blk_idx_ws);
    } else {
      hy4_int4_out_proj_add_argmax_s1_k<8, false><<<n_blocks, 256, 0, st>>>(
          W.q_u32(), W.s_bf16(), W.N, xs, mb, bs, blk_val_ws, blk_idx_ws);
    }
    hy4_argmax_blk_reduce_k<<<mb, 512, 0, st>>>(blk_val_ws, blk_idx_ws, n_blocks, argmax_out + m0, nullptr);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_out_proj_add_write_max(const bf16* x, const Hy4Int4Linear& W, int M, float* logits_inout,
                                     int32_t* argmax_out, float* max_out,
                                     float* blk_val_ws, int32_t* blk_idx_ws, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  HIVE_CHECK(W.K == 128, "hy4_int4_out_proj_add_write_max: K must be 128");
  const int n_blocks = (W.N + 255) / 256;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mb = std::min(8, M - m0);
    const bf16* xs = x + static_cast<size_t>(m0) * W.K;
    float* ls = logits_inout + static_cast<size_t>(m0) * W.N;
    if (mb == 1) {
      hy4_int4_out_proj_add_argmax_s1_k<1, true><<<n_blocks, 256, 0, st>>>(
          W.q_u32(), W.s_bf16(), W.N, xs, mb, ls, blk_val_ws, blk_idx_ws);
    } else if (mb <= 4) {
      hy4_int4_out_proj_add_argmax_s1_k<4, true><<<n_blocks, 256, 0, st>>>(
          W.q_u32(), W.s_bf16(), W.N, xs, mb, ls, blk_val_ws, blk_idx_ws);
    } else {
      hy4_int4_out_proj_add_argmax_s1_k<8, true><<<n_blocks, 256, 0, st>>>(
          W.q_u32(), W.s_bf16(), W.N, xs, mb, ls, blk_val_ws, blk_idx_ws);
    }
    hy4_argmax_blk_reduce_k<<<mb, 512, 0, st>>>(blk_val_ws, blk_idx_ws, n_blocks, argmax_out + m0, max_out + m0);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_int4_out_proj_branch_top16(const bf16* x, const Hy4Int4Linear& W, int M, const float* base_logits,
                                    int32_t* out_ids16, float* out_vals16,
                                    float* blk_val_ws, int32_t* blk_idx_ws, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  HIVE_CHECK(W.K == 128 && M <= 4, "hy4_int4_out_proj_branch_top16: requires K == 128 and M <= 4");
  const int n_blocks = (W.N + 255) / 256;
  HIVE_CHECK(n_blocks * 8 <= 4096, "hy4_int4_out_proj_branch_top16: vocab exceeds 131072");
  if (M == 1) {
    hy4_int4_out_proj_branch_top8_s1_k<1><<<n_blocks, 256, 0, st>>>(
        W.q_u32(), W.s_bf16(), W.N, x, M, base_logits, blk_val_ws, blk_idx_ws);
  } else {
    hy4_int4_out_proj_branch_top8_s1_k<4><<<n_blocks, 256, 0, st>>>(
        W.q_u32(), W.s_bf16(), W.N, x, M, base_logits, blk_val_ws, blk_idx_ws);
  }
  hy4_branch_top16_reduce_k<<<M, 256, 0, st>>>(blk_val_ws, blk_idx_ws, n_blocks * 8, W.N, out_ids16, out_vals16);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void __launch_bounds__(32)
hy4_tree_spine_pick_k(const int32_t* __restrict__ top_ids16, const float* __restrict__ top_vals16,
                      int M, float inv_temp, const double* __restrict__ u_d, int step, int out_slot,
                      int32_t* __restrict__ hist_ids, float* __restrict__ hist_vals,
                      int32_t* __restrict__ chosen_idx_d, int32_t* __restrict__ next_prev_tok_d) {
  const int lane = threadIdx.x;
  for (int i = lane; i < M * 16; i += 32) {
    hist_ids[out_slot * 16 + i] = top_ids16[i];
    hist_vals[out_slot * 16 + i] = top_vals16[i];
  }
  if (lane == 0) {
    int chosen = 0;
    if (inv_temp > 0.f && u_d != nullptr) {
      float mx = top_vals16[0];
      for (int i = 1; i < 16; ++i) mx = fmaxf(mx, top_vals16[i]);
      float probs[16];
      float sum = 0.f;
      for (int i = 0; i < 16; ++i) {
        const float v = top_vals16[i];
        probs[i] = isfinite(v) ? expf((v - mx) * inv_temp) : 0.f;
        sum += probs[i];
      }
      const double rv = u_d[step];
      if (sum > 0.f) {
        const float inv_s = 1.f / sum;
        double cdf = 0.0;
        chosen = 15;
        for (int i = 0; i < 16; ++i) {
          cdf += static_cast<double>(probs[i] * inv_s);
          if (rv < cdf) { chosen = i; break; }
        }
      }
    }
    if (chosen_idx_d) chosen_idx_d[step] = chosen;
    next_prev_tok_d[0] = top_ids16[chosen];
  }
}
}  // namespace

void hy4_tree_spine_pick(const int32_t* top_ids16, const float* top_vals16, int M,
                         float inv_temp, const double* u_d, int step, int out_slot,
                         int32_t* hist_ids, float* hist_vals,
                         int32_t* chosen_idx_d, int32_t* next_prev_tok_d, cudaStream_t st) {
  hy4_tree_spine_pick_k<<<1, 32, 0, st>>>(
      top_ids16, top_vals16, M, inv_temp, u_d, step, out_slot, hist_ids, hist_vals, chosen_idx_d, next_prev_tok_d);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
