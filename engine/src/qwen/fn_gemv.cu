// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Decode GEMV for FN's small dense matrices (src/qwen/fn_gemv.h). Adapted from hive's own tensor-core GEMV (src/glm/glm_decode.cu,
//   gemv_tc_kernel: mma.m16n8k16 over 16 weight rows × ≤ 8 activation rows, 64-byte row reads, ping-pong batches). That kernel splits K
//   only inside a block, so a matrix with few 16-row tiles runs on few SMs — measured (bench_fn_gemv, 2026-10-09, M = 4):
//   hc down 324×10240 447 GB/s, shared down 2560×640 390, shared gate|up 1280×2560 759, hc up 10240×320 907, against ≈ 1,470 for the big
//   projections. Here K is also split ACROSS blocks (ks parts): every block writes fp32 partials of its 16-row tile and K part, and a small
//   pass adds the parts in part order (fixed order, no atomics) and rounds to bf16 (or keeps fp32 for the router logits).
#include <cuda_bf16.h>
#include <cstring>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>

#include "hive/common.h"
#include "hive/qwen/fn_pdl.h"
#include "hive/qwen/fn_gemv.h"

namespace hive::qwen {

namespace {
using bf16 = __nv_bfloat16;

__device__ __forceinline__ uint4 ld_stream(const void* p) {  // weights: read once, no L1 allocation
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kTB = 2;
// block = 8 warps = 8/wt tiles of 16 rows; the wt warps of a tile split the block's K part (K/ks columns) in wt sub-parts; block
//   (tile group, K part kpi) writes part[(kpi · M + a) · N + n] (fp32), sub-parts added in order
template <int NT>   // NT activation tiles of 8 rows (M ≤ 8·NT), each weight fragment feeding NT mma
__global__ void __launch_bounds__(256, NT <= 1 ? 3 : NT <= 4 ? 2 : 1) fn_gemv_kernel(const bf16* __restrict__ W, const bf16* __restrict__ x, int ldx, int M, int N, int K,
                                                          int ks, int wt, float* __restrict__ part, bf16* __restrict__ y = nullptr, int ldy = 0,
                                                          float* __restrict__ yf = nullptr) {
  // part == null (ks = 1): the result is written directly — y bf16 or yf fp32 (fn_gemv_tc)
  __shared__ float red[8][32][4 * NT];
  const int tpb = 8 / wt, tiles = (N + 15) / 16, tgroups = (tiles + tpb - 1) / tpb;
  const int tg = blockIdx.x % tgroups, kpi = blockIdx.x / tgroups;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int kpart = K / ks, ksub = kpart / wt, ns = ksub / 32;
  const int tl = warp / wt, sub = warp % wt;
  const int k0 = kpi * kpart + sub * ksub;
  const int n0 = (tg * tpb + tl) * 16;
  const int ra = n0 + g < N ? n0 + g : 0, rb = n0 + g + 8 < N ? n0 + g + 8 : 0;   // rows past N: valid memory, results dropped
  const uint4* wa = reinterpret_cast<const uint4*>(W + (size_t)ra * K + k0) + t;
  const uint4* wb = reinterpret_cast<const uint4*>(W + (size_t)rb * K + k0) + t;
  bool act[NT];
  const uint4* xr[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) { act[u] = u * 8 + g < M; xr[u] = reinterpret_cast<const uint4*>(x + (size_t)(act[u] ? u * 8 + g : 0) * ldx + k0) + t; }
  float c[NT][4];
#pragma unroll
  for (int u = 0; u < NT; ++u) c[u][0] = c[u][1] = c[u][2] = c[u][3] = 0.f;
  if constexpr (NT <= 2) {
    uint4 qa0[kTB], qb0[kTB], qa1[kTB], qb1[kTB];
    auto load = [&](uint4 (&qa)[kTB], uint4 (&qb)[kTB], int j0) {
#pragma unroll
      for (int j = 0; j < kTB; ++j)
        if (j0 + j < ns) { qa[j] = ld_stream(wa + 4 * (j0 + j)); qb[j] = ld_stream(wb + 4 * (j0 + j)); }
    };
    auto comp = [&](const uint4 (&qa)[kTB], const uint4 (&qb)[kTB], int j0) {
#pragma unroll
      for (int j = 0; j < kTB; ++j)
        if (j0 + j < ns) {
#pragma unroll
          for (int u = 0; u < NT; ++u) {
            if (u * 8 >= M) break;
            const uint4 xv = act[u] ? __ldg(xr[u] + 4 * (j0 + j)) : make_uint4(0, 0, 0, 0);
            mma_bf16(c[u], qa[j].x, qb[j].x, qa[j].y, qb[j].y, xv.x, xv.y);
            mma_bf16(c[u], qa[j].z, qb[j].z, qa[j].w, qb[j].w, xv.z, xv.w);
          }
        }
    };
    load(qa0, qb0, 0);
    load(qa1, qb1, kTB);
    pdl_wait();
    for (int j0 = 0; j0 < ns; j0 += 2 * kTB) {
      comp(qa0, qb0, j0);
      load(qa0, qb0, j0 + 2 * kTB);
      comp(qa1, qb1, j0 + kTB);
      load(qa1, qb1, j0 + 3 * kTB);
    }
  } else {
    uint4 qa0, qb0, qa1, qb1;
    if (0 < ns) { qa0 = ld_stream(wa); qb0 = ld_stream(wb); }
    if (1 < ns) { qa1 = ld_stream(wa + 4); qb1 = ld_stream(wb + 4); }
    pdl_wait();
    auto comp1 = [&](const uint4& qa, const uint4& qb, int j) {
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (u * 8 >= M) break;
        const uint4 xv = act[u] ? __ldg(xr[u] + 4 * j) : make_uint4(0, 0, 0, 0);
        mma_bf16(c[u], qa.x, qb.x, qa.y, qb.y, xv.x, xv.y);
        mma_bf16(c[u], qa.z, qb.z, qa.w, qb.w, xv.z, xv.w);
      }
    };
    for (int j0 = 0; j0 < ns; j0 += 2) {
      comp1(qa0, qb0, j0);
      if (j0 + 2 < ns) { qa0 = ld_stream(wa + 4 * (j0 + 2)); qb0 = ld_stream(wb + 4 * (j0 + 2)); }
      if (j0 + 1 < ns) {
        comp1(qa1, qb1, j0 + 1);
        if (j0 + 3 < ns) { qa1 = ld_stream(wa + 4 * (j0 + 3)); qb1 = ld_stream(wb + 4 * (j0 + 3)); }
      }
    }
  }
#pragma unroll
  for (int u = 0; u < NT; ++u)
#pragma unroll
    for (int k = 0; k < 4; ++k) red[warp][lane][u * 4 + k] = c[u][k];
  pdl_trigger();
  __syncthreads();
  const int MA = 8 * NT;
  for (int i = threadIdx.x; i < tpb * 16 * MA; i += 256) {  // (tile tl2, row r < 16, act a < 8·NT)
    const int tl2 = i / (16 * MA), r = (i / MA) % 16, a = i % MA;
    const int n = (tg * tpb + tl2) * 16 + r;
    if (a >= M || n >= N) continue;
    const int u = a >> 3, a8 = a & 7;
    const int ln = (r & 7) * 4 + (a8 >> 1), k = u * 4 + (a8 & 1) + (r >> 3) * 2;
    float v = 0.f;
    for (int q = 0; q < wt; ++q) v += red[tl2 * wt + q][ln][k];
    if (part) part[((size_t)kpi * M + a) * N + n] = v;
    else if (yf) yf[(size_t)a * ldy + n] = v;
    else y[(size_t)a * ldy + n] = __float2bfloat16(v);
  }
}

// y[a, n] = Σ_parts in order (bf16 out unless yf)
__global__ void fn_gemv_reduce(const float* __restrict__ part, int ks, int M, int N, bf16* __restrict__ y, int ldy, float* __restrict__ yf) {
  pdl_trigger();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * N) return;
  const int a = i / N, n = i % N;
  float v = 0.f;
  for (int q = 0; q < ks; ++q) v += part[((size_t)q * M + a) * N + n];
  if (yf) yf[(size_t)a * ldy + n] = v;
  else y[(size_t)a * ldy + n] = __float2bfloat16(v);
}

// fused epilogues of the split-K reduce (fn_gemv_epi): 2 = hyper-connection mix down projection (dl bf16 and, for the first `rank` columns,
//   s = bf16(silu(bf16(dl / hc)))) · 3 = router logits + shared expert gate|up (columns < nr → fp32 logits; the next 2I columns → y = bf16(
//   silu(bf16(gate)) · bf16(up)) — the rounding points of the separate GEMV → hc_mix_act / swiglu_rows kernels)
__global__ void fn_gemv_reduce_epi(const float* __restrict__ part, int ks, int M, int N, FnEpi e) {
  pdl_trigger();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (e.mode == 2) {
    if (i >= M * N) return;
    const int a = i / N, n = i % N;
    float v = 0.f;
    for (int q = 0; q < ks; ++q) v += part[((size_t)q * M + a) * N + n];
    const bf16 d = __float2bfloat16(v);
    e.y[(size_t)a * e.ldy + n] = d;
    if (n < e.rank) {
      const float t = __bfloat162float(__float2bfloat16(__bfloat162float(d) * e.inv_hc));
      e.s[(size_t)a * e.rank + n] = __float2bfloat16(t * (1.f / (1.f + __expf(-t))));
    }
    return;
  }
  // mode 3: threads over (a, j < nr + I)
  const int W = e.nr + e.I;
  if (i >= M * W) return;
  const int a = i / W, j = i % W;
  auto sum = [&](int n) { float v = 0.f; for (int q = 0; q < ks; ++q) v += part[((size_t)q * M + a) * N + n]; return v; };
  if (j < e.nr) { e.yf[(size_t)a * e.ldyf + j] = sum(j); return; }
  const int ii = j - e.nr;
  const float g = __bfloat162float(__float2bfloat16(sum(e.nr + ii))), u = __bfloat162float(__float2bfloat16(sum(e.nr + e.I + ii)));
  e.ys[(size_t)a * e.I + ii] = __float2bfloat16(g / (1.f + __expf(-g)) * u);
}

// Fused hyper-connection up projection + hc_mix_out for hc = 4: 4 warps/block (1 warp per copy c = 0..3), 16 columns per block.
// Exact same MMA order (wt = 1) and bf16 rounding points as lin(w.up) + hc_mix_out, eliminating the intermediate [M, 4·dim] buffer and launch.
template <int NT>
__global__ void __launch_bounds__(128, NT <= 1 ? 6 : NT <= 2 ? 3 : 2)
fn_hc_up_mix_out_kernel(const bf16* __restrict__ W, int dim, int rank, const bf16* __restrict__ s, const bf16* __restrict__ hn, int M,
                        bf16* __restrict__ x) {
  __shared__ float red[4][32][4 * NT];
  const int d0 = (int)blockIdx.x * 16;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int ns = rank / 32;
  const int n0 = warp * dim + d0;
  const uint4* wa = reinterpret_cast<const uint4*>(W + (size_t)(n0 + g) * rank) + t;
  const uint4* wb = reinterpret_cast<const uint4*>(W + (size_t)(n0 + g + 8) * rank) + t;
  bool act[NT];
  const uint4* sr[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
    act[u] = u * 8 + g < M;
    sr[u] = reinterpret_cast<const uint4*>(s + (size_t)(act[u] ? u * 8 + g : 0) * rank) + t;
  }
  float c[NT][4];
#pragma unroll
  for (int u = 0; u < NT; ++u) c[u][0] = c[u][1] = c[u][2] = c[u][3] = 0.f;
  uint4 qa0[kTB], qb0[kTB], qa1[kTB], qb1[kTB];
  auto load = [&](uint4 (&qa)[kTB], uint4 (&qb)[kTB], int j0) {
#pragma unroll
    for (int j = 0; j < kTB; ++j)
      if (j0 + j < ns) { qa[j] = ld_stream(wa + 4 * (j0 + j)); qb[j] = ld_stream(wb + 4 * (j0 + j)); }
  };
  auto comp = [&](const uint4 (&qa)[kTB], const uint4 (&qb)[kTB], int j0) {
#pragma unroll
    for (int j = 0; j < kTB; ++j)
      if (j0 + j < ns) {
#pragma unroll
        for (int u = 0; u < NT; ++u) {
          if (u * 8 >= M) break;
          const uint4 xv = act[u] ? __ldg(sr[u] + 4 * (j0 + j)) : make_uint4(0, 0, 0, 0);
          mma_bf16(c[u], qa[j].x, qb[j].x, qa[j].y, qb[j].y, xv.x, xv.y);
          mma_bf16(c[u], qa[j].z, qb[j].z, qa[j].w, qb[j].w, xv.z, xv.w);
        }
      }
  };
  load(qa0, qb0, 0);
  load(qa1, qb1, kTB);
  pdl_wait();
  for (int j0 = 0; j0 < ns; j0 += 2 * kTB) {
    comp(qa0, qb0, j0);
    load(qa0, qb0, j0 + 2 * kTB);
    comp(qa1, qb1, j0 + kTB);
    load(qa1, qb1, j0 + 3 * kTB);
  }
#pragma unroll
  for (int u = 0; u < NT; ++u)
#pragma unroll
    for (int k = 0; k < 4; ++k) red[warp][lane][u * 4 + k] = c[u][k];
  pdl_trigger();
  __syncthreads();
  const int MA = 8 * NT;
  for (int i = threadIdx.x; i < 16 * MA; i += 128) {
    const int r = i / MA, a = i % MA;
    if (a >= M) continue;
    const int d = d0 + r;
    const int u = a >> 3, a8 = a & 7;
    const int ln = (r & 7) * 4 + (a8 >> 1), k = u * 4 + (a8 & 1) + (r >> 3) * 2;
    float acc = 0.f;
#pragma unroll
    for (int cp = 0; cp < 4; ++cp) {
      const float uv = __bfloat162float(__float2bfloat16(red[cp][ln][k]));
      const float sg = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-uv))));
      const float hnv = __bfloat162float(hn[((size_t)a * 4 + cp) * dim + d]);
      acc += __bfloat162float(__float2bfloat16(sg * hnv));
    }
    x[(size_t)a * dim + d] = __float2bfloat16(acc * 0.25f);
  }
}

int sm_count() {
  static int n = [] { int d = 0, v = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); return v > 0 ? v : 1; }();
  return n;
}
}  // namespace

static void fn_gemv_launch(dim3 grid, cudaStream_t st, const bf16* W, const bf16* x, int ldx, int M, int N, int K, int ks, int wt, float* ws,
                           bf16* y = nullptr, int ldy = 0, float* yf = nullptr) {
  const int nt = (M + 7) / 8;
  if (nt == 1) launch_pdl(fn_gemv_kernel<1>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
  else if (nt == 2) launch_pdl(fn_gemv_kernel<2>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
  else if (nt == 3) launch_pdl(fn_gemv_kernel<3>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
  else if (nt == 4) launch_pdl(fn_gemv_kernel<4>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
  else if (nt == 5) launch_pdl(fn_gemv_kernel<5>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
  else if (nt == 6) launch_pdl(fn_gemv_kernel<6>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
  else launch_pdl(fn_gemv_kernel<8>, grid, dim3(256), 0, st, W, x, ldx, M, N, K, ks, wt, ws, y, ldy, yf);
}

// Batch-invariant bf16 GEMV for any 1..64 rows: the hive GLM tensor-core GEMV's exact schedule (K split only inside the block, wt warps per
//   tile, the same mma order and part sum) with up to 8 activation tiles per weight read — row a's result does not depend on how
//   many rows share the call. HIVE_QWEN_SM_WT (default on): increases wt when the grid under-occupies the GPU (< 3 blocks/SM, e.g. Qwen4
//   H=2048 shapes: sh_down 16->128 blocks, lin/att.out 64->128, lin.in 386->772). y bf16 [M, ldy], or yf fp32 when given.
void fn_gemv_tc(const bf16* W, int N, int K, const bf16* x, int ldx, int M, bf16* y, int ldy, float* yf, cudaStream_t st) {
  HIVE_CHECK(K % 32 == 0 && M >= 1 && M <= 64 && ldx % 8 == 0 && ((uintptr_t)W % 16) == 0 && ((uintptr_t)x % 16) == 0, "fn_gemv_tc: shape / alignment");
  static const bool sm_wt = !(getenv("HIVE_QWEN_SM_WT") && strcmp(getenv("HIVE_QWEN_SM_WT"), "0") == 0);
  int wt = 1;
  while (wt < 8 && K % (2 * wt * 32) == 0 && K / (2 * wt) >= 512) wt *= 2;
  const int tiles = (N + 15) / 16;
  if (sm_wt) {
    while (wt < 8 && K % (2 * wt * 32) == 0 && (tiles + 8 / wt - 1) / (8 / wt) < 3 * sm_count()) wt *= 2;
  }
  const int tpb = 8 / wt;
  fn_gemv_launch(dim3((tiles + tpb - 1) / tpb), st, W, x, ldx, M, N, K, 1, wt, nullptr, y, ldy, yf);
  CUDA_CHECK(cudaGetLastError());
}

// split: wt warps per tile × ks parts across blocks, each warp ≥ one 32-column chunk; the largest wt · ks (≤ 64) that divides K's chunk
//   count, preferring parts across blocks while the grid is under 2 blocks per SM
struct Split { int ks = 0, wt = 0; };
Split fn_split(int N, int K) {
  Split sp;
  if (K % 32) return sp;
  const int chunks = K / 32, tiles = (N + 15) / 16;
  int best = -1;
  for (int wt = 1; wt <= 8; wt *= 2)
    for (int ks = 1; ks <= 16; ks *= 2) {
      if (chunks % (wt * ks)) continue;
      const long blocks = (long)(tiles + 8 / wt - 1) / (8 / wt) * ks;
      // score: enough blocks first (up to 3 per SM), then fewer K parts (less partial traffic)
      const long score = std::min<long>(blocks, 3L * sm_count()) * 64 - ks;
      if (score > best) { best = (int)score; sp.ks = ks; sp.wt = wt; }
    }
  return sp;
}
int fn_gemv_parts(int N, int K) { return fn_split(N, K).ks; }

bool fn_gemv_ok(int N, int K, int M) { return M >= 1 && M <= 64 && N > 0 && fn_gemv_parts(N, K) > 0; }

size_t fn_gemv_ws_bytes(int N, int K, int M) { return (size_t)std::max(1, fn_gemv_parts(N, K)) * M * N * 4; }

void fn_gemv(const bf16* W, int N, int K, const bf16* x, int ldx, int M, bf16* y, int ldy, float* yf, float* ws, cudaStream_t st) {
  const Split sp = fn_split(N, K);
  HIVE_CHECK(sp.ks > 0 && M >= 1 && M <= 64 && ldx % 8 == 0 && ((uintptr_t)W % 16) == 0 && ((uintptr_t)x % 16) == 0, "fn_gemv: shape / alignment");
  const int ks = sp.ks, tpb = 8 / sp.wt, tiles = (N + 15) / 16;
  fn_gemv_launch(dim3((tiles + tpb - 1) / tpb * ks), st, W, x, ldx, M, N, K, ks, sp.wt, ws);
  CUDA_CHECK(cudaGetLastError());
  launch_pdl(fn_gemv_reduce, dim3((M * N + 255) / 256), dim3(256), 0, st, ws, ks, M, N, y, ldy, yf);
  CUDA_CHECK(cudaGetLastError());
}

void fn_gemv_epi(const bf16* W, int N, int K, const bf16* x, int ldx, int M, const FnEpi& e, float* ws, cudaStream_t st) {
  const Split sp = fn_split(N, K);
  HIVE_CHECK(sp.ks > 0 && M >= 1 && M <= 64 && ldx % 8 == 0 && ((uintptr_t)W % 16) == 0 && ((uintptr_t)x % 16) == 0 && (e.mode == 2 || e.mode == 3),
             "fn_gemv_epi: shape / alignment / mode");
  HIVE_CHECK(e.mode != 3 || e.nr + 2 * e.I == N, "fn_gemv_epi: router + shared rows");
  const int ks = sp.ks, tpb = 8 / sp.wt, tiles = (N + 15) / 16;
  fn_gemv_launch(dim3((tiles + tpb - 1) / tpb * ks), st, W, x, ldx, M, N, K, ks, sp.wt, ws);
  CUDA_CHECK(cudaGetLastError());
  const int items = e.mode == 2 ? M * N : M * (e.nr + e.I);
  launch_pdl(fn_gemv_reduce_epi, dim3((items + 255) / 256), dim3(256), 0, st, ws, ks, M, N, e);
  CUDA_CHECK(cudaGetLastError());
}

void fn_hc_up_mix_out(const bf16* W_up, int dim, int rank, const bf16* s, const bf16* hn, int M, bf16* x, cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 64 && dim % 16 == 0 && rank % 32 == 0 && ((uintptr_t)W_up % 16) == 0 && ((uintptr_t)s % 16) == 0,
             "fn_hc_up_mix_out: shape / alignment");
  const dim3 grid(dim / 16);
  const int nt = (M + 7) / 8;
  if (nt == 1) launch_pdl(fn_hc_up_mix_out_kernel<1>, grid, dim3(128), 0, st, W_up, dim, rank, s, hn, M, x);
  else if (nt == 2) launch_pdl(fn_hc_up_mix_out_kernel<2>, grid, dim3(128), 0, st, W_up, dim, rank, s, hn, M, x);
  else if (nt == 3) launch_pdl(fn_hc_up_mix_out_kernel<3>, grid, dim3(128), 0, st, W_up, dim, rank, s, hn, M, x);
  else if (nt == 4) launch_pdl(fn_hc_up_mix_out_kernel<4>, grid, dim3(128), 0, st, W_up, dim, rank, s, hn, M, x);
  else if (nt == 5) launch_pdl(fn_hc_up_mix_out_kernel<5>, grid, dim3(128), 0, st, W_up, dim, rank, s, hn, M, x);
  else launch_pdl(fn_hc_up_mix_out_kernel<8>, grid, dim3(128), 0, st, W_up, dim, rank, s, hn, M, x);
  CUDA_CHECK(cudaGetLastError());
}

// Fused hyper-connection up projection + hc_mix_out for prefill (hc = 4, rank <= 256, rank % 64 == 0, dim % 64 == 0):
//   v2: stages u[64,64] into inactive W_sm buffer so all 256 threads do 16-byte coalesced uint4 loads from hn (128B cache lines)
//   and uint4 stores to x, uses hardware __expf, grid=(M/64, dim/64) for L2 weight reuse, 48 KB smem (2 blocks/SM).
__device__ __forceinline__ float hc_rbf(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ void hc_cp16(void* dst, const void* src) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void hc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void hc_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int hc_sw8(int r, int c8) { return (c8 ^ (r & 7)) * 8; }

__global__ void __launch_bounds__(256, 2)
fn_hc_up_mix_out_pf_kernel(const bf16* __restrict__ W, int dim, int rank, const bf16* __restrict__ s, const bf16* __restrict__ hn, int M,
                           bf16* __restrict__ x) {
  extern __shared__ __align__(16) unsigned char sm_raw[];
  bf16* S_sm = reinterpret_cast<bf16*>(sm_raw);
  bf16* W_sm = S_sm + 64 * 256;
  const int m0 = (int)blockIdx.x * 64;
  const int d0 = (int)blockIdx.y * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;
  const int wr0 = wm * 16, wc0 = wn * 32;

  float acc_t[2][8];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int k = 0; k < 8; ++k) acc_t[p][k] = 0.f;

  const int rk_chunks8 = rank / 8;
  for (int idx = tid; idx < 64 * rk_chunks8; idx += 256) {
    const int r = idx / rk_chunks8, c8 = idx % rk_chunks8;
    const int mr = m0 + r;
    bf16* dst = S_sm + (size_t)r * 256 + (c8 & ~7) * 8 + hc_sw8(r, c8 & 7);
    if (mr < M) hc_cp16(dst, s + (size_t)mr * rank + c8 * 8);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
  }
  hc_cp_commit();

  const int nk = rank / 64;
  auto issue_w = [&](int c, int kt, int st) {
    bf16* Wb = W_sm + (size_t)st * 64 * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int wr = idx >> 3, c8 = idx & 7;
      hc_cp16(Wb + wr * 64 + hc_sw8(wr, c8), W + (size_t)(c * dim + d0 + wr) * rank + kt * 64 + c8 * 8);
    }
    hc_cp_commit();
  };

  issue_w(0, 0, 0);
  hc_cp_wait<0>();
  __syncthreads();

  const size_t hcw = (size_t)4 * dim;
  for (int c = 0; c < 4; ++c) {
    float u[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) u[nt][0] = u[nt][1] = u[nt][2] = u[nt][3] = 0.f;

    int last_st = 0;
    for (int kt = 0; kt < nk; ++kt) {
      const int cur_st = (c * nk + kt) & 1;
      last_st = cur_st;
      const int nxt_linear = c * nk + kt + 1;
      if (c > 0 || kt > 0) {
        if (nxt_linear < 4 * nk) {
          issue_w(nxt_linear / nk, nxt_linear % nk, nxt_linear & 1);
          hc_cp_wait<1>();
        } else {
          hc_cp_wait<0>();
        }
        __syncthreads();
      } else if (nxt_linear < 4 * nk) {
        issue_w(nxt_linear / nk, nxt_linear % nk, nxt_linear & 1);
      }

      const bf16* Wb = W_sm + (size_t)cur_st * 64 * 64;
      const int k_base_c8 = kt * 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int r0 = wr0 + g, r1 = wr0 + g + 8;
        const int c8_a = ks * 2, c8_b = ks * 2 + 1;
        const unsigned a0 = *reinterpret_cast<const unsigned*>(S_sm + r0 * 256 + k_base_c8 * 8 + hc_sw8(r0, c8_a) + 2 * t);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(S_sm + r1 * 256 + k_base_c8 * 8 + hc_sw8(r1, c8_a) + 2 * t);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(S_sm + r0 * 256 + k_base_c8 * 8 + hc_sw8(r0, c8_b) + 2 * t);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(S_sm + r1 * 256 + k_base_c8 * 8 + hc_sw8(r1, c8_b) + 2 * t);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col_row = wc0 + nt * 8 + g;
          const unsigned b0 = *reinterpret_cast<const unsigned*>(Wb + col_row * 64 + hc_sw8(col_row, c8_a) + 2 * t);
          const unsigned b1 = *reinterpret_cast<const unsigned*>(Wb + col_row * 64 + hc_sw8(col_row, c8_b) + 2 * t);
          mma_bf16(u[nt], a0, a1, a2, a3, b0, b1);
        }
      }
      __syncthreads();
    }

    bf16* U_sm = W_sm + (size_t)last_st * 64 * 64;
    const int r0 = wr0 + g, r1 = wr0 + g + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int co = wc0 + nt * 8 + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(U_sm + r0 * 64 + co) = __floats2bfloat162_rn(u[nt][0], u[nt][1]);
      *reinterpret_cast<__nv_bfloat162*>(U_sm + r1 * 64 + co) = __floats2bfloat162_rn(u[nt][2], u[nt][3]);
    }
    __syncthreads();

    const size_t c_off = (size_t)c * dim + d0;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int idx = tid + p * 256;
      const int r = idx >> 3, c8 = (idx & 7) * 8;
      const int mr = m0 + r;
      if (mr < M) {
        const uint4 uv = *reinterpret_cast<const uint4*>(U_sm + r * 64 + c8);
        const uint4 hv = *reinterpret_cast<const uint4*>(hn + (size_t)mr * hcw + c_off + c8);
        const bf16* up = reinterpret_cast<const bf16*>(&uv);
        const bf16* hp = reinterpret_cast<const bf16*>(&hv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float g = hc_rbf(1.f / (1.f + __expf(-__bfloat162float(up[k]))));
          acc_t[p][k] += hc_rbf(g * __bfloat162float(hp[k]));
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int idx = tid + p * 256;
    const int r = idx >> 3, c8 = (idx & 7) * 8;
    const int mr = m0 + r;
    if (mr < M) {
      uint4 ov;
      bf16* op = reinterpret_cast<bf16*>(&ov);
#pragma unroll
      for (int k = 0; k < 8; ++k) op[k] = __float2bfloat16(acc_t[p][k] * 0.25f);
      *reinterpret_cast<uint4*>(x + (size_t)mr * dim + d0 + c8) = ov;
    }
  }
}

void fn_hc_up_mix_out_pf(const bf16* W_up, int dim, int rank, const bf16* s, const bf16* hn, int M, bf16* x, cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(dim % 64 == 0 && rank > 0 && rank <= 256 && rank % 64 == 0 && ((uintptr_t)W_up & 15) == 0 && ((uintptr_t)s & 15) == 0 &&
             ((uintptr_t)hn & 15) == 0 && ((uintptr_t)x & 15) == 0,
             "fn_hc_up_mix_out_pf: shape / alignment");
  static bool attr = false;
  constexpr int kSmem = (64 * 256 + 2 * 64 * 64) * sizeof(bf16);
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(fn_hc_up_mix_out_pf_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    attr = true;
  }
  const dim3 grid((M + 63) / 64, dim / 64);
  fn_hc_up_mix_out_pf_kernel<<<grid, 256, kSmem, st>>>(W_up, dim, rank, s, hn, M, x);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::qwen

// ---- 8-bit dense weights (HIVE_QWEN_DENSE8): FP8 e4m3 or INT8 [N, K] with fp32 scales per (row, group of gs columns) --------------------------
//   W[n, k] = q[n, k] · s[n, k / gs]. The weights are expanded to bf16 in registers (exact for both formats) and fed to the same mma as the
//   bf16 GEMV; each group's partial sums are scaled when the group ends. Block = 8 warps = 8/wt tiles of 16 rows, wt warps per tile split K.
namespace hive::qwen {
namespace {
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}
// 16 weights (16 bytes) → 8 packed bf16 pairs (exact). FMT 3 (MXFP8, the checkpoint's own e4m3 values with a power-of-two scale per 32
//   columns): the scale is folded into the weights here — e4m3 · 2^k is a bf16 value, so the operand stays exact and no group flush is needed
template <int FMT>
__device__ __forceinline__ void dec16(uint4 q, uint32_t (&o)[8], float sc = 1.f) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint32_t h = (w[j] >> (16 * b)) & 0xFFFF;
      float f0, f1;
      if (FMT == 1 || FMT == 3) {   // e4m3
        const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)h, __NV_E4M3);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        f0 = f.x; f1 = f.y;
        if (FMT == 3) { f0 *= sc; f1 *= sc; }
      } else {          // int8
        f0 = (float)(int8_t)(h & 0xFF); f1 = (float)(int8_t)(h >> 8);
      }
      o[j * 2 + b] = pack_bf16(f0, f1);
    }
}
// Lane (g, t) streams 16 bytes (16 columns) of weight rows g and g+8 per step at columns 64·j + 16t, and the same 16 activation columns
//   (two 16-byte words); the 16 columns feed 4 mma steps (k slots {0,1},{8,9} of each — the same permutation on both operands, so the dot
//   product is unchanged). Batches of kB8 steps are requested ahead (ping-pong), like the bf16 kernel.
constexpr int kB8 = 4;
// NT activation tiles of 8 rows (M ≤ 8·NT): every weight fragment feeds NT mma, so a batch of verify rows reads the weights once
template <int FMT, int NT, int NWM = 8, bool LEAN = false>
__global__ void __launch_bounds__(32 * NWM, (NT <= 1 && LEAN) ? 3 : LEAN ? 2 : NT <= 1 ? 3 : 1) gemv8_kernel(const uint8_t* __restrict__ W, const float* __restrict__ S, int gs, const bf16* __restrict__ x,
                                                        int ldx, int M, int N, int K, int wt, bf16* __restrict__ y, int ldy, float* __restrict__ yf,
                                                        int ks, float* __restrict__ part) {
  // ks > 1 (split K across blocks, part != null): block = (tile group, K part kpi) writes fp32 partials part[(kpi · M + a) · N + n]
  __shared__ float red[NWM][32][4 * NT];   // NWM 16: 9..32 rows (HIVE_QWEN_GEMV8_NWB)
  const int tpb = (int)(blockDim.x >> 5) / wt;   // blocks of 8 warps, or fewer for matrices with few tiles (fn_gemv8)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int tl = warp / wt, sub = warp % wt;
  const int tgroups = ((N + 15) / 16 + tpb - 1) / tpb, tg = (int)blockIdx.x % tgroups, kpi = (int)blockIdx.x / tgroups;
  const int kp = K / ks / wt, k0 = kpi * (K / ks) + sub * kp, ns = kp / 64;
  const int n0 = (tg * tpb + tl) * 16;
  const int ra = n0 + g < N ? n0 + g : 0, rb = n0 + g + 8 < N ? n0 + g + 8 : 0;
  const uint4* wa = reinterpret_cast<const uint4*>(W + (size_t)ra * K + k0) + t;
  const uint4* wb = reinterpret_cast<const uint4*>(W + (size_t)rb * K + k0) + t;
  const int ng = (K + gs - 1) / gs;
  const float* sa = FMT == 3 ? S : S + (size_t)ra * ng;
  const float* sb = FMT == 3 ? S : S + (size_t)rb * ng;
  // FMT 3: ue8m0 bytes [N, K/32]; lane t's 16 columns at 64·j + 16t lie in one 32-column block
  const uint8_t* ea = reinterpret_cast<const uint8_t*>(S) + (size_t)ra * (K / 32) + (k0 + 16 * t) / 32;
  const uint8_t* eb = reinterpret_cast<const uint8_t*>(S) + (size_t)rb * (K / 32) + (k0 + 16 * t) / 32;
  bool act[NT];
  const uint4* xr[NT];
#pragma unroll
  for (int u = 0; u < NT; ++u) {
    act[u] = u * 8 + g < M;
    xr[u] = reinterpret_cast<const uint4*>(x + (size_t)(act[u] ? u * 8 + g : 0) * ldx + k0) + 2 * t;
  }
  float c[NT][4], cg[NT][4];
#pragma unroll
  for (int u = 0; u < NT; ++u)
#pragma unroll
    for (int k = 0; k < 4; ++k) { c[u][k] = 0.f; cg[u][k] = 0.f; }
  int grp = k0 / gs;
  constexpr int KB = LEAN ? 2 : kB8;   // LEAN: 2 blocks per SM (≤ 128 registers) with half the weight batch in flight per warp
  uint4 qa[2][KB], qb[2][KB];
  auto load = [&](int buf, int j0) {
#pragma unroll
    for (int j = 0; j < KB; ++j)
      if (j0 + j < ns) { qa[buf][j] = ld_stream(wa + 4 * (j0 + j)); qb[buf][j] = ld_stream(wb + 4 * (j0 + j)); }
  };
  auto flush = [&] {
    const float s0 = FMT == 3 ? 1.f : __ldg(sa + grp), s1 = FMT == 3 ? 1.f : __ldg(sb + grp);
#pragma unroll
    for (int u = 0; u < NT; ++u) {
      c[u][0] = fmaf(cg[u][0], s0, c[u][0]); c[u][1] = fmaf(cg[u][1], s0, c[u][1]); c[u][2] = fmaf(cg[u][2], s1, c[u][2]); c[u][3] = fmaf(cg[u][3], s1, c[u][3]);
      cg[u][0] = cg[u][1] = cg[u][2] = cg[u][3] = 0.f;
    }
  };
  auto compute = [&](int buf, int j0) {
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      if (j0 + j >= ns) break;
      const int col = k0 + 64 * (j0 + j);
      if (FMT != 3 && col / gs != grp) { flush(); grp = col / gs; }   // group ended: scale its partial sums into the totals
      uint32_t A[8], B[8];
      if (FMT == 3) {
        const int e = 2 * (j0 + j);   // 64 columns = 2 scale bytes per row
        dec16<FMT>(qa[buf][j], A, __int_as_float((int)__ldg(ea + e) << 23)); dec16<FMT>(qb[buf][j], B, __int_as_float((int)__ldg(eb + e) << 23));
      } else {
        dec16<FMT>(qa[buf][j], A); dec16<FMT>(qb[buf][j], B);
      }
#pragma unroll
      for (int u = 0; u < NT; ++u) {
        if (u * 8 >= M) break;
        const uint4 x0 = act[u] ? __ldg(xr[u] + 8 * (j0 + j)) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = act[u] ? __ldg(xr[u] + 8 * (j0 + j) + 1) : make_uint4(0, 0, 0, 0);
        mma_bf16(cg[u], A[0], B[0], A[1], B[1], x0.x, x0.y);
        mma_bf16(cg[u], A[2], B[2], A[3], B[3], x0.z, x0.w);
        mma_bf16(cg[u], A[4], B[4], A[5], B[5], x1.x, x1.y);
        mma_bf16(cg[u], A[6], B[6], A[7], B[7], x1.z, x1.w);
      }
    }
  };
  load(0, 0);
  load(1, KB);
  pdl_wait();   // weights of the first two batches in flight; x comes from the previous kernel
  for (int j0 = 0; j0 < ns; j0 += 2 * KB) {
    compute(0, j0);
    load(0, j0 + 2 * KB);
    compute(1, j0 + KB);
    load(1, j0 + 3 * KB);
  }
  flush();
#pragma unroll
  for (int u = 0; u < NT; ++u)
#pragma unroll
    for (int k = 0; k < 4; ++k) red[warp][lane][u * 4 + k] = c[u][k];
  pdl_trigger();
  __syncthreads();
  const int MA = 8 * NT;
  for (int i = threadIdx.x; i < tpb * 16 * MA; i += blockDim.x) {
    const int tl2 = i / (16 * MA), r = (i / MA) % 16, a = i % MA;
    const int n = (tg * tpb + tl2) * 16 + r;
    if (a >= M || n >= N) continue;
    const int u = a >> 3, a8 = a & 7;
    const int ln = (r & 7) * 4 + (a8 >> 1), k = u * 4 + (a8 & 1) + (r >> 3) * 2;
    float v = 0.f;
    for (int q = 0; q < wt; ++q) v += red[tl2 * wt + q][ln][k];
    if (part) part[((size_t)kpi * M + a) * N + n] = v;
    else if (yf) yf[(size_t)a * ldy + n] = v;
    else y[(size_t)a * ldy + n] = __float2bfloat16(v);
  }
}

// w[n, k] = bf16(q · s) — the bf16 operand of the prefill GEMMs when the bf16 original was dropped (HIVE_QWEN_DENSE8)
template <int FMT>
__global__ void dequant8_kernel(const uint8_t* __restrict__ q, const float* __restrict__ s, int gs, int N, int K, bf16* __restrict__ w) {
  const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= (size_t)N * K) return;
  const int n = (int)(i / K), k = (int)(i % K), ng = (K + gs - 1) / gs;
  const float sc = FMT == 3 ? __int_as_float((int)reinterpret_cast<const uint8_t*>(s)[(size_t)n * (K / 32) + k / 32] << 23) : s[(size_t)n * ng + k / gs];
  const uint32_t v = *reinterpret_cast<const uint32_t*>(q + i);
  float f[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint8_t b = (uint8_t)(v >> (8 * j));
    if (FMT == 1 || FMT == 3) { __nv_fp8_e4m3 t; t.__x = b; f[j] = float(t); } else f[j] = (float)(int8_t)b;
  }
  *reinterpret_cast<__nv_bfloat162*>(w + i) = __floats2bfloat162_rn(f[0] * sc, f[1] * sc);
  *reinterpret_cast<__nv_bfloat162*>(w + i + 2) = __floats2bfloat162_rn(f[2] * sc, f[3] * sc);
}

// q[n, k] = round(w / s), s = max |w| over the group / (448 for e4m3, 127 for int8)
template <int FMT>
__global__ void quant8_kernel(const bf16* __restrict__ w, int N, int K, int gs, uint8_t* __restrict__ q, float* __restrict__ s) {
  const int ng = (K + gs - 1) / gs;
  const int n = blockIdx.x, grp = blockIdx.y;
  const int c0 = grp * gs, c1 = min(K, c0 + gs);
  __shared__ float red[256];
  float amax = 0.f;
  for (int k = c0 + threadIdx.x; k < c1; k += blockDim.x) amax = fmaxf(amax, fabsf(__bfloat162float(w[(size_t)n * K + k])));
  red[threadIdx.x] = amax;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) { if ((int)threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
  const float sc = red[0] > 0.f ? red[0] / (FMT == 1 ? 448.f : 127.f) : 1.f;
  if (threadIdx.x == 0) s[(size_t)n * ng + grp] = sc;
  const float inv = 1.f / sc;
  for (int k = c0 + threadIdx.x; k < c1; k += blockDim.x) {
    const float v = __bfloat162float(w[(size_t)n * K + k]) * inv;
    if (FMT == 1) q[(size_t)n * K + k] = __nv_fp8_e4m3(v).__x;
    else q[(size_t)n * K + k] = (uint8_t)(int8_t)__float2int_rn(fminf(127.f, fmaxf(-127.f, v)));
  }
}
// Exact IEEE MXFP8 (e4m3 + ue8m0 per 32 columns): 1 warp = 32 threads = one 32-column block, 8 warps/CTA.
__global__ void quant8_mxfp8_kernel(const bf16* __restrict__ w, int N, int K, uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
  const int ng = K >> 5;
  const int64_t gidx = ((int64_t)blockIdx.x << 3) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gidx >= (int64_t)N * ng) return;
  const int64_t base = gidx << 5;
  const float v = __bfloat162float(w[base + lane]);
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  int e = 1;
  if (amax > 0.f) {
    const float raw = amax * (1.f / 448.f);
    const uint32_t bits = __float_as_uint(raw);
    e = (int)((bits >> 23) & 0xFFu);
    if (bits & 0x7FFFFFu) ++e;
    e = min(max(e, 1), 254);
  }
  if (lane == 0) s[gidx] = static_cast<uint8_t>(e);
  const float inv = __int_as_float((254 - e) << 23);
  q[base + lane] = __nv_fp8_e4m3(v * inv).__x;
}
}  // namespace

bool fn_gemv8_ok(int N, int K, int gs, int M) { return M >= 1 && M <= 64 && N > 0 && K % 64 == 0 && gs > 0 && (gs % 64 == 0 || gs == 32); }

void fn_quant8(const bf16* w, int N, int K, int fmt, int gs, uint8_t* q, float* s, cudaStream_t st) {
  if (fmt == 3) {
    HIVE_CHECK(K % 32 == 0 && gs == 32, "fn_quant8: MXFP8 requires K % 32 == 0 and gs == 32");
    const int64_t total_g = (int64_t)N * (K >> 5);
    quant8_mxfp8_kernel<<<(unsigned)((total_g + 7) / 8), 256, 0, st>>>(w, N, K, q, reinterpret_cast<uint8_t*>(s));
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const dim3 grid(N, (K + gs - 1) / gs);
  if (fmt == 1) quant8_kernel<1><<<grid, 256, 0, st>>>(w, N, K, gs, q, s);
  else quant8_kernel<2><<<grid, 256, 0, st>>>(w, N, K, gs, q, s);
  CUDA_CHECK(cudaGetLastError());
}

void fn_gemv8(const uint8_t* W, const float* S, int fmt, int gs, int N, int K, const bf16* x, int ldx, int M, bf16* y, int ldy, cudaStream_t st, float* yf) {
  HIVE_CHECK(fn_gemv8_ok(N, K, gs, M) && ldx % 8 == 0 && ((uintptr_t)W % 16) == 0 && ((uintptr_t)x % 16) == 0 && (fmt == 3) == (gs == 32),
             "fn_gemv8: shape / alignment");
  static const bool sm_wt = !(getenv("HIVE_QWEN_SM_WT") && strcmp(getenv("HIVE_QWEN_SM_WT"), "0") == 0);
  int wt = 1;   // warps per tile: K parts of ≥ 512 columns (as the bf16 kernel), at most 8, each a multiple of 64 columns
  while (wt < 8 && K % (2 * wt * 64) == 0 && K / (2 * wt) >= 512) wt *= 2;
  const int tiles = (N + 15) / 16;
  if (sm_wt) {
    while (wt < 8 && K % (2 * wt * 64) == 0 && K / (2 * wt) >= 256 && (tiles + 8 / wt - 1) / (8 / wt) < 3 * sm_count()) wt *= 2;
  }
  // warps per block: 8, halved while the grid stays under 2 blocks per SM (hc up 10240 × 320: 80 blocks of 8 warps on 188 SMs) —
  //   HIVE_QWEN_GEMV8_MINW (default 4: hc up 6.7 → 6.2 µs, shared gate|up 10.2 → 8.6 µs at M = 4; 1 and 2 were slower — 2026-10-10) is the floor
  static const int minw = getenv("HIVE_QWEN_GEMV8_MINW") ? std::max(1, std::min(8, atoi(getenv("HIVE_QWEN_GEMV8_MINW")))) : 4;
  int nw = 8;
  while (nw / 2 >= std::max(wt, minw) && (tiles + nw / wt - 1) / (nw / wt) < 2 * sm_count()) nw /= 2;
  const int nt = (M + 7) / 8;
  // 9..32 rows: x is read once per row tile of N per K part (x traffic = 2·M/16 bytes per weight byte: 4× the weights at 32 rows), so more
  //   tiles per block share it through L1 — HIVE_QWEN_GEMV8_NWB warps per block (8 or 16); the per-tile arithmetic is unchanged
  static const int nwb = getenv("HIVE_QWEN_GEMV8_NWB") ? (atoi(getenv("HIVE_QWEN_GEMV8_NWB")) >= 16 ? 16 : 8) : 8;
  if (fmt >= 2 && nt >= 2 && nt <= 4 && nwb == 16 && (tiles + 16 / wt - 1) / (16 / wt) >= sm_count()) nw = 16;
  // 9..32 rows: LEAN instances (2 blocks per SM, 128 registers instead of 181 / 155 — one block per SM left too few loads in flight);
  //   HIVE_QWEN_GEMV8_LEAN=0 restores the old instances. bench_fn_gemv 2026-10-10: gdn_in 16 rows 41.0 → 35.0 us, 32 rows 55.6 → 46.7,
  //   lm_head 449 → 408 / 608 → 488 us; same arithmetic and order (only the weight batch in flight changes)
  static const bool lean = !(getenv("HIVE_QWEN_GEMV8_LEAN") && strcmp(getenv("HIVE_QWEN_GEMV8_LEAN"), "0") == 0);
  const int tpb = nw / wt, blocks = (tiles + tpb - 1) / tpb;
  auto go = [&](auto kern) { launch_pdl(kern, dim3(blocks), dim3(32 * nw), 0, st, W, S, gs, x, ldx, M, N, K, wt, y, ldy, yf, 1, (float*)nullptr); };
  if (fmt == 1) {
    if (nt == 1) lean ? go(gemv8_kernel<1, 1, 8, true>) : go(gemv8_kernel<1, 1>);
    else if (nt == 2) lean ? go(gemv8_kernel<1, 2, 8, true>) : go(gemv8_kernel<1, 2>);
    else if (nt == 3) lean ? go(gemv8_kernel<1, 3, 8, true>) : go(gemv8_kernel<1, 3>);
    else if (nt == 4) lean ? go(gemv8_kernel<1, 4, 8, true>) : go(gemv8_kernel<1, 4>);
    else if (nt == 5) lean ? go(gemv8_kernel<1, 5, 8, true>) : go(gemv8_kernel<1, 5>);
    else go(gemv8_kernel<1, 8>);
  } else if (fmt == 3) {   // MXFP8 (checkpoint or 1-step BF16->MXFP8 dense projections): full NT specialization incl. nt=3 and nt=5
    if (nt == 1) lean ? go(gemv8_kernel<3, 1, 8, true>) : go(gemv8_kernel<3, 1>);
    else if (nt == 2) nw == 16 ? go(gemv8_kernel<3, 2, 16>) : lean ? go(gemv8_kernel<3, 2, 8, true>) : go(gemv8_kernel<3, 2>);
    else if (nt == 3) nw == 16 ? go(gemv8_kernel<3, 3, 16>) : lean ? go(gemv8_kernel<3, 3, 8, true>) : go(gemv8_kernel<3, 3>);
    else if (nt == 4) nw == 16 ? go(gemv8_kernel<3, 4, 16>) : lean ? go(gemv8_kernel<3, 4, 8, true>) : go(gemv8_kernel<3, 4>);
    else if (nt == 5) lean ? go(gemv8_kernel<3, 5, 8, true>) : go(gemv8_kernel<3, 5>);
    else lean ? go(gemv8_kernel<3, 8, 8, true>) : go(gemv8_kernel<3, 8>);
  } else {
    if (nt == 1) lean ? go(gemv8_kernel<2, 1, 8, true>) : go(gemv8_kernel<2, 1>);
    else if (nt == 2) nw == 16 ? go(gemv8_kernel<2, 2, 16>) : lean ? go(gemv8_kernel<2, 2, 8, true>) : go(gemv8_kernel<2, 2>);
    else if (nt == 3) nw == 16 ? go(gemv8_kernel<2, 3, 16>) : lean ? go(gemv8_kernel<2, 3, 8, true>) : go(gemv8_kernel<2, 3>);
    else if (nt == 4) nw == 16 ? go(gemv8_kernel<2, 4, 16>) : lean ? go(gemv8_kernel<2, 4, 8, true>) : go(gemv8_kernel<2, 4>);
    else if (nt == 5) lean ? go(gemv8_kernel<2, 5, 8, true>) : go(gemv8_kernel<2, 5>);
    else lean ? go(gemv8_kernel<2, 8, 8, true>) : go(gemv8_kernel<2, 8>);
  }
  CUDA_CHECK(cudaGetLastError());
}
void fn_dequant8(const uint8_t* q, const float* s, int fmt, int gs, int N, int K, __nv_bfloat16* w, cudaStream_t st) {
  HIVE_CHECK(K % 4 == 0 && gs % 4 == 0, "fn_dequant8 shape");
  const size_t n4 = (size_t)N * K / 4;
  const unsigned blocks = (unsigned)((n4 + 255) / 256);
  if (fmt == 1) dequant8_kernel<1><<<blocks, 256, 0, st>>>(q, s, gs, N, K, w);
  else if (fmt == 3) dequant8_kernel<3><<<blocks, 256, 0, st>>>(q, s, gs, N, K, w);
  else dequant8_kernel<2><<<blocks, 256, 0, st>>>(q, s, gs, N, K, w);
  CUDA_CHECK(cudaGetLastError());
}
// split-K 8-bit GEMV with the fn_gemv epilogues (the hyper-connection down projection, 324 × 10240: few row tiles, a long K)
int fn_gemv8_split_parts(int N, int K, int gs) {
  const Split sp = fn_split(N, K);
  int ks = sp.ks;
  while (ks > 1 && ((K / ks) % 64 || (K / ks) % gs)) ks /= 2;
  return ks;
}
void fn_gemv8_epi(const uint8_t* W, const float* S, int fmt, int gs, int N, int K, const bf16* x, int ldx, int M, const FnEpi& e, float* ws, cudaStream_t st) {
  const int ks = fn_gemv8_split_parts(N, K, gs);
  HIVE_CHECK(ks >= 1 && M >= 1 && M <= 64 && K % 64 == 0 && ldx % 8 == 0 && (e.mode == 2 || e.mode == 3), "fn_gemv8_epi: shape");
  int wt = 1;
  while (wt < 8 && (K / ks) % (2 * wt * 64) == 0 && (K / ks) / (2 * wt) >= 256) wt *= 2;
  const int nw = 8, tpb = nw / wt, tiles = (N + 15) / 16, blocks = (tiles + tpb - 1) / tpb * ks;
  auto go = [&](auto kern) { launch_pdl(kern, dim3(blocks), dim3(32 * nw), 0, st, W, S, gs, x, ldx, M, N, K, wt, (bf16*)nullptr, 0, (float*)nullptr, ks, ws); };
  const int nt = (M + 7) / 8;
  if (fmt == 1) {
    if (nt == 1) go(gemv8_kernel<1, 1>); else if (nt == 2) go(gemv8_kernel<1, 2>); else if (nt <= 4) go(gemv8_kernel<1, 4>); else go(gemv8_kernel<1, 8>);
  } else if (fmt == 3) {
    if (nt == 1) go(gemv8_kernel<3, 1>); else if (nt == 2) go(gemv8_kernel<3, 2>); else if (nt <= 4) go(gemv8_kernel<3, 4>); else go(gemv8_kernel<3, 8>);
  } else {
    if (nt == 1) go(gemv8_kernel<2, 1>); else if (nt == 2) go(gemv8_kernel<2, 2>); else if (nt <= 4) go(gemv8_kernel<2, 4>); else go(gemv8_kernel<2, 8>);
  }
  const int items = e.mode == 2 ? M * N : M * (e.nr + e.I);
  launch_pdl(fn_gemv_reduce_epi, dim3((items + 255) / 256), dim3(256), 0, st, ws, ks, M, N, e);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ uint32_t qh_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void qh_cp_async16_pred(void* smem_ptr, const void* glob_ptr, bool pred) {
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(qh_smem_u32(smem_ptr)), "l"(glob_ptr), "r"(src_sz));
}
__device__ __forceinline__ void qh_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void qh_cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void qh_ldmatrix_x4_b16(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(qh_smem_u32(p)));
}
__device__ __forceinline__ uint32_t qh_int8x2_to_bf16x2_u32(uint32_t two_bytes) {
  const float f0 = static_cast<float>(static_cast<int8_t>(two_bytes & 0xFFu));
  const float f1 = static_cast<float>(static_cast<int8_t>((two_bytes >> 8) & 0xFFu));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ __half2 qh_fp4x2_to_half2(uint8_t byte) {
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  return *reinterpret_cast<const __half2*>(&hr);
}
__device__ __forceinline__ uint8_t qh_f32_to_e2m1(float v) {
  const uint8_t sign = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  uint8_t mag = 0u;
  if (a >= 5.0f) mag = 7u;
  else if (a >= 3.5f) mag = 6u;
  else if (a >= 2.5f) mag = 5u;
  else if (a >= 1.75f) mag = 4u;
  else if (a >= 1.25f) mag = 3u;
  else if (a >= 0.75f) mag = 2u;
  else if (a >= 0.25f) mag = 1u;
  return static_cast<uint8_t>(sign | mag);
}

// 1-warp/row 512B-coalesced SM120 INT8 (gs=128) lm_head GEMV for M <= 3.
template <int M_TILE>
__global__ void __launch_bounds__(128, 4)
qwen_gemv_int8_head_1wpr_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                           int N, int K, const bf16* __restrict__ x, int m_cnt, float* __restrict__ out) {
  pdl_wait();
  extern __shared__ __align__(16) uint4 sX4[];
  const int K8 = K >> 3;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int m = 0; m < m_cnt; ++m) {
    const uint4* xsrc = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
    uint4* xdst = sX4 + (int64_t)m * K8;
    for (int i = tid; i < K8; i += 128) xdst[i] = __ldg(xsrc + i);
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int nb16 = K >> 4;
  const int ng = K >> 7;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
  const float* s_row = S + (int64_t)row * ng;

  float acc[M_TILE];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

#pragma unroll 2
  for (int b16 = lane; b16 < nb16; b16 += 32) {
    const uint4 qw = ld_stream(w_u4 + b16);
    const float sc = __ldg(s_row + (b16 >> 3));
    const uint32_t u[4] = {qw.x, qw.y, qw.z, qw.w};
    const int k8_base = b16 << 1;

    const float w00 = (float)(int8_t)(u[0] & 0xFFu),       w01 = (float)(int8_t)((u[0] >> 8) & 0xFFu);
    const float w02 = (float)(int8_t)((u[0] >> 16) & 0xFFu), w03 = (float)(int8_t)(u[0] >> 24);
    const float w04 = (float)(int8_t)(u[1] & 0xFFu),       w05 = (float)(int8_t)((u[1] >> 8) & 0xFFu);
    const float w06 = (float)(int8_t)((u[1] >> 16) & 0xFFu), w07 = (float)(int8_t)(u[1] >> 24);

    const float w10 = (float)(int8_t)(u[2] & 0xFFu),       w11 = (float)(int8_t)((u[2] >> 8) & 0xFFu);
    const float w12 = (float)(int8_t)((u[2] >> 16) & 0xFFu), w13 = (float)(int8_t)(u[2] >> 24);
    const float w14 = (float)(int8_t)(u[3] & 0xFFu),       w15 = (float)(int8_t)((u[3] >> 8) & 0xFFu);
    const float w16 = (float)(int8_t)((u[3] >> 16) & 0xFFu), w17 = (float)(int8_t)(u[3] >> 24);

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      if (m < m_cnt) {
        const uint4 xv0 = sX4[(int64_t)m * K8 + k8_base];
        const uint4 xv1 = sX4[(int64_t)m * K8 + k8_base + 1];
        float d = w00 * __uint_as_float(xv0.x << 16);
        d = fmaf(w01, __uint_as_float(xv0.x & 0xFFFF0000u), d);
        d = fmaf(w02, __uint_as_float(xv0.y << 16), d);
        d = fmaf(w03, __uint_as_float(xv0.y & 0xFFFF0000u), d);
        d = fmaf(w04, __uint_as_float(xv0.z << 16), d);
        d = fmaf(w05, __uint_as_float(xv0.z & 0xFFFF0000u), d);
        d = fmaf(w06, __uint_as_float(xv0.w << 16), d);
        d = fmaf(w07, __uint_as_float(xv0.w & 0xFFFF0000u), d);
        d = fmaf(w10, __uint_as_float(xv1.x << 16), d);
        d = fmaf(w11, __uint_as_float(xv1.x & 0xFFFF0000u), d);
        d = fmaf(w12, __uint_as_float(xv1.y << 16), d);
        d = fmaf(w13, __uint_as_float(xv1.y & 0xFFFF0000u), d);
        d = fmaf(w14, __uint_as_float(xv1.z << 16), d);
        d = fmaf(w15, __uint_as_float(xv1.z & 0xFFFF0000u), d);
        d = fmaf(w16, __uint_as_float(xv1.w << 16), d);
        d = fmaf(w17, __uint_as_float(xv1.w & 0xFFFF0000u), d);
        acc[m] = fmaf(d, sc, acc[m]);
      }
    }
  }

  pdl_trigger();
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) out[(int64_t)m * N + row] = v;
    }
  }
}

// High-occupancy SM120 cp.async + ldmatrix BF16 Tensor Core INT8 (gs=128) lm_head GEMM for M = 4..64.
template <int M_TILES, int NW, int KS>
__global__ void __launch_bounds__(256)
qwen_gemv_int8_head_cpasync_tc_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                                 int N, int K, const bf16* __restrict__ X, int m_cnt, float* __restrict__ yf) {
  static_assert(NW * KS == 8, "NW * KS must be 8");
  pdl_wait();
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BK = 128;
  constexpr int XS = BK + 8;
  constexpr bool DBL_KS = (KS > 1) && (M_TILES * KS <= 2);
  constexpr int NBUF = DBL_KS ? (2 * KS) : KS;
  __shared__ __align__(128) bf16 sX[NBUF][M_MAX * XS];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw_id = warp / KS;
  const int sl = warp % KS;
  const int n0 = (blockIdx.x * NW + nw_id) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int ng = K >> 7;
  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * K;
  const float* sc_col0 = S + (size_t)min(n0 + 2 * q, N - 1) * ng;
  const float* sc_col1 = S + (size_t)min(n0 + 2 * q + 1, N - 1) * ng;

  float acc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

  const int lm_r = lane & 15;
  const int lm_c = (lane >> 4) * 8;
  const int k_tiles = ng;

  auto mma_half64 = [&](const bf16* sxb, uint4 wv, int kc_base, float (&g_acc)[M_TILES][4]) {
#pragma unroll
    for (int sq = 0; sq < 4; ++sq) {
      const int src_lane = (r << 2) | sq;
      const uint32_t wx = __shfl_sync(0xffffffffu, wv.x, src_lane);
      const uint32_t wy = __shfl_sync(0xffffffffu, wv.y, src_lane);
      const uint32_t wz = __shfl_sync(0xffffffffu, wv.z, src_lane);
      const uint32_t ww = __shfl_sync(0xffffffffu, wv.w, src_lane);
      const uint32_t p_lo = ((q & 2) ? wy : wx) >> ((q & 1) * 16);
      const uint32_t p_hi = ((q & 2) ? ww : wz) >> ((q & 1) * 16);
      const uint32_t b0 = qh_int8x2_to_bf16x2_u32(p_lo);
      const uint32_t b1 = qh_int8x2_to_bf16x2_u32(p_hi);
      const int kc = kc_base + sq * 16;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint32_t a[4];
        qh_ldmatrix_x4_b16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
        mma_bf16(g_acc[mt], a[0], a[1], a[2], a[3], b0, b1);
      }
    }
  };

  auto compute_tile = [&](const bf16* sxb, uint4 w_lo, uint4 w_hi, float sc0, float sc1) {
    float g_acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) g_acc[mt][0] = g_acc[mt][1] = g_acc[mt][2] = g_acc[mt][3] = 0.f;
    mma_half64(sxb, w_lo, 0, g_acc);
    mma_half64(sxb, w_hi, 64, g_acc);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      acc[mt][0] = fmaf(g_acc[mt][0], sc0, acc[mt][0]);
      acc[mt][1] = fmaf(g_acc[mt][1], sc1, acc[mt][1]);
      acc[mt][2] = fmaf(g_acc[mt][2], sc0, acc[mt][2]);
      acc[mt][3] = fmaf(g_acc[mt][3], sc1, acc[mt][3]);
    }
  };

  if constexpr (DBL_KS) {
    auto issue_stage = [&](int stg, int kt0) {
      const int rem = min(KS, k_tiles - kt0);
      const int base_slot = stg * KS;
      for (int idx = tid; idx < rem * M_MAX * 16; idx += 256) {
        const int st_i = idx / (M_MAX * 16);
        const int rem2 = idx - st_i * (M_MAX * 16);
        const int m = rem2 >> 4;
        const int c8 = (rem2 & 15) << 3;
        qh_cp_async16_pred(sX[base_slot + st_i] + m * XS + c8,
                           X + (size_t)(m < m_cnt ? m : 0) * K + ((kt0 + st_i) << 7) + c8,
                           m < m_cnt);
      }
      qh_cp_async_commit();
    };
    if (k_tiles > 0) {
      issue_stage(0, 0);
      uint4 wlo_cur = make_uint4(0u, 0u, 0u, 0u), whi_cur = make_uint4(0u, 0u, 0u, 0u);
      float sc0_cur = 0.f, sc1_cur = 0.f;
      if (sl < min(KS, k_tiles)) {
        wlo_cur = ld_stream(wr + (size_t)sl * 128 + q * 16);
        whi_cur = ld_stream(wr + (size_t)sl * 128 + 64 + q * 16);
        sc0_cur = __ldg(sc_col0 + sl);
        sc1_cur = __ldg(sc_col1 + sl);
      }
      qh_cp_async_wait<0>();
      __syncthreads();

      for (int kt0 = 0, step = 0; kt0 < k_tiles; kt0 += KS, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int rem = min(KS, k_tiles - kt0);
        uint4 wlo_nxt = make_uint4(0u, 0u, 0u, 0u), whi_nxt = make_uint4(0u, 0u, 0u, 0u);
        float sc0_nxt = 0.f, sc1_nxt = 0.f;
        if (kt0 + KS < k_tiles) {
          const int kt_nxt = kt0 + KS;
          issue_stage(nxt, kt_nxt);
          if (sl < min(KS, k_tiles - kt_nxt)) {
            const int my_kt = kt_nxt + sl;
            wlo_nxt = ld_stream(wr + (size_t)my_kt * 128 + q * 16);
            whi_nxt = ld_stream(wr + (size_t)my_kt * 128 + 64 + q * 16);
            sc0_nxt = __ldg(sc_col0 + my_kt);
            sc1_nxt = __ldg(sc_col1 + my_kt);
          }
        }
        if (sl < rem) compute_tile(sX[cur * KS + sl], wlo_cur, whi_cur, sc0_cur, sc1_cur);
        if (kt0 + KS < k_tiles) {
          qh_cp_async_wait<0>();
          __syncthreads();
          wlo_cur = wlo_nxt;
          whi_cur = whi_nxt;
          sc0_cur = sc0_nxt;
          sc1_cur = sc1_nxt;
        }
      }
      __syncthreads();
    }
  } else {
    for (int kt0 = 0; kt0 < k_tiles; kt0 += KS) {
      const int rem = min(KS, k_tiles - kt0);
      for (int idx = tid; idx < rem * M_MAX * 16; idx += 256) {
        const int st_i = idx / (M_MAX * 16);
        const int rem2 = idx - st_i * (M_MAX * 16);
        const int m = rem2 >> 4;
        const int c8 = (rem2 & 15) << 3;
        qh_cp_async16_pred(sX[st_i] + m * XS + c8,
                           X + (size_t)(m < m_cnt ? m : 0) * K + ((kt0 + st_i) << 7) + c8,
                           m < m_cnt);
      }
      qh_cp_async_commit();
      uint4 wlo = make_uint4(0u, 0u, 0u, 0u), whi = make_uint4(0u, 0u, 0u, 0u);
      float sc0 = 0.f, sc1 = 0.f;
      if (sl < rem) {
        const int my_kt = kt0 + sl;
        wlo = ld_stream(wr + (size_t)my_kt * 128 + q * 16);
        whi = ld_stream(wr + (size_t)my_kt * 128 + 64 + q * 16);
        sc0 = __ldg(sc_col0 + my_kt);
        sc1 = __ldg(sc_col1 + my_kt);
      }
      qh_cp_async_wait<0>();
      __syncthreads();
      if (sl < rem) compute_tile(sX[sl], wlo, whi, sc0, sc1);
      __syncthreads();
    }
  }

  float* red = reinterpret_cast<float*>(&sX[0][0]);
  if (sl > 0) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m0 = mt * 16 + r, m1 = m0 + 8;
      const int base = (nw_id * (KS - 1) + (sl - 1)) * M_MAX * 8;
      red[base + m0 * 8 + 2 * q] = acc[mt][0];
      red[base + m0 * 8 + 2 * q + 1] = acc[mt][1];
      red[base + m1 * 8 + 2 * q] = acc[mt][2];
      red[base + m1 * 8 + 2 * q + 1] = acc[mt][3];
    }
  }
  pdl_trigger();
  __syncthreads();
  if (sl == 0) {
    const int c0 = n0 + 2 * q;
    if (c0 < N) {
      const bool pair_ok = (c0 + 1 < N) && ((N & 1) == 0);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + r, m1 = m0 + 8;
        float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
        for (int s_i = 1; s_i < KS; ++s_i) {
          const int base = (nw_id * (KS - 1) + (s_i - 1)) * M_MAX * 8;
          v0 += red[base + m0 * 8 + 2 * q];
          v1 += red[base + m0 * 8 + 2 * q + 1];
          v2 += red[base + m1 * 8 + 2 * q];
          v3 += red[base + m1 * 8 + 2 * q + 1];
        }
        if (m0 < m_cnt) {
          if (pair_ok) *reinterpret_cast<float2*>(yf + (size_t)m0 * N + c0) = make_float2(v0, v1);
          else { yf[(size_t)m0 * N + c0] = v0; if (c0 + 1 < N) yf[(size_t)m0 * N + c0 + 1] = v1; }
        }
        if (m1 < m_cnt) {
          if (pair_ok) *reinterpret_cast<float2*>(yf + (size_t)m1 * N + c0) = make_float2(v2, v3);
          else { yf[(size_t)m1 * N + c0] = v2; if (c0 + 1 < N) yf[(size_t)m1 * N + c0 + 1] = v3; }
        }
      }
    }
  }
}

__global__ void qwen_quant_fp4_head_k(const bf16* __restrict__ w, int N, int K,
                                      uint8_t* __restrict__ q_out, bf16* __restrict__ s_out) {
  const int ng = K >> 5;
  const int64_t gidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total_g = (int64_t)N * ng;
  if (gidx >= total_g) return;
  const int row = (int)(gidx / ng);
  const int g = (int)(gidx - (int64_t)row * ng);
  const bf16* src = w + (int64_t)row * K + (g << 5);

  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    vals[i] = __bfloat162float(src[i]);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  const bf16 sc_bf = __float2bfloat16(amax * (1.0f / 6.0f));
  s_out[gidx] = sc_bf;
  const float sc = __bfloat162float(sc_bf);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

  uint8_t* dst = q_out + (int64_t)row * (K >> 1) + (g << 4);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint8_t lo = qh_f32_to_e2m1(vals[i * 2] * inv);
    const uint8_t hi = qh_f32_to_e2m1(vals[i * 2 + 1] * inv);
    dst[i] = static_cast<uint8_t>(lo | (hi << 4));
  }
}

// SM120 4-bit E2M1 + BF16 scale (gs=32) draft-head GEMV: 1wpr x 4 warps/CTA, 512B coalesced uint4 + HW FP4.
template <int M_TILE, bool OUT_F32>
__global__ void __launch_bounds__(128, M_TILE <= 4 ? 6 : 3)
qwen_gemv_fp4_head_k(const uint8_t* __restrict__ W, const bf16* __restrict__ S,
                     int N, int K, const bf16* __restrict__ x, int m_cnt,
                     bf16* __restrict__ out_bf, float* __restrict__ out_f32) {
  pdl_wait();
  extern __shared__ __align__(16) uint4 sX4[];
  const int K8 = K >> 3;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int m = 0; m < m_cnt; ++m) {
    const uint4* xsrc = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
    uint4* xdst = sX4 + (int64_t)m * K8;
    for (int i = tid; i < K8; i += 128) xdst[i] = __ldg(xsrc + i);
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int nb = K >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (int64_t)row * (K >> 1));
  const bf16* s_row = S + (int64_t)row * nb;

  float acc[M_TILE];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

#pragma unroll 2
  for (int b = lane; b < nb; b += 32) {
    const uint4 qw = ld_stream(w_u4 + b);
    const float sc = __bfloat162float(__ldg(s_row + b));
    const uint32_t u[4] = {qw.x, qw.y, qw.z, qw.w};
    const int k8_base = b << 2;
    float d_acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) d_acc[m] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __half22float2(qh_fp4x2_to_half2((uint8_t)(u[j] & 0xFFu)));
      const float2 f1 = __half22float2(qh_fp4x2_to_half2((uint8_t)((u[j] >> 8) & 0xFFu)));
      const float2 f2 = __half22float2(qh_fp4x2_to_half2((uint8_t)((u[j] >> 16) & 0xFFu)));
      const float2 f3 = __half22float2(qh_fp4x2_to_half2((uint8_t)(u[j] >> 24)));
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        if (m < m_cnt) {
          const uint4 xv = sX4[(int64_t)m * K8 + k8_base + j];
          float d = f0.x * __uint_as_float(xv.x << 16);
          d = fmaf(f0.y, __uint_as_float(xv.x & 0xFFFF0000u), d);
          d = fmaf(f1.x, __uint_as_float(xv.y << 16), d);
          d = fmaf(f1.y, __uint_as_float(xv.y & 0xFFFF0000u), d);
          d = fmaf(f2.x, __uint_as_float(xv.z << 16), d);
          d = fmaf(f2.y, __uint_as_float(xv.z & 0xFFFF0000u), d);
          d = fmaf(f3.x, __uint_as_float(xv.w << 16), d);
          d = fmaf(f3.y, __uint_as_float(xv.w & 0xFFFF0000u), d);
          d_acc[m] += d;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      if (m < m_cnt) acc[m] = fmaf(d_acc[m], sc, acc[m]);
    }
  }

  pdl_trigger();
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    if (m < m_cnt) {
      float v = acc[m];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
      if (lane == 0) {
        if constexpr (OUT_F32) out_f32[(int64_t)m * N + row] = v;
        else out_bf[(int64_t)m * N + row] = __float2bfloat16(v);
      }
    }
  }
}

}  // namespace

void fn_gemv8_head(const uint8_t* W, const float* S, int N, int K, const bf16* x, int M, float* yf, cudaStream_t st) {
  if (M <= 0 || N <= 0) return;
  HIVE_CHECK((K % 256) == 0 && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0),
             "fn_gemv8_head: requires K % 256 == 0 and 16B-aligned W/x");
  static const int simt_max_m = [] {
    const char* v = getenv("HIVE_QWEN_INT8_HEAD_SIMT_M");
    return (v && *v) ? atoi(v) : 3;
  }();
  static const int tc_min_m = [] {
    const char* v = getenv("HIVE_QWEN_INT8_HEAD_TC_M");
    return (v && *v) ? atoi(v) : 12;
  }();
  if (M <= simt_max_m && M <= 3) {
    const int grid = (N + 3) >> 2;
    const size_t smem = (size_t)M * K * sizeof(bf16);
    if (M == 1) launch_pdl(qwen_gemv_int8_head_1wpr_k<1>, dim3(grid), dim3(128), smem, st, W, S, N, K, x, 1, yf);
    else if (M == 2) launch_pdl(qwen_gemv_int8_head_1wpr_k<2>, dim3(grid), dim3(128), smem, st, W, S, N, K, x, 2, yf);
    else launch_pdl(qwen_gemv_int8_head_1wpr_k<3>, dim3(grid), dim3(128), smem, st, W, S, N, K, x, 3, yf);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M < tc_min_m && fn_gemv8_ok(N, K, 128, M)) {
    fn_gemv8(W, S, 2, 128, N, K, x, K, M, nullptr, N, st, yf);
    return;
  }
  const int g32 = (N + 31) >> 5;
  for (int m0 = 0; m0 < M; m0 += 64) {
    const int mc = std::min(64, M - m0);
    const bf16* xm = x + (size_t)m0 * K;
    float* ym = yf + (size_t)m0 * N;
    if (mc <= 16) launch_pdl(qwen_gemv_int8_head_cpasync_tc_k<1, 4, 2>, dim3(g32), dim3(256), 0, st, W, S, N, K, xm, mc, ym);
    else if (mc <= 32) launch_pdl(qwen_gemv_int8_head_cpasync_tc_k<2, 4, 2>, dim3(g32), dim3(256), 0, st, W, S, N, K, xm, mc, ym);
    else launch_pdl(qwen_gemv_int8_head_cpasync_tc_k<4, 4, 2>, dim3(g32), dim3(256), 0, st, W, S, N, K, xm, mc, ym);
  }
  CUDA_CHECK(cudaGetLastError());
}

void fn_quant_fp4_head(const bf16* w, int N, int K, uint8_t* q, bf16* s, cudaStream_t st) {
  HIVE_CHECK(N > 0 && K > 0 && (K % 256) == 0, "fn_quant_fp4_head: K must be divisible by 256");
  const int64_t total_g = (int64_t)N * (K >> 5);
  const int blocks = (int)((total_g + 255) / 256);
  qwen_quant_fp4_head_k<<<blocks, 256, 0, st>>>(w, N, K, q, s);
  CUDA_CHECK(cudaGetLastError());
}

void fn_gemv_fp4_head(const uint8_t* q, const bf16* s, int N, int K, const bf16* x, int M,
                      bf16* y, float* yf, cudaStream_t st) {
  if (M <= 0 || N <= 0) return;
  HIVE_CHECK((K % 256) == 0 && ((reinterpret_cast<uintptr_t>(q) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0),
             "fn_gemv_fp4_head: requires K % 256 == 0 and 16B-aligned q/x");
  const int grid = (N + 3) >> 2;
  const bool out_f32 = (yf != nullptr);
  for (int m0 = 0; m0 < M; ) {
    const int rem = M - m0;
    const bf16* xm = x + (int64_t)m0 * K;
    bf16* yb = y ? y + (int64_t)m0 * N : nullptr;
    float* yfm = yf ? yf + (int64_t)m0 * N : nullptr;
    if (rem == 1) {
      const size_t smem = (size_t)K * sizeof(bf16);
      if (out_f32) launch_pdl(qwen_gemv_fp4_head_k<1, true>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, 1, yb, yfm);
      else launch_pdl(qwen_gemv_fp4_head_k<1, false>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, 1, yb, yfm);
      m0 += 1;
    } else if (rem == 2) {
      const size_t smem = (size_t)2 * K * sizeof(bf16);
      if (out_f32) launch_pdl(qwen_gemv_fp4_head_k<2, true>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, 2, yb, yfm);
      else launch_pdl(qwen_gemv_fp4_head_k<2, false>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, 2, yb, yfm);
      m0 += 2;
    } else if (rem <= 4) {
      const int mc = rem;
      const size_t smem = (size_t)mc * K * sizeof(bf16);
      if (out_f32) launch_pdl(qwen_gemv_fp4_head_k<4, true>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, mc, yb, yfm);
      else launch_pdl(qwen_gemv_fp4_head_k<4, false>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, mc, yb, yfm);
      m0 += mc;
    } else {
      const int mc = std::min(8, rem);
      const size_t smem = (size_t)mc * K * sizeof(bf16);
      if (out_f32) launch_pdl(qwen_gemv_fp4_head_k<8, true>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, mc, yb, yfm);
      else launch_pdl(qwen_gemv_fp4_head_k<8, false>, dim3(grid), dim3(128), smem, st, q, s, N, K, xm, mc, yb, yfm);
      m0 += mc;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::qwen
