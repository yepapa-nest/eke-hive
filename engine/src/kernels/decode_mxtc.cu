// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// HIVE_DECODE_MXTC — SM120 native MXFP8 tensor-core decode GEMV (M <= 16).
//   Warp-persistent cp.async 128B (L2 cache line) 4-stage weight ring with bank-conflict-free swizzle:
//   - No M*K activation SMEM (constant 16.5 KB/CTA for NM=1, 33 KB/CTA for NM=2 -> full SM occupancy at M=1..16)
//   - Uses mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//   - Plain cp.async.cg 16B / cp.async.ca 4B (no cache hints: sm_120a driver 580 safe)
//   - For QB, MMA output pair (d0, d1) in lane (r, q) is directly columns (n0+2q, n0+2q+1) = exact RoPE pair in registers.
#include <cuda_fp8.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "hive/decode_mxtc.h"
#include "hive/kernels.h"
#include "hive/warp_reduce.cuh"

namespace hive::k {

namespace {

constexpr int MX_WARPS = 4;          // 128 threads/CTA
constexpr int MX_THREADS = MX_WARPS * 32;
constexpr int MX_S = 4;              // cp.async pipeline stages (3 in flight)
constexpr int MX_WSTAGE = 64;        // 8 rows x 128 B = 64 uint4 per matrix per stage
constexpr int MX_SSTAGE = 8;         // 8 rows x 4 scale bytes = 8 uint32_t per matrix per stage

enum MxEpi { MX_PLAIN = 0, MX_QA = 1, MX_QB = 2, MX_W13 = 3, MX_W2 = 4, MX_WO = 5, MX_WO_F32 = 6 };

struct MxArgs {
  const uint8_t *aq, *as;            // quantized activations [M, K] e4m3 + [M, K/32] ue8m0
  const uint8_t *B, *sb, *B2, *sb2;  // weights [N, K] e4m3 + [N, K/32] ue8m0 (W13: B=w1, B2=w3)
  int M, K, N;
  const uint8_t *lo, *exact;
  const bf16* input; int lda, ldc; const int32_t* weight_rows;  // weight-only input / output views
  bf16* out;                         // PLAIN: C, QA: qr, QB: q, W13: y
  float* out_f;                      // W2: acc
  bf16* out2; const bf16* norm_w; float eps; int* counter;              // QA tail
  int D, rd; const float2* freqs; const int32_t* pos; int pos_stride;   // QB RoPE
  float limit;                                                          // W13 SwiGLU clamp
};

__device__ __forceinline__ uint32_t mx_su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mx_cp16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(mx_su32(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void mx_cp4(void* s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(mx_su32(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void mx_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void mx_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma_mxtc_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb) {
  const uint16_t zero = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(zero), "h"(zero), "r"(sfb), "h"(zero), "h"(zero));
}

__device__ __forceinline__ bool mx_last_block(int* counter, int* flag_smem) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) *flag_smem = (atomicAdd(counter, 1) == (int)gridDim.x - 1);
  __syncthreads();
  const bool last = *flag_smem != 0;
  if (last) { __threadfence(); if (threadIdx.x == 0) *counter = 0; }
  return last;
}

__device__ __forceinline__ void mx_rmsnorm_row_128(const bf16* __restrict__ x, const bf16* __restrict__ w, float eps, int N, bf16* __restrict__ out,
                                                   float* red) {
  float ss = 0.f;
  for (int i = threadIdx.x; i < N; i += MX_THREADS) { float v = bf2f(x[i]); ss += v * v; }
  ss = hive::cu::warp_allreduce(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
    for (int i = 0; i < MX_WARPS; ++i) t += red[i];
    red[0] = rsqrtf(t / (float)N + eps);
  }
  __syncthreads();
  const float rs = red[0];
  for (int i = threadIdx.x; i < N; i += MX_THREADS) out[i] = f2bf(bf2f(w[i]) * (bf2f(x[i]) * rs));
  __syncthreads();
}

__device__ __forceinline__ float mx_e4m3(uint8_t b) { __nv_fp8_e4m3 v; v.__x = b; return float(v); }

// Four adjacent lanes own eight values each of one activation row's 32-column block. Quantize the high part and its residual
// with power-of-two scales; explicitly check reconstruction before using either part. No approximation escapes this check.
__device__ __forceinline__ bool mx_split(const bf16* x, bool live, uint32_t (&hi)[2], uint32_t (&lo)[2], uint32_t& sh, uint32_t& sl) {
  const int q = threadIdx.x & 3;
  float v[8]; int exp = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = live ? bf2f(x[q * 8 + i]) : 0.f;
    exp = max(exp, int((__float_as_uint(v[i]) >> 23) & 255));
  }
  exp = max(exp, __shfl_xor_sync(0xffffffffu, exp, 1));
  exp = max(exp, __shfl_xor_sync(0xffffffffu, exp, 2));
  sh = max(4, min(254, exp - 7)); sl = sh - 4;
  hi[0] = hi[1] = lo[0] = lo[1] = 0;
  bool exact = true;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint8_t h = __nv_cvt_float_to_fp8(scalbnf(v[i], 127 - int(sh)), __NV_SATFINITE, __NV_E4M3);
    const float hv = scalbnf(mx_e4m3(h), int(sh) - 127);
    const uint8_t l = __nv_cvt_float_to_fp8(scalbnf(v[i] - hv, 127 - int(sl)), __NV_SATFINITE, __NV_E4M3);
    const float lv = scalbnf(mx_e4m3(l), int(sl) - 127);
    exact = exact && isfinite(v[i]) && (v[i] == hv + lv);
    hi[i / 4] |= uint32_t(h) << (8 * (i % 4));
    lo[i / 4] |= uint32_t(l) << (8 * (i % 4));
  }
  return exact;
}

// Split once per projection input, rather than repeating conversions for every output tile. Four lanes per block, like act_quant_fp8_vec4.
__global__ void mx_pack_bf16(const bf16* x, int lda, int M, int K, uint8_t* hi, uint8_t* lo, uint8_t* scale, uint8_t* exact) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x, block = t / 4, q = t & 3, nb = K / 32;
  const bool live = block < M * nb;
  const int m = live ? block / nb : 0, k = live ? (block % nb) * 32 : 0;
  uint32_t h[2], l[2], sh, sl;
  int ok = mx_split(x + size_t(m) * lda + k, live, h, l, sh, sl);
  ok &= __shfl_xor_sync(0xffffffffu, ok, 1);
  ok &= __shfl_xor_sync(0xffffffffu, ok, 2);
  if (!live) return;
  *reinterpret_cast<uint2*>(hi + size_t(m) * K + k + q * 8) = make_uint2(h[0], h[1]);
  *reinterpret_cast<uint2*>(lo + size_t(m) * K + k + q * 8) = make_uint2(l[0], l[1]);
  if (q == 0) { scale[block] = uint8_t(sh); exact[block] = uint8_t(ok); }
}

__device__ __forceinline__ uint32_t mx_bf_pair(bf16 a, bf16 b) {
  return uint32_t(__bfloat16_as_ushort(a)) | (uint32_t(__bfloat16_as_ushort(b)) << 16);
}
__device__ __forceinline__ uint32_t mx_act_pair(const bf16* x, int k, bool live) {
  return live ? mx_bf_pair(x[k], x[k + 1]) : 0u;
}
__device__ __forceinline__ uint32_t mx_weight_pair(const uint8_t* x, int k, int scale) {
  const float a = scale == 255 ? nanf("") : scalbnf(mx_e4m3(x[k]), scale - 127);
  const float b = scale == 255 ? nanf("") : scalbnf(mx_e4m3(x[k + 1]), scale - 127);
  return mx_bf_pair(f2bf(a), f2bf(b));
}
__device__ __forceinline__ void mx_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int EPI, bool M_GT8>
__global__ void __launch_bounds__(MX_THREADS, 2) mxtc_gemv_kernel(const MxArgs a) {
  constexpr int NM = (EPI == MX_W13) ? 2 : 1;
  constexpr bool WO = EPI == MX_WO || EPI == MX_WO_F32;
  extern __shared__ __align__(16) uint4 mx_sm[];
  __shared__ float red[MX_WARPS];
  __shared__ int flag;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = lane & 3, r = lane >> 2;
  const int M = a.M, K = a.K, N = a.N, nb = K >> 5, nst = K >> 7;
  const int ntiles = N >> 3;  // 8 output columns per tile

  uint4* const wb = mx_sm + (size_t)warp * (MX_S * NM * MX_WSTAGE);
  uint32_t* const sb_sm = reinterpret_cast<uint32_t*>(mx_sm + (size_t)MX_WARPS * MX_S * NM * MX_WSTAGE) + (size_t)warp * (MX_S * NM * MX_SSTAGE);

  const long long nw = (long long)gridDim.x * MX_WARPS, gw = (long long)blockIdx.x * MX_WARPS + warp;
  const int it0 = (int)(gw * ntiles / nw), it1 = (int)((gw + 1) * ntiles / nw);
  const int total_st = (it1 - it0) * nst;

  const bool ha0 = r < M;
  const bool ha1 = M_GT8 && ((r + 8) < M);
  const uint8_t* const a_r0 = a.aq + (size_t)(ha0 ? r : 0) * K + 8 * q;
  const uint8_t* const a_r1 = M_GT8 ? (a.aq + (size_t)(ha1 ? (r + 8) : 0) * K + 8 * q) : nullptr;
  const int sfa_row = r + 8 * (lane & 1);
  const bool have_sfa = sfa_row < M;
  const uint8_t* const sa_row = a.as + (size_t)(have_sfa ? sfa_row : 0) * nb;

  // Swizzle chunk c in 0..7 by XORing bits [2:1] with (r & 3) -> 0 bank conflicts for 64-bit LDS across r=0..3 & r=4..7.
  const int sw_mask = 2 * (r & 3);
  const int sw0 = r * 8 + (q ^ sw_mask);
  const int sw1 = r * 8 + ((4 + q) ^ sw_mask);

  int ic = it0, ist = 0, is = 0;
  auto issue = [&]() {
    if (is < total_st) {
      const int slot = is & (MX_S - 1);
      const int n0 = ic * 8;
      const int wr = WO && a.weight_rows ? a.weight_rows[n0 + r] : n0 + r;
      const int sr = WO && a.weight_rows ? a.weight_rows[n0 + (lane & 7)] : n0 + (lane & 7);
      const size_t row_off = (size_t)wr * K + (size_t)ist * 128;
      const size_t sc_off = (size_t)sr * nb + (size_t)ist * 4;
#pragma unroll
      for (int j = 0; j < NM; ++j) {
        uint4* const dst_w = wb + ((size_t)slot * NM + j) * MX_WSTAGE;
        const uint8_t* const Bm = (j == 0) ? a.B : a.B2;
        const uint8_t* const Sm = (j == 0) ? a.sb : a.sb2;
        mx_cp16(dst_w + sw0, Bm + row_off + (size_t)16 * q);
        mx_cp16(dst_w + sw1, Bm + row_off + 64 + (size_t)16 * q);
        if (lane < 8) mx_cp4(sb_sm + ((size_t)slot * NM + j) * MX_SSTAGE + lane, Sm + sc_off);
      }
      if (++ist == nst) { ist = 0; ++ic; }
    }
    mx_commit();
    ++is;
  };

#pragma unroll
  for (int p = 0; p < MX_S - 1; ++p) issue();

  int s = 0;
  for (int ti = it0; ti < it1; ++ti) {
    float acc[NM][4];
#pragma unroll
    for (int j = 0; j < NM; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int st = 0; st < nst; ++st, ++s) {
      mx_wait<MX_S - 2>();
      __syncwarp();
      issue();

      // Load 4 K-blocks (128B) of activations A from L1/L2 into registers.
      uint32_t av[4][4];
      const uint32_t sfa4 = have_sfa ? __ldg(reinterpret_cast<const uint32_t*>(sa_row + (size_t)st * 4)) : 0x7F7F7F7Fu;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const size_t aoff = (size_t)(st * 4 + u) * 32;
        if (ha0) {
          const uint2 v0 = __ldg(reinterpret_cast<const uint2*>(a_r0 + aoff));
          av[u][0] = v0.x; av[u][2] = v0.y;
        } else {
          av[u][0] = 0u; av[u][2] = 0u;
        }
        if constexpr (M_GT8) {
          if (ha1) {
            const uint2 v1 = __ldg(reinterpret_cast<const uint2*>(a_r1 + aoff));
            av[u][1] = v1.x; av[u][3] = v1.y;
          } else {
            av[u][1] = 0u; av[u][3] = 0u;
          }
        } else {
          av[u][1] = 0u; av[u][3] = 0u;
        }
      }

      const int slot = s & (MX_S - 1);
#pragma unroll
      for (int j = 0; j < NM; ++j) {
        const uint4* const slot_w = wb + ((size_t)slot * NM + j) * MX_WSTAGE;
        const uint32_t sfb4 = sb_sm[((size_t)slot * NM + j) * MX_SSTAGE + r];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int chunk = (2 * u + (q >> 1)) ^ sw_mask;
          const uint2 bv = reinterpret_cast<const uint2*>(slot_w + r * 8 + chunk)[q & 1];
          const uint32_t breg[2] = {bv.x, bv.y};
          const uint32_t sfa = (sfa4 >> (8 * u)) & 0xFFu;
          const uint32_t sfb = (sfb4 >> (8 * u)) & 0xFFu;
          if constexpr (!WO) {
            mma_mxtc_e4m3(acc[j], av[u], breg, sfa, sfb);
          } else {
            const int col = st * 128 + u * 32;
            const bf16* x0 = a.input + size_t(ha0 ? r : 0) * a.lda + col;
            const bf16* x1 = a.input + size_t(ha1 ? r + 8 : 0) * a.lda + col;
            const bool ok0 = !ha0 || a.exact[size_t(r) * nb + col / 32];
            const bool ok1 = !ha1 || a.exact[size_t(r + 8) * nb + col / 32];
            // In this range every finite E4M3 weight times its scale is an exact, normal BF16 value (zero also allowed).
            const bool exact = __all_sync(0xffffffffu, ok0 && ok1 && sfb >= 10 && sfb <= 246);
            if (exact) {
              const uint2 l0 = ha0 ? __ldg(reinterpret_cast<const uint2*>(a.lo + size_t(r) * K + col + q * 8)) : make_uint2(0, 0);
              const uint2 l1 = ha1 ? __ldg(reinterpret_cast<const uint2*>(a.lo + size_t(r + 8) * K + col + q * 8)) : make_uint2(0, 0);
              const uint32_t al[4] = {l0.x, l1.x, l0.y, l1.y};
              mma_mxtc_e4m3(acc[j], av[u], breg, sfa, sfb);
              mma_mxtc_e4m3(acc[j], al, breg, sfa - 4, sfb);
            } else {
              // Unusually wide activation exponent ranges (or extreme weight scales) retain exact W8A16 operands.
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const uint8_t* bw = reinterpret_cast<const uint8_t*>(slot_w + r * 8 + ((2 * u + half) ^ sw_mask));
                const int k = half * 16 + 2 * q;
                const uint32_t ab[4] = {mx_act_pair(x0, k, ha0), mx_act_pair(x1, k, ha1),
                                        mx_act_pair(x0, k + 8, ha0), mx_act_pair(x1, k + 8, ha1)};
                mx_mma_bf16(acc[j], ab, mx_weight_pair(bw, 2 * q, sfb), mx_weight_pair(bw, 2 * q + 8, sfb));
              }
            }
          }
        }
      }
    }

    // Epilogue: lane (r, q) holds cols (n0 + 2q, n0 + 2q + 1) for row r (d0, d1) and row r+8 (d2, d3).
    const int n0 = ti * 8;
    const int c0 = n0 + 2 * q;
    auto store_row = [&](int m, int d_off) {
      if constexpr (WO) {
        if constexpr (EPI == MX_WO_F32) {
          a.out_f[size_t(m) * a.ldc + c0] = acc[0][d_off];
          a.out_f[size_t(m) * a.ldc + c0 + 1] = acc[0][d_off + 1];
        } else {
          a.out[size_t(m) * a.ldc + c0] = f2bf(acc[0][d_off]);
          a.out[size_t(m) * a.ldc + c0 + 1] = f2bf(acc[0][d_off + 1]);
        }
      } else if constexpr (EPI == MX_PLAIN || EPI == MX_QA) {
        a.out[(size_t)m * N + c0] = f2bf(acc[0][d_off]);
        a.out[(size_t)m * N + c0 + 1] = f2bf(acc[0][d_off + 1]);
      } else if constexpr (EPI == MX_W2) {
        a.out_f[(size_t)m * N + c0] = bf2f(f2bf(acc[0][d_off]));
        a.out_f[(size_t)m * N + c0 + 1] = bf2f(f2bf(acc[0][d_off + 1]));
      } else if constexpr (EPI == MX_W13) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          float g = bf2f(f2bf(acc[0][d_off + k])), u = bf2f(f2bf(acc[NM - 1][d_off + k]));
          if (a.limit > 0.f) { u = fminf(fmaxf(u, -a.limit), a.limit); g = fminf(g, a.limit); }
          a.out[(size_t)m * N + c0 + k] = f2bf(g / (1.f + expf(-g)) * u);
        }
      } else if constexpr (EPI == MX_QB) {
        const int dpos = c0 % a.D;
        bf16* qm = a.out + (size_t)m * N;
        if (dpos < a.D - a.rd) {
          qm[c0] = f2bf(acc[0][d_off]);
          qm[c0 + 1] = f2bf(acc[0][d_off + 1]);
        } else {
          const int p = (dpos - (a.D - a.rd)) >> 1;
          const float2 f = a.freqs[(size_t)a.pos[(size_t)m * a.pos_stride] * (a.rd / 2) + p];
          const float x0 = bf2f(f2bf(acc[0][d_off])), x1 = bf2f(f2bf(acc[0][d_off + 1]));
          qm[c0] = f2bf(x0 * f.x - x1 * f.y);
          qm[c0 + 1] = f2bf(x0 * f.y + x1 * f.x);
        }
      }
    };
    if (ha0) store_row(r, 0);
    if constexpr (M_GT8) { if (ha1) store_row(r + 8, 2); }
  }

  mx_wait<0>();
  if constexpr (EPI == MX_QA) {
    if (!mx_last_block(a.counter, &flag)) return;
    for (int m = 0; m < M; ++m) mx_rmsnorm_row_128(a.out + (size_t)m * N, a.norm_w, a.eps, N, a.out2 + (size_t)m * N, red);
  }
  (void)red;
  (void)flag;
}

std::atomic<int> g_mxtc_force{-1};

inline int mxtc_sms() {
  static const int n = [] {
    int dev = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return n;
}

template <int EPI, bool M_GT8>
int mxtc_bps() {
  static const int n = [] {
    constexpr int NM = (EPI == MX_W13) ? 2 : 1;
    const size_t smem = (size_t)MX_WARPS * MX_S * NM * (MX_WSTAGE * 16 + MX_SSTAGE * 4);
    int bps = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, mxtc_gemv_kernel<EPI, M_GT8>, MX_THREADS, smem));
    return bps > 0 ? bps : 1;
  }();
  return n;
}

inline bool mxtc_al(const void* p, size_t a) { return p && (((uintptr_t)p & (a - 1)) == 0); }

inline bool mxtc_ok(const uint8_t* aq, const uint8_t* as, const uint8_t* B, const uint8_t* sb, int M, int K, int N) {
  return M >= 1 && M <= 16 && K >= 128 && (K % 128) == 0 && N >= 8 && (N % 8) == 0 &&
         mxtc_al(aq, 8) && mxtc_al(as, 4) && mxtc_al(B, 16) && mxtc_al(sb, 4);
}

template <int EPI>
void mxtc_launch(const MxArgs& a, cudaStream_t st, const char* what) {
  constexpr int NM = (EPI == MX_W13) ? 2 : 1;
  const size_t smem = (size_t)MX_WARPS * MX_S * NM * (MX_WSTAGE * 16 + MX_SSTAGE * 4);
  const int ntiles = a.N >> 3;
  const int max_blocks = (ntiles + MX_WARPS - 1) / MX_WARPS;
  if (a.M <= 8) {
    const int grid = std::max(1, std::min(max_blocks, mxtc_bps<EPI, false>() * mxtc_sms()));
    mxtc_gemv_kernel<EPI, false><<<grid, MX_THREADS, smem, st>>>(a);
  } else {
    const int grid = std::max(1, std::min(max_blocks, mxtc_bps<EPI, true>() * mxtc_sms()));
    mxtc_gemv_kernel<EPI, true><<<grid, MX_THREADS, smem, st>>>(a);
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("mxtc launch failed: ").append(what).append(": ").append(cudaGetErrorString(e)));
}

}  // namespace

bool decode_mxtc_on() {
  const int f = g_mxtc_force.load(std::memory_order_relaxed);
  if (f >= 0) return f != 0;
  static const bool on = [] {
    const char* v = getenv("HIVE_DECODE_MXTC");
    return !(v && strcmp(v, "0") == 0);
  }();
  return on;
}

void decode_mxtc_force(int f) { g_mxtc_force.store(f, std::memory_order_relaxed); }

bool mxtc_gemv(const uint8_t* aq, const uint8_t* as, const uint8_t* B, const uint8_t* sb, int M, int N, int K, bf16* C, cudaStream_t st) {
  if (!decode_mxtc_on() || !mxtc_ok(aq, as, B, sb, M, K, N)) return false;
  MxArgs a{};
  a.aq = aq; a.as = as; a.B = B; a.sb = sb; a.M = M; a.K = K; a.N = N; a.out = C;
  mxtc_launch<MX_PLAIN>(a, st, "plain");
  return true;
}

bool mxtc_gemv_quantin(const bf16* A, int K, const uint8_t* B, const uint8_t* sb, int M, int N, bf16* C, uint8_t* aq_tmp, uint8_t* as_tmp,
                       cudaStream_t st) {
  if (!decode_mxtc_on() || !mxtc_ok(aq_tmp, as_tmp, B, sb, M, K, N)) return false;
  act_quant_fp8(A, M, K, aq_tmp, as_tmp, st);
  return mxtc_gemv(aq_tmp, as_tmp, B, sb, M, N, K, C, st);
}

size_t mxtc_w8a16_workspace_bytes(int M, int K) {
  return size_t(M) * K * 2 + size_t(M) * (K / 32) * 2;
}

bool mxtc_gemv_bf16in(const bf16* A, int lda, const uint8_t* B, const uint8_t* sb, int M, int N, int K,
                       bf16* C, float* Cf, int ldc, void* scratch, size_t scratch_bytes, cudaStream_t st, const int32_t* weight_rows) {
  if (M < 1 || M > 16 || K < 128 || K % 128 || N < 8 || N % 8 || lda < K || ldc < N ||
      !mxtc_al(A, 2) || !mxtc_al(B, 16) || !mxtc_al(sb, 4) || !mxtc_al(scratch, 8) ||
      scratch_bytes < mxtc_w8a16_workspace_bytes(M, K) || (bool(C) == bool(Cf)) ||
      (C && !mxtc_al(C, 2)) || (Cf && !mxtc_al(Cf, 4)) || (weight_rows && !mxtc_al(weight_rows, 4))) return false;
  MxArgs a{};
  a.input = A; a.lda = lda; a.ldc = ldc; a.weight_rows = weight_rows;
  uint8_t* hi = static_cast<uint8_t*>(scratch);
  uint8_t* lo = hi + size_t(M) * K;
  uint8_t* scale = lo + size_t(M) * K;
  uint8_t* exact = scale + size_t(M) * (K / 32);
  mx_pack_bf16<<<(M * (K / 32) * 4 + 127) / 128, 128, 0, st>>>(A, lda, M, K, hi, lo, scale, exact);
  CUDA_CHECK(cudaGetLastError());
  a.aq = hi; a.lo = lo; a.as = scale; a.exact = exact;
  a.B = B; a.sb = sb; a.M = M; a.K = K; a.N = N; a.out = C; a.out_f = Cf;
  if (Cf) mxtc_launch<MX_WO_F32>(a, st, "weight-only fp32");
  else mxtc_launch<MX_WO>(a, st, "weight-only bf16");
  return true;
}

bool mxtc_qb(const bf16* qrn, int K, const uint8_t* B, const uint8_t* sb, int M, int N, int D, int rd, const float2* freqs, const int32_t* pos,
             int pos_stride, bf16* q, uint8_t* side_q, uint8_t* side_s, cudaStream_t st) {
  if (!decode_mxtc_on() || !mxtc_ok(side_q, side_s, B, sb, M, K, N) || D < 8 || (D % 8) != 0 || rd < 0 || (rd % 2) != 0 || rd > D || (N % D) != 0)
    return false;
  act_quant_fp8(qrn, M, K, side_q, side_s, st);
  MxArgs a{};
  a.aq = side_q; a.as = side_s; a.B = B; a.sb = sb; a.M = M; a.K = K; a.N = N;
  a.out = q; a.D = D; a.rd = rd; a.freqs = freqs; a.pos = pos; a.pos_stride = pos_stride;
  mxtc_launch<MX_QB>(a, st, "q_b");
  return true;
}

bool mxtc_q_proj(const bf16* xn, int K, const uint8_t* wqa, const uint8_t* sqa, int Nqa, const bf16* q_norm, float eps, const uint8_t* wqb,
                 const uint8_t* sqb, int H, int D, int rd, const float2* freqs, const int32_t* pos, int M, bf16* qr, bf16* qrn, bf16* q,
                 uint8_t* xq_tmp, uint8_t* xs_tmp, uint8_t* qrq, uint8_t* qrs, int* counter, cudaStream_t st) {
  if (!decode_mxtc_on() || !mxtc_ok(xq_tmp, xs_tmp, wqa, sqa, M, K, Nqa) ||
      !mxtc_ok(qrq, qrs, wqb, sqb, M, Nqa, H * D) || D < 8 || (D % 8) != 0 || rd < 0 || (rd % 2) != 0 || rd > D)
    return false;
  act_quant_fp8(xn, M, K, xq_tmp, xs_tmp, st);
  MxArgs a{};
  a.aq = xq_tmp; a.as = xs_tmp; a.B = wqa; a.sb = sqa; a.M = M; a.K = K; a.N = Nqa;
  a.out = qr; a.out2 = qrn; a.norm_w = q_norm; a.eps = eps; a.counter = counter;
  mxtc_launch<MX_QA>(a, st, "q_a");
  return mxtc_qb(qrn, Nqa, wqb, sqb, M, H * D, D, rd, freqs, pos, 1, q, qrq, qrs, st);
}

bool mxtc_shared_experts(const bf16* xn, int K, const uint8_t* w1, const uint8_t* s1, const uint8_t* w3, const uint8_t* s3, const uint8_t* w2,
                         const uint8_t* s2, int M, int I, float limit, bf16* y, uint8_t* xq, uint8_t* xs, uint8_t* yq_tmp, uint8_t* ys_tmp,
                         float* acc, cudaStream_t st) {
  if (!decode_mxtc_on() || !mxtc_ok(xq, xs, w1, s1, M, K, I) || !mxtc_al(w3, 16) || !mxtc_al(s3, 4) || !mxtc_ok(yq_tmp, ys_tmp, w2, s2, M, I, K))
    return false;
  act_quant_fp8(xn, M, K, xq, xs, st);
  MxArgs a{};
  a.aq = xq; a.as = xs; a.B = w1; a.sb = s1; a.B2 = w3; a.sb2 = s3; a.M = M; a.K = K; a.N = I; a.out = y; a.limit = limit;
  mxtc_launch<MX_W13>(a, st, "w13");
  act_quant_fp8(y, M, I, yq_tmp, ys_tmp, st);
  MxArgs b{};
  b.aq = yq_tmp; b.as = ys_tmp; b.B = w2; b.sb = s2; b.M = M; b.K = I; b.N = K; b.out_f = acc;
  mxtc_launch<MX_W2>(b, st, "w2");
  return true;
}

}  // namespace hive::k
