// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Core CUDA kernels for Muse Glimmer 1.5 (SM120 NVFP4 W4A16 GEMV/embed/dequant, fused SwiGLU-NVFP4, norms, penalties).
#include "hive/glimmer/glimmer_kernels.h"

#include <algorithm>
#include <cmath>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "hive/warp_reduce.cuh"

namespace hive::glimmer::k {
namespace {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __constant__ float kE2M1[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
};
#endif

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  __nv_fp8_e4m3 t;
  t.__x = b;
  return float(t);
}

__device__ __forceinline__ __half2 e2m1x2_to_h2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t out_h2;
  const uint32_t in_b = byte;
  asm("{\n"
      ".reg .b8 b0;\n"
      "cvt.u8.u32 b0, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "}\n"
      : "=r"(out_h2)
      : "r"(in_b));
  return *reinterpret_cast<const __half2*>(&out_h2);
#else
  return __floats2half2_rn(kE2M1[byte & 15], kE2M1[byte >> 4]);
#endif
}

__device__ __forceinline__ float2 e2m1x2_to_f32(uint8_t byte) {
  return __half22float2(e2m1x2_to_h2(byte));
}

// cuBLASLt 128x4 512B block-scale tile offset (matches q27_lowp.cu / decision_kernels.cu)
__device__ __forceinline__ size_t swz_off(int r, int c, int cols_pad4) {
  const size_t tile = (size_t)(r / 128) * (cols_pad4 / 4) + (c / 4);
  return tile * 512 + (size_t)(r % 32) * 16 + (size_t)((r % 128) / 32) * 4 + (c % 4);
}

// ---- NVFP4 Embedding Gather + Optional Weightless RMSNorm --------------------------------------------------------------
__global__ void embed_nvfp4_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float scale2,
                              int vocab, int K, const int32_t* __restrict__ ids, bool normalize, float eps,
                              bf16* __restrict__ out, int ldo) {
  __shared__ float red[8];
  const int m = blockIdx.x;
  const int id = ids[m];
  const int safe_id = (id >= 0 && id < vocab) ? id : 0;
  const uint8_t* wr = W + (size_t)safe_id * (K / 2);
  const uint8_t* sr = S + (size_t)safe_id * (K / 16);
  bf16* dst = out + (size_t)m * ldo;

  float sq = 0.f;
  // Each thread handles 2 elements per iteration (1 byte of W)
  for (int p = threadIdx.x; p < K / 2; p += blockDim.x) {
    const float sc = e4m3_to_f32(sr[p >> 3]) * scale2;
    const float2 v = e2m1x2_to_f32(wr[p]);
    const float v0 = v.x * sc;
    const float v1 = v.y * sc;
    if (normalize) {
      // Round to bf16 before embed_norm to match embed_tokens() -> bf16 -> embed_norm()
      const float b0 = bf2f(f2bf(v0));
      const float b1 = bf2f(f2bf(v1));
      dst[2 * p] = f2bf(b0);
      dst[2 * p + 1] = f2bf(b1);
      sq += b0 * b0 + b1 * b1;
    } else {
      dst[2 * p] = f2bf(v0);
      dst[2 * p + 1] = f2bf(v1);
    }
  }
  if (!normalize) return;
  const float sum = cu::block_allreduce<8>(sq, red, 0.f);
  const float rs = rsqrtf(sum / (float)K + eps);
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    dst[i] = f2bf(bf2f(dst[i]) * rs);
  }
}

// ---- Segmented weight_scale_2 helper (zero overhead for single-matrix n_segs == 1) -------------------------------------
struct SegInfo {
  int n_segs;
  int end[4];
  float s2[4];
  __device__ __forceinline__ float get(int n) const {
    if (n_segs <= 1) return s2[0];
    if (n < end[0]) return s2[0];
    if (n_segs == 2 || n < end[1]) return s2[1];
    if (n_segs == 3 || n < end[2]) return s2[2];
    return s2[3];
  }
};

inline SegInfo make_seg_info(const Nvfp4Mat& W) {
  SegInfo si{};
  si.n_segs = W.n_segs;
  if (W.n_segs <= 1) {
    si.n_segs = 1;
    si.end[0] = W.N;
    si.s2[0] = W.scale2;
  } else {
    for (int i = 0; i < 4; ++i) {
      si.end[i] = W.seg_end[i];
      si.s2[i] = W.seg_s2[i];
    }
  }
  return si;
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_nvf4_m16n8k64(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                                  uint32_t sfa, uint32_t sfb) {
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
}

// Vectorized BF16 -> FP16 conversion (clamped to FP16 finite range) for small-M W4A16 activations.
__global__ void bf16_to_f16_k(const bf16* __restrict__ src, int ldx, __half* __restrict__ dst, int M, int K) {
  const size_t n8 = (size_t)M * (K >> 3);
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n8) return;
  const int k8 = K >> 3;
  const int m = (int)(idx / k8);
  const int c = (int)(idx % k8) << 3;
  const uint4 v = *reinterpret_cast<const uint4*>(src + (size_t)m * ldx + c);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
  __half2 hp[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(bp[j]);
    hp[j] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f), fminf(fmaxf(f.y, -65504.f), 65504.f));
  }
  *reinterpret_cast<uint4*>(dst + (size_t)m * K + c) = *reinterpret_cast<const uint4*>(hp);
}

// ---- SM120 FP16 TensorCore NVFP4 W4A16 GEMM (1 <= M <= 16, 128-bit LDG.128, zero f16->bf16 conversions!) --------------
// Each quad (q=0..3) issues a single coalesced 16-byte LDG.128 (64 bytes/quad = 128 E2M1 weights = 8 scale blocks)
// plus a 2-byte scale load, decodes e2m1 -> f16x2 * e4m3_f16x2 in 2 instructions, and runs mma.m16n8k16.f16.
__global__ void __launch_bounds__(256)
nvfp4_w4a16_mma16_f16_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                        const __half* __restrict__ x, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                        int ldy, float mult, float softcap) {
  constexpr int NS = 4;
  __shared__ float part[2][NS][16][8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tl = warp >> 2;        // 0..1
  const int sl = warp & 3;         // 0..3
  const int n0 = (blockIdx.x * 2 + tl) * 8;
  const int r = lane >> 2;         // 0..7
  const int q = lane & 3;          // 0..3

  const int nst2 = K >> 7;         // K / 128 (K must be multiple of 512)
  const int s0 = sl * nst2 / NS;
  const int s1 = (sl + 1) * nst2 / NS;

  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * (K >> 1);
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * (K >> 4);
  const bool a0v = (r < m_cnt);
  const bool a1v = (r + 8 < m_cnt);
  const __half* xa = x + (size_t)min(r, m_cnt - 1) * K;
  const __half* xb = x + (size_t)min(r + 8, m_cnt - 1) * K;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int U = 2;
  for (int sb = s0; sb < s1; sb += U) {
    uint4 wv[U];
    uint16_t sv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st2 = min(sb + u, s1 - 1);
      wv[u] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t)st2 * 64 + q * 16));
      sv[u] = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)st2 * 8 + q * 2));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (sb + u >= s1) break;
      const int st2 = sb + u;
      const __half_raw hr0 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sv[u] & 0xFF), __NV_E4M3);
      const __half_raw hr1 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sv[u] >> 8), __NV_E4M3);
      const uint32_t my_sc01 = (uint32_t)hr0.x | ((uint32_t)hr1.x << 16);
      const int kb0 = st2 << 7;
      const uint32_t* xap = reinterpret_cast<const uint32_t*>(xa + kb0);
      const uint32_t* xbp = reinterpret_cast<const uint32_t*>(xb + kb0);
#pragma unroll
      for (int sq = 0; sq < 4; ++sq) {
        const int src_lane = (r << 2) | sq;
        const uint32_t w0 = __shfl_sync(0xffffffffu, wv[u].x, src_lane);
        const uint32_t w1 = __shfl_sync(0xffffffffu, wv[u].y, src_lane);
        const uint32_t w2 = __shfl_sync(0xffffffffu, wv[u].z, src_lane);
        const uint32_t w3 = __shfl_sync(0xffffffffu, wv[u].w, src_lane);
        const uint32_t sc01 = __shfl_sync(0xffffffffu, my_sc01, src_lane);

        // Block 2*sq (hoist x_f16 loads ahead of e2m1 decode to overlap L1/L2 latency with ALU)
        {
          const int so = (sq * 2) * 8 + q;
          const uint32_t a0 = a0v ? __ldg(xap + so) : 0u;
          const uint32_t a1 = a1v ? __ldg(xbp + so) : 0u;
          const uint32_t a2 = a0v ? __ldg(xap + so + 4) : 0u;
          const uint32_t a3 = a1v ? __ldg(xbp + so + 4) : 0u;
          const uint32_t s_lo = sc01 & 0xFFFFu;
          const uint32_t sc2_u = s_lo | (s_lo << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
          const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w0 >> (8 * q)) & 0xFF)), sc2);
          const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w1 >> (8 * q)) & 0xFF)), sc2);
          mma_f16_m16n8k16(acc, a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(&hlo), *reinterpret_cast<const uint32_t*>(&hhi));
        }
        // Block 2*sq + 1
        {
          const int so = (sq * 2 + 1) * 8 + q;
          const uint32_t a0 = a0v ? __ldg(xap + so) : 0u;
          const uint32_t a1 = a1v ? __ldg(xbp + so) : 0u;
          const uint32_t a2 = a0v ? __ldg(xap + so + 4) : 0u;
          const uint32_t a3 = a1v ? __ldg(xbp + so + 4) : 0u;
          const uint32_t s_hi = sc01 >> 16;
          const uint32_t sc2_u = s_hi | (s_hi << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
          const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w2 >> (8 * q)) & 0xFF)), sc2);
          const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w3 >> (8 * q)) & 0xFF)), sc2);
          mma_f16_m16n8k16(acc, a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(&hlo), *reinterpret_cast<const uint32_t*>(&hhi));
        }
      }
    }
  }

  part[tl][sl][r][2 * q] = acc[0];
  part[tl][sl][r][2 * q + 1] = acc[1];
  part[tl][sl][r + 8][2 * q] = acc[2];
  part[tl][sl][r + 8][2 * q + 1] = acc[3];
  __syncthreads();

  const int tid_tile = sl * 32 + lane;
  const int m = tid_tile >> 3;
  const int c = tid_tile & 7;
  const int n = n0 + c;
  if (m < m_cnt && n < N) {
    float v = part[tl][0][m][c] + part[tl][1][m][c] + part[tl][2][m][c] + part[tl][3][m][c];
    v *= seg.get(n) * mult;
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    if (yb) yb[(size_t)m * ldy + n] = f2bf(v);
    if (yf) yf[(size_t)m * ldy + n] = v;
  }
}

// ---- SM120 FP16 TensorCore NVFP4 W4A16 GEMM for 17 <= M <= 32 (reads NVFP4 weights ONCE for all 32 rows!) --------------
__global__ void __launch_bounds__(256)
nvfp4_w4a16_mma32_f16_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                        const __half* __restrict__ x, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                        int ldy, float mult, float softcap) {
  constexpr int NS = 4;
  __shared__ float part[2][NS][32][8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tl = warp >> 2;
  const int sl = warp & 3;
  const int n0 = (blockIdx.x * 2 + tl) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;

  const int nst2 = K >> 7;
  const int s0 = sl * nst2 / NS;
  const int s1 = (sl + 1) * nst2 / NS;

  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * (K >> 1);
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * (K >> 4);
  const bool a0v = (r < m_cnt);
  const bool a1v = (r + 8 < m_cnt);
  const bool a2v = (r + 16 < m_cnt);
  const bool a3v = (r + 24 < m_cnt);
  const __half* xa = x + (size_t)min(r, m_cnt - 1) * K;
  const __half* xb = x + (size_t)min(r + 8, m_cnt - 1) * K;
  const __half* xc = x + (size_t)min(r + 16, m_cnt - 1) * K;
  const __half* xd = x + (size_t)min(r + 24, m_cnt - 1) * K;

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int U = 2;
  for (int sb = s0; sb < s1; sb += U) {
    uint4 wv[U];
    uint16_t sv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st2 = min(sb + u, s1 - 1);
      wv[u] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t)st2 * 64 + q * 16));
      sv[u] = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)st2 * 8 + q * 2));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (sb + u >= s1) break;
      const int st2 = sb + u;
      const __half_raw hr0 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sv[u] & 0xFF), __NV_E4M3);
      const __half_raw hr1 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sv[u] >> 8), __NV_E4M3);
      const uint32_t my_sc01 = (uint32_t)hr0.x | ((uint32_t)hr1.x << 16);
      const int kb0 = st2 << 7;
      const uint32_t* xap = reinterpret_cast<const uint32_t*>(xa + kb0);
      const uint32_t* xbp = reinterpret_cast<const uint32_t*>(xb + kb0);
      const uint32_t* xcp = reinterpret_cast<const uint32_t*>(xc + kb0);
      const uint32_t* xdp = reinterpret_cast<const uint32_t*>(xd + kb0);
#pragma unroll
      for (int sq = 0; sq < 4; ++sq) {
        const int src_lane = (r << 2) | sq;
        const uint32_t w0 = __shfl_sync(0xffffffffu, wv[u].x, src_lane);
        const uint32_t w1 = __shfl_sync(0xffffffffu, wv[u].y, src_lane);
        const uint32_t w2 = __shfl_sync(0xffffffffu, wv[u].z, src_lane);
        const uint32_t w3 = __shfl_sync(0xffffffffu, wv[u].w, src_lane);
        const uint32_t sc01 = __shfl_sync(0xffffffffu, my_sc01, src_lane);

        {
          const int so = (sq * 2) * 8 + q;
          const uint32_t s_lo = sc01 & 0xFFFFu;
          const uint32_t sc2_u = s_lo | (s_lo << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
          const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w0 >> (8 * q)) & 0xFF)), sc2);
          const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w1 >> (8 * q)) & 0xFF)), sc2);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
          const uint32_t a0 = a0v ? __ldg(xap + so) : 0u;
          const uint32_t a1 = a1v ? __ldg(xbp + so) : 0u;
          const uint32_t a2 = a0v ? __ldg(xap + so + 4) : 0u;
          const uint32_t a3 = a1v ? __ldg(xbp + so + 4) : 0u;
          mma_f16_m16n8k16(acc0, a0, a1, a2, a3, b0, b1);
          const uint32_t c0 = a2v ? __ldg(xcp + so) : 0u;
          const uint32_t c1 = a3v ? __ldg(xdp + so) : 0u;
          const uint32_t c2 = a2v ? __ldg(xcp + so + 4) : 0u;
          const uint32_t c3 = a3v ? __ldg(xdp + so + 4) : 0u;
          mma_f16_m16n8k16(acc1, c0, c1, c2, c3, b0, b1);
        }
        {
          const int so = (sq * 2 + 1) * 8 + q;
          const uint32_t s_hi = sc01 >> 16;
          const uint32_t sc2_u = s_hi | (s_hi << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
          const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w2 >> (8 * q)) & 0xFF)), sc2);
          const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w3 >> (8 * q)) & 0xFF)), sc2);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
          const uint32_t a0 = a0v ? __ldg(xap + so) : 0u;
          const uint32_t a1 = a1v ? __ldg(xbp + so) : 0u;
          const uint32_t a2 = a0v ? __ldg(xap + so + 4) : 0u;
          const uint32_t a3 = a1v ? __ldg(xbp + so + 4) : 0u;
          mma_f16_m16n8k16(acc0, a0, a1, a2, a3, b0, b1);
          const uint32_t c0 = a2v ? __ldg(xcp + so) : 0u;
          const uint32_t c1 = a3v ? __ldg(xdp + so) : 0u;
          const uint32_t c2 = a2v ? __ldg(xcp + so + 4) : 0u;
          const uint32_t c3 = a3v ? __ldg(xdp + so + 4) : 0u;
          mma_f16_m16n8k16(acc1, c0, c1, c2, c3, b0, b1);
        }
      }
    }
  }

  part[tl][sl][r][2 * q] = acc0[0];
  part[tl][sl][r][2 * q + 1] = acc0[1];
  part[tl][sl][r + 8][2 * q] = acc0[2];
  part[tl][sl][r + 8][2 * q + 1] = acc0[3];
  part[tl][sl][r + 16][2 * q] = acc1[0];
  part[tl][sl][r + 16][2 * q + 1] = acc1[1];
  part[tl][sl][r + 24][2 * q] = acc1[2];
  part[tl][sl][r + 24][2 * q + 1] = acc1[3];
  __syncthreads();

  const int tid_tile = sl * 32 + lane;  // 0..127
  const int c = tid_tile & 7;
  const int n = n0 + c;
  if (n < N) {
    const float sc_m = seg.get(n) * mult;
    for (int m_off = 0; m_off < 32; m_off += 16) {
      const int m = m_off + (tid_tile >> 3);
      if (m < m_cnt) {
        float v = part[tl][0][m][c] + part[tl][1][m][c] + part[tl][2][m][c] + part[tl][3][m][c];
        v *= sc_m;
        if (softcap > 0.f) v = softcap * tanhf(v / softcap);
        if (yb) yb[(size_t)m * ldy + n] = f2bf(v);
        if (yf) yf[(size_t)m * ldy + n] = v;
      }
    }
  }
}

// ---- High-Occupancy SM120 W4A4 NVFP4 GEMM (1 <= M <= 16, 128-bit weight loads + 4-warp epilogue) ----------------------
// Each quad lane q loads 16B (uint4) from W (64B/quad = 2 k64 steps), transposes via warp shuffle, and streams A from L1/L2
// (keeping register count <= 64 for 2x SM occupancy over U=8 prefetch).
__global__ void __launch_bounds__(256)
nvfp4_w4a4_mma16_k(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                   const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, int N, int K, float alpha,
                   bf16* __restrict__ yb, float* __restrict__ yf, int ldy) {
  constexpr int NS = 4;
  __shared__ float part[2][NS][16][8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tl = warp >> 2;
  const int sl = warp & 3;
  const int n0 = (blockIdx.x * 2 + tl) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;

  const int nst2 = K >> 7;         // K / 128 (each iter does 2 k64 steps)
  const int s0 = sl * nst2 / NS;
  const int s1 = (sl + 1) * nst2 / NS;
  const int kb = K >> 1;
  const int kg = K >> 4;

  const uint8_t* wr = w + (size_t)min(n0 + r, N - 1) * kb;
  const uint8_t* wsr = ws + (size_t)min(n0 + r, N - 1) * kg;
  const int ar = r + 8 * (lane & 1);
  const uint8_t* xsr = xs + (size_t)min(ar, M - 1) * kg;
  const bool a0v = (r < M), a1v = (r + 8 < M), sav = (ar < M);
  const uint8_t* xa = xq + (size_t)min(r, M - 1) * kb;
  const uint8_t* xb = xq + (size_t)min(r + 8, M - 1) * kb;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int U = 4;  // 4 x 16B = 64B per lane = 256B per quad (8 k64 steps in flight)
  for (int sb = s0; sb < s1; sb += U) {
    uint4 wv[U];
    uint2 sv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st2 = min(sb + u, s1 - 1);
      wv[u] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t)st2 * 64 + q * 16));
      sv[u] = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)st2 * 8));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (sb + u >= s1) break;
      const int st2 = sb + u;
      // Transpose 4x4 uint32 across quad lanes q=0..3:
      // q=0 loaded B0_s0[0..3], q=1 loaded B1_s0[0..3], q=2 loaded B0_s1[0..3], q=3 loaded B1_s1[0..3]
      const uint32_t lane_val = (q == 0) ? wv[u].x : ((q == 1) ? wv[u].y : ((q == 2) ? wv[u].z : wv[u].w));
      // Better: pick directly via shuffle from src_q = 0,1,2,3 (each lane q selects component q from src_q!)
      const int base_l = r << 2;
      const uint32_t q0_x = __shfl_sync(0xffffffffu, wv[u].x, base_l + 0);
      const uint32_t q0_y = __shfl_sync(0xffffffffu, wv[u].y, base_l + 0);
      const uint32_t q0_z = __shfl_sync(0xffffffffu, wv[u].z, base_l + 0);
      const uint32_t q0_w = __shfl_sync(0xffffffffu, wv[u].w, base_l + 0);
      const uint32_t b0_0 = (q == 0) ? q0_x : ((q == 1) ? q0_y : ((q == 2) ? q0_z : q0_w));

      const uint32_t q1_x = __shfl_sync(0xffffffffu, wv[u].x, base_l + 1);
      const uint32_t q1_y = __shfl_sync(0xffffffffu, wv[u].y, base_l + 1);
      const uint32_t q1_z = __shfl_sync(0xffffffffu, wv[u].z, base_l + 1);
      const uint32_t q1_w = __shfl_sync(0xffffffffu, wv[u].w, base_l + 1);
      const uint32_t b1_0 = (q == 0) ? q1_x : ((q == 1) ? q1_y : ((q == 2) ? q1_z : q1_w));

      const int bo0 = st2 * 64;
      const uint32_t a0[4] = {
          a0v ? __ldg(reinterpret_cast<const uint32_t*>(xa + bo0 + 4 * q)) : 0u,
          a1v ? __ldg(reinterpret_cast<const uint32_t*>(xb + bo0 + 4 * q)) : 0u,
          a0v ? __ldg(reinterpret_cast<const uint32_t*>(xa + bo0 + 16 + 4 * q)) : 0u,
          a1v ? __ldg(reinterpret_cast<const uint32_t*>(xb + bo0 + 16 + 4 * q)) : 0u,
      };
      const uint2 sa01 = sav ? __ldg(reinterpret_cast<const uint2*>(xsr + st2 * 8)) : make_uint2(0u, 0u);
      mma_nvf4_m16n8k64(acc, a0, b0_0, b1_0, sa01.x, sv[u].x);

      const uint32_t q2_x = __shfl_sync(0xffffffffu, wv[u].x, base_l + 2);
      const uint32_t q2_y = __shfl_sync(0xffffffffu, wv[u].y, base_l + 2);
      const uint32_t q2_z = __shfl_sync(0xffffffffu, wv[u].z, base_l + 2);
      const uint32_t q2_w = __shfl_sync(0xffffffffu, wv[u].w, base_l + 2);
      const uint32_t b0_1 = (q == 0) ? q2_x : ((q == 1) ? q2_y : ((q == 2) ? q2_z : q2_w));

      const uint32_t q3_x = __shfl_sync(0xffffffffu, wv[u].x, base_l + 3);
      const uint32_t q3_y = __shfl_sync(0xffffffffu, wv[u].y, base_l + 3);
      const uint32_t q3_z = __shfl_sync(0xffffffffu, wv[u].z, base_l + 3);
      const uint32_t q3_w = __shfl_sync(0xffffffffu, wv[u].w, base_l + 3);
      const uint32_t b1_1 = (q == 0) ? q3_x : ((q == 1) ? q3_y : ((q == 2) ? q3_z : q3_w));
      (void)lane_val;

      const int bo1 = bo0 + 32;
      const uint32_t a1[4] = {
          a0v ? __ldg(reinterpret_cast<const uint32_t*>(xa + bo1 + 4 * q)) : 0u,
          a1v ? __ldg(reinterpret_cast<const uint32_t*>(xb + bo1 + 4 * q)) : 0u,
          a0v ? __ldg(reinterpret_cast<const uint32_t*>(xa + bo1 + 16 + 4 * q)) : 0u,
          a1v ? __ldg(reinterpret_cast<const uint32_t*>(xb + bo1 + 16 + 4 * q)) : 0u,
      };
      mma_nvf4_m16n8k64(acc, a1, b0_1, b1_1, sa01.y, sv[u].y);
    }
  }

  part[tl][sl][r][2 * q] = acc[0];
  part[tl][sl][r][2 * q + 1] = acc[1];
  part[tl][sl][r + 8][2 * q] = acc[2];
  part[tl][sl][r + 8][2 * q + 1] = acc[3];
  __syncthreads();

  const int tid_tile = sl * 32 + lane;
  const int m = tid_tile >> 3;
  const int c = tid_tile & 7;
  const int n = n0 + c;
  if (m < M && n < N) {
    float v = (part[tl][0][m][c] + part[tl][1][m][c] + part[tl][2][m][c] + part[tl][3][m][c]) * alpha;
    if (yb) yb[(size_t)m * ldy + n] = f2bf(v);
    if (yf) yf[(size_t)m * ldy + n] = v;
  }
}

// ---- Ultra-lean M=1 NVFP4 W4A16 GEMV (zero smem copy, streaming 4B decode, L1/L2 __ldg for x) -------------------------
__global__ void __launch_bounds__(256)
nvfp4_w4a16_gemv1_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                    const bf16* __restrict__ x, bf16* __restrict__ yb, float* __restrict__ yf,
                    float mult, float softcap) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)n * (K >> 1));
  const uint16_t* sr2 = reinterpret_cast<const uint16_t*>(S + (size_t)n * (K >> 4));
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const int chunks = K >> 5;  // K / 32

  float acc = 0.f;
  for (int c = lane; c < chunks; c += 32) {
    const uint4 q = __ldg(wr + c);
    const uint16_t s16 = __ldg(sr2 + c);
    const float s0 = e4m3_to_f32(static_cast<uint8_t>(s16 & 0xFF));
    const float s1 = e4m3_to_f32(static_cast<uint8_t>(s16 >> 8));

    const uint4 x0 = __ldg(x4 + c * 4 + 0);
    const uint4 x1 = __ldg(x4 + c * 4 + 1);
    const uint4 x2 = __ldg(x4 + c * 4 + 2);
    const uint4 x3 = __ldg(x4 + c * 4 + 3);
    const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
    const __nv_bfloat162* xv3 = reinterpret_cast<const __nv_bfloat162*>(&x3);

    float lo = 0.f, hi = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float2 w0 = e2m1x2_to_f32(static_cast<uint8_t>((q.x >> (8 * b)) & 0xFF));
      const float2 f0 = __bfloat1622float2(xv0[b]);
      const float2 bw0 = __bfloat1622float2(__floats2bfloat162_rn(w0.x * s0, w0.y * s0));
      lo = fmaf(bw0.x, f0.x, fmaf(bw0.y, f0.y, lo));
      const float2 w1 = e2m1x2_to_f32(static_cast<uint8_t>((q.y >> (8 * b)) & 0xFF));
      const float2 f1 = __bfloat1622float2(xv1[b]);
      const float2 bw1 = __bfloat1622float2(__floats2bfloat162_rn(w1.x * s0, w1.y * s0));
      lo = fmaf(bw1.x, f1.x, fmaf(bw1.y, f1.y, lo));
      const float2 w2 = e2m1x2_to_f32(static_cast<uint8_t>((q.z >> (8 * b)) & 0xFF));
      const float2 f2 = __bfloat1622float2(xv2[b]);
      const float2 bw2 = __bfloat1622float2(__floats2bfloat162_rn(w2.x * s1, w2.y * s1));
      hi = fmaf(bw2.x, f2.x, fmaf(bw2.y, f2.y, hi));
      const float2 w3 = e2m1x2_to_f32(static_cast<uint8_t>((q.w >> (8 * b)) & 0xFF));
      const float2 f3 = __bfloat1622float2(xv3[b]);
      const float2 bw3 = __bfloat1622float2(__floats2bfloat162_rn(w3.x * s1, w3.y * s1));
      hi = fmaf(bw3.x, f3.x, fmaf(bw3.y, f3.y, hi));
    }
    acc += lo + hi;
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) {
    float v = acc * (seg.get(n) * mult);
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    if (yb) yb[n] = f2bf(v);
    if (yf) yf[n] = v;
  }
}

// ---- SM120 BF16 TensorCore NVFP4 W4A16 GEMM (1 <= M <= 16 in a SINGLE weight pass!) ------------------------------------
// Layout mirrors q27::lowp::nvfp4_gemm_kernel: 2 output tiles of 8 cols x 4 K-slices (256 threads, 16 cols/CTA).
// Each quad (q=0..3) of lanes sharing weight row (n0 + r) issues a coalesced 32-byte LDG.E.64 load for 64 E2M1 weights
// (4 k16 scale blocks), shuffles each 8-byte k16 block across the quad, dequants only its own 2 bytes -> bf16x2,
// and executes mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 across up to 16 activation rows at once.
__global__ void __launch_bounds__(256)
nvfp4_w4a16_mma16_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                    const bf16* __restrict__ x, int ldx, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                    int ldy, float mult, float softcap) {
  constexpr int NS = 4;
  __shared__ float part[2][NS][16][8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tl = warp >> 2;        // 0..1
  const int sl = warp & 3;         // 0..3
  const int n0 = (blockIdx.x * 2 + tl) * 8;
  const int r = lane >> 2;         // 0..7
  const int q = lane & 3;          // 0..3

  const int nst = K >> 6;          // K / 64 (K must be multiple of 256)
  const int s0 = sl * nst / NS;
  const int s1 = (sl + 1) * nst / NS;

  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * (K >> 1);
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * (K >> 4);
  const bool a0v = (r < m_cnt);
  const bool a1v = (r + 8 < m_cnt);
  const bf16* xa = x + (size_t)min(r, m_cnt - 1) * ldx;
  const bf16* xb = x + (size_t)min(r + 8, m_cnt - 1) * ldx;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int U = 4;
  for (int sb = s0; sb < s1; sb += U) {
    uint2 wv[U];
    uint8_t sv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st = min(sb + u, s1 - 1);
      wv[u] = __ldg(reinterpret_cast<const uint2*>(wr + (size_t)st * 32 + q * 8));
      sv[u] = __ldg(wsr + (size_t)st * 4 + q);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (sb + u >= s1) break;
      const int st = sb + u;
      const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sv[u]), __NV_E4M3);
      const uint16_t my_sc_h = hr.x;
      const int kb0 = st << 6;
      const uint32_t* xap = reinterpret_cast<const uint32_t*>(xa + kb0);
      const uint32_t* xbp = reinterpret_cast<const uint32_t*>(xb + kb0);
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int src_lane = (r << 2) | step;
        const uint32_t lo4 = __shfl_sync(0xffffffffu, wv[u].x, src_lane);
        const uint32_t hi4 = __shfl_sync(0xffffffffu, wv[u].y, src_lane);
        const uint32_t sc_u = __shfl_sync(0xffffffffu, (uint32_t)my_sc_h, src_lane);
        const uint32_t sc2_u = sc_u | (sc_u << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);

        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((lo4 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((hi4 >> (8 * q)) & 0xFF)), sc2);
        const __nv_bfloat162 bh0 = __float22bfloat162_rn(__half22float2(hlo));
        const __nv_bfloat162 bh1 = __float22bfloat162_rn(__half22float2(hhi));
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bh0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bh1);

        const int so = step * 8 + q;
        const uint32_t a0 = a0v ? __ldg(xap + so) : 0u;
        const uint32_t a1 = a1v ? __ldg(xbp + so) : 0u;
        const uint32_t a2 = a0v ? __ldg(xap + so + 4) : 0u;
        const uint32_t a3 = a1v ? __ldg(xbp + so + 4) : 0u;
        mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
      }
    }
  }

  part[tl][sl][r][2 * q] = acc[0];
  part[tl][sl][r][2 * q + 1] = acc[1];
  part[tl][sl][r + 8][2 * q] = acc[2];
  part[tl][sl][r + 8][2 * q + 1] = acc[3];
  __syncthreads();

  // All 4 warps in the tile participate in epilogue (128 threads -> 1 element per thread for 16x8 output!)
  const int tid_tile = sl * 32 + lane;
  const int m = tid_tile >> 3;
  const int c = tid_tile & 7;
  const int n = n0 + c;
  if (m < m_cnt && n < N) {
    float v = part[tl][0][m][c] + part[tl][1][m][c] + part[tl][2][m][c] + part[tl][3][m][c];
    v *= seg.get(n) * mult;
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    if (yb) yb[(size_t)m * ldy + n] = f2bf(v);
    if (yf) yf[(size_t)m * ldy + n] = v;
  }
}


// ---- Fallback SM120 NVFP4 W4A16 GEMV (for K % 256 != 0) ----------------------------------------------------------------
template <int MT>
__global__ void __launch_bounds__(256)
nvfp4_w4a16_gemv_fb_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                      const bf16* __restrict__ x, int ldx, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                      int ldy, float mult, float softcap) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)n * (K >> 1));
  const uint16_t* sr2 = reinterpret_cast<const uint16_t*>(S + (size_t)n * (K >> 4));
  const int chunks = K >> 5;

  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;

  for (int c = lane; c < chunks; c += 32) {
    const uint4 q = __ldg(wr + c);
    const uint16_t s16 = __ldg(sr2 + c);
    const float s0 = e4m3_to_f32(static_cast<uint8_t>(s16 & 0xFF));
    const float s1 = e4m3_to_f32(static_cast<uint8_t>(s16 >> 8));
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float w[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t wd = words[j];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float2 p = e2m1x2_to_f32(static_cast<uint8_t>((wd >> (8 * b)) & 0xFF));
        w[j * 8 + b * 2] = p.x;
        w[j * 8 + b * 2 + 1] = p.y;
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m >= m_cnt) break;
      const bf16* xr = x + (size_t)m * ldx + (c << 5);
      const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xr));
      const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xr + 8));
      const uint4 x2 = __ldg(reinterpret_cast<const uint4*>(xr + 16));
      const uint4 x3 = __ldg(reinterpret_cast<const uint4*>(xr + 24));
      const __nv_bfloat162* xv0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
      const __nv_bfloat162* xv1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
      const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
      const __nv_bfloat162* xv3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
      float lo = 0.f, hi = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(xv0[i]);
        lo = fmaf(w[2 * i], f0.x, fmaf(w[2 * i + 1], f0.y, lo));
        const float2 f1 = __bfloat1622float2(xv1[i]);
        lo = fmaf(w[8 + 2 * i], f1.x, fmaf(w[8 + 2 * i + 1], f1.y, lo));
        const float2 f2 = __bfloat1622float2(xv2[i]);
        hi = fmaf(w[16 + 2 * i], f2.x, fmaf(w[16 + 2 * i + 1], f2.y, hi));
        const float2 f3 = __bfloat1622float2(xv3[i]);
        hi = fmaf(w[24 + 2 * i], f3.x, fmaf(w[24 + 2 * i + 1], f3.y, hi));
      }
      acc[m] = fmaf(lo, s0, fmaf(hi, s1, acc[m]));
    }
  }

  const float out_scale = seg.get(n) * mult;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (m >= m_cnt) break;
    float v = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
      v *= out_scale;
      if (softcap > 0.f) v = softcap * tanhf(v / softcap);
      if (yb) yb[(size_t)m * ldy + n] = f2bf(v);
      if (yf) yf[(size_t)m * ldy + n] = v;
    }
  }
}

// ---- NVFP4 Dequantize -> BF16 ------------------------------------------------------------------------------------------
__global__ void nvfp4_dequant_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg,
                                int N, int K, bf16* __restrict__ out) {
  const int nb_row = K >> 4;
  const size_t n_blocks = (size_t)N * nb_row;
  for (size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x; blk < n_blocks; blk += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(blk / nb_row);
    const float sc = e4m3_to_f32(S[blk]) * seg.get(n);
    const uint2 packed = *reinterpret_cast<const uint2*>(W + blk * 8);
    __nv_bfloat162 dst[8];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float2 p0 = e2m1x2_to_f32(static_cast<uint8_t>((packed.x >> (8 * b)) & 0xFF));
      dst[b] = __floats2bfloat162_rn(p0.x * sc, p0.y * sc);
      const float2 p1 = e2m1x2_to_f32(static_cast<uint8_t>((packed.y >> (8 * b)) & 0xFF));
      dst[4 + b] = __floats2bfloat162_rn(p1.x * sc, p1.y * sc);
    }
    bf16* o = out + blk * 16;
    *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(&dst[0]);
    *reinterpret_cast<uint4*>(o + 8) = *reinterpret_cast<const uint4*>(&dst[4]);
  }
}

// ---- RMSNorm / Fused Add+PostNorm+NextNorm -----------------------------------------------------------------------------
__global__ void rmsnorm_k(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w, int K, float eps,
                          bf16* __restrict__ out, int ldo) {
  __shared__ float red[8];
  const bf16* xr = x + (size_t)blockIdx.x * ldx;
  bf16* yr = out + (size_t)blockIdx.x * ldo;
  float sq = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(xr + i);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      sq += f.x * f.x + f.y * f.y;
    }
  }
  const float rs = rsqrtf(cu::block_allreduce<8>(sq, red, 0.f) / (float)K + eps);
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(xr + i);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    __nv_bfloat162 yp[4];
    if (w) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w + i);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp[j]);
        const float2 fw = __bfloat1622float2(wp[j]);
        yp[j] = __floats2bfloat162_rn(fx.x * rs * fw.x, fx.y * rs * fw.y);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(xp[j]);
        yp[j] = __floats2bfloat162_rn(fx.x * rs, fx.y * rs);
      }
    }
    *reinterpret_cast<uint4*>(yr + i) = *reinterpret_cast<const uint4*>(yp);
  }
}

__global__ void add_postnorm_k(bf16* __restrict__ h, const bf16* __restrict__ y, int ldy,
                               const bf16* __restrict__ post_w, int K, float post_eps,
                               const bf16* __restrict__ next_w, float next_eps,
                               bf16* __restrict__ next_out, int ldo) {
  __shared__ float red[8];
  bf16* hr = h + (size_t)blockIdx.x * K;
  const bf16* yr = y + (size_t)blockIdx.x * ldy;
  float sq = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(yr + i);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      sq += f.x * f.x + f.y * f.y;
    }
  }
  const float rs_post = rsqrtf(cu::block_allreduce<8>(sq, red, 0.f) / (float)K + post_eps);

  float sq_h = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 hv = *reinterpret_cast<const uint4*>(hr + i);
    const uint4 yv = *reinterpret_cast<const uint4*>(yr + i);
    const uint4 pwv = *reinterpret_cast<const uint4*>(post_w + i);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* pwp = reinterpret_cast<const __nv_bfloat162*>(&pwv);
    __nv_bfloat162 out_h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp[j]);
      const float2 fy = __bfloat1622float2(yp[j]);
      const float2 fw = __bfloat1622float2(pwp[j]);
      // Round post_norm(y) to bf16 before adding to residual, matching PyTorch BF16 execution
      const float ny0 = bf2f(f2bf(fy.x * rs_post * fw.x));
      const float ny1 = bf2f(f2bf(fy.y * rs_post * fw.y));
      const __nv_bfloat162 nh = __floats2bfloat162_rn(fh.x + ny0, fh.y + ny1);
      out_h[j] = nh;
      if (next_out) {
        const float2 fn = __bfloat1622float2(nh);
        sq_h += fn.x * fn.x + fn.y * fn.y;
      }
    }
    *reinterpret_cast<uint4*>(hr + i) = *reinterpret_cast<const uint4*>(out_h);
  }
  if (!next_out) return;
  const float rs_next = rsqrtf(cu::block_allreduce<8>(sq_h, red, 0.f) / (float)K + next_eps);
  bf16* nr = next_out + (size_t)blockIdx.x * ldo;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 hv = *reinterpret_cast<const uint4*>(hr + i);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    __nv_bfloat162 np[4];
    if (next_w) {
      const uint4 wv = *reinterpret_cast<const uint4*>(next_w + i);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fh = __bfloat1622float2(hp[j]);
        const float2 fw = __bfloat1622float2(wp[j]);
        np[j] = __floats2bfloat162_rn(fh.x * rs_next * fw.x, fh.y * rs_next * fw.y);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fh = __bfloat1622float2(hp[j]);
        np[j] = __floats2bfloat162_rn(fh.x * rs_next, fh.y * rs_next);
      }
    }
    *reinterpret_cast<uint4*>(nr + i) = *reinterpret_cast<const uint4*>(np);
  }
}

// ---- SwiGLU & Fused SwiGLU -> NVFP4 Activation Quantization ------------------------------------------------------------
__global__ void silu_mul_k(const bf16* __restrict__ gate, int ldg, const bf16* __restrict__ up, int ldu,
                           int M, int I, bf16* __restrict__ out, int ldo) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)M * I;
  if (idx >= tot) return;
  const int m = (int)(idx / I), i = (int)(idx % I);
  const float g = bf2f(gate[(size_t)m * ldg + i]);
  const float u = bf2f(up[(size_t)m * ldu + i]);
  const float s = g / (1.f + expf(-g));
  out[(size_t)m * ldo + i] = f2bf(s * u);
}

template <bool SWIZZLE, bool MERGED_GU>
__global__ void silu_mul_quant_nvfp4_k(const bf16* __restrict__ gate, const bf16* __restrict__ up,
                                       int M, int M_pad, int I, float ga, uint8_t* __restrict__ q,
                                       uint8_t* __restrict__ s, int cols4) {
  const int nb = I >> 4;
  const int rows = (SWIZZLE && M_pad > M) ? M_pad : M;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)rows * nb) return;
  const int m = (int)(idx / nb), b = (int)(idx % nb);
  if (SWIZZLE && m >= M) {
    *reinterpret_cast<uint2*>(q + (size_t)m * (I >> 1) + (size_t)b * 8) = make_uint2(0u, 0u);
    s[swz_off(m, b, cols4)] = 0u;
    return;
  }
  const bf16* gr = MERGED_GU ? (gate + (size_t)m * (2 * I) + (size_t)b * 16) : (gate + (size_t)m * I + (size_t)b * 16);
  const bf16* ur = MERGED_GU ? (gate + (size_t)m * (2 * I) + I + (size_t)b * 16) : (up + (size_t)m * I + (size_t)b * 16);

  const uint4 g0 = *reinterpret_cast<const uint4*>(gr);
  const uint4 g1 = *reinterpret_cast<const uint4*>(gr + 8);
  const uint4 u0 = *reinterpret_cast<const uint4*>(ur);
  const uint4 u1 = *reinterpret_cast<const uint4*>(ur + 8);
  const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
  const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
  const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
  const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

  float v[16], amax = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fg0 = __bfloat1622float2(gp0[j]);
    const float2 fu0 = __bfloat1622float2(up0[j]);
    const float val0 = bf2f(f2bf((fg0.x / (1.f + expf(-fg0.x))) * fu0.x));
    const float val1 = bf2f(f2bf((fg0.y / (1.f + expf(-fg0.y))) * fu0.y));
    v[2 * j] = val0;
    v[2 * j + 1] = val1;
    amax = fmaxf(amax, fmaxf(fabsf(val0), fabsf(val1)));

    const float2 fg1 = __bfloat1622float2(gp1[j]);
    const float2 fu1 = __bfloat1622float2(up1[j]);
    const float val2 = bf2f(f2bf((fg1.x / (1.f + expf(-fg1.x))) * fu1.x));
    const float val3 = bf2f(f2bf((fg1.y / (1.f + expf(-fg1.y))) * fu1.y));
    v[8 + 2 * j] = val2;
    v[8 + 2 * j + 1] = val3;
    amax = fmaxf(amax, fmaxf(fabsf(val2), fabsf(val3)));
  }
  const __nv_fp8_storage_t se = __nv_cvt_float_to_fp8(amax / 6.f * ga, __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(se, __NV_E4M3);
  const float sv = __half2float(*reinterpret_cast<const __half*>(&hr));
  const float inv = sv > 0.f ? ga / sv : 0.f;
  uint8_t q8[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q8[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
  }
  *reinterpret_cast<uint2*>(q + (size_t)m * (I >> 1) + (size_t)b * 8) = *reinterpret_cast<const uint2*>(q8);
  if constexpr (SWIZZLE) s[swz_off(m, b, cols4)] = (uint8_t)se;
  else s[(size_t)m * nb + b] = (uint8_t)se;
}

// Vectorized NVFP4 activation quantization into swizzled scale buffer (zeroes padded rows [M, M_pad) inline).
__global__ void quant_nvfp4_swz_fast_k(const bf16* __restrict__ x, int ldx, int M, int M_pad, int K,
                                       float ga, uint8_t* __restrict__ q, uint8_t* __restrict__ s, int cols4) {
  const int nb = K >> 4;
  const int rows = (M_pad > M) ? M_pad : M;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)rows * nb) return;
  const int m = (int)(idx / nb), b = (int)(idx % nb);
  if (m >= M) {
    *reinterpret_cast<uint2*>(q + (size_t)m * (K >> 1) + (size_t)b * 8) = make_uint2(0u, 0u);
    s[swz_off(m, b, cols4)] = 0u;
    return;
  }
  const bf16* xr = x + (size_t)m * ldx + (size_t)b * 16;
  const uint4 x0 = *reinterpret_cast<const uint4*>(xr);
  const uint4 x1 = *reinterpret_cast<const uint4*>(xr + 8);
  const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
  const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
  float v[16], amax = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f0 = __bfloat1622float2(xp0[j]);
    v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    const float2 f1 = __bfloat1622float2(xp1[j]);
    v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
  }
  const __nv_fp8_storage_t se = __nv_cvt_float_to_fp8(amax / 6.f * ga, __NV_SATFINITE, __NV_E4M3);
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(se, __NV_E4M3);
  const float sv = __half2float(*reinterpret_cast<const __half*>(&hr));
  const float inv = sv > 0.f ? ga / sv : 0.f;
  uint8_t q8[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q8[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
  }
  *reinterpret_cast<uint2*>(q + (size_t)m * (K >> 1) + (size_t)b * 8) = *reinterpret_cast<const uint2*>(q8);
  s[swz_off(m, b, cols4)] = (uint8_t)se;
}

__global__ void mul_sigmoid_gate_k(bf16* __restrict__ x, const bf16* __restrict__ gate, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = bf2f(gate[i]);
  const float s = 1.f / (1.f + expf(-g));
  x[i] = f2bf(bf2f(x[i]) * s);
}

__global__ void mul_sigmoid_gate_strided_k(bf16* __restrict__ x, const bf16* __restrict__ gate, int rows, int cols, int ldg) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)rows * cols;
  if (i >= tot) return;
  const int m = (int)(i / cols);
  const int c = (int)(i % cols);
  const float g = bf2f(gate[(size_t)m * ldg + c]);
  const float s = 1.f / (1.f + expf(-g));
  x[i] = f2bf(bf2f(x[i]) * s);
}

__global__ void scale_softcap_k(float* __restrict__ l, size_t n, float mult, float cap) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = l[i] * mult;
  if (cap > 0.f) v = cap * tanhf(v / cap);
  l[i] = v;
}

// ---- Argmax + Max + SumExp (64 blocks per row, 2-stage) ----------------------------------------------------------------
__global__ void argmax_part_k(const float* __restrict__ l, int V, float* __restrict__ part) {
  __shared__ float sm[8];
  __shared__ int32_t si[8];
  const int m = blockIdx.y, b = blockIdx.x;
  const float* row = l + (size_t)m * V;
  float mx = -INFINITY;
  int32_t id = 0;
  for (int i = b * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
    const float v = row[i];
    if (v > mx || (v == mx && i < id)) { mx = v; id = i; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float vm = __shfl_xor_sync(0xffffffffu, mx, o);
    const int32_t vi = __shfl_xor_sync(0xffffffffu, id, o);
    if (vm > mx || (vm == mx && vi < id)) { mx = vm; id = vi; }
  }
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) { sm[w] = mx; si[w] = id; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = sm[0]; int32_t gid = si[0];
    for (int i = 1; i < 8; ++i) {
      if (sm[i] > gmx || (sm[i] == gmx && si[i] < gid)) { gmx = sm[i]; gid = si[i]; }
    }
    sm[0] = gmx; si[0] = gid;
  }
  __syncthreads();
  const float bmx = sm[0];
  float se = 0.f;
  for (int i = b * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
    se += expf(row[i] - bmx);
  }
  const float bse = cu::block_allreduce<8>(se, sm, 0.f);
  if (threadIdx.x == 0) {
    float* p = part + ((size_t)m * 64 + b) * 3;
    p[0] = bmx;
    p[1] = bse;
    p[2] = __int_as_float(si[0]);
  }
}

__global__ void argmax_reduce_k(const float* __restrict__ part, int M, int32_t* __restrict__ arg,
                                float* __restrict__ rmax, float* __restrict__ rsum) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const float* p = part + (size_t)m * 64 * 3;
  float gmx = -INFINITY;
  int32_t gid = 0;
  for (int b = 0; b < 64; ++b) {
    const float mx = p[b * 3];
    const int32_t id = __float_as_int(p[b * 3 + 2]);
    if (mx > gmx || (mx == gmx && id < gid)) { gmx = mx; gid = id; }
  }
  float gse = 0.f;
  for (int b = 0; b < 64; ++b) {
    const float mx = p[b * 3];
    const float se = p[b * 3 + 1];
    if (mx > -INFINITY) gse += se * expf(mx - gmx);
  }
  arg[m] = gid;
  if (rmax) rmax[m] = gmx;
  if (rsum) rsum[m] = gse;
}

__global__ void apply_seq_penalties_k(float* __restrict__ logits, int V, int row_begin, int row_end,
                                      const int32_t* __restrict__ ids, const float* __restrict__ deltas, int count) {
  const int r = row_begin + blockIdx.y;
  if (r >= row_end) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int32_t tid = ids[i];
  if (tid >= 0 && tid < V) logits[(size_t)r * V + tid] -= deltas[i];
}

__global__ void apply_extra_penalties_k(float* __restrict__ logits, int V, const int32_t* __restrict__ rows,
                                        const int32_t* __restrict__ toks, const float* __restrict__ deltas, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int32_t r = rows[i], tid = toks[i];
  if (r >= 0 && tid >= 0 && tid < V) logits[(size_t)r * V + tid] -= deltas[i];
}

}  // namespace

void embed_nvfp4(const Nvfp4Mat& E, const int32_t* ids, int M, bool normalize, float eps, bf16* out, int ldo, cudaStream_t st) {
  if (M <= 0) return;
  embed_nvfp4_k<<<M, 256, 0, st>>>(E.packed, E.scales, E.scale2, E.N, E.K, ids, normalize, eps, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

void nvfp4_w4a16_gemv(const Nvfp4Mat& W, const bf16* x, int ldx, int M, bf16* yb, float* yf, int ldy,
                      cudaStream_t st, float mult, float softcap, void* x_f16_scratch) {
  if (M <= 0) return;
  HIVE_CHECK(W.K % 32 == 0, "glimmer nvfp4_w4a16_gemv: K must be multiple of 32");
  const SegInfo seg = make_seg_info(W);
  if (x_f16_scratch != nullptr && (W.K % 512) == 0) {
    const int grid = (W.N + 15) / 16;
    __half* xf = static_cast<__half*>(x_f16_scratch);
    const int step_m = (M > 16) ? 32 : 16;
    for (int m0 = 0; m0 < M; m0 += step_m) {
      const int mc = std::min(step_m, M - m0);
      const bf16* xm = x + (size_t)m0 * ldx;
      const size_t n8 = (size_t)mc * (W.K >> 3);
      bf16_to_f16_k<<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(xm, ldx, xf, mc, W.K);
      bf16* ybm = yb ? (yb + (size_t)m0 * ldy) : nullptr;
      float* yfm = yf ? (yf + (size_t)m0 * ldy) : nullptr;
      if (mc > 16) {
        nvfp4_w4a16_mma32_f16_k<<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
      } else {
        nvfp4_w4a16_mma16_f16_k<<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (W.K % 256 == 0) {
    const int grid = (W.N + 15) / 16;
    for (int m0 = 0; m0 < M; m0 += 16) {
      const int mc = std::min(16, M - m0);
      const bf16* xm = x + (size_t)m0 * ldx;
      bf16* ybm = yb ? (yb + (size_t)m0 * ldy) : nullptr;
      float* yfm = yf ? (yf + (size_t)m0 * ldy) : nullptr;
      nvfp4_w4a16_mma16_k<<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, ldx, mc, ybm, yfm, ldy, mult, softcap);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (M == 1) {
    const int grid = (W.N + 7) / 8;
    nvfp4_w4a16_gemv1_k<<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, x, yb, yf, mult, softcap);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int grid = (W.N + 7) / 8;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mc = std::min(8, M - m0);
    const bf16* xm = x + (size_t)m0 * ldx;
    bf16* ybm = yb ? (yb + (size_t)m0 * ldy) : nullptr;
    float* yfm = yf ? (yf + (size_t)m0 * ldy) : nullptr;
    if (mc == 2) nvfp4_w4a16_gemv_fb_k<2><<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, ldx, mc, ybm, yfm, ldy, mult, softcap);
    else if (mc <= 4) nvfp4_w4a16_gemv_fb_k<4><<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, ldx, mc, ybm, yfm, ldy, mult, softcap);
    else nvfp4_w4a16_gemv_fb_k<8><<<grid, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, ldx, mc, ybm, yfm, ldy, mult, softcap);
  }
  CUDA_CHECK(cudaGetLastError());
}

void nvfp4_w4a4_mma16(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w, const uint8_t* ws,
                      int N, int K, float alpha, bf16* yb, float* yf, int ldy, cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 16 && (K % 512) == 0, "glimmer nvfp4_w4a4_mma16 shape");
  nvfp4_w4a4_mma16_k<<<(N + 15) / 16, 256, 0, st>>>(xq, xs, M, w, ws, N, K, alpha, yb, yf, ldy);
  CUDA_CHECK(cudaGetLastError());
}

void nvfp4_w4a16_dequant(const Nvfp4Mat& W, bf16* out, cudaStream_t st) {
  const SegInfo seg = make_seg_info(W);
  const size_t n_blocks = (size_t)W.N * (W.K >> 4);
  const int blocks = (int)std::min<size_t>((n_blocks + 255) / 256, 65535);
  nvfp4_dequant_k<<<blocks, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, out);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm(const bf16* x, int ldx, const bf16* w, int M, int K, float eps, bf16* out, int ldo, cudaStream_t st) {
  if (M <= 0) return;
  rmsnorm_k<<<M, 256, 0, st>>>(x, ldx, w, K, eps, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

void add_postnorm(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int K, float post_eps, cudaStream_t st,
                  const bf16* next_w, float next_eps, bf16* next_out, int ldo) {
  if (M <= 0) return;
  add_postnorm_k<<<M, 256, 0, st>>>(h, y, ldy, post_w, K, post_eps, next_w, next_eps, next_out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul(const bf16* gate, int ldg, const bf16* up, int ldu, int M, int I, bf16* out, int ldo, cudaStream_t st) {
  const size_t tot = (size_t)M * I;
  if (tot == 0) return;
  silu_mul_k<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gate, ldg, up, ldu, M, I, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul_quant_nvfp4_rm(const bf16* gate, const bf16* up, int M, int I, float ga, uint8_t* q, uint8_t* s, cudaStream_t st) {
  const size_t tot = (size_t)M * (I >> 4);
  if (tot == 0) return;
  silu_mul_quant_nvfp4_k<false, false><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gate, up, M, M, I, ga, q, s, 0);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul_quant_nvfp4_swz(const bf16* gate, const bf16* up, int M, int I, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st) {
  const int nb = I >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const size_t tot = (size_t)M * nb;
  if (tot == 0) return;
  silu_mul_quant_nvfp4_k<true, false><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gate, up, M, M, I, ga, q, s_swz, cols4);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul_gu(const bf16* gu, int M, int I, bf16* out, cudaStream_t st) {
  const size_t tot = (size_t)M * I;
  if (tot == 0) return;
  silu_mul_k<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gu, 2 * I, gu + I, 2 * I, M, I, out, I);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul_gu_quant_nvfp4_rm(const bf16* gu, int M, int I, float ga, uint8_t* q, uint8_t* s, cudaStream_t st) {
  const size_t tot = (size_t)M * (I >> 4);
  if (tot == 0) return;
  silu_mul_quant_nvfp4_k<false, true><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gu, nullptr, M, M, I, ga, q, s, 0);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul_gu_quant_nvfp4_swz(const bf16* gu, int M, int I, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st, int M_pad) {
  const int nb = I >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const int rows = (M_pad > M) ? M_pad : M;
  const size_t tot = (size_t)rows * nb;
  if (tot == 0) return;
  silu_mul_quant_nvfp4_k<true, true><<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gu, nullptr, M, rows, I, ga, q, s_swz, cols4);
  CUDA_CHECK(cudaGetLastError());
}

void quant_nvfp4_swz_fast(const bf16* x, int ldx, int M, int M_pad, int K, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st) {
  if (M <= 0) return;
  const int nb = K >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const int rows = (M_pad > M) ? M_pad : M;
  const size_t tot = (size_t)rows * nb;
  quant_nvfp4_swz_fast_k<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(x, ldx, M, rows, K, ga, q, s_swz, cols4);
  CUDA_CHECK(cudaGetLastError());
}

void mul_sigmoid_gate(bf16* attn_out, const bf16* gate, size_t n, cudaStream_t st) {
  if (n == 0) return;
  mul_sigmoid_gate_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(attn_out, gate, n);
  CUDA_CHECK(cudaGetLastError());
}

void mul_sigmoid_gate_strided(bf16* attn_out, const bf16* gate, int rows, int cols, int ldg, cudaStream_t st) {
  const size_t tot = (size_t)rows * cols;
  if (tot == 0) return;
  mul_sigmoid_gate_strided_k<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(attn_out, gate, rows, cols, ldg);
  CUDA_CHECK(cudaGetLastError());
}

void scale_softcap_f32(float* logits, size_t n, float mult, float cap, cudaStream_t st) {
  if (n == 0) return;
  scale_softcap_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(logits, n, mult, cap);
  CUDA_CHECK(cudaGetLastError());
}

void argmax_sumexp(const float* logits, int M, int V, float* part, int32_t* arg, float* rmax, float* rsum, cudaStream_t st) {
  if (M <= 0) return;
  argmax_part_k<<<dim3(64, M), 256, 0, st>>>(logits, V, part);
  argmax_reduce_k<<<M, 1, 0, st>>>(part, M, arg, rmax, rsum);
  CUDA_CHECK(cudaGetLastError());
}

void apply_seq_penalties_f32(float* logits, int V, int row_begin, int row_end,
                             const int32_t* ids, const float* deltas, int count, cudaStream_t st) {
  if (count <= 0 || row_end <= row_begin) return;
  apply_seq_penalties_k<<<dim3((count + 255) / 256, row_end - row_begin), 256, 0, st>>>(
      logits, V, row_begin, row_end, ids, deltas, count);
  CUDA_CHECK(cudaGetLastError());
}

void apply_extra_penalties_f32(float* logits, int V, const int32_t* rows, const int32_t* toks,
                               const float* deltas, int count, cudaStream_t st) {
  if (count <= 0) return;
  apply_extra_penalties_k<<<(count + 255) / 256, 256, 0, st>>>(logits, V, rows, toks, deltas, count);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::glimmer::k
