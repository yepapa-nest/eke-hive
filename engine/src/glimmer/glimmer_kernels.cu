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

bool gl_pdl_off() {
  static const bool off = [] {
    const char* v = getenv("HIVE_GLIMMER_NO_PDL");
    return v && *v && std::atoi(v) != 0;
  }();
  return off;
}

namespace {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __constant__ float kE2M1[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
};
#endif

// SM89+/SM120 1-cycle hardware E4M3x2 -> IEEE FP16x2 conversion (100% bit-identical to __nv_cvt_fp8_to_halfraw).
__device__ __forceinline__ uint32_t e4m3x2_to_h2_u32(uint16_t s16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out_h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_h2) : "h"(s16));
  return out_h2;
#else
  const __half_raw hr0 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s16 & 0xFFu), __NV_E4M3);
  const __half_raw hr1 = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s16 >> 8), __NV_E4M3);
  return (uint32_t)hr0.x | ((uint32_t)hr1.x << 16);
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f2(uint16_t s16) {
  const uint32_t h2 = e4m3x2_to_h2_u32(s16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  return e4m3x2_to_f2(static_cast<uint16_t>(b)).x;
}

// 4-shuffle butterfly 4x4 transpose across 4-lane quad (q = lane & 3): 4x fewer MIO warp shuffles than 16x __shfl_sync.
// Input: lane q holds wv = {M[q][0], M[q][1], M[q][2], M[q][3]}.
// Output: lane q gets b0_0=M[0][q], b1_0=M[1][q], b0_1=M[2][q], b1_1=M[3][q] (100% bit-identical).
__device__ __forceinline__ void gl_transpose4x4_quad(uint4 wv, int q,
                                                     uint32_t& b0_0, uint32_t& b1_0,
                                                     uint32_t& b0_1, uint32_t& b1_1) {
  const bool p1 = (q & 1) != 0;
  const bool p2 = (q & 2) != 0;
  const uint32_t rA = __shfl_xor_sync(0xffffffffu, p1 ? wv.x : wv.y, 1);
  const uint32_t rB = __shfl_xor_sync(0xffffffffu, p1 ? wv.z : wv.w, 1);
  const uint32_t a0 = p1 ? rA : wv.x;
  const uint32_t a1 = p1 ? wv.y : rA;
  const uint32_t a2 = p1 ? rB : wv.z;
  const uint32_t a3 = p1 ? wv.w : rB;
  const uint32_t rC = __shfl_xor_sync(0xffffffffu, p2 ? a0 : a2, 2);
  const uint32_t rD = __shfl_xor_sync(0xffffffffu, p2 ? a1 : a3, 2);
  b0_0 = p2 ? rC : a0;
  b0_1 = p2 ? a2 : rC;
  b1_0 = p2 ? rD : a1;
  b1_1 = p2 ? a3 : rD;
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
// Register-resident single-pass vectorized gather for K % 16 == 0, (K >> 4) <= 448, ldo % 8 == 0 (Glimmer K=6656):
// eliminates global re-read of dst on normalize=true and uses coalesced uint2 weight loads + uint4 bf16 stores.
__global__ void __launch_bounds__(448)
embed_nvfp4_reg16_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float scale2,
                    int vocab, int K, const int32_t* __restrict__ ids, bool normalize, float eps,
                    bf16* __restrict__ out, int ldo) {
  __shared__ float red[14];
  const int m = (int)blockIdx.x;
  const int nb = K >> 4;
  const int b = (int)threadIdx.x;
  const bool active = (b < nb);
  gl_pdl_wait();
  gl_pdl_trigger();
  const int id = ids[m];
  const int safe_id = (id >= 0 && id < vocab) ? id : 0;
  bf16* dst = out + (size_t)m * ldo + (b << 4);

  __nv_bfloat162 o0[4], o1[4];
  float sq = 0.f;
  if (active) {
    const uint8_t* wr = W + (size_t)safe_id * (K >> 1) + (size_t)b * 8;
    const uint8_t s_byte = __ldg(S + (size_t)safe_id * nb + b);
    const float sc = e4m3_to_f32(s_byte) * scale2;
    const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(wr));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 v0 = e2m1x2_to_f32(static_cast<uint8_t>((w8.x >> (8 * j)) & 0xFFu));
      const float2 v1 = e2m1x2_to_f32(static_cast<uint8_t>((w8.y >> (8 * j)) & 0xFFu));
      o0[j] = __floats2bfloat162_rn(v0.x * sc, v0.y * sc);
      o1[j] = __floats2bfloat162_rn(v1.x * sc, v1.y * sc);
      if (normalize) {
        const float2 f0 = __bfloat1622float2(o0[j]);
        const float2 f1 = __bfloat1622float2(o1[j]);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
    }
    if (!normalize) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o0);
      *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(o1);
    }
  }
  if (!normalize) return;
  const float sum = cu::block_allreduce<14>(sq, red, 0.f);
  if (!active) return;
  const float rs = rsqrtf(sum / (float)K + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f0 = __bfloat1622float2(o0[j]);
    const float2 f1 = __bfloat1622float2(o1[j]);
    o0[j] = __floats2bfloat162_rn(f0.x * rs, f0.y * rs);
    o1[j] = __floats2bfloat162_rn(f1.x * rs, f1.y * rs);
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o0);
  *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(o1);
}

__global__ void embed_nvfp4_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float scale2,
                              int vocab, int K, const int32_t* __restrict__ ids, bool normalize, float eps,
                              bf16* __restrict__ out, int ldo) {
  __shared__ float red[8];
  const int m = blockIdx.x;
  gl_pdl_wait();
  gl_pdl_trigger();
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
  int end[Nvfp4Mat::kMaxSegs];
  float s2[Nvfp4Mat::kMaxSegs];
  __device__ __forceinline__ float get(int n) const {
    if (n_segs <= 1 || n < end[0]) return s2[0];
    if (n_segs == 2 || n < end[1]) return s2[1];
    if (n_segs == 3 || n < end[2]) return s2[2];
    if (n_segs == 4 || n < end[3]) return s2[3];
    if (n_segs == 5 || n < end[4]) return s2[4];
    if (n_segs == 6 || n < end[5]) return s2[5];
    if (n_segs == 7 || n < end[6]) return s2[6];
    if (n_segs == 8 || n < end[7]) return s2[7];
    if (n_segs == 9 || n < end[8]) return s2[8];
    if (n_segs == 10 || n < end[9]) return s2[9];
    if (n_segs == 11 || n < end[10]) return s2[10];
    return s2[11];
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
    for (int i = 0; i < Nvfp4Mat::kMaxSegs; ++i) {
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

__device__ __forceinline__ uint4 gl_ld_cs_u4(const void* p) {
  uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
}

__device__ __forceinline__ uint32_t gl_smem_ptr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void gl_ldmatrix_x4_f16(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(gl_smem_ptr(p)));
}

__device__ __forceinline__ void gl_cp_async16(void* smem_ptr, const void* glob_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(gl_smem_ptr(smem_ptr)), "l"(glob_ptr));
}

__device__ __forceinline__ void gl_cp_async16_pred(void* smem_ptr, const void* glob_ptr, bool pred) {
  const int src_sz = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(gl_smem_ptr(smem_ptr)), "l"(glob_ptr), "r"(src_sz));
}

__device__ __forceinline__ void gl_cp_async8_pred(void* smem_ptr, const void* glob_ptr, bool pred) {
  const int src_sz = pred ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(gl_smem_ptr(smem_ptr)), "l"(glob_ptr), "r"(src_sz));
}

__device__ __forceinline__ void gl_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void gl_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__global__ void bf16_to_f16_pad_k(const bf16* __restrict__ src, int ldx, __half* __restrict__ dst, int M, int M_pad, int K) {
  const int k8 = K >> 3;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)M_pad * k8) return;
  const int m = (int)(idx / k8);
  const int c8 = (int)(idx - (size_t)m * k8) << 3;
  gl_pdl_wait();
  gl_pdl_trigger();
  if (m >= M) {
    *reinterpret_cast<uint4*>(dst + (size_t)m * K + c8) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const uint4 bv = __ldg(reinterpret_cast<const uint4*>(src + (size_t)m * ldx + c8));
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
  __half2 hp[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(bp[j]);
    hp[j] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f), fminf(fmaxf(f.y, -65504.f), 65504.f));
  }
  *reinterpret_cast<uint4*>(dst + (size_t)m * K + c8) = *reinterpret_cast<const uint4*>(hp);
}

__device__ __forceinline__ uint8_t gl_f32_ceil_pow2_e8m0(float v) {
  if (!(v > 0.0f)) return 0u;
  const uint32_t bits = __float_as_uint(v);
  int exp = (int)((bits >> 23) & 0xFFu);
  if ((bits & 0x7FFFFFu) != 0u) ++exp;
  if (exp < 0) exp = 0;
  if (exp > 254) exp = 254;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t gl_cvt_f32x2_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
#else
  const __nv_fp8_storage_t lo = __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8_storage_t hi = __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3);
  return (uint16_t)lo | ((uint16_t)hi << 8);
#endif
}

// ---- SM120 Tier-A: 1-warp-per-row coalesced uint4 + HW e2m1 NVFP4 W4A16 GEMV (M <= 2, up to 1,845 GB/s, STACK:0) ------
template <int MAX_M>
__global__ void __launch_bounds__(128, 6)
nvfp4_w4a16_u4_vec_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                     const bf16* __restrict__ X, int M, bf16* __restrict__ yb, float* __restrict__ yf,
                     int ldy, float mult, float softcap) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)n * (K >> 1));
  const uint16_t* sr = reinterpret_cast<const uint16_t*>(S + (size_t)n * (K >> 4));
  const int chunks = K >> 5;  // K / 32

  // Overlap initial read-only NVFP4 weight + scale HBM fetch with predecessor kernel tail via CUDA 13 PDL.
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
  uint16_t s0 = 0u;
  if (lane < chunks) {
    q0 = gl_ld_cs_u4(wr + lane);
    s0 = __ldg(sr + lane);
  }
  gl_pdl_wait();

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

  for (int c = lane; c < chunks; c += 32) {
    const uint4 q = (c == lane) ? q0 : gl_ld_cs_u4(wr + c);
    const uint16_t s16 = (c == lane) ? s0 : __ldg(sr + c);
    const float2 sc = e4m3x2_to_f2(s16);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m >= M) break;
      const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)m * K) + c * 4;
      float lo = 0.f, hi = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 xv = __ldg(x4 + j);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const uint32_t wd = words[j];
        float d8 = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float2 fw = __half22float2(e2m1x2_to_h2(static_cast<uint8_t>((wd >> (8 * b)) & 0xFF)));
          const float2 fx = __bfloat1622float2(xp[b]);
          d8 = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, d8));
        }
        if (j < 2) lo += d8; else hi += d8;
      }
      acc[m] = fmaf(lo, sc.x, fmaf(hi, sc.y, acc[m]));
    }
  }

  gl_pdl_trigger();
  const float out_scale = seg.get(n) * mult;
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m >= M) break;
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

// ---- SM120 Tier-B: SMEM-X + 4N x 2K (BN=32, 256T) NVFP4 W4A16 TensorCore GEMM (3 <= M <= 64, 1,419-1,710 GB/s, STACK:0)
// Eliminates separate bf16_to_f16_k launch and L2 activation thrashing; reads NVFP4 weights ONCE for up to 64 rows.
template <int M_TILES>
__global__ void __launch_bounds__(256)
nvfp4_w4a16_ks2_bn32_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                       const bf16* __restrict__ X, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                       int ldy, float mult, float softcap) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BK = 128;
  constexpr int XS = BK + 8;  // 136 halfs (bank-conflict-free)
  __shared__ __align__(128) __half sX[2][M_MAX * XS];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw_id = warp & 3;
  const int sl = warp >> 2;
  const int n0 = (blockIdx.x * 4 + nw_id) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int kb = K >> 1;
  const int kg = K >> 4;
  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * kb;
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * kg;

  float acc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

  const int lm_r = lane & 15;
  const int lm_c = (lane >> 4) * 8;
  const int k_tiles = K >> 7;  // K / 128 (even because K % 256 == 0)

  for (int kt2 = 0; kt2 < k_tiles; kt2 += 2) {
    const int half_id = tid >> 7;
    const int ltid = tid & 127;
    const int k0 = (kt2 + half_id) << 7;
    __half* base = sX[half_id];
    for (int idx = ltid; idx < M_MAX * 16; idx += 128) {
      const int m = idx >> 4;
      const int c8 = (idx & 15) << 3;
      __half* dst = base + m * XS + c8;
      if (m < m_cnt) {
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0 + c8));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __half2 hp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(bp[j]);
          hp[j] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f), fminf(fmaxf(f.y, -65504.f), 65504.f));
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(hp);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int my_kt = kt2 + sl;
    const uint4 wv = gl_ld_cs_u4(wr + (size_t)my_kt * 64 + q * 16);
    const uint16_t sv = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)my_kt * 8 + q * 2));
    const uint32_t my_sc01 = e4m3x2_to_h2_u32(sv);
    __syncthreads();

    const __half* sxb = sX[sl];
#pragma unroll
    for (int sq = 0; sq < 4; ++sq) {
      const int src_lane = (r << 2) | sq;
      const uint32_t w0 = __shfl_sync(0xffffffffu, wv.x, src_lane);
      const uint32_t w1 = __shfl_sync(0xffffffffu, wv.y, src_lane);
      const uint32_t w2 = __shfl_sync(0xffffffffu, wv.z, src_lane);
      const uint32_t w3 = __shfl_sync(0xffffffffu, wv.w, src_lane);
      const uint32_t sc01 = __shfl_sync(0xffffffffu, my_sc01, src_lane);
      {
        const uint32_t s_lo = sc01 & 0xFFFFu;
        const uint32_t sc2_u = s_lo | (s_lo << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w0 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w1 >> (8 * q)) & 0xFF)), sc2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
        const int kc = (sq * 2) * 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint32_t a[4];
          gl_ldmatrix_x4_f16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
          mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
        }
      }
      {
        const uint32_t s_hi = sc01 >> 16;
        const uint32_t sc2_u = s_hi | (s_hi << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w2 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w3 >> (8 * q)) & 0xFF)), sc2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
        const int kc = (sq * 2 + 1) * 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint32_t a[4];
          gl_ldmatrix_x4_f16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
          mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

  float* red = reinterpret_cast<float*>(&sX[0][0]);
  if (sl == 1) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m0 = mt * 16 + r, m1 = m0 + 8;
      red[(nw_id * M_MAX + m0) * 8 + 2 * q] = acc[mt][0];
      red[(nw_id * M_MAX + m0) * 8 + 2 * q + 1] = acc[mt][1];
      red[(nw_id * M_MAX + m1) * 8 + 2 * q] = acc[mt][2];
      red[(nw_id * M_MAX + m1) * 8 + 2 * q + 1] = acc[mt][3];
    }
  }
  __syncthreads();
  if (sl == 0) {
    const int c0 = n0 + 2 * q;
    const int c1 = c0 + 1;
    const float sc0 = (c0 < N) ? (seg.get(c0) * mult) : 0.f;
    const float sc1 = (c1 < N) ? (seg.get(c1) * mult) : 0.f;
    auto store = [&](int m, int c, float v, float sc) {
      v *= sc;
      if (softcap > 0.f) v = softcap * tanhf(v / softcap);
      if (yb) yb[(size_t)m * ldy + c] = f2bf(v);
      if (yf) yf[(size_t)m * ldy + c] = v;
    };
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m0 = mt * 16 + r, m1 = m0 + 8;
      if (m0 < m_cnt) {
        if (c0 < N) store(m0, c0, acc[mt][0] + red[(nw_id * M_MAX + m0) * 8 + 2 * q], sc0);
        if (c1 < N) store(m0, c1, acc[mt][1] + red[(nw_id * M_MAX + m0) * 8 + 2 * q + 1], sc1);
      }
      if (m1 < m_cnt) {
        if (c0 < N) store(m1, c0, acc[mt][2] + red[(nw_id * M_MAX + m1) * 8 + 2 * q], sc0);
        if (c1 < N) store(m1, c1, acc[mt][3] + red[(nw_id * M_MAX + m1) * 8 + 2 * q + 1], sc1);
      }
    }
  }
}

// ---- SM120 Tier-C: Wide-N (lm_head) M=33..64 Single-Buffer BN=64 (8 warps, REG:48, STACK:0, 4.17x vs old!) -------------
template <int M_TILES>
__global__ void __launch_bounds__(256)
nvfp4_w4a16_smemx_bn64_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                         const bf16* __restrict__ X, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                         int ldy, float mult, float softcap) {
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BK = 128;
  constexpr int XS = BK + 8;
  __shared__ __align__(128) __half sX[M_MAX * XS];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = (blockIdx.x * 8 + warp) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int kb = K >> 1;
  const int kg = K >> 4;
  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * kb;
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * kg;

  float acc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

  const int lm_r = lane & 15;
  const int lm_c = (lane >> 4) * 8;
  const int k_tiles = K >> 7;

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int k0 = kt << 7;
    for (int idx = tid; idx < M_MAX * 16; idx += 256) {
      const int m = idx >> 4;
      const int c8 = (idx & 15) << 3;
      __half* dst = sX + m * XS + c8;
      if (m < m_cnt) {
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0 + c8));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __half2 hp[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(bp[j]);
          hp[j] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f), fminf(fmaxf(f.y, -65504.f), 65504.f));
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(hp);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const uint4 wv = gl_ld_cs_u4(wr + (size_t)kt * 64 + q * 16);
    const uint16_t sv = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)kt * 8 + q * 2));
    const uint32_t my_sc01 = e4m3x2_to_h2_u32(sv);
    __syncthreads();

#pragma unroll
    for (int sq = 0; sq < 4; ++sq) {
      const int src_lane = (r << 2) | sq;
      const uint32_t w0 = __shfl_sync(0xffffffffu, wv.x, src_lane);
      const uint32_t w1 = __shfl_sync(0xffffffffu, wv.y, src_lane);
      const uint32_t w2 = __shfl_sync(0xffffffffu, wv.z, src_lane);
      const uint32_t w3 = __shfl_sync(0xffffffffu, wv.w, src_lane);
      const uint32_t sc01 = __shfl_sync(0xffffffffu, my_sc01, src_lane);
      {
        const uint32_t s_lo = sc01 & 0xFFFFu;
        const uint32_t sc2_u = s_lo | (s_lo << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w0 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w1 >> (8 * q)) & 0xFF)), sc2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
        const int kc = (sq * 2) * 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint32_t a[4];
          gl_ldmatrix_x4_f16(a, sX + (mt * 16 + lm_r) * XS + kc + lm_c);
          mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
        }
      }
      {
        const uint32_t s_hi = sc01 >> 16;
        const uint32_t sc2_u = s_hi | (s_hi << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w2 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w3 >> (8 * q)) & 0xFF)), sc2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
        const int kc = (sq * 2 + 1) * 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint32_t a[4];
          gl_ldmatrix_x4_f16(a, sX + (mt * 16 + lm_r) * XS + kc + lm_c);
          mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

  const int c0 = n0 + 2 * q;
  const int c1 = c0 + 1;
  const float sc0 = (c0 < N) ? (seg.get(c0) * mult) : 0.f;
  const float sc1 = (c1 < N) ? (seg.get(c1) * mult) : 0.f;
  auto store = [&](int m, int c, float v, float sc) {
    v *= sc;
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    if (yb) yb[(size_t)m * ldy + c] = f2bf(v);
    if (yf) yf[(size_t)m * ldy + c] = v;
  };
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    const int m0 = mt * 16 + r, m1 = m0 + 8;
    if (m0 < m_cnt) {
      if (c0 < N) store(m0, c0, acc[mt][0], sc0);
      if (c1 < N) store(m0, c1, acc[mt][1], sc1);
    }
    if (m1 < m_cnt) {
      if (c0 < N) store(m1, c0, acc[mt][2], sc0);
      if (c1 < N) store(m1, c1, acc[mt][3], sc1);
    }
  }
}

// ---- SM120 Tier-D: Pre-converted FP16 + cp.async Double-Buffered/KS W4A16 GEMM (1.22x-1.50x faster, d=0.0000, STACK:0) -
template <int M_TILES, int NW, int KS, bool FORCE_DBL = false, bool MTILE_X = false, bool PF2_W = false>
__global__ void __launch_bounds__(256)
nvfp4_w4a16_cpasync_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                      const __half* __restrict__ Xf, int m_cnt, bf16* __restrict__ yb, float* __restrict__ yf,
                      int ldy, float mult, float softcap) {
  static_assert(NW * KS == 8, "NW * KS must be 8");
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BK = 128;
  constexpr int XS = BK + 8;
  // Keep SMEM <= 17.4 KiB/CTA by default (6 CTAs/SM at <1,4,2>, 5 CTAs/SM at <2,4,2>); allow FORCE_DBL explicitly.
  constexpr bool DBL_KS = (KS > 1) && FORCE_DBL;
  constexpr int NBUF = (KS == 1) ? 2 : (DBL_KS ? (2 * KS) : KS);
  __shared__ __align__(128) __half sX[NBUF][M_MAX * XS];

  const int n_blk = MTILE_X ? (int)blockIdx.y : (int)blockIdx.x;
  const int m_blk = MTILE_X ? (int)blockIdx.x : (int)blockIdx.y;
  const int m_base = m_blk * M_MAX;
  if (m_base >= m_cnt) return;
  Xf += (size_t)m_base * K;
  if (yb) yb += (size_t)m_base * ldy;
  if (yf) yf += (size_t)m_base * ldy;
  m_cnt = min(M_MAX, m_cnt - m_base);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw_id = warp / KS;
  const int sl = warp % KS;
  const int n0 = (n_blk * NW + nw_id) * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * (K >> 1);
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * (K >> 4);

  float acc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

  const int lm_r = lane & 15;
  const int lm_c = (lane >> 4) * 8;
  const int k_tiles = K >> 7;

  auto compute_tile = [&](const __half* sxb, uint4 wv, uint16_t sv) {
    const uint32_t my_sc01 = e4m3x2_to_h2_u32(sv);
#pragma unroll
    for (int sq = 0; sq < 4; ++sq) {
      const int src_lane = (r << 2) | sq;
      const uint32_t w0 = __shfl_sync(0xffffffffu, wv.x, src_lane);
      const uint32_t w1 = __shfl_sync(0xffffffffu, wv.y, src_lane);
      const uint32_t w2 = __shfl_sync(0xffffffffu, wv.z, src_lane);
      const uint32_t w3 = __shfl_sync(0xffffffffu, wv.w, src_lane);
      const uint32_t sc01 = __shfl_sync(0xffffffffu, my_sc01, src_lane);
      {
        const uint32_t s_lo = sc01 & 0xFFFFu;
        const uint32_t sc2_u = s_lo | (s_lo << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w0 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w1 >> (8 * q)) & 0xFF)), sc2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
        const int kc = (sq * 2) * 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint32_t a[4];
          gl_ldmatrix_x4_f16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
          mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
        }
      }
      {
        const uint32_t s_hi = sc01 >> 16;
        const uint32_t sc2_u = s_hi | (s_hi << 16);
        const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
        const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w2 >> (8 * q)) & 0xFF)), sc2);
        const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w3 >> (8 * q)) & 0xFF)), sc2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
        const int kc = (sq * 2 + 1) * 16;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint32_t a[4];
          gl_ldmatrix_x4_f16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
          mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
        }
      }
    }
  };

  auto store_pair = [&](int m, int c0, float v0, float v1, float sc0, float sc1) {
    v0 *= sc0;
    v1 *= sc1;
    if (softcap > 0.f) {
      v0 = softcap * tanhf(v0 / softcap);
      v1 = softcap * tanhf(v1 / softcap);
    }
    if (c0 + 1 < N && ((ldy & 1) == 0)) {
      if (yb) *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)m * ldy + c0) = __floats2bfloat162_rn(v0, v1);
      if (yf) *reinterpret_cast<float2*>(yf + (size_t)m * ldy + c0) = make_float2(v0, v1);
    } else {
      if (yb) { yb[(size_t)m * ldy + c0] = f2bf(v0); if (c0 + 1 < N) yb[(size_t)m * ldy + c0 + 1] = f2bf(v1); }
      if (yf) { yf[(size_t)m * ldy + c0] = v0; if (c0 + 1 < N) yf[(size_t)m * ldy + c0 + 1] = v1; }
    }
  };

  if constexpr (KS == 1) {
    auto load_stage = [&](int stage, int kt) {
      const int k0 = kt << 7;
      __half* base = sX[stage];
      for (int idx = tid; idx < M_MAX * 16; idx += 256) {
        const int m = idx >> 4;
        const int c8 = (idx & 15) << 3;
        gl_cp_async16(base + m * XS + c8, Xf + (size_t)m * K + k0 + c8);
      }
      gl_cp_async_commit();
    };
    // Prefetch first K-tile of immutable NVFP4 weights before PDL wait so HBM weight latency overlaps predecessor tail.
    uint4 wv_cur = gl_ld_cs_u4(wr + q * 16);
    uint16_t sv_cur = __ldg(reinterpret_cast<const uint16_t*>(wsr + q * 2));
    gl_pdl_wait();
    load_stage(0, 0);
    gl_cp_async_wait<0>();
    __syncthreads();
    for (int kt = 0; kt < k_tiles; ++kt) {
      const int cur = kt & 1, nxt = cur ^ 1;
      uint4 wv_nxt;
      uint16_t sv_nxt;
      if (kt + 1 < k_tiles) {
        load_stage(nxt, kt + 1);
        wv_nxt = gl_ld_cs_u4(wr + (size_t)(kt + 1) * 64 + q * 16);
        sv_nxt = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)(kt + 1) * 8 + q * 2));
      }
      compute_tile(sX[cur], wv_cur, sv_cur);
      if (kt + 1 < k_tiles) {
        gl_cp_async_wait<0>();
        __syncthreads();
        wv_cur = wv_nxt;
        sv_cur = sv_nxt;
      }
    }
    gl_pdl_trigger();
    const int c0 = n0 + 2 * q;
    if (c0 < N) {
      const float sc0 = seg.get(c0) * mult;
      const float sc1 = (c0 + 1 < N) ? (seg.get(c0 + 1) * mult) : 0.f;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + r, m1 = m0 + 8;
        if (m0 < m_cnt) store_pair(m0, c0, acc[mt][0], acc[mt][1], sc0, sc1);
        if (m1 < m_cnt) store_pair(m1, c0, acc[mt][2], acc[mt][3], sc0, sc1);
      }
    }
  } else if constexpr (DBL_KS) {
    auto issue_ks_stage = [&](int stg, int kt0) {
      const int rem = min(KS, k_tiles - kt0);
      const int base_slot = stg * KS;
      for (int idx = tid; idx < rem * M_MAX * 16; idx += 256) {
        const int st = idx / (M_MAX * 16);
        const int rem2 = idx - st * (M_MAX * 16);
        const int m = rem2 >> 4;
        const int c8 = (rem2 & 15) << 3;
        gl_cp_async16(sX[base_slot + st] + m * XS + c8, Xf + (size_t)m * K + ((kt0 + st) << 7) + c8);
      }
      gl_cp_async_commit();
    };
    if (k_tiles > 0) {
      uint4 wv_cur = make_uint4(0u, 0u, 0u, 0u);
      uint16_t sv_cur = 0;
      if (sl < min(KS, k_tiles)) {
        wv_cur = gl_ld_cs_u4(wr + (size_t)sl * 64 + q * 16);
        sv_cur = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)sl * 8 + q * 2));
      }
      uint4 wv_pf = make_uint4(0u, 0u, 0u, 0u);
      uint16_t sv_pf = 0;
      if constexpr (PF2_W) {
        if (KS < k_tiles && sl < min(KS, k_tiles - KS)) {
          const int kt1 = KS + sl;
          wv_pf = gl_ld_cs_u4(wr + (size_t)kt1 * 64 + q * 16);
          sv_pf = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)kt1 * 8 + q * 2));
        }
      }
      gl_pdl_wait();
      issue_ks_stage(0, 0);
      gl_cp_async_wait<0>();
      __syncthreads();

      for (int kt0 = 0, step = 0; kt0 < k_tiles; kt0 += KS, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int rem = min(KS, k_tiles - kt0);
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sv_nxt = 0;
        if (kt0 + KS < k_tiles) {
          const int kt_nxt = kt0 + KS;
          issue_ks_stage(nxt, kt_nxt);
          if constexpr (PF2_W) {
            wv_nxt = wv_pf;
            sv_nxt = sv_pf;
            wv_pf = make_uint4(0u, 0u, 0u, 0u);
            sv_pf = 0;
            const int kt_pf2 = kt0 + 2 * KS;
            if (kt_pf2 < k_tiles && sl < min(KS, k_tiles - kt_pf2)) {
              const int my_kt = kt_pf2 + sl;
              wv_pf = gl_ld_cs_u4(wr + (size_t)my_kt * 64 + q * 16);
              sv_pf = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)my_kt * 8 + q * 2));
            }
          } else if (sl < min(KS, k_tiles - kt_nxt)) {
            const int my_kt = kt_nxt + sl;
            wv_nxt = gl_ld_cs_u4(wr + (size_t)my_kt * 64 + q * 16);
            sv_nxt = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)my_kt * 8 + q * 2));
          }
        }
        if (sl < rem) compute_tile(sX[cur * KS + sl], wv_cur, sv_cur);
        if (kt0 + KS < k_tiles) {
          gl_cp_async_wait<0>();
          __syncthreads();
          wv_cur = wv_nxt;
          sv_cur = sv_nxt;
        }
      }
      __syncthreads();
    } else {
      gl_pdl_wait();
    }
    gl_pdl_trigger();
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
    __syncthreads();
    if (sl == 0) {
      const int c0 = n0 + 2 * q;
      if (c0 < N) {
        const float sc0 = seg.get(c0) * mult;
        const float sc1 = (c0 + 1 < N) ? (seg.get(c0 + 1) * mult) : 0.f;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16 + r, m1 = m0 + 8;
          float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
          for (int s = 1; s < KS; ++s) {
            const int base = (nw_id * (KS - 1) + (s - 1)) * M_MAX * 8;
            v0 += red[base + m0 * 8 + 2 * q];
            v1 += red[base + m0 * 8 + 2 * q + 1];
            v2 += red[base + m1 * 8 + 2 * q];
            v3 += red[base + m1 * 8 + 2 * q + 1];
          }
          if (m0 < m_cnt) store_pair(m0, c0, v0, v1, sc0, sc1);
          if (m1 < m_cnt) store_pair(m1, c0, v2, v3, sc0, sc1);
        }
      }
    }
  } else {
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sv0 = 0;
    if (sl < min(KS, k_tiles)) {
      wv0 = gl_ld_cs_u4(wr + (size_t)sl * 64 + q * 16);
      sv0 = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)sl * 8 + q * 2));
    }
    gl_pdl_wait();
    for (int kt0 = 0; kt0 < k_tiles; kt0 += KS) {
      const int rem = min(KS, k_tiles - kt0);
      for (int idx = tid; idx < rem * M_MAX * 16; idx += 256) {
        const int st = idx / (M_MAX * 16);
        const int rem2 = idx - st * (M_MAX * 16);
        const int m = rem2 >> 4;
        const int c8 = (rem2 & 15) << 3;
        gl_cp_async16(sX[st] + m * XS + c8, Xf + (size_t)m * K + ((kt0 + st) << 7) + c8);
      }
      gl_cp_async_commit();
      uint4 wv = make_uint4(0u, 0u, 0u, 0u);
      uint16_t sv = 0;
      if (sl < rem) {
        if (kt0 == 0) {
          wv = wv0;
          sv = sv0;
        } else {
          const int my_kt = kt0 + sl;
          wv = gl_ld_cs_u4(wr + (size_t)my_kt * 64 + q * 16);
          sv = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)my_kt * 8 + q * 2));
        }
      }
      gl_cp_async_wait<0>();
      __syncthreads();
      if (sl < rem) compute_tile(sX[sl], wv, sv);
      __syncthreads();
    }
    gl_pdl_trigger();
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
    __syncthreads();
    if (sl == 0) {
      const int c0 = n0 + 2 * q;
      if (c0 < N) {
        const float sc0 = seg.get(c0) * mult;
        const float sc1 = (c0 + 1 < N) ? (seg.get(c0 + 1) * mult) : 0.f;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16 + r, m1 = m0 + 8;
          float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
          for (int s = 1; s < KS; ++s) {
            const int base = (nw_id * (KS - 1) + (s - 1)) * M_MAX * 8;
            v0 += red[base + m0 * 8 + 2 * q];
            v1 += red[base + m0 * 8 + 2 * q + 1];
            v2 += red[base + m1 * 8 + 2 * q];
            v3 += red[base + m1 * 8 + 2 * q + 1];
          }
          if (m0 < m_cnt) store_pair(m0, c0, v0, v1, sc0, sc1);
          if (m1 < m_cnt) store_pair(m1, c0, v2, v3, sc0, sc1);
        }
      }
    }
  }
}

// ---- SM120 Tier-E: CTA Split-K NVFP4 W4A16 cp.async GEMM (128T, saturates 188 SMs on N=6656/8704, STACK:0) ------------
template <int M_TILES, int NW, int KS>
__global__ void __launch_bounds__(NW * KS * 32)
nvfp4_w4a16_cpasync_sk_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg, int N, int K,
                         const __half* __restrict__ Xf, int m_cnt, float* __restrict__ partial_f32,
                         float mult, int SK) {
  constexpr int NTH = NW * KS * 32;
  constexpr int M_MAX = M_TILES * 16;
  constexpr int BK = 128;
  constexpr int XS = BK + 8;
  __shared__ __align__(128) __half sX[KS][M_MAX * XS];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nw_id = warp / KS;
  const int sl = warp % KS;
  const int n0 = ((int)blockIdx.x * NW + nw_id) * 8;
  const int sk = (int)blockIdx.y;
  const int r = lane >> 2;
  const int q = lane & 3;
  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * (K >> 1);
  const uint8_t* wsr = S + (size_t)min(n0 + r, N - 1) * (K >> 4);

  float acc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

  const int lm_r = lane & 15;
  const int lm_c = (lane >> 4) * 8;
  const int k_tiles = K >> 7;
  const int kt_begin = sk * k_tiles / SK;
  const int kt_end = (sk + 1) * k_tiles / SK;

  // Prefetch first weight tile before PDL wait to overlap HBM latency with predecessor tail.
  uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
  uint16_t sv0 = 0;
  if (kt_begin < kt_end && sl < min(KS, kt_end - kt_begin)) {
    const int my_kt = kt_begin + sl;
    wv0 = gl_ld_cs_u4(wr + (size_t)my_kt * 64 + q * 16);
    sv0 = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)my_kt * 8 + q * 2));
  }
  gl_pdl_wait();

  for (int kt0 = kt_begin; kt0 < kt_end; kt0 += KS) {
    const int rem = min(KS, kt_end - kt0);
    for (int idx = tid; idx < rem * M_MAX * 16; idx += NTH) {
      const int st = idx / (M_MAX * 16);
      const int rem2 = idx - st * (M_MAX * 16);
      const int m = rem2 >> 4;
      const int c8 = (rem2 & 15) << 3;
      gl_cp_async16(sX[st] + m * XS + c8, Xf + (size_t)m * K + ((kt0 + st) << 7) + c8);
    }
    gl_cp_async_commit();
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sv = 0;
    if (sl < rem) {
      if (kt0 == kt_begin) {
        wv = wv0;
        sv = sv0;
      } else {
        const int my_kt = kt0 + sl;
        wv = gl_ld_cs_u4(wr + (size_t)my_kt * 64 + q * 16);
        sv = __ldg(reinterpret_cast<const uint16_t*>(wsr + (size_t)my_kt * 8 + q * 2));
      }
    }
    gl_cp_async_wait<0>();
    __syncthreads();
    if (sl < rem) {
      const uint32_t my_sc01 = e4m3x2_to_h2_u32(sv);
      const __half* sxb = sX[sl];
#pragma unroll
      for (int sq = 0; sq < 4; ++sq) {
        const int src_lane = (r << 2) | sq;
        const uint32_t w0 = __shfl_sync(0xffffffffu, wv.x, src_lane);
        const uint32_t w1 = __shfl_sync(0xffffffffu, wv.y, src_lane);
        const uint32_t w2 = __shfl_sync(0xffffffffu, wv.z, src_lane);
        const uint32_t w3 = __shfl_sync(0xffffffffu, wv.w, src_lane);
        const uint32_t sc01 = __shfl_sync(0xffffffffu, my_sc01, src_lane);
        {
          const uint32_t s_lo = sc01 & 0xFFFFu;
          const uint32_t sc2_u = s_lo | (s_lo << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
          const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w0 >> (8 * q)) & 0xFF)), sc2);
          const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w1 >> (8 * q)) & 0xFF)), sc2);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
          const int kc = (sq * 2) * 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a[4];
            gl_ldmatrix_x4_f16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
            mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
          }
        }
        {
          const uint32_t s_hi = sc01 >> 16;
          const uint32_t sc2_u = s_hi | (s_hi << 16);
          const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc2_u);
          const __half2 hlo = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w2 >> (8 * q)) & 0xFF)), sc2);
          const __half2 hhi = __hmul2(e2m1x2_to_h2(static_cast<uint8_t>((w3 >> (8 * q)) & 0xFF)), sc2);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&hlo);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&hhi);
          const int kc = (sq * 2 + 1) * 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a[4];
            gl_ldmatrix_x4_f16(a, sxb + (mt * 16 + lm_r) * XS + kc + lm_c);
            mma_f16_m16n8k16(acc[mt], a[0], a[1], a[2], a[3], b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }

  gl_pdl_trigger();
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
  __syncthreads();
  if (sl == 0) {
    float* dst = partial_f32 + (size_t)sk * m_cnt * N;
    const int c0 = n0 + 2 * q;
    if (c0 < N) {
      const float sc0 = seg.get(c0) * mult;
      const float sc1 = (c0 + 1 < N) ? (seg.get(c0 + 1) * mult) : 0.f;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + r, m1 = m0 + 8;
        float v0 = acc[mt][0], v1 = acc[mt][1], v2 = acc[mt][2], v3 = acc[mt][3];
#pragma unroll
        for (int s = 1; s < KS; ++s) {
          const int base = (nw_id * (KS - 1) + (s - 1)) * M_MAX * 8;
          v0 += red[base + m0 * 8 + 2 * q];
          v1 += red[base + m0 * 8 + 2 * q + 1];
          v2 += red[base + m1 * 8 + 2 * q];
          v3 += red[base + m1 * 8 + 2 * q + 1];
        }
        if (m0 < m_cnt) {
          if (c0 + 1 < N && ((N & 1) == 0)) {
            *reinterpret_cast<float2*>(dst + (size_t)m0 * N + c0) = make_float2(v0 * sc0, v1 * sc1);
          } else {
            dst[(size_t)m0 * N + c0] = v0 * sc0;
            if (c0 + 1 < N) dst[(size_t)m0 * N + c0 + 1] = v1 * sc1;
          }
        }
        if (m1 < m_cnt) {
          if (c0 + 1 < N && ((N & 1) == 0)) {
            *reinterpret_cast<float2*>(dst + (size_t)m1 * N + c0) = make_float2(v2 * sc0, v3 * sc1);
          } else {
            dst[(size_t)m1 * N + c0] = v2 * sc0;
            if (c0 + 1 < N) dst[(size_t)m1 * N + c0 + 1] = v3 * sc1;
          }
        }
      }
    }
  }
}

// Vectorized float4 Split-K reduction: [SK, M, N] fp32 partials -> [M, ldy] bf16 (L2-resident, ~1.5 us).
template <int SK>
__global__ void reduce_sk_bf16_vec4_k(const float* __restrict__ partial, int M, int N, bf16* __restrict__ out, int ldy) {
  const int n4 = N >> 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)M * n4) return;
  const int m = (int)(idx / n4);
  const int c4 = (int)(idx - (size_t)m * n4);
  const size_t stride4 = (size_t)M * n4;
  gl_pdl_wait();
  gl_pdl_trigger();
  const float4* p4 = reinterpret_cast<const float4*>(partial);
  float4 sum = p4[idx];
#pragma unroll
  for (int s = 1; s < SK; ++s) {
    const float4 v = p4[(size_t)s * stride4 + idx];
    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
  }
  __nv_bfloat162 o2[2] = {__floats2bfloat162_rn(sum.x, sum.y), __floats2bfloat162_rn(sum.z, sum.w)};
  *reinterpret_cast<uint2*>(out + (size_t)m * ldy + (c4 << 2)) = *reinterpret_cast<const uint2*>(o2);
}

// ---- CTA Split-K SM120 NVFP4 W4A4 GEMM for 1 <= M <= 16 (zero syncthreads in K-loop, 128T, saturates 188 SMs, STACK:0) -
template <int NW, int KS, bool USE_SEG = false>
__global__ void __launch_bounds__(NW * KS * 32)
nvfp4_w4a4_nostall16_sk_k(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As, int M,
                          const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K,
                          float alpha, float* __restrict__ partial_f32, int SK, SegInfo seg = {}) {
  constexpr int NTH = NW * KS * 32;
  constexpr int BN = NW * 8;
  __shared__ float part[NW][KS][16][8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tl = warp / KS;
  const int sl = warp % KS;
  const int n0 = (int)blockIdx.x * BN + tl * 8;
  const int sk = (int)blockIdx.y;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int ar = r + 8 * (lane & 1);

  const int kb_stride = K >> 1;
  const int ks_stride = K >> 4;
  const int n_st2 = K >> 7;
  const int tot_slices = SK * KS;
  const int my_slice = sk * KS + sl;
  const int s0 = my_slice * n_st2 / tot_slices;
  const int s1 = (my_slice + 1) * n_st2 / tot_slices;

  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * kb_stride;
  const uint8_t* wsr = Ws + (size_t)min(n0 + r, N - 1) * ks_stride;
  const bool v0 = (r < M), v1 = (r + 8 < M), vs = (ar < M);
  const uint8_t* xa_base = A + (size_t)min(r, M - 1) * kb_stride;
  const uint8_t* xb_base = A + (size_t)min(r + 8, M - 1) * kb_stride;
  const uint8_t* as_base = As + (size_t)min(ar, M - 1) * ks_stride;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int U = 2;
  uint4 wv_init[U];
  uint2 sv_init[U];
  if (s0 < s1) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st2 = min(s0 + u, s1 - 1);
      wv_init[u] = gl_ld_cs_u4(wr + (size_t)st2 * 64 + q * 16);
      sv_init[u] = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)st2 * 8));
    }
  }
  gl_pdl_wait();

  for (int sb = s0; sb < s1; sb += U) {
    uint4 wv[U];
    uint2 sv[U];
    if (sb == s0) {
#pragma unroll
      for (int u = 0; u < U; ++u) { wv[u] = wv_init[u]; sv[u] = sv_init[u]; }
    } else {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int st2 = min(sb + u, s1 - 1);
        wv[u] = gl_ld_cs_u4(wr + (size_t)st2 * 64 + q * 16);
        sv[u] = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)st2 * 8));
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (sb + u >= s1) break;
      const int st2 = sb + u;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      gl_transpose4x4_quad(wv[u], q, b0_0, b1_0, b0_1, b1_1);

      const int bo0 = st2 * 64;
      const uint8_t* xa = xa_base + bo0;
      const uint8_t* xb = xb_base + bo0;
      const uint2 sa = vs ? __ldg(reinterpret_cast<const uint2*>(as_base + (size_t)st2 * 8)) : make_uint2(0u, 0u);
      const uint32_t a0[4] = {
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 4 * q)) : 0u,
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 16 + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 16 + 4 * q)) : 0u,
      };
      mma_nvf4_m16n8k64(acc, a0, b0_0, b1_0, sa.x, sv[u].x);
      const uint32_t a1[4] = {
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 32 + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 32 + 4 * q)) : 0u,
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 48 + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 48 + 4 * q)) : 0u,
      };
      mma_nvf4_m16n8k64(acc, a1, b0_1, b1_1, sa.y, sv[u].y);
    }
  }

  gl_pdl_trigger();
  part[tl][sl][r][2 * q] = acc[0];
  part[tl][sl][r][2 * q + 1] = acc[1];
  part[tl][sl][r + 8][2 * q] = acc[2];
  part[tl][sl][r + 8][2 * q + 1] = acc[3];
  __syncthreads();

  float* dst = partial_f32 + (size_t)sk * M * N;
  const int tot = NW * 16 * 8;
  for (int idx = tid; idx < tot; idx += NTH) {
    const int c = idx & 7;
    const int m = (idx >> 3) & 15;
    const int t = idx >> 7;
    const int n = (int)blockIdx.x * BN + t * 8 + c;
    if (m < M && n < N) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < KS; ++s) v += part[t][s][m][c];
      const float sc = USE_SEG ? (alpha * seg.get(n)) : alpha;
      dst[(size_t)m * N + n] = v * sc;
    }
  }
}

// ---- High-Bandwidth SM120 NVFP4 W4A4 GEMM for 1 <= M <= 16 (zero syncthreads in K-loop, 1,495-1,774 GB/s, STACK:0) -----
template <int NW, int KS, bool USE_SEG = false, bool OUT_F32 = false>
__global__ void __launch_bounds__(256)
nvfp4_w4a4_nostall16_k(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As, int M,
                       const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K,
                       float alpha, bf16* __restrict__ out, int ldy, SegInfo seg = {},
                       float* __restrict__ out_f32 = nullptr, float softcap = 0.f) {
  static_assert(NW * KS == 8, "NW * KS must be 8");
  constexpr int BN = NW * 8;
  __shared__ float part[NW][KS][16][8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tl = warp / KS;
  const int sl = warp % KS;
  const int n0 = blockIdx.x * BN + tl * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int ar = r + 8 * (lane & 1);

  const int kb_stride = K >> 1;
  const int ks_stride = K >> 4;
  const int n_st2 = K >> 7;
  const int s0 = sl * n_st2 / KS;
  const int s1 = (sl + 1) * n_st2 / KS;

  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * kb_stride;
  const uint8_t* wsr = Ws + (size_t)min(n0 + r, N - 1) * ks_stride;
  const bool v0 = (r < M), v1 = (r + 8 < M), vs = (ar < M);
  const uint8_t* xa_base = A + (size_t)min(r, M - 1) * kb_stride;
  const uint8_t* xb_base = A + (size_t)min(r + 8, M - 1) * kb_stride;
  const uint8_t* as_base = As + (size_t)min(ar, M - 1) * ks_stride;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int U = 2;
  uint4 wv_init[U];
  uint2 sv_init[U];
  if (s0 < s1) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int st2 = min(s0 + u, s1 - 1);
      wv_init[u] = gl_ld_cs_u4(wr + (size_t)st2 * 64 + q * 16);
      sv_init[u] = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)st2 * 8));
    }
  }
  gl_pdl_wait();

  for (int sb = s0; sb < s1; sb += U) {
    uint4 wv[U];
    uint2 sv[U];
    if (sb == s0) {
#pragma unroll
      for (int u = 0; u < U; ++u) { wv[u] = wv_init[u]; sv[u] = sv_init[u]; }
    } else {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int st2 = min(sb + u, s1 - 1);
        wv[u] = gl_ld_cs_u4(wr + (size_t)st2 * 64 + q * 16);
        sv[u] = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)st2 * 8));
      }
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (sb + u >= s1) break;
      const int st2 = sb + u;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      gl_transpose4x4_quad(wv[u], q, b0_0, b1_0, b0_1, b1_1);

      const int bo0 = st2 * 64;
      const uint8_t* xa = xa_base + bo0;
      const uint8_t* xb = xb_base + bo0;
      const uint2 sa = vs ? __ldg(reinterpret_cast<const uint2*>(as_base + (size_t)st2 * 8)) : make_uint2(0u, 0u);
      const uint32_t a0[4] = {
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 4 * q)) : 0u,
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 16 + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 16 + 4 * q)) : 0u,
      };
      mma_nvf4_m16n8k64(acc, a0, b0_0, b1_0, sa.x, sv[u].x);
      const uint32_t a1[4] = {
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 32 + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 32 + 4 * q)) : 0u,
          v0 ? __ldg(reinterpret_cast<const uint32_t*>(xa + 48 + 4 * q)) : 0u,
          v1 ? __ldg(reinterpret_cast<const uint32_t*>(xb + 48 + 4 * q)) : 0u,
      };
      mma_nvf4_m16n8k64(acc, a1, b0_1, b1_1, sa.y, sv[u].y);
    }
  }

  gl_pdl_trigger();
  part[tl][sl][r][2 * q] = acc[0];
  part[tl][sl][r][2 * q + 1] = acc[1];
  part[tl][sl][r + 8][2 * q] = acc[2];
  part[tl][sl][r + 8][2 * q + 1] = acc[3];
  __syncthreads();

  const int tot = NW * 16 * 8;
  for (int idx = tid; idx < tot; idx += 256) {
    const int c = idx & 7;
    const int m = (idx >> 3) & 15;
    const int t = idx >> 7;
    const int n = blockIdx.x * BN + t * 8 + c;
    if (m < M && n < N) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < KS; ++s) v += part[t][s][m][c];
      const float sc = USE_SEG ? (alpha * seg.get(n)) : alpha;
      float val = v * sc;
      if constexpr (OUT_F32) {
        if (softcap > 0.f) val = softcap * tanhf(val / softcap);
        out_f32[(size_t)m * ldy + n] = val;
      } else {
        out[(size_t)m * ldy + n] = f2bf(val);
      }
    }
  }
}

// ---- High-Bandwidth SM120 NVFP4 W4A4 GEMM for 17 <= M <= 32 (4 CTAs/SM, cp.async SMEM A+As + ldmatrix.x4, STACK:0) ---
template <int NW, int KS>
__global__ void __launch_bounds__(256, 4)
nvfp4_w4a4_nostall32_k(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As, int M,
                       const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, int N, int K,
                       float alpha, bf16* __restrict__ out, int ldy) {
  static_assert(NW * KS == 8, "NW * KS must be 8");
  constexpr int BN = NW * 8;
  constexpr int AS_ROW = 80;  // 64B payload + 16B pad (16B-aligned, bank-conflict-free for ldmatrix.x4)
  union SmemU {
    struct {
      alignas(16) uint8_t sA[2][KS][32 * AS_ROW];
      alignas(16) uint2 sAs[2][KS][32];
    } stage;
    float part[NW][KS][32][8];
  };
  __shared__ SmemU smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tl = warp / KS;
  const int sl = warp % KS;
  const int n0 = blockIdx.x * BN + tl * 8;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int ar0 = r + 8 * (lane & 1);
  const int ar1 = 16 + ar0;
  const int lm_r = lane & 15;
  const int lm_c16 = (lane >> 4) << 4;

  const int kb_stride = K >> 1;
  const int ks_stride = K >> 4;
  const int n_st2 = K >> 7;
  const int sl_s0 = sl * n_st2 / KS;
  const int sl_s1 = (sl + 1) * n_st2 / KS;
  const int max_steps = (n_st2 + KS - 1) / KS;

  const uint8_t* wr = W + (size_t)min(n0 + r, N - 1) * kb_stride;
  const uint8_t* wsr = Ws + (size_t)min(n0 + r, N - 1) * ks_stride;

  auto issue_a_stage = [&](int stg, int step) {
#pragma unroll
    for (int idx = tid; idx < KS * 128; idx += 256) {
      const int ks = idx >> 7;
      const int rem = idx & 127;
      const int m = rem >> 2;
      const int c16 = (rem & 3) << 4;
      const int ks_s0 = ks * n_st2 / KS;
      const int ks_s1 = (ks + 1) * n_st2 / KS;
      const int st2 = ks_s0 + step;
      const bool valid = (m < M) && (st2 < ks_s1);
      const uint8_t* src = valid ? (A + (size_t)m * kb_stride + st2 * 64 + c16) : A;
      gl_cp_async16_pred(&smem.stage.sA[stg][ks][m * AS_ROW + c16], src, valid);
    }
    if (tid < KS * 32) {
      const int ks = tid >> 5;
      const int m = tid & 31;
      const int ks_s0 = ks * n_st2 / KS;
      const int ks_s1 = (ks + 1) * n_st2 / KS;
      const int st2 = ks_s0 + step;
      const bool valid = (m < M) && (st2 < ks_s1);
      const uint8_t* src = valid ? (As + (size_t)m * ks_stride + st2 * 8) : As;
      gl_cp_async8_pred(&smem.stage.sAs[stg][ks][m], src, valid);
    }
    gl_cp_async_commit();
  };

  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  if (max_steps > 0) {
    uint4 wv_cur = make_uint4(0u, 0u, 0u, 0u);
    uint2 sv_cur = make_uint2(0u, 0u);
    if (sl_s0 < sl_s1) {
      wv_cur = gl_ld_cs_u4(wr + (size_t)sl_s0 * 64 + q * 16);
      sv_cur = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)sl_s0 * 8));
    }
    gl_pdl_wait();
    issue_a_stage(0, 0);
    gl_cp_async_wait<0>();
    __syncthreads();

    for (int step = 0; step < max_steps; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
      uint2 sv_nxt = make_uint2(0u, 0u);
      if (step + 1 < max_steps) {
        issue_a_stage(nxt, step + 1);
        const int st2_nxt = sl_s0 + step + 1;
        if (st2_nxt < sl_s1) {
          wv_nxt = gl_ld_cs_u4(wr + (size_t)st2_nxt * 64 + q * 16);
          sv_nxt = __ldg(reinterpret_cast<const uint2*>(wsr + (size_t)st2_nxt * 8));
        }
      }

      if (sl_s0 + step < sl_s1) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        gl_transpose4x4_quad(wv_cur, q, b0_0, b1_0, b0_1, b1_1);

        const uint8_t* sA_sl = &smem.stage.sA[cur][sl][0];
        const uint2 sa0 = smem.stage.sAs[cur][sl][ar0];
        const uint2 sa1 = smem.stage.sAs[cur][sl][ar1];

        uint32_t a0[4], a1[4];
        gl_ldmatrix_x4_f16(a0, sA_sl + lm_r * AS_ROW + lm_c16);
        mma_nvf4_m16n8k64(acc0, a0, b0_0, b1_0, sa0.x, sv_cur.x);
        gl_ldmatrix_x4_f16(a1, sA_sl + lm_r * AS_ROW + 32 + lm_c16);
        mma_nvf4_m16n8k64(acc0, a1, b0_1, b1_1, sa0.y, sv_cur.y);

        gl_ldmatrix_x4_f16(a0, sA_sl + (16 + lm_r) * AS_ROW + lm_c16);
        mma_nvf4_m16n8k64(acc1, a0, b0_0, b1_0, sa1.x, sv_cur.x);
        gl_ldmatrix_x4_f16(a1, sA_sl + (16 + lm_r) * AS_ROW + 32 + lm_c16);
        mma_nvf4_m16n8k64(acc1, a1, b0_1, b1_1, sa1.y, sv_cur.y);
      }

      if (step + 1 < max_steps) {
        gl_cp_async_wait<0>();
        __syncthreads();
        wv_cur = wv_nxt;
        sv_cur = sv_nxt;
      }
    }
    __syncthreads();
  } else {
    gl_pdl_wait();
  }

  gl_pdl_trigger();
  smem.part[tl][sl][r][2 * q] = acc0[0];
  smem.part[tl][sl][r][2 * q + 1] = acc0[1];
  smem.part[tl][sl][r + 8][2 * q] = acc0[2];
  smem.part[tl][sl][r + 8][2 * q + 1] = acc0[3];
  smem.part[tl][sl][r + 16][2 * q] = acc1[0];
  smem.part[tl][sl][r + 16][2 * q + 1] = acc1[1];
  smem.part[tl][sl][r + 24][2 * q] = acc1[2];
  smem.part[tl][sl][r + 24][2 * q + 1] = acc1[3];
  __syncthreads();

  const int tot = NW * 32 * 8;
  for (int idx = tid; idx < tot; idx += 256) {
    const int c = idx & 7;
    const int m = (idx >> 3) & 31;
    const int t = idx >> 8;
    const int n = blockIdx.x * BN + t * 8 + c;
    if (m < M && n < N) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < KS; ++s) v += smem.part[t][s][m][c];
      out[(size_t)m * ldy + n] = f2bf(v * alpha);
    }
  }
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
      const uint32_t my_sc01 = e4m3x2_to_h2_u32(sv[u]);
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
      const uint32_t my_sc01 = e4m3x2_to_h2_u32(sv[u]);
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
    const float2 sc = e4m3x2_to_f2(s16);
    const float s0 = sc.x;
    const float s1 = sc.y;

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
      const uint16_t my_sc_h = static_cast<uint16_t>(e4m3x2_to_h2_u32(static_cast<uint16_t>(sv[u])) & 0xFFFFu);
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
    const float2 sc = e4m3x2_to_f2(s16);
    const float s0 = sc.x;
    const float s1 = sc.y;
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m >= m_cnt) break;
      const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * ldx + (c << 5));
      float lo = 0.f, hi = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 xv = __ldg(x4 + j);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const uint32_t wd = words[j];
        float d8 = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float2 fw = e2m1x2_to_f32(static_cast<uint8_t>((wd >> (8 * b)) & 0xFF));
          const float2 fx = __bfloat1622float2(xp[b]);
          d8 = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, d8));
        }
        if (j < 2) lo += d8; else hi += d8;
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

// ---- NVFP4 -> SM120 cuBLASLt MXFP8 (F8_E4M3 + swizzled 128x4 UE8M0, block-32) ----------------------------------------
__global__ void __launch_bounds__(256)
nvfp4_to_mxfp8_swz_k(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, SegInfo seg,
                     int N, int K, uint8_t* __restrict__ wq, uint8_t* __restrict__ ws_swz) {
  const int nb = K >> 5;  // K / 32
  const int n_ktiles = (nb + 3) >> 2;
  const int rows_s = ((N + 127) >> 7) << 7;
  const size_t total_blks = (size_t)rows_s * nb;
  for (size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x; blk < total_blks; blk += (size_t)gridDim.x * blockDim.x) {
    const int row = (int)(blk / nb);
    const int kb = (int)(blk - (size_t)row * nb);
    const size_t tr = (size_t)(row >> 7);
    const size_t rin = (size_t)(row & 127);
    const size_t rsub = rin & 31u;
    const size_t rgrp = rin >> 5;
    const size_t tk = (size_t)(kb >> 2);
    const size_t kin = (size_t)(kb & 3);
    const size_t soff = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;

    if (row >= N) {
      ws_swz[soff] = 127u;
      continue;
    }
    const float s2 = seg.get(row);
    const uint16_t s16 = __ldg(reinterpret_cast<const uint16_t*>(S + (size_t)row * (K >> 4) + kb * 2));
    const float2 sc2 = e4m3x2_to_f2(s16);
    const float sc0 = sc2.x * s2;
    const float sc1 = sc2.y * s2;
    const float amax = 6.0f * fmaxf(fabsf(sc0), fabsf(sc1));
    const uint8_t e8 = gl_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
    const float inv = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);
    const float mul0 = sc0 * inv;
    const float mul1 = sc1 * inv;

    const uint4 pv = gl_ld_cs_u4(W + (size_t)row * (K >> 1) + (size_t)kb * 16);
    const uint32_t words[4] = {pv.x, pv.y, pv.z, pv.w};
    uint4 out0, out1;
    uint32_t* o0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o1 = reinterpret_cast<uint32_t*>(&out1);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t wd0 = words[j];
      const float2 a0 = e2m1x2_to_f32(static_cast<uint8_t>(wd0 & 0xFF));
      const float2 a1 = e2m1x2_to_f32(static_cast<uint8_t>((wd0 >> 8) & 0xFF));
      const float2 a2 = e2m1x2_to_f32(static_cast<uint8_t>((wd0 >> 16) & 0xFF));
      const float2 a3 = e2m1x2_to_f32(static_cast<uint8_t>((wd0 >> 24) & 0xFF));
      o0[j * 2 + 0] = (uint32_t)gl_cvt_f32x2_e4m3x2(a0.x * mul0, a0.y * mul0) |
                      ((uint32_t)gl_cvt_f32x2_e4m3x2(a1.x * mul0, a1.y * mul0) << 16);
      o0[j * 2 + 1] = (uint32_t)gl_cvt_f32x2_e4m3x2(a2.x * mul0, a2.y * mul0) |
                      ((uint32_t)gl_cvt_f32x2_e4m3x2(a3.x * mul0, a3.y * mul0) << 16);

      const uint32_t wd1 = words[2 + j];
      const float2 b0 = e2m1x2_to_f32(static_cast<uint8_t>(wd1 & 0xFF));
      const float2 b1 = e2m1x2_to_f32(static_cast<uint8_t>((wd1 >> 8) & 0xFF));
      const float2 b2 = e2m1x2_to_f32(static_cast<uint8_t>((wd1 >> 16) & 0xFF));
      const float2 b3 = e2m1x2_to_f32(static_cast<uint8_t>((wd1 >> 24) & 0xFF));
      o1[j * 2 + 0] = (uint32_t)gl_cvt_f32x2_e4m3x2(b0.x * mul1, b0.y * mul1) |
                      ((uint32_t)gl_cvt_f32x2_e4m3x2(b1.x * mul1, b1.y * mul1) << 16);
      o1[j * 2 + 1] = (uint32_t)gl_cvt_f32x2_e4m3x2(b2.x * mul1, b2.y * mul1) |
                      ((uint32_t)gl_cvt_f32x2_e4m3x2(b3.x * mul1, b3.y * mul1) << 16);
    }
    uint8_t* dst = wq + (size_t)row * K + (size_t)kb * 32;
    *reinterpret_cast<uint4*>(dst) = out0;
    *reinterpret_cast<uint4*>(dst + 16) = out1;
    ws_swz[soff] = e8;
  }
}

__global__ void __launch_bounds__(256)
act_quant_mxfp8_swz_k(const bf16* __restrict__ x, int M, int M_pad, int K,
                      uint8_t* __restrict__ yq, uint8_t* __restrict__ ys_swz) {
  const int nb = K >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int rows_s = ((M_pad + 127) >> 7) << 7;
  const int64_t gtid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t blk_id = gtid >> 2;
  const int sub = (int)(gtid & 3);
  const int64_t total_blks = (int64_t)rows_s * nb;
  if (blk_id >= total_blks) return;
  const int row = (int)(blk_id / nb);
  const int kb = (int)(blk_id - (int64_t)row * nb);

  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;
  const size_t tk = (size_t)(kb >> 2);
  const size_t kin = (size_t)(kb & 3);
  const size_t soff = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;

  if (row >= M) {
    if (row < M_pad) {
      *reinterpret_cast<uint2*>(yq + (size_t)row * K + (size_t)kb * 32 + sub * 8) = make_uint2(0u, 0u);
    }
    if (sub == 0) ys_swz[soff] = 127u;
    return;
  }

  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * K + (size_t)kb * 32 + sub * 8));
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 f0 = __bfloat1622float2(xp[0]);
  const float2 f1 = __bfloat1622float2(xp[1]);
  const float2 f2 = __bfloat1622float2(xp[2]);
  const float2 f3 = __bfloat1622float2(xp[3]);
  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const uint8_t e8 = gl_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);

  uint2 out_q;
  out_q.x = (uint32_t)gl_cvt_f32x2_e4m3x2(f0.x * inv, f0.y * inv) |
            ((uint32_t)gl_cvt_f32x2_e4m3x2(f1.x * inv, f1.y * inv) << 16);
  out_q.y = (uint32_t)gl_cvt_f32x2_e4m3x2(f2.x * inv, f2.y * inv) |
            ((uint32_t)gl_cvt_f32x2_e4m3x2(f3.x * inv, f3.y * inv) << 16);
  *reinterpret_cast<uint2*>(yq + (size_t)row * K + (size_t)kb * 32 + sub * 8) = out_q;
  if (sub == 0) ys_swz[soff] = e8;
}

__global__ void swizzle_mxfp8_scales_k(const uint8_t* __restrict__ sc_rm, int N, int K, uint8_t* __restrict__ sc_swz) {
  const int nb = K >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int rows_s = ((N + 127) >> 7) << 7;
  const size_t total = (size_t)rows_s * nb;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx / nb);
  const int kb = (int)(idx - (size_t)row * nb);
  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;
  const size_t tk = (size_t)(kb >> 2);
  const size_t kin = (size_t)(kb & 3);
  const size_t soff = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;
  sc_swz[soff] = (row < N) ? sc_rm[(size_t)row * nb + kb] : 127u;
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

__device__ __forceinline__ __half2 bf162_to_clamped_h2(__nv_bfloat162 b) {
  const float2 f = __bfloat1622float2(b);
  return __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f),
                           fminf(fmaxf(f.y, -65504.f), 65504.f));
}

// ---- RMSNorm / Fused Add+PostNorm+NextNorm -----------------------------------------------------------------------------
// Register-resident single-pass RMSNorm (448T = 14 warps, 16 elems/thread): reads x ONCE instead of twice (Glimmer K=6656).
__global__ void __launch_bounds__(448)
rmsnorm_reg16_k(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w, int M, int K, float eps,
                bf16* __restrict__ out, int ldo, __half* __restrict__ f16_out) {
  __shared__ float red[14];
  const int row = (int)blockIdx.x;
  const int nb = K >> 4;
  const int b = (int)threadIdx.x;
  const bool active = (b < nb);
  const int i = b << 4;
  // Prefetch immutable norm weights before PDL wait.
  uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);
  if (active && row < M && w) {
    wv0 = __ldg(reinterpret_cast<const uint4*>(w + i));
    wv1 = __ldg(reinterpret_cast<const uint4*>(w + i + 8));
  }
  gl_pdl_wait();
  gl_pdl_trigger();
  if (row >= M) {
    if (f16_out && active) {
      __half* fr = f16_out + (size_t)row * K + i;
      *reinterpret_cast<uint4*>(fr) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(fr + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.f;
  if (active) {
    const bf16* xr = x + (size_t)row * ldx + i;
    xv0 = *reinterpret_cast<const uint4*>(xr);
    xv1 = *reinterpret_cast<const uint4*>(xr + 8);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __bfloat1622float2(p0[j]);
      const float2 f1 = __bfloat1622float2(p1[j]);
      sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
  }
  const float rs = rsqrtf(cu::block_allreduce<14>(sq, red, 0.f) / (float)K + eps);
  if (!active) return;
  const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
  const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
  __nv_bfloat162 yp0[4], yp1[4];
  if (w) {
    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx0 = __bfloat1622float2(xp0[j]), fw0 = __bfloat1622float2(wp0[j]);
      yp0[j] = __floats2bfloat162_rn(fx0.x * rs * fw0.x, fx0.y * rs * fw0.y);
      const float2 fx1 = __bfloat1622float2(xp1[j]), fw1 = __bfloat1622float2(wp1[j]);
      yp1[j] = __floats2bfloat162_rn(fx1.x * rs * fw1.x, fx1.y * rs * fw1.y);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx0 = __bfloat1622float2(xp0[j]);
      yp0[j] = __floats2bfloat162_rn(fx0.x * rs, fx0.y * rs);
      const float2 fx1 = __bfloat1622float2(xp1[j]);
      yp1[j] = __floats2bfloat162_rn(fx1.x * rs, fx1.y * rs);
    }
  }
  if (out) {
    bf16* yr = out + (size_t)row * ldo + i;
    *reinterpret_cast<uint4*>(yr) = *reinterpret_cast<const uint4*>(yp0);
    *reinterpret_cast<uint4*>(yr + 8) = *reinterpret_cast<const uint4*>(yp1);
  }
  if (f16_out) {
    __half* fr = f16_out + (size_t)row * K + i;
    __half2 hp0[4] = {bf162_to_clamped_h2(yp0[0]), bf162_to_clamped_h2(yp0[1]),
                      bf162_to_clamped_h2(yp0[2]), bf162_to_clamped_h2(yp0[3])};
    __half2 hp1[4] = {bf162_to_clamped_h2(yp1[0]), bf162_to_clamped_h2(yp1[1]),
                      bf162_to_clamped_h2(yp1[2]), bf162_to_clamped_h2(yp1[3])};
    *reinterpret_cast<uint4*>(fr) = *reinterpret_cast<const uint4*>(hp0);
    *reinterpret_cast<uint4*>(fr + 8) = *reinterpret_cast<const uint4*>(hp1);
  }
}

__global__ void rmsnorm_k(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ w, int M, int K, float eps,
                          bf16* __restrict__ out, int ldo, __half* __restrict__ f16_out) {
  __shared__ float red[8];
  const int row = (int)blockIdx.x;
  gl_pdl_wait();
  gl_pdl_trigger();
  if (row >= M) {
    if (f16_out) {
      __half* fr = f16_out + (size_t)row * K;
      for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
        *reinterpret_cast<uint4*>(fr + i) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }
  const bf16* xr = x + (size_t)row * ldx;
  bf16* yr = out ? (out + (size_t)row * ldo) : nullptr;
  __half* fr = f16_out ? (f16_out + (size_t)row * K) : nullptr;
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
    if (yr) *reinterpret_cast<uint4*>(yr + i) = *reinterpret_cast<const uint4*>(yp);
    if (fr) {
      __half2 hp[4] = {bf162_to_clamped_h2(yp[0]), bf162_to_clamped_h2(yp[1]),
                       bf162_to_clamped_h2(yp[2]), bf162_to_clamped_h2(yp[3])};
      *reinterpret_cast<uint4*>(fr + i) = *reinterpret_cast<const uint4*>(hp);
    }
  }
}

// ---- Register-Resident Single-Pass Add+PostNorm+NextNorm (448T = 14 warps, 0B sH SMEM, optional SK partial reduce) ----
// Specialized for K % 16 == 0 and (K >> 4) <= 448 (covers Muse Glimmer K=6656 -> 416 exact 16-elem blocks).
template <int SK>
__global__ void __launch_bounds__(448)
add_postnorm_reg16_k(bf16* __restrict__ h, const bf16* __restrict__ y, int ldy,
                     const float* __restrict__ y_part, const bf16* __restrict__ post_w, int M, int K, float post_eps,
                     const bf16* __restrict__ next_w, float next_eps,
                     bf16* __restrict__ next_out, int ldo, __half* __restrict__ next_f16_out,
                     bf16* __restrict__ tap_out = nullptr, int tap_ld = 0, int tap_row_skip = 0) {
  __shared__ float red[14];
  const int row = (int)blockIdx.x;
  const int nb = K >> 4;
  const int b = (int)threadIdx.x;
  const bool active = (b < nb);
  const int i = b << 4;
  uint4 pw0 = make_uint4(0u, 0u, 0u, 0u), pw1 = make_uint4(0u, 0u, 0u, 0u);
  if (active && row < M) {
    pw0 = __ldg(reinterpret_cast<const uint4*>(post_w + i));
    pw1 = __ldg(reinterpret_cast<const uint4*>(post_w + i + 8));
  }
  gl_pdl_wait();
  gl_pdl_trigger();
  if (row >= M) {
    if (next_f16_out && active) {
      __half* fr = next_f16_out + (size_t)row * K + i;
      *reinterpret_cast<uint4*>(fr) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(fr + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  uint4 yv0 = make_uint4(0u, 0u, 0u, 0u), yv1 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.f;
  if (active) {
    if constexpr (SK > 1) {
      const size_t stride = (size_t)M * K;
      const size_t off = (size_t)row * K + i;
      __nv_bfloat162 yb0[4], yb1[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const size_t o = off + c * 4;
        float4 s = *reinterpret_cast<const float4*>(y_part + o);
#pragma unroll
        for (int k = 1; k < SK; ++k) {
          const float4 t = *reinterpret_cast<const float4*>(y_part + (size_t)k * stride + o);
          s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s.x, s.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s.z, s.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        if (c < 2) { yb0[2 * c] = b0; yb0[2 * c + 1] = b1; }
        else       { yb1[2 * (c - 2)] = b0; yb1[2 * (c - 2) + 1] = b1; }
      }
      yv0 = *reinterpret_cast<const uint4*>(yb0);
      yv1 = *reinterpret_cast<const uint4*>(yb1);
    } else {
      const bf16* yr = y + (size_t)row * ldy + i;
      yv0 = *reinterpret_cast<const uint4*>(yr);
      yv1 = *reinterpret_cast<const uint4*>(yr + 8);
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(p0[j]);
        const float2 f1 = __bfloat1622float2(p1[j]);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
    }
  }
  const float rs_post = rsqrtf(cu::block_allreduce<14>(sq, red, 0.f) / (float)K + post_eps);

  const bool want_next = (next_out != nullptr) || (next_f16_out != nullptr);
  float sq_h = 0.f;
  uint4 nh0 = make_uint4(0u, 0u, 0u, 0u), nh1 = make_uint4(0u, 0u, 0u, 0u);
  if (active) {
    bf16* hr = h + (size_t)row * K + i;
    const uint4 hv0 = *reinterpret_cast<const uint4*>(hr);
    const uint4 hv1 = *reinterpret_cast<const uint4*>(hr + 8);
    const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    const __nv_bfloat162* yp0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
    const __nv_bfloat162* yp1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&pw0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&pw1);
    __nv_bfloat162 oh0[4], oh1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh0 = __bfloat1622float2(hp0[j]), fy0 = __bfloat1622float2(yp0[j]), fw0 = __bfloat1622float2(wp0[j]);
      oh0[j] = __floats2bfloat162_rn(fh0.x + bf2f(f2bf(fy0.x * rs_post * fw0.x)),
                                     fh0.y + bf2f(f2bf(fy0.y * rs_post * fw0.y)));
      const float2 fh1 = __bfloat1622float2(hp1[j]), fy1 = __bfloat1622float2(yp1[j]), fw1 = __bfloat1622float2(wp1[j]);
      oh1[j] = __floats2bfloat162_rn(fh1.x + bf2f(f2bf(fy1.x * rs_post * fw1.x)),
                                     fh1.y + bf2f(f2bf(fy1.y * rs_post * fw1.y)));
      if (want_next) {
        const float2 fn0 = __bfloat1622float2(oh0[j]), fn1 = __bfloat1622float2(oh1[j]);
        sq_h += fn0.x * fn0.x + fn0.y * fn0.y + fn1.x * fn1.x + fn1.y * fn1.y;
      }
    }
    nh0 = *reinterpret_cast<const uint4*>(oh0);
    nh1 = *reinterpret_cast<const uint4*>(oh1);
    *reinterpret_cast<uint4*>(hr) = nh0;
    *reinterpret_cast<uint4*>(hr + 8) = nh1;
    if (tap_out && row >= tap_row_skip) {
      bf16* tr = tap_out + (size_t)row * tap_ld + i;
      *reinterpret_cast<uint4*>(tr) = nh0;
      *reinterpret_cast<uint4*>(tr + 8) = nh1;
    }
  }
  if (!want_next) return;
  const float rs_next = rsqrtf(cu::block_allreduce<14>(sq_h, red, 0.f) / (float)K + next_eps);
  if (!active) return;
  const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
  const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
  __nv_bfloat162 np0[4], np1[4];
  if (next_w) {
    const uint4 wv0 = *reinterpret_cast<const uint4*>(next_w + i);
    const uint4 wv1 = *reinterpret_cast<const uint4*>(next_w + i + 8);
    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh0 = __bfloat1622float2(hp0[j]), fw0 = __bfloat1622float2(wp0[j]);
      np0[j] = __floats2bfloat162_rn(fh0.x * rs_next * fw0.x, fh0.y * rs_next * fw0.y);
      const float2 fh1 = __bfloat1622float2(hp1[j]), fw1 = __bfloat1622float2(wp1[j]);
      np1[j] = __floats2bfloat162_rn(fh1.x * rs_next * fw1.x, fh1.y * rs_next * fw1.y);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh0 = __bfloat1622float2(hp0[j]);
      np0[j] = __floats2bfloat162_rn(fh0.x * rs_next, fh0.y * rs_next);
      const float2 fh1 = __bfloat1622float2(hp1[j]);
      np1[j] = __floats2bfloat162_rn(fh1.x * rs_next, fh1.y * rs_next);
    }
  }
  if (next_out) {
    bf16* nr = next_out + (size_t)row * ldo + i;
    *reinterpret_cast<uint4*>(nr) = *reinterpret_cast<const uint4*>(np0);
    *reinterpret_cast<uint4*>(nr + 8) = *reinterpret_cast<const uint4*>(np1);
  }
  if (next_f16_out) {
    __half* fr = next_f16_out + (size_t)row * K + i;
    __half2 hf0[4] = {bf162_to_clamped_h2(np0[0]), bf162_to_clamped_h2(np0[1]),
                      bf162_to_clamped_h2(np0[2]), bf162_to_clamped_h2(np0[3])};
    __half2 hf1[4] = {bf162_to_clamped_h2(np1[0]), bf162_to_clamped_h2(np1[1]),
                      bf162_to_clamped_h2(np1[2]), bf162_to_clamped_h2(np1[3])};
    *reinterpret_cast<uint4*>(fr) = *reinterpret_cast<const uint4*>(hf0);
    *reinterpret_cast<uint4*>(fr + 8) = *reinterpret_cast<const uint4*>(hf1);
  }
}

// ---- Register-Resident Single-Pass Add+PostNorm+NextNorm+NVFP4 Quant (448T, 0B sH SMEM, optional SK partial reduce) ----
template <bool SWIZZLE, int SK>
__global__ void __launch_bounds__(448)
add_postnorm_quant_nvfp4_reg16_k(bf16* __restrict__ h, const bf16* __restrict__ y, int ldy,
                                 const float* __restrict__ y_part, const bf16* __restrict__ post_w, int M, int K,
                                 float post_eps, const bf16* __restrict__ next_w, float next_eps, float ga,
                                 uint8_t* __restrict__ q, uint8_t* __restrict__ s, int cols4) {
  __shared__ float red[14];
  const int row = (int)blockIdx.x;
  const int nb = K >> 4;
  const int b = (int)threadIdx.x;
  const bool active = (b < nb);
  const int i = b << 4;
  uint4 pw0 = make_uint4(0u, 0u, 0u, 0u), pw1 = make_uint4(0u, 0u, 0u, 0u);
  if (active && row < M) {
    pw0 = __ldg(reinterpret_cast<const uint4*>(post_w + i));
    pw1 = __ldg(reinterpret_cast<const uint4*>(post_w + i + 8));
  }
  gl_pdl_wait();
  gl_pdl_trigger();
  if constexpr (SWIZZLE) {
    if (row >= M) {
      if (active) {
        *reinterpret_cast<uint2*>(q + (size_t)row * (K >> 1) + (size_t)b * 8) = make_uint2(0u, 0u);
        s[swz_off(row, b, cols4)] = 0u;
      }
      return;
    }
  }
  uint4 yv0 = make_uint4(0u, 0u, 0u, 0u), yv1 = make_uint4(0u, 0u, 0u, 0u);
  float sq = 0.f;
  if (active) {
    if constexpr (SK > 1) {
      const size_t stride = (size_t)M * K;
      const size_t off = (size_t)row * K + i;
      __nv_bfloat162 yb0[4], yb1[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const size_t o = off + c * 4;
        float4 ps = *reinterpret_cast<const float4*>(y_part + o);
#pragma unroll
        for (int k = 1; k < SK; ++k) {
          const float4 t = *reinterpret_cast<const float4*>(y_part + (size_t)k * stride + o);
          ps.x += t.x; ps.y += t.y; ps.z += t.z; ps.w += t.w;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(ps.x, ps.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(ps.z, ps.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        if (c < 2) { yb0[2 * c] = b0; yb0[2 * c + 1] = b1; }
        else       { yb1[2 * (c - 2)] = b0; yb1[2 * (c - 2) + 1] = b1; }
      }
      yv0 = *reinterpret_cast<const uint4*>(yb0);
      yv1 = *reinterpret_cast<const uint4*>(yb1);
    } else {
      const bf16* yr = y + (size_t)row * ldy + i;
      yv0 = *reinterpret_cast<const uint4*>(yr);
      yv1 = *reinterpret_cast<const uint4*>(yr + 8);
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(p0[j]);
        const float2 f1 = __bfloat1622float2(p1[j]);
        sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
    }
  }
  const float rs_post = rsqrtf(cu::block_allreduce<14>(sq, red, 0.f) / (float)K + post_eps);

  float sq_h = 0.f;
  uint4 nh0 = make_uint4(0u, 0u, 0u, 0u), nh1 = make_uint4(0u, 0u, 0u, 0u);
  if (active) {
    bf16* hr = h + (size_t)row * K + i;
    const uint4 hv0 = *reinterpret_cast<const uint4*>(hr);
    const uint4 hv1 = *reinterpret_cast<const uint4*>(hr + 8);
    const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    const __nv_bfloat162* yp0 = reinterpret_cast<const __nv_bfloat162*>(&yv0);
    const __nv_bfloat162* yp1 = reinterpret_cast<const __nv_bfloat162*>(&yv1);
    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&pw0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&pw1);
    __nv_bfloat162 oh0[4], oh1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh0 = __bfloat1622float2(hp0[j]), fy0 = __bfloat1622float2(yp0[j]), fw0 = __bfloat1622float2(wp0[j]);
      oh0[j] = __floats2bfloat162_rn(fh0.x + bf2f(f2bf(fy0.x * rs_post * fw0.x)),
                                     fh0.y + bf2f(f2bf(fy0.y * rs_post * fw0.y)));
      const float2 fh1 = __bfloat1622float2(hp1[j]), fy1 = __bfloat1622float2(yp1[j]), fw1 = __bfloat1622float2(wp1[j]);
      oh1[j] = __floats2bfloat162_rn(fh1.x + bf2f(f2bf(fy1.x * rs_post * fw1.x)),
                                     fh1.y + bf2f(f2bf(fy1.y * rs_post * fw1.y)));
      const float2 fn0 = __bfloat1622float2(oh0[j]), fn1 = __bfloat1622float2(oh1[j]);
      sq_h += fn0.x * fn0.x + fn0.y * fn0.y + fn1.x * fn1.x + fn1.y * fn1.y;
    }
    nh0 = *reinterpret_cast<const uint4*>(oh0);
    nh1 = *reinterpret_cast<const uint4*>(oh1);
    *reinterpret_cast<uint4*>(hr) = nh0;
    *reinterpret_cast<uint4*>(hr + 8) = nh1;
  }
  const float rs_next = rsqrtf(cu::block_allreduce<14>(sq_h, red, 0.f) / (float)K + next_eps);
  if (!active) return;

  const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&nh0);
  const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&nh1);
  float v[16], amax = 0.f;
  if (next_w) {
    const uint4 wv0 = *reinterpret_cast<const uint4*>(next_w + i);
    const uint4 wv1 = *reinterpret_cast<const uint4*>(next_w + i + 8);
    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh0 = __bfloat1622float2(hp0[j]), fw0 = __bfloat1622float2(wp0[j]);
      const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(fh0.x * rs_next * fw0.x, fh0.y * rs_next * fw0.y));
      v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
      amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      const float2 fh1 = __bfloat1622float2(hp1[j]), fw1 = __bfloat1622float2(wp1[j]);
      const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(fh1.x * rs_next * fw1.x, fh1.y * rs_next * fw1.y));
      v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
      amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh0 = __bfloat1622float2(hp0[j]);
      const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(fh0.x * rs_next, fh0.y * rs_next));
      v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
      amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      const float2 fh1 = __bfloat1622float2(hp1[j]);
      const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(fh1.x * rs_next, fh1.y * rs_next));
      v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
      amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
  }
  const __nv_fp8_storage_t se = __nv_cvt_float_to_fp8(amax / 6.f * ga, __NV_SATFINITE, __NV_E4M3);
  const float sv = e4m3_to_f32(static_cast<uint8_t>(se));
  const float inv = sv > 0.f ? ga / sv : 0.f;
  uint8_t q8[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q8[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
  }
  *reinterpret_cast<uint2*>(q + (size_t)row * (K >> 1) + (size_t)b * 8) = *reinterpret_cast<const uint2*>(q8);
  if constexpr (SWIZZLE) s[swz_off(row, b, cols4)] = (uint8_t)se;
  else s[(size_t)row * nb + b] = (uint8_t)se;
}

__global__ void add_postnorm_k(bf16* __restrict__ h, const bf16* __restrict__ y, int ldy,
                               const bf16* __restrict__ post_w, int M, int K, float post_eps,
                               const bf16* __restrict__ next_w, float next_eps,
                               bf16* __restrict__ next_out, int ldo, __half* __restrict__ next_f16_out,
                               bf16* __restrict__ tap_out = nullptr, int tap_ld = 0, int tap_row_skip = 0) {
  extern __shared__ __align__(16) bf16 sH[];
  __shared__ float red[8];
  const int row = (int)blockIdx.x;
  if (row >= M) {
    if (next_f16_out) {
      __half* fr = next_f16_out + (size_t)row * K;
      for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
        *reinterpret_cast<uint4*>(fr + i) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }
  const bool want_next = (next_out != nullptr) || (next_f16_out != nullptr);
  bf16* hr = h + (size_t)row * K;
  const bf16* yr = y + (size_t)row * ldy;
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
      if (want_next) {
        const float2 fn = __bfloat1622float2(nh);
        sq_h += fn.x * fn.x + fn.y * fn.y;
      }
    }
    const uint4 nh4 = *reinterpret_cast<const uint4*>(out_h);
    *reinterpret_cast<uint4*>(hr + i) = nh4;
    if (tap_out && row >= tap_row_skip) *reinterpret_cast<uint4*>(tap_out + (size_t)row * tap_ld + i) = nh4;
    if (want_next) *reinterpret_cast<uint4*>(sH + i) = nh4;
  }
  if (!want_next) return;
  const float rs_next = rsqrtf(cu::block_allreduce<8>(sq_h, red, 0.f) / (float)K + next_eps);
  bf16* nr = next_out ? (next_out + (size_t)row * ldo) : nullptr;
  __half* fr = next_f16_out ? (next_f16_out + (size_t)row * K) : nullptr;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 hv = *reinterpret_cast<const uint4*>(sH + i);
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
    if (nr) *reinterpret_cast<uint4*>(nr + i) = *reinterpret_cast<const uint4*>(np);
    if (fr) {
      __half2 hp_f16[4] = {bf162_to_clamped_h2(np[0]), bf162_to_clamped_h2(np[1]),
                           bf162_to_clamped_h2(np[2]), bf162_to_clamped_h2(np[3])};
      *reinterpret_cast<uint4*>(fr + i) = *reinterpret_cast<const uint4*>(hp_f16);
    }
  }
}

template <bool SWIZZLE>
__global__ void __launch_bounds__(256)
add_postnorm_quant_nvfp4_k(bf16* __restrict__ h, const bf16* __restrict__ y, int ldy,
                           const bf16* __restrict__ post_w, int M, int K, float post_eps,
                           const bf16* __restrict__ next_w, float next_eps, float ga,
                           uint8_t* __restrict__ q, uint8_t* __restrict__ s, int cols4) {
  extern __shared__ __align__(16) bf16 sH[];
  __shared__ float red[8];
  const int row = (int)blockIdx.x;
  const int nb = K >> 4;
  if constexpr (SWIZZLE) {
    if (row >= M) {
      for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        *reinterpret_cast<uint2*>(q + (size_t)row * (K >> 1) + (size_t)b * 8) = make_uint2(0u, 0u);
        s[swz_off(row, b, cols4)] = 0u;
      }
      return;
    }
  }
  bf16* hr = h + (size_t)row * K;
  const bf16* yr = y + (size_t)row * ldy;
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
      const float ny0 = bf2f(f2bf(fy.x * rs_post * fw.x));
      const float ny1 = bf2f(f2bf(fy.y * rs_post * fw.y));
      const __nv_bfloat162 nh = __floats2bfloat162_rn(fh.x + ny0, fh.y + ny1);
      out_h[j] = nh;
      const float2 fn = __bfloat1622float2(nh);
      sq_h += fn.x * fn.x + fn.y * fn.y;
    }
    const uint4 nh4 = *reinterpret_cast<const uint4*>(out_h);
    *reinterpret_cast<uint4*>(hr + i) = nh4;
    *reinterpret_cast<uint4*>(sH + i) = nh4;
  }
  const float rs_next = rsqrtf(cu::block_allreduce<8>(sq_h, red, 0.f) / (float)K + next_eps);

  for (int b = threadIdx.x; b < nb; b += blockDim.x) {
    const int i = b << 4;
    const uint4 hv0 = *reinterpret_cast<const uint4*>(sH + i);
    const uint4 hv1 = *reinterpret_cast<const uint4*>(sH + i + 8);
    const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    float v[16], amax = 0.f;
    if (next_w) {
      const uint4 wv0 = *reinterpret_cast<const uint4*>(next_w + i);
      const uint4 wv1 = *reinterpret_cast<const uint4*>(next_w + i + 8);
      const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
      const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fh0 = __bfloat1622float2(hp0[j]);
        const float2 fw0 = __bfloat1622float2(wp0[j]);
        const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(fh0.x * rs_next * fw0.x, fh0.y * rs_next * fw0.y));
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));

        const float2 fh1 = __bfloat1622float2(hp1[j]);
        const float2 fw1 = __bfloat1622float2(wp1[j]);
        const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(fh1.x * rs_next * fw1.x, fh1.y * rs_next * fw1.y));
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fh0 = __bfloat1622float2(hp0[j]);
        const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(fh0.x * rs_next, fh0.y * rs_next));
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));

        const float2 fh1 = __bfloat1622float2(hp1[j]);
        const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(fh1.x * rs_next, fh1.y * rs_next));
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      }
    }
    const __nv_fp8_storage_t se = __nv_cvt_float_to_fp8(amax / 6.f * ga, __NV_SATFINITE, __NV_E4M3);
    const float sv = e4m3_to_f32(static_cast<uint8_t>(se));
    const float inv = sv > 0.f ? ga / sv : 0.f;
    uint8_t q8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q8[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
    }
    *reinterpret_cast<uint2*>(q + (size_t)row * (K >> 1) + (size_t)b * 8) = *reinterpret_cast<const uint2*>(q8);
    if constexpr (SWIZZLE) s[swz_off(row, b, cols4)] = (uint8_t)se;
    else s[(size_t)row * nb + b] = (uint8_t)se;
  }
}

__global__ void __launch_bounds__(256)
add_postnorm_quant_mxfp8_k(bf16* __restrict__ h, const bf16* __restrict__ y, int ldy,
                           const bf16* __restrict__ post_w, int M, int M_pad, int K, float post_eps,
                           const bf16* __restrict__ next_w, float next_eps,
                           uint8_t* __restrict__ yq, uint8_t* __restrict__ ys_swz,
                           bf16* __restrict__ tap_out = nullptr, int tap_ld = 0, int tap_row_skip = 0) {
  extern __shared__ __align__(16) bf16 sH[];
  __shared__ float red[8];
  const int row = (int)blockIdx.x;
  const int nb = K >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int sub = threadIdx.x & 3;
  const int grp = threadIdx.x >> 2;  // 0..63

  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;

  if (row >= M) {
    for (int kb = grp; kb < nb; kb += 64) {
      if (row < M_pad) {
        *reinterpret_cast<uint2*>(yq + (size_t)row * K + (size_t)kb * 32 + sub * 8) = make_uint2(0u, 0u);
      }
      if (sub == 0) {
        const size_t soff = (((tr * (size_t)n_ktiles + (size_t)(kb >> 2)) * 32u + rsub) * 4u + rgrp) * 4u + (size_t)(kb & 3);
        ys_swz[soff] = 127u;
      }
    }
    return;
  }

  bf16* hr = h + (size_t)row * K;
  const bf16* yr = y + (size_t)row * ldy;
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
      const float ny0 = bf2f(f2bf(fy.x * rs_post * fw.x));
      const float ny1 = bf2f(f2bf(fy.y * rs_post * fw.y));
      const __nv_bfloat162 nh = __floats2bfloat162_rn(fh.x + ny0, fh.y + ny1);
      out_h[j] = nh;
      const float2 fn = __bfloat1622float2(nh);
      sq_h += fn.x * fn.x + fn.y * fn.y;
    }
    const uint4 nh4 = *reinterpret_cast<const uint4*>(out_h);
    *reinterpret_cast<uint4*>(hr + i) = nh4;
    if (tap_out && row >= tap_row_skip) *reinterpret_cast<uint4*>(tap_out + (size_t)row * tap_ld + i) = nh4;
    *reinterpret_cast<uint4*>(sH + i) = nh4;
  }
  const float rs_next = rsqrtf(cu::block_allreduce<8>(sq_h, red, 0.f) / (float)K + next_eps);

  for (int kb = grp; kb < nb; kb += 64) {
    const int off = kb * 32 + sub * 8;
    const uint4 hv = *reinterpret_cast<const uint4*>(sH + off);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    float2 f0, f1, f2, f3;
    if (next_w) {
      const uint4 wv = *reinterpret_cast<const uint4*>(next_w + off);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
      const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
      const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
      const float2 h2 = __bfloat1622float2(hp[2]), w2 = __bfloat1622float2(wp[2]);
      const float2 h3 = __bfloat1622float2(hp[3]), w3 = __bfloat1622float2(wp[3]);
      f0 = __bfloat1622float2(__floats2bfloat162_rn(h0.x * rs_next * w0.x, h0.y * rs_next * w0.y));
      f1 = __bfloat1622float2(__floats2bfloat162_rn(h1.x * rs_next * w1.x, h1.y * rs_next * w1.y));
      f2 = __bfloat1622float2(__floats2bfloat162_rn(h2.x * rs_next * w2.x, h2.y * rs_next * w2.y));
      f3 = __bfloat1622float2(__floats2bfloat162_rn(h3.x * rs_next * w3.x, h3.y * rs_next * w3.y));
    } else {
      const float2 h0 = __bfloat1622float2(hp[0]), h1 = __bfloat1622float2(hp[1]);
      const float2 h2 = __bfloat1622float2(hp[2]), h3 = __bfloat1622float2(hp[3]);
      f0 = __bfloat1622float2(__floats2bfloat162_rn(h0.x * rs_next, h0.y * rs_next));
      f1 = __bfloat1622float2(__floats2bfloat162_rn(h1.x * rs_next, h1.y * rs_next));
      f2 = __bfloat1622float2(__floats2bfloat162_rn(h2.x * rs_next, h2.y * rs_next));
      f3 = __bfloat1622float2(__floats2bfloat162_rn(h3.x * rs_next, h3.y * rs_next));
    }
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t e8 = gl_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);
    uint2 out_q;
    out_q.x = (uint32_t)gl_cvt_f32x2_e4m3x2(f0.x * inv, f0.y * inv) |
              ((uint32_t)gl_cvt_f32x2_e4m3x2(f1.x * inv, f1.y * inv) << 16);
    out_q.y = (uint32_t)gl_cvt_f32x2_e4m3x2(f2.x * inv, f2.y * inv) |
              ((uint32_t)gl_cvt_f32x2_e4m3x2(f3.x * inv, f3.y * inv) << 16);
    *reinterpret_cast<uint2*>(yq + (size_t)row * K + off) = out_q;
    if (sub == 0) {
      const size_t soff = (((tr * (size_t)n_ktiles + (size_t)(kb >> 2)) * 32u + rsub) * 4u + rgrp) * 4u + (size_t)(kb & 3);
      ys_swz[soff] = e8;
    }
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

__global__ void silu_mul_gu_vec8_k(const bf16* __restrict__ gu, int M, int M_pad, int I,
                                   bf16* __restrict__ out, __half* __restrict__ f16_out) {
  const int i8 = I >> 3;
  const int rows = (f16_out && M_pad > M) ? M_pad : M;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)rows * i8) return;
  const int m = (int)(idx / i8);
  const int c = (int)(idx - (size_t)m * i8) << 3;
  gl_pdl_wait();
  gl_pdl_trigger();
  if (m >= M) {
    if (f16_out) *reinterpret_cast<uint4*>(f16_out + (size_t)m * I + c) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const bf16* gr = gu + (size_t)m * (2 * I) + c;
  const bf16* ur = gr + I;
  const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gr));
  const uint4 uv = __ldg(reinterpret_cast<const uint4*>(ur));
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fg = __bfloat1622float2(gp[j]);
    const float2 fu = __bfloat1622float2(up[j]);
    const float s0 = (fg.x / (1.f + expf(-fg.x))) * fu.x;
    const float s1 = (fg.y / (1.f + expf(-fg.y))) * fu.y;
    op[j] = __floats2bfloat162_rn(s0, s1);
  }
  if (out) *reinterpret_cast<uint4*>(out + (size_t)m * I + c) = *reinterpret_cast<const uint4*>(op);
  if (f16_out) {
    __half2 hp[4] = {bf162_to_clamped_h2(op[0]), bf162_to_clamped_h2(op[1]),
                     bf162_to_clamped_h2(op[2]), bf162_to_clamped_h2(op[3])};
    *reinterpret_cast<uint4*>(f16_out + (size_t)m * I + c) = *reinterpret_cast<const uint4*>(hp);
  }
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
  gl_pdl_wait();
  gl_pdl_trigger();
  if (SWIZZLE && m >= M) {
    *reinterpret_cast<uint2*>(q + (size_t)m * (I >> 1) + (size_t)b * 8) = make_uint2(0u, 0u);
    s[swz_off(m, b, cols4)] = 0u;
    return;
  }
  const bf16* gr = MERGED_GU ? (gate + (size_t)m * (2 * I) + (size_t)b * 16) : (gate + (size_t)m * I + (size_t)b * 16);
  const bf16* ur = MERGED_GU ? (gate + (size_t)m * (2 * I) + I + (size_t)b * 16) : (up + (size_t)m * I + (size_t)b * 16);

  const uint4 g0 = (M >= 256) ? gl_ld_cs_u4(gr) : *reinterpret_cast<const uint4*>(gr);
  const uint4 g1 = (M >= 256) ? gl_ld_cs_u4(gr + 8) : *reinterpret_cast<const uint4*>(gr + 8);
  const uint4 u0 = (M >= 256) ? gl_ld_cs_u4(ur) : *reinterpret_cast<const uint4*>(ur);
  const uint4 u1 = (M >= 256) ? gl_ld_cs_u4(ur + 8) : *reinterpret_cast<const uint4*>(ur + 8);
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
  const float sv = e4m3_to_f32(static_cast<uint8_t>(se));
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
  gl_pdl_wait();
  gl_pdl_trigger();
  if (m >= M) {
    *reinterpret_cast<uint2*>(q + (size_t)m * (K >> 1) + (size_t)b * 8) = make_uint2(0u, 0u);
    s[swz_off(m, b, cols4)] = 0u;
    return;
  }
  const bf16* xr = x + (size_t)m * ldx + (size_t)b * 16;
  const uint4 x0 = (M >= 256) ? gl_ld_cs_u4(xr) : *reinterpret_cast<const uint4*>(xr);
  const uint4 x1 = (M >= 256) ? gl_ld_cs_u4(xr + 8) : *reinterpret_cast<const uint4*>(xr + 8);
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
  const float sv = e4m3_to_f32(static_cast<uint8_t>(se));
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

__global__ void mul_sigmoid_gate_strided_vec8_k(bf16* __restrict__ x, const bf16* __restrict__ gate,
                                                int rows, int rows_pad, int cols, int ldg,
                                                __half* __restrict__ f16_out, bool write_bf16) {
  const int c8 = cols >> 3;
  const int tot_rows = (f16_out && rows_pad > rows) ? rows_pad : rows;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)tot_rows * c8) return;
  const int m = (int)(idx / c8);
  const int c = (int)(idx - (size_t)m * c8) << 3;
  gl_pdl_wait();
  gl_pdl_trigger();
  if (m >= rows) {
    if (f16_out) *reinterpret_cast<uint4*>(f16_out + (size_t)m * cols + c) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * cols + c);
  const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)m * ldg + c));
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fx = __bfloat1622float2(xp[j]);
    const float2 fg = __bfloat1622float2(gp[j]);
    const float s0 = 1.f / (1.f + __expf(-fg.x));
    const float s1 = 1.f / (1.f + __expf(-fg.y));
    op[j] = __floats2bfloat162_rn(fx.x * s0, fx.y * s1);
  }
  if (write_bf16) *reinterpret_cast<uint4*>(x + (size_t)m * cols + c) = *reinterpret_cast<const uint4*>(op);
  if (f16_out) {
    __half2 hp[4] = {bf162_to_clamped_h2(op[0]), bf162_to_clamped_h2(op[1]),
                     bf162_to_clamped_h2(op[2]), bf162_to_clamped_h2(op[3])};
    *reinterpret_cast<uint4*>(f16_out + (size_t)m * cols + c) = *reinterpret_cast<const uint4*>(hp);
  }
}

__global__ void scale_softcap_vec4_k(float4* __restrict__ l4, size_t n4, float mult, float cap) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  float4 v = l4[i];
  v.x *= mult; v.y *= mult; v.z *= mult; v.w *= mult;
  if (cap > 0.f) {
    v.x = cap * tanhf(v.x / cap);
    v.y = cap * tanhf(v.y / cap);
    v.z = cap * tanhf(v.z / cap);
    v.w = cap * tanhf(v.w / cap);
  }
  l4[i] = v;
}

__global__ void scale_softcap_k(float* __restrict__ l, size_t n, float mult, float cap) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  float v = l[i] * mult;
  if (cap > 0.f) v = cap * tanhf(v / cap);
  l[i] = v;
}

// ---- Argmax + Max + Temperature-Scaled SumExp (64 blocks per row, float4 vectorized 2-stage) ----------------------------
__global__ void argmax_part_k(const float* __restrict__ l, int V, const float* __restrict__ inv_temp,
                              float* __restrict__ part) {
  __shared__ float sm[8];
  __shared__ int32_t si[8];
  const int m = blockIdx.y, b = blockIdx.x;
  const float* row = l + (size_t)m * V;
  const float it = inv_temp ? inv_temp[m] : 1.f;
  float mx = -INFINITY;
  int32_t id = 0;
  if ((V & 3) == 0) {
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = b * blockDim.x + threadIdx.x; i4 < V4; i4 += gridDim.x * blockDim.x) {
      const float4 v4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      if (v4.x > mx || (v4.x == mx && base < id)) { mx = v4.x; id = base; }
      if (v4.y > mx || (v4.y == mx && base + 1 < id)) { mx = v4.y; id = base + 1; }
      if (v4.z > mx || (v4.z == mx && base + 2 < id)) { mx = v4.z; id = base + 2; }
      if (v4.w > mx || (v4.w == mx && base + 3 < id)) { mx = v4.w; id = base + 3; }
    }
  } else {
    for (int i = b * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
      const float v = row[i];
      if (v > mx || (v == mx && i < id)) { mx = v; id = i; }
    }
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
  if ((V & 3) == 0) {
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = b * blockDim.x + threadIdx.x; i4 < V4; i4 += gridDim.x * blockDim.x) {
      const float4 v4 = __ldg(row4 + i4);
      se += expf((v4.x - bmx) * it) + expf((v4.y - bmx) * it) +
            expf((v4.z - bmx) * it) + expf((v4.w - bmx) * it);
    }
  } else {
    for (int i = b * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
      se += expf((row[i] - bmx) * it);
    }
  }
  const float bse = cu::block_allreduce<8>(se, sm, 0.f);
  if (threadIdx.x == 0) {
    float* p = part + ((size_t)m * 64 + b) * 3;
    p[0] = bmx;
    p[1] = bse;
    p[2] = __int_as_float(si[0]);
  }
}

__global__ void argmax_reduce_k(const float* __restrict__ part, int M, const float* __restrict__ inv_temp,
                                int32_t* __restrict__ arg, float* __restrict__ rmax, float* __restrict__ rsum) {
  __shared__ float sm[2];
  __shared__ int32_t si[2];
  const int m = blockIdx.x;
  const int b = threadIdx.x;  // 0..63
  if (m >= M || b >= 64) return;
  const float* p = part + (size_t)m * 64 * 3;
  const float it = inv_temp ? inv_temp[m] : 1.f;
  float mx = p[b * 3];
  const float se = p[b * 3 + 1];
  int32_t id = __float_as_int(p[b * 3 + 2]);

  float wmx = mx;
  int32_t wid = id;
  for (int o = 16; o > 0; o >>= 1) {
    const float vm = __shfl_xor_sync(0xffffffffu, wmx, o);
    const int32_t vi = __shfl_xor_sync(0xffffffffu, wid, o);
    if (vm > wmx || (vm == wmx && vi < wid)) { wmx = vm; wid = vi; }
  }
  const int w = b >> 5;
  if ((b & 31) == 0) { sm[w] = wmx; si[w] = wid; }
  __syncthreads();
  float gmx = sm[0];
  int32_t gid = si[0];
  if (sm[1] > gmx || (sm[1] == gmx && si[1] < gid)) { gmx = sm[1]; gid = si[1]; }

  float v_se = (mx > -INFINITY) ? (se * expf((mx - gmx) * it)) : 0.f;
  for (int o = 16; o > 0; o >>= 1) v_se += __shfl_xor_sync(0xffffffffu, v_se, o);
  if ((b & 31) == 0) sm[w] = v_se;
  __syncthreads();
  if (b == 0) {
    arg[m] = gid;
    if (rmax) rmax[m] = gmx;
    if (rsum) rsum[m] = sm[0] + sm[1];
  }
}

__global__ void apply_seq_penalties_k(float* __restrict__ logits, int V, int row_begin, int row_end,
                                      const int32_t* __restrict__ ids, const float* __restrict__ deltas, int count) {
  const int r = row_begin + blockIdx.y;
  if (r >= row_end) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  const int32_t tid = ids[i];
  if (tid >= 0 && tid < V) logits[(size_t)r * V + tid] -= deltas[i];
}

__global__ void apply_seq_penalties_batch_k(float* __restrict__ logits, int V,
                                            const SeqPenSpan* __restrict__ spans, int n_spans,
                                            const int32_t* __restrict__ ids, const float* __restrict__ deltas) {
  const int s = (int)blockIdx.z;
  if (s >= n_spans) return;
  const SeqPenSpan sp = spans[s];
  const int r = sp.row_begin + (int)blockIdx.y;
  if (r >= sp.row_end) return;
  const int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= sp.count) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  const int idx = sp.off + i;
  const int32_t tid = ids[idx];
  if (tid >= 0 && tid < V) logits[(size_t)r * V + tid] -= deltas[idx];
}

__global__ void apply_extra_penalties_k(float* __restrict__ logits, int V, const int32_t* __restrict__ rows,
                                        const int32_t* __restrict__ toks, const float* __restrict__ deltas, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  const int32_t r = rows[i], tid = toks[i];
  if (r >= 0 && tid >= 0 && tid < V) logits[(size_t)r * V + tid] -= deltas[i];
}

// Fused 5-list deduplicated logit mask (grid: (ceil(n/256), rows), block: 256).
// Loads all 5 penalties for row r once into uniform registers; whole CTA early-exits when row_active == 0!
__global__ void mask_logits_packed_k(float* __restrict__ logits, int rows, int vocab,
                                     const float* __restrict__ penalties,
                                     const uint32_t* __restrict__ packed_ids,
                                     int n, uint32_t active_mask) {
  const int r = (int)blockIdx.y;
  if (r >= rows) return;
  const float p0 = (active_mask & 1u)  ? __ldg(penalties + (size_t)0 * rows + r) : 0.f;
  const float p1 = (active_mask & 2u)  ? __ldg(penalties + (size_t)1 * rows + r) : 0.f;
  const float p2 = (active_mask & 4u)  ? __ldg(penalties + (size_t)2 * rows + r) : 0.f;
  const float p3 = (active_mask & 8u)  ? __ldg(penalties + (size_t)3 * rows + r) : 0.f;
  const float p4 = (active_mask & 16u) ? __ldg(penalties + (size_t)4 * rows + r) : 0.f;
  const uint32_t row_active =
      ((p0 != 0.f) ? 1u : 0u) | ((p1 != 0.f) ? 2u : 0u) | ((p2 != 0.f) ? 4u : 0u) |
      ((p3 != 0.f) ? 8u : 0u) | ((p4 != 0.f) ? 16u : 0u);
  if (row_active == 0u) return;

  const int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t pk = __ldg(packed_ids + i);
  const uint32_t bits = (pk >> 24) & row_active;
  if (!bits) return;
  const int32_t id = static_cast<int32_t>(pk & 0x00FFFFFFu);
  gl_pdl_wait();
  gl_pdl_trigger();
  float* dst = logits + (size_t)r * vocab + id;
  float v = *dst;
  if (bits & 1u)  v = isinf(p0) ? -INFINITY : (v - p0);
  if (bits & 2u)  v = isinf(p1) ? -INFINITY : (v - p1);
  if (bits & 4u)  v = isinf(p2) ? -INFINITY : (v - p2);
  if (bits & 8u)  v = isinf(p3) ? -INFINITY : (v - p3);
  if (bits & 16u) v = isinf(p4) ? -INFINITY : (v - p4);
  *dst = v;
}

// Zero-H2D uniform-row packed 5-list logit mask: penalties passed by value in constant-cache kernel args!
__global__ void mask_logits_packed_uniform_k(float* __restrict__ logits, int rows, int vocab,
                                             float p0, float p1, float p2, float p3, float p4,
                                             const uint32_t* __restrict__ packed_ids,
                                             int n, uint32_t active_mask) {
  const int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t pk = __ldg(packed_ids + i);
  const uint32_t bits = (pk >> 24) & active_mask;
  if (!bits) return;
  const int32_t id = static_cast<int32_t>(pk & 0x00FFFFFFu);
  const int r = (int)blockIdx.y;
  if (r >= rows) return;
  gl_pdl_wait();
  gl_pdl_trigger();
  float* dst = logits + (size_t)r * vocab + id;
  float v = *dst;
  if (bits & 1u)  v = isinf(p0) ? -INFINITY : (v - p0);
  if (bits & 2u)  v = isinf(p1) ? -INFINITY : (v - p1);
  if (bits & 4u)  v = isinf(p2) ? -INFINITY : (v - p2);
  if (bits & 8u)  v = isinf(p3) ? -INFINITY : (v - p3);
  if (bits & 16u) v = isinf(p4) ? -INFINITY : (v - p4);
  *dst = v;
}

}  // namespace

void embed_nvfp4(const Nvfp4Mat& E, const int32_t* ids, int M, bool normalize, float eps, bf16* out, int ldo, cudaStream_t st) {
  if (M <= 0) return;
  if ((E.K & 15) == 0 && (E.K >> 4) <= 448 && (ldo & 7) == 0) {
    gl_launch_pdl(embed_nvfp4_reg16_k, dim3(M), dim3(448), 0, st,
                  E.packed, E.scales, E.scale2, E.N, E.K, ids, normalize, eps, out, ldo);
  } else {
    gl_launch_pdl(embed_nvfp4_k, dim3(M), dim3(256), 0, st,
                  E.packed, E.scales, E.scale2, E.N, E.K, ids, normalize, eps, out, ldo);
  }
}

void nvfp4_w4a16_gemv(const Nvfp4Mat& W, const bf16* x, int ldx, int M, bf16* yb, float* yf, int ldy,
                      cudaStream_t st, float mult, float softcap, void* x_f16_scratch, bool x_f16_ready,
                      float* sk_partial_f32, int sk_splits, bool reduce_sk_to_yb) {
  if (M <= 0) return;
  HIVE_CHECK(W.K % 32 == 0, "glimmer nvfp4_w4a16_gemv: K must be multiple of 32");
  const SegInfo seg = make_seg_info(W);
  static const bool use_fast_w4a16 = [] {
    const char* v = getenv("HIVE_GLIMMER_FAST_W4A16");
    return !(v && *v && std::atoi(v) == 0);
  }();
  if (use_fast_w4a16 && ldx == W.K) {
    if (M <= 2) {
      const int grid = (W.N + 3) / 4;
      if (M == 1) {
        gl_launch_pdl(nvfp4_w4a16_u4_vec_k<1>, dim3(grid), dim3(128), 0, st,
                      W.packed, W.scales, seg, W.N, W.K, x, M, yb, yf, ldy, mult, softcap);
      } else {
        gl_launch_pdl(nvfp4_w4a16_u4_vec_k<2>, dim3(grid), dim3(128), 0, st,
                      W.packed, W.scales, seg, W.N, W.K, x, M, yb, yf, ldy, mult, softcap);
      }
      return;
    }
    if ((W.K % 256) == 0) {
      const int g16 = (W.N + 15) / 16;
      const int g32 = (W.N + 31) / 32;
      const int g64 = (W.N + 63) / 64;
      // CTA Split-K fast path for narrow-N shapes (qkvg N=8704 SK=2, o_proj N=6656 SK=4/2) on 188-SM SM120.
      if (sk_partial_f32 != nullptr && (sk_splits == 2 || sk_splits == 4) && x_f16_scratch != nullptr &&
          M <= 32 && yf == nullptr && softcap == 0.f && (W.N & 3) == 0 && (ldy & 3) == 0) {
        __half* xf = static_cast<__half*>(x_f16_scratch);
        const int m_pad = (M <= 16) ? 16 : 32;
        if (!x_f16_ready) {
          const size_t n8 = (size_t)m_pad * (W.K >> 3);
          gl_launch_pdl(bf16_to_f16_pad_k, dim3((unsigned)((n8 + 255) / 256)), dim3(256), 0, st,
                        x, ldx, xf, M, m_pad, W.K);
        }
        if (M <= 16) {
          gl_launch_pdl(nvfp4_w4a16_cpasync_sk_k<1, 2, 2>, dim3(g16, sk_splits), dim3(128), 0, st,
                        W.packed, W.scales, seg, W.N, W.K, xf, M, sk_partial_f32, mult, sk_splits);
        } else {
          gl_launch_pdl(nvfp4_w4a16_cpasync_sk_k<2, 2, 2>, dim3(g16, sk_splits), dim3(128), 0, st,
                        W.packed, W.scales, seg, W.N, W.K, xf, M, sk_partial_f32, mult, sk_splits);
        }
        if (reduce_sk_to_yb && yb != nullptr) {
          const size_t n4 = (size_t)M * (W.N >> 2);
          if (sk_splits == 2) {
            gl_launch_pdl(reduce_sk_bf16_vec4_k<2>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                          sk_partial_f32, M, W.N, yb, ldy);
          } else {
            gl_launch_pdl(reduce_sk_bf16_vec4_k<4>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                          sk_partial_f32, M, W.N, yb, ldy);
          }
        }
        return;
      }
      for (int m0 = 0; m0 < M; m0 += 64) {
        const int mc = std::min(64, M - m0);
        const bf16* xm = x ? (x + (size_t)m0 * ldx) : nullptr;
        bf16* ybm = yb ? (yb + (size_t)m0 * ldy) : nullptr;
        float* yfm = yf ? (yf + (size_t)m0 * ldy) : nullptr;
        if (x_f16_scratch != nullptr) {
          __half* xf = static_cast<__half*>(x_f16_scratch);
          const int mc_pad = (mc <= 16) ? 16 : ((mc <= 32) ? 32 : 64);
          if (!(x_f16_ready && m0 == 0 && M <= 64)) {
            const size_t n8 = (size_t)mc_pad * (W.K >> 3);
            gl_launch_pdl(bf16_to_f16_pad_k, dim3((unsigned)((n8 + 255) / 256)), dim3(256), 0, st,
                          xm, ldx, xf, mc, mc_pad, W.K);
          }
          if (mc <= 16) {
            if (W.N >= 16384) {
              // Double-buffered cp.async stage delivers 1,723 GB/s (439 us vs 479 us, bit-exact) on wide-N lm_head at M <= 16.
              static const bool lmh_dbl = [] {
                const char* v = getenv("HIVE_GLIMMER_W4A16_M16_DBL");
                return !(v && *v && std::atoi(v) == 0);
              }();
              if (lmh_dbl) {
                gl_launch_pdl(nvfp4_w4a16_cpasync_k<1, 4, 2, true>, dim3(g32), dim3(256), 0, st,
                              W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
              } else {
                gl_launch_pdl(nvfp4_w4a16_cpasync_k<1, 4, 2>, dim3(g32), dim3(256), 0, st,
                              W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
              }
            } else {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<1, 2, 4>, dim3(g16), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            }
          } else if (mc <= 32) {
            static const int small_m32_mode = [] {
              const char* v = getenv("HIVE_GLIMMER_W4A16_M32_MODE");
              return (v && *v) ? atoi(v) : 0;  // 0=<2,4,2> (REG:48, 5 CTAs/SM -> highest sustained 450W SM clock), 5=<2,4,2,DBL>
            }();
            if ((W.N >= 16384 && small_m32_mode != 7) || small_m32_mode == 0) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<2, 4, 2>, dim3(g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else if (small_m32_mode == 3) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<1, 4, 2>, dim3(g32, 2), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else if (small_m32_mode == 5 || small_m32_mode == 7) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<2, 4, 2, true, false, false>, dim3(g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else if (small_m32_mode == 6) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<2, 4, 2, true, false, true>, dim3(g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<1, 4, 2, false, true>, dim3(2, g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            }
          } else {
            static const int small_m64_mode = [] {
              const char* v = getenv("HIVE_GLIMMER_W4A16_M64_MODE");
              return (v && *v) ? atoi(v) : 0;  // 0=<4,4,2> (1x weight read, zero L2 power penalty at 450W)
            }();
            if (W.N >= 16384 || small_m64_mode == 0) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<4, 4, 2>, dim3(g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else if (small_m64_mode == 1) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<2, 4, 2, false, true>, dim3(2, g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else if (small_m64_mode == 4) {
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<2, 4, 2, true, true>, dim3(2, g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            } else {
              const int mt = (mc + 15) / 16;
              gl_launch_pdl(nvfp4_w4a16_cpasync_k<1, 4, 2, false, true>, dim3(mt, g32), dim3(256), 0, st,
                            W.packed, W.scales, seg, W.N, W.K, xf, mc, ybm, yfm, ldy, mult, softcap);
            }
          }
        } else if (mc <= 16) {
          nvfp4_w4a16_ks2_bn32_k<1><<<g32, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, mc, ybm, yfm, ldy, mult, softcap);
        } else if (mc <= 32) {
          nvfp4_w4a16_ks2_bn32_k<2><<<g32, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, mc, ybm, yfm, ldy, mult, softcap);
        } else if (W.N > 32768) {
          nvfp4_w4a16_smemx_bn64_k<4><<<g64, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, mc, ybm, yfm, ldy, mult, softcap);
        } else {
          nvfp4_w4a16_ks2_bn32_k<4><<<g32, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, xm, mc, ybm, yfm, ldy, mult, softcap);
        }
      }
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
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

void nvfp4_w4a4_nostall(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w, const uint8_t* ws,
                        int N, int K, float alpha, bf16* yb, int ldy, cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 32 && (K % 128) == 0, "glimmer nvfp4_w4a4_nostall shape");
  static const bool use_1x8 = [] {
    const char* v = getenv("HIVE_GLIMMER_W4A4_1X8");
    return (v && *v && std::atoi(v) != 0);
  }();
  const SegInfo empty_seg{};
  float* const null_f32 = nullptr;
  if (M <= 16) {
    if (use_1x8 && (K >= 4096)) {
      gl_launch_pdl(nvfp4_w4a4_nostall16_k<1, 8, false, false>, dim3((N + 7) / 8), dim3(256), 0, st,
                    xq, xs, M, w, ws, N, K, alpha, yb, ldy, empty_seg, null_f32, 0.f);
    } else if (N >= 16384) {
      gl_launch_pdl(nvfp4_w4a4_nostall16_k<4, 2, false, false>, dim3((N + 31) / 32), dim3(256), 0, st,
                    xq, xs, M, w, ws, N, K, alpha, yb, ldy, empty_seg, null_f32, 0.f);
    } else {
      gl_launch_pdl(nvfp4_w4a4_nostall16_k<2, 4, false, false>, dim3((N + 15) / 16), dim3(256), 0, st,
                    xq, xs, M, w, ws, N, K, alpha, yb, ldy, empty_seg, null_f32, 0.f);
    }
  } else {
    if (N >= 16384) {
      gl_launch_pdl(nvfp4_w4a4_nostall32_k<4, 2>, dim3((N + 31) / 32), dim3(256), 0, st,
                    xq, xs, M, w, ws, N, K, alpha, yb, ldy);
    } else {
      gl_launch_pdl(nvfp4_w4a4_nostall32_k<2, 4>, dim3((N + 15) / 16), dim3(256), 0, st,
                    xq, xs, M, w, ws, N, K, alpha, yb, ldy);
    }
  }
}

void nvfp4_w4a4_nostall16_sk(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w, const uint8_t* ws,
                             int N, int K, float alpha, float* partial_f32, int sk_splits, bf16* yb, int ldy,
                             cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 16 && (K % 128) == 0 && (sk_splits == 2 || sk_splits == 4),
             "glimmer nvfp4_w4a4_nostall16_sk shape");
  const SegInfo empty_seg{};
  gl_launch_pdl(nvfp4_w4a4_nostall16_sk_k<1, 4, false>, dim3((N + 7) / 8, sk_splits), dim3(128), 0, st,
                xq, xs, M, w, ws, N, K, alpha, partial_f32, sk_splits, empty_seg);
  if (yb != nullptr) {
    HIVE_CHECK((N & 3) == 0 && (ldy & 3) == 0, "glimmer nvfp4_w4a4_nostall16_sk alignment");
    const size_t n4 = (size_t)M * (N >> 2);
    if (sk_splits == 2) {
      gl_launch_pdl(reduce_sk_bf16_vec4_k<2>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                    partial_f32, M, N, yb, ldy);
    } else {
      gl_launch_pdl(reduce_sk_bf16_vec4_k<4>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                    partial_f32, M, N, yb, ldy);
    }
  }
}

void nvfp4_w4a4_nostall16_seg(const uint8_t* xq, const uint8_t* xs, int M, const Nvfp4Mat& W,
                              float act_scale, bf16* yb, int ldy, cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 16 && (W.K % 128) == 0, "glimmer nvfp4_w4a4_nostall16_seg shape");
  const SegInfo seg = make_seg_info(W);
  float* const null_f32 = nullptr;
  static const bool use_1x8 = [] {
    const char* v = getenv("HIVE_GLIMMER_W4A4_1X8");
    return (v && *v && std::atoi(v) != 0);
  }();
  if (use_1x8 && (W.K >= 4096)) {
    gl_launch_pdl(nvfp4_w4a4_nostall16_k<1, 8, true, false>, dim3((W.N + 7) / 8), dim3(256), 0, st,
                  xq, xs, M, W.packed, W.scales, W.N, W.K, act_scale, yb, ldy, seg, null_f32, 0.f);
  } else if (W.N >= 16384) {
    gl_launch_pdl(nvfp4_w4a4_nostall16_k<4, 2, true, false>, dim3((W.N + 31) / 32), dim3(256), 0, st,
                  xq, xs, M, W.packed, W.scales, W.N, W.K, act_scale, yb, ldy, seg, null_f32, 0.f);
  } else {
    gl_launch_pdl(nvfp4_w4a4_nostall16_k<2, 4, true, false>, dim3((W.N + 15) / 16), dim3(256), 0, st,
                  xq, xs, M, W.packed, W.scales, W.N, W.K, act_scale, yb, ldy, seg, null_f32, 0.f);
  }
}

void nvfp4_w4a4_nostall16_seg_sk(const uint8_t* xq, const uint8_t* xs, int M, const Nvfp4Mat& W,
                                 float act_scale, float* partial_f32, int sk_splits, bf16* yb, int ldy,
                                 cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 16 && (W.K % 128) == 0 && (sk_splits == 2 || sk_splits == 4),
             "glimmer nvfp4_w4a4_nostall16_seg_sk shape");
  const SegInfo seg = make_seg_info(W);
  gl_launch_pdl(nvfp4_w4a4_nostall16_sk_k<1, 4, true>, dim3((W.N + 7) / 8, sk_splits), dim3(128), 0, st,
                xq, xs, M, W.packed, W.scales, W.N, W.K, act_scale, partial_f32, sk_splits, seg);
  if (yb != nullptr) {
    HIVE_CHECK((W.N & 3) == 0 && (ldy & 3) == 0, "glimmer nvfp4_w4a4_nostall16_seg_sk alignment");
    const size_t n4 = (size_t)M * (W.N >> 2);
    if (sk_splits == 2) {
      gl_launch_pdl(reduce_sk_bf16_vec4_k<2>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                    partial_f32, M, W.N, yb, ldy);
    } else {
      gl_launch_pdl(reduce_sk_bf16_vec4_k<4>, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                    partial_f32, M, W.N, yb, ldy);
    }
  }
}

void nvfp4_w4a4_nostall16_f32(const uint8_t* xq, const uint8_t* xs, int M, const Nvfp4Mat& W,
                              float act_scale, float* yf, int ldy, float mult, float softcap, cudaStream_t st) {
  HIVE_CHECK(M >= 1 && M <= 16 && (W.K % 128) == 0, "glimmer nvfp4_w4a4_nostall16_f32 shape");
  const float alpha = act_scale * W.scale2 * mult;
  const SegInfo empty_seg{};
  bf16* const null_bf16 = nullptr;
  // <1, 8> 8-slice K decomposition delivers 1,803 GB/s (419.6 us vs 426.5 us) on 202K-vocab FP32 draft lm_head.
  static const bool use_1x8 = [] {
    const char* v = getenv("HIVE_GLIMMER_W4A4_F32_1X8");
    return !(v && *v && std::atoi(v) == 0);
  }();
  if (use_1x8 && (W.K >= 4096)) {
    gl_launch_pdl(nvfp4_w4a4_nostall16_k<1, 8, false, true>, dim3((W.N + 7) / 8), dim3(256), 0, st,
                  xq, xs, M, W.packed, W.scales, W.N, W.K, alpha, null_bf16, ldy, empty_seg, yf, softcap);
  } else {
    gl_launch_pdl(nvfp4_w4a4_nostall16_k<4, 2, false, true>, dim3((W.N + 31) / 32), dim3(256), 0, st,
                  xq, xs, M, W.packed, W.scales, W.N, W.K, alpha, null_bf16, ldy, empty_seg, yf, softcap);
  }
}

void nvfp4_w4a16_dequant(const Nvfp4Mat& W, bf16* out, cudaStream_t st) {
  const SegInfo seg = make_seg_info(W);
  const size_t n_blocks = (size_t)W.N * (W.K >> 4);
  const int blocks = (int)std::min<size_t>((n_blocks + 255) / 256, 65535);
  nvfp4_dequant_k<<<blocks, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, out);
  CUDA_CHECK(cudaGetLastError());
}

void nvfp4_to_mxfp8_swz(const Nvfp4Mat& W, uint8_t* wq, uint8_t* ws_swz, cudaStream_t st) {
  HIVE_CHECK((W.K % 32) == 0, "glimmer nvfp4_to_mxfp8_swz requires K % 32 == 0");
  const SegInfo seg = make_seg_info(W);
  const int nb = W.K >> 5;
  const int rows_s = ((W.N + 127) >> 7) << 7;
  const size_t total = (size_t)rows_s * nb;
  const int blocks = (int)std::min<size_t>((total + 255) / 256, 65535);
  nvfp4_to_mxfp8_swz_k<<<blocks, 256, 0, st>>>(W.packed, W.scales, seg, W.N, W.K, wq, ws_swz);
  CUDA_CHECK(cudaGetLastError());
}

void act_quant_mxfp8_swz(const bf16* x, int M, int M_pad, int K, uint8_t* xq, uint8_t* xs_swz, cudaStream_t st) {
  HIVE_CHECK((K % 32) == 0, "glimmer act_quant_mxfp8_swz requires K % 32 == 0");
  const int nb = K >> 5;
  const int rows_s = ((M_pad + 127) >> 7) << 7;
  const int64_t total_threads = (int64_t)rows_s * nb * 4;
  act_quant_mxfp8_swz_k<<<(int)((total_threads + 255) / 256), 256, 0, st>>>(x, M, M_pad, K, xq, xs_swz);
  CUDA_CHECK(cudaGetLastError());
}

void swizzle_mxfp8_scales(const uint8_t* sc_rm, int N, int K, uint8_t* sc_swz, cudaStream_t st) {
  HIVE_CHECK((K % 32) == 0, "glimmer swizzle_mxfp8_scales requires K % 32 == 0");
  const int nb = K >> 5;
  const int rows_s = ((N + 127) >> 7) << 7;
  const size_t total = (size_t)rows_s * nb;
  swizzle_mxfp8_scales_k<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(sc_rm, N, K, sc_swz);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm(const bf16* x, int ldx, const bf16* w, int M, int K, float eps, bf16* out, int ldo, cudaStream_t st,
             void* f16_out, int m_pad_f16) {
  if (M <= 0) return;
  const int rows = (f16_out && m_pad_f16 > M) ? m_pad_f16 : M;
  __half* f16_p = static_cast<__half*>(f16_out);
  if ((K & 15) == 0 && (K >> 4) <= 448 && (ldx & 7) == 0 && (out == nullptr || (ldo & 7) == 0)) {
    gl_launch_pdl(rmsnorm_reg16_k, dim3(rows), dim3(448), 0, st, x, ldx, w, M, K, eps, out, ldo, f16_p);
  } else {
    gl_launch_pdl(rmsnorm_k, dim3(rows), dim3(256), 0, st, x, ldx, w, M, K, eps, out, ldo, f16_p);
  }
}

void add_postnorm(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int K, float post_eps, cudaStream_t st,
                  const bf16* next_w, float next_eps, bf16* next_out, int ldo,
                  void* next_f16_out, int m_pad_f16, const float* y_partial_f32, int sk_splits,
                  bf16* tap_out, int tap_ld, int tap_row_skip) {
  if (M <= 0) return;
  const int rows = (next_f16_out && m_pad_f16 > M) ? m_pad_f16 : M;
  __half* nf16 = static_cast<__half*>(next_f16_out);
  const float* const null_f32 = nullptr;
  const bool use_reg16 = ((K & 15) == 0) && ((K >> 4) <= 448);
  if (use_reg16) {
    if (y_partial_f32 != nullptr && sk_splits == 4) {
      gl_launch_pdl(add_postnorm_reg16_k<4>, dim3(rows), dim3(448), 0, st,
                    h, y, ldy, y_partial_f32, post_w, M, K, post_eps, next_w, next_eps,
                    next_out, ldo, nf16, tap_out, tap_ld, tap_row_skip);
      return;
    }
    if (y_partial_f32 != nullptr && sk_splits == 2) {
      gl_launch_pdl(add_postnorm_reg16_k<2>, dim3(rows), dim3(448), 0, st,
                    h, y, ldy, y_partial_f32, post_w, M, K, post_eps, next_w, next_eps,
                    next_out, ldo, nf16, tap_out, tap_ld, tap_row_skip);
      return;
    }
    if (y_partial_f32 == nullptr || sk_splits <= 1) {
      gl_launch_pdl(add_postnorm_reg16_k<1>, dim3(rows), dim3(448), 0, st,
                    h, y, ldy, null_f32, post_w, M, K, post_eps, next_w, next_eps,
                    next_out, ldo, nf16, tap_out, tap_ld, tap_row_skip);
      return;
    }
  }
  HIVE_CHECK(y_partial_f32 == nullptr || sk_splits <= 1, "glimmer add_postnorm split-k requires K%16==0 and K<=7168");
  const bool want_next = (next_out != nullptr) || (next_f16_out != nullptr);
  const size_t smem = want_next ? (size_t)K * sizeof(bf16) : 0;
  add_postnorm_k<<<rows, 256, smem, st>>>(h, y, ldy, post_w, M, K, post_eps, next_w, next_eps,
                                          next_out, ldo, nf16,
                                          tap_out, tap_ld, tap_row_skip);
  CUDA_CHECK(cudaGetLastError());
}

void add_postnorm_quant_nvfp4(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int M_pad, int K,
                              float post_eps, const bf16* next_w, float next_eps, float ga,
                              uint8_t* q, uint8_t* s, bool swizzle, cudaStream_t st,
                              const float* y_partial_f32, int sk_splits) {
  if (M <= 0) return;
  const int nb = K >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const int rows = (swizzle && M_pad > M) ? M_pad : M;
  const float* const null_f32 = nullptr;
  const bool use_reg16 = ((K & 15) == 0) && (nb <= 448);
  if (use_reg16) {
    if (y_partial_f32 != nullptr && sk_splits == 4) {
      if (swizzle) gl_launch_pdl(add_postnorm_quant_nvfp4_reg16_k<true, 4>, dim3(rows), dim3(448), 0, st,
                                 h, y, ldy, y_partial_f32, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, cols4);
      else         gl_launch_pdl(add_postnorm_quant_nvfp4_reg16_k<false, 4>, dim3(M), dim3(448), 0, st,
                                 h, y, ldy, y_partial_f32, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, 0);
      return;
    }
    if (y_partial_f32 != nullptr && sk_splits == 2) {
      if (swizzle) gl_launch_pdl(add_postnorm_quant_nvfp4_reg16_k<true, 2>, dim3(rows), dim3(448), 0, st,
                                 h, y, ldy, y_partial_f32, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, cols4);
      else         gl_launch_pdl(add_postnorm_quant_nvfp4_reg16_k<false, 2>, dim3(M), dim3(448), 0, st,
                                 h, y, ldy, y_partial_f32, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, 0);
      return;
    }
    if (y_partial_f32 == nullptr || sk_splits <= 1) {
      if (swizzle) gl_launch_pdl(add_postnorm_quant_nvfp4_reg16_k<true, 1>, dim3(rows), dim3(448), 0, st,
                                 h, y, ldy, null_f32, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, cols4);
      else         gl_launch_pdl(add_postnorm_quant_nvfp4_reg16_k<false, 1>, dim3(M), dim3(448), 0, st,
                                 h, y, ldy, null_f32, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, 0);
      return;
    }
  }
  HIVE_CHECK(y_partial_f32 == nullptr || sk_splits <= 1, "glimmer add_postnorm_quant_nvfp4 split-k requires K%16==0 and K<=7168");
  const size_t smem = (size_t)K * sizeof(bf16);
  if (swizzle) {
    add_postnorm_quant_nvfp4_k<true><<<rows, 256, smem, st>>>(
        h, y, ldy, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, cols4);
  } else {
    add_postnorm_quant_nvfp4_k<false><<<M, 256, smem, st>>>(
        h, y, ldy, post_w, M, K, post_eps, next_w, next_eps, ga, q, s, 0);
  }
  CUDA_CHECK(cudaGetLastError());
}

void add_postnorm_quant_mxfp8(bf16* h, const bf16* y, int ldy, const bf16* post_w, int M, int M_pad, int K,
                              float post_eps, const bf16* next_w, float next_eps,
                              uint8_t* xq, uint8_t* xs_swz, cudaStream_t st,
                              bf16* tap_out, int tap_ld, int tap_row_skip) {
  if (M <= 0) return;
  HIVE_CHECK((K % 32) == 0, "glimmer add_postnorm_quant_mxfp8 requires K % 32 == 0");
  const int rows_s = ((M_pad + 127) >> 7) << 7;
  const size_t smem = (size_t)K * sizeof(bf16);
  add_postnorm_quant_mxfp8_k<<<rows_s, 256, smem, st>>>(
      h, y, ldy, post_w, M, M_pad, K, post_eps, next_w, next_eps, xq, xs_swz, tap_out, tap_ld, tap_row_skip);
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
  gl_launch_pdl(silu_mul_quant_nvfp4_k<false, false>, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st,
                gate, up, M, M, I, ga, q, s, 0);
}

void silu_mul_quant_nvfp4_swz(const bf16* gate, const bf16* up, int M, int I, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st) {
  const int nb = I >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const size_t tot = (size_t)M * nb;
  if (tot == 0) return;
  gl_launch_pdl(silu_mul_quant_nvfp4_k<true, false>, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st,
                gate, up, M, M, I, ga, q, s_swz, cols4);
}

void silu_mul_gu(const bf16* gu, int M, int I, bf16* out, cudaStream_t st, void* f16_out, int m_pad_f16) {
  const size_t tot = (size_t)M * I;
  if (tot == 0) return;
  if ((I & 7) == 0) {
    const int rows = (f16_out && m_pad_f16 > M) ? m_pad_f16 : M;
    const size_t n8 = (size_t)rows * (I >> 3);
    gl_launch_pdl(silu_mul_gu_vec8_k, dim3((unsigned)((n8 + 255) / 256)), dim3(256), 0, st,
                  gu, M, rows, I, out, static_cast<__half*>(f16_out));
  } else {
    HIVE_CHECK(f16_out == nullptr && out != nullptr, "glimmer silu_mul_gu f16_out requires I % 8 == 0");
    silu_mul_k<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(gu, 2 * I, gu + I, 2 * I, M, I, out, I);
    CUDA_CHECK(cudaGetLastError());
  }
}

void silu_mul_gu_quant_nvfp4_rm(const bf16* gu, int M, int I, float ga, uint8_t* q, uint8_t* s, cudaStream_t st) {
  const size_t tot = (size_t)M * (I >> 4);
  if (tot == 0) return;
  const bf16* const null_up = nullptr;
  gl_launch_pdl(silu_mul_quant_nvfp4_k<false, true>, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st,
                gu, null_up, M, M, I, ga, q, s, 0);
}

void silu_mul_gu_quant_nvfp4_swz(const bf16* gu, int M, int I, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st, int M_pad) {
  const int nb = I >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const int rows = (M_pad > M) ? M_pad : M;
  const size_t tot = (size_t)rows * nb;
  if (tot == 0) return;
  const bf16* const null_up = nullptr;
  gl_launch_pdl(silu_mul_quant_nvfp4_k<true, true>, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st,
                gu, null_up, M, rows, I, ga, q, s_swz, cols4);
}

void quant_nvfp4_swz_fast(const bf16* x, int ldx, int M, int M_pad, int K, float ga, uint8_t* q, uint8_t* s_swz, cudaStream_t st) {
  if (M <= 0) return;
  const int nb = K >> 4;
  const int cols4 = ((nb + 3) / 4) * 4;
  const int rows = (M_pad > M) ? M_pad : M;
  const size_t tot = (size_t)rows * nb;
  gl_launch_pdl(quant_nvfp4_swz_fast_k, dim3((unsigned)((tot + 255) / 256)), dim3(256), 0, st,
                x, ldx, M, rows, K, ga, q, s_swz, cols4);
}

void mul_sigmoid_gate(bf16* attn_out, const bf16* gate, size_t n, cudaStream_t st) {
  if (n == 0) return;
  mul_sigmoid_gate_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(attn_out, gate, n);
  CUDA_CHECK(cudaGetLastError());
}

void mul_sigmoid_gate_strided(bf16* attn_out, const bf16* gate, int rows, int cols, int ldg, cudaStream_t st,
                              void* f16_out, int m_pad_f16, bool write_bf16) {
  const size_t tot = (size_t)rows * cols;
  if (tot == 0) return;
  if ((cols & 7) == 0 && (ldg & 7) == 0) {
    const int tot_rows = (f16_out && m_pad_f16 > rows) ? m_pad_f16 : rows;
    const size_t n8 = (size_t)tot_rows * (cols >> 3);
    gl_launch_pdl(mul_sigmoid_gate_strided_vec8_k, dim3((unsigned)((n8 + 255) / 256)), dim3(256), 0, st,
                  attn_out, gate, rows, tot_rows, cols, ldg, static_cast<__half*>(f16_out), write_bf16);
  } else {
    HIVE_CHECK(f16_out == nullptr && write_bf16, "glimmer mul_sigmoid_gate_strided f16_out requires cols/ldg % 8 == 0");
    mul_sigmoid_gate_strided_k<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(attn_out, gate, rows, cols, ldg);
    CUDA_CHECK(cudaGetLastError());
  }
}

void scale_softcap_f32(float* logits, size_t n, float mult, float cap, cudaStream_t st) {
  if (n == 0) return;
  if ((n & 3u) == 0 && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0)) {
    const size_t n4 = n >> 2;
    gl_launch_pdl(scale_softcap_vec4_k, dim3((unsigned)((n4 + 255) / 256)), dim3(256), 0, st,
                  reinterpret_cast<float4*>(logits), n4, mult, cap);
  } else {
    gl_launch_pdl(scale_softcap_k, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st,
                  logits, n, mult, cap);
  }
}

void argmax_sumexp(const float* logits, int M, int V, float* part, int32_t* arg, float* rmax, float* rsum,
                   cudaStream_t st, const float* inv_temp) {
  if (M <= 0) return;
  argmax_part_k<<<dim3(64, M), 256, 0, st>>>(logits, V, inv_temp, part);
  argmax_reduce_k<<<M, 64, 0, st>>>(part, M, inv_temp, arg, rmax, rsum);
  CUDA_CHECK(cudaGetLastError());
}

void apply_seq_penalties_f32(float* logits, int V, int row_begin, int row_end,
                             const int32_t* ids, const float* deltas, int count, cudaStream_t st) {
  if (count <= 0 || row_end <= row_begin) return;
  gl_launch_pdl(apply_seq_penalties_k, dim3((count + 255) / 256, row_end - row_begin), dim3(256), 0, st,
                logits, V, row_begin, row_end, ids, deltas, count);
}

void apply_seq_penalties_batch_f32(float* logits, int V, const SeqPenSpan* spans, int n_spans,
                                   int max_count, int max_span_rows,
                                   const int32_t* ids, const float* deltas, cudaStream_t st) {
  if (n_spans <= 0 || max_count <= 0 || max_span_rows <= 0) return;
  gl_launch_pdl(apply_seq_penalties_batch_k,
                dim3((max_count + 255) / 256, max_span_rows, n_spans), dim3(256), 0, st,
                logits, V, spans, n_spans, ids, deltas);
}

void apply_extra_penalties_f32(float* logits, int V, const int32_t* rows, const int32_t* toks,
                               const float* deltas, int count, cudaStream_t st) {
  if (count <= 0) return;
  gl_launch_pdl(apply_extra_penalties_k, dim3((count + 255) / 256), dim3(256), 0, st,
                logits, V, rows, toks, deltas, count);
}

__global__ void mask_logits_k(float* __restrict__ lg, int rows, int V,
                              const float* __restrict__ pen, const int32_t* __restrict__ ids, int n) {
  const int j = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const int32_t id = ids[j];
  for (int r = 0; r < rows; ++r) {
    const float p = pen[r];
    if (p != 0.f) {
      float* x = lg + (size_t)r * V + id;
      *x = isinf(p) ? -INFINITY : (*x - p);
    }
  }
}

void mask_logits_f32(float* logits, int rows, int V, const float* pen, const int32_t* ids, int n, cudaStream_t st) {
  if (rows <= 0 || n <= 0) return;
  mask_logits_k<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(logits, rows, V, pen, ids, n);
  CUDA_CHECK(cudaGetLastError());
}

void mask_logits_packed_f32(float* logits, int rows, int V, const float* penalties,
                            const uint32_t* packed_ids, int n, uint32_t active_mask, cudaStream_t st) {
  if (rows <= 0 || n <= 0 || active_mask == 0u) return;
  gl_launch_pdl(mask_logits_packed_k, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256), 0, st,
                logits, rows, V, penalties, packed_ids, n, active_mask);
}

void mask_logits_packed_uniform_f32(float* logits, int rows, int V,
                                    float p0, float p1, float p2, float p3, float p4,
                                    const uint32_t* packed_ids, int n, uint32_t active_mask, cudaStream_t st) {
  if (rows <= 0 || n <= 0 || active_mask == 0u) return;
  gl_launch_pdl(mask_logits_packed_uniform_k, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256), 0, st,
                logits, rows, V, p0, p1, p2, p3, p4, packed_ids, n, active_mask);
}

__global__ void glimmer_hash128_k(const uint8_t* __restrict__ p, size_t nbytes, uint64_t* __restrict__ out2) {
  const size_t n8 = nbytes >> 3;
  const uint64_t* p8 = reinterpret_cast<const uint64_t*>(p);
  uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)threadIdx.x * 0xbf58476d1ce4e5b9ULL);
  uint64_t h1 = 0x94d049bb133111ebULL ^ ((uint64_t)threadIdx.x * 0x517cc1b727220a95ULL);
  for (size_t i = threadIdx.x; i < n8; i += blockDim.x) {
    uint64_t v = p8[i] ^ (i * 0x9e3779b97f4a7c15ULL);
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    h0 ^= v;
    h1 += (v ^ (v >> 31));
  }
  if (threadIdx.x == 0) {
    for (size_t b = (n8 << 3); b < nbytes; ++b) {
      h0 = (h0 ^ p[b]) * 0x100000001b3ULL;
      h1 ^= ((uint64_t)p[b] << ((b & 7) * 8));
    }
    h0 ^= (uint64_t)nbytes;
  }
  for (int off = 16; off > 0; off >>= 1) {
    h0 ^= __shfl_xor_sync(0xffffffffu, h0, off);
    h1 += __shfl_xor_sync(0xffffffffu, h1, off);
  }
  __shared__ uint64_t s0[8], s1[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    s0[wid] = h0;
    s1[wid] = h1;
  }
  __syncthreads();
  if (wid == 0) {
    uint64_t a = (lane < 8) ? s0[lane] : 0ULL;
    uint64_t b = (lane < 8) ? s1[lane] : 0ULL;
    for (int off = 4; off > 0; off >>= 1) {
      a ^= __shfl_xor_sync(0xffffffffu, a, off);
      b += __shfl_xor_sync(0xffffffffu, b, off);
    }
    if (lane == 0) {
      out2[0] = a;
      out2[1] = b;
    }
  }
}

void hash128_dev(const void* data, size_t nbytes, uint64_t* d_out2, cudaStream_t st) {
  glimmer_hash128_k<<<1, 256, 0, st>>>(static_cast<const uint8_t*>(data), nbytes, d_out2);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::glimmer::k
