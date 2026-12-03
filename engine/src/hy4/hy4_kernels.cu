// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash CUDA FP8 PTX linear/dequant, elementwise, RMSNorm, iHC, Engram, M-RoPE, Router, layout, and DFly2 kernels.
#include "hive/hy4/hy4_kernels.h"

#include <cstring>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "hive/common.h"
#include "hive/glm/fp8b.h"

namespace hive::hy4 {

namespace {

constexpr float kEngramEps = 1.1920928955078125e-7f;  // IEEE-754 FLT_EPSILON (PyTorch nn.RMSNorm default)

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

__device__ __forceinline__ void bf16x4_to_f(const uint2 v, float (&f)[4]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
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

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint4 pack_bf16x8_scaled(const float* f, float s) {
  return make_uint4(pack_bf16x2_u32(f[0] * s, f[1] * s),
                    pack_bf16x2_u32(f[2] * s, f[3] * s),
                    pack_bf16x2_u32(f[4] * s, f[5] * s),
                    pack_bf16x2_u32(f[6] * s, f[7] * s));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---- SM120 PTX FP8 E4M3 block-128 GEMV (M <= 8) ----
// One warp per output row n, 8 warps (256 threads) per block.
// Each lane loads 16 FP8 weights via streaming uint4 load and converts via cvt.rn.f16x2.e4m3x2.
template <int MM>
__global__ void __launch_bounds__(256)
hy4_fp8_gemv_k(const uint8_t* __restrict__ W, const float* __restrict__ S, int N, int K,
               const bf16* __restrict__ x, int ldx, int M, bf16* __restrict__ y, int ldy) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const int kb_n = (K + 127) / 128;
  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
  const float* srow = S + static_cast<size_t>(n >> 7) * kb_n;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  const int n_chunks = K >> 4;
  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = ld_stream(wr + c);
    const float s = __ldg(srow + (c >> 3));
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float d[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) d[m] = 0.0f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float w4[4];
      e4m3x4(words[j], w4);
#pragma unroll
      for (int m = 0; m < MM; ++m) {
        if constexpr (MM > 1) {
          if (m >= M) break;
        }
        const uint2 xr = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * ldx + c * 16 + j * 4));
        float xf[4];
        bf16x4_to_f(xr, xf);
        d[m] = fmaf(w4[0], xf[0], fmaf(w4[1], xf[1], fmaf(w4[2], xf[2], fmaf(w4[3], xf[3], d[m]))));
      }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) {
        if (m >= M) break;
      }
      acc[m] = fmaf(d[m], s, acc[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) {
      if (m >= M) break;
    }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) y[static_cast<size_t>(m) * ldy + n] = f2bf(sum);
  }
}

// ---- SM120 Streaming BF16 GEMV (M <= 8, 4 warps/block = 128 threads, 1 warp per output row) ----
// Streams 8 BF16 weights per lane via ld.global.nc.L1::no_allocate.v4.u32 with FP32 accumulation.
template <int MM, bool ACC, bool F32_OUT, bool HAS_BIAS>
__global__ void __launch_bounds__(128)
hy4_bf16_gemv_k(const bf16* __restrict__ W, int N, int K,
                const bf16* __restrict__ x, int ldx, int M,
                void* __restrict__ y_out, int ldy, const bf16* __restrict__ bias) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);
  const int n_chunks = K >> 3;

  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 q = ld_stream(wr + c);
    float wf[8];
    bf16x8_to_f(q, wf);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) {
        if (m >= M) break;
      }
      const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * ldx) + c);
      float xf[8];
      bf16x8_to_f(xr, xf);
      acc[m] = fmaf(wf[0], xf[0], fmaf(wf[1], xf[1], fmaf(wf[2], xf[2], fmaf(wf[3], xf[3],
               fmaf(wf[4], xf[4], fmaf(wf[5], xf[5], fmaf(wf[6], xf[6], fmaf(wf[7], xf[7], acc[m]))))))));
    }
  }

  const float bv = (HAS_BIAS && lane == 0) ? bf2f(__ldg(bias + n)) : 0.0f;
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) {
      if (m >= M) break;
    }
    const float sum = warp_sum(acc[m]);
    if (lane == 0) {
      const size_t idx = static_cast<size_t>(m) * ldy + n;
      if constexpr (F32_OUT) {
        static_cast<float*>(y_out)[idx] = sum + bv;
      } else if constexpr (ACC) {
        bf16* yp = static_cast<bf16*>(y_out);
        yp[idx] = f2bf(sum + bv + bf2f(yp[idx]));
      } else {
        static_cast<bf16*>(y_out)[idx] = f2bf(sum + bv);
      }
    }
  }
}

// ---- SM120 Fused BF16 Gate + Up + Plain SiLU-Mul GEMV (M <= 8, 4 warps/block) ----
// Reads input activation x[m] ONCE while streaming W_gate[n] and W_up[n], avoiding intermediate buffers & silu launch.
template <int MM>
__global__ void __launch_bounds__(128)
hy4_bf16_gu_silu_gemv_k(const bf16* __restrict__ Wg, const bf16* __restrict__ Wu, int N, int K,
                        const bf16* __restrict__ x, int M, bf16* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= N) return;

  const uint4* wgr = reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(n) * K);
  const uint4* wur = reinterpret_cast<const uint4*>(Wu + static_cast<size_t>(n) * K);
  const int n_chunks = K >> 3;

  float ag[MM], au[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    ag[m] = 0.0f;
    au[m] = 0.0f;
  }

  for (int c = lane; c < n_chunks; c += 32) {
    const uint4 qg = ld_stream(wgr + c);
    const uint4 qu = ld_stream(wur + c);
    float wg[8], wu[8];
    bf16x8_to_f(qg, wg);
    bf16x8_to_f(qu, wu);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if constexpr (MM > 1) {
        if (m >= M) break;
      }
      const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K) + c);
      float xf[8];
      bf16x8_to_f(xr, xf);
      ag[m] = fmaf(wg[0], xf[0], fmaf(wg[1], xf[1], fmaf(wg[2], xf[2], fmaf(wg[3], xf[3],
              fmaf(wg[4], xf[4], fmaf(wg[5], xf[5], fmaf(wg[6], xf[6], fmaf(wg[7], xf[7], ag[m]))))))));
      au[m] = fmaf(wu[0], xf[0], fmaf(wu[1], xf[1], fmaf(wu[2], xf[2], fmaf(wu[3], xf[3],
              fmaf(wu[4], xf[4], fmaf(wu[5], xf[5], fmaf(wu[6], xf[6], fmaf(wu[7], xf[7], au[m]))))))));
    }
  }

#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if constexpr (MM > 1) {
      if (m >= M) break;
    }
    const float g = warp_sum(ag[m]);
    const float u = warp_sum(au[m]);
    if (lane == 0) {
      const float sg = g / (1.0f + expf(-g));
      out[static_cast<size_t>(m) * N + n] = f2bf(sg * u);
    }
  }
}

// ---- Vectorized PTX FP8 E4M3 block-128 -> BF16 dequantization ----
// Fast path (K % 16 == 0, 16B aligned): 16 FP8 -> 16 floats * block scale -> 2 x uint4 BF16 stores.
__global__ void __launch_bounds__(256)
hy4_fp8_dequant_vec16_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                        int N, int K, bf16* __restrict__ out) {
  const uint32_t cpr = static_cast<uint32_t>(K >> 4);
  const size_t kb_n = static_cast<size_t>((K + 127) / 128);
  const size_t total = static_cast<size_t>(N) * static_cast<size_t>(cpr);
  const uint4* w4 = reinterpret_cast<const uint4*>(W);
  uint4* o4 = reinterpret_cast<uint4*>(out);

  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    size_t n, c;
    if (total <= 0xFFFFFFFFull) {
      const uint32_t iu = static_cast<uint32_t>(i);
      const uint32_t nu = iu / cpr;
      n = static_cast<size_t>(nu);
      c = static_cast<size_t>(iu - nu * cpr);
    } else {
      n = i / static_cast<size_t>(cpr);
      c = i - n * static_cast<size_t>(cpr);
    }
    const uint4 q = ld_stream(w4 + i);
    const float s = __ldg(S + (n >> 7) * kb_n + (c >> 3));

    float f[16];
    e4m3x16(q, f);

    o4[2 * i] = pack_bf16x8_scaled(f, s);
    o4[2 * i + 1] = pack_bf16x8_scaled(f + 8, s);
  }
}

// Scalar fallback when K % 16 != 0 or buffers are not 16B aligned.
__global__ void hy4_fp8_dequant_scalar_k(const uint8_t* __restrict__ W, const float* __restrict__ S,
                                         int N, int K, bf16* __restrict__ out) {
  const size_t kb_n = static_cast<size_t>((K + 127) / 128);
  const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t n = i / static_cast<size_t>(K);
    const size_t k = i - n * static_cast<size_t>(K);
    const float s = __ldg(S + (n >> 7) * kb_n + (k >> 7));
    __nv_fp8_e4m3 t;
    t.__x = W[i];
    out[i] = f2bf(static_cast<float>(t) * s);
  }
}

__device__ __forceinline__ float block_sum(float v, float* smem_red) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  if (lane == 0) smem_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < nwarps) ? smem_red[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) smem_red[0] = s;
  }
  __syncthreads();
  const float out = smem_red[0];
  __syncthreads();
  return out;
}

inline int grid_1d(size_t n, int threads = 256, int max_blocks = 65535) {
  if (n == 0) return 0;
  return static_cast<int>(std::min<size_t>((n + threads - 1) / threads, static_cast<size_t>(max_blocks)));
}

// ---- RMSNorm (supports in-place x == y; vectorized uint2 fast path when D % 4 == 0) ----
__global__ void rmsnorm_bf16_vec4_k(const bf16* x, const bf16* __restrict__ w, bf16* y,
                                    int D, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const uint2* xr = reinterpret_cast<const uint2*>(x + row * D);
  const uint2* wr = reinterpret_cast<const uint2*>(w);
  uint2* yr = reinterpret_cast<uint2*>(y + row * D);
  const int D4 = D >> 2;
  __shared__ float red[32];
  float sq = 0.0f;
  for (int c = threadIdx.x; c < D4; c += blockDim.x) {
    float xf[4];
    bf16x4_to_f(xr[c], xf);
    sq = fmaf(xf[0], xf[0], fmaf(xf[1], xf[1], fmaf(xf[2], xf[2], fmaf(xf[3], xf[3], sq))));
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);
  for (int c = threadIdx.x; c < D4; c += blockDim.x) {
    float xf[4], wf[4];
    bf16x4_to_f(xr[c], xf);
    bf16x4_to_f(__ldg(wr + c), wf);
    yr[c] = make_uint2(pack_bf16x2_u32(xf[0] * inv * wf[0], xf[1] * inv * wf[1]),
                       pack_bf16x2_u32(xf[2] * inv * wf[2], xf[3] * inv * wf[3]));
  }
}

__global__ void rmsnorm_bf16_k(const bf16* x, const bf16* __restrict__ w, bf16* y,
                               int D, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const bf16* xr = x + row * D;
  bf16* yr = y + row * D;
  __shared__ float red[32];
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = bf2f(xr[d]);
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    yr[d] = f2bf(bf2f(xr[d]) * inv * bf2f(w[d]));
  }
}

__global__ void rmsnorm_f32_k(const float* x, const float* __restrict__ w, float* y,
                              int D, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const float* xr = x + row * D;
  float* yr = y + row * D;
  __shared__ float red[32];
  float sq = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = xr[d];
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(D) + eps);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    yr[d] = xr[d] * inv * w[d];
  }
}

// ---- iHC (Identity Hyper-Connections, strictly FP32) ----
__global__ void ihc_expand_k(const bf16* __restrict__ emb, bf16* __restrict__ streams, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H);
    const size_t d = i % static_cast<size_t>(H);
    const bf16 v = emb[i];
    bf16* base = streams + m * 4 * static_cast<size_t>(H) + d;
    base[0] = v;
    base[H] = v;
    base[2 * static_cast<size_t>(H)] = v;
    base[3 * static_cast<size_t>(H)] = v;
  }
}

// Fused FP32 iHC pre-combine: reads streams[m] BF16 ONCE, computes RMS + 8 dot products against hc.fn
// directly in FP32, writes post_f32 and combined out_bf16 (eliminates bf16_to_f32 + cuBLAS FP32 GEMM!).
// PRE = iterations whose loads are issued together before any of their arithmetic. One block serves a row, so a decode
// step (one row) ran 12 + 3 load round trips one after another on a single SM: 17.2 us per call, 84 calls per token
// (1.44 ms of a 13.0 ms step, profiled 2026-12-03). The arithmetic and its order are those of PRE = 1: same bytes.
template <int PRE>
__global__ void __launch_bounds__(256)
ihc_pre_fused_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
                const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                int H, float rms_eps, float hc_eps, float magnitude,
                float* __restrict__ post_f32, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat_dim = 4 * H;
  const int flat4 = flat_dim >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * flat_dim);
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float sq = 0.0f;
  float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c0 = tid; c0 < flat4; c0 += 256 * PRE) {
    uint2 raw[PRE];
    float4 w[PRE][8];
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      const int c = c0 + 256 * j;
      if (c < flat4) {
        raw[j] = __ldg(sr2 + c);
#pragma unroll
        for (int o = 0; o < 8; ++o) w[j][o] = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      if (c0 + 256 * j >= flat4) continue;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
      const float2 a = __bfloat1622float2(b2[0]);
      const float2 b = __bfloat1622float2(b2[1]);
      sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
      for (int o = 0; o < 8; ++o) {
        dot[o] = fmaf(a.x, w[j][o].x, fmaf(a.y, w[j][o].y, fmaf(b.x, w[j][o].z, fmaf(b.y, w[j][o].w, dot[o]))));
      }
    }
  }

  __shared__ float s_red[9][8];
  __shared__ float s_pre[4];
  sq = warp_sum(sq);
  if (lane == 0) s_red[8][warp] = sq;
#pragma unroll
  for (int o = 0; o < 8; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 9) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    s_red[tid][0] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_red[8][0] / static_cast<float>(flat_dim) + rms_eps);
    const float sc0 = scale_f32[0];
    const float sc1 = scale_f32[1];
    const float pre_logit = s_red[tid][0] * inv_rms * sc0 + base_f32[tid];
    const float post_logit = s_red[4 + tid][0] * inv_rms * sc1 + base_f32[4 + tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    post_f32[m * 4 + tid] = magnitude / (1.0f + expf(-post_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * H);
  for (int c0 = tid; c0 < H4; c0 += 256 * PRE) {
    uint2 r[PRE][4];
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      const int c = c0 + 256 * j;
      if (c < H4) {
        r[j][0] = __ldg(sr2 + c);
        r[j][1] = __ldg(sr2 + H4 + c);
        r[j][2] = __ldg(sr2 + 2 * H4 + c);
        r[j][3] = __ldg(sr2 + 3 * H4 + c);
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
      const int c = c0 + 256 * j;
      if (c >= H4) continue;
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r[j][0]);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r[j][1]);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r[j][2]);
      const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r[j][3]);
      const float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
      const float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
      const float2 f20 = __bfloat1622float2(b2[0]), f21 = __bfloat1622float2(b2[1]);
      const float2 f30 = __bfloat1622float2(b3[0]), f31 = __bfloat1622float2(b3[1]);
      __nv_bfloat162 o[2];
      o[0] = __floats2bfloat162_rn(
          fmaf(p3, f30.x, fmaf(p2, f20.x, fmaf(p1, f10.x, p0 * f00.x))),
          fmaf(p3, f30.y, fmaf(p2, f20.y, fmaf(p1, f10.y, p0 * f00.y))));
      o[1] = __floats2bfloat162_rn(
          fmaf(p3, f31.x, fmaf(p2, f21.x, fmaf(p1, f11.x, p0 * f01.x))),
          fmaf(p3, f31.y, fmaf(p2, f21.y, fmaf(p1, f11.y, p0 * f01.y))));
      dst2[c] = *reinterpret_cast<const uint2*>(o);
    }
  }
}

__global__ void __launch_bounds__(256)
ihc_head_fused_k(const bf16* __restrict__ streams, const float* __restrict__ fn_f32,
                 const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                 int H, float rms_eps, float hc_eps, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int flat_dim = 4 * H;
  const int flat4 = flat_dim >> 2;
  const uint2* sr2 = reinterpret_cast<const uint2*>(streams + m * flat_dim);
  const float4* fn4 = reinterpret_cast<const float4*>(fn_f32);

  float sq = 0.0f;
  float dot[4] = {0.f, 0.f, 0.f, 0.f};

  for (int c = tid; c < flat4; c += 256) {
    const uint2 raw = __ldg(sr2 + c);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a = __bfloat1622float2(b2[0]);
    const float2 b = __bfloat1622float2(b2[1]);
    sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, sq))));
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      const float4 w = __ldg(fn4 + static_cast<size_t>(o) * flat4 + c);
      dot[o] = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(b.x, w.z, fmaf(b.y, w.w, dot[o]))));
    }
  }

  __shared__ float s_red[5][8];
  __shared__ float s_pre[4];
  sq = warp_sum(sq);
  if (lane == 0) s_red[4][warp] = sq;
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float v = warp_sum(dot[o]);
    if (lane == 0) s_red[o][warp] = v;
  }
  __syncthreads();

  if (tid < 5) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
    s_red[tid][0] = tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float inv_rms = rsqrtf(s_red[4][0] / static_cast<float>(flat_dim) + rms_eps);
    const float logit = s_red[tid][0] * inv_rms * scale_f32[0] + base_f32[tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  const int H4 = H >> 2;
  uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + m * H);
  for (int c = tid; c < H4; c += 256) {
    const uint2 r0 = __ldg(sr2 + c);
    const uint2 r1 = __ldg(sr2 + H4 + c);
    const uint2 r2 = __ldg(sr2 + 2 * H4 + c);
    const uint2 r3 = __ldg(sr2 + 3 * H4 + c);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
    const float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
    const float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
    const float2 f20 = __bfloat1622float2(b2[0]), f21 = __bfloat1622float2(b2[1]);
    const float2 f30 = __bfloat1622float2(b3[0]), f31 = __bfloat1622float2(b3[1]);
    __nv_bfloat162 o[2];
    o[0] = __floats2bfloat162_rn(
        fmaf(p3, f30.x, fmaf(p2, f20.x, fmaf(p1, f10.x, p0 * f00.x))),
        fmaf(p3, f30.y, fmaf(p2, f20.y, fmaf(p1, f10.y, p0 * f00.y))));
    o[1] = __floats2bfloat162_rn(
        fmaf(p3, f31.x, fmaf(p2, f21.x, fmaf(p1, f11.x, p0 * f01.x))),
        fmaf(p3, f31.y, fmaf(p2, f21.y, fmaf(p1, f11.y, p0 * f01.y))));
    dst2[c] = *reinterpret_cast<const uint2*>(o);
  }
}

// Direct BF16-input x FP32-weight GEMV for LatentMoE router (M <= 8), 1 warp per expert, 4 warps/block (128 blocks for E=512).
template <int MM>
__global__ void __launch_bounds__(128)
hy4_router_gemv_k(const bf16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                  int M, int E, int H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + warp;
  if (e >= E) return;

  const int H4 = H >> 2;
  const float4* wr = reinterpret_cast<const float4*>(w + static_cast<size_t>(e) * H);
  float acc[MM];
#pragma unroll
  for (int m = 0; m < MM; ++m) acc[m] = 0.0f;

  for (int c = lane; c < H4; c += 32) {
    const float4 wf = __ldg(wr + c);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if (m >= M) break;
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * H) + c);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(b2[0]);
      const float2 f1 = __bfloat1622float2(b2[1]);
      acc[m] = fmaf(f0.x, wf.x, fmaf(f0.y, wf.y, fmaf(f1.x, wf.z, fmaf(f1.y, wf.w, acc[m]))));
    }
  }
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if (m >= M) break;
    const float s = warp_sum(acc[m]);
    if (lane == 0) out[static_cast<size_t>(m) * E + e] = s;
  }
}

__global__ void ihc_pre_combine_k(const bf16* __restrict__ streams, const float* __restrict__ mixes_f32,
                                  const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                                  int H, float rms_eps, float hc_eps, float magnitude,
                                  float* __restrict__ post_f32, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int flat_dim = 4 * H;
  const bf16* sr = streams + m * flat_dim;
  __shared__ float red[32];
  __shared__ float s_pre[4];

  float sq = 0.0f;
  for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
    const float v = bf2f(sr[i]);
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv_rms = rsqrtf(total / static_cast<float>(flat_dim) + rms_eps);

  if (threadIdx.x < 4) {
    const int s = threadIdx.x;
    const float sc0 = scale_f32[0];
    const float sc1 = scale_f32[1];
    const float pre_logit = mixes_f32[m * 8 + s] * inv_rms * sc0 + base_f32[s];
    const float post_logit = mixes_f32[m * 8 + 4 + s] * inv_rms * sc1 + base_f32[4 + s];
    s_pre[s] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    post_f32[m * 4 + s] = magnitude / (1.0f + expf(-post_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  bf16* dst = out_bf16 + m * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    float acc = p0 * bf2f(sr[d]);
    acc = fmaf(p1, bf2f(sr[H + d]), acc);
    acc = fmaf(p2, bf2f(sr[2 * H + d]), acc);
    acc = fmaf(p3, bf2f(sr[3 * H + d]), acc);
    dst[d] = f2bf(acc);
  }
}

__global__ void ihc_post_add_vec4_k(bf16* __restrict__ streams, const float* __restrict__ post_f32,
                                    const bf16* __restrict__ sub_out, int M, int H4) {
  const size_t total = static_cast<size_t>(M) * H4;
  const uint2* sub4 = reinterpret_cast<const uint2*>(sub_out);
  uint2* st4 = reinterpret_cast<uint2*>(streams);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H4);
    const size_t c = i - m * static_cast<size_t>(H4);
    float sf[4];
    bf16x4_to_f(__ldg(sub4 + i), sf);
    const float4 p = __ldg(reinterpret_cast<const float4*>(post_f32) + m);
    const float ps[4] = {p.x, p.y, p.z, p.w};
    uint2* base = st4 + m * 4 * static_cast<size_t>(H4) + c;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t off = static_cast<size_t>(s) * H4;
      float bf[4];
      bf16x4_to_f(base[off], bf);
      const float pv = ps[s];
      base[off] = make_uint2(pack_bf16x2_u32(fmaf(pv, sf[0], bf[0]), fmaf(pv, sf[1], bf[1])),
                             pack_bf16x2_u32(fmaf(pv, sf[2], bf[2]), fmaf(pv, sf[3], bf[3])));
    }
  }
}

__global__ void ihc_post_add_k(bf16* __restrict__ streams, const float* __restrict__ post_f32,
                               const bf16* __restrict__ sub_out, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = i / static_cast<size_t>(H);
    const size_t d = i % static_cast<size_t>(H);
    const float sub = bf2f(sub_out[i]);
    const float* p = post_f32 + m * 4;
    bf16* base = streams + m * 4 * static_cast<size_t>(H) + d;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t off = static_cast<size_t>(s) * H;
      base[off] = f2bf(fmaf(p[s], sub, bf2f(base[off])));
    }
  }
}

__global__ void ihc_head_combine_k(const bf16* __restrict__ streams, const float* __restrict__ mixes_f32,
                                   const float* __restrict__ base_f32, const float* __restrict__ scale_f32,
                                   int H, float rms_eps, float hc_eps, bf16* __restrict__ out_bf16) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int flat_dim = 4 * H;
  const bf16* sr = streams + m * flat_dim;
  __shared__ float red[32];
  __shared__ float s_pre[4];

  float sq = 0.0f;
  for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
    const float v = bf2f(sr[i]);
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv_rms = rsqrtf(total / static_cast<float>(flat_dim) + rms_eps);

  if (threadIdx.x < 4) {
    const int s = threadIdx.x;
    const float pre_logit = mixes_f32[m * 4 + s] * inv_rms * scale_f32[0] + base_f32[s];
    s_pre[s] = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  bf16* dst = out_bf16 + m * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    float acc = p0 * bf2f(sr[d]);
    acc = fmaf(p1, bf2f(sr[H + d]), acc);
    acc = fmaf(p2, bf2f(sr[2 * H + d]), acc);
    acc = fmaf(p3, bf2f(sr[3 * H + d]), acc);
    dst[d] = f2bf(acc);
  }
}

// ---- Engram GPU kernels ----
// 1 block per token row, 16 warps (512 threads): warp h normalizes head h (96 dims = 3 per lane).
__global__ void engram_per_head_norm_k(const bf16* __restrict__ gathered, const bf16* __restrict__ w_16x96,
                                       bf16* __restrict__ out_1536) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int h = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const size_t off = (m * 16 + static_cast<size_t>(h)) * 96 + lane;
  const size_t woff = static_cast<size_t>(h) * 96 + lane;

  const float v0 = bf2f(gathered[off]);
  const float v1 = bf2f(gathered[off + 32]);
  const float v2 = bf2f(gathered[off + 64]);
  const float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
  const float inv = rsqrtf(sq / 96.0f + kEngramEps);

  out_1536[off]      = f2bf(v0 * inv * bf2f(w_16x96[woff]));
  out_1536[off + 32] = f2bf(v1 * inv * bf2f(w_16x96[woff + 32]));
  out_1536[off + 64] = f2bf(v2 * inv * bf2f(w_16x96[woff + 64]));
}

__global__ void add_bias_inplace_k(bf16* __restrict__ x, const bf16* __restrict__ bias, size_t total, int N) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    x[i] = f2bf(bf2f(x[i]) + bf2f(bias[i % static_cast<size_t>(N)]));
  }
}

// Grid: (M, 4), 256 threads per block. Computes Engram gate + main signal on the fly with zero temp VRAM.
__global__ void engram_gate_add_k(bf16* __restrict__ streams, const bf16* __restrict__ keys_4,
                                  const bf16* __restrict__ val, const bf16* __restrict__ norm_key,
                                  const bf16* __restrict__ norm_query, const bf16* __restrict__ pre_gamma,
                                  const bf16* __restrict__ hc_scales, const uint8_t* __restrict__ engram_mask_d,
                                  int M, int H) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t c = static_cast<size_t>(blockIdx.y);
  if (engram_mask_d != nullptr && engram_mask_d[m] == 0) return;

  bf16* q_row = streams + (m * 4 + c) * H;
  const bf16* k_row = keys_4 + (c * static_cast<size_t>(M) + m) * H;
  const bf16* v_row = val + m * H;
  const bf16* nk_row = norm_key + c * H;
  const bf16* nq_row = norm_query + c * H;
  const bf16* sc_row = hc_scales + c * H;

  __shared__ float red_k[32];
  __shared__ float red_q[32];
  __shared__ float red_v[32];

  float k_sq = 0.0f, q_sq = 0.0f, v_sq = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float kv = bf2f(k_row[d]);
    const float qv = bf2f(q_row[d]);
    const float vv = bf2f(v_row[d]);
    k_sq = fmaf(kv, kv, k_sq);
    q_sq = fmaf(qv, qv, q_sq);
    v_sq = fmaf(vv, vv, v_sq);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  k_sq = warp_sum(k_sq);
  q_sq = warp_sum(q_sq);
  v_sq = warp_sum(v_sq);
  if (lane == 0) {
    red_k[warp] = k_sq;
    red_q[warp] = q_sq;
    red_v[warp] = v_sq;
  }
  __syncthreads();
  if (warp == 0) {
    float sk = (lane < nwarps) ? red_k[lane] : 0.0f;
    float sq = (lane < nwarps) ? red_q[lane] : 0.0f;
    float sv = (lane < nwarps) ? red_v[lane] : 0.0f;
    sk = warp_sum(sk);
    sq = warp_sum(sq);
    sv = warp_sum(sv);
    if (lane == 0) {
      red_k[0] = rsqrtf(sk / static_cast<float>(H) + kEngramEps);
      red_q[0] = rsqrtf(sq / static_cast<float>(H) + kEngramEps);
      red_v[0] = rsqrtf(sv / static_cast<float>(H) + kEngramEps);
    }
  }
  __syncthreads();
  const float k_inv = red_k[0];
  const float q_inv = red_q[0];
  const float v_inv = red_v[0];
  __syncthreads();

  float dot = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float kn = bf2f(k_row[d]) * k_inv * bf2f(nk_row[d]);
    const float qn = bf2f(q_row[d]) * q_inv * bf2f(nq_row[d]);
    dot = fmaf(kn, qn, dot);
  }
  dot = block_sum(dot, red_k);
  const float scaled = dot * rsqrtf(static_cast<float>(H));
  const float sign = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
  const float signed_sqrt = sign * sqrtf(fmaxf(fabsf(scaled), 1e-6f));
  const float gate = 1.0f / (1.0f + expf(-signed_sqrt));

  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float main_sig = bf2f(pre_gamma[d]) * (bf2f(v_row[d]) * v_inv);
    const float upd = (gate + bf2f(sc_row[d])) * main_sig;
    q_row[d] = f2bf(bf2f(q_row[d]) + upd);
  }
}

// ---- 3D Interleaved M-RoPE ----
__global__ void mrope_coefficients_k(const int32_t* pos_3d, int pos_stride, float theta,
                                     int sec1, int sec2, int half, float2* out) {
  const int p = threadIdx.x;
  if (p >= half) return;
  int axis = 0;
  if ((p % 3) == 1 && p < sec1 * 3) axis = 1;
  else if ((p % 3) == 2 && p < sec2 * 3) axis = 2;
  const double inv_freq = 1.0 / pow(static_cast<double>(theta), (2.0 * static_cast<double>(p)) / (2.0 * static_cast<double>(half)));
  const double angle = static_cast<double>(pos_3d[static_cast<size_t>(blockIdx.x) * pos_stride + axis]) * inv_freq;
  double ds, dc;
  sincos(angle, &ds, &dc);
  out[static_cast<size_t>(blockIdx.x) * half + p] = make_float2(static_cast<float>(dc), static_cast<float>(ds));
}

__global__ void mrope_cached_k(bf16* q, int q_heads, int q_head_stride, int q_rot_off,
                               bf16* k, int k_stride, int k_rot_off, const float2* coefficients, int half) {
  const size_t m = blockIdx.x;
  const int h = blockIdx.y, p = threadIdx.x;
  if (p >= half) return;
  const float2 cs = coefficients[m * half + p];
  bf16* row = h < q_heads ? q + (m * q_heads + h) * q_head_stride + q_rot_off
                         : k + m * k_stride + k_rot_off;
  const float x0 = bf2f(row[2 * p]);
  const float x1 = bf2f(row[2 * p + 1]);
  row[2 * p] = f2bf(x0 * cs.x - x1 * cs.y);
  row[2 * p + 1] = f2bf(x1 * cs.x + x0 * cs.y);
}

// Grid: (M, q_heads + (k ? 1 : 0)), blockDim.x = half (32 for rot_dim=64).
__global__ void mrope_inplace_k(bf16* __restrict__ q, int q_heads, int q_head_stride, int q_rot_off,
                                bf16* __restrict__ k, int k_stride, int k_rot_off,
                                const int32_t* __restrict__ pos_3d, float rope_theta,
                                int sec1, int sec2, int half) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int p = threadIdx.x;
  if (p >= half) return;

  int axis = 0;
  if ((p % 3) == 1 && p < sec1 * 3) {
    axis = 1;
  } else if ((p % 3) == 2 && p < sec2 * 3) {
    axis = 2;
  }

  const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), (2.0 * static_cast<double>(p)) / (2.0 * static_cast<double>(half)));
  const double angle = static_cast<double>(pos_3d[m * 3 + axis]) * inv_freq;
  double ds, dc;
  sincos(angle, &ds, &dc);
  const float c = static_cast<float>(dc);
  const float s = static_cast<float>(ds);

  bf16* row = nullptr;
  if (h < q_heads) {
    row = q + (m * static_cast<size_t>(q_heads) + static_cast<size_t>(h)) * static_cast<size_t>(q_head_stride) + q_rot_off;
  } else if (k != nullptr) {
    row = k + m * static_cast<size_t>(k_stride) + k_rot_off;
  }
  if (row == nullptr) return;

  const float x0 = bf2f(row[2 * p]);
  const float x1 = bf2f(row[2 * p + 1]);
  row[2 * p]     = f2bf(x0 * c - x1 * s);
  row[2 * p + 1] = f2bf(x1 * c + x0 * s);
}

__global__ void mask_logits_k(float* logits, int vocab, const float* penalties, const int32_t* ids, int n) {
  const float penalty = penalties[blockIdx.y];
  if (penalty == 0.f) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float* value = logits + (size_t)blockIdx.y * vocab + ids[i];
    *value = isinf(penalty) ? -INFINITY : *value - penalty;
  }
}

// ---- Elementwise & conversion helpers ----
__global__ void sigmoid_gate_mul_vec4_k(uint2* __restrict__ attn_out, const uint2* __restrict__ gate, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float af[4], gf[4];
    bf16x4_to_f(attn_out[i], af);
    bf16x4_to_f(__ldg(gate + i), gf);
    const float g0 = 1.0f / (1.0f + expf(-gf[0]));
    const float g1 = 1.0f / (1.0f + expf(-gf[1]));
    const float g2 = 1.0f / (1.0f + expf(-gf[2]));
    const float g3 = 1.0f / (1.0f + expf(-gf[3]));
    attn_out[i] = make_uint2(pack_bf16x2_u32(af[0] * g0, af[1] * g1),
                             pack_bf16x2_u32(af[2] * g2, af[3] * g3));
  }
}

__global__ void sigmoid_gate_mul_k(bf16* __restrict__ attn_out, const bf16* __restrict__ gate, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float g = 1.0f / (1.0f + expf(-bf2f(gate[i])));
    attn_out[i] = f2bf(bf2f(attn_out[i]) * g);
  }
}

__global__ void silu_mul_k(const bf16* gate, const bf16* up, bf16* out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float g = bf2f(gate[i]);
    const float sg = g / (1.0f + expf(-g));
    out[i] = f2bf(sg * bf2f(up[i]));
  }
}

__global__ void add_bf16_vec4_k(const uint2* a, const uint2* b, uint2* out, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float af[4], bf[4];
    bf16x4_to_f(a[i], af);
    bf16x4_to_f(b[i], bf);
    out[i] = make_uint2(pack_bf16x2_u32(af[0] + bf[0], af[1] + bf[1]),
                        pack_bf16x2_u32(af[2] + bf[2], af[3] + bf[3]));
  }
}

__global__ void add_bf16_k(const bf16* a, const bf16* b, bf16* out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
  }
}

__global__ void f32_to_bf16_vec4_k(const float4* __restrict__ in, uint2* __restrict__ out, size_t n4) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float4 v = in[i];
    out[i] = make_uint2(pack_bf16x2_u32(v.x, v.y), pack_bf16x2_u32(v.z, v.w));
  }
}

__global__ void f32_to_bf16_k(const float* __restrict__ in, bf16* __restrict__ out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    out[i] = f2bf(in[i]);
  }
}

__global__ void bf16_to_f32_k(const bf16* __restrict__ in, float* __restrict__ out, size_t n) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    out[i] = bf2f(in[i]);
  }
}

__global__ void embed_lookup_k(const bf16* __restrict__ table, const int32_t* __restrict__ ids,
                               bf16* __restrict__ out, int H) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int32_t id = ids[m];
  const bf16* src = table + static_cast<size_t>(id) * H;
  bf16* dst = out + m * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    dst[d] = src[d];
  }
}

// ---- LatentMoE Router (global sigmoid + bias, optional cache-aware prior, top-K, norm + scaling) ----
__global__ void router_topk_k(const float* __restrict__ logits_f32, const float* __restrict__ bias_f32,
                              int E, int K, float scaling, int32_t* __restrict__ topk_ids_d,
                              float* __restrict__ topk_w_d,
                              const uint8_t* __restrict__ resident_mask_d, float cache_prior) {
  extern __shared__ float sm[];
  float* s = sm;
  float* c = sm + E;
  __shared__ float wv[32];
  __shared__ int wi[32];
  __shared__ int sel[64];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  const bool use_prior = (resident_mask_d != nullptr && cache_prior > 0.0f);

  __shared__ float s_bonus;
  const size_t m = static_cast<size_t>(blockIdx.x);
  const float* lr = logits_f32 + m * static_cast<size_t>(E);
  float rmx = -INFINITY, rmn = INFINITY;
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    const float v = 1.0f / (1.0f + expf(-lr[e]));
    const float cv = bias_f32 ? (v + bias_f32[e]) : v;
    s[e] = v;
    c[e] = cv;
    rmx = fmaxf(rmx, cv);
    rmn = fminf(rmn, cv);
  }
  if (use_prior) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, o));
      rmn = fminf(rmn, __shfl_xor_sync(0xffffffffu, rmn, o));
    }
    if (lane == 0) {
      wv[warp] = rmx;
      wi[warp] = __float_as_int(rmn);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float mx = wv[0], mn = __int_as_float(wi[0]);
      for (int q = 1; q < nwarps; ++q) {
        mx = fmaxf(mx, wv[q]);
        mn = fminf(mn, __int_as_float(wi[q]));
      }
      s_bonus = cache_prior * fmaxf(0.0f, mx - mn);
    }
  }
  __syncthreads();

  for (int j = 0; j < K; ++j) {
    // Top-2 selections are always unbiased; bias remaining slots toward VRAM-resident experts by lambda * (max(c) - min(c)).
    if (use_prior && j == 2) {
      const float bonus = s_bonus;
      for (int e = threadIdx.x; e < E; e += blockDim.x) {
        if (__ldg(resident_mask_d + e) != 0 && c[e] > -INFINITY) {
          c[e] += bonus;
        }
      }
      __syncthreads();
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
      const float v = c[e];
      if (v > bv || (v == bv && e < bi)) {
        bv = v;
        bi = e;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      wv[warp] = bv;
      wi[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float best_v = wv[0];
      int best_i = wi[0];
      for (int q = 1; q < nwarps; ++q) {
        if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) {
          best_v = wv[q];
          best_i = wi[q];
        }
      }
      sel[j] = best_i;
      c[best_i] = -INFINITY;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int j = 0; j < K; ++j) sum += s[sel[j]];
    const float inv = 1.0f / (sum + 1e-20f);
    for (int j = 0; j < K; ++j) {
      topk_ids_d[m * static_cast<size_t>(K) + j] = sel[j];
      topk_w_d[m * static_cast<size_t>(K) + j] = s[sel[j]] * inv * scaling;
    }
  }
}

// ---- MLA layout & split helpers ----
// Grid: (M, n_heads), blockDim.x = 256.
__global__ void split_q_b_k(const bf16* __restrict__ q_b, int M, int n_heads,
                            bf16* __restrict__ q_nope_hm, bf16* __restrict__ q_pe_mh) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t h = static_cast<size_t>(blockIdx.y);
  const int d = threadIdx.x;
  const bf16 v = q_b[(m * static_cast<size_t>(n_heads) + h) * 256 + d];
  if (d < 192) {
    q_nope_hm[(h * static_cast<size_t>(M) + m) * 192 + d] = v;
  } else {
    q_pe_mh[(m * static_cast<size_t>(n_heads) + h) * 64 + (d - 192)] = v;
  }
}

// Grid: (M, H), blockDim.x = 256.
__global__ void transpose_hm_to_mh_k(const bf16* __restrict__ in_hm, bf16* __restrict__ out_mh, int H, int M, int D) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t h = static_cast<size_t>(blockIdx.y);
  const bf16* src = in_hm + (h * static_cast<size_t>(M) + m) * static_cast<size_t>(D);
  bf16* dst = out_mh + (m * static_cast<size_t>(H) + h) * static_cast<size_t>(D);
  for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

__global__ void transpose_mh_to_hm_k(const bf16* __restrict__ in_mh, bf16* __restrict__ out_hm, int M, int H, int D) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const size_t h = static_cast<size_t>(blockIdx.y);
  const bf16* src = in_mh + (m * static_cast<size_t>(H) + h) * static_cast<size_t>(D);
  bf16* dst = out_hm + (h * static_cast<size_t>(M) + m) * static_cast<size_t>(D);
  for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Grid: M blocks, 256 threads per block (2 elements per thread over 512 dims + 64 threads copy k_pe).
__global__ void split_kv_a_norm_k(const bf16* __restrict__ kv_a, const bf16* __restrict__ kv_a_norm_w,
                                  bf16* __restrict__ kv_c, bf16* __restrict__ k_pe, float rms_eps) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const bf16* src = kv_a + m * 576;
  __shared__ float red[32];

  const float v0 = bf2f(src[tid]);
  const float v1 = bf2f(src[tid + 256]);
  const float total = block_sum(v0 * v0 + v1 * v1, red);
  const float inv = rsqrtf(total / 512.0f + rms_eps);

  bf16* dst_c = kv_c + m * 512;
  dst_c[tid]       = f2bf(v0 * inv * bf2f(kv_a_norm_w[tid]));
  dst_c[tid + 256] = f2bf(v1 * inv * bf2f(kv_a_norm_w[tid + 256]));

  if (tid < 64) {
    k_pe[m * 64 + tid] = src[512 + tid];
  }
}

// ---- DFly2 helpers ----
__global__ void rmsnorm_concat2_batch_k(const bf16* __restrict__ a, int a_stride, const bf16* __restrict__ wa,
                                        const bf16* __restrict__ b, int b_stride, const bf16* __restrict__ wb,
                                        bf16* __restrict__ cat_2h, int H, float rms_eps) {
  const bool second = (blockIdx.x == 1);
  const size_t m = static_cast<size_t>(blockIdx.y);
  const bf16* x = second ? (b + m * b_stride) : (a + m * a_stride);
  const bf16* w = second ? wb : wa;
  bf16* y = cat_2h + m * (2 * static_cast<size_t>(H)) + (second ? H : 0);
  __shared__ float red[32];

  float sq = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float v = bf2f(x[d]);
    sq = fmaf(v, v, sq);
  }
  const float total = block_sum(sq, red);
  const float inv = rsqrtf(total / static_cast<float>(H) + rms_eps);
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    y[d] = f2bf(bf2f(x[d]) * inv * bf2f(w[d]));
  }
}

__global__ void gated_residual_add_strided_k(bf16* __restrict__ dst, int dst_stride, const bf16* __restrict__ gate,
                                             const bf16* __restrict__ fused, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    bf16* dst_p = dst + m * static_cast<size_t>(dst_stride) + d;
    *dst_p = f2bf(fmaf(bf2f(gate[d]), bf2f(fused[idx]), bf2f(*dst_p)));
  }
}

__global__ void add_bf16_strided_k(const bf16* __restrict__ a, int a_stride,
                                   const bf16* __restrict__ b, int b_stride,
                                   bf16* __restrict__ out, int out_stride, int M, int H) {
  const size_t total = static_cast<size_t>(M) * H;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t m = idx / static_cast<size_t>(H);
    const size_t d = idx - m * static_cast<size_t>(H);
    out[m * static_cast<size_t>(out_stride) + d] =
        f2bf(bf2f(a[m * static_cast<size_t>(a_stride) + d]) + bf2f(b[m * static_cast<size_t>(b_stride) + d]));
  }
}

__global__ void argmax_f32_k(const float* __restrict__ logits, int V, int32_t* __restrict__ out_idx) {
  __shared__ float wv[32];
  __shared__ int32_t wi[32];

  float bv = -INFINITY;
  int32_t bi = 0;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = logits[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  if (lane == 0) {
    wv[warp] = bv;
    wi[warp] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float best_v = wv[0];
    int32_t best_i = wi[0];
    for (int q = 1; q < nwarps; ++q) {
      if (wv[q] > best_v || (wv[q] == best_v && wi[q] < best_i)) {
        best_v = wv[q];
        best_i = wi[q];
      }
    }
    out_idx[0] = best_i;
  }
}

__global__ void dfly_confidence_k(const bf16* __restrict__ h, const bf16* __restrict__ w,
                                  const bf16* __restrict__ b, float* __restrict__ out_logit, int H) {
  const size_t m = static_cast<size_t>(blockIdx.x);
  const bf16* hr = h + m * static_cast<size_t>(H);
  __shared__ float red[32];
  float dot = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    dot = fmaf(bf2f(hr[i]), bf2f(w[i]), dot);
  }
  const float total = block_sum(dot, red);
  if (threadIdx.x == 0) {
    const float bias = b ? bf2f(b[0]) : 0.0f;
    // Output raw logit (not sigmoid) so hived.cpp mtp_conf and mtp_gate.h 8-bucket logit calibration work natively.
    out_logit[m] = total + bias;
  }
}

}  // namespace

// =================================================================================================
// Public launch wrappers
// =================================================================================================

void hy4_fp8_dequant(const hive::glm::Fp8BMat& W, bf16* out, cudaStream_t st) {
  if (W.N <= 0 || W.K <= 0) return;
  if ((W.K % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(W.w) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
    const size_t total_chunks = static_cast<size_t>(W.N) * static_cast<size_t>(W.K >> 4);
    const int blocks = static_cast<int>(std::min<size_t>((total_chunks + 255) / 256, 65535 * 4));
    hy4_fp8_dequant_vec16_k<<<blocks, 256, 0, st>>>(W.w, W.s, W.N, W.K, out);
  } else {
    const size_t total = static_cast<size_t>(W.N) * static_cast<size_t>(W.K);
    const int blocks = static_cast<int>(std::min<size_t>((total + 255) / 256, 65535 * 4));
    hy4_fp8_dequant_scalar_k<<<blocks, 256, 0, st>>>(W.w, W.s, W.N, W.K, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

namespace {

template <bool ACC, bool F32_OUT, bool HAS_BIAS>
inline void launch_bf16_gemv(const bf16* W, int N, int K, const bf16* x, int M, void* y_out,
                             const bf16* bias, cudaStream_t st) {
  const int blocks = (N + 3) / 4;
  if (M == 1) {
    hy4_bf16_gemv_k<1, ACC, F32_OUT, HAS_BIAS><<<blocks, 128, 0, st>>>(W, N, K, x, K, M, y_out, N, bias);
  } else if (M == 2) {
    hy4_bf16_gemv_k<2, ACC, F32_OUT, HAS_BIAS><<<blocks, 128, 0, st>>>(W, N, K, x, K, M, y_out, N, bias);
  } else if (M <= 4) {
    hy4_bf16_gemv_k<4, ACC, F32_OUT, HAS_BIAS><<<blocks, 128, 0, st>>>(W, N, K, x, K, M, y_out, N, bias);
  } else if (M <= 6) {
    hy4_bf16_gemv_k<6, ACC, F32_OUT, HAS_BIAS><<<blocks, 128, 0, st>>>(W, N, K, x, K, M, y_out, N, bias);
  } else {
    hy4_bf16_gemv_k<8, ACC, F32_OUT, HAS_BIAS><<<blocks, 128, 0, st>>>(W, N, K, x, K, M, y_out, N, bias);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void hy4_bf16_gemv(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st,
                   const bf16* bias) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    if (bias != nullptr) {
      launch_bf16_gemv<false, false, true>(W, N, K, x, M, y, bias, st);
    } else {
      launch_bf16_gemv<false, false, false>(W, N, K, x, M, y, nullptr, st);
    }
    return;
  }
  blas.gemm_bf16(x, W, y, M, N, K);
  if (bias != nullptr) hy4_add_bias_inplace(y, bias, M, N, st);
}

void hy4_bf16_gemv_acc(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    launch_bf16_gemv<true, false, false>(W, N, K, x, M, y, nullptr, st);
    return;
  }
  blas.gemm_bf16_acc(x, W, y, M, N, K);
}

void hy4_bf16_gemv_f32out(const bf16* x, const bf16* W, float* y, int M, int N, int K, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    launch_bf16_gemv<false, true, false>(W, N, K, x, M, y, nullptr, st);
    return;
  }
  blas.gemm_bf16_f32out(x, W, y, M, N, K);
}

void hy4_bf16_gu_silu_gemv(const bf16* x, const bf16* W_gate, const bf16* W_up, bf16* out,
                           bf16* tmp_gate, bf16* tmp_up, int M, int N, int K, Blas& blas, cudaStream_t st) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  if (M <= 8 && (K % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(W_up) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const int blocks = (N + 3) / 4;
    if (M == 1) {
      hy4_bf16_gu_silu_gemv_k<1><<<blocks, 128, 0, st>>>(W_gate, W_up, N, K, x, M, out);
    } else if (M == 2) {
      hy4_bf16_gu_silu_gemv_k<2><<<blocks, 128, 0, st>>>(W_gate, W_up, N, K, x, M, out);
    } else if (M <= 4) {
      hy4_bf16_gu_silu_gemv_k<4><<<blocks, 128, 0, st>>>(W_gate, W_up, N, K, x, M, out);
    } else if (M <= 6) {
      hy4_bf16_gu_silu_gemv_k<6><<<blocks, 128, 0, st>>>(W_gate, W_up, N, K, x, M, out);
    } else {
      hy4_bf16_gu_silu_gemv_k<8><<<blocks, 128, 0, st>>>(W_gate, W_up, N, K, x, M, out);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  blas.gemm_bf16(x, W_gate, tmp_gate, M, N, K);
  blas.gemm_bf16(x, W_up, tmp_up, M, N, K);
  hy4_silu_mul(tmp_gate, tmp_up, out, M, N, st);
}

void hy4_linear(const Hy4Linear& W, const bf16* x, int M, bf16* y, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if (!W.is_fp8) {
    hy4_bf16_gemv(x, W.bf16_w(), y, M, W.N, W.K, blas, st);
    return;
  }
  if (M <= 24 && (W.K % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(W.w_buf.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
    const auto fm = W.fp8_mat();
    const int blocks = (W.N + 7) / 8;
    for (int m0 = 0; m0 < M; m0 += 8) {
      const int mb = std::min(8, M - m0);
      const bf16* xs = x + static_cast<size_t>(m0) * fm.K;
      bf16* ys = y + static_cast<size_t>(m0) * fm.N;
      if (mb == 1) {
        hy4_fp8_gemv_k<1><<<blocks, 256, 0, st>>>(fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
      } else if (mb == 2) {
        hy4_fp8_gemv_k<2><<<blocks, 256, 0, st>>>(fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
      } else if (mb <= 4) {
        hy4_fp8_gemv_k<4><<<blocks, 256, 0, st>>>(fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
      } else if (mb <= 6) {
        hy4_fp8_gemv_k<6><<<blocks, 256, 0, st>>>(fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
      } else {
        hy4_fp8_gemv_k<8><<<blocks, 256, 0, st>>>(fm.w, fm.s, fm.N, fm.K, xs, fm.K, mb, ys, fm.N);
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t need = static_cast<size_t>(W.N) * static_cast<size_t>(W.K) * sizeof(bf16);
  if (dequant_tmp.n < need) dequant_tmp.alloc(need);
  hy4_fp8_dequant(W.fp8_mat(), dequant_tmp.as<bf16>(), st);
  blas.gemm_bf16(x, dequant_tmp.as<bf16>(), y, M, W.N, W.K);
}

void hy4_rmsnorm(const bf16* x, const bf16* w, bf16* y, int M, int D, float eps, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  if ((D % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(x) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(w) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(y) & 7u) == 0) {
    const int threads = (D <= 512) ? 128 : 256;
    rmsnorm_bf16_vec4_k<<<M, threads, 0, st>>>(x, w, y, D, eps);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int threads = (D <= 1024) ? 128 : 256;
  rmsnorm_bf16_k<<<M, threads, 0, st>>>(x, w, y, D, eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_f32w(const float* x, const float* w, float* y, int M, int D, float eps, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  const int threads = (D <= 1024) ? 128 : 256;
  rmsnorm_f32_k<<<M, threads, 0, st>>>(x, w, y, D, eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_expand(const bf16* emb, bf16* streams, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  const size_t total = static_cast<size_t>(M) * H;
  ihc_expand_k<<<grid_1d(total), 256, 0, st>>>(emb, streams, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_pre_fused(const bf16* streams, const Hy4HcWeights& hc, int M, int H, float rms_eps, float hc_eps, float magnitude,
                       float* post_f32, bf16* out_bf16, bool pipelined, cudaStream_t st) {
  if (pipelined) ihc_pre_fused_k<4><<<M, 256, 0, st>>>(streams, hc.fn.as<float>(), hc.base.as<float>(), hc.scale.as<float>(),
                                                      H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
  else ihc_pre_fused_k<1><<<M, 256, 0, st>>>(streams, hc.fn.as<float>(), hc.base.as<float>(), hc.scale.as<float>(),
                                            H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_pre(const bf16* streams, const Hy4HcWeights& hc, int M, int H, float rms_eps, float hc_eps, float magnitude,
                 float* flat_f32, float* mixes_f32, float* post_f32, bf16* out_bf16, Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(hc.fn.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0) {
    // HIVE_HY4_IHC_PIPE=0: one load round trip per iteration (the previous kernel shape). Same output bytes either way.
    static const bool pipe = !(getenv("HIVE_HY4_IHC_PIPE") && strcmp(getenv("HIVE_HY4_IHC_PIPE"), "0") == 0);
    hy4_ihc_pre_fused(streams, hc, M, H, rms_eps, hc_eps, magnitude, post_f32, out_bf16, pipe, st);
    return;
  }
  const size_t flat_n = static_cast<size_t>(M) * 4 * H;
  bf16_to_f32_k<<<grid_1d(flat_n), 256, 0, st>>>(streams, flat_f32, flat_n);
  CUDA_CHECK(cudaGetLastError());
  blas.gemm_f32(flat_f32, hc.fn.as<float>(), mixes_f32, M, 8, 4 * H);
  ihc_pre_combine_k<<<M, 256, 0, st>>>(streams, mixes_f32, hc.base.as<float>(), hc.scale.as<float>(),
                                       H, rms_eps, hc_eps, magnitude, post_f32, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_post_add(bf16* streams, const float* post_f32, const bf16* sub_out, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(post_f32) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(sub_out) & 7u) == 0) {
    const int H4 = H >> 2;
    const size_t total = static_cast<size_t>(M) * H4;
    ihc_post_add_vec4_k<<<grid_1d(total), 256, 0, st>>>(streams, post_f32, sub_out, M, H4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t total = static_cast<size_t>(M) * H;
  ihc_post_add_k<<<grid_1d(total), 256, 0, st>>>(streams, post_f32, sub_out, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_ihc_head(const bf16* streams, const Hy4HcHeadWeights& head, int M, int H, float rms_eps, float hc_eps,
                  float* flat_f32, float* mixes_f32, bf16* out_bf16, Blas& blas, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  if ((H % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(streams) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(head.fn.p) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0) {
    ihc_head_fused_k<<<M, 256, 0, st>>>(streams, head.fn.as<float>(), head.base.as<float>(), head.scale.as<float>(),
                                        H, rms_eps, hc_eps, out_bf16);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t flat_n = static_cast<size_t>(M) * 4 * H;
  bf16_to_f32_k<<<grid_1d(flat_n), 256, 0, st>>>(streams, flat_f32, flat_n);
  CUDA_CHECK(cudaGetLastError());
  blas.gemm_f32(flat_f32, head.fn.as<float>(), mixes_f32, M, 4, 4 * H);
  ihc_head_combine_k<<<M, 256, 0, st>>>(streams, mixes_f32, head.base.as<float>(), head.scale.as<float>(),
                                        H, rms_eps, hc_eps, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_router_gemv(const bf16* x_bf16, const float* router_w_f32, float* logits_f32, int M, int E, int H, cudaStream_t st) {
  if (M <= 0 || E <= 0 || H <= 0) return;
  HIVE_CHECK(M <= 32 && (H % 4 == 0), "hy4_router_gemv: invalid M or H");
  const int blocks = (E + 3) / 4;
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mb = std::min(8, M - m0);
    const bf16* xs = x_bf16 + static_cast<size_t>(m0) * H;
    float* ls = logits_f32 + static_cast<size_t>(m0) * E;
    if (mb == 1) {
      hy4_router_gemv_k<1><<<blocks, 128, 0, st>>>(xs, router_w_f32, ls, mb, E, H);
    } else if (mb == 2) {
      hy4_router_gemv_k<2><<<blocks, 128, 0, st>>>(xs, router_w_f32, ls, mb, E, H);
    } else if (mb <= 4) {
      hy4_router_gemv_k<4><<<blocks, 128, 0, st>>>(xs, router_w_f32, ls, mb, E, H);
    } else {
      hy4_router_gemv_k<8><<<blocks, 128, 0, st>>>(xs, router_w_f32, ls, mb, E, H);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void hy4_engram_per_head_norm(const bf16* gathered, const bf16* w_16x96, bf16* out_1536, int M, cudaStream_t st) {
  if (M <= 0) return;
  engram_per_head_norm_k<<<M, 512, 0, st>>>(gathered, w_16x96, out_1536);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_add_bias_inplace(bf16* x, const bf16* bias, int M, int N, cudaStream_t st) {
  if (M <= 0 || N <= 0) return;
  const size_t total = static_cast<size_t>(M) * N;
  add_bias_inplace_k<<<grid_1d(total), 256, 0, st>>>(x, bias, total, N);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_engram_gate_add(bf16* streams, const bf16* keys_4, const bf16* val, const Hy4EngramLayerWeights& ew,
                         const uint8_t* engram_mask_d, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  engram_gate_add_k<<<dim3(M, 4), 256, 0, st>>>(
      streams, keys_4, val, ew.norm_key.as<bf16>(), ew.norm_query.as<bf16>(),
      ew.pre_gamma.as<bf16>(), ew.hc_scales.as<bf16>(), engram_mask_d, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mrope_coefficients(const int32_t* pos_3d, int M, int pos_stride, float rope_theta,
                            int sec0, int sec1, int sec2, float2* out, cudaStream_t st) {
  const int half = sec0 + sec1 + sec2;
  if (M <= 0) return;
  HIVE_CHECK(half > 0 && half <= 256 && pos_stride >= 3, "hy4_mrope_coefficients: invalid shape");
  mrope_coefficients_k<<<M, ((half + 31) / 32) * 32, 0, st>>>(pos_3d, pos_stride, rope_theta, sec1, sec2, half, out);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mrope_inplace(bf16* q, int q_heads, int q_head_stride, int q_rot_off,
                       bf16* k, int k_stride, int k_rot_off,
                       const int32_t* pos_3d, int M, float rope_theta,
                       int sec0, int sec1, int sec2, cudaStream_t st, const float2* coefficients) {
  const int half = sec0 + sec1 + sec2;
  const int eff_qh = (q != nullptr) ? q_heads : 0;
  const int total_h = eff_qh + ((k != nullptr) ? 1 : 0);
  if (M <= 0 || half <= 0 || total_h <= 0) return;
  HIVE_CHECK(half <= 256, "hy4_mrope_inplace: rotary half-dim exceeds block limit");
  const int threads = ((half + 31) / 32) * 32;
  if (coefficients) {
    mrope_cached_k<<<dim3(M, total_h), threads, 0, st>>>(
        q, eff_qh, q_head_stride, q_rot_off, k, k_stride, k_rot_off, coefficients, half);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  mrope_inplace_k<<<dim3(M, total_h), threads, 0, st>>>(
      q, eff_qh, q_head_stride, q_rot_off, k, k_stride, k_rot_off,
      pos_3d, rope_theta, sec1, sec2, half);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_mask_logits(float* logits, int rows, int vocab, const float* penalties,
                      const int32_t* ids, int n_ids, cudaStream_t st) {
  if (rows <= 0 || n_ids <= 0) return;
  mask_logits_k<<<dim3((n_ids + 255) / 256, rows), 256, 0, st>>>(logits, vocab, penalties, ids, n_ids);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_sigmoid_gate_mul(bf16* attn_out, const bf16* gate, int M, int D, cudaStream_t st) {
  if (M <= 0 || D <= 0) return;
  const size_t total = static_cast<size_t>(M) * D;
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(attn_out) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(gate) & 7u) == 0) {
    const size_t n4 = total >> 2;
    sigmoid_gate_mul_vec4_k<<<grid_1d(n4), 256, 0, st>>>(reinterpret_cast<uint2*>(attn_out),
                                                         reinterpret_cast<const uint2*>(gate), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  sigmoid_gate_mul_k<<<grid_1d(total), 256, 0, st>>>(attn_out, gate, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_silu_mul(const bf16* gate, const bf16* up, bf16* out, int M, int I, cudaStream_t st) {
  if (M <= 0 || I <= 0) return;
  const size_t total = static_cast<size_t>(M) * I;
  silu_mul_k<<<grid_1d(total), 256, 0, st>>>(gate, up, out, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_add_bf16(const bf16* a, const bf16* b, bf16* out, int n, cudaStream_t st) {
  if (n <= 0) return;
  const size_t total = static_cast<size_t>(n);
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(a) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(b) & 7u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
    const size_t n4 = total >> 2;
    add_bf16_vec4_k<<<grid_1d(n4), 256, 0, st>>>(reinterpret_cast<const uint2*>(a),
                                                 reinterpret_cast<const uint2*>(b),
                                                 reinterpret_cast<uint2*>(out), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  add_bf16_k<<<grid_1d(total), 256, 0, st>>>(a, b, out, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t st) {
  if (n <= 0) return;
  const size_t total = static_cast<size_t>(n);
  if ((total % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(in) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
    const size_t n4 = total >> 2;
    f32_to_bf16_vec4_k<<<grid_1d(n4), 256, 0, st>>>(reinterpret_cast<const float4*>(in),
                                                    reinterpret_cast<uint2*>(out), n4);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  f32_to_bf16_k<<<grid_1d(total), 256, 0, st>>>(in, out, total);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_bf16_to_f32(const bf16* in, float* out, int n, cudaStream_t st) {
  if (n <= 0) return;
  bf16_to_f32_k<<<grid_1d(static_cast<size_t>(n)), 256, 0, st>>>(in, out, static_cast<size_t>(n));
  CUDA_CHECK(cudaGetLastError());
}

void hy4_embed_lookup(const bf16* table, const int32_t* ids, bf16* out, int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  embed_lookup_k<<<M, 256, 0, st>>>(table, ids, out, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_router_topk(const float* logits_f32, const float* bias_f32, int M, int E, int K, float scaling,
                     int32_t* topk_ids_d, float* topk_w_d, cudaStream_t st,
                     const uint8_t* resident_mask_d, float cache_prior) {
  if (M <= 0 || E <= 0 || K <= 0) return;
  HIVE_CHECK(K <= 64 && K <= E, "hy4_router_topk: invalid K");
  const size_t smem = static_cast<size_t>(2 * E) * sizeof(float);
  router_topk_k<<<M, 256, smem, st>>>(logits_f32, bias_f32, E, K, scaling, topk_ids_d, topk_w_d,
                                      resident_mask_d, cache_prior);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_split_q_b(const bf16* q_b, int M, int n_heads, bf16* q_nope_hm, bf16* q_pe_mh, cudaStream_t st) {
  if (M <= 0 || n_heads <= 0) return;
  split_q_b_k<<<dim3(M, n_heads), 256, 0, st>>>(q_b, M, n_heads, q_nope_hm, q_pe_mh);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_transpose_hm_to_mh(const bf16* in_hm, bf16* out_mh, int H, int M, int D, cudaStream_t st) {
  if (H <= 0 || M <= 0 || D <= 0) return;
  transpose_hm_to_mh_k<<<dim3(M, H), 256, 0, st>>>(in_hm, out_mh, H, M, D);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_transpose_mh_to_hm(const bf16* in_mh, bf16* out_hm, int M, int H, int D, cudaStream_t st) {
  if (M <= 0 || H <= 0 || D <= 0) return;
  transpose_mh_to_hm_k<<<dim3(M, H), 256, 0, st>>>(in_mh, out_hm, M, H, D);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_split_kv_a_norm(const bf16* kv_a, const bf16* kv_a_norm_w, bf16* kv_c, bf16* k_pe,
                         int M, float rms_eps, cudaStream_t st) {
  if (M <= 0) return;
  split_kv_a_norm_k<<<M, 256, 0, st>>>(kv_a, kv_a_norm_w, kv_c, k_pe, rms_eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_concat2_batch(const bf16* a, int a_stride, const bf16* wa,
                               const bf16* b, int b_stride, const bf16* wb,
                               bf16* cat_2h, int M, int H, float rms_eps, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  rmsnorm_concat2_batch_k<<<dim3(2, M), 256, 0, st>>>(a, a_stride, wa, b, b_stride, wb, cat_2h, H, rms_eps);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_rmsnorm_concat2(const bf16* a, const bf16* wa, const bf16* b, const bf16* wb,
                         bf16* cat_2h, int H, float rms_eps, cudaStream_t st) {
  hy4_rmsnorm_concat2_batch(a, H, wa, b, H, wb, cat_2h, 1, H, rms_eps, st);
}

void hy4_gated_residual_add_strided(bf16* dst, int dst_stride, const bf16* gate, const bf16* fused,
                                    int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  const size_t total = static_cast<size_t>(M) * H;
  gated_residual_add_strided_k<<<grid_1d(total), 256, 0, st>>>(dst, dst_stride, gate, fused, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_gated_residual_add(bf16* dst, const bf16* gate, const bf16* fused, int H, cudaStream_t st) {
  hy4_gated_residual_add_strided(dst, H, gate, fused, 1, H, st);
}

void hy4_add_bf16_strided(const bf16* a, int a_stride, const bf16* b, int b_stride, bf16* out, int out_stride,
                          int M, int H, cudaStream_t st) {
  if (M <= 0 || H <= 0) return;
  const size_t total = static_cast<size_t>(M) * H;
  add_bf16_strided_k<<<grid_1d(total), 256, 0, st>>>(a, a_stride, b, b_stride, out, out_stride, M, H);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_argmax_f32(const float* logits, int V, int32_t* out_idx, cudaStream_t st) {
  if (V <= 0) return;
  argmax_f32_k<<<1, 512, 0, st>>>(logits, V, out_idx);
  CUDA_CHECK(cudaGetLastError());
}

void hy4_dfly_confidence(const bf16* h, const bf16* w, const bf16* b, float* out_logit, int H, cudaStream_t st, int M) {
  if (M <= 0 || H <= 0) return;
  dfly_confidence_k<<<M, 256, 0, st>>>(h, w, b, out_logit, H);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
