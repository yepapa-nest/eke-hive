// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/glm/mxfp8.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>

namespace hive::glm {
namespace {
__device__ __forceinline__ bf16 weight(uint8_t q, uint8_t s) {
  __nv_fp8_e4m3 v; v.__x = q;
  return f2bf(s == 255 ? nanf("") : scalbnf(float(v), int(s) - 127));
}

// Expand two E4M3 values at once. Normal scales need only a power-of-two multiply; retain the scalar
// scalbnf path for underflow, overflow and NaNs so expansion agrees with the checkpoint's BF16 view.
__device__ __forceinline__ float2 weight2(uint32_t q, uint8_t s) {
  if (s >= 10 && s <= 246) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(q), __NV_E4M3);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const float scale = __uint_as_float(uint32_t(s) << 23);
    return make_float2(v.x * scale, v.y * scale);
  }
  return make_float2(bf2f(weight(uint8_t(q), s)), bf2f(weight(uint8_t(q >> 8), s)));
}

// One warp per output row, eight rows per block. Each lane streams 16 weight bytes and reuses them
// across a compile-time activation batch. No activation packing, workspace or intermediate output.
// Arbitrary activation strides use scalar reads; aligned production rows use two cached uint4 loads.
template <int MM, bool F32, bool ALIGNED>
__global__ void __launch_bounds__(256) gemv(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, int N, int K,
                                            const bf16* __restrict__ x, int ldx, int M, bf16* y, float* yf, int ldy,
                                            const int32_t* rows) {
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (n >= N) return;
  const int r = rows ? __ldg(rows + n) : n;
  const uint4* wr = reinterpret_cast<const uint4*>(w + size_t(r) * K);
  const uint8_t* sr = s + size_t(r) * (K / 32);
  float acc[MM] = {};
  for (int c = lane; c < K / 16; c += 32) {
    const uint4 q = __ldg(wr + c);
    const uint8_t scale = __ldg(sr + c / 2);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float2 weights[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = weight2(words[j / 2] >> (16 * (j % 2)), scale);
#pragma unroll
    for (int m = 0; m < MM; ++m) {
      if (m >= M) break;
      const bf16* xp = x + size_t(m) * ldx + c * 16;
      if constexpr (ALIGNED) {
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(xp));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
        const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[j]));
          acc[m] = fmaf(weights[j].x, v.x, acc[m]);
          acc[m] = fmaf(weights[j].y, v.y, acc[m]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[m] = fmaf(weights[j].x, bf2f(xp[2 * j]), acc[m]);
          acc[m] = fmaf(weights[j].y, bf2f(xp[2 * j + 1]), acc[m]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MM; ++m) {
    if (m >= M) break;
    float a = acc[m];
    for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
    if (lane == 0) {
      if constexpr (F32) yf[size_t(m) * ldy + n] = a;
      else y[size_t(m) * ldy + n] = f2bf(a);
    }
  }
}

template <bool F32, bool ALIGNED>
void launch(const uint8_t* w, const uint8_t* s, int N, int K, const bf16* x, int ldx, int M,
            bf16* y, float* yf, int ldy, cudaStream_t st, const int32_t* rows) {
#define MX_LAUNCH(mm) gemv<mm, F32, ALIGNED><<<(N + 7) / 8, 256, 0, st>>>(w, s, N, K, x, ldx, M, y, yf, ldy, rows)
  switch (M) {
    case 1: MX_LAUNCH(1); break;
    case 2: MX_LAUNCH(2); break;
    case 3: MX_LAUNCH(3); break;
    case 4: MX_LAUNCH(4); break;
    default: if (M <= 8) { MX_LAUNCH(8); } else { MX_LAUNCH(16); }
  }
#undef MX_LAUNCH
}

__global__ void dequant(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, size_t chunks, bf16* out) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < chunks; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(w) + i);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    const uint8_t scale = __ldg(s + i / 2);
    uint32_t v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 f = weight2(words[j / 2] >> (16 * (j % 2)), scale);
      const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
      v[j] = *reinterpret_cast<const uint32_t*>(&b);
    }
    reinterpret_cast<uint4*>(out)[2 * i] = make_uint4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<uint4*>(out)[2 * i + 1] = make_uint4(v[4], v[5], v[6], v[7]);
  }
}
}
void mxfp8_gemv(const uint8_t* w, const uint8_t* s, int N, int K, const bf16* x, int ldx, int M,
                 bf16* y, float* yf, int ldy, cudaStream_t st, const int32_t* rows) {
  HIVE_CHECK(M >= 1 && M <= 16 && N > 0 && K > 0 && K % 32 == 0 && ldx >= K && ldy >= N && bool(y) != bool(yf), "MXFP8 GEMV shape");
  HIVE_CHECK(w && s && x && (reinterpret_cast<uintptr_t>(w) & 15) == 0, "MXFP8 GEMV weight alignment");
  const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15) == 0 && ldx % 8 == 0;
  if (yf) {
    if (aligned) launch<true, true>(w, s, N, K, x, ldx, M, y, yf, ldy, st, rows);
    else launch<true, false>(w, s, N, K, x, ldx, M, y, yf, ldy, st, rows);
  } else {
    if (aligned) launch<false, true>(w, s, N, K, x, ldx, M, y, yf, ldy, st, rows);
    else launch<false, false>(w, s, N, K, x, ldx, M, y, yf, ldy, st, rows);
  }
  CUDA_CHECK(cudaGetLastError());
}
void mxfp8_dequant(const uint8_t* w, const uint8_t* s, int N, int K, bf16* out, cudaStream_t st) {
  HIVE_CHECK(N > 0 && K > 0 && K % 32 == 0, "MXFP8 dequant shape");
  HIVE_CHECK(w && s && out && (reinterpret_cast<uintptr_t>(w) & 15) == 0 &&
             (reinterpret_cast<uintptr_t>(out) & 15) == 0, "MXFP8 dequant alignment");
  const size_t chunks = size_t(N) * K / 16;
  dequant<<<int(std::min<size_t>((chunks + 255) / 256, 65535)), 256, 0, st>>>(w, s, chunks, out);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace hive::glm
