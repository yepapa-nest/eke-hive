// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Sparse cache codecs. All callers supply complete warps and aligned rows.
#pragma once
#include <cuda_fp16.h>

#include "hive/hy4/hy4_kv_fmt.h"

namespace hive::hy4 {

// Finite BF16 maximum. Saturation also protects decoding into BF16 tiles.
inline constexpr float kHy4KvMax = 0x1.fep127f;
__device__ __forceinline__ float hy4_kv_finite(float x) {
  return isnan(x) ? 0.f : fminf(fmaxf(x, -kHy4KvMax), kHy4KvMax);
}

// Fast exact E8M0 power-of-two decode: 2^(b - 127) for b in [0..254], NaN for 255.
// Bit-identical to ldexpf(1.0f, (int)b - 127) including b == 0 (subnormal 2^-127).
__device__ __forceinline__ float hy4_e8m0_to_f32_fast(uint8_t b) {
  if (b == 255u) return nanf("");
  return b ? __uint_as_float(static_cast<uint32_t>(b) << 23) : __uint_as_float(0x00400000u);
}

// Hardware E4M3 -> FP32 decode on SM89+ (E4M3 is exact in FP16, bit-identical to e4m3_to_f32).
__device__ __forceinline__ float hy4_e4m3_to_f32_fast(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(b)));
  return __half2float(*reinterpret_cast<const __half*>(&h2));
#else
  return e4m3_to_f32(b);
#endif
}

__device__ __forceinline__ float2 hy4_e4m3x2_to_f32x2_fast(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return make_float2(e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                     e4m3_to_f32(static_cast<uint8_t>(pair >> 8)));
#endif
}

// Hardware E2M1 pair -> scaled BF16x2 on SM100/SM120 (exact in FP16, bit-identical to e2m1_val * scale).
__device__ __forceinline__ uint32_t hy4_fp4x2_to_bf16x2(uint8_t byte, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t out_h2;
  asm("{ .reg .b8 lo, hi;\n mov.b16 {lo, hi}, %1;\n cvt.rn.f16x2.e2m1x2 %0, lo; }"
      : "=r"(out_h2)
      : "h"(static_cast<uint16_t>(byte)));
  const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&out_h2));
  const __nv_bfloat162 packed = __floats2bfloat162_rn(v.x * scale, v.y * scale);
  return *reinterpret_cast<const uint32_t*>(&packed);
#else
  const __nv_bfloat162 packed =
      __floats2bfloat162_rn(kvp::e2m1_val(byte & 0xFu) * scale, kvp::e2m1_val(byte >> 4) * scale);
  return *reinterpret_cast<const uint32_t*>(&packed);
#endif
}

// Hardware 2-byte E2M1 quad -> scaled BF16x4 on SM100/SM120 (single mov.b16 unpacks both bytes).
__device__ __forceinline__ uint2 hy4_fp4x4_to_bf16x4(uint16_t nb2, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t h0, h1;
  asm("{ .reg .b8 lo, hi;\n mov.b16 {lo, hi}, %2;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, lo;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, hi; }"
      : "=r"(h0), "=r"(h1)
      : "h"(nb2));
  const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x * scale, v0.y * scale);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v1.x * scale, v1.y * scale);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
#else
  return make_uint2(hy4_fp4x2_to_bf16x2(static_cast<uint8_t>(nb2 & 0xFFu), scale),
                    hy4_fp4x2_to_bf16x2(static_cast<uint8_t>(nb2 >> 8), scale));
#endif
}

// Unpack 8 compressed latent dims (sharing one scale byte) into a BF16x8 uint4.
__device__ __forceinline__ uint4 hy4_unpack_fp4_u4(uint32_t nibs, uint8_t scale_byte) {
  const float sc = hy4_e4m3_to_f32_fast(scale_byte);
  const uint2 lo = hy4_fp4x4_to_bf16x4(static_cast<uint16_t>(nibs & 0xFFFFu), sc);
  const uint2 hi = hy4_fp4x4_to_bf16x4(static_cast<uint16_t>(nibs >> 16), sc);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint4 hy4_unpack_fp8_u4(uint2 raw, uint8_t scale_byte) {
  const float sc = hy4_e8m0_to_f32_fast(scale_byte);
  const float2 v0 = hy4_e4m3x2_to_f32x2_fast(static_cast<uint16_t>(raw.x & 0xFFFFu));
  const float2 v1 = hy4_e4m3x2_to_f32x2_fast(static_cast<uint16_t>(raw.x >> 16));
  const float2 v2 = hy4_e4m3x2_to_f32x2_fast(static_cast<uint16_t>(raw.y & 0xFFFFu));
  const float2 v3 = hy4_e4m3x2_to_f32x2_fast(static_cast<uint16_t>(raw.y >> 16));
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x * sc, v0.y * sc);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v1.x * sc, v1.y * sc);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(v2.x * sc, v2.y * sc);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(v3.x * sc, v3.y * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

// Smallest E8M0 scale satisfying amax / scale <= qmax, without dividing
// by a subnormal scale or taking log2(0). Code 255 is never emitted.
__device__ __forceinline__ uint8_t hy4_kv_scale_e8(float amax, int qmax, int min_code) {
  if (amax == 0.f) return 0;
  int e = max(min_code, min(254, ilogbf(amax) - (qmax == 448 ? 8 : 2) + 127));
  if (amax * hy4_e8m0_to_f32_fast(static_cast<uint8_t>(254 - e)) > (float)qmax && e < 254) ++e;
  return (uint8_t)e;
}

// One lane per dimension. FP4 latent blocks use 16 lanes and E4M3 scales;
// all other compressed blocks use 32 lanes and E8M0 scales. Nibbles are
// combined by even lanes, so no threads ever write the same byte.
template <Hy4KvFmt FMT, bool INDEX>
__device__ __forceinline__ void store_kv_dim(uint8_t* row, int d, float value) {
  if constexpr (FMT == Hy4KvFmt::BF16) {
    reinterpret_cast<bf16*>(row)[d] = f2bf(value);
  } else {
    constexpr bool E4_SCALE = FMT == Hy4KvFmt::FP4 && !INDEX;
    constexpr int BLOCK = E4_SCALE ? 16 : 32;
    constexpr int HEADER = E4_SCALE ? kvp::COMP_SCALES : 16;
    const float x = hy4_kv_finite(value);
    float amax = fabsf(x);
#pragma unroll
    for (int offset = BLOCK / 2; offset; offset >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, BLOCK));
    uint8_t code;
    float scaled;
    if constexpr (E4_SCALE) {
      // Match kvp::COMP_ROW: RNE E4M3(amax/6), minimum nonzero scale
      // 2^-9, satfinite at 448. Explicit zero avoids 0/0.
      code = amax == 0.f ? 0 : f32_to_e4m3(fminf(fmaxf(amax, 6.f * 0x1p-9f) * (1.f / 6.f), 448.f));
      scaled = code ? x / hy4_e4m3_to_f32_fast(code) : 0.f;
    } else {
      // The index FP4 contract uses a minimum nonzero scale of 2^-126.
      code = hy4_kv_scale_e8(amax, FMT == Hy4KvFmt::FP8 ? 448 : 6, FMT == Hy4KvFmt::FP8 ? 0 : 1);
      scaled = amax == 0.f ? 0.f : x * hy4_e8m0_to_f32_fast(static_cast<uint8_t>(254 - code));
    }
    if (d % BLOCK == 0) row[d / BLOCK] = code;
    if constexpr (INDEX) if (d >= 4 && d < 16) row[d] = 0;
    if constexpr (FMT == Hy4KvFmt::FP8) {
      uint8_t q = f32_to_e4m3(fminf(fmaxf(scaled, -448.f), 448.f));
      // At the BF16 upper boundary, nearest rounding could overflow on
      // reconstruction. Move one code toward zero if necessary.
      if (hy4_e4m3_to_f32_fast(q & 127) > kHy4KvMax * hy4_e8m0_to_f32_fast(static_cast<uint8_t>(254 - code))) --q;
      row[HEADER + d] = q;
    } else {
      uint32_t q = f32_to_e2m1(fminf(fmaxf(scaled, -6.f), 6.f));
      if constexpr (!E4_SCALE)
        if (kvp::e2m1_val(q & 7) > kHy4KvMax * hy4_e8m0_to_f32_fast(static_cast<uint8_t>(254 - code))) --q;
      const uint32_t other = __shfl_xor_sync(0xffffffffu, q, 1);
      if (!(d & 1)) row[HEADER + d / 2] = (uint8_t)(q | (other << 4));
    }
  }
}

template <Hy4KvFmt FMT, bool INDEX>
__device__ __forceinline__ bf16 load_kv_dim(const uint8_t* row, int d) {
  if constexpr (FMT == Hy4KvFmt::BF16) return reinterpret_cast<const bf16*>(row)[d];
  else if constexpr (FMT == Hy4KvFmt::FP8)
    return f2bf(hy4_e4m3_to_f32_fast(__ldg(row + 16 + d)) * hy4_e8m0_to_f32_fast(__ldg(row + (d >> 5))));
  else if constexpr (INDEX) {
    const int nib = (__ldg(row + kvp::IDX_HDR + (d >> 1)) >> (4 * (d & 1))) & 0xF;
    return f2bf(kvp::e2m1_val(nib) * hy4_e8m0_to_f32_fast(__ldg(row + (d >> 5))));
  } else {
    const int nib = (__ldg(row + kvp::COMP_SCALES + (d >> 1)) >> (4 * (d & 1))) & 0xF;
    return f2bf(kvp::e2m1_val(nib) * hy4_e4m3_to_f32_fast(__ldg(row + (d >> 4))));
  }
}

template <Hy4KvFmt FMT>
__device__ __forceinline__ uint4 load_kv_c_u4(const uint8_t* base, size_t token, int c) {
  const uint8_t* row = base + token * hy4_kv_c_row_bytes(FMT);
  if constexpr (FMT == Hy4KvFmt::BF16) {
    return __ldg(reinterpret_cast<const uint4*>(row) + c);
  } else if constexpr (FMT == Hy4KvFmt::FP4) {
    // Dims [c*8 .. c*8+7] share one 16-elem E4M3 scale byte (c >> 1) and one 4B nibble word.
    const uint32_t nibs = __ldg(reinterpret_cast<const uint32_t*>(row + kvp::COMP_SCALES) + c);
    const uint8_t sb = __ldg(row + (c >> 1));
    return hy4_unpack_fp4_u4(nibs, sb);
  } else {
    // Dims [c*8 .. c*8+7] share one 32-elem E8M0 scale byte (c >> 2) and one 8B FP8 word.
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row + 16) + c);
    const uint8_t sb = __ldg(row + (c >> 2));
    return hy4_unpack_fp8_u4(raw, sb);
  }
}

template <Hy4KvFmt FMT>
__device__ __forceinline__ uint2 load_idx_u2(const uint8_t* base, size_t group, int c) {
  const uint8_t* row = base + group * hy4_idx_grp_row_bytes(FMT);
  if constexpr (FMT == Hy4KvFmt::BF16) {
    return __ldg(reinterpret_cast<const uint2*>(row) + c);
  } else if constexpr (FMT == Hy4KvFmt::FP4) {
    // Dims [c*4 .. c*4+3] share one 32-elem E8M0 scale byte (c >> 3) and one 2B nibble pair.
    const uint16_t nb2 = __ldg(reinterpret_cast<const uint16_t*>(row + kvp::IDX_HDR) + c);
    const float sc = hy4_e8m0_to_f32_fast(__ldg(row + (c >> 3)));
    return hy4_fp4x4_to_bf16x4(nb2, sc);
  } else {
    // Dims [c*4 .. c*4+3] share one 32-elem E8M0 scale byte (c >> 3) and one 4B FP8 word.
    const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(row + 16) + c);
    const float sc = hy4_e8m0_to_f32_fast(__ldg(row + (c >> 3)));
    const float2 v0 = hy4_e4m3x2_to_f32x2_fast(static_cast<uint16_t>(raw & 0xFFFFu));
    const float2 v1 = hy4_e4m3x2_to_f32x2_fast(static_cast<uint16_t>(raw >> 16));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x * sc, v0.y * sc);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v1.x * sc, v1.y * sc);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
  }
}

}  // namespace hive::hy4
