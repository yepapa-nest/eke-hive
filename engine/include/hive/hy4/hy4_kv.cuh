// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Sparse cache codecs. All callers supply complete warps and aligned rows.
#pragma once
#include "hive/hy4/hy4_kv_fmt.h"

namespace hive::hy4 {

// Finite BF16 maximum. Saturation also protects decoding into BF16 tiles.
inline constexpr float kHy4KvMax = 0x1.fep127f;
__device__ __forceinline__ float hy4_kv_finite(float x) {
  return isnan(x) ? 0.f : fminf(fmaxf(x, -kHy4KvMax), kHy4KvMax);
}

// Smallest E8M0 scale satisfying amax / scale <= qmax, without dividing
// by a subnormal scale or taking log2(0). Code 255 is never emitted.
__device__ __forceinline__ uint8_t hy4_kv_scale_e8(float amax, int qmax, int min_code) {
  if (amax == 0.f) return 0;
  int e = max(min_code, min(254, ilogbf(amax) - (qmax == 448 ? 8 : 2) + 127));
  if (ldexpf(amax, 127 - e) > (float)qmax && e < 254) ++e;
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
      scaled = code ? x / e4m3_to_f32(code) : 0.f;
    } else {
      // The index FP4 contract uses a minimum nonzero scale of 2^-126.
      code = hy4_kv_scale_e8(amax, FMT == Hy4KvFmt::FP8 ? 448 : 6, FMT == Hy4KvFmt::FP8 ? 0 : 1);
      scaled = amax == 0.f ? 0.f : ldexpf(x, 127 - (int)code);
    }
    if (d % BLOCK == 0) row[d / BLOCK] = code;
    if constexpr (INDEX) if (d >= 4 && d < 16) row[d] = 0;
    if constexpr (FMT == Hy4KvFmt::FP8) {
      uint8_t q = f32_to_e4m3(fminf(fmaxf(scaled, -448.f), 448.f));
      // At the BF16 upper boundary, nearest rounding could overflow on
      // reconstruction. Move one code toward zero if necessary.
      if (e4m3_to_f32(q & 127) > ldexpf(kHy4KvMax, 127 - (int)code)) --q;
      row[HEADER + d] = q;
    } else {
      uint32_t q = f32_to_e2m1(fminf(fmaxf(scaled, -6.f), 6.f));
      if constexpr (!E4_SCALE)
        if (kvp::e2m1_val(q & 7) > ldexpf(kHy4KvMax, 127 - (int)code)) --q;
      const uint32_t other = __shfl_xor_sync(0xffffffffu, q, 1);
      if (!(d & 1)) row[HEADER + d / 2] = (uint8_t)(q | (other << 4));
    }
  }
}

template <Hy4KvFmt FMT, bool INDEX>
__device__ __forceinline__ bf16 load_kv_dim(const uint8_t* row, int d) {
  if constexpr (FMT == Hy4KvFmt::BF16) return reinterpret_cast<const bf16*>(row)[d];
  else if constexpr (FMT == Hy4KvFmt::FP8)
    return f2bf(ldexpf(e4m3_to_f32(row[16 + d]), (int)row[d / 32] - 127));
  else if constexpr (INDEX) return f2bf(kvp::idx_val(row, d));
  else return f2bf(kvp::comp_val(row, d));
}

template <Hy4KvFmt FMT>
__device__ __forceinline__ uint4 load_kv_c_u4(const uint8_t* base, size_t token, int c) {
  const uint8_t* row = base + token * hy4_kv_c_row_bytes(FMT);
  if constexpr (FMT == Hy4KvFmt::BF16) return __ldg(reinterpret_cast<const uint4*>(row) + c);
  else {
    uint32_t words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bf16 a = load_kv_dim<FMT, false>(row, c * 8 + 2 * i);
      const bf16 b = load_kv_dim<FMT, false>(row, c * 8 + 2 * i + 1);
      words[i] = (uint32_t)__bfloat16_as_ushort(a) | ((uint32_t)__bfloat16_as_ushort(b) << 16);
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
  }
}

template <Hy4KvFmt FMT>
__device__ __forceinline__ uint2 load_idx_u2(const uint8_t* base, size_t group, int c) {
  const uint8_t* row = base + group * hy4_idx_grp_row_bytes(FMT);
  if constexpr (FMT == Hy4KvFmt::BF16) return __ldg(reinterpret_cast<const uint2*>(row) + c);
  else {
    uint32_t words[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
      words[i] = (uint32_t)__bfloat16_as_ushort(load_kv_dim<FMT, true>(row, c * 4 + 2 * i)) |
                 ((uint32_t)__bfloat16_as_ushort(load_kv_dim<FMT, true>(row, c * 4 + 2 * i + 1)) << 16);
    return make_uint2(words[0], words[1]);
  }
}

}  // namespace hive::hy4
