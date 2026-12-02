// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once

#include <cuda_fp4.h>

#include "hive/common.h"

namespace hive::kvp {

// The low/high E2M1 nibbles are exact in half. Keep the compressed-KV scale
// multiplication in FP32 and the final BF16 rounding used by comp_block16.
__device__ __forceinline__ uint32_t unpack_fp4_pair_bf16(uint8_t byte, float scale) {
  const __half2 halves = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
  const float2 values = __half22float2(halves);
  const __nv_bfloat162 packed = __floats2bfloat162_rn(values.x * scale, values.y * scale);
  const __nv_bfloat162_raw raw = packed;
  return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

}  // namespace hive::kvp
