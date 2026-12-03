// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "hive/kv_pack.h"

namespace hive::hy4 {

enum class Hy4KvFmt : uint8_t { BF16 = 0, FP8 = 1, FP4 = 2 };

__host__ __device__ constexpr size_t hy4_kv_c_row_bytes(Hy4KvFmt fmt) {
  return fmt == Hy4KvFmt::FP4 ? kvp::COMP_ROW : fmt == Hy4KvFmt::FP8 ? 528 : 1024;
}
__host__ __device__ constexpr size_t hy4_idx_grp_row_bytes(Hy4KvFmt fmt) {
  return fmt == Hy4KvFmt::FP4 ? kvp::IDX_ROW : fmt == Hy4KvFmt::FP8 ? 144 : 256;
}
inline const char* hy4_kv_fmt_name(Hy4KvFmt fmt) {
  return fmt == Hy4KvFmt::FP4 ? "fp4" : fmt == Hy4KvFmt::FP8 ? "fp8" : "bf16";
}

// Host dispatch only: each device specialization has a constant row layout.
template <class F> inline void hy4_dispatch_kv_fmt(Hy4KvFmt fmt, F&& f) {
  switch (fmt) {
    case Hy4KvFmt::BF16: f(std::integral_constant<Hy4KvFmt, Hy4KvFmt::BF16>{}); break;
    case Hy4KvFmt::FP8: f(std::integral_constant<Hy4KvFmt, Hy4KvFmt::FP8>{}); break;
    case Hy4KvFmt::FP4: f(std::integral_constant<Hy4KvFmt, Hy4KvFmt::FP4>{}); break;
    default: HIVE_CHECK(false, "Invalid Hy4 sparse KV format");
  }
}

inline constexpr size_t kHy4IdxScoreMaxFloats = 64ull * 1024 * 1024;
inline int hy4_idx_score_slice_rows(int rows, int groups) {
  HIVE_CHECK(rows > 0 && groups >= 0 && (size_t)groups <= kHy4IdxScoreMaxFloats,
             "Hy4 indexer score shape exceeds bounded scratch");
  const size_t n = kHy4IdxScoreMaxFloats / (groups ? (size_t)groups : 1);
  return (size_t)rows < n ? rows : (int)n;
}

static_assert(hy4_kv_c_row_bytes(Hy4KvFmt::FP8) % 16 == 0 &&
              hy4_idx_grp_row_bytes(Hy4KvFmt::FP8) % 16 == 0);

}  // namespace hive::hy4
