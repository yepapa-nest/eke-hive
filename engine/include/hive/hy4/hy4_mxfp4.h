// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Host conversion and persistent cache for routed Hy4 experts only.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace hive::hy4::mxfp4 {

// FP8 [N,K] with FP32 [ceil(N/128),ceil(K/128)] checkpoint scales ->
// E2M1 [N,K/2] (even column in low nibble), UE8M0 [N,K/32].
// No BF16 rounding is introduced while decoding checkpoint weights.
void quantize(const uint8_t* fp8, const float* scale128, int N, int K,
              uint8_t* packed, uint8_t* scales, bool mse = true);

struct Fingerprint {
  uint64_t hash = 0, shards = 0, safetensors_bytes = 0;
};
// Hashes config/index contents and sorted shard names, sizes and modification
// times. No checkpoint payload scan or machine-specific absolute path is used.
Fingerprint fingerprint(const std::string& checkpoint_dir);

struct CacheKey {
  uint32_t n_moe, E, H, I;
  uint64_t record_bytes;
  Fingerprint checkpoint;
  bool mse = true;
};

// Returns true on a cache hit. Otherwise build() fills the caller's arena and
// an optional cache is written atomically. Invalid/truncated files regenerate;
// an unwritable cache leaves the in-memory weights usable. I/O uses pread/pwrite
// workers, never a second expert arena. The version-1 header is 128 bytes.
bool load_or_build(const std::string& path, const CacheKey& key, uint8_t* arena,
                   size_t bytes, int threads, const std::function<void()>& build);

}  // namespace hive::hy4::mxfp4
