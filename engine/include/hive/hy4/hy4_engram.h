// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Exact NumPy PCG64 multiplier draw and n-gram hashing for Hy4 Flash Engram layers.
// Matches `np.random.default_rng(seed + 10007 * layer_id).integers(0, half_bound, size=3, dtype=np.int64) * 2 + 1`
// bit-for-bit across platforms (verified against Python NumPy in engine/tests/test_hy4_engram_cpu.cpp).
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace hive::hy4 {

// Pure C++ implementation of NumPy's SeedSequence + PCG64 (DXSM/XSL-RR) + bounded int64 draw.
// Note: NumPy's PCG64 (default_rng) uses PCG-XSL-RR-128/64 (increment = (inc << 1) | 1, advance + output).
struct NumpyPcg64 {
  unsigned __int128 state = 0;
  unsigned __int128 inc = 0;

  // Initialize identically to `np.random.default_rng(seed)` for a non-negative uint64 seed.
  explicit NumpyPcg64(uint64_t seed) {
    // NumPy SeedSequence(seed).generate_state(4, dtype=np.uint64):
    // Split seed into 32-bit little-endian entropy words (1 word if seed <= 0xFFFFFFFF, else 2 words).
    uint32_t ent[2] = {static_cast<uint32_t>(seed & 0xFFFFFFFFu), static_cast<uint32_t>(seed >> 32)};
    const int n_ent = (ent[1] != 0) ? 2 : 1;

    // SeedSequence pool_size = 4 uint32 words; mix_entropy follows NumPy's exact constants.
    constexpr uint32_t INIT_A = 0x43b0d7e5u;
    constexpr uint32_t MULT_A = 0x931e8875u;
    constexpr uint32_t INIT_B = 0x8b51f9ddu;
    constexpr uint32_t MULT_B = 0x58f38dedu;
    constexpr uint32_t MIX_MULT_L = 0xca01f9ddu;
    constexpr uint32_t MIX_MULT_R = 0x4973f715u;
    constexpr uint32_t XSHIFT = 16u;

    uint32_t hash_const = INIT_A;
    auto hashmix = [&](uint32_t value) -> uint32_t {
      value ^= hash_const;
      hash_const *= MULT_A;
      value *= hash_const;
      value ^= value >> XSHIFT;
      return value;
    };
    auto mix = [](uint32_t x, uint32_t y) -> uint32_t {
      uint32_t result = MIX_MULT_L * x - MIX_MULT_R * y;
      result ^= result >> XSHIFT;
      return result;
    };

    uint32_t pool[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) pool[i] = hashmix(i < n_ent ? ent[i] : 0u);
    for (int i_src = 0; i_src < 4; ++i_src) {
      for (int i_dst = 0; i_dst < 4; ++i_dst) {
        if (i_src != i_dst) pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
      }
    }
    // generate_state(8, uint32) -> 4 uint64 words (little-endian pairs).
    uint32_t out32[8];
    uint32_t hc2 = INIT_B;
    for (int i = 0; i < 8; ++i) {
      uint32_t v = pool[i % 4];
      v ^= hc2;
      hc2 *= MULT_B;
      v *= hc2;
      v ^= v >> XSHIFT;
      out32[i] = v;
    }
    uint64_t st[4];
    for (int i = 0; i < 4; ++i) st[i] = static_cast<uint64_t>(out32[2 * i]) | (static_cast<uint64_t>(out32[2 * i + 1]) << 32);

    // PCG64 set_state: initstate = (st[0] << 64) | st[1], initseq = (st[2] << 64) | st[3]
    const unsigned __int128 initstate = (static_cast<unsigned __int128>(st[0]) << 64) | st[1];
    const unsigned __int128 initseq = (static_cast<unsigned __int128>(st[2]) << 64) | st[3];
    state = 0;
    inc = (initseq << 1) | 1;
    step();
    state += initstate;
    step();
  }

  inline void step() {
    // PCG_DEFAULT_MULTIPLIER_128 = (2549297995355413924ULL << 64) | 4865540595714422341ULL
    constexpr unsigned __int128 MULT =
        (static_cast<unsigned __int128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;
    state = state * MULT + inc;
  }

  inline uint64_t next_u64() {
    step();
    // XSL-RR-128/64 output function (NumPy PCG64 default, not DXSM)
    const uint64_t hi = static_cast<uint64_t>(state >> 64);
    const uint64_t lo = static_cast<uint64_t>(state);
    const uint64_t xored = hi ^ lo;
    const uint32_t rot = static_cast<uint32_t>(state >> 122);
    return rot ? ((xored >> rot) | (xored << ((-rot) & 63u))) : xored;
  }

  // Matches NumPy `random_bounded_uint64` (Lemire's method, numpy/random/src/distributions/distributions.c):
  // returns uniform value in [0, rng] inclusive.
  inline uint64_t bounded_u64(uint64_t rng) {
    if (rng == 0) return 0;
    if (rng == UINT64_MAX) return next_u64();
    const uint64_t rng_p1 = rng + 1;
    unsigned __int128 m = static_cast<unsigned __int128>(next_u64()) * rng_p1;
    uint64_t leftover = static_cast<uint64_t>(m);
    if (leftover < rng_p1) {
      uint64_t threshold = (0ULL - rng_p1) % rng_p1;
      while (leftover < threshold) {
        m = static_cast<unsigned __int128>(next_u64()) * rng_p1;
        leftover = static_cast<uint64_t>(m);
      }
    }
    return static_cast<uint64_t>(m >> 64);
  }
};

// Draw odd multipliers for an Engram layer (matches HYV4FlashEngramLayer.draw_hash_multipliers).
// `layer_id` is 1-based (2, 12, 22, 32). `compressed_vocab_size = max(lookup_table) + 1`.
inline std::array<int64_t, 3> draw_engram_multipliers(int64_t seed, int layer_id, int64_t compressed_vocab_size) {
  const int64_t half_bound = std::max<int64_t>(1, (INT64_MAX / compressed_vocab_size) / 2);
  NumpyPcg64 rng(static_cast<uint64_t>(seed + 10007LL * layer_id));
  std::array<int64_t, 3> out{};
  for (int i = 0; i < 3; ++i) {
    const int64_t drawn = static_cast<int64_t>(rng.bounded_u64(static_cast<uint64_t>(half_bound - 1)));
    out[i] = drawn * 2 + 1;
  }
  return out;
}

struct Hy4EngramHashSpec {
  int layer_id = 0;                       // 1-based: 2, 12, 22, 32
  int pad_id = 120002;
  int image_token_id = 120120;
  int video_token_id = 120124;
  int n_head_per_ngram = 8;               // 8 bigram + 8 trigram = 16 heads
  int head_dim = 96;                      // 16 * 96 = 1536
  std::array<int64_t, 3> multipliers{};   // odd int64 multipliers
  std::array<int64_t, 16> primes{};       // per-head prime moduli (8 bigram then 8 trigram)
  std::array<int64_t, 16> offsets{};      // cumulative offsets into flat [164994380, 96] table
  std::vector<int32_t> token_map;         // size = vocab_size (entries >= lookup_table_size mapped to lookup_table[pad_id])
};

// Compute 16 global flat-table row indices for one position with shifted tokens (t0 = current, t1 = pos-1, t2 = pos-2).
// Returns mask = true if position owns an n-gram (not pad/image/video), else false (indices still valid/clamped).
inline bool compute_engram_row_indices(const Hy4EngramHashSpec& spec, int32_t t0, int32_t t1, int32_t t2, int64_t out_idx[16]) {
  const int32_t V = static_cast<int32_t>(spec.token_map.size());
  const int32_t pad_mapped = spec.token_map[spec.pad_id];
  auto map_tok = [&](int32_t t) -> int64_t {
    return (t >= 0 && t < V) ? static_cast<int64_t>(spec.token_map[t]) : static_cast<int64_t>(pad_mapped);
  };
  const int64_t m0 = map_tok(t0) * spec.multipliers[0];
  const int64_t m1 = map_tok(t1) * spec.multipliers[1];
  const int64_t m2 = map_tok(t2) * spec.multipliers[2];
  const int64_t mix2 = m0 ^ m1;
  const int64_t mix3 = mix2 ^ m2;
  for (int h = 0; h < 8; ++h) out_idx[h] = spec.offsets[h] + (mix2 % spec.primes[h]);
  for (int h = 8; h < 16; ++h) out_idx[h] = spec.offsets[h] + (mix3 % spec.primes[h]);
  return t0 != spec.pad_id && t0 != spec.image_token_id && t0 != spec.video_token_id;
}

}  // namespace hive::hy4
