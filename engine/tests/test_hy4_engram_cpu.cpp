// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Pure CPU unit test verifying C++ NumpyPcg64 and Engram n-gram hashing against Python NumPy.
#include "hive/hy4/hy4_engram.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  using namespace hive::hy4;

  // Test draw_engram_multipliers for layer_ids = {2, 12, 22, 32} with seed = 0 and a representative compressed_vocab_size.
  // When invoked with `--print <seed> <compressed_vocab>`, prints exact multipliers for cross-checking against numpy.
  int64_t seed = 0;
  int64_t comp_vocab = 100000;
  if (argc >= 4 && std::string(argv[1]) == "--print") {
    seed = std::atoll(argv[2]);
    comp_vocab = std::atoll(argv[3]);
    for (int lid : {2, 12, 22, 32}) {
      auto m = draw_engram_multipliers(seed, lid, comp_vocab);
      printf("%d %lld %lld %lld\n", lid, (long long)m[0], (long long)m[1], (long long)m[2]);
    }
    return 0;
  }

  // Verify exact bit-for-bit match against NumPy `default_rng(0 + 10007 * lid).integers(0, hb, size=3, dtype=np.int64) * 2 + 1`
  struct Golden { int lid; int64_t comp; std::array<int64_t, 3> want; };
  const Golden goldens[] = {
      {2, 90000, {84236424339253LL, 40845507991967LL, 24935274766471LL}},
      {12, 90000, {20024390533273LL, 46031683599945LL, 87247374085165LL}},
      {22, 90000, {75098590976755LL, 22157381871861LL, 57628222909507LL}},
      {32, 90000, {29976472841171LL, 17232625200043LL, 23128848539991LL}},
      {2, 120818, {62749575316035LL, 30426722171175LL, 18574837598557LL}},
      {12, 120818, {14916611332703LL, 34290019069965LL, 64992498366675LL}},
      {22, 120818, {55942601167937LL, 16505523750331LL, 42928537650479LL}},
      {32, 120818, {22330137526737LL, 12836963598171LL, 17229190754683LL}},
  };
  for (const auto& g : goldens) {
    auto got = draw_engram_multipliers(0, g.lid, g.comp);
    if (got != g.want) {
      fprintf(stderr, "FAIL: golden mismatch lid=%d comp=%lld got=[%lld,%lld,%lld] want=[%lld,%lld,%lld]\n",
              g.lid, (long long)g.comp,
              (long long)got[0], (long long)got[1], (long long)got[2],
              (long long)g.want[0], (long long)g.want[1], (long long)g.want[2]);
      return 1;
    }
  }

  // Basic self-check of hash properties (odd positive multipliers, bounds, masking of pad/image/video)
  Hy4EngramHashSpec spec;
  spec.layer_id = 2;
  spec.pad_id = 120002;
  spec.image_token_id = 120120;
  spec.video_token_id = 120124;
  spec.token_map.resize(120832);
  for (int i = 0; i < 120832; ++i) spec.token_map[i] = i < 120818 ? (i % 90000) : (120002 % 90000);
  spec.multipliers = draw_engram_multipliers(0, 2, 90000);
  for (int k = 0; k < 3; ++k) {
    if (spec.multipliers[k] <= 0 || (spec.multipliers[k] & 1) == 0) {
      fprintf(stderr, "FAIL: multiplier[%d] = %lld not positive odd\n", k, (long long)spec.multipliers[k]);
      return 1;
    }
  }
  const int64_t primes[16] = {
      10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
      10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259,
  };
  int64_t off = 0;
  for (int h = 0; h < 16; ++h) {
    spec.primes[h] = primes[h];
    spec.offsets[h] = off;
    off += primes[h];
  }

  int64_t idx[16];
  if (!compute_engram_row_indices(spec, 42, 17, 9, idx)) {
    fprintf(stderr, "FAIL: normal token masked out\n");
    return 1;
  }
  for (int h = 0; h < 16; ++h) {
    if (idx[h] < spec.offsets[h] || idx[h] >= spec.offsets[h] + spec.primes[h]) {
      fprintf(stderr, "FAIL: head %d index %lld out of range\n", h, (long long)idx[h]);
      return 1;
    }
  }
  if (compute_engram_row_indices(spec, 120002, 42, 17, idx)) {
    fprintf(stderr, "FAIL: pad token not masked\n");
    return 1;
  }
  if (compute_engram_row_indices(spec, 120120, 42, 17, idx)) {
    fprintf(stderr, "FAIL: image token not masked\n");
    return 1;
  }
  if (compute_engram_row_indices(spec, 120124, 42, 17, idx)) {
    fprintf(stderr, "FAIL: video token not masked\n");
    return 1;
  }
  printf("test_hy4_engram_cpu: PASS (total_rows=%lld)\n", (long long)off);
  return 0;
}
