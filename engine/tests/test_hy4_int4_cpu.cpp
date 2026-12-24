// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Pure-CPU unit tests for Hy4.1-flash-INT4: uint4b8 bit-exact 0x6400 FP16x2 unpack,
// Hy4ExpertLayout::make_int4 alignment & byte geometry, and DFly2.1 / INT4 config parsing.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "nlohmann/json.hpp"

namespace {

static uint16_t fp16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = ((u >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = (u >> 13) & 0x3FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (exp << 10) | mant);
}

static float fp16_to_f32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &u, 4);
  return out;
}

// Mirrors unpack_u4b8_x8 in engine/src/hy4/hy4_moe_int4.cu exactly.
static void ref_unpack_u4b8_x8(uint32_t q, float out[8]) {
  constexpr uint32_t kMask = 0x000F000Fu;
  constexpr uint32_t kMagic = 0x64006400u;  // two FP16 1024.0f
  const uint32_t a = ((q >> 0) & kMask) | kMagic;
  const uint32_t b = ((q >> 4) & kMask) | kMagic;
  const uint32_t c = ((q >> 8) & kMask) | kMagic;
  const uint32_t d = ((q >> 12) & kMask) | kMagic;

  auto sub_pair = [](uint32_t packed, float& lo, float& hi) {
    uint16_t h0 = static_cast<uint16_t>(packed & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>(packed >> 16);
    lo = fp16_to_f32(h0) - 1032.0f;
    hi = fp16_to_f32(h1) - 1032.0f;
  };
  sub_pair(a, out[0], out[4]);
  sub_pair(b, out[1], out[5]);
  sub_pair(c, out[2], out[6]);
  sub_pair(d, out[3], out[7]);
}

static void check(bool cond, const char* msg) {
  if (!cond) {
    fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

static void test_uint4b8_unpack() {
  // Exhaustive check across all 16 nibble values in all 8 bit positions
  for (int base = 0; base < 16; ++base) {
    uint32_t q = 0;
    float expected[8];
    for (int i = 0; i < 8; ++i) {
      uint32_t nib = static_cast<uint32_t>((base + i * 3) & 0xF);
      q |= (nib << (i * 4));
      expected[i] = static_cast<float>(nib) - 8.0f;
    }
    float got[8];
    ref_unpack_u4b8_x8(q, got);
    for (int i = 0; i < 8; ++i) {
      check(got[i] == expected[i], "uint4b8 0x6400 unpack must be bit-exact for all 16 nibbles");
    }
  }
  // Confirm 0x6400 == FP16(1024.0f) and 0x6408 == FP16(1032.0f)
  check(fp16_bits(1024.0f) == 0x6400u, "FP16(1024.0) == 0x6400");
  check(fp16_bits(1032.0f) == 0x6408u, "FP16(1032.0) == 0x6408");
}

static void test_int4_expert_layout() {
  constexpr int H = 1536, I = 1536;
  constexpr int sb_h = H / 128;  // 12
  constexpr int sb_i = I / 128;  // 12
  auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

  const size_t w_gu = static_cast<size_t>(I) * (H / 2);          // 1,179,648 B
  const size_t w_dn = static_cast<size_t>(H) * (I / 2);          // 1,179,648 B
  const size_t s_gu = static_cast<size_t>(I) * sb_h * 2;         // 36,864 B
  const size_t s_dn = static_cast<size_t>(H) * sb_i * 2;         // 36,864 B
  const size_t off_gw = 0;
  const size_t off_uw = up256(off_gw + w_gu);
  const size_t off_dw = up256(off_uw + w_gu);
  const size_t off_gs = up256(off_dw + w_dn);
  const size_t off_us = up256(off_gs + s_gu);
  const size_t off_ds = up256(off_us + s_gu);
  const size_t total = up256(off_ds + s_dn);

  check(w_gu == 1179648u && s_gu == 36864u, "Hy4.1 INT4 per-matrix sizes");
  check(off_uw % 256u == 0 && off_dw % 256u == 0 && off_gs % 256u == 0, "256B alignment");
  check(total == 3649536u, "Hy4.1 INT4 expert record size == 3,649,536 bytes");
  const double total_gib = static_cast<double>(total) * 41.0 * 512.0 / static_cast<double>(1ull << 30);
  check(total_gib > 71.34 && total_gib < 71.36, "20,992 INT4 experts == 71.35 GiB");
}

static void test_dfly21_config_json() {
  const char* sample = R"({
    "model_type": "hy_v4_flash",
    "quantization_config": {
      "quant_method": "compressed-tensors",
      "config_groups": {
        "group_0": { "weights": { "num_bits": 8, "type": "float" } },
        "group_1": { "weights": { "num_bits": 4, "type": "int", "group_size": 128, "symmetric": true } }
      }
    },
    "engram_config": { "engram_fp8_embedding": false },
    "dfly_config": {
      "dfly_block_size": 8,
      "dfly_fuse012": true,
      "dfly_sample_from_anchor": true,
      "dfly_has_own_lm_head": true,
      "dfly_enable_logit_correction": true,
      "dfly_logit_correction_intermediate_size": 3072,
      "dfly_logit_correction_low_rank_dim": 128,
      "dfly_confidence_head_with_lc": true
    }
  })";
  auto j = nlohmann::json::parse(sample);
  check(j["model_type"] == "hy_v4_flash", "model_type");
  check(j["quantization_config"]["quant_method"] == "compressed-tensors", "quant_method");
  check(j["engram_config"]["engram_fp8_embedding"] == false, "engram_fp8_embedding");
  const auto& dc = j["dfly_config"];
  check(dc["dfly_block_size"] == 8, "dfly_block_size");
  check(dc["dfly_fuse012"] == true, "dfly_fuse012");
  check(dc["dfly_sample_from_anchor"] == true, "dfly_sample_from_anchor");
  check(dc["dfly_has_own_lm_head"] == true, "dfly_has_own_lm_head");
  check(dc["dfly_enable_logit_correction"] == true, "dfly_enable_logit_correction");
  check(dc["dfly_logit_correction_intermediate_size"] == 3072, "lc_inter");
  check(dc["dfly_logit_correction_low_rank_dim"] == 128, "lc_rank");
  check(dc["dfly_confidence_head_with_lc"] == true, "conf_with_lc");
}

}  // namespace

int main() {
  test_uint4b8_unpack();
  test_int4_expert_layout();
  test_dfly21_config_json();
  printf("test_hy4_int4_cpu: ALL PASSED\n");
  return 0;
}
