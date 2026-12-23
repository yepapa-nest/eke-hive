// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// DForkTree (arXiv:2611.12356) fork-aware trigram PMI rescoring for lossless speculative draft trees.
// Proposal-only: adjusts draft branch priority using an offline binary GPMI v1 n-gram table; target verification
// remains 100% lossless. Zero runtime allocations after load.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace hive::pmi {

inline std::atomic<int>& override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline uint64_t splitmix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

inline uint64_t hash_pair(uint32_t a, uint32_t b) {
  return splitmix64(((uint64_t)a << 32) | (uint64_t)b);
}

inline uint64_t hash_triple(uint32_t a, uint32_t b, uint32_t c) {
  uint64_t z = splitmix64((uint64_t)a + 0x9E3779B97F4A7C15ULL);
  z = splitmix64(z ^ ((uint64_t)b + 0x9E3779B97F4A7C15ULL));
  z = splitmix64(z + (uint64_t)c + 0x9E3779B97F4A7C15ULL);
  return z;
}

struct PmiTable {
  static constexpr uint32_t kVersion = 1;
  static constexpr size_t kHeaderBytes = 64;
  static constexpr uint64_t kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
  static constexpr double kBeta2 = 20.0;
  static constexpr double kBeta3 = 60.0;
  static constexpr float kClip = 10.0f;

  uint32_t vocab = 0;
  uint32_t cap2 = 0;
  uint32_t cap_ab = 0;
  uint32_t cap3 = 0;
  float lambda_spine = 0.3f;
  float lambda_branch = 0.6f;

  std::vector<uint64_t> storage;
  const double* log_p1 = nullptr;
  const uint64_t* prev_cnt = nullptr;
  const uint64_t* keys2 = nullptr;
  const uint64_t* vals2 = nullptr;
  const uint64_t* keys_ab = nullptr;
  const uint64_t* vals_ab = nullptr;
  const uint64_t* keys3 = nullptr;
  const uint64_t* vals3 = nullptr;

  bool valid() const { return vocab > 0 && log_p1 != nullptr; }

  static uint64_t probe(const uint64_t* keys, const uint64_t* vals, uint32_t cap, uint64_t key) {
    if (cap == 0 || !keys || key == kEmptyKey) return 0;
    const uint32_t mask = cap - 1;
    uint32_t idx = (uint32_t)(key & mask);
    for (uint32_t step = 0; step < cap; ++step) {
      const uint64_t k = keys[idx];
      if (k == kEmptyKey) return 0;
      if (k == key) return vals[idx];
      idx = (idx + 1) & mask;
    }
    return 0;
  }

  bool load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[kHeaderBytes];
    if (std::fread(hdr, 1, kHeaderBytes, f) != kHeaderBytes) {
      std::fclose(f);
      return false;
    }
    if (std::memcmp(hdr, "GPMI", 4) != 0) {
      std::fclose(f);
      return false;
    }
    auto rd32 = [&](size_t off) {
      uint32_t v = 0;
      std::memcpy(&v, hdr + off, 4);
      return v;
    };
    auto rd64 = [&](size_t off) {
      uint64_t v = 0;
      std::memcpy(&v, hdr + off, 8);
      return v;
    };
    const uint32_t ver = rd32(4);
    const uint32_t v = rd32(8);
    const uint32_t c2 = rd32(12);
    const uint32_t cab = rd32(16);
    const uint32_t c3 = rd32(20);
    const uint64_t exp_st = rd64(24);
    const auto is_pow2_or_0 = [](uint32_t x) { return x == 0 || (x & (x - 1)) == 0; };
    if (ver != kVersion || v == 0 || !is_pow2_or_0(c2) || !is_pow2_or_0(cab) || !is_pow2_or_0(c3)) {
      std::fclose(f);
      return false;
    }
    const uint64_t need = 2ULL * v + 2ULL * c2 + 2ULL * cab + 2ULL * c3;
    if (exp_st != need || need > (1ULL << 29)) {
      std::fclose(f);
      return false;
    }
    std::vector<uint64_t> buf((size_t)need);
    if (std::fread(buf.data(), sizeof(uint64_t), (size_t)need, f) != (size_t)need) {
      std::fclose(f);
      return false;
    }
    std::fclose(f);
    vocab = v;
    cap2 = c2;
    cap_ab = cab;
    cap3 = c3;
    storage = std::move(buf);
    uint64_t* p = storage.data();
    log_p1 = reinterpret_cast<const double*>(p);
    p += vocab;
    prev_cnt = p;
    p += vocab;
    keys2 = p;
    p += cap2;
    vals2 = p;
    p += cap2;
    keys_ab = p;
    p += cap_ab;
    vals_ab = p;
    p += cap_ab;
    keys3 = p;
    p += cap3;
    vals3 = p;
    return true;
  }

  // Smoothed pointwise mutual information log(P(c | a, b) / P(c)) with MacKay-Peto backoff.
  float score(int32_t a, int32_t b, int32_t c) const {
    if (!valid() || c < 0 || (uint32_t)c >= vocab) return 0.f;
    const double lp1 = log_p1[c];
    const double p1 = std::exp(lp1);
    double p_cond = p1;
    if (b >= 0 && (uint32_t)b < vocab) {
      const uint64_t nb = prev_cnt[b];
      if (nb > 0) {
        const uint64_t cbc = probe(keys2, vals2, cap2, hash_pair((uint32_t)b, (uint32_t)c));
        p_cond = ((double)cbc + kBeta2 * p1) / ((double)nb + kBeta2);
      }
      if (a >= 0 && (uint32_t)a < vocab && cap_ab > 0 && cap3 > 0) {
        const uint64_t nab = probe(keys_ab, vals_ab, cap_ab, hash_pair((uint32_t)a, (uint32_t)b));
        if (nab > 0) {
          const uint64_t cabc = probe(keys3, vals3, cap3, hash_triple((uint32_t)a, (uint32_t)b, (uint32_t)c));
          p_cond = ((double)cabc + kBeta3 * p_cond) / ((double)nab + kBeta3);
        }
      }
    }
    const float val = (float)(std::log(std::max(p_cond, 1e-18)) - lp1);
    return std::clamp(val, -kClip, kClip);
  }

  // Rescore a normalized draft probability row `probs[0..n-1]` in place (proposal-only).
  void rescore_row(const int32_t* ids, float* probs, int n, int32_t prev2, int32_t prev1, bool on_spine) const {
    if (!valid() || n <= 1 || prev1 < 0) return;
    const float lam = on_spine ? lambda_spine : lambda_branch;
    if (!(lam > 0.f)) return;
    double w[32];
    double sum = 0.0;
    const int lim = std::min(n, 32);
    for (int i = 0; i < lim; ++i) {
      if (!(probs[i] > 0.f)) {
        w[i] = 0.0;
        continue;
      }
      const float bonus = lam * score(prev2, prev1, ids[i]);
      w[i] = (double)probs[i] * std::exp((double)bonus);
      sum += w[i];
    }
    if (!(sum > 0.0)) return;
    const double inv = 1.0 / sum;
    for (int i = 0; i < lim; ++i) probs[i] = (float)(w[i] * inv);
  }
};

inline const PmiTable* active_table() {
  const int ov = override_flag().load(std::memory_order_relaxed);
  if (ov == 0) return nullptr;
  static const std::unique_ptr<PmiTable> tbl = []() -> std::unique_ptr<PmiTable> {
    const char* path = std::getenv("HIVE_GLIMMER_PMI_PATH");
    if (!path || !*path) return nullptr;
    auto t = std::make_unique<PmiTable>();
    if (!t->load(path)) {
      fprintf(stderr, "[pmi] failed to load %s\n", path);
      return nullptr;
    }
    const char* ls = std::getenv("HIVE_GLIMMER_PMI_LAMBDA_SPINE");
    if (ls && *ls) t->lambda_spine = std::clamp((float)std::atof(ls), 0.f, 2.f);
    const char* lb = std::getenv("HIVE_GLIMMER_PMI_LAMBDA_BRANCH");
    if (lb && *lb) t->lambda_branch = std::clamp((float)std::atof(lb), 0.f, 2.f);
    fprintf(stderr, "[pmi] loaded %s (vocab=%u cap2=%u cap3=%u lambda=%.2f/%.2f)\n",
            path, t->vocab, t->cap2, t->cap3, t->lambda_spine, t->lambda_branch);
    return t;
  }();
  return tbl.get();
}

}  // namespace hive::pmi
