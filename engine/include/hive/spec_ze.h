// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Exact lossless Zero-Entropy (ZE) speculative sampling via deterministic Exponential Racing (Gumbel-Max).
// Each candidate token `t` at `(seed, abs_pos)` receives a bijective uniform u_t in (2^-53, 1.0) from SplitMix64
// and wins with the largest score log(u_t) / p_t. Because argmax_t (log(u_t) / p_t) = argmin_t (-log(u_t) / p_t)
// and -log(u_t) / p_t ~ Exp(p_t), P(winner = t) = p_t / sum_j p_j = p_t identically, independent of any draft tree.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "hive/spec_sample.h"

namespace hive::ze {

inline std::atomic<int>& override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline bool enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_TREE_ZE");
    return (v && *v && std::strcmp(v, "0") != 0);
  }();
  const int ov = override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

inline float default_beta() {
  static const float b = [] {
    const char* v = std::getenv("HIVE_TREE_ZE_BETA");
    if (v && *v) return std::clamp((float)std::atof(v), 0.05f, 8.0f);
    return 0.25f;
  }();
  return b;
}

inline uint64_t splitmix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Deterministic uniform in (2^-53, 1.0) for (seed, abs_pos, token_id).
// LSB of the 53-bit mantissa is forced to 1 so u > 0 and log(u) is always finite.
inline double exp_race_u(uint64_t seed, int64_t abs_pos, uint64_t token_id) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
  z = splitmix64(z ^ (uint64_t)abs_pos);
  z = splitmix64(z + 0x9E3779B97F4A7C15ULL + token_id);
  return (double)((z >> 11) | 1ULL) * (1.0 / (double)(1ULL << 53));
}

inline double exp_race_score(uint64_t seed, int64_t abs_pos, uint64_t token_id, double p) {
  if (!(p > 0.0)) return -std::numeric_limits<double>::infinity();
  return std::log(exp_race_u(seed, abs_pos, token_id)) / p;
}

// Exact exponential-race winner over a target Dist `p`.
// Sparse Dist: O(|kept|) exact scan. Dense Dist: exact scan over full logits via ensure_row().
template <class EnsureRow>
inline int32_t exp_race_draw_lazy(hive::spec::Dist& p, uint64_t seed, int64_t abs_pos, EnsureRow&& ensure_row) {
  if (!p.valid()) return p.argmax;
  if (!p.dense) {
    int32_t best_id = p.kept[0].first;
    double best_sc = -std::numeric_limits<double>::infinity();
    const double inv_tot = 1.0 / p.total;
    for (const auto& kv : p.kept) {
      const double prob = (double)kv.second * inv_tot;
      const double sc = exp_race_score(seed, abs_pos, (uint64_t)kv.first, prob);
      if (sc > best_sc) {
        best_sc = sc;
        best_id = kv.first;
      }
    }
    return best_id;
  }
  const float* l = p.logits();
  if (!l) {
    l = ensure_row();
    if (l) p.row = l;
  }
  if (!l || p.V <= 0) return p.argmax;
  int32_t best_id = p.argmax >= 0 ? p.argmax : 0;
  double best_sc = -std::numeric_limits<double>::infinity();
  const double inv_tot = 1.0 / p.total;
  for (int i = 0; i < p.V; ++i) {
    const double e = p.e_dense(i);
    if (!(e > 0.0)) continue;
    const double sc = exp_race_score(seed, abs_pos, (uint64_t)i, e * inv_tot);
    if (sc > best_sc) {
      best_sc = sc;
      best_id = i;
    }
  }
  return best_id;
}

// Compute LSE-normalized ZE log-weights for a draft row at `abs_pos`:
//   raw[k] = (beta / q[k]) * log(u(seed, abs_pos, ids[k]))  (<= 0)
//   out_lw[k] = raw[k] - logsumexp(raw)  (<= 0)
// Higher out_lw[k] indicates a candidate much more likely to win the target exponential race.
inline void row_log_weights(const int32_t* ids, const float* q, int n,
                            uint64_t seed, int64_t abs_pos, float beta, float* out_lw) {
  double raw[32];
  double mx = -std::numeric_limits<double>::infinity();
  int valid = 0;
  const int lim = std::min(n, 32);
  for (int k = 0; k < lim; ++k) {
    if (!(q[k] > 1e-9f) || ids[k] < 0) {
      raw[k] = -std::numeric_limits<double>::infinity();
      out_lw[k] = -std::numeric_limits<float>::infinity();
      continue;
    }
    const double u = exp_race_u(seed, abs_pos, (uint64_t)ids[k]);
    const double lw = ((double)beta / (double)q[k]) * std::log(u);
    raw[k] = lw;
    if (lw > mx) mx = lw;
    ++valid;
  }
  if (valid == 0 || !std::isfinite(mx)) {
    for (int k = 0; k < lim; ++k) out_lw[k] = -std::numeric_limits<float>::infinity();
    return;
  }
  double sum_e = 0.0;
  for (int k = 0; k < lim; ++k) {
    if (std::isfinite(raw[k])) sum_e += std::exp(raw[k] - mx);
  }
  const double lse = mx + std::log(std::max(sum_e, 1e-300));
  for (int k = 0; k < lim; ++k) {
    out_lw[k] = std::isfinite(raw[k]) ? (float)(raw[k] - lse) : -std::numeric_limits<float>::infinity();
  }
}

}  // namespace hive::ze
