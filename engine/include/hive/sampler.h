// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// hived host sampler — moved verbatim from engine/src/hived.cpp (the CPU test tests/test_sampler_cpu.cpp measures the
//   distributions of these same functions).
//   Rule: temperature (≤ 0 = argmax) → top_k → top_p → min_p → multinomial over the remaining mass. sample_cands applies the
//   same rule within the top NC candidates picked by the GPU (values, indices + row max and Σexp with temperature applied), and
//   falls back to the full-logit path (sample) when the candidate mass falls short of top_p or top_k > NC — both paths have the
//   same distribution (tested).
//   request_seed: the request's seed (integer ≠ 0 = that value · 0 or absent = a different seed per request).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "hive/clock.h"

namespace hive {
namespace sampling {

// Orders (prob, token) pairs by descending probability.
struct ByProbDesc {
  template <class P> bool operator()(const P& a, const P& b) const { return a.first > b.first; }
};

// Common small top-k case. ByProbDesc leaves ties unordered. If even one
// tie touches the selected prefix, use the original sort on the untouched
// input so fixed-seed sampling keeps exactly the same order.
inline void sort_candidate_prefix(std::vector<std::pair<float, int>>& p, int count) {
  constexpr int limit = 64;
  if (count > 0 && count <= limit && p.size() >= 256) {
    std::pair<float, int> best[limit + 1];
    std::partial_sort_copy(p.begin(), p.end(), best, best + count + 1, ByProbDesc{});
    bool unique = true;
    for (int i = 0; i < count; ++i) unique &= best[i].first > best[i + 1].first;
    if (unique) {
      std::copy_n(best, count, p.begin());
      return;
    }
  }
  std::sort(p.begin(), p.end(), ByProbDesc{});
}

// Host sampling: temperature → top_k → top_p → min_p → multinomial
inline int32_t sample(const float* logits, int V, float temperature, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
  if (V <= 0 || !logits) return 0;
  if (temperature <= 0.f) return (int32_t)(std::max_element(logits, logits + V) - logits);
  float mx = -INFINITY;
  for (int i = 0; i < V; ++i) mx = std::max(mx, logits[i]);
  // No nucleus and no top-k (top_p ≥ 1 or unset, top_k ≤ 0): the remaining rule needs no ordering — min_p keeps p_i ≥ min_p·p_max, i.e.
  //   e_i = exp((l_i − max)/T) ≥ min_p (e_max = 1), and the multinomial draw over the kept mass is order-free. One pass instead of building and
  //   fully sorting 129K pairs: the 1024 candidates never reach the mass 1.0 that "no top_p" asks for, so that sort ran for every token.
  //   Measured 2026-10-24 (DeepSeek production deployment, a chat client sending temperature 1.0 · top_p 1.0 on every request, HIVE_PROFILE step-host):
  //   sampling one pending token cost 6.2–9.1 ms per plain step (pre, 0.05–0.53 ms on 10-13..17) and 7.8–16 ms per verify step (post, 0.5–0.6 ms)
  //   against a 17.3 ms forward. Same distribution (tests/test_sampler_cpu: "no truncation" cases); the token drawn for a given RNG state differs.
  if (top_k <= 0 && !(top_p > 0.f && top_p < 1.f)) {
    static thread_local std::vector<float> e;
    e.resize(V);
    double sum = 0;
    for (int i = 0; i < V; ++i) {
      const float x = expf((logits[i] - mx) / temperature);
      e[i] = (min_p > 0.f && x < min_p) ? 0.f : x;
      sum += e[i];
    }
    if (!(sum > 0)) return (int32_t)(std::max_element(logits, logits + V) - logits);
    std::uniform_real_distribution<double> U(0.0, sum);
    const double r = U(rng);
    double c = 0;
    int last = -1;
    for (int i = 0; i < V; ++i) if (e[i] > 0.f) { c += e[i]; last = i; if (r <= c) return i; }
    return last;
  }
  std::vector<std::pair<float, int>> p(V);
  double sum = 0;
  for (int i = 0; i < V; ++i) { float e = expf((logits[i] - mx) / temperature); p[i] = {e, i}; sum += e; }
  for (auto& x : p) x.first = (float)(x.first / sum);
  // Partial sort of the top candidates instead of a full sort (vocabulary 129K, ~10 ms per token): top_k of them if set, else 1024 (falls back to a full sort if their mass falls short of top_p)
  {
    int cand = top_k > 0 ? std::min(V, top_k) : std::min(V, 1024);
    std::partial_sort(p.begin(), p.begin() + cand, p.end(), ByProbDesc{});
    double mass = 0;
    for (int i = 0; i < cand; ++i) mass += p[i].first;
    const double need = (top_p > 0.f && top_p < 1.f) ? top_p : 1.0;
    if (top_k <= 0 && mass < need && cand < V) std::sort(p.begin(), p.end(), ByProbDesc{});
    else if (top_k <= 0) p.resize(cand);
    else p.resize(cand);
  }
  int keep = (int)p.size();
  if (top_k > 0) keep = std::min(keep, top_k);
  if (min_p > 0.f) { float thr = p[0].first * min_p; int k2 = 0; while (k2 < keep && p[k2].first >= thr) ++k2; keep = std::max(1, k2); }
  if (top_p > 0.f && top_p < 1.f) { double c = 0; int k2 = 0; while (k2 < keep) { c += p[k2].first; ++k2; if (c >= top_p) break; } keep = std::max(1, k2); }
  double tot = 0;
  for (int i = 0; i < keep; ++i) tot += p[i].first;
  std::uniform_real_distribution<double> U(0.0, tot);
  double r = U(rng), c = 0;
  for (int i = 0; i < keep; ++i) { c += p[i].first; if (r <= c) return p[i].second; }
  return p[keep - 1].second;
}
inline int32_t sample(const std::vector<float>& logits, float temperature, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
  return sample(logits.data(), (int)logits.size(), temperature, top_p, top_k, min_p, rng);
}

// Apply the same rule (temperature → top_k → top_p → min_p → multinomial) within the GPU-selected candidates (top NC values and
// indices + row max and Σexp). Removes the cost of the host partial sort over 129K (~1 ms per row, 6 rows for MTP verification).
// Falls back to the full-logit path when the candidate mass falls short of top_p or top_k > NC.
struct Cands {
  std::vector<int32_t> idx;
  std::vector<float> val;
  float mx = 0.f, sum = 1.f;
  int32_t argmax = -1;
  bool valid = false;
};
inline int32_t sample_cands(const Cands& c, const float* full_logits, int V, float temperature, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
  if (!full_logits) V = 0;
  if (!c.valid) return sample(full_logits, V, temperature, top_p, top_k, min_p, rng);
  if (temperature <= 0.f) return c.argmax;
  const int NC = (int)c.idx.size();
  if (top_k > NC) return sample(full_logits, V, temperature, top_p, top_k, min_p, rng);
  if (top_k <= 0 && !(top_p > 0.f && top_p < 1.f)) {
    // No nucleus: two stages over the GPU's numbers — e_i = exp((l_i − mx)·it) with mx, it and c.sum = Σ_V e_i the device computed for this row.
    //   Draw u in [0, c.sum): below the candidates' mass the token is a candidate (picked in candidate order); above it, a token outside the
    //   candidates, drawn in proportion to e_i over a host pass that skips the candidate indices (ascending — one merge pointer). Same distribution
    //   as the full order-free pass (sample) up to the fp32 sum; the full logits are only read with probability (c.sum − Σ cand)/c.sum.
    //   min_p (keep e_i ≥ min_p): if the smallest candidate is already below min_p every kept token is a candidate (they are the top NC), else
    //   the full pass. Measured 2026-10-24 (DeepSeek production deployment, temperature 1.0 · top_p 1.0, HIVE_PROFILE step-host): after the
    //   order-free full pass the verify steps still spent 2.27 ms per step sampling their rows (0.70 ms per row at V 129,280).
    const float it = 1.f / temperature;
    double ec = 0, emin = INFINITY;
    int nvalid = 0;
    for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { const double e = expf((c.val[i] - c.mx) * it); ec += e; emin = std::min(emin, e); ++nvalid; }
    const bool all_in = nvalid >= V;
    if (min_p > 0.f) {
      if (!(all_in || emin < (double)min_p)) return sample(full_logits, V, temperature, top_p, top_k, min_p, rng);
      double tot = 0;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { const double e = expf((c.val[i] - c.mx) * it); if (e >= (double)min_p) tot += e; }
      if (!(tot > 0)) return c.argmax;
      std::uniform_real_distribution<double> U(0.0, tot);
      const double r = U(rng);
      double cum = 0;
      int last = c.argmax;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { const double e = expf((c.val[i] - c.mx) * it); if (e < (double)min_p) continue; cum += e; last = c.idx[i]; if (r <= cum) return c.idx[i]; }
      return last;
    }
    if (!(ec > 0) || !std::isfinite(c.sum) || nvalid == 0) return sample(full_logits, V, temperature, top_p, top_k, min_p, rng);
    const double total = std::max((double)c.sum, ec);  // fp32 rounding can leave c.sum a hair below the candidates' own sum: no mass outside then
    std::uniform_real_distribution<double> U(0.0, total);
    const double u = U(rng);
    if (u < ec || all_in || V == 0) {
      double cum = 0;
      int last = c.argmax;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { cum += expf((c.val[i] - c.mx) * it); last = c.idx[i]; if (u <= cum) return c.idx[i]; }
      return last;
    }
    static thread_local std::vector<float> e;
    e.resize(V);
    double rest = 0;
    for (int i = 0, j = 0; i < V; ++i) {
      while (j < NC && (c.idx[j] < 0 || c.idx[j] < i)) ++j;
      const bool cand = j < NC && c.idx[j] == i;
      e[i] = cand ? 0.f : expf((full_logits[i] - c.mx) * it);
      rest += e[i];
    }
    if (!(rest > 0)) return c.argmax;
    std::uniform_real_distribution<double> U2(0.0, rest);
    const double r = U2(rng);
    double cum = 0;
    int last = -1;
    for (int i = 0; i < V; ++i) if (e[i] > 0.f) { cum += e[i]; last = i; if (r <= cum) return i; }
    return last >= 0 ? last : c.argmax;
  }
  std::vector<std::pair<float, int>> p;
  p.reserve(NC);
  const float it = 1.f / temperature;
  for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) p.push_back({(float)(expf((c.val[i] - c.mx) * it) / (double)c.sum), c.idx[i]});
  int cand = top_k > 0 ? std::min((int)p.size(), top_k) : (int)p.size();
  hive::sampling::sort_candidate_prefix(p, cand);
  double mass = 0;
  for (int i = 0; i < cand; ++i) mass += p[i].first;
  const double need = (top_p > 0.f && top_p < 1.f) ? top_p : 1.0;
  if (top_k <= 0 && mass < need) return sample(full_logits, V, temperature, top_p, top_k, min_p, rng);  // mass outside the candidates is needed — full path
  p.resize(cand);
  int keep = cand;
  if (min_p > 0.f) { float thr = p[0].first * min_p; int k2 = 0; while (k2 < keep && p[k2].first >= thr) ++k2; keep = std::max(1, k2); }
  if (top_p > 0.f && top_p < 1.f) { double cum = 0; int k2 = 0; while (k2 < keep) { cum += p[k2].first; ++k2; if (cum >= top_p) break; } keep = std::max(1, k2); }
  double tot = 0;
  for (int i = 0; i < keep; ++i) tot += p[i].first;
  std::uniform_real_distribution<double> U(0.0, tot);
  double r = U(rng), cum = 0;
  for (int i = 0; i < keep; ++i) { cum += p[i].first; if (r <= cum) return p[i].second; }
  return p[keep - 1].second;
}
inline int32_t sample_cands(const Cands& c, const std::vector<float>& full_logits, float temperature, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
  return sample_cands(c, full_logits.data(), (int)full_logits.size(), temperature, top_p, top_k, min_p, rng);
}
// Seed: a seed derived only from the clock (`seed ? seed : (uint64_t)now_ms()`) gave requests received in the same millisecond
//   (batched prefill admit_batch accepts several requests in one loop) the same seed = the same random stream — parallel
//   requests without a seed and with the same prompt produced the same answer (the server sends an unspecified seed as 0).
//   For 0, mix a per-process random value (one random_device draw) ⊕ the request counter ⊕ nanoseconds with splitmix64.
//   A non-zero seed is used as is (for reproducibility).
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline uint64_t request_seed(int64_t seed) {
  if (seed != 0) return (uint64_t)seed;
  static const uint64_t base = [] { std::random_device rd; return ((uint64_t)rd() << 32) ^ (uint64_t)rd(); }();
  static std::atomic<uint64_t> counter{0};
  const uint64_t ns = (uint64_t)hive::SteadyClock::now().time_since_epoch().count();
  return splitmix64(base ^ splitmix64(counter.fetch_add(1, std::memory_order_relaxed) + 1) ^ ns);
}

}  // namespace sampling
}  // namespace hive
