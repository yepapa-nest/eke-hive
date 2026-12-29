// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// presence_penalty & frequency_penalty (OpenAI semantics): for every token t that has appeared c >= 1 times in this response,
//   its logit is shifted by -(presence_penalty + frequency_penalty * c) before the request's temperature / top_k / top_p / min_p rule.
//   Applied at every sampled row (the step's row and each speculative verify row — drafts accepted before row i count as emitted).
//   Host path: exact over GPU candidate snapshots (+ full row when needed). Device path: sparse penalty batch (GpuBatch) applied directly
//   to device logits before device candidate extraction so full-vocab D2H copies stay off and sampled speculative drafts stay active.
// No CUDA (tests/test_presence_cpu.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "hive/sampler.h"

namespace hive::presence {

struct State {
  float pp = 0.f;                  // presence_penalty (0 = off)
  float fp = 0.f;                  // frequency_penalty (0 = off)
  std::vector<uint32_t> counts;    // [vocab] per-token occurrence count in this response
  std::vector<int32_t> seen;       // distinct emitted token ids
  void feed(int32_t t, int V) {
    if ((pp == 0.f && fp == 0.f) || t < 0 || t >= V) return;
    if (counts.empty()) counts.assign((size_t)V, 0);
    if (counts[t] == 0) seen.push_back(t);
    ++counts[t];
  }
  bool enabled() const { return pp != 0.f || fp != 0.f; }
  bool active() const { return enabled() && !seen.empty(); }
  float penalty_for(uint32_t c) const { return c > 0 ? pp + fp * (float)c : 0.f; }
  float token_penalty(int32_t t) const {
    return (t >= 0 && (size_t)t < counts.size()) ? penalty_for(counts[t]) : 0.f;
  }
};

// Packed sparse penalty batch for device-side logit subtraction (zero full-vocab D2H copy).
struct GpuSeq {
  int32_t row_begin = 0;
  int32_t row_end = 0;
  int32_t off = 0;
  int32_t count = 0;
};

struct GpuBatch {
  std::vector<GpuSeq> seqs;
  std::vector<int32_t> base_ids;
  std::vector<float> base_deltas;
  std::vector<int32_t> extra_rows;
  std::vector<int32_t> extra_toks;
  std::vector<float> extra_deltas;
  bool empty() const { return seqs.empty() && extra_rows.empty(); }
  void clear() {
    seqs.clear();
    base_ids.clear();
    base_deltas.clear();
    extra_rows.clear();
    extra_toks.clear();
    extra_deltas.clear();
  }
};

// Append one sequence's rows [row_begin, row_begin + row_count) to a device penalty batch.
// For speculative verify (row_count == n_drafts + 1), row i (i >= 1) adds the exact incremental penalty of drafts[0..i-1].
inline void append_seq_rows(GpuBatch& b, const State& P, int V, int row_begin, int row_count,
                            const int32_t* drafts = nullptr, int n_drafts = 0) {
  if (!P.enabled() || row_count <= 0) return;
  if (!P.seen.empty()) {
    const int32_t off = (int32_t)b.base_ids.size();
    for (int32_t t : P.seen) {
      if (t < 0 || t >= V) continue;
      const float d = P.penalty_for(P.counts[t]);
      if (d != 0.f) {
        b.base_ids.push_back(t);
        b.base_deltas.push_back(d);
      }
    }
    const int32_t cnt = (int32_t)b.base_ids.size() - off;
    if (cnt > 0) b.seqs.push_back({row_begin, row_begin + row_count, off, cnt});
  }
  if (drafts && n_drafts > 0 && row_count > 1) {
    // Small per-prefix dedup (n_drafts is typically <= 8..31) on the stack so each (row, tok) receives one race-free subtraction with zero heap allocs.
    const int lim = std::min(row_count - 1, n_drafts);
    int32_t utoks_stk[32];
    uint32_t ucnts_stk[32];
    static thread_local std::vector<int32_t> utoks_big;
    static thread_local std::vector<uint32_t> ucnts_big;
    int32_t* utoks = utoks_stk;
    uint32_t* ucnts = ucnts_stk;
    if (lim > 32) {
      utoks_big.resize((size_t)lim);
      ucnts_big.resize((size_t)lim);
      utoks = utoks_big.data();
      ucnts = ucnts_big.data();
    }
    for (int i = 1; i <= lim; ++i) {
      int nu = 0;
      for (int j = 0; j < i; ++j) {
        const int32_t t = drafts[j];
        if (t < 0 || t >= V) continue;
        int pos = 0;
        for (; pos < nu; ++pos) if (utoks[pos] == t) break;
        if (pos == nu) { utoks[nu] = t; ucnts[nu] = 1; ++nu; }
        else ++ucnts[pos];
      }
      for (int u = 0; u < nu; ++u) {
        const int32_t t = utoks[u];
        const uint32_t base_c = (size_t)t < P.counts.size() ? P.counts[t] : 0u;
        const float d = (base_c == 0u ? P.pp : 0.f) + P.fp * (float)ucnts[u];
        if (d != 0.f) {
          b.extra_rows.push_back(row_begin + i);
          b.extra_toks.push_back(t);
          b.extra_deltas.push_back(d);
        }
      }
    }
  }
}

// The request's rule over the penalized row. c: the GPU candidates (may be invalid); full: the full row (may be empty for greedy rows —
//   then the candidates decide). full is modified and restored in place.
inline int32_t sample(const sampling::Cands& c, float* full, int V, const State& P, float temperature, float top_p, int top_k, float min_p,
                      std::mt19937_64& rng) {
  if (!full) V = 0;
  // shift the full row (restored below, bit for bit)
  static thread_local std::vector<float> keep;
  keep.clear();
  if (V > 0) {
    keep.reserve(P.seen.size());
    for (int32_t t : P.seen) {
      keep.push_back(full[t]);
      full[t] -= P.penalty_for(P.counts[t]);
    }
  }
  auto restore = [&] { if (V > 0) for (size_t i = 0; i < P.seen.size(); ++i) full[P.seen[i]] = keep[i]; };
  int32_t out;
  if (!c.valid) {
    out = sampling::sample(full, V, temperature, top_p, top_k, min_p, rng);
    restore();
    return out;
  }
  static thread_local sampling::Cands a;
  a.idx = c.idx;
  a.val = c.val;
  a.mx = c.mx;
  a.sum = c.sum;
  a.argmax = c.argmax;
  a.valid = c.valid;
  const int NC = (int)a.idx.size();
  float vmin = INFINITY;
  for (int i = 0; i < NC; ++i) if (a.idx[i] >= 0) vmin = std::min(vmin, c.val[i]);
  bool need_full = false;
  const float it = temperature > 0.f ? 1.f / temperature : 1.f;
  double dsum = 0;
  for (int i = 0; i < NC; ++i) {
    const float pen = P.token_penalty(a.idx[i]);
    if (pen != 0.f) {
      dsum += std::exp(((double)c.val[i] - c.mx) * it) * (1.0 - std::exp(-(double)pen * it));
      a.val[i] -= pen;
    }
  }
  // seen tokens outside the candidates: their Σexp share (full row) and, for a negative penalty, whether one now beats the smallest candidate
  if (V > 0) {
    static thread_local std::vector<int32_t> ci;
    ci.clear();
    ci.reserve((size_t)NC);
    for (int i = 0; i < NC; ++i) if (a.idx[i] >= 0) ci.push_back(a.idx[i]);
    std::sort(ci.begin(), ci.end());
    for (size_t k = 0; k < P.seen.size(); ++k) {
      const int32_t t = P.seen[k];
      if (std::binary_search(ci.begin(), ci.end(), t)) continue;
      const float pen = P.penalty_for(P.counts[t]);
      if (pen == 0.f) continue;
      dsum += std::exp(((double)keep[k] - c.mx) * it) * (1.0 - std::exp(-(double)pen * it));
      if (pen < 0.f && full[t] > vmin) need_full = true;
    }
  }
  a.sum = (float)std::max(1e-30, (double)c.sum - dsum);
  // greedy winner among the shifted candidates; when it fell below the smallest unshifted candidate a token outside could win
  int best = -1;
  for (int i = 0; i < NC; ++i) if (a.idx[i] >= 0 && (best < 0 || a.val[i] > a.val[best])) best = i;
  if (best >= 0) a.argmax = a.idx[best];
  if (best < 0 || a.val[best] < vmin) need_full = V > 0;
  if (need_full) {
    out = sampling::sample(full, V, temperature, top_p, top_k, min_p, rng);
  } else {
    out = sampling::sample_cands(a, full, V, temperature, top_p, top_k, min_p, rng);
  }
  restore();
  return out;
}
inline int32_t sample(const sampling::Cands& c, std::vector<float>& full, const State& P, float temperature, float top_p, int top_k, float min_p,
                      std::mt19937_64& rng) {
  return sample(c, full.empty() ? nullptr : full.data(), (int)full.size(), P, temperature, top_p, top_k, min_p, rng);
}

}  // namespace hive::presence
