// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Speculative sampling at temperature > 0 (HIVE_MTP_SAMPLE_DRAFTS) — the draft distribution and the acceptance rule.
//   Before: a draft was the draft head's argmax and was accepted when the target row's sample equalled it, so at temperature T a draft survived
//   with probability p_T(argmax q) — the target's own probability of that one token (production 2026-11-04, DeepSeek: thinking requests at T 1
//   accepted 73 % of their drafts, chat requests 82 %). Here the draft is drawn from the draft head's distribution q (the request's temperature,
//   top_k, top_p and min_p applied — the rule of hive/sampler.h) and verified with the standard rule (Leviathan et al. 2023; Chen et al. 2023):
//   x ~ q is accepted with probability min(1, p(x) / q(x)); on a rejection the emitted token is drawn from norm(max(0, p − q)); when every
//   draft is accepted the last row's sample is the bonus. The emitted tokens follow the target distribution p exactly, whatever q is
//   (tests/test_sampler_cpu.cpp (6)), and a draft survives with probability Σ_x min(p(x), q(x)) ≥ p(argmax q) whenever q is at least as
//   peaked as p at its argmax — the usual case for a draft head trained on the same model.
//   Dist is exactly the distribution hive/sampler.h draws from (temperature → top_k → top_p → min_p): sparse = the kept tokens with their
//   normalised probabilities (nucleus or top_k, at most 1024 — the candidates — or the full sort fallback), dense = every token (no top_k and no
//   nucleus: the order-free rule), read lazily from the logits row so that building p for a verify row costs no vocabulary pass; only a rejection
//   pays one (the correction sample paid the same before).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "hive/sampler.h"

namespace hive {
namespace spec {

using hive::sampling::ByProbDesc;
using hive::sampling::Cands;

struct Dist {
  bool dense = false;
  // sparse: kept (token, probability) sorted by token id; total = Σ probability (the kept mass before renormalisation)
  std::vector<std::pair<int32_t, float>> kept;
  double total = 0;
  // dense: e(t) = exp((l_t − mx)·it), 0 when min_p > 0 and e(t) < min_p (e_max = 1); probability = e(t) / total
  const float* row = nullptr;   // non-owning: a verify row lives for the step
  std::vector<float> own;       // owning copy (draft rows — the device buffer is reused by the next draft)
  int V = 0;
  float mx = 0.f, it = 1.f, min_p = 0.f;
  Cands cands;                  // the device candidates of a dense row — the fast path of draw()
  double cands_mass = 0.0;      // cached Σ exp((val - mx)*it) over cands when dense && min_p <= 0
  int cands_nvalid = 0;
  bool cands_asc = false;       // true when cands.idx[0..cands_nvalid-1] is strictly ascending
  int32_t argmax = -1;

  const float* logits() const { return own.empty() ? row : own.data(); }
  bool valid() const { return total > 0 && (dense ? V > 0 && (logits() != nullptr || (cands.valid && min_p <= 0.f)) : !kept.empty()); }
  void take_copy() { if (dense && own.empty() && row) { own.assign(row, row + V); row = nullptr; } }
  double e_dense(int32_t t) const {
    const float x = expf((logits()[t] - mx) * it);
    return (min_p > 0.f && x < min_p) ? 0.0 : (double)x;
  }
  bool cand_prob(int32_t t, double& out_p) const {
    if (!dense || !cands.valid || min_p > 0.f || t < 0 || t >= V) return false;
    if (cands_asc) {
      const auto b = cands.idx.begin();
      const auto itr = std::lower_bound(b, b + cands_nvalid, t);
      if (itr != b + cands_nvalid && *itr == t) {
        const size_t idx = (size_t)(itr - b);
        out_p = (double)expf((cands.val[idx] - mx) * it) / total;
        return true;
      }
      return false;
    }
    const int n = (int)cands.idx.size();
    for (int i = 0; i < n; ++i) {
      if (cands.idx[i] == t) {
        out_p = (double)expf((cands.val[i] - mx) * it) / total;
        return true;
      }
    }
    return false;
  }
  double prob(int32_t t) const {
    if (!valid()) return 0.0;
    if (dense) {
      if (t < 0 || t >= V) return 0.0;
      double cp = 0.0;
      if (cand_prob(t, cp)) return cp;
      return logits() ? e_dense(t) / total : 0.0;
    }
    const auto itr = std::lower_bound(kept.begin(), kept.end(), t, [](const std::pair<int32_t, float>& a, int32_t b) { return a.first < b; });
    return (itr != kept.end() && itr->first == t) ? itr->second / total : 0.0;
  }
  template <class EnsureRow>
  double prob_lazy(int32_t t, EnsureRow&& ensure_row) {
    if (!valid()) return 0.0;
    if (!dense) return prob(t);
    if (t < 0 || t >= V) return 0.0;
    double cp = 0.0;
    if (cand_prob(t, cp)) return cp;
    if (!logits()) {
      const float* r = ensure_row();
      if (r) row = r;
    }
    return logits() ? e_dense(t) / total : 0.0;
  }
};

namespace detail {
inline void finish_sparse(Dist& d, std::vector<std::pair<float, int>>& p, int keep) {
  d.dense = false;
  d.kept.clear();
  d.kept.reserve(keep);
  d.total = 0;
  d.argmax = keep > 0 ? p[0].second : -1;
  for (int i = 0; i < keep; ++i) { d.kept.push_back({(int32_t)p[i].second, p[i].first}); d.total += p[i].first; }
  std::sort(d.kept.begin(), d.kept.end(), [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) { return a.first < b.first; });
}
// min_p then top_p cuts over p (descending), as sampling::sample / sample_cands apply them
inline int cut(const std::vector<std::pair<float, int>>& p, int keep, float top_p, float min_p) {
  if (min_p > 0.f) { const float thr = p[0].first * min_p; int k2 = 0; while (k2 < keep && p[k2].first >= thr) ++k2; keep = std::max(1, k2); }
  if (top_p > 0.f && top_p < 1.f) { double c = 0; int k2 = 0; while (k2 < keep) { c += p[k2].first; ++k2; if (c >= top_p) break; } keep = std::max(1, k2); }
  return keep;
}
}  // namespace detail

// The distribution sampling::sample(logits, T, top_p, top_k, min_p) draws from (T > 0). Dense rows reference `logits` (not copied).
inline Dist dist_full(const float* logits, int V, float temperature, float top_p, int top_k, float min_p) {
  using hive::sampling::TopItem;
  using hive::sampling::top_better;
  using hive::sampling::top_scan_array;
  Dist d;
  d.V = V; d.min_p = min_p;
  if (!(temperature > 0.f) || V <= 0 || !logits) return d;
  d.it = 1.f / temperature;
  float mx = -INFINITY;
  int32_t arg = -1;
  for (int i = 0; i < V; ++i) if (logits[i] > mx) { mx = logits[i]; arg = i; }
  d.mx = mx;
  if (top_k <= 0 && !(top_p > 0.f && top_p < 1.f)) {   // order-free rule: every token with e ≥ min_p
    d.dense = true; d.row = logits;
    double sum = 0;
    for (int i = 0; i < V; ++i) {
      const float x = expf((logits[i] - mx) * d.it);
      if (!(min_p > 0.f && x < min_p)) sum += x;
    }
    d.total = sum; d.argmax = arg;
    return d;
  }
  static thread_local std::vector<std::pair<float, int>> p;
  if (std::isfinite(mx) && top_k > 0 && !(top_p > 0.f && top_p < 1.f) && top_k <= 1024 && V > top_k * 2) {
    const int cand = std::min(V, top_k);
    TopItem h[1024];
    top_scan_array(logits, V, h, cand);
    std::sort(h, h + cand, top_better);
    p.resize(cand);
    for (int i = 0; i < cand; ++i) p[i] = {expf((h[i].v - mx) * d.it), h[i].id};
  } else {
    const int cand = top_k > 0 ? std::min(V, top_k) : std::min(V, 1024);
    if (std::isfinite(mx) && cand > 0 && cand <= 1024 && V > cand * 2) {
      static thread_local std::vector<float> e_buf;
      e_buf.resize(V);
      double esum = 0;
      for (int i = 0; i < V; ++i) {
        const float ev = expf((logits[i] - mx) * d.it);
        e_buf[i] = ev;
        esum += ev;
      }
      TopItem h[1024];
      top_scan_array(e_buf.data(), V, h, cand);
      std::sort(h, h + cand, top_better);
      p.resize(cand);
      double mass = 0;
      for (int i = 0; i < cand; ++i) {
        const float pr = (float)(h[i].v / esum);
        p[i] = {pr, h[i].id};
        mass += pr;
      }
      const double need = (top_p > 0.f && top_p < 1.f) ? top_p : 1.0;
      if (top_k <= 0 && cand < V && mass < need) {
        p.resize(V);
        for (int i = 0; i < V; ++i) p[i] = {(float)(e_buf[i] / esum), i};
        std::sort(p.begin(), p.end(), ByProbDesc{});
      }
    } else {
      p.resize(V);
      double sum = 0;
      for (int i = 0; i < V; ++i) { const float e = expf((logits[i] - mx) * d.it); p[i] = {e, i}; sum += e; }
      for (auto& x : p) x.first = (float)(x.first / sum);
      std::partial_sort(p.begin(), p.begin() + cand, p.end(), ByProbDesc{});
      double mass = 0;
      for (int i = 0; i < cand; ++i) mass += p[i].first;
      const double need = (top_p > 0.f && top_p < 1.f) ? top_p : 1.0;
      if (top_k <= 0 && mass < need && cand < V) std::sort(p.begin(), p.end(), ByProbDesc{});
      else p.resize(cand);
    }
  }
  int keep = (int)p.size();
  if (top_k > 0) keep = std::min(keep, top_k);
  keep = detail::cut(p, keep, top_p, min_p);
  detail::finish_sparse(d, p, keep);
  return d;
}

// The distribution sampling::sample_cands(c, logits, …) draws from: the same rule within the device candidates, falling back to dist_full
//   when the candidate mass falls short of top_p, top_k exceeds the candidates, or min_p needs the full row. A dense result references `logits`.
inline Dist dist_cands(const Cands& c, const float* logits, int V, float temperature, float top_p, int top_k, float min_p) {
  if (!c.valid || !(temperature > 0.f)) return dist_full(logits, V, temperature, top_p, top_k, min_p);
  const int NC = (int)c.idx.size();
  if (top_k > NC) return dist_full(logits, V, temperature, top_p, top_k, min_p);
  const float it = 1.f / temperature;
  if (top_k <= 0 && !(top_p > 0.f && top_p < 1.f)) {
    float ce[1024];
    const bool use_ce = (NC <= 1024);
    double ec = 0, emin = INFINITY;
    int nvalid = 0;
    bool asc = true;
    int32_t prev = -1;
    bool saw_neg = false;
    for (int i = 0; i < NC; ++i) {
      const int32_t id = c.idx[i];
      if (id >= 0) {
        const float ev = expf((c.val[i] - c.mx) * it);
        if (use_ce) ce[i] = ev;
        const double e = ev;
        ec += e;
        emin = std::min(emin, e);
        if (saw_neg || id <= prev) asc = false;
        prev = id;
        ++nvalid;
      } else {
        saw_neg = true;
      }
    }
    const bool all_in = nvalid >= V;
    if (min_p > 0.f) {
      if (!(all_in || emin < (double)min_p)) return dist_full(logits, V, temperature, top_p, top_k, min_p);
      static thread_local std::vector<std::pair<float, int>> p_mp;
      p_mp.clear();
      p_mp.reserve(nvalid);
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) {
        const float ev = use_ce ? ce[i] : expf((c.val[i] - c.mx) * it);
        if ((double)ev >= (double)min_p) p_mp.push_back({ev, c.idx[i]});
      }
      std::sort(p_mp.begin(), p_mp.end(), ByProbDesc{});
      Dist d; d.V = V; d.it = it; d.mx = c.mx; d.min_p = min_p;
      if (p_mp.empty()) return dist_full(logits, V, temperature, top_p, top_k, min_p);
      detail::finish_sparse(d, p_mp, (int)p_mp.size());
      return d;
    }
    if (!(ec > 0) || !std::isfinite(c.sum) || nvalid == 0) return dist_full(logits, V, temperature, top_p, top_k, min_p);
    Dist d;
    d.dense = true; d.row = logits; d.V = V; d.it = it; d.mx = c.mx; d.min_p = 0.f;
    d.total = std::max((double)c.sum, ec);   // sample_cands: fp32 rounding can leave c.sum a hair below the candidates' own sum
    d.cands = c; d.cands_mass = ec; d.cands_nvalid = nvalid; d.cands_asc = asc; d.argmax = c.argmax;
    return d;
  }
  static thread_local std::vector<std::pair<float, int>> p;
  p.clear();
  p.reserve(NC);
  for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) p.push_back({(float)(expf((c.val[i] - c.mx) * it) / (double)c.sum), c.idx[i]});
  int cand = top_k > 0 ? std::min((int)p.size(), top_k) : (int)p.size();
  cand = (top_k <= 0) ? hive::sampling::sort_nucleus_prefix(p, cand, top_p) : (hive::sampling::sort_candidate_prefix(p, cand), cand);
  double mass = 0;
  for (int i = 0; i < cand; ++i) mass += p[i].first;
  const double need = (top_p > 0.f && top_p < 1.f) ? top_p : 1.0;
  if (top_k <= 0 && mass < need) return dist_full(logits, V, temperature, top_p, top_k, min_p);  // mass outside the candidates is needed — full path
  if (cand <= 0) return dist_full(logits, V, temperature, top_p, top_k, min_p);
  p.resize(cand);
  const int keep = detail::cut(p, cand, top_p, min_p);
  Dist d; d.V = V; d.it = it; d.mx = c.mx; d.min_p = min_p;
  detail::finish_sparse(d, p, keep);
  return d;
}

// One token from the distribution. Dense: the two-stage draw of sample_cands (candidates first, the rest of the row only when the draw falls
//   outside their mass) or, without candidates, one order-free pass over the row.
inline int32_t draw(const Dist& d, std::mt19937_64& rng) {
  if (!d.valid()) return d.argmax;
  if (!d.dense) {
    std::uniform_real_distribution<double> U(0.0, d.total);
    const double r = U(rng);
    double c = 0;
    for (const auto& kv : d.kept) { c += kv.second; if (r <= c) return kv.first; }
    return d.kept.back().first;
  }
  const float* l = d.logits();
  const int V = d.V;
  if (d.cands.valid && d.min_p <= 0.f) {
    const Cands& c = d.cands;
    const int NC = (int)c.idx.size();
    double ec = d.cands_mass;
    int nvalid = d.cands_nvalid;
    if (!(ec > 0.0 && nvalid > 0)) {
      ec = 0;
      nvalid = 0;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { ec += expf((c.val[i] - d.mx) * d.it); ++nvalid; }
    }
    std::uniform_real_distribution<double> U(0.0, d.total);
    const double u = U(rng);
    if (u < ec || nvalid >= V) {
      double cum = 0;
      int32_t last = d.argmax;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { cum += expf((c.val[i] - d.mx) * d.it); last = c.idx[i]; if (u <= cum) return c.idx[i]; }
      return last;
    }
    static thread_local std::vector<float> e;
    e.resize(V);
    double rest = 0;
    for (int i = 0, j = 0; i < V; ++i) {
      while (j < NC && (c.idx[j] < 0 || c.idx[j] < i)) ++j;
      const bool cand = j < NC && c.idx[j] == i;
      e[i] = cand ? 0.f : expf((l[i] - d.mx) * d.it);
      rest += e[i];
    }
    if (!(rest > 0)) return d.argmax;
    std::uniform_real_distribution<double> U2(0.0, rest);
    const double r = U2(rng);
    double cum = 0;
    int32_t last = -1;
    for (int i = 0; i < V; ++i) if (e[i] > 0.f) { cum += e[i]; last = i; if (r <= cum) return i; }
    return last >= 0 ? last : d.argmax;
  }
  std::uniform_real_distribution<double> U(0.0, d.total);
  const double r = U(rng);
  double cum = 0;
  int32_t last = -1;
  for (int i = 0; i < V; ++i) { const double x = d.e_dense(i); if (x > 0) { cum += x; last = i; if (r <= cum) return i; } }
  return last >= 0 ? last : d.argmax;
}

// Acceptance of a draft x ~ q against the target p: with probability min(1, p(x) / q(x)).
inline bool accept(const Dist& p, const Dist& q, int32_t x, std::mt19937_64& rng) {
  const double px = p.prob(x), qx = q.prob(x);
  if (!(px > 0)) return false;
  if (!(qx > 0) || px >= qx) return true;
  return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < px / qx;
}

// The correction token after a rejection: from norm(max(0, p − q)). An empty residual (p ≤ q everywhere — p = q up to rounding) draws from p.
inline int32_t residual_draw(const Dist& p, const Dist& q, std::mt19937_64& rng) {
  if (!p.valid()) return p.argmax;
  if (!p.dense) {
    static thread_local std::vector<double> r;
    r.resize(p.kept.size());
    double sum = 0;
    for (size_t i = 0; i < p.kept.size(); ++i) { r[i] = std::max(0.0, p.kept[i].second / p.total - q.prob(p.kept[i].first)); sum += r[i]; }
    if (!(sum > 0)) return draw(p, rng);
    std::uniform_real_distribution<double> U(0.0, sum);
    const double u = U(rng);
    double cum = 0;
    for (size_t i = 0; i < p.kept.size(); ++i) { cum += r[i]; if (r[i] > 0 && u <= cum) return p.kept[i].first; }
    for (size_t i = p.kept.size(); i-- > 0;) if (r[i] > 0) return p.kept[i].first;
    return draw(p, rng);
  }
  // dense p: one pass over the row; q sparse = a merge walk over its kept list (sorted by token), q dense = its own row
  static thread_local std::vector<float> r;
  const int V = p.V;
  r.resize(V);
  double sum = 0;
  size_t j = 0;
  const float* ql = q.dense ? q.logits() : nullptr;
  for (int t = 0; t < V; ++t) {
    double qt;
    if (q.dense) qt = ql ? (q.e_dense(t) / q.total) : q.prob(t);
    else { while (j < q.kept.size() && q.kept[j].first < t) ++j; qt = (j < q.kept.size() && q.kept[j].first == t) ? q.kept[j].second / q.total : 0.0; }
    const double pt = p.e_dense(t) / p.total;
    r[t] = (float)std::max(0.0, pt - qt);
    sum += r[t];
  }
  if (!(sum > 0)) return draw(p, rng);
  std::uniform_real_distribution<double> U(0.0, sum);
  const double u = U(rng);
  double cum = 0;
  int32_t last = -1;
  for (int t = 0; t < V; ++t) if (r[t] > 0.f) { cum += r[t]; last = t; if (u <= cum) return t; }
  return last >= 0 ? last : draw(p, rng);
}

// Block verification (HIVE_MTP_BLOCK_VERIFY; Sun et al., "Block Verification Accelerates Speculative Decoding", arXiv:2403.10444).
//   The chain x_1..x_k (x_i ~ q_{i-1}, 0-based distributions) is verified jointly instead of token by token. With w_0 = 1,
//   w_i = min(1, w_{i-1} · p_{i-1}(x_i) / q_{i-1}(x_i)) and the residual mass s_i = Σ_x max(0, w_i · p_i(x) − q_i(x)), prefix i survives its own
//   uniform draw with probability h_i = s_i / (s_i + 1 − w_i) for i < k and h_k = w_k. The longest surviving prefix τ is kept — a later prefix
//   can survive after an earlier one failed, which the token-wise rule (stop at the first rejection) cannot use. The next token comes from
//   norm(max(0, w_τ · p_τ − q_τ)) for τ < k and from p_k (the caller's bonus row) for τ = k. The emitted tokens follow the target distribution
//   exactly and the expected number kept is never below the token-wise rule's (the paper's Theorems 1 and 2; tests/test_sampler_cpu.cpp (8)).
//   Sparse distributions only (top_k or a nucleus — the serving defaults): a dense row would need one vocabulary pass per prefix, so the
//   callers keep the token-wise rule there (block_ok). k = 1 is the token-wise rule itself.
inline bool block_ok(const Dist& d) { return d.valid() && !d.dense; }

// A draft that was not sampled (a copied continuation — hive/suffix_draft.h): q is a point mass on x, so it is accepted with probability p(x)
//   and the correction comes from p without x.
inline Dist dist_point(int32_t x) {
  Dist d;
  d.kept.push_back({x, 1.0f});
  d.total = 1.0;
  d.argmax = x;
  return d;
}

// Σ_x max(0, w · p(x) − q(x)) over p's kept tokens (outside them the term is 0). Both sparse, kept lists sorted by token id.
inline double block_residual_mass(const Dist& p, const Dist& q, double w) {
  double s = 0;
  size_t j = 0;
  for (const auto& kv : p.kept) {
    while (j < q.kept.size() && q.kept[j].first < kv.first) ++j;
    const double qt = (j < q.kept.size() && q.kept[j].first == kv.first) ? q.kept[j].second / q.total : 0.0;
    s += std::max(0.0, w * (kv.second / p.total) - qt);
  }
  return s;
}

// The number of drafts kept, τ in [0, k], and its weight w_τ. p[i] / q[i]: the target / draft distribution of draft x[i]; all block_ok.
//   Draws exactly k uniforms.
inline int block_accept(const Dist* p, const Dist* q, const int32_t* x, int k, std::mt19937_64& rng, double& w_tau) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int tau = 0;
  double w = 1.0;
  w_tau = 1.0;
  for (int i = 1; i <= k; ++i) {
    const double px = p[i - 1].prob(x[i - 1]), qx = q[i - 1].prob(x[i - 1]);
    w = (px > 0 && w > 0) ? (qx > 0 ? std::min(1.0, w * px / qx) : 1.0) : 0.0;
    const double eta = U(rng);
    double h = w;
    if (i < k) {
      const double s = block_residual_mass(p[i], q[i], w), den = s + 1.0 - w;
      h = den > 0 ? s / den : 0.0;   // den = 0: w = 1 and p_i = q_i — the next draft keeps w = 1, so a later prefix survives with certainty
    }
    if (eta < h) { tau = i; w_tau = w; }
  }
  return tau;
}

// The correction token after block_accept kept τ < k drafts: from norm(max(0, w · p − q)) with p = p[τ], q = q[τ], w = w_τ. An empty residual
//   (rounding only — block_accept does not stop on one) draws from p.
inline int32_t block_residual_draw(const Dist& p, const Dist& q, double w, std::mt19937_64& rng) {
  if (!block_ok(p)) return draw(p, rng);
  static thread_local std::vector<double> r;
  r.resize(p.kept.size());
  double sum = 0;
  size_t j = 0;
  for (size_t i = 0; i < p.kept.size(); ++i) {
    while (j < q.kept.size() && q.kept[j].first < p.kept[i].first) ++j;
    const double qt = (j < q.kept.size() && q.kept[j].first == p.kept[i].first) ? q.kept[j].second / q.total : 0.0;
    r[i] = std::max(0.0, w * (p.kept[i].second / p.total) - qt);
    sum += r[i];
  }
  if (!(sum > 0)) return draw(p, rng);
  std::uniform_real_distribution<double> U(0.0, sum);
  const double u = U(rng);
  double cum = 0;
  for (size_t i = 0; i < p.kept.size(); ++i) { cum += r[i]; if (r[i] > 0 && u <= cum) return p.kept[i].first; }
  for (size_t i = p.kept.size(); i-- > 0;) if (r[i] > 0) return p.kept[i].first;
  return draw(p, rng);
}

// ---- Zero-copy lazy dense-p + sparse-q speculative verification & O(1) rejection residual draw ----
// For dense p (min_p <= 0, Σ_V p(t) = 1) and sparse q (|q.kept| <= 64, e.g. MTP / DFlash2 / suffix):
//   Σ_V max(0, w·p(t) − q(t)) = w − Σ_{t ∈ supp(q)} min(w·p(t), q(t))  in O(|q.kept|) with zero vocab pass.
// And exact rejection sampling from r(t) ∝ max(0, w·p(t) − q(t)) using proposal p (bounded trials + exact
// dense fallback) reproduces norm(max(0, w·p − q)) with zero bias while avoiding full-vocab expf() and
// unnecessary PCIe full-logit transfers.
inline bool block_ok_pair(const Dist& p, const Dist& q) {
  return p.valid() && q.valid() && !q.dense && (!p.dense || p.min_p <= 0.f);
}

template <class EnsureRow>
inline int32_t draw_lazy(Dist& d, std::mt19937_64& rng, EnsureRow&& ensure_row) {
  if (!d.valid()) return d.argmax;
  if (!d.dense) return draw(d, rng);
  if (d.cands.valid && d.min_p <= 0.f) {
    const Cands& c = d.cands;
    const int NC = (int)c.idx.size();
    const double ec = d.cands_mass > 0.0 ? d.cands_mass : [&] {
      double s = 0;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) s += expf((c.val[i] - d.mx) * d.it);
      return s;
    }();
    const int nvalid = d.cands_nvalid > 0 ? d.cands_nvalid : [&] {
      int nv = 0;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) ++nv;
      return nv;
    }();
    std::uniform_real_distribution<double> U(0.0, d.total);
    const double u = U(rng);
    if (u < ec || nvalid >= d.V) {
      double cum = 0;
      int32_t last = d.argmax;
      for (int i = 0; i < NC; ++i) if (c.idx[i] >= 0) { cum += expf((c.val[i] - d.mx) * d.it); last = c.idx[i]; if (u <= cum) return c.idx[i]; }
      return last;
    }
    if (!d.logits()) {
      const float* r = ensure_row();
      if (r) d.row = r;
    }
    if (!d.logits()) return d.argmax;
    const float* l = d.logits();
    const int V = d.V;
    static thread_local std::vector<float> e;
    e.resize(V);
    double rest = 0;
    for (int i = 0, j = 0; i < V; ++i) {
      while (j < NC && (c.idx[j] < 0 || c.idx[j] < i)) ++j;
      const bool cand = j < NC && c.idx[j] == i;
      e[i] = cand ? 0.f : expf((l[i] - d.mx) * d.it);
      rest += e[i];
    }
    if (!(rest > 0)) return d.argmax;
    std::uniform_real_distribution<double> U2(0.0, rest);
    const double r = U2(rng);
    double cum = 0;
    int32_t last = -1;
    for (int i = 0; i < V; ++i) if (e[i] > 0.f) { cum += e[i]; last = i; if (r <= cum) return i; }
    return last >= 0 ? last : d.argmax;
  }
  if (!d.logits()) {
    const float* r = ensure_row();
    if (r) d.row = r;
  }
  return d.logits() ? draw(d, rng) : d.argmax;
}

template <class EnsureRow>
inline double block_residual_mass_lazy(Dist& p, const Dist& q, double w, EnsureRow&& ensure_row) {
  if (!p.dense) return block_residual_mass(p, q, w);
  if (!q.dense && p.min_p <= 0.f) {
    double overlap = 0.0;
    for (const auto& kv : q.kept) {
      const double pt = p.prob_lazy(kv.first, ensure_row);
      const double qt = kv.second / q.total;
      overlap += std::min(w * pt, qt);
    }
    return std::max(0.0, w - overlap);
  }
  return 0.0;
}

template <class EnsureRowAt>
inline int block_accept_lazy(Dist* p, const Dist* q, const int32_t* x, int k, std::mt19937_64& rng, double& w_tau, EnsureRowAt&& ensure_row_at) {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  int tau = 0;
  double w = 1.0;
  w_tau = 1.0;
  for (int i = 1; i <= k; ++i) {
    const double px = p[i - 1].prob_lazy(x[i - 1], [&] { return ensure_row_at(i - 1); });
    const double qx = q[i - 1].prob(x[i - 1]);
    w = (px > 0.0 && w > 0.0) ? (qx > 0.0 ? std::min<double>(1.0, w * px / qx) : 1.0) : 0.0;
    const double eta = U(rng);
    double h = w;
    if (i < k) {
      const double s = block_residual_mass_lazy(p[i], q[i], w, [&] { return ensure_row_at(i); });
      const double denom = s + 1.0 - w;
      h = denom > 0.0 ? (s / denom) : 0.0;
    }
    if (eta < h) { tau = i; w_tau = w; }
  }
  return tau;
}

template <class EnsureRow>
inline int32_t block_residual_draw_lazy(Dist& p, const Dist& q, double w, std::mt19937_64& rng, EnsureRow&& ensure_row) {
  if (!p.valid()) return p.argmax;
  if (!p.dense) return block_residual_draw(p, q, w, rng);
  if (!q.dense && p.min_p <= 0.f && w > 0.0) {
    const double s = block_residual_mass_lazy(p, q, w, ensure_row);
    if (!(s > 0.0)) return draw_lazy(p, rng, ensure_row);
    if (s >= 0.02 * w) {
      std::uniform_real_distribution<double> U(0.0, 1.0);
      for (int attempt = 0; attempt < 64; ++attempt) {
        const int32_t t = draw_lazy(p, rng, ensure_row);
        const double qt = q.prob(t);
        if (!(qt > 0.0)) return t;
        const double wpt = w * p.prob_lazy(t, ensure_row);
        if (wpt > qt && U(rng) * wpt < (wpt - qt)) return t;
      }
    }
  }
  if (!p.logits()) {
    const float* r = ensure_row();
    if (r) p.row = r;
  }
  if (!p.logits()) return draw_lazy(p, rng, ensure_row);
  static thread_local std::vector<float> r;
  const int V = p.V;
  r.resize(V);
  double sum = 0;
  size_t j = 0;
  const float* ql = q.dense ? q.logits() : nullptr;
  for (int t = 0; t < V; ++t) {
    double qt;
    if (q.dense) qt = ql ? (q.e_dense(t) / q.total) : q.prob(t);
    else { while (j < q.kept.size() && q.kept[j].first < t) ++j; qt = (j < q.kept.size() && q.kept[j].first == t) ? q.kept[j].second / q.total : 0.0; }
    const double pt = p.e_dense(t) / p.total;
    r[t] = (float)std::max(0.0, w * pt - qt);
    sum += r[t];
  }
  if (!(sum > 0)) return draw(p, rng);
  std::uniform_real_distribution<double> U(0.0, sum);
  const double u = U(rng);
  double cum = 0;
  int32_t last = -1;
  for (int t = 0; t < V; ++t) if (r[t] > 0.f) { cum += r[t]; last = t; if (u <= cum) return t; }
  return last >= 0 ? last : draw(p, rng);
}

template <class EnsureRow>
inline bool accept_lazy(Dist& p, const Dist& q, int32_t x, std::mt19937_64& rng, EnsureRow&& ensure_row) {
  const double px = p.prob_lazy(x, ensure_row), qx = q.prob(x);
  if (!(px > 0.0)) return false;
  if (!(qx > 0.0) || px >= qx) return true;
  const double ratio = px / qx;
  return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < ratio;
}

template <class EnsureRow>
inline int32_t residual_draw_lazy(Dist& p, const Dist& q, std::mt19937_64& rng, EnsureRow&& ensure_row) {
  if (!p.valid()) return p.argmax;
  if (p.dense && !q.dense && p.min_p <= 0.f) return block_residual_draw_lazy(p, q, 1.0, rng, ensure_row);
  if (p.dense && !p.logits()) {
    const float* r = ensure_row();
    if (r) p.row = r;
  }
  return residual_draw(p, q, rng);
}

}  // namespace spec
}  // namespace hive
