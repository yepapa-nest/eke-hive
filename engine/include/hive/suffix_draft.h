// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Zero-dependency exact suffix drafter (HIVE_SUFFIX_DRAFT, default on):
//   Before paying for an MTP GPU draft forward on a greedy request (temperature <= 0), scan the sequence's
//   recent token history (prompt + generated tokens) for the longest exact suffix match of length >= min_match
//   (default 8, HIVE_SUFFIX_MIN_MATCH). On code edits, file rewrites, structured tables, and copy-heavy spans
//   this proposes continuation tokens in ~5-15 us on CPU with zero GPU launch cost; all drafts are verified by
//   the full model, so outputs are 100% bit-exact identical to greedy decoding.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hive::suffix {

inline bool enabled() {
  static const bool on = [] {
    const char* v = std::getenv("HIVE_SUFFIX_DRAFT");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

inline int min_match() {
  static const int m = [] {
    const char* v = std::getenv("HIVE_SUFFIX_MIN_MATCH");
    if (v && *v) return std::max(4, std::min(64, std::atoi(v)));
    return 8;
  }();
  return m;
}

// Find continuation tokens after the longest exact match of the current suffix [...hist, cur_tok].
// Breaks ties in favor of the most recent occurrence. Returns number of draft tokens written (0 on miss).
inline int draft(const std::vector<int32_t>& hist, int32_t cur_tok, int max_k,
                 std::vector<int32_t>& out_drafts, std::vector<float>& out_conf,
                 int min_m = -1, int max_window = 32768, int min_yield = 2) {
  out_drafts.clear();
  out_conf.clear();
  if (max_k <= 0) return 0;
  const int mm = min_m > 0 ? min_m : min_match();
  const int64_t hlen = (int64_t)hist.size();
  // Need at least mm tokens in the suffix (mm - 1 from hist + cur_tok) plus at least 1 earlier position.
  if (hlen < mm) return 0;

  const int32_t t_last = cur_tok;
  const int32_t t_prev = hist[(size_t)(hlen - 1)];
  const int64_t scan_lo = std::max<int64_t>(mm - 1, hlen - max_window);
  // Latest index p in hist whose token equals cur_tok and still has at least min_yield continuation tokens before hlen.
  const int64_t scan_hi = hlen - std::max(1, min_yield);
  if (scan_hi < scan_lo) return 0;

  int best_len = 0;
  int64_t best_p = -1;
  const int max_cmp = std::min<int>(64, (int)hlen);

  for (int64_t p = scan_hi; p >= scan_lo; --p) {
    if (hist[(size_t)p] != t_last || hist[(size_t)(p - 1)] != t_prev) continue;
    int len = 2;
    const int lim = (int)std::min<int64_t>(max_cmp, p + 1);
    while (len < lim && hist[(size_t)(p - len)] == hist[(size_t)(hlen - len)]) ++len;
    if (len >= mm && len > best_len) {
      best_len = len;
      best_p = p;
      if (best_len >= 32) break;  // strong match found at the most recent position
    }
  }

  if (best_p < 0) return 0;
  const int avail = (int)std::min<int64_t>(max_k, hlen - (best_p + 1));
  if (avail < std::min(max_k, min_yield)) return 0;

  out_drafts.resize(avail);
  out_conf.resize(avail);
  // Logit-scale confidence (+4.0 -> p ~ 0.982) so gate2 accepts suffix continuations into verify.
  const float conf_logit = best_len >= 16 ? 4.5f : 3.5f;
  for (int i = 0; i < avail; ++i) {
    out_drafts[i] = hist[(size_t)(best_p + 1 + i)];
    out_conf[i] = conf_logit;
  }
  return avail;
}

// Per-request adaptive gate & backoff for suffix drafts (HIVE_SUFFIX_ADAPTIVE, default on):
//   Suffix drafting runs on CPU in ~10 us (D ~= 0) and exhibits bimodal acceptance (high on code copies/tables,
//   low on incidental short matches). Rather than sizing k with the neural MTP acceptance table + GPU draft cost,
//   track each request's geometric acceptance rate via MLE (accepted / min(drafted, accepted + 1)), pick k to
//   maximize expected tokens / vcost(k+1), and yield back to the neural MTP drafter for a short cooldown when
//   suffix matches repeatedly miss. Output distribution is unchanged (greedy bit-exact; sampled point-mass verify).
struct AdaptiveState {
  double ema_acc = 0.75;   // per-token acceptance probability estimate
  int skip = 0;            // remaining steps to yield to neural MTP after repeated misses
  int consec_miss = 0;     // consecutive suffix verify steps with 0 accepted tokens

  bool should_try() {
    if (skip > 0) {
      --skip;
      return false;
    }
    return true;
  }

  // Pick k in [0..min(n_drafts, mtp_max, rem_tokens)] maximizing (1 + sum_{i=1..k} p^i) / vcost[k + 1]
  // against the single-step baseline 1 / t1_ms. vcost must be indexed [1 .. cap + 1] with positive ms values.
  int choose_k(int n_drafts, int mtp_max, int rem_tokens, const double* vcost, double t1_ms,
               double* out_e = nullptr, double* out_ms = nullptr) const {
    const int cap = std::min({n_drafts, mtp_max, rem_tokens});
    if (cap <= 0 || t1_ms <= 0.0) return 0;
    const double p = std::clamp(ema_acc, 0.05, 0.995);
    double best_rate = 1.0 / t1_ms;
    double best_e = 1.0, best_ms = t1_ms;
    int best_k = 0;
    double chain = 1.0, expect = 1.0;
    for (int j = 1; j <= cap; ++j) {
      chain *= p;
      expect += chain;
      const double c = vcost[j + 1];
      if (c <= 0.0) continue;
      const double rate = expect / c;
      if (rate > best_rate) {
        best_rate = rate;
        best_e = expect;
        best_ms = c;
        best_k = j;
      }
    }
    if (out_e) *out_e = best_e;
    if (out_ms) *out_ms = best_ms;
    return best_k;
  }

  void observe(int drafted, int accepted) {
    if (drafted <= 0) return;
    const int n_cmp = std::min(drafted, accepted + 1);
    const double sample_p = (double)accepted / (double)n_cmp;
    ema_acc = std::clamp(0.7 * ema_acc + 0.3 * sample_p, 0.05, 0.995);
    if (accepted == 0) {
      ++consec_miss;
      if (consec_miss >= 2 || ema_acc < 0.35) skip = std::min(16, 4 * consec_miss);
    } else {
      consec_miss = 0;
      if (ema_acc < 0.30) skip = 4;
    }
  }
};

}  // namespace hive::suffix
