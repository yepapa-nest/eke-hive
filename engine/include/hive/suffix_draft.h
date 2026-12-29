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
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace hive::suffix {

inline std::atomic<int>& v5_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<int>& burst_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline bool v5_enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_SUFFIX_V5");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  const int ov = v5_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

inline bool burst_enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_SUFFIX_BURST");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  const int ov = burst_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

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

inline bool ctx_scale_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("HIVE_SUFFIX_CTX_SCALE");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  return on;
}

// Logarithmic minimum match length scaling with token history length `hlen` (HIVE_SUFFIX_CTX_SCALE, default on):
//   Keeps incidental short-phrase collision probability bounded on 64K-256K long contexts while leaving
//   short/medium (<16K) code, table, and citation matching completely unchanged.
inline int effective_min_match(int64_t hlen, int base_mm) {
  if (!ctx_scale_enabled() || hlen < 16384) return base_mm;
  int bump = 2;                      // 16K..64K
  if (hlen >= 131072) bump = 6;      // 128K+
  else if (hlen >= 65536) bump = 4;  // 64K..128K
  return std::min(32, base_mm + bump);
}

inline int effective_burst_match(int64_t hlen, int base_burst = 12) {
  if (!ctx_scale_enabled() || hlen < 16384) return base_burst;
  int bump = 2;                      // 16K..64K -> 14
  if (hlen >= 131072) bump = 8;      // 128K+ -> 20
  else if (hlen >= 65536) bump = 4;  // 64K..128K -> 16
  return std::min(40, base_burst + bump);
}

// Find continuation tokens after the longest exact match of the current suffix [...hist, cur_tok].
// Breaks ties in favor of the most recent occurrence. Returns number of draft tokens written (0 on miss).
inline int draft(const std::vector<int32_t>& hist, int32_t cur_tok, int max_k,
                 std::vector<int32_t>& out_drafts, std::vector<float>& out_conf,
                 int min_m = -1, int max_window = 32768, int min_yield = 2) {
  out_drafts.clear();
  out_conf.clear();
  if (max_k <= 0) return 0;
  const int64_t hlen = (int64_t)hist.size();
  const int mm = min_m > 0 ? min_m : effective_min_match(hlen, min_match());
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

// SuffixDrafterV5: incremental Suffix Automaton (SAM) over full prompt + generated history
// with cursor lock-on and M=32 burst trigger. Zero external dependencies, O(1) amortized extend/query.
struct V5Result {
  int match_len = 0;       // longest matched suffix length (0 on miss)
  int64_t match_pos = -1;  // matched occurrence end index in tokens (continuation starts at match_pos + 1)
  bool locked = false;     // true when served via cursor lock-on
  bool burst = false;      // true when strong enough to run pure suffix burst (up to 31 drafts, skipping DFlash-2)
};

class V5Drafter {
 public:
  static constexpr int kMaxWindow = 262144;
  static constexpr int kMinBurstMatch = 12;
  static constexpr int kMinBurstAvail = 8;

  struct State {
    int len = 0;
    int link = -1;
    int64_t last_pos = -1;   // latest end position in the indexed token window (relative to base_off_)
    int64_t prev_pos = -1;   // 2nd distinct occurrence end position (separated by >= 4 tokens)
    int64_t prev2_pos = -1;  // 3rd distinct occurrence end position (separated by >= 4 tokens)
    std::vector<std::pair<int32_t, int>> next;

    void record_pos(int64_t pos) {
      if (last_pos >= 0 && pos - last_pos >= 4) {
        if (prev_pos >= 0 && last_pos - prev_pos >= 4 && prev_pos != last_pos) {
          prev2_pos = prev_pos;
        }
        prev_pos = last_pos;
      }
      last_pos = pos;
    }

    int find(int32_t tok) const {
      for (const auto& kv : next) {
        if (kv.first == tok) return kv.second;
      }
      return -1;
    }
    void set(int32_t tok, int st) {
      for (auto& kv : next) {
        if (kv.first == tok) {
          kv.second = st;
          return;
        }
      }
      next.push_back({tok, st});
    }
  };

  void reset() {
    st_.clear();
    st_.reserve(256);
    st_.push_back(State{0, -1, -1, -1, -1, {}});
    last_ = 0;
    base_off_ = 0;
    indexed_len_ = 0;
    tail_tok_ = -1;
    lock_pos_ = -1;
    lock_streak_ = 0;
    lock_mlen_ = 0;
  }

  // Synchronize incremental SAM with committed token history `tokens[0..L-1]`.
  void sync(const std::vector<int32_t>& tokens) {
    const int64_t n = (int64_t)tokens.size();
    if (st_.empty()) reset();
    // Detect rewind, truncation, or boundary divergence -> clean rebuild on recent kMaxWindow tokens.
    const bool shrunk = (n < indexed_len_);
    const bool tail_mismatch = (indexed_len_ > 0 && indexed_len_ <= n && tokens[(size_t)(indexed_len_ - 1)] != tail_tok_);
    const bool window_overflow = (n - base_off_ > kMaxWindow + 16384);
    if (shrunk || tail_mismatch || window_overflow) {
      reset();
      base_off_ = std::max<int64_t>(0, n - kMaxWindow);
      indexed_len_ = base_off_;
      st_.reserve((size_t)(n - base_off_) * 2 + 16);
    }
    for (int64_t i = indexed_len_; i < n; ++i) {
      extend(tokens[(size_t)i], i - base_off_);
    }
    indexed_len_ = n;
    tail_tok_ = (n > 0) ? tokens[(size_t)(n - 1)] : -1;
  }

  // Update cursor lock-on state after verification commits accepted tokens and selects next bonus token.
  // `new_len` is `tokens.size()` AFTER pushing accepted tokens; `bonus_tok` is the pending token for the next step.
  void on_commit(const std::vector<int32_t>& tokens, int64_t prev_match_pos, int n_accepted_drafts,
                 int32_t bonus_tok, bool was_suffix_burst, int prev_match_len = 0) {
    if (prev_match_pos >= 0 && n_accepted_drafts > 0) {
      const int64_t next_pos = prev_match_pos + n_accepted_drafts + 1;
      if (next_pos >= 0 && next_pos < (int64_t)tokens.size() && tokens[(size_t)next_pos] == bonus_tok) {
        lock_pos_ = next_pos;
        lock_streak_ = std::min(64, lock_streak_ + 1);
        const int base_len = prev_match_len > 0 ? prev_match_len : lock_mlen_;
        lock_mlen_ = std::min(4096, std::max(base_len, 6) + n_accepted_drafts + 1);
        return;
      }
    }
    if (was_suffix_burst && n_accepted_drafts == 0) {
      clear_lock();
    } else if (lock_pos_ >= 0) {
      const int64_t cand = lock_pos_ + n_accepted_drafts + 1;
      if (cand >= 0 && cand < (int64_t)tokens.size() && tokens[(size_t)cand] == bonus_tok) {
        lock_pos_ = cand;
        lock_streak_ = std::min(64, lock_streak_ + 1);
        lock_mlen_ = std::min(4096, std::max(lock_mlen_, 6) + n_accepted_drafts + 1);
      } else {
        clear_lock();
      }
    }
  }

  void clear_lock() {
    lock_pos_ = -1;
    lock_streak_ = 0;
    lock_mlen_ = 0;
  }

  bool is_locked() const { return lock_pos_ >= 0; }

  // Propose up to `max_k` continuation tokens after `[...tokens, cur_tok]`.
  V5Result draft(const std::vector<int32_t>& tokens, int32_t cur_tok, int max_k,
                 std::vector<int32_t>& out_drafts, std::vector<float>& out_conf,
                 int min_m = -1, int min_yield = 2) {
    out_drafts.clear();
    out_conf.clear();
    V5Result res;
    if (max_k <= 0) return res;
    const int64_t hlen = (int64_t)tokens.size();
    const int base_mm = (min_m > 0) ? min_m : std::min(min_match(), 6);
    const int mm = (min_m > 0) ? min_m : effective_min_match(hlen, base_mm);
    const int burst_mm = effective_burst_match(hlen, kMinBurstMatch);
    if (hlen < mm) return res;

    sync(tokens);

    // 1. Fast path: cursor lock-on (zero-scan continuation when validated bonus token stayed on track).
    if (lock_pos_ >= 0) {
      const bool ctx_ok = (lock_pos_ == 0 || hlen == 0 || tokens[(size_t)(lock_pos_ - 1)] == tokens[(size_t)(hlen - 1)]);
      if (ctx_ok && lock_pos_ < hlen - 1 && tokens[(size_t)lock_pos_] == cur_tok) {
        const int avail = (int)std::min<int64_t>(max_k, hlen - (lock_pos_ + 1));
        if (avail >= std::min(max_k, min_yield)) {
          out_drafts.resize(avail);
          out_conf.resize(avail, 4.5f);
          for (int i = 0; i < avail; ++i) out_drafts[i] = tokens[(size_t)(lock_pos_ + 1 + i)];
          res.match_len = std::max(lock_mlen_, mm + lock_streak_ * 4);
          res.match_pos = lock_pos_;
          res.locked = true;
          res.burst = (avail >= kMinBurstAvail && (lock_streak_ >= 2 || res.match_len >= burst_mm));
          return res;
        }
      }
      clear_lock();
    }

    // 2. Read-only O(1) amortized SAM query for the longest previous occurrence of [...tokens, cur_tok].
    int p = last_;
    while (p != -1 && st_[p].find(cur_tok) < 0) p = st_[p].link;
    if (p == -1) return res;
    const int nxt = st_[p].find(cur_tok);
    const int mlen = st_[p].len + 1;
    if (mlen < mm) return res;

    const int64_t prev_end = base_off_ + st_[nxt].last_pos;
    if (prev_end < 0 || prev_end >= hlen - 1) return res;
    if (tokens[(size_t)prev_end] != cur_tok) return res;

    // Verify at least max(8, mm - 1) trailing tokens match exactly (guards against stale last_pos edge cases).
    const int chk = std::min<int>({mlen - 1, std::max(8, mm - 1), (int)prev_end, (int)hlen});
    for (int j = 1; j <= chk; ++j) {
      if (tokens[(size_t)(prev_end - j)] != tokens[(size_t)(hlen - j)]) return res;
    }

    const int avail = (int)std::min<int64_t>(max_k, hlen - (prev_end + 1));
    if (avail < std::min(max_k, min_yield)) return res;

    out_drafts.resize(avail);
    const float conf_logit = mlen >= 16 ? 4.5f : (mlen >= 10 ? 4.0f : 3.5f);
    out_conf.resize(avail, conf_logit);
    for (int i = 0; i < avail; ++i) out_drafts[i] = tokens[(size_t)(prev_end + 1 + i)];

    res.match_len = mlen;
    res.match_pos = prev_end;
    res.locked = false;
    res.burst = (mlen >= burst_mm && avail >= kMinBurstAvail);
    return res;
  }

  // Multi-branch O(1) SAM query for tree speculative decoding: emits up to `max_branches` secondary
  // continuations (distinct first token from `primary_first` and from each other) across prior occurrences
  // and suffix-link states of length >= mm. Zero GPU cost (~2 us on CPU).
  void draft_multi(const std::vector<int32_t>& tokens, int32_t cur_tok, int max_k, int max_branches,
                   int32_t primary_first, std::vector<std::vector<int32_t>>& out_branches,
                   int min_m = -1, int min_yield = 2) {
    out_branches.clear();
    if (max_k <= 0 || max_branches <= 0) return;
    const int64_t hlen = (int64_t)tokens.size();
    const int base_mm = (min_m > 0) ? min_m : std::min(min_match(), 6);
    const int mm = (min_m > 0) ? min_m : effective_min_match(hlen, base_mm);
    if (hlen < mm) return;

    sync(tokens);

    int p = last_;
    while (p != -1 && st_[p].find(cur_tok) < 0) p = st_[p].link;
    if (p == -1) return;
    int u = st_[p].find(cur_tok);
    int cur_mlen = st_[p].len + 1;

    auto try_emit_pos = [&](int64_t rel_end, int mlen) {
      if ((int)out_branches.size() >= max_branches || rel_end < 0) return;
      const int64_t prev_end = base_off_ + rel_end;
      if (prev_end < 0 || prev_end >= hlen - 1) return;
      if (tokens[(size_t)prev_end] != cur_tok) return;
      const int avail = (int)std::min<int64_t>(max_k, hlen - (prev_end + 1));
      if (avail < std::min(max_k, min_yield)) return;
      const int32_t first_tok = tokens[(size_t)(prev_end + 1)];
      if (first_tok == primary_first) return;
      for (const auto& b : out_branches) {
        if (!b.empty() && b[0] == first_tok) return;
      }
      const int chk = std::min<int>({mlen - 1, std::max(8, mm - 1), (int)prev_end, (int)hlen});
      for (int j = 1; j <= chk; ++j) {
        if (tokens[(size_t)(prev_end - j)] != tokens[(size_t)(hlen - j)]) return;
      }
      std::vector<int32_t> br((size_t)avail);
      for (int i = 0; i < avail; ++i) br[(size_t)i] = tokens[(size_t)(prev_end + 1 + i)];
      out_branches.push_back(std::move(br));
    };

    for (int hop = 0; hop < 4 && u > 0 && cur_mlen >= mm && (int)out_branches.size() < max_branches; ++hop) {
      try_emit_pos(st_[u].last_pos, cur_mlen);
      try_emit_pos(st_[u].prev_pos, cur_mlen);
      try_emit_pos(st_[u].prev2_pos, cur_mlen);
      u = st_[u].link;
      if (u > 0) cur_mlen = std::min(cur_mlen, st_[u].len);
    }
  }

 private:
  void extend(int32_t c, int64_t rel_pos) {
    const int cur = (int)st_.size();
    st_.push_back(State{st_[last_].len + 1, 0, rel_pos, -1, -1, {}});
    int p = last_;
    while (p != -1 && st_[p].find(c) < 0) {
      st_[p].set(c, cur);
      p = st_[p].link;
    }
    if (p == -1) {
      st_[cur].link = 0;
    } else {
      const int q = st_[p].find(c);
      if (st_[p].len + 1 == st_[q].len) {
        st_[cur].link = q;
      } else {
        const int clone = (int)st_.size();
        st_.push_back(State{st_[p].len + 1, st_[q].link, st_[q].last_pos, st_[q].prev_pos, st_[q].prev2_pos, st_[q].next});
        while (p != -1 && st_[p].find(c) == q) {
          st_[p].set(c, clone);
          p = st_[p].link;
        }
        st_[q].link = clone;
        st_[cur].link = clone;
      }
    }
    // Propagate occurrence history up suffix links so repeated patterns track recent + distinct prior occurrences.
    int u = st_[cur].link;
    for (int hop = 0; hop < 8 && u > 0; ++hop) {
      st_[u].record_pos(rel_pos);
      u = st_[u].link;
    }
    last_ = cur;
  }

  std::vector<State> st_;
  int last_ = 0;
  int64_t base_off_ = 0;
  int64_t indexed_len_ = 0;
  int32_t tail_tok_ = -1;
  int64_t lock_pos_ = -1;
  int lock_streak_ = 0;
  int lock_mlen_ = 0;
};

}  // namespace hive::suffix
