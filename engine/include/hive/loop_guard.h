// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hive::loopguard {

// Periodic repetition and degenerate low-diversity detector over a sliding window of generated tokens (HIVE_LOOP_GUARD).
// Tier 1 (fast): unbroken exact period p in [1, kShortMaxPeriod] across kShortWindow (512) tokens (>= 8 full repeats at p=64).
// Tier 2 (long): unbroken exact period p in [1, kMaxPeriod] across kWindow (1024) tokens (>= 4 full repeats at p=256),
//   catching multi-sentence / JSON-block loops that suffix drafters can otherwise sustain indefinitely.
// Tier 3 (low diversity): <= kMaxDegenerateDistinct distinct token IDs across kWindow (1024) consecutive generated tokens,
//   catching non-periodic whitespace/punctuation drift while never flagging legitimate prose, code, or JSON.
constexpr int kShortWindow = 512;
constexpr int kShortMaxPeriod = 64;
constexpr int kWindow = 1024;
static_assert((kWindow & (kWindow - 1)) == 0, "kWindow must be a power of 2");
static_assert(kShortWindow <= kWindow, "kShortWindow must fit in kWindow");
constexpr int kMaxPeriod = 256;
constexpr int kCheckInterval = 64;
constexpr int kMaxDegenerateDistinct = 4;

// Return the smallest exact period p in [1, max_period] covering the last `window` tokens of `tokens[0..n)`,
// or 0 if no exact repetition spans the full window.
inline int detect_period(const int32_t* tokens, size_t n, int window = kShortWindow, int max_period = kShortMaxPeriod) {
  if (!tokens || window <= 1 || max_period < 1 || n < (size_t)window) return 0;
  const int32_t* w = tokens + (n - (size_t)window);
  const int lim = max_period < window ? max_period : window - 1;
  const int last = window - 1;
  for (int p = 1; p <= lim; ++p) {
    if (w[last] != w[last - p]) continue;
    if (std::memcmp(w + p, w, (size_t)(window - p) * sizeof(int32_t)) == 0) return p;
  }
  return 0;
}

// Return the distinct token count (1..max_distinct) if the last `window` tokens use at most `max_distinct` unique IDs,
// or 0 otherwise. Exits in O(1) (~5 tokens) on normal diverse text.
inline int detect_low_diversity(const int32_t* tokens, size_t n, int window = kWindow, int max_distinct = kMaxDegenerateDistinct) {
  if (!tokens || window <= 1 || max_distinct < 1 || max_distinct > 8 || n < (size_t)window) return 0;
  const int32_t* w = tokens + (n - (size_t)window);
  int32_t seen[8];
  int nd = 0;
  for (int i = 0; i < window; ++i) {
    const int32_t t = w[i];
    bool found = false;
    for (int j = 0; j < nd; ++j) {
      if (seen[j] == t) { found = true; break; }
    }
    if (!found) {
      if (nd >= max_distinct) return 0;
      seen[nd++] = t;
    }
  }
  return nd;
}

// Per-request ring buffer and action state (4 KB, generated tokens only).
struct State {
  int32_t ring[kWindow]{};
  int count = 0;         // generated tokens accumulated in the current window (reset after a thinking escape)
  int head = 0;          // next write position in ring
  int next_check = kShortWindow;
  bool force_think_end = false;
  bool low_diversity = false;
  int think_escaped_period = 0;
  int think_escaped_at = 0;
  int stop_period = 0;
  int stop_at = 0;

  bool triggered() const { return think_escaped_period > 0 || stop_period > 0; }

  void reset_window() {
    count = 0;
    head = 0;
    next_check = kShortWindow;
  }

  // Feed one emitted generated token. Returns:
  //   0 = normal
  //   1 = loop detected inside thinking span (caller forces </think> on the next token)
  //   2 = loop detected outside thinking span (or a second loop after escaping thinking: caller stops)
  int feed(int32_t tok, int generated_n, bool in_think, bool has_think_end) {
    ring[head] = tok;
    head = (head + 1) & (kWindow - 1);
    ++count;
    if (count < kShortWindow || count < next_check) return 0;
    next_check = count + kCheckInterval;
    // Linearize the filled suffix into a contiguous stack buffer (<= 4 KB).
    const int filled = count < kWindow ? count : kWindow;
    int32_t lin[kWindow];
    if (filled < kWindow) {
      std::memcpy(lin, ring, (size_t)filled * sizeof(int32_t));
    } else {
      const int tail = kWindow - head;
      std::memcpy(lin, ring + head, (size_t)tail * sizeof(int32_t));
      if (head > 0) std::memcpy(lin + tail, ring, (size_t)head * sizeof(int32_t));
    }
    bool is_low_div = false;
    int p = detect_period(lin, (size_t)filled, kShortWindow, kShortMaxPeriod);
    if (p == 0 && filled >= kWindow) {
      p = detect_period(lin, (size_t)filled, kWindow, kMaxPeriod);
      if (p == 0) {
        const int nd = detect_low_diversity(lin, (size_t)filled, kWindow, kMaxDegenerateDistinct);
        if (nd > 0) { p = nd; is_low_div = true; }
      }
    }
    if (p == 0) return 0;
    if (in_think && has_think_end && think_escaped_period == 0) {
      think_escaped_period = p;
      think_escaped_at = generated_n;
      low_diversity = is_low_div;
      force_think_end = true;
      reset_window();
      return 1;
    }
    stop_period = p;
    stop_at = generated_n;
    low_diversity = is_low_div;
    return 2;
  }
};

}  // namespace hive::loopguard
