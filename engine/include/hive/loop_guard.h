// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hive::loopguard {

// Exact periodic repetition detector over a sliding window of generated tokens (HIVE_LOOP_GUARD).
// Requires an unbroken exact repeat of period p in [1, kMaxPeriod] across all kWindow consecutive
// generated tokens (>= 16 full repetitions at p = 32, 256 at p = 2) so legitimate structured output
// is never falsely flagged while degenerate loops are caught within ~1.5 s instead of running to max_tokens.
constexpr int kWindow = 512;
static_assert((kWindow & (kWindow - 1)) == 0, "kWindow must be a power of 2");
constexpr int kMaxPeriod = 32;
constexpr int kCheckInterval = 64;

// Return the smallest exact period p in [1, max_period] covering the last `window` tokens of `tokens[0..n)`,
// or 0 if no exact repetition spans the full window.
inline int detect_period(const int32_t* tokens, size_t n, int window = kWindow, int max_period = kMaxPeriod) {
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

// Per-request ring buffer and action state (2 KB, generated tokens only).
struct State {
  int32_t ring[kWindow]{};
  int count = 0;         // generated tokens accumulated in the current window (reset after a thinking escape)
  int head = 0;          // next write position in ring
  int next_check = kWindow;
  bool force_think_end = false;
  int think_escaped_period = 0;
  int think_escaped_at = 0;
  int stop_period = 0;
  int stop_at = 0;

  bool triggered() const { return think_escaped_period > 0 || stop_period > 0; }

  void reset_window() {
    count = 0;
    head = 0;
    next_check = kWindow;
  }

  // Feed one emitted generated token. Returns:
  //   0 = normal
  //   1 = loop detected inside thinking span (caller forces </think> on the next token)
  //   2 = loop detected outside thinking span (or a second loop after escaping thinking: caller stops)
  int feed(int32_t tok, int generated_n, bool in_think, bool has_think_end) {
    ring[head] = tok;
    head = (head + 1) & (kWindow - 1);
    ++count;
    if (count < kWindow || count < next_check) return 0;
    // Linearize the ring into a contiguous stack buffer for period scanning (2 KB).
    int32_t lin[kWindow];
    const int tail = kWindow - head;
    std::memcpy(lin, ring + head, (size_t)tail * sizeof(int32_t));
    if (head > 0) std::memcpy(lin + tail, ring, (size_t)head * sizeof(int32_t));
    next_check = count + kCheckInterval;
    const int p = detect_period(lin, kWindow, kWindow, kMaxPeriod);
    if (p == 0) return 0;
    if (in_think && has_think_end && think_escaped_period == 0) {
      think_escaped_period = p;
      think_escaped_at = generated_n;
      force_think_end = true;
      reset_window();
      return 1;
    }
    stop_period = p;
    stop_at = generated_n;
    return 2;
  }
};

}  // namespace hive::loopguard
