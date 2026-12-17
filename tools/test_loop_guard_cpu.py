#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU-only unit tests for hive/loop_guard.h (HIVE_LOOP_GUARD)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

SRC = r'''
#include "hive/loop_guard.h"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace hive::loopguard;

int main() {
  // 1. Direct detect_period checks: exact period 1, 2, 17, 32
  for (int p : {1, 2, 3, 17, 32}) {
    std::vector<int32_t> tok(kWindow);
    for (int i = 0; i < kWindow; ++i) tok[i] = 1000 + (i % p);
    assert(detect_period(tok.data(), tok.size()) == p);
  }
  // Period > kMaxPeriod (33) must NOT trigger
  {
    std::vector<int32_t> tok(kWindow);
    for (int i = 0; i < kWindow; ++i) tok[i] = 1000 + (i % 33);
    assert(detect_period(tok.data(), tok.size()) == 0);
  }
  // Single broken token anywhere in the window must NOT trigger
  {
    std::vector<int32_t> tok(kWindow);
    for (int i = 0; i < kWindow; ++i) tok[i] = 500 + (i % 2);
    tok[10] = 9999;
    assert(detect_period(tok.data(), tok.size()) == 0);
  }
  // Short sequence (< kWindow) must NOT trigger
  {
    std::vector<int32_t> tok(kWindow - 1, 42);
    assert(detect_period(tok.data(), tok.size()) == 0);
  }
  // 2. State: period-2 loop inside <think> escapes once by forcing </think>, resets window, then catches a second loop
  {
    State st;
    int act = 0;
    for (int n = 1; n <= kWindow + 20; ++n) {
      act = st.feed(n % 2 == 0 ? 10 : 20, n, /*in_think=*/true, /*has_think_end=*/true);
      if (act != 0) break;
    }
    assert(act == 1);
    assert(st.force_think_end);
    assert(st.think_escaped_period == 2);
    assert(st.think_escaped_at == kWindow);
    assert(st.stop_period == 0);
    // Simulate caller forcing </think> and emitting normal varied tokens: must not trigger
    st.force_think_end = false;
    for (int n = kWindow + 1; n <= kWindow + 400; ++n) {
      assert(st.feed(10000 + n, n, /*in_think=*/false, /*has_think_end=*/true) == 0);
    }
    // Now enter a second period-5 loop outside thinking -> must stop (action == 2)
    int stop_act = 0;
    for (int i = 1; i <= kWindow + kCheckInterval + 10; ++i) {
      stop_act = st.feed(300 + (i % 5), kWindow + 400 + i, /*in_think=*/false, /*has_think_end=*/true);
      if (stop_act != 0) break;
    }
    assert(stop_act == 2);
    assert(st.stop_period == 5);
  }
  // 3. State: period-2 loop with no think_end stops directly (action == 2)
  {
    State st;
    int act = 0;
    for (int n = 1; n <= kWindow + 10; ++n) {
      act = st.feed(n & 1, n, /*in_think=*/false, /*has_think_end=*/false);
      if (act != 0) break;
    }
    assert(act == 2 && st.stop_period == 2 && st.think_escaped_period == 0);
  }
  // 4. Legitimate long diverse generation (20,000 tokens) never triggers
  {
    State st;
    for (uint32_t n = 1; n <= 20000; ++n) {
      const int32_t tok = (int32_t)((n * 1103515245u + 12345u) & 0x7fffu);
      assert(st.feed(tok, (int)n, true, true) == 0);
    }
    assert(!st.triggered());
  }
  puts("loop_guard CPU: exact period 1..32, think escape + window reset, stop, and diverse non-trigger OK");
  return 0;
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='hive-loopguard-') as td:
        exe = str(Path(td) / 'test_loop_guard')
        subprocess.run(
            ['g++', '-std=c++20', '-O2', '-g',
             '-fsanitize=' + os.environ.get('HIVE_TEST_SANITIZER', 'undefined'),
             '-fno-sanitize-recover=all',
             '-I' + str(ROOT / 'engine/include'),
             '-x', 'c++', '-', '-o', exe],
            input=SRC, text=True, check=True,
        )
        subprocess.run([exe], check=True, timeout=15)


if __name__ == '__main__':
    sys.exit(main())
