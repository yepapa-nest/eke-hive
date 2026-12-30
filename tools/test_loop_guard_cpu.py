#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU-only unit tests for hive/loop_guard.h (HIVE_LOOP_GUARD) and hived.cpp termination contracts."""
import os
from pathlib import Path
import re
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
  // 1. Tier 1 detect_period checks: exact period 1..64 over kShortWindow (512)
  for (int p : {1, 2, 3, 17, 32, 64}) {
    std::vector<int32_t> tok(kShortWindow);
    for (int i = 0; i < kShortWindow; ++i) tok[i] = 1000 + (i % p);
    assert(detect_period(tok.data(), tok.size(), kShortWindow, kShortMaxPeriod) == p);
  }
  // Period > kShortMaxPeriod (65) must NOT trigger Tier 1
  {
    std::vector<int32_t> tok(kShortWindow);
    for (int i = 0; i < kShortWindow; ++i) tok[i] = 1000 + (i % 65);
    assert(detect_period(tok.data(), tok.size(), kShortWindow, kShortMaxPeriod) == 0);
  }
  // 2. Tier 2 detect_period checks: exact period 65..256 over kWindow (1024)
  for (int p : {65, 97, 180, 256}) {
    std::vector<int32_t> tok(kWindow);
    for (int i = 0; i < kWindow; ++i) tok[i] = 2000 + (i % p);
    assert(detect_period(tok.data(), tok.size(), kWindow, kMaxPeriod) == p);
  }
  // Period > kMaxPeriod (257) must NOT trigger Tier 2
  {
    std::vector<int32_t> tok(kWindow);
    for (int i = 0; i < kWindow; ++i) tok[i] = 2000 + (i % 257);
    assert(detect_period(tok.data(), tok.size(), kWindow, kMaxPeriod) == 0);
  }
  // Single broken token anywhere in the window must NOT trigger
  {
    std::vector<int32_t> tok(kShortWindow);
    for (int i = 0; i < kShortWindow; ++i) tok[i] = 500 + (i % 2);
    tok[10] = 9999;
    assert(detect_period(tok.data(), tok.size(), kShortWindow, kShortMaxPeriod) == 0);
  }
  // Short sequence (< kShortWindow) must NOT trigger
  {
    std::vector<int32_t> tok(kShortWindow - 1, 42);
    assert(detect_period(tok.data(), tok.size(), kShortWindow, kShortMaxPeriod) == 0);
  }
  // 3. Tier 3 detect_low_diversity: non-periodic <=4 distinct tokens over kWindow triggers; 5 distinct does not
  {
    std::vector<int32_t> tok(kWindow);
    uint32_t x = 1;
    const int32_t ws[4] = {10, 11, 12, 13};
    for (int i = 0; i < kWindow; ++i) {
      x = x * 1664525u + 1013904223u;
      tok[i] = ws[(x >> 24) & 3u];
    }
    assert(detect_period(tok.data(), tok.size(), kWindow, kMaxPeriod) == 0);
    assert(detect_low_diversity(tok.data(), tok.size(), kWindow, kMaxDegenerateDistinct) == 4);
    tok[kWindow - 1] = 99;  // 5th distinct token
    assert(detect_low_diversity(tok.data(), tok.size(), kWindow, kMaxDegenerateDistinct) == 0);
  }
  // 4. State: period-2 loop inside <think> escapes once by forcing </think>, resets window, then catches a second loop
  {
    State st;
    int act = 0;
    for (int n = 1; n <= kShortWindow + 20; ++n) {
      act = st.feed(n % 2 == 0 ? 10 : 20, n, /*in_think=*/true, /*has_think_end=*/true);
      if (act != 0) break;
    }
    assert(act == 1);
    assert(st.force_think_end);
    assert(st.think_escaped_period == 2);
    assert(st.think_escaped_at == kShortWindow);
    assert(st.stop_period == 0);
    assert(!st.low_diversity);
    // Simulate caller forcing </think> and emitting normal varied tokens: must not trigger
    st.force_think_end = false;
    for (int n = kShortWindow + 1; n <= kShortWindow + 400; ++n) {
      assert(st.feed(10000 + n, n, /*in_think=*/false, /*has_think_end=*/true) == 0);
    }
    // Now enter a long-period (p=97) loop outside thinking -> must stop (action == 2) within kWindow + kCheckInterval
    int stop_act = 0;
    for (int i = 1; i <= kWindow + kCheckInterval + 10; ++i) {
      stop_act = st.feed(300 + (i % 97), kShortWindow + 400 + i, /*in_think=*/false, /*has_think_end=*/true);
      if (stop_act != 0) break;
    }
    assert(stop_act == 2);
    assert(st.stop_period == 97);
    assert(!st.low_diversity);
  }
  // 5. State: non-periodic whitespace drift (4 distinct tokens) stops via low_diversity
  {
    State st;
    uint32_t x = 7;
    const int32_t ws[4] = {10, 11, 12, 13};
    int act = 0;
    for (int n = 1; n <= kWindow + kCheckInterval + 10; ++n) {
      x = x * 1664525u + 1013904223u;
      act = st.feed(ws[(x >> 24) & 3u], n, /*in_think=*/false, /*has_think_end=*/false);
      if (act != 0) break;
    }
    assert(act == 2 && st.low_diversity && st.stop_period == 4 && st.stop_at == kWindow);
  }
  // 6. State: period-2 loop with no think_end stops directly (action == 2)
  {
    State st;
    int act = 0;
    for (int n = 1; n <= kShortWindow + 10; ++n) {
      act = st.feed(n & 1, n, /*in_think=*/false, /*has_think_end=*/false);
      if (act != 0) break;
    }
    assert(act == 2 && st.stop_period == 2 && st.think_escaped_period == 0);
  }
  // 7. Legitimate long diverse generation (20,000 tokens) never triggers
  {
    State st;
    for (uint32_t n = 1; n <= 20000; ++n) {
      const int32_t tok = (int32_t)((n * 1103515245u + 12345u) & 0x7fffu);
      assert(st.feed(tok, (int)n, true, true) == 0);
    }
    assert(!st.triggered());
  }
  puts("loop_guard CPU: period 1..64/512, period 65..256/1024, low-diversity <=4/1024, think escape + stop, diverse non-trigger OK");
  return 0;
}
'''


def check_hived_contracts():
    src = (ROOT / 'engine/src/hived.cpp').read_text(encoding='utf-8')
    assert 'auto active_done = ' in src, 'hived.cpp must define centralized active_done predicate'
    assert 'X.emit_stopped' in src and 'X.finish == "conf_stop"' in src and 'X.lguard.stop_period > 0' in src, (
        'active_done must terminate on emit_stopped, conf_stop, and loop_guard stop_period'
    )
    # Every completion sweep that calls finish_active inside active.erase must go through active_done(...)
    raw_stop_sweeps = re.findall(r'const bool done\s*=[^\n]*finish == "stop"', src)
    assert not raw_stop_sweeps, f'Found raw finish == "stop" completion sweep bypassing active_done: {raw_stop_sweeps}'
    done_uses = len(re.findall(r'if\s*\(\s*active_done\s*\(', src))
    assert done_uses >= 5, f'Expected >=5 active_done checks across decode_step/sweeps, found {done_uses}'
    print(f'loop_guard hived contracts: active_done used in {done_uses} checks, zero raw finish=="stop" sweeps OK')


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
    check_hived_contracts()


if __name__ == '__main__':
    sys.exit(main())
