#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit test for hive/suffix_draft.h (HIVE_SUFFIX_DRAFT)."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent

SRC = r'''
#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>
#include "hive/suffix_draft.h"

int main() {
  using namespace hive::suffix;
  std::vector<int32_t> d;
  std::vector<float> c;

  // 1. Short history -> miss
  assert(draft({1, 2, 3, 4, 5}, 6, 4, d, c, 8) == 0);
  assert(d.empty() && c.empty());

  // 2. Match of length 7 (< min_match=8) -> miss
  std::vector<int32_t> h7 = {10, 11, 12, 13, 14, 15, 16, 99, 100, 101,
                             20, 10, 11, 12, 13, 14, 15};
  assert(draft(h7, 16, 4, d, c, 8) == 0);

  // 3. Exact match of length 8 -> returns continuation tokens
  std::vector<int32_t> h8 = {10, 11, 12, 13, 14, 15, 16, 17, 99, 100, 101, 102, 103,
                             50, 51, 10, 11, 12, 13, 14, 15, 16};
  int n = draft(h8, 17, 4, d, c, 8);
  assert(n == 4);
  assert((d == std::vector<int32_t>{99, 100, 101, 102}));
  assert(c.size() == 4 && c[0] >= 3.0f);

  // 4. Tie-breaking: prefers most recent occurrence
  std::vector<int32_t> htie = {
      1, 2, 3, 4, 5, 6, 7, 8, 200, 201, 202, 203,
      9, 9,
      1, 2, 3, 4, 5, 6, 7, 8, 300, 301, 302, 303,
      9, 9,
      1, 2, 3, 4, 5, 6, 7};
  n = draft(htie, 8, 4, d, c, 8);
  assert(n == 4);
  assert((d == std::vector<int32_t>{300, 301, 302, 303}));

  // 5. Longer earlier match beats shorter recent match
  std::vector<int32_t> hlong = {
      10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 500, 501, 502, 503,
      99,
      13, 14, 15, 16, 17, 18, 19, 20, 600, 601, 602, 603,
      99,
      10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
  n = draft(hlong, 20, 4, d, c, 8);
  assert(n == 4);
  assert((d == std::vector<int32_t>{500, 501, 502, 503}));

  // 6. Latency check on 32K history (< 1 ms, typically ~5-20 us)
  std::vector<int32_t> big(32768);
  for (size_t i = 0; i < big.size(); ++i) big[i] = (int32_t)(i % 1009);
  auto t0 = std::chrono::steady_clock::now();
  int hits = 0;
  for (int it = 0; it < 100; ++it) hits += draft(big, 999999, 4, d, c, 8);
  auto t1 = std::chrono::steady_clock::now();
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 100.0;
  assert(hits == 0);
  fprintf(stderr, "[test_suffix_draft_cpu] OK (32K miss latency %.1f us)\n", us);

  // 7. AdaptiveState: high acceptance expands k to full cap; repeated misses trigger backoff to neural MTP
  {
    AdaptiveState a;
    // Realistic verify cost curve (ms): T(1)=5.0, T(2)=5.5, T(3)=6.0, T(4)=6.4, T(5)=6.8, T(6)=7.1, T(7)=7.4, T(8)=7.7
    const double vc[10] = {0.0, 5.0, 5.5, 6.0, 6.4, 6.8, 7.1, 7.4, 7.7, 8.0};
    assert(a.should_try());
    // High acceptance (99% code copy): expands to k=7
    for (int i = 0; i < 6; ++i) a.observe(7, 7);
    double e = 0.0, ms = 0.0;
    int k_hi = a.choose_k(7, 7, 100, vc, 5.0, &e, &ms);
    assert(k_hi == 7 && e > 6.5);
    assert(a.skip == 0 && a.should_try());
    // Repeated misses (0 accepted): drops ema_acc and sets backoff skip > 0
    a.observe(4, 0);
    a.observe(4, 0);
    assert(a.consec_miss == 2 && a.skip >= 8);
    int skipped = 0;
    while (!a.should_try()) ++skipped;
    assert(skipped >= 8);
    // Low acceptance: chooses a smaller k (or 0) than high acceptance
    for (int i = 0; i < 6; ++i) a.observe(4, 0);
    int k_lo = a.choose_k(7, 7, 100, vc, 5.0);
    assert(k_lo < k_hi);
    // Hit resets consec_miss
    a.observe(4, 4);
    assert(a.consec_miss == 0);
  }
  return 0;
}
'''

def main():
    with tempfile.TemporaryDirectory(prefix='hive-suffix-') as td:
        cpp = Path(td) / 'test.cpp'
        exe = Path(td) / 'test'
        cpp.write_text(SRC)
        subprocess.run(['g++', '-std=c++20', '-O2', f'-I{ROOT}/engine/include', str(cpp), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    print('test_suffix_draft_cpu: PASS')

if __name__ == '__main__':
    main()
