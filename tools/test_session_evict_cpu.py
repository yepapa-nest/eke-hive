#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit test for hive/session_evict.h: VRAM-driven admission and tiered victim selection."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent

SRC = r'''
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>
#include "hive/session_evict.h"

using namespace hive::session_evict;

struct MockSess {
  std::string id;
  size_t tokens;
  uint32_t turns;
  double last_used;
};

static std::string pick(const std::vector<MockSess>& list, bool smart) {
  int best = -1, best_tier = 0;
  for (int i = 0; i < (int)list.size(); ++i) {
    const int t = victim_tier(list[i].tokens, list[i].turns, smart);
    if (best < 0 || better_victim(t, list[i].last_used, best_tier, list[best].last_used)) {
      best = i;
      best_tier = t;
    }
  }
  return best >= 0 ? list[best].id : "";
}

int main() {
  // 1. Fixed mode (!vram_driven): evicts solely on live_sessions >= max_sessions.
  assert(!need_admission_evict(false, 31, 32, 256, false, 50ULL << 30, 2ULL << 30, 80ULL << 20));
  assert(need_admission_evict(false, 32, 32, 256, false, 50ULL << 30, 2ULL << 30, 80ULL << 20));

  // 2. VRAM-driven mode: never evicts when VRAM has headroom and under cap, even past max_sessions.
  assert(!need_admission_evict(true, 43, 32, 256, false, 49ULL << 30, 2ULL << 30, 80ULL << 20));
  assert(!need_admission_evict(true, 100, 8, 256, false, 3ULL << 30, 2ULL << 30, 80ULL << 20));
  // Pool reuse avoids eviction even when VRAM is right at headroom (if under cap).
  assert(!need_admission_evict(true, 40, 8, 256, true, 1ULL << 30, 2ULL << 30, 80ULL << 20));
  // Evicts when pool is empty AND free VRAM drops below headroom + per_seq.
  assert(need_admission_evict(true, 40, 8, 256, false, 2ULL << 30, 2ULL << 30, 80ULL << 20));
  assert(!need_admission_evict(true, 40, 8, 256, false, (2ULL << 30) + (80ULL << 20), 2ULL << 30, 80ULL << 20));
  // Evicts at hard cap even with plenty of free VRAM and warm pool sequences.
  assert(need_admission_evict(true, 256, 8, 256, true, 50ULL << 30, 2ULL << 30, 80ULL << 20));

  // 3. Tiered eviction: 1-shot short workers evicted before warmed long chat rooms, even when rooms are older.
  std::vector<MockSess> mix = {
      {"room_old_60k", 61716, 1, 100.0},
      {"room_old_31k", 31101, 1, 101.0},
      {"room_mid_120k", 120000, 10, 150.0},
      {"worker_1shot_11k", 11588, 1, 200.0},
      {"worker_multi_12k", 12803, 13, 210.0},
      {"worker_1shot_2k_new", 1900, 1, 300.0},
      {"worker_1shot_1k_old", 939, 1, 250.0},
  };
  assert(pick(mix, true) == "worker_1shot_1k_old");   // tier 0, oldest within tier 0
  assert(pick(mix, false) == "room_old_60k");         // pure LRU picks oldest long room

  // Remove tier 0 -> tier 1 (1-shot <= 16K) goes next
  mix.erase(mix.begin() + 5, mix.end());
  assert(pick(mix, true) == "worker_1shot_11k");

  // Remove tier 1 -> tier 2 (multi-turn <= 16K) goes next
  mix.erase(mix.begin() + 3);
  assert(pick(mix, true) == "worker_multi_12k");

  // Remove tier 2 -> tier 3 (long rooms > 16K), oldest first
  mix.erase(mix.begin() + 3);
  assert(pick(mix, true) == "room_old_60k");

  std::puts("session_evict_cpu: PASS");
  return 0;
}
'''


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='hive-sev-test-') as td:
        src = Path(td) / 'test_session_evict.cpp'
        exe = Path(td) / 'test_session_evict'
        src.write_text(SRC)
        subprocess.run(['g++', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                        f'-I{ROOT}/engine/include', str(src), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
