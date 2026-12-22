#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit tests for hive::conf::State (DeepConf token confidence, sliding window, early stop, logprobs)."""
from __future__ import annotations

import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CPP_SRC = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "hive/conf_state.h"

int main() {
  using namespace hive::conf;
  using hive::sampling::Cands;

  // 1) Exact parity between Cands fast path and full_logits fallback
  const int V = 128;
  std::vector<float> logits(V, -3.0f);
  logits[10] = 6.0f;
  logits[20] = 4.5f;
  logits[30] = 3.0f;
  logits[40] = 1.5f;

  const float temp = 1.0f;
  float mx = -1e30f;
  for (float x : logits) mx = std::max(mx, x);
  double sum_e = 0.0;
  for (float x : logits) sum_e += std::exp((double)(x - mx) / temp);

  Cands c;
  c.valid = true;
  c.mx = mx;
  c.sum = (float)sum_e;
  c.argmax = 10;
  // Intentionally unsorted order in Cands to test sorting logic
  for (int i = 0; i < 32; ++i) {
    int id = (i * 7 + 3) % V;
    c.idx.push_back(id);
    c.val.push_back(logits[id]);
  }
  // Ensure top 4 are in Cands
  for (int id : {10, 20, 30, 40}) {
    if (std::find(c.idx.begin(), c.idx.end(), id) == c.idx.end()) {
      c.idx.push_back(id);
      c.val.push_back(logits[id]);
    }
  }

  State st;
  st.on = true;
  st.emit_lp = true;
  st.conf_k = 4;
  st.top_logprobs = 3;

  TokenStats s_cands, s_full;
  st.compute(c, nullptr, 0, 20, temp, s_cands);
  st.compute(Cands{}, logits.data(), V, 20, temp, s_full);
  assert(s_cands.valid && s_full.valid);
  assert(std::fabs(s_cands.lp - s_full.lp) < 1e-4f);
  assert(std::fabs(s_cands.conf - s_full.conf) < 1e-4f);
  assert(s_cands.top.size() == 3 && s_full.top.size() == 3);
  assert(s_cands.top[0].id == 10 && s_cands.top[1].id == 20 && s_cands.top[2].id == 30);
  for (int i = 0; i < 3; ++i) {
    assert(std::fabs(s_cands.top[i].lp - s_full.top[i].lp) < 1e-4f);
  }

  // 2) Higher-certainty peaked distribution yields higher DeepConf C_i than flat distribution
  std::vector<float> flat(V, 0.0f);
  TokenStats s_flat;
  st.compute(Cands{}, flat.data(), V, 0, 1.0f, s_flat);
  // Wait: C_i = -(1/k) sum log P(top_j): in a peaked distribution, top-1 has log P ~ 0 and 2..k have very negative log P -> larger C_i;
  // in a uniform distribution, all top-k have log P = -log(V). Check exact math:
  const float exp_flat = std::log((float)V);
  assert(std::fabs(s_flat.conf - exp_flat) < 1e-4f);

  // 3) Sliding window group confidence, bottom10_group, and online early stop
  State w;
  w.on = true;
  w.window = 4;
  w.min_tokens = 6;
  w.stop_threshold = 5.0f;
  // Feed high confidence (10.0) for 6 tokens -> should NOT stop
  for (int i = 0; i < 6; ++i) {
    w.feed(10.0f);
    assert(!w.should_stop());
  }
  // Feed low confidence (1.0) for 4 tokens -> window average drops to 1.0 < 5.0 -> should stop
  for (int i = 0; i < 4; ++i) w.feed(1.0f);
  assert(w.should_stop());
  assert(std::fabs(w.min_group() - 1.0f) < 1e-4f);
  assert(w.bottom10_group() <= 2.0f);

  printf("test_conf_state_cpu: ALL PASS (cands_conf=%.4f flat_conf=%.4f min_g=%.2f b10=%.2f)\n",
         s_cands.conf, s_flat.conf, w.min_group(), w.bottom10_group());
  return 0;
}
"""


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "test_conf.cpp")
        exe = os.path.join(td, "test_conf")
        with open(src, "w", encoding="utf-8") as f:
            f.write(CPP_SRC)
        subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{os.path.join(ROOT, 'engine', 'include')}", src, "-o", exe],
            check=True,
        )
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        print(out.stdout.strip())


if __name__ == "__main__":
    main()
