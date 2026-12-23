#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU-only mathematical exactness and regression tests for:
  1. Zero-Entropy (ZE) speculative sampling & tree verification (hive/spec_ze.h, hive/tree_spec.h)
  2. SuffixDrafterV5 incremental SAM + cursor lock-on + M=32 burst (hive/suffix_draft.h)
  3. DForkTree GPMI v1 loader + trigram PMI rescoring (hive/dfork_pmi.h, tools/build_glimmer_pmi.py)
"""
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

CPP_SRC = r'''
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "hive/dfork_pmi.h"
#include "hive/spec_ze.h"
#include "hive/suffix_draft.h"
#include "hive/tree_spec.h"

static hive::spec::Dist make_sparse_dist(const std::vector<std::pair<int32_t, float>>& probs) {
  hive::spec::Dist d;
  d.dense = false;
  d.V = 202048;
  d.kept = probs;
  std::sort(d.kept.begin(), d.kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  d.total = 0.0;
  float mx = -1.f;
  for (const auto& kv : d.kept) {
    d.total += kv.second;
    if (kv.second > mx) { mx = kv.second; d.argmax = kv.first; }
  }
  return d;
}

static void test_ze_distribution() {
  const std::vector<std::pair<int32_t, float>> target = {
      {10, 0.40f}, {25, 0.25f}, {77, 0.15f}, {120, 0.10f}, {512, 0.06f}, {999, 0.04f}};
  hive::spec::Dist p = make_sparse_dist(target);
  const int N = 60000;
  std::vector<int> cnt(target.size(), 0);
  for (int i = 0; i < N; ++i) {
    int32_t tok = hive::ze::exp_race_draw_lazy(p, 0x123456789ABCDEF0ULL, (int64_t)i, [] { return nullptr; });
    bool found = false;
    for (size_t j = 0; j < target.size(); ++j) {
      if (target[j].first == tok) { ++cnt[j]; found = true; break; }
    }
    assert(found);
  }
  double chi2 = 0.0, max_err = 0.0;
  for (size_t j = 0; j < target.size(); ++j) {
    double exp_c = N * target[j].second;
    double diff = cnt[j] - exp_c;
    chi2 += (diff * diff) / exp_c;
    max_err = std::max(max_err, std::fabs((double)cnt[j] / N - target[j].second));
  }
  // df=5, 99.9% critical value is 20.515
  printf("[ze-dist] N=%d chi2=%.3f max_err=%.5f\n", N, chi2, max_err);
  assert(chi2 < 20.5);
  assert(max_err < 0.01);
}

static void test_ze_tree_exact_and_gain(const hive::pmi::PmiTable& pmi) {
  // Synthetic 6-step target + slightly noisy DFlash-2 draft scores.
  // Verify that verify_tree_ze is 100% bit-identical to plain sequential exp_race_draw
  // AND achieves higher accepted tokens/step than standard verify_tree_sampled!
  const int K = 16;
  const int steps = 8;
  std::mt19937_64 rng(20261224ULL);
  std::normal_distribution<float> noise(0.f, 0.35f);

  long ze_acc_sum = 0, std_acc_sum = 0;
  const int trials = 400;
  for (int tr = 0; tr < trials; ++tr) {
    // Build per-position target distributions (top-16) and perturbed draft scores.
    std::vector<int32_t> cands(steps * K);
    std::vector<float> scores(steps * K * K, -5.f);
    std::vector<hive::spec::Dist> target_p(steps);
    for (int s = 0; s < steps; ++s) {
      std::vector<std::pair<int32_t, float>> tp;
      double sum = 0.0;
      float base_logits[K];
      for (int c = 0; c < K; ++c) {
        cands[s * K + c] = 100 + s * 20 + c;
        base_logits[c] = (c == 0) ? 2.4f : ((c == 1) ? 1.8f : (1.2f - 0.18f * c));
        sum += std::exp((double)base_logits[c]);
      }
      for (int c = 0; c < K; ++c) {
        tp.push_back({cands[s * K + c], (float)(std::exp((double)base_logits[c]) / sum)});
      }
      target_p[s] = make_sparse_dist(tp);
      for (int pc = 0; pc < K; ++pc) {
        for (int c = 0; c < K; ++c) {
          scores[(s * K + pc) * K + c] = base_logits[c] + noise(rng);
        }
      }
    }

    const uint64_t seed = hive::ze::splitmix64(10000 + tr);
    const int64_t base_pos = 5000 + tr * 13;

    // 1) Plain sequential exp_race_draw reference
    std::vector<int32_t> ref_toks;
    for (int s = 0; s < steps; ++s) {
      hive::spec::Dist p = target_p[s];
      ref_toks.push_back(hive::ze::exp_race_draw_lazy(p, seed, base_pos + s, [] { return nullptr; }));
    }

    // 2) ZE tree (with PMI rescoring + arbitrary suffix branch merged in)
    hive::tree::TreeBuildOpts opts;
    opts.use_ze = true;
    opts.ze_seed = seed;
    opts.ze_abs_pos = base_pos;
    opts.ze_beta = 1.0f;
    opts.pmi = &pmi;
    opts.prev2 = 10;
    opts.prev1 = 20;
    auto ze_tree = hive::tree::build_dflash2_tree(
        30, cands.data(), scores.data(), steps, K, 32, 1.6f, 4, 0.015f,
        1.0f, nullptr, 0.02f, 4, 0.f, nullptr, nullptr, &opts);
    std::vector<int32_t> sfx = {cands[0], cands[K + 1], 99999};
    hive::tree::merge_suffix_branch(ze_tree, sfx, 32);

    auto ze_vr = hive::tree::verify_tree_ze(
        ze_tree, seed, base_pos,
        [&](int ni) {
          int d = ze_tree.depth[ni];
          return target_p[std::min(d, steps - 1)];
        },
        [](int) -> const float* { return nullptr; });

    // Every emitted token must be 100% bit-identical to plain sequential exp_race_draw!
    assert(!ze_vr.emitted_tokens.empty());
    for (size_t i = 0; i < ze_vr.emitted_tokens.size() && i < ref_toks.size(); ++i) {
      assert(ze_vr.emitted_tokens[i] == ref_toks[i]);
    }
    ze_acc_sum += ze_vr.n_accepted_drafts;

    // 3) Standard sampled tree baseline
    auto std_tree = hive::tree::build_dflash2_tree(
        30, cands.data(), scores.data(), steps, K, 32, 1.6f, 4, 0.015f,
        1.0f, &rng, 0.02f, 4);
    auto std_vr = hive::tree::verify_tree_sampled(
        std_tree,
        [&](int ni) {
          int d = std_tree.depth[ni];
          return target_p[std::min(d, steps - 1)];
        },
        [](int) -> const float* { return nullptr; },
        rng);
    std_acc_sum += std_vr.n_accepted_drafts;
  }
  double ze_avg = 1.0 + (double)ze_acc_sum / trials;
  double std_avg = 1.0 + (double)std_acc_sum / trials;
  printf("[ze-tree] exact 100%% bit-identical · avg tok/step: ZE=%.3f vs standard=%.3f (+%.1f%%)\n",
         ze_avg, std_avg, 100.0 * (ze_avg - std_avg) / std_avg);
  assert(ze_avg > std_avg);
}

static void test_suffix_v5_sam_and_lockon() {
  // Build a 100K prompt where a 96-token code block appears at position 100 (outside legacy 32K window!).
  std::vector<int32_t> tokens;
  tokens.reserve(100500);
  for (int i = 0; i < 100; ++i) tokens.push_back(10000 + i);
  std::vector<int32_t> block;
  for (int i = 0; i < 96; ++i) {
    block.push_back(500 + i);
    tokens.push_back(500 + i);
  }
  for (int i = 0; i < 99000; ++i) tokens.push_back(20000 + (i % 40000));

  // Append first 14 tokens of `block` as current generation tail, query with 15th token.
  for (int i = 0; i < 14; ++i) tokens.push_back(block[i]);
  int32_t cur_tok = block[14];

  // Legacy 32K linear scanner misses it!
  std::vector<int32_t> old_d;
  std::vector<float> old_c;
  int old_n = hive::suffix::draft(tokens, cur_tok, 15, old_d, old_c);
  assert(old_n == 0);

  // V5 SAM finds it at position 114 and triggers M=32 burst (31 draft tokens)!
  hive::suffix::V5Drafter v5;
  std::vector<int32_t> d1;
  std::vector<float> c1;
  auto r1 = v5.draft(tokens, cur_tok, 31, d1, c1);
  printf("[sfx-v5] step1 match_len=%d pos=%lld drafts=%zu burst=%d locked=%d\n",
         r1.match_len, (long long)r1.match_pos, d1.size(), (int)r1.burst, (int)r1.locked);
  assert(r1.match_len >= 15);
  assert(r1.burst);
  assert(d1.size() == 31);
  for (int i = 0; i < 31; ++i) assert(d1[i] == block[15 + i]);

  // Simulate committing anchor + all 31 accepted drafts, bonus = block[46]
  tokens.push_back(cur_tok);
  for (int i = 0; i < 31; ++i) tokens.push_back(d1[i]);
  int32_t bonus = block[46];
  v5.on_commit(tokens, r1.match_pos, 31, bonus, true);

  // Step 2 must serve via cursor lock-on with next 31 tokens!
  std::vector<int32_t> d2;
  std::vector<float> c2;
  auto r2 = v5.draft(tokens, bonus, 31, d2, c2);
  printf("[sfx-v5] step2 locked=%d burst=%d drafts=%zu\n", (int)r2.locked, (int)r2.burst, d2.size());
  assert(r2.locked);
  assert(r2.burst);
  assert(d2.size() == 31);
  for (int i = 0; i < 31; ++i) assert(d2[i] == block[47 + i]);

  // Simulate rewind/truncation -> SAM rebuilds safely without crash.
  tokens.resize(500);
  v5.clear_lock();
  auto r3 = v5.draft(tokens, 510, 15, d2, c2);
  (void)r3;
}

static void test_pmi_rescore(const hive::pmi::PmiTable& pmi) {
  assert(pmi.valid());
  int32_t ids[3] = {30, 40, 50};
  float probs[3] = {0.33f, 0.34f, 0.33f};
  // In the test GPMI corpus, (10, 20) -> 30 occurs frequently while 40/50 do not after (10, 20).
  pmi.rescore_row(ids, probs, 3, 10, 20, false);
  printf("[pmi] rescored probs after (10,20): p(30)=%.4f p(40)=%.4f p(50)=%.4f\n",
         probs[0], probs[1], probs[2]);
  assert(probs[0] > probs[1] && probs[0] > probs[2]);
  assert(std::fabs((probs[0] + probs[1] + probs[2]) - 1.0f) < 1e-4f);
}

int main(int argc, char** argv) {
  assert(argc >= 2);
  hive::pmi::PmiTable pmi;
  assert(pmi.load(argv[1]));
  test_pmi_rescore(pmi);
  test_ze_distribution();
  test_ze_tree_exact_and_gain(pmi);
  test_suffix_v5_sam_and_lockon();
  printf("ALL_ZE_V5_PMI_CPU_TESTS_PASSED\n");
  return 0;
}
'''


def main() -> int:
    # 1. Self-test build_glimmer_pmi.py
    subprocess.run([sys.executable, str(ROOT / "tools/build_glimmer_pmi.py"), "--self-test"], check=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        corpus = td_path / "corpus.jsonl"
        gpmi = td_path / "test.gpmi"
        with open(corpus, "w", encoding="utf-8") as f:
            for _ in range(40):
                f.write("[10, 20, 30, 40, 50, 10, 20, 30, 41, 51]\n")
        subprocess.run(
            [sys.executable, str(ROOT / "tools/build_glimmer_pmi.py"), str(corpus),
             "--out", str(gpmi), "--vocab-size", "256", "--min-count2", "2", "--min-count3", "2"],
            check=True,
        )
        cpp = td_path / "test_ze_v5_pmi.cpp"
        exe = td_path / "test_ze_v5_pmi"
        cpp.write_text(CPP_SRC, encoding="utf-8")
        subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{ROOT / 'engine/include'}", str(cpp), "-o", str(exe)],
            check=True,
        )
        res = subprocess.run([str(exe), str(gpmi)], check=True, capture_output=True, text=True)
        print(res.stdout, end="")
        assert "ALL_ZE_V5_PMI_CPU_TESTS_PASSED" in res.stdout
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
