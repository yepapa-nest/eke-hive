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

static void test_traversal_exact_and_opt_tree() {
  // 1) 100,000-trial joint Markov exactness proof for verify_tree_traversal vs exact target P(t1) * P(t2 | t1).
  // Use V = 5 tokens (IDs 0..4) with non-uniform conditional transitions P(t2 | t1) and mismatched draft q so
  // both spine rescue (later high p/q rescuing earlier dip) and residual side-branch continuation are heavily exercised.
  constexpr int V = 5;
  const double P0[V] = {0.34, 0.26, 0.18, 0.13, 0.09};
  const double Q0[V] = {0.20, 0.35, 0.20, 0.15, 0.10};
  const double P1[V][V] = {
      {0.10, 0.42, 0.22, 0.16, 0.10},
      {0.38, 0.12, 0.25, 0.15, 0.10},
      {0.20, 0.28, 0.10, 0.27, 0.15},
      {0.15, 0.20, 0.35, 0.12, 0.18},
      {0.25, 0.18, 0.17, 0.28, 0.12},
  };
  const double Q1[V][V] = {
      {0.22, 0.25, 0.23, 0.18, 0.12},
      {0.22, 0.28, 0.20, 0.18, 0.12},
      {0.25, 0.18, 0.22, 0.17, 0.18},
      {0.24, 0.22, 0.20, 0.20, 0.14},
      {0.16, 0.25, 0.22, 0.17, 0.20},
  };
  const double P2[V][V] = {
      {0.45, 0.20, 0.15, 0.12, 0.08},
      {0.15, 0.40, 0.20, 0.15, 0.10},
      {0.12, 0.18, 0.42, 0.18, 0.10},
      {0.10, 0.15, 0.20, 0.40, 0.15},
      {0.18, 0.12, 0.15, 0.20, 0.35},
  };

  auto mk_dist = [&](const double* arr) {
    std::vector<std::pair<int32_t, float>> v;
    for (int i = 0; i < V; ++i) v.push_back({i, (float)arr[i]});
    return make_sparse_dist(v);
  };
  const hive::spec::Dist dp0 = mk_dist(P0);
  const hive::spec::Dist dq0 = mk_dist(Q0);
  hive::spec::Dist dp1[V], dq1[V], dp2[V];
  for (int i = 0; i < V; ++i) {
    dp1[i] = mk_dist(P1[i]);
    dq1[i] = mk_dist(Q1[i]);
    dp2[i] = mk_dist(P2[i]);
  }

  std::mt19937_64 rng(2026122401ULL);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  auto sample_arr = [&](const double* arr) -> int32_t {
    double u = uni(rng), c = 0.0;
    for (int i = 0; i < V; ++i) { c += arr[i]; if (u < c) return i; }
    return V - 1;
  };

  const int N = 100000;
  int cnt1[V] = {};
  int cnt12[V][V] = {};
  long trav_acc = 0, std_acc = 0;

  for (int tr = 0; tr < N; ++tr) {
    // Build a sampled 3-level spine (0 -> n1 -> n2 -> n3) plus side forks at depth 1 and 2.
    const int32_t x1 = sample_arr(Q0);
    const int32_t x2 = sample_arr(Q1[x1]);
    const int32_t x3 = sample_arr(Q1[x2]);
    hive::tree::DraftTree tree;
    tree.reset(0);
    tree.node_q[0] = dq0;
    const int n1 = tree.add_child(0, x1, 32);
    tree.node_q[n1] = dq1[x1];
    const int n2 = tree.add_child(n1, x2, 32);
    tree.node_q[n2] = dq1[x2];
    tree.add_child(n2, x3, 32);
    // Add 2 side siblings at root (depth 1) with their own depth-2 children
    for (int s = 1; s <= 2; ++s) {
      int32_t alt1 = (x1 + s) % V;
      int sn = tree.add_child(0, alt1, 32);
      if (sn > 0) {
        tree.add_child(sn, (alt1 + 1) % V, 32);
        tree.add_child(sn, (alt1 + 2) % V, 32);
      }
    }
    // Add 1 side sibling under n1 (depth 2)
    int sn2 = tree.add_child(n1, (x2 + 1) % V, 32);
    if (sn2 > 0) tree.add_child(sn2, (x2 + 2) % V, 32);

    auto dist_fn = [&](int ni) -> hive::spec::Dist {
      const int d = tree.depth[ni];
      if (d == 0) return dp0;
      if (d == 1) return dp1[tree.tok[ni]];
      return dp2[tree.tok[ni]];
    };
    auto no_dense = [](int) -> const float* { return nullptr; };

    auto vr = hive::tree::verify_tree_traversal(tree, dist_fn, no_dense, rng);
    assert(!vr.emitted_tokens.empty());
    trav_acc += vr.n_accepted_drafts;

    const int32_t t1 = vr.emitted_tokens[0];
    assert(t1 >= 0 && t1 < V);
    ++cnt1[t1];
    int32_t t2 = -1;
    if (vr.emitted_tokens.size() >= 2) {
      t2 = vr.emitted_tokens[1];
    } else {
      t2 = sample_arr(P1[t1]);
    }
    assert(t2 >= 0 && t2 < V);
    ++cnt12[t1][t2];

    // Also measure standard top-down verify_tree_sampled on the exact same tree
    if (tr < 20000) {
      auto vr_std = hive::tree::verify_tree_sampled(tree, dist_fn, no_dense, rng);
      std_acc += vr_std.n_accepted_drafts;
    }
  }

  double chi1 = 0.0, maxe1 = 0.0;
  for (int i = 0; i < V; ++i) {
    double exp_c = N * P0[i];
    double d = cnt1[i] - exp_c;
    chi1 += (d * d) / exp_c;
    maxe1 = std::max(maxe1, std::fabs((double)cnt1[i] / N - P0[i]));
  }
  double chi12 = 0.0, maxe12 = 0.0;
  for (int i = 0; i < V; ++i) {
    for (int j = 0; j < V; ++j) {
      double p_ij = P0[i] * P1[i][j];
      double exp_c = N * p_ij;
      double d = cnt12[i][j] - exp_c;
      chi12 += (d * d) / exp_c;
      maxe12 = std::max(maxe12, std::fabs((double)cnt12[i][j] / N - p_ij));
    }
  }
  double trav_avg = 1.0 + (double)trav_acc / N;
  double std_avg = 1.0 + (double)std_acc / 20000.0;
  printf("[traversal] N=%d chi1=%.3f (maxe=%.5f) chi12=%.3f (maxe=%.5f) · 1+acc trav=%.4f vs std=%.4f\n",
         N, chi1, maxe1, chi12, maxe12, trav_avg, std_avg);
  // df=4 (99.9% = 18.47), df=24 (99.9% = 51.18)
  assert(chi1 < 18.5 && maxe1 < 0.008);
  assert(chi12 < 51.0 && maxe12 < 0.005);
  assert(trav_avg > std_avg);

  // 2) OPT-Tree builder test: high-entropy flat scores should expand wider shallow fanout and respect B=48/64.
  const int K = 16, steps = 8;
  std::vector<int32_t> cands(steps * K);
  std::vector<float> scores(steps * K * K, 0.f);
  for (int s = 0; s < steps; ++s) {
    for (int c = 0; c < K; ++c) cands[s * K + c] = 1000 + s * 32 + c;
    for (int pc = 0; pc < K; ++pc) {
      for (int c = 0; c < K; ++c) scores[(s * K + pc) * K + c] = 1.8f - 0.12f * c;
    }
  }
  hive::tree::TreeBuildOpts opt_off{}, opt_on{};
  opt_on.opt_tree = true;
  auto t_base = hive::tree::build_dflash2_tree(
      1, cands.data(), scores.data(), steps, K, 32, 1.6f, 4, 0.015f, 1.0f, &rng, 0.02f, 4, 0.f, nullptr, nullptr, &opt_off);
  auto t_opt48 = hive::tree::build_dflash2_tree(
      1, cands.data(), scores.data(), steps, K, 48, 1.6f, 4, 0.015f, 1.0f, &rng, 0.02f, 4, 0.f, nullptr, nullptr, &opt_on);
  auto t_opt64 = hive::tree::build_dflash2_tree(
      1, cands.data(), scores.data(), steps, K, 64, 1.6f, 4, 0.015f, 1.0f, &rng, 0.02f, 4, 0.f, nullptr, nullptr, &opt_on);
  printf("[opt-tree] root_deg: base32=%zu opt48=%zu opt64=%zu · sizes: %d / %d / %d\n",
         t_base.children[0].size(), t_opt48.children[0].size(), t_opt64.children[0].size(),
         t_base.size(), t_opt48.size(), t_opt64.size());
  assert(t_opt48.size() == 48);
  assert(t_opt64.size() == 64);
  assert(t_opt48.children[0].size() > t_base.children[0].size());
  assert(t_opt64.children[0].size() >= t_opt48.children[0].size());
  for (int i = 1; i < t_opt64.size(); ++i) {
    assert(t_opt64.parent[i] >= 0 && t_opt64.parent[i] < i);
  }
}

static void test_allnode_q_exact_and_gain() {
  // 100,000-trial joint Markov exactness proof for build_dflash2_tree(..., allnode_q=true) + verify_tree_sampled!
  // Every internal node (both spine AND side branches) gets its own sampled primary child ch[0] ~ node_q[u].
  constexpr int K = 5;
  constexpr int steps = 4;
  const double P0[K] = {0.32, 0.25, 0.19, 0.14, 0.10};
  const double P1[K][K] = {
      {0.12, 0.36, 0.24, 0.16, 0.12},
      {0.34, 0.14, 0.24, 0.16, 0.12},
      {0.18, 0.28, 0.14, 0.25, 0.15},
      {0.15, 0.20, 0.32, 0.15, 0.18},
      {0.26, 0.18, 0.16, 0.26, 0.14},
  };
  // Slightly perturbed draft logits (log P + bias)
  std::vector<int32_t> cands(steps * K);
  std::vector<float> scores(steps * K * K, 0.f);
  for (int s = 0; s < steps; ++s) {
    for (int c = 0; c < K; ++c) cands[s * K + c] = c;
    for (int pc = 0; pc < K; ++pc) {
      for (int c = 0; c < K; ++c) {
        double pr = (s == 0) ? P0[c] : P1[pc][c];
        double bias = (c == ((pc + 1) % K)) ? 0.25 : ((c == 0) ? -0.15 : 0.0);
        scores[(s * K + pc) * K + c] = (float)(std::log(pr) + bias);
      }
    }
  }
  auto mk_dist = [&](const double* arr) {
    std::vector<std::pair<int32_t, float>> v;
    for (int i = 0; i < K; ++i) v.push_back({i, (float)arr[i]});
    return make_sparse_dist(v);
  };
  const hive::spec::Dist dp0 = mk_dist(P0);
  hive::spec::Dist dp1[K];
  for (int i = 0; i < K; ++i) dp1[i] = mk_dist(P1[i]);

  std::mt19937_64 rng(2026122499ULL);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  auto sample_arr = [&](const double* arr) -> int32_t {
    double u = uni(rng), c = 0.0;
    for (int i = 0; i < K; ++i) { c += arr[i]; if (u < c) return i; }
    return K - 1;
  };

  hive::tree::TreeBuildOpts an_opts{}, std_opts{};
  an_opts.allnode_q = true;
  const int N = 100000;
  int cnt1[K] = {};
  int cnt12[K][K] = {};
  long an_acc = 0, std_acc = 0;
  int side_q_seen = 0;

  for (int tr = 0; tr < N; ++tr) {
    auto tree = hive::tree::build_dflash2_tree(
        0, cands.data(), scores.data(), steps, K, 16, 1.6f, 4, 0.015f, 1.0f, &rng, 0.02f, 4, 0.f, nullptr, nullptr, &an_opts);
    // Verify side branches at depth 1 also received valid node_q!
    if (tree.children[0].size() >= 2 && tree.node_q[tree.children[0][1]].valid()) ++side_q_seen;
    auto dist_fn = [&](int ni) -> hive::spec::Dist {
      return (tree.depth[ni] == 0) ? dp0 : dp1[tree.tok[ni]];
    };
    auto vr = hive::tree::verify_tree_sampled(tree, dist_fn, [](int) -> const float* { return nullptr; }, rng);
    an_acc += vr.n_accepted_drafts;
    const int32_t t1 = vr.emitted_tokens[0];
    ++cnt1[t1];
    const int32_t t2 = (vr.emitted_tokens.size() >= 2) ? vr.emitted_tokens[1] : sample_arr(P1[t1]);
    ++cnt12[t1][t2];

    if (tr < 25000) {
      auto stree = hive::tree::build_dflash2_tree(
          0, cands.data(), scores.data(), steps, K, 16, 1.6f, 4, 0.015f, 1.0f, &rng, 0.02f, 4, 0.f, nullptr, nullptr, &std_opts);
      auto svr = hive::tree::verify_tree_sampled(stree, [&](int ni) -> hive::spec::Dist {
        return (stree.depth[ni] == 0) ? dp0 : dp1[stree.tok[ni]];
      }, [](int) -> const float* { return nullptr; }, rng);
      std_acc += svr.n_accepted_drafts;
    }
  }
  double chi1 = 0.0, chi12 = 0.0, maxe12 = 0.0;
  for (int i = 0; i < K; ++i) {
    double e1 = N * P0[i];
    chi1 += (cnt1[i] - e1) * (cnt1[i] - e1) / e1;
    for (int j = 0; j < K; ++j) {
      double p_ij = P0[i] * P1[i][j];
      double e12 = N * p_ij;
      chi12 += (cnt12[i][j] - e12) * (cnt12[i][j] - e12) / e12;
      maxe12 = std::max(maxe12, std::fabs((double)cnt12[i][j] / N - p_ij));
    }
  }
  double an_avg = 1.0 + (double)an_acc / N;
  double std_avg = 1.0 + (double)std_acc / 25000.0;
  printf("[allnode-q] N=%d chi1=%.3f chi12=%.3f (maxe=%.5f) side_q_rate=%.2f%% · B=16 1+acc an=%.4f vs std=%.4f\n",
         N, chi1, chi12, maxe12, 100.0 * side_q_seen / N, an_avg, std_avg);
  assert(side_q_seen > N / 2);
  assert(chi1 < 18.5);
  assert(chi12 < 51.0 && maxe12 < 0.005);
  assert(an_avg > std_avg);
}

int main(int argc, char** argv) {
  assert(argc >= 2);
  hive::pmi::PmiTable pmi;
  assert(pmi.load(argv[1]));
  test_pmi_rescore(pmi);
  test_ze_distribution();
  test_ze_tree_exact_and_gain(pmi);
  test_suffix_v5_sam_and_lockon();
  test_traversal_exact_and_opt_tree();
  test_allnode_q_exact_and_gain();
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
