// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Standalone CPU unit test for hive::tree::DraftTree builders and lossless greedy/sampled tree verification.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "hive/tree_spec.h"

using namespace hive::tree;

static void test_tree_structure_and_suffix_merge() {
  DraftTree t = build_root_fork_tree(10, {20, 21, 22}, {30, 31}, nullptr, 16);
  assert(t.size() == 6);
  assert(t.parent[0] == -1 && t.depth[0] == 0 && t.anc_mask[0] == 1ULL);
  assert(t.tok[1] == 20 && t.parent[1] == 0 && t.depth[1] == 1 && t.anc_mask[1] == 0b11ULL);
  assert(t.tok[2] == 21 && t.parent[2] == 1 && t.depth[2] == 2 && t.anc_mask[2] == 0b111ULL);
  assert(t.tok[3] == 22 && t.parent[3] == 2 && t.depth[3] == 3 && t.anc_mask[3] == 0b1111ULL);
  // Alt root forks share only root 0 as ancestor
  assert(t.tok[4] == 30 && t.parent[4] == 0 && t.depth[4] == 1 && t.anc_mask[4] == ((1ULL << 4) | 1ULL));
  assert(t.tok[5] == 31 && t.parent[5] == 0 && t.depth[5] == 1 && t.anc_mask[5] == ((1ULL << 5) | 1ULL));

  // Merge suffix sharing prefix [20, 21] then diverging to [99, 100]
  const int added = merge_suffix_branch(t, {20, 21, 99, 100}, 16);
  assert(added == 2);
  assert(t.size() == 8);
  const int n99 = t.find_child(2, 99);
  assert(n99 == 6 && t.depth[n99] == 3);
  assert(t.anc_mask[n99] == (t.anc_mask[2] | (1ULL << n99)));
  const int n100 = t.find_child(n99, 100);
  assert(n100 == 7 && t.depth[n100] == 4);
  assert(t.anc_mask[n100] == (t.anc_mask[n99] | (1ULL << n100)));
  // Duplicate merge adds 0 nodes
  assert(merge_suffix_branch(t, {20, 21, 99, 100}, 16) == 0);
  printf("[PASS] test_tree_structure_and_suffix_merge\n");
}

static void test_dflash2_tree_builder_and_greedy() {
  constexpr int k = 4, K = 4;
  int32_t cands[k * K] = {
      100, 101, 102, 103,
      200, 201, 202, 203,
      300, 301, 302, 303,
      400, 401, 402, 403,
  };
  float scores[k * K * K] = {};
  // Step 0 from anchor: 100 (0.55), 101 (0.35), 102 (0.08), 103 (0.02)
  scores[0] = 3.0f; scores[1] = 2.55f; scores[2] = 1.0f; scores[3] = -0.5f;
  // Step 1 from cand 0 (100): prefers 200; from cand 1 (101): prefers 201
  for (int p = 0; p < K; ++p) {
    for (int c = 0; c < K; ++c) {
      scores[(1 * K + p) * K + c] = (c == p) ? 4.0f : 0.0f;
      scores[(2 * K + p) * K + c] = (c == p) ? 4.0f : 0.0f;
      scores[(3 * K + p) * K + c] = (c == p) ? 4.0f : 0.0f;
    }
  }
  DraftTree tree = build_dflash2_tree(1, cands, scores, k, K, 12, 1.0f, 3, 0.05f);
  assert(tree.size() <= 12 && tree.size() >= 6);
  // Both branch 100->200->300 and branch 101->201->301 must be present!
  const int n101 = tree.find_child(0, 101);
  assert(n101 > 0);
  const int n201 = tree.find_child(n101, 201);
  assert(n201 > 0);
  const int n301 = tree.find_child(n201, 301);
  assert(n301 > 0);

  // Greedy verification chooses the side branch 101 -> 201 -> 301 -> bonus 999
  auto argmax_fn = [&](int node) -> int32_t {
    if (node == 0) return 101;
    if (node == n101) return 201;
    if (node == n201) return 301;
    return 999;
  };
  VerifyResult r = verify_tree_greedy(tree, argmax_fn);
  assert(r.n_accepted_drafts == 3);
  assert(r.accepted_nodes.size() == 4);
  assert(r.accepted_nodes[0] == 0 && r.accepted_nodes[1] == n101 &&
         r.accepted_nodes[2] == n201 && r.accepted_nodes[3] == n301);
  assert(r.emitted_tokens.size() == 4);
  assert(r.emitted_tokens[0] == 101 && r.emitted_tokens[1] == 201 &&
         r.emitted_tokens[2] == 301 && r.emitted_tokens[3] == 999);
  printf("[PASS] test_dflash2_tree_builder_and_greedy\n");
}

static void test_sequoia_sampled_exactness() {
  // Verify Theorem 1 exactness over 500,000 draws for both sparse and dense Dist!
  constexpr int V = 8;
  const float logits[V] = {2.1f, 1.7f, 1.2f, 0.4f, -0.1f, -0.7f, -1.2f, -2.0f};
  double exact_p[V] = {};
  double mx = logits[0], sum = 0.0;
  for (int i = 1; i < V; ++i) mx = std::max(mx, (double)logits[i]);
  for (int i = 0; i < V; ++i) { exact_p[i] = std::exp(logits[i] - mx); sum += exact_p[i]; }
  for (int i = 0; i < V; ++i) exact_p[i] /= sum;

  // Tree with 3 siblings at root (tokens 0, 2, 5 — deliberately non-contiguous & arbitrary order)
  DraftTree t;
  t.reset(99);
  t.add_child(0, 2, 16);
  t.add_child(0, 5, 16);
  t.add_child(0, 0, 16);

  // 1) Sparse Dist test
  {
    hive::spec::Dist sp;
    sp.dense = false;
    sp.total = 1.0;
    for (int i = 0; i < V; ++i) sp.kept.push_back({i, (float)exact_p[i]});

    std::mt19937_64 rng(42);
    std::vector<int64_t> counts(V, 0);
    constexpr int N = 500000;
    for (int iter = 0; iter < N; ++iter) {
      VerifyResult r = verify_tree_sampled(
          t, [&](int) { return sp; }, [&](int) -> const float* { return nullptr; }, rng);
      counts[r.emitted_tokens[0]]++;
    }
    double l1 = 0.0;
    for (int i = 0; i < V; ++i) l1 += std::abs((double)counts[i] / N - exact_p[i]);
    printf("  sparse Sequoia 500K draws L1 error = %.6f\n", l1);
    assert(l1 < 0.005);
  }

  // 2) Dense Dist test
  {
    hive::spec::Dist dn;
    dn.dense = true;
    dn.V = V;
    dn.mx = (float)mx;
    dn.it = 1.0f;
    dn.total = sum;

    std::mt19937_64 rng(1337);
    std::vector<int64_t> counts(V, 0);
    constexpr int N = 500000;
    for (int iter = 0; iter < N; ++iter) {
      VerifyResult r = verify_tree_sampled(
          t, [&](int) { return dn; }, [&](int) -> const float* { return logits; }, rng);
      counts[r.emitted_tokens[0]]++;
    }
    double l1 = 0.0;
    for (int i = 0; i < V; ++i) l1 += std::abs((double)counts[i] / N - exact_p[i]);
    printf("  dense  Sequoia 500K draws L1 error = %.6f\n", l1);
    assert(l1 < 0.005);
  }
  printf("[PASS] test_sequoia_sampled_exactness\n");
}

static void test_hybrid_specinfer_sequoia_exactness() {
  // Verify exactness of Hybrid SpecInfer (ch[0] ~ q0) + Residual Sequoia (ch[1..m-1]) over 500K draws!
  constexpr int V = 8;
  const float p_logits[V] = {2.1f, 1.8f, 1.1f, 0.5f, -0.2f, -0.6f, -1.3f, -2.1f};
  const float q_logits[V] = {1.5f, 2.3f, 0.6f, 0.9f, -0.1f, -0.5f, -1.0f, -1.8f};  // intentionally mismatched q!
  double exact_p[V] = {}, exact_q[V] = {};
  double pmx = p_logits[0], qmx = q_logits[0], psum = 0.0, qsum = 0.0;
  for (int i = 1; i < V; ++i) { pmx = std::max(pmx, (double)p_logits[i]); qmx = std::max(qmx, (double)q_logits[i]); }
  for (int i = 0; i < V; ++i) {
    exact_p[i] = std::exp(p_logits[i] - pmx); psum += exact_p[i];
    exact_q[i] = std::exp(q_logits[i] - qmx); qsum += exact_q[i];
  }
  for (int i = 0; i < V; ++i) { exact_p[i] /= psum; exact_q[i] /= qsum; }

  hive::spec::Dist q0;
  q0.dense = false; q0.total = 1.0;
  for (int i = 0; i < V; ++i) q0.kept.push_back({i, (float)exact_q[i]});

  for (int dense_mode = 0; dense_mode <= 1; ++dense_mode) {
    hive::spec::Dist pd;
    if (!dense_mode) {
      pd.dense = false; pd.total = 1.0;
      for (int i = 0; i < V; ++i) pd.kept.push_back({i, (float)exact_p[i]});
    } else {
      pd.dense = true; pd.V = V; pd.mx = (float)pmx; pd.it = 1.0f; pd.total = psum;
    }

    std::mt19937_64 rng(777 + dense_mode);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<int64_t> counts(V, 0);
    int64_t accepted_total = 0;
    constexpr int N = 500000;
    for (int iter = 0; iter < N; ++iter) {
      // Draw ch[0] ~ q0, plus 2 deterministic side forks (top tokens excluding ch[0])
      double u = uni(rng), cdf = 0.0;
      int c0 = V - 1;
      for (int i = 0; i < V; ++i) { cdf += exact_q[i]; if (u < cdf) { c0 = i; break; } }
      DraftTree t;
      t.reset(99);
      t.node_q[0] = q0;
      t.add_child(0, c0, 16);
      t.add_child(0, (c0 == 0) ? 1 : 0, 16);
      t.add_child(0, (c0 == 2) ? 3 : 2, 16);

      VerifyResult r = verify_tree_sampled(
          t, [&](int) { return pd; }, [&](int) -> const float* { return p_logits; }, rng);
      counts[r.emitted_tokens[0]]++;
      accepted_total += r.n_accepted_drafts;
    }
    double l1 = 0.0;
    for (int i = 0; i < V; ++i) l1 += std::abs((double)counts[i] / N - exact_p[i]);
    printf("  hybrid SpecInfer+Sequoia (%s) 500K draws L1 = %.6f · accept_rate = %.4f\n",
           dense_mode ? "dense " : "sparse", l1, (double)accepted_total / N);
    assert(l1 < 0.005);
  }
  printf("[PASS] test_hybrid_specinfer_sequoia_exactness\n");
}

static void test_adaptive_spine_reallocation() {
  // High-entropy sampled drafts (K=8 uniform -> step prob 0.125, cumulative prob after 4 steps = 0.00024 < 0.02):
  // adaptive spine_min_prob=0.02 must stop the dead tail at depth 4 and reallocate budget to root/early forks,
  // whereas confident drafts (top cand prob ~0.95) must keep the full k=15 spine!
  constexpr int k = 15, K = 8;
  std::vector<int32_t> cands(k * K);
  for (int s = 0; s < k; ++s)
    for (int c = 0; c < K; ++c) cands[s * K + c] = 1000 + s * 100 + c;

  std::vector<float> flat_scores(k * K * K, 1.0f);  // uniform entropy
  std::mt19937_64 rng1(123), rng2(123);
  DraftTree fixed_t = build_dflash2_tree(1, cands.data(), flat_scores.data(), k, K, 32, 1.6f, 4, 0.005f, 1.0f, &rng1, 0.f, 4);
  DraftTree adapt_t = build_dflash2_tree(1, cands.data(), flat_scores.data(), k, K, 32, 1.6f, 4, 0.005f, 1.0f, &rng2, 0.02f, 4);
  assert(fixed_t.max_depth() == 15);
  assert(adapt_t.max_depth() < 15);
  // Adaptive tree must place strictly more nodes in shallow depths (depth <= 3) than the fixed 15-deep spine tree
  int shallow_fixed = 0, shallow_adapt = 0;
  for (int16_t d : fixed_t.depth) if (d >= 1 && d <= 3) ++shallow_fixed;
  for (int16_t d : adapt_t.depth) if (d >= 1 && d <= 3) ++shallow_adapt;
  assert(shallow_adapt > shallow_fixed);

  // High-confidence scores: top candidate has +6.0 logit margin -> full depth 15 preserved
  std::vector<float> conf_scores(k * K * K, 0.0f);
  for (int s = 0; s < k; ++s)
    for (int p = 0; p < K; ++p) conf_scores[(s * K + p) * K + 0] = 6.0f;
  std::mt19937_64 rng3(456);
  DraftTree conf_t = build_dflash2_tree(1, cands.data(), conf_scores.data(), k, K, 32, 1.6f, 4, 0.015f, 1.0f, &rng3, 0.02f, 4);
  assert(conf_t.max_depth() == 15);
  printf("[PASS] test_adaptive_spine_reallocation (shallow nodes %d -> %d, confident depth %d)\n",
         shallow_fixed, shallow_adapt, conf_t.max_depth());
}

int main() {
  test_tree_structure_and_suffix_merge();
  test_dflash2_tree_builder_and_greedy();
  test_sequoia_sampled_exactness();
  test_hybrid_specinfer_sequoia_exactness();
  test_adaptive_spine_reallocation();
  printf("ALL TREE SPEC CPU TESTS PASSED!\n");
  return 0;
}
