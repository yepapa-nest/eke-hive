// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// CPU unit tests for family-agnostic EAGLE-3 Multi-Layer Feature Fusion, token-conditioned tree builder,
// and multi-branch Suffix Automaton (`V5Drafter::draft_multi`) fusion.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "hive/eagle3_spec.h"
#include "hive/suffix_draft.h"

int main() {
  // 1. Canonical EAGLE-3 3-layer tap selection & parser
  {
    const auto t28 = hive::eagle3::default_tap_layers(28);
    assert(t28[0] == 1 && t28[1] == 14 && t28[2] == 25);
    const auto t42 = hive::eagle3::default_tap_layers(42);
    assert(t42[0] == 2 && t42[1] == 21 && t42[2] == 39);

    std::array<int, 3> parsed{};
    assert(hive::eagle3::parse_tap_spec("auto", 42, parsed));
    assert(parsed == t42);
    assert(hive::eagle3::parse_tap_spec("39,2,21", 42, parsed));
    assert(parsed[0] == 2 && parsed[1] == 21 && parsed[2] == 39);
    assert(!hive::eagle3::parse_tap_spec("2,21,42", 42, parsed));
  }

  // 2. Compact draft-to-target (`d2t`) mapping & dynamic budget controller
  {
    const int32_t d2t[5] = {3, 11, 40, 102, 995};
    assert(hive::eagle3::map_draft_to_target(0, d2t, 5, 2048) == 3);
    assert(hive::eagle3::map_draft_to_target(2, d2t, 5, 2048) == 42);
    assert(hive::eagle3::map_draft_to_target(4, d2t, 5, 2048) == 999);
    assert(hive::eagle3::optimal_tree_budget(0.8f, 16, 8, 24) == 8);
    assert(hive::eagle3::optimal_tree_budget(3.2f, 16, 8, 24) == 20);
    assert(hive::eagle3::optimal_tree_budget(6.2f, 16, 8, 24) == 12);
  }

  // 3. Token-conditioned autoregressive DraftTree builder (greedy & sampled lossless `node_q`)
  {
    auto proposer = [](int step, int32_t parent_tok, int32_t* out_ids, float* out_logits, int max_k) -> int {
      const int k = std::min(max_k, 8);
      for (int i = 0; i < k; ++i) {
        out_ids[i] = ((parent_tok * 31 + step * 7 + i + 1) % 250) + 1;
        // Fork uncertainly at step 0, become confident at deeper steps.
        out_logits[i] = (step == 0) ? (3.0f - 0.55f * i) : (6.0f - 2.5f * i);
      }
      return k;
    };

    const auto gtree = hive::eagle3::build_conditioned_tree(10, 6, 16, proposer, 0.f, nullptr, 3, 8);
    assert(gtree.size() >= 8 && gtree.size() <= 16);
    assert(gtree.max_depth() == 6);  // spine headroom reservation preserved full depth 6!
    assert(gtree.children[0].size() >= 2);

    std::mt19937_64 rng(42);
    const auto stree = hive::eagle3::build_conditioned_tree(10, 5, 16, proposer, 0.7f, &rng, 3, 8);
    assert(stree.size() >= 6 && stree.size() <= 16);
    assert(stree.node_q[0].valid());
    double qsum = 0.0;
    for (const auto& kv : stree.node_q[0].kept) qsum += kv.second;
    assert(std::fabs(qsum - 1.0) < 1e-5);
  }

  // 4. Multi-branch Suffix Automaton (`V5Drafter::draft_multi`) + `merge_suffix_branch`
  {
    std::vector<int32_t> hist = {
        1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 99,
        1, 2, 3, 4, 5, 6, 20, 21, 22, 23, 98,
        1, 2, 3, 4, 5, 6, 30, 31, 32, 33, 97,
        7, 1, 2, 3, 4, 5
    };
    hive::suffix::V5Drafter v5;
    std::vector<int32_t> primary;
    std::vector<float> conf;
    const auto res = v5.draft(hist, /*anchor=*/6, /*max_drafts=*/4, primary, conf);
    assert(res.match_len >= 6 && !primary.empty());
    assert(primary[0] == 30);

    std::vector<std::vector<int32_t>> branches;
    v5.draft_multi(hist, /*anchor=*/6, /*max_drafts=*/4, /*max_branches=*/2, primary[0], branches);
    assert(branches.size() == 2);
    assert(branches[0][0] == 20 && branches[1][0] == 10);

    hive::tree::DraftTree dtree;
    dtree.reset(6);
    hive::tree::merge_suffix_branch(dtree, primary, 16);
    for (const auto& br : branches) hive::tree::merge_suffix_branch(dtree, br, 16);
    assert(dtree.children[0].size() == 3);
  }

  // 5. Long-context dynamic min_match & burst threshold scaling (`effective_min_match`, `effective_burst_match`)
  {
    assert(hive::suffix::effective_min_match(4096, 6) == 6);
    assert(hive::suffix::effective_min_match(40960, 6) == 8);
    assert(hive::suffix::effective_min_match(96000, 6) == 10);
    assert(hive::suffix::effective_min_match(180000, 6) == 12);
    assert(hive::suffix::effective_burst_match(4096, 12) == 12);
    assert(hive::suffix::effective_burst_match(180000, 12) == 20);

    // Build a 140K history with both an incidental 8-token collision and a genuine 22-token repeated block.
    std::vector<int32_t> long_hist(140000);
    for (size_t i = 0; i < long_hist.size(); ++i) long_hist[i] = static_cast<int32_t>(1000 + ((i * 7919 + (i >> 5) * 131) % 50000));
    for (int j = 0; j < 8; ++j) long_hist[120000 + j] = 90000 + j;
    for (int j = 0; j < 35; ++j) long_hist[125000 + j] = 91000 + j;
    // Tail matches only 8 tokens (90000..90007) -> must be ignored at 140K (mm = 12).
    for (int j = 0; j < 7; ++j) long_hist[long_hist.size() - 7 + j] = 90000 + j;
    hive::suffix::V5Drafter v5_long;
    std::vector<int32_t> d_short;
    std::vector<float> c_short;
    const auto r_inc = v5_long.draft(long_hist, /*cur_tok=*/90007, /*max_k=*/23, d_short, c_short);
    assert(r_inc.match_len == 0 && d_short.empty());

    // Append a genuine 22-token repeated span (91000..91021) -> must match AND trigger burst at 140K (burst_mm = 20).
    for (int j = 0; j < 21; ++j) long_hist.push_back(91000 + j);
    const auto r_true = v5_long.draft(long_hist, /*cur_tok=*/91021, /*max_k=*/10, d_short, c_short);
    assert(r_true.match_len >= 22 && r_true.burst && d_short.size() == 10 && d_short[0] == 91022);
  }

  // 6. V5Drafter high-degree state cloning (inline k0/k1 + overflow arena + >1024 root vocabulary rehash) & SmallChildren::erase
  {
    std::vector<int32_t> h;
    h.reserve(4096);
    for (int i = 0; i < 1500; ++i) h.push_back(2000 + i);  // forces root_ht_ rehash past initial 512 capacity
    // Repeat prefix [10, 11, 12, 13, 14, 15] followed by 6 distinct continuations so internal SAM states spill to ov_ and clone!
    for (int br = 0; br < 6; ++br) {
      for (int j = 0; j < 6; ++j) h.push_back(10 + j);
      for (int j = 0; j < 5; ++j) h.push_back(500 + br * 20 + j);
    }
    for (int j = 0; j < 5; ++j) h.push_back(10 + j);
    hive::suffix::V5Drafter v5_ov;
    std::vector<int32_t> dp;
    std::vector<float> cp;
    const auto rp = v5_ov.draft(h, /*cur_tok=*/15, /*max_k=*/4, dp, cp, /*min_m=*/6);
    assert(rp.match_len >= 6 && dp.size() == 4 && dp[0] == 600);
    std::vector<std::vector<int32_t>> mbs;
    v5_ov.draft_multi(h, /*cur_tok=*/15, /*max_k=*/4, /*max_branches=*/2, dp[0], mbs, /*min_m=*/6);
    assert(mbs.size() == 2 && mbs[0][0] == 580 && mbs[1][0] == 560);

    hive::tree::DraftTree tr;
    tr.reset(15);
    for (int c = 0; c < 6; ++c) tr.add_child(0, 700 + c, 16);
    assert(tr.size() == 7 && tr.children[0].size() == 6);
    tr.truncate(4);
    assert(tr.size() == 4 && tr.children[0].size() == 3);
  }

  std::printf("eagle3_spec & multi-branch suffix: ok\n");
  return 0;
}
