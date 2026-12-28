// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Family-agnostic EAGLE-3 Multi-Layer Feature Fusion & Training-Time Test (TTT) tree drafting specification:
//   - Canonical 3-tap target hidden-state selection (low / mid / high layers) -> 3H -> H fusion descriptor
//   - Optional compact draft-to-target vocabulary mapping (`d2t` offset table)
//   - Token-conditioned multi-branch DraftTree construction with spine-depth reservation and exact per-node `node_q`
//   - Dynamic roofline-aware tree budget controller.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "hive/tree_spec.h"

namespace hive::eagle3 {

struct Eagle3Config {
  int n_target_layers = 0;
  int hidden_size = 0;
  int target_vocab_size = 0;
  int draft_vocab_size = 0;      // <= target_vocab_size; equal means identity mapping
  int ttt_rollout_steps = 7;     // training-time test self-rollout horizon
  std::array<int, 3> tap_layers{0, 0, 0};  // sorted {low, mid, high} target layer indices

  bool uses_compact_vocab() const {
    return draft_vocab_size > 0 && draft_vocab_size < target_vocab_size;
  }
  int fuse_in_dim() const { return hidden_size * 3; }
};

// Select canonical EAGLE-3 (low, mid, high) hidden tap indices for any N-layer transformer backbone.
inline std::array<int, 3> default_tap_layers(int n_target_layers) {
  if (n_target_layers <= 3) {
    const int last = std::max(0, n_target_layers - 1);
    return {0, std::min(1, last), last};
  }
  const int low = std::clamp(n_target_layers / 16, 1, 2);
  const int mid = std::clamp(n_target_layers / 2, low + 1, n_target_layers - 2);
  const int high = std::clamp(n_target_layers - 3, mid + 1, n_target_layers - 1);
  return {low, mid, high};
}

// Parse `"auto"` or `"low,mid,high"` into validated target layer indices in `[0, n_target_layers)`.
inline bool parse_tap_spec(const char* spec, int n_target_layers, std::array<int, 3>& out) {
  if (n_target_layers <= 0) return false;
  if (!spec || !*spec || std::strcmp(spec, "auto") == 0) {
    out = default_tap_layers(n_target_layers);
    return true;
  }
  int a = -1, b = -1, c = -1;
  if (std::sscanf(spec, "%d,%d,%d", &a, &b, &c) != 3) return false;
  if (a < 0 || b < 0 || c < 0 || a >= n_target_layers || b >= n_target_layers || c >= n_target_layers) return false;
  out = {a, b, c};
  std::sort(out.begin(), out.end());
  return (n_target_layers < 3) || (out[0] < out[1] && out[1] < out[2]);
}

// Map a compact EAGLE-3 draft token index `[0, draft_vocab)` to full target token ID `[0, target_vocab)`.
// Follow EAGLE-3's `target_id = draft_id + d2t_offset[draft_id]` representation (or identity if `d2t_offset == nullptr`).
inline int32_t map_draft_to_target(int32_t draft_id, const int32_t* d2t_offset,
                                   int draft_vocab, int target_vocab) {
  if (draft_id < 0 || target_vocab <= 0) return 0;
  if (!d2t_offset || draft_vocab <= 0 || draft_vocab >= target_vocab) {
    return std::clamp<int32_t>(draft_id, 0, target_vocab - 1);
  }
  const int32_t clamped = std::clamp<int32_t>(draft_id, 0, draft_vocab - 1);
  return std::clamp<int32_t>(clamped + d2t_offset[clamped], 0, target_vocab - 1);
}

// Dynamic roofline-aware tree verification budget controller:
//   - When EMA accepted draft tokens is very low (< 1.25), shrink toward `min_budget` to avoid verify bloat.
//   - In the high-value branching regime (1.6 .. 4.8), allocate full `base_budget` (or up to `max_budget` when branching pays off).
//   - When ultra-confident deterministic runs already accept >= 5.8 tokens/step, cap near `max(min_budget, base_budget - 4)`.
inline int optimal_tree_budget(float ema_accepted_drafts, int base_budget,
                               int min_budget = 8, int max_budget = 32) {
  const int lo = std::clamp(min_budget, 2, hive::tree::kMaxTreeNodes);
  const int hi = std::clamp(std::max(min_budget, max_budget), lo, hive::tree::kMaxTreeNodes);
  const int base = std::clamp(base_budget, lo, hi);
  if (ema_accepted_drafts < 1.25f) return std::max(lo, base / 2);
  if (ema_accepted_drafts >= 5.8f) return std::clamp(base - 4, lo, hi);
  if (ema_accepted_drafts >= 2.4f && ema_accepted_drafts <= 4.8f) {
    return std::min(hi, base + 4);
  }
  return base;
}

// Callback signature returning top-K `(target_ids[0..K-1], logits[0..K-1])` conditioned on `(depth_step, parent_token_id)`.
using BranchProposerFn = std::function<int(int step, int32_t parent_tok, int32_t* out_ids, float* out_logits, int max_k)>;

// Family-agnostic token-conditioned autoregressive DraftTree builder with spine reservation and lossless per-node `node_q`.
inline hive::tree::DraftTree build_conditioned_tree(int32_t anchor_tok, int max_depth, int budget,
                                                    const BranchProposerFn& proposer,
                                                    float sample_temp = 0.f,
                                                    std::mt19937_64* sample_rng = nullptr,
                                                    int max_frontier_branches = 3,
                                                    int top_k = 16) {
  hive::tree::DraftTree tree;
  tree.reset(anchor_tok);
  const int cap = std::clamp(budget, 2, hive::tree::kMaxTreeNodes);
  const int Q = std::clamp(max_depth, 1, 16);
  const int K = std::clamp(top_k, 2, 32);
  const int br_lim = std::clamp(max_frontier_branches, 1, 8);
  const bool do_sample = (sample_temp > 0.f && sample_rng != nullptr);
  const float inv_st = (sample_temp > 0.f) ? (1.f / (sample_temp * hive::tree::q_temp_scale())) : 1.0f;
  const float inv_true = (sample_temp > 0.f) ? std::min(1.25f, 1.f / sample_temp) : 1.0f;

  struct ActiveNode {
    int nid;
    float reach;
    bool on_spine;
  };
  std::vector<ActiveNode> frontier{{0, 1.0f, true}};
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  for (int step = 0; step < Q && !frontier.empty() && tree.size() < cap; ++step) {
    const int spine_reserve = std::max(0, Q - 1 - step);
    const int sib_cap = std::max(2, cap - spine_reserve);
    std::vector<ActiveNode> next_pool;
    next_pool.reserve(frontier.size() * 4);

    for (const auto& fn : frontier) {
      if (tree.size() >= cap) break;
      int32_t ids[32];
      float sc[32];
      const int got = std::clamp(proposer(step, tree.tok[fn.nid], ids, sc, K), 0, K);
      if (got <= 0) continue;

      float probs[32], tprobs[32];
      int order[32], torder[32];
      auto norm_row = [&](float it, float* out_p, int* ord) {
        float mx = sc[0];
        for (int i = 1; i < got; ++i) mx = std::max(mx, sc[i]);
        float sum = 0.f;
        for (int i = 0; i < got; ++i) {
          out_p[i] = std::isfinite(sc[i]) ? std::exp((sc[i] - mx) * it) : 0.f;
          sum += out_p[i];
          ord[i] = i;
        }
        const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
        for (int i = 0; i < got; ++i) out_p[i] *= inv;
        std::sort(ord, ord + got, [&](int a, int b) { return out_p[a] > out_p[b]; });
      };
      norm_row(do_sample ? inv_st : inv_true, probs, order);
      norm_row(inv_true, tprobs, torder);

      if (do_sample) {
        const double rv = uni(*sample_rng);
        double cdf = 0.0;
        int chosen = order[0];
        for (int i = 0; i < got; ++i) {
          cdf += probs[i];
          if (rv < cdf) { chosen = i; break; }
        }
        const int lim0 = fn.on_spine ? cap : sib_cap;
        if (tree.size() >= lim0) continue;
        const int nid0 = tree.add_child(fn.nid, ids[chosen], lim0);
        if (nid0 < 0) continue;

        auto& qd = tree.node_q[fn.nid];
        qd.dense = false;
        qd.kept.clear();
        qd.kept.reserve((size_t)got);
        for (int i = 0; i < got; ++i) qd.kept.push_back({ids[i], probs[i]});
        std::sort(qd.kept.begin(), qd.kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        qd.total = 1.0;

        const float alpha = std::clamp(0.48f + 0.48f * probs[order[0]], 0.54f, 0.96f);
        next_pool.push_back({nid0, fn.reach * alpha, fn.on_spine});

        const float rem = 1.0f - alpha;
        const float inv_non = 1.0f / std::max(0.05f, 1.0f - probs[chosen]);
        const int max_sibs = (step == 0) ? 3 : ((step <= 2) ? 2 : 1);
        for (int r = 0, sibs = 0; r < got && sibs < max_sibs && tree.size() < sib_cap; ++r) {
          const int ci = order[r];
          if (ci == chosen) continue;
          const float sg = fn.reach * rem * std::min(1.0f, probs[ci] * inv_non);
          if (sg < 0.03f) break;
          const int snid = tree.add_child(fn.nid, ids[ci], sib_cap);
          if (snid < 0) break;
          next_pool.push_back({snid, sg, false});
          ++sibs;
        }
      } else {
        const int c0 = torder[0];
        const int lim0 = fn.on_spine ? cap : sib_cap;
        if (tree.size() >= lim0) continue;
        const int nid0 = tree.add_child(fn.nid, ids[c0], lim0);
        if (nid0 < 0) continue;
        next_pool.push_back({nid0, fn.reach * tprobs[c0], fn.on_spine});

        const int max_sibs = (step == 0) ? 3 : ((step <= 2) ? 2 : 1);
        const float min_sib = (step == 0) ? 0.040f : 0.060f;
        for (int r = 1, sibs = 0; r < got && sibs < max_sibs && tree.size() < sib_cap; ++r) {
          const int ci = torder[r];
          const float cr = fn.reach * tprobs[ci];
          if (cr < min_sib) break;
          const int snid = tree.add_child(fn.nid, ids[ci], sib_cap);
          if (snid < 0) break;
          next_pool.push_back({snid, cr, false});
          ++sibs;
        }
      }
    }

    std::sort(next_pool.begin(), next_pool.end(), [](const ActiveNode& a, const ActiveNode& b) {
      if (a.on_spine != b.on_spine && std::max(a.reach, b.reach) >= 0.03f) return a.on_spine > b.on_spine;
      return a.reach > b.reach;
    });
    frontier.clear();
    const int step_lim = std::min(br_lim, (step + 1 <= 2) ? 3 : 2);
    for (const auto& nc : next_pool) {
      if ((int)frontier.size() >= step_lim) break;
      if (!frontier.empty() && nc.reach < 0.045f) break;
      if (frontier.empty() && nc.reach < 0.015f) break;
      frontier.push_back(nc);
    }
  }
  return tree;
}

}  // namespace hive::eagle3
