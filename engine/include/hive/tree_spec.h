// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Family-agnostic lossless tree speculative decoding (Sequoia / DDTree exact without-replacement verification)
// and hybrid neural + suffix draft tree builder for Eke Hive.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <random>
#include <vector>

#include "hive/dfork_pmi.h"
#include "hive/spec_sample.h"
#include "hive/spec_ze.h"

namespace hive::tree {

inline std::atomic<int>& hidraft_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<int>& traversal_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<int>& opt_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<int>& budget_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<int>& allnode_q_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<int>& adapt_prose_override_flag() {
  static std::atomic<int> v{-1};
  return v;
}

inline std::atomic<float>& q_scale_override_flag() {
  static std::atomic<float> v{-1.f};
  return v;
}

inline std::atomic<float>& adapt_ratio_override_flag() {
  static std::atomic<float> v{-1.f};
  return v;
}

inline float q_temp_scale() {
  static const float env_val = [] {
    const char* v = std::getenv("HIVE_TREE_Q_SCALE");
    return (v && *v) ? std::clamp((float)std::atof(v), 0.25f, 4.0f) : 1.15f;
  }();
  const float ov = q_scale_override_flag().load(std::memory_order_relaxed);
  return ov > 0.f ? std::clamp(ov, 0.25f, 4.0f) : env_val;
}

inline float adapt_prose_ratio() {
  static const float env_val = [] {
    const char* v = std::getenv("HIVE_TREE_ADAPT_RATIO");
    return (v && *v) ? std::clamp((float)std::atof(v), 1.0f, 3.0f) : 1.22f;
  }();
  const float ov = adapt_ratio_override_flag().load(std::memory_order_relaxed);
  return ov > 0.f ? std::clamp(ov, 1.0f, 3.0f) : env_val;
}

inline bool hidraft_enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_GLIMMER_HIDRAFT");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  const int ov = hidraft_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

inline bool traversal_enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_TREE_TRAVERSAL");
    return !(v && std::strcmp(v, "0") == 0);
  }();
  const int ov = traversal_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

inline bool opt_enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_TREE_OPT");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  const int ov = opt_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

inline bool allnode_q_enabled() {
  static const bool env_val = [] {
    const char* v = std::getenv("HIVE_TREE_ALLNODE_Q");
    return v && *v && std::strcmp(v, "0") != 0;
  }();
  const int ov = allnode_q_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : (ov > 0);
}

inline int adapt_prose_budget() {
  static const int env_val = [] {
    const char* v = std::getenv("HIVE_TREE_ADAPT_PROSE");
    return (v && *v) ? std::clamp(std::atoi(v), 0, 32) : 16;
  }();
  const int ov = adapt_prose_override_flag().load(std::memory_order_relaxed);
  return ov < 0 ? env_val : std::clamp(ov, 0, 32);
}

constexpr int kMaxTreeNodes = 64;

// Zero-heap-alloc inline child list for DraftTree nodes (eliminates 24..64 separate heap allocations per tree step).
struct SmallChildren {
  using value_type = int16_t;
  using iterator = int16_t*;
  using const_iterator = const int16_t*;
  int16_t d_[kMaxTreeNodes];
  uint8_t n_ = 0;

  size_t size() const noexcept { return n_; }
  bool empty() const noexcept { return n_ == 0; }
  void clear() noexcept { n_ = 0; }
  void push_back(int16_t v) noexcept { if (n_ < kMaxTreeNodes) d_[n_++] = v; }
  int16_t* begin() noexcept { return d_; }
  int16_t* end() noexcept { return d_ + n_; }
  const int16_t* begin() const noexcept { return d_; }
  const int16_t* end() const noexcept { return d_ + n_; }
  int16_t* data() noexcept { return d_; }
  const int16_t* data() const noexcept { return d_; }
  int16_t& operator[](size_t i) noexcept { return d_[i]; }
  const int16_t& operator[](size_t i) const noexcept { return d_[i]; }
  int16_t front() const noexcept { return d_[0]; }
  int16_t back() const noexcept { return d_[n_ - 1]; }
  int16_t* erase(int16_t* first, int16_t* last) noexcept {
    if (first < last) {
      int16_t* e = d_ + n_;
      while (last < e) *first++ = *last++;
      n_ = (uint8_t)(first - d_);
    }
    return first;
  }
};

// Rooted draft tree in topological order (node 0 = anchor token at depth 0, parent -1).
// For every node i: parent[i] < i, depth[i] = depth[parent[i]] + 1,
// anc_mask[i] has bit j set iff node j is an ancestor of node i (including i itself).
struct DraftTree {
  std::vector<int32_t> tok;
  std::vector<int16_t> parent;
  std::vector<int16_t> depth;
  std::vector<uint64_t> anc_mask;
  std::vector<SmallChildren> children;
  // Optional proposal distribution q0 for children[i][0] when sampled (temperature > 0):
  // enables exact hybrid SpecInfer (min(1, p/q0) on ch[0]) + Residual Sequoia on ch[1..m-1].
  std::vector<hive::spec::Dist> node_q;

  // Truncate tree in place to at most `max_nodes` topological prefix nodes (parent[i] < i guarantees connectivity).
  void truncate(int max_nodes) {
    if (max_nodes < 2 || max_nodes >= size()) return;
    tok.resize((size_t)max_nodes);
    parent.resize((size_t)max_nodes);
    depth.resize((size_t)max_nodes);
    anc_mask.resize((size_t)max_nodes);
    node_q.resize((size_t)max_nodes);
    children.resize((size_t)max_nodes);
    for (int i = 0; i < max_nodes; ++i) {
      auto& ch = children[(size_t)i];
      ch.erase(std::remove_if(ch.begin(), ch.end(), [max_nodes](int16_t c) { return (int)c >= max_nodes; }), ch.end());
      if (ch.empty()) node_q[(size_t)i] = {};
    }
  }

  void reset(int32_t anchor) {
    tok.clear();
    parent.clear();
    depth.clear();
    anc_mask.clear();
    children.clear();
    node_q.clear();
    if (tok.capacity() < kMaxTreeNodes) {
      tok.reserve(kMaxTreeNodes);
      parent.reserve(kMaxTreeNodes);
      depth.reserve(kMaxTreeNodes);
      anc_mask.reserve(kMaxTreeNodes);
      children.reserve(kMaxTreeNodes);
      node_q.reserve(kMaxTreeNodes);
    }
    tok.push_back(anchor);
    parent.push_back(-1);
    depth.push_back(0);
    anc_mask.push_back(1ULL);
    children.emplace_back();
    node_q.emplace_back();
  }

  int size() const { return (int)tok.size(); }

  int max_depth() const {
    int md = 0;
    for (int16_t d : depth) md = std::max(md, (int)d);
    return md;
  }

  // Find an existing child of `par` with token `t`, or return -1.
  int find_child(int par, int32_t t) const {
    if (par < 0 || par >= size()) return -1;
    for (int16_t c : children[par]) {
      if (tok[c] == t) return c;
    }
    return -1;
  }

  // Add a child node under `par` (deduplicating identical sibling token). Returns node index or -1 if full.
  int add_child(int par, int32_t t, int budget = kMaxTreeNodes) {
    const int existing = find_child(par, t);
    if (existing >= 0) return existing;
    const int cap = std::min(budget, kMaxTreeNodes);
    if (par < 0 || par >= size() || size() >= cap) return -1;
    const int idx = size();
    tok.push_back(t);
    parent.push_back((int16_t)par);
    depth.push_back((int16_t)(depth[par] + 1));
    anc_mask.push_back(anc_mask[par] | (1ULL << idx));
    children.emplace_back();
    node_q.emplace_back();
    children[par].push_back((int16_t)idx);
    return idx;
  }
};

// Merge a linear suffix / prompt-lookup continuation chain into an existing DraftTree starting at root 0.
// Shared prefix tokens reuse existing tree nodes; at the first divergence a sibling branch is attached.
inline int merge_suffix_branch(DraftTree& tree, const std::vector<int32_t>& sfx, int budget = kMaxTreeNodes) {
  int cur = 0;
  int added = 0;
  for (int32_t t : sfx) {
    const int ex = tree.find_child(cur, t);
    if (ex >= 0) {
      cur = ex;
    } else {
      const int nxt = tree.add_child(cur, t, budget);
      if (nxt < 0) break;
      cur = nxt;
      ++added;
    }
  }
  return added;
}

// Build a linear suffix-burst DraftTree (anchor + up to cap-1 sequential suffix tokens).
inline DraftTree build_linear_chain_tree(int32_t anchor, const std::vector<int32_t>& drafts,
                                         int budget = kMaxTreeNodes) {
  DraftTree tree;
  tree.reset(anchor);
  const int cap = std::clamp(budget, 2, kMaxTreeNodes);
  int cur = 0;
  for (int32_t t : drafts) {
    cur = tree.add_child(cur, t, cap);
    if (cur < 0) break;
  }
  return tree;
}

// Optional Zero-Entropy (ZE), DForkTree PMI, OPT-Tree, and All-Node Hybrid node_q controls for build_dflash2_tree.
struct TreeBuildOpts {
  bool use_ze = false;
  bool opt_tree = false;
  bool allnode_q = false;
  uint64_t ze_seed = 0;
  int64_t ze_abs_pos = 0;
  float ze_beta = 1.0f;
  const hive::pmi::PmiTable* pmi = nullptr;
  int32_t prev2 = -1;
  int32_t prev1 = -1;
};

// Build an optimal DDTree / Sequoia-style draft tree directly from DFlash-2 candidate matrix:
//   cands:  [k, K] candidate token IDs per draft step (K = 16 for Muse Glimmer 1.5 DFlash-2)
//   scores: [k, K, K] bigram transition scores scores[step][prev_cand_idx][cur_cand_idx]
//           (for step == 0, prev_cand_idx == 0 corresponds to the anchor token).
// Expands nodes in descending cumulative path probability (or ZE log-weight) order up to `budget` total nodes.
inline DraftTree build_dflash2_tree(int32_t anchor, const int32_t* cands, const float* scores,
                                    int k, int K, int budget, float temperature = 1.f,
                                    int max_branch = 4, float min_prob = 0.015f,
                                    float sample_temp = 0.f, std::mt19937_64* sample_rng = nullptr,
                                    float spine_min_prob = 0.f, int min_spine_depth = 4,
                                    float min_expand_prob = 0.f,
                                    float* out_e16 = nullptr, float* out_etot = nullptr,
                                    const TreeBuildOpts* ext = nullptr) {
  DraftTree tree;
  tree.reset(anchor);
  if (out_e16) *out_e16 = 1.f;
  if (out_etot) *out_etot = 1.f;
  const int cap = std::clamp(budget, 2, kMaxTreeNodes);
  if (k <= 0 || K <= 0 || !cands || !scores) return tree;
  float e16_acc = 1.f;
  float etot_acc = 1.f;
  const float inv_t = (temperature > 0.f) ? (1.f / temperature) : 1.f;
  const bool use_ze = (ext != nullptr && ext->use_ze && sample_temp > 0.f);
  const bool do_sample = (!use_ze && sample_temp > 0.f && sample_rng != nullptr);
  const float inv_st = (sample_temp > 0.f) ? (1.f / (sample_temp * q_temp_scale())) : 1.f;
  // Calibrated target-temperature inverse scale for true expected acceptance gain (out_e16 / out_etot),
  // decoupled from flattened exploration `eff_temp` (1.6..2.5) used for tree frontier ordering.
  const float inv_true = (sample_temp > 0.f) ? std::min(1.25f, 1.f / sample_temp) : 1.0f;
  const hive::pmi::PmiTable* pmi = (ext && ext->pmi && ext->pmi->valid()) ? ext->pmi : nullptr;

  // Per-node trigram context (prev2, prev1) for DForkTree PMI rescoring (stack-allocated, zero heap traffic).
  int32_t n_prev2[kMaxTreeNodes];
  int32_t n_prev1[kMaxTreeNodes];
  for (int i = 0; i < cap; ++i) { n_prev2[i] = -1; n_prev1[i] = -1; }
  n_prev2[0] = (ext != nullptr) ? ext->prev1 : -1;
  n_prev1[0] = anchor;

  // Compute softmax transition distribution for (step, prev_c) at given inverse temperature, with optional PMI rescore.
  // `order` may be nullptr when descending index order is not needed by the caller.
  auto row_probs_t = [&](int step, int prev_c, float it, int par_node, bool on_spine, float* out_p, int* order) {
    const int32_t* row_ids = cands + (size_t)step * K;
    const float* sc = scores + ((size_t)step * K + prev_c) * K;
    float mx = sc[0];
    for (int c = 1; c < K; ++c) mx = std::max(mx, sc[c]);
    float sum = 0.f;
    for (int c = 0; c < K; ++c) {
      out_p[c] = std::exp((sc[c] - mx) * it);
      sum += out_p[c];
      if (order) order[c] = c;
    }
    const float inv_s = (sum > 0.f) ? (1.f / sum) : 0.f;
    for (int c = 0; c < K; ++c) out_p[c] *= inv_s;
    if (pmi && par_node >= 0 && par_node < cap) {
      pmi->rescore_row(row_ids, out_p, K, n_prev2[par_node], n_prev1[par_node], on_spine);
    }
    if (order) std::sort(order, order + K, [&](int a, int b) { return out_p[a] > out_p[b]; });
  };
  auto row_probs = [&](int step, int prev_c, int par_node, bool on_spine, float* out_p, int* order) {
    row_probs_t(step, prev_c, inv_t, par_node, on_spine, out_p, order);
  };

  struct Frontier {
    float path_prob;
    float true_prob;
    int par_node;
    int step;      // 0..k-1
    int cand_idx;  // 0..K-1
    int32_t token;
    bool operator<(const Frontier& o) const { return path_prob < o.path_prob; }
  };

  const bool opt_mode = (ext != nullptr && ext->opt_tree);
  const int eff_max_branch = opt_mode ? std::max(max_branch, 12) : max_branch;
  const float eff_min_prob = opt_mode ? std::min(min_prob, 0.002f) : min_prob;
  const float eff_spine_minp = (opt_mode && sample_temp > 0.f) ? std::max(spine_min_prob, 0.05f) : spine_min_prob;
  const int eff_min_spine = (opt_mode && sample_temp > 0.f) ? std::min(min_spine_depth, 2) : min_spine_depth;

  static thread_local std::vector<Frontier> pq_buf;
  pq_buf.clear();
  auto pq_push = [&](const Frontier& f) {
    pq_buf.push_back(f);
    std::push_heap(pq_buf.begin(), pq_buf.end());
  };
  auto push_children = [&](int par_node, float par_prob, float par_true_prob, int step, int prev_c, int skip_cand, bool on_spine,
                           const float* pre_probs = nullptr, const int* pre_order = nullptr, const float* pre_tprobs = nullptr) {
    if (step >= k) return;
    float probs_buf[32];
    int order_buf[32];
    float tprobs_buf[32];
    const float* probs = pre_probs;
    const int* order = pre_order;
    const float* tprobs = pre_tprobs;
    const int k_clamped = std::min(K, 32);
    if (!probs || !order || !tprobs) {
      probs = probs_buf;
      order = order_buf;
      tprobs = tprobs_buf;
      if (use_ze) {
        // ZE mode: weight children by LSE-normalized exponential-race weights exp(ze_lw) at (ze_seed, ze_abs_pos + step).
        row_probs_t(step, prev_c, inv_st, par_node, on_spine, probs_buf, nullptr);
        float ze_lw[32];
        hive::ze::row_log_weights(cands + (size_t)step * K, probs_buf, k_clamped,
                                  ext->ze_seed, ext->ze_abs_pos + (int64_t)step, ext->ze_beta, ze_lw);
        for (int c = 0; c < k_clamped; ++c) {
          probs_buf[c] = std::isfinite(ze_lw[c]) ? std::exp(ze_lw[c]) : 0.f;
          tprobs_buf[c] = probs_buf[c];
          order_buf[c] = c;
        }
        std::sort(order_buf, order_buf + k_clamped, [&](int a, int b) { return probs_buf[a] > probs_buf[b]; });
      } else if (opt_mode && do_sample) {
        // OPT-Tree sampled mode: use exact target-temperature probabilities so side forks maximize true expected acceptance.
        row_probs_t(step, prev_c, inv_st, par_node, on_spine, probs_buf, order_buf);
        if (std::fabs(inv_st - inv_true) <= 1e-6f) std::copy_n(probs_buf, k_clamped, tprobs_buf);
        else row_probs_t(step, prev_c, inv_true, par_node, on_spine, tprobs_buf, nullptr);
      } else {
        row_probs(step, prev_c, par_node, on_spine, probs_buf, order_buf);
        if (std::fabs(inv_t - inv_true) <= 1e-6f) std::copy_n(probs_buf, k_clamped, tprobs_buf);
        else row_probs_t(step, prev_c, inv_true, par_node, on_spine, tprobs_buf, nullptr);
      }
    }
    const int root_lim = opt_mode ? k_clamped : ((eff_spine_minp > 0.f) ? std::max(eff_max_branch, 6) : std::max(eff_max_branch, 4));
    const int lim = std::min(k_clamped, (step == 0) ? root_lim : eff_max_branch);
    const float tile_min_p = (cap >= 16) ? std::min(eff_min_prob, 0.0005f) : eff_min_prob;
    int pushed = 0;
    for (int r = 0; r < k_clamped && pushed < lim; ++r) {
      const int c = order[r];
      if (c == skip_cand) continue;
      const float cp = par_prob * probs[c];
      if (min_expand_prob > 0.f && cp < min_expand_prob) break;
      if (pushed > 0 && cp < tile_min_p) break;
      pq_push({cp, par_true_prob * tprobs[c], par_node, step, c, cands[(size_t)step * K + c]});
      ++pushed;
    }
  };

  // ZE mode: pure global best-first expansion maximizing sum_{v in T} exp(log_reach[v]) up to `cap` nodes.
  // Because verify_tree_ze accepts ANY node matching the target exponential-race winner at that depth,
  // allocating all `cap` nodes by descending log_reach + ze_lw is provably optimal for expected accepted length.
  if (use_ze) {
    struct ZeFrontier {
      float log_reach;
      int par_node;
      int step;
      int cand_idx;
      int32_t token;
      bool operator<(const ZeFrontier& o) const { return log_reach < o.log_reach; }
    };
    static thread_local std::vector<ZeFrontier> zpq_buf;
    zpq_buf.clear();
    auto push_ze = [&](int par_node, float par_lr, int step, int prev_c, bool on_spine) {
      if (step >= k) return;
      float probs[32];
      const int k_clamped = std::min(K, 32);
      row_probs_t(step, prev_c, inv_st, par_node, on_spine, probs, nullptr);
      float ze_lw[32];
      hive::ze::row_log_weights(cands + (size_t)step * K, probs, k_clamped,
                                ext->ze_seed, ext->ze_abs_pos + (int64_t)step, ext->ze_beta, ze_lw);
      for (int c = 0; c < k_clamped; ++c) {
        if (!std::isfinite(ze_lw[c])) continue;
        zpq_buf.push_back({par_lr + ze_lw[c], par_node, step, c, cands[(size_t)step * K + c]});
        std::push_heap(zpq_buf.begin(), zpq_buf.end());
      }
    };
    push_ze(0, 0.0f, 0, 0, true);
    while (!zpq_buf.empty() && tree.size() < cap) {
      std::pop_heap(zpq_buf.begin(), zpq_buf.end());
      const ZeFrontier f = zpq_buf.back();
      zpq_buf.pop_back();
      if (tree.find_child(f.par_node, f.token) >= 0) continue;
      const int nid = tree.add_child(f.par_node, f.token, cap);
      if (nid < 0) break;
      n_prev2[nid] = n_prev1[f.par_node];
      n_prev1[nid] = f.token;
      const float rprob = std::exp(f.log_reach);
      etot_acc += rprob;
      if (nid < 16) e16_acc += rprob;
      if (f.step + 1 < k) {
        push_ze(nid, f.log_reach, f.step + 1, f.cand_idx, false);
      }
    }
    if (out_e16) *out_e16 = e16_acc;
    if (out_etot) *out_etot = etot_acc;
    return tree;
  }

  // All-Node Hybrid SpecInfer mode (100% lossless): EVERY internal node (not only the primary spine,
  // EVERY side branch too!) samples its primary child ch[0] ~ q_u and attaches tree.node_q[u] = q_u so
  // accepted side branches immediately become full-power SpecInfer chains instead of falling back to p(top1).
  if (do_sample && ext != nullptr && ext->allnode_q) {
    struct AnFrontier {
      float gain;
      int par_node;
      int step;
      int cand_idx;
      int32_t token;
      bool is_primary;
      bool operator<(const AnFrontier& o) const {
        if (gain != o.gain) return gain < o.gain;
        return !is_primary && o.is_primary;
      }
    };
    static thread_local std::vector<AnFrontier> apq_buf;
    apq_buf.clear();
    static thread_local std::vector<hive::spec::Dist> pend_q;
    if ((int)pend_q.size() < cap) pend_q.resize((size_t)cap);
    for (int i = 0; i < cap; ++i) { pend_q[(size_t)i].kept.clear(); pend_q[(size_t)i].total = 0.0; pend_q[(size_t)i].dense = false; }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const int k_clamped = std::min(K, 32);

    auto expand_node = [&](int u, float reach_u, int step, int prev_c) {
      if (step >= k) return;
      float probs[32];
      int order[32];
      row_probs_t(step, prev_c, inv_st, u, (u == 0), probs, order);
      const double rv = uni(*sample_rng);
      double cdf = 0.0;
      int chosen_c = k_clamped - 1;
      for (int c = 0; c < k_clamped; ++c) {
        cdf += probs[c];
        if (rv < cdf) { chosen_c = c; break; }
      }
      auto& qd = pend_q[(size_t)u];
      qd.dense = false;
      qd.kept.clear();
      qd.kept.reserve(k_clamped);
      for (int c = 0; c < k_clamped; ++c) qd.kept.push_back({cands[(size_t)step * K + c], probs[c]});
      std::sort(qd.kept.begin(), qd.kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      qd.total = 1.0;

      const float p_max = probs[order[0]];
      const float alpha_spec = std::clamp(0.45f + 0.50f * p_max, 0.52f, 0.96f);
      const float rem_res = 1.0f - alpha_spec;
      const float inv_non_c0 = 1.0f / std::max(0.05f, 1.0f - probs[chosen_c]);
      apq_buf.push_back({reach_u * alpha_spec, u, step, chosen_c, cands[(size_t)step * K + chosen_c], true});
      std::push_heap(apq_buf.begin(), apq_buf.end());

      const int sib_lim = (step == 0) ? std::max(max_branch, 6) : max_branch;
      int pushed = 0;
      for (int r = 0; r < k_clamped && pushed < sib_lim; ++r) {
        const int c = order[r];
        if (c == chosen_c) continue;
        const float sg = reach_u * rem_res * std::min(1.0f, probs[c] * inv_non_c0);
        if (pushed > 0 && sg < 0.005f) break;
        apq_buf.push_back({sg, u, step, c, cands[(size_t)step * K + c], false});
        std::push_heap(apq_buf.begin(), apq_buf.end());
        ++pushed;
      }
    };

    expand_node(0, 1.0f, 0, 0);
    while (!apq_buf.empty() && tree.size() < cap) {
      std::pop_heap(apq_buf.begin(), apq_buf.end());
      const AnFrontier f = apq_buf.back();
      apq_buf.pop_back();
      if (!f.is_primary && !tree.node_q[(size_t)f.par_node].valid()) continue;
      if (tree.find_child(f.par_node, f.token) >= 0) continue;
      const int nid = tree.add_child(f.par_node, f.token, cap);
      if (nid < 0) break;
      if (f.is_primary && tree.children[(size_t)f.par_node].size() == 1) {
        tree.node_q[(size_t)f.par_node] = std::move(pend_q[(size_t)f.par_node]);
      }
      n_prev2[nid] = n_prev1[f.par_node];
      n_prev1[nid] = f.token;
      etot_acc += f.gain;
      if (nid < 16) e16_acc += f.gain;
      if (f.step + 1 < k) {
        expand_node(nid, f.gain, f.step + 1, f.cand_idx);
      }
    }
    if (out_e16) *out_e16 = e16_acc;
    if (out_etot) *out_etot = etot_acc;
    return tree;
  }

  // Phase 1: Seed the primary spine first so high-confidence 10..15-token runs are never truncated; when
  // spine_min_prob > 0 and cumulative survival drops below spine_min_prob past min_spine_depth, stop extending
  // unreachable dead tail nodes and reallocate those nodes to early high-probability side forks in Phase 2.
  {
    int cur_node = 0;
    int prev_c = 0;
    float cur_prob = 1.0f;
    float fork_prob = 1.0f;
    float true_spine_prob = 1.0f;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (int step = 0; step < k && tree.size() < cap; ++step) {
      const float surv_p = (do_sample || use_ze) ? cur_prob : true_spine_prob;
      if (eff_spine_minp > 0.f && step >= std::max(1, eff_min_spine) && surv_p < eff_spine_minp) {
        if (!do_sample && !use_ze) {
          push_children(cur_node, fork_prob, true_spine_prob, step, prev_c, -1, false);
        }
        break;
      }
      float probs[32];
      int order[32];
      const float spine_it = (do_sample || use_ze) ? inv_st : inv_t;
      row_probs_t(step, prev_c, spine_it, cur_node, true, probs, order);
      int chosen_c = order[0];
      float chosen_p = probs[chosen_c];
      if (use_ze) {
        float ze_lw[32];
        const int k_clamped = std::min(K, 32);
        hive::ze::row_log_weights(cands + (size_t)step * K, probs, k_clamped,
                                  ext->ze_seed, ext->ze_abs_pos + (int64_t)step, ext->ze_beta, ze_lw);
        int best_ze = order[0];
        float best_lw = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < k_clamped; ++c) {
          if (ze_lw[c] > best_lw) {
            best_lw = ze_lw[c];
            best_ze = c;
          }
        }
        chosen_c = best_ze;
        chosen_p = std::isfinite(best_lw) ? std::exp(best_lw) : 0.f;
      } else if (do_sample) {
        const double u = uni(*sample_rng);
        double cdf = 0.0;
        chosen_c = K - 1;
        for (int c = 0; c < K; ++c) {
          cdf += probs[c];
          if (u < cdf) { chosen_c = c; break; }
        }
        chosen_p = probs[chosen_c];
        auto& qd = tree.node_q[cur_node];
        qd.dense = false;
        qd.kept.clear();
        qd.kept.reserve(K);
        for (int c = 0; c < K; ++c) qd.kept.push_back({cands[(size_t)step * K + c], probs[c]});
        std::sort(qd.kept.begin(), qd.kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        qd.total = 1.0;
      }
      const int32_t chosen_tok = cands[(size_t)step * K + chosen_c];
      float fprobs[32];
      int forder[32];
      float tprobs[32];
      const bool diff_fork_t = (do_sample && std::fabs(inv_st - inv_t) > 1e-5f);
      if (diff_fork_t) row_probs(step, prev_c, cur_node, true, fprobs, (!opt_mode && !pmi) ? forder : nullptr);
      if (std::fabs(spine_it - inv_true) <= 1e-6f) std::copy_n(probs, std::min(K, 32), tprobs);
      else if (diff_fork_t && std::fabs(inv_t - inv_true) <= 1e-6f) std::copy_n(fprobs, std::min(K, 32), tprobs);
      else row_probs_t(step, prev_c, inv_true, cur_node, true, tprobs, nullptr);
      const float step_fork_p = use_ze ? chosen_p : ((diff_fork_t && !opt_mode) ? fprobs[chosen_c] : probs[chosen_c]);
      const float step_true_p = use_ze ? chosen_p : tprobs[chosen_c];
      if (!pmi && !use_ze) {
        if (opt_mode && do_sample) {
          push_children(cur_node, fork_prob, true_spine_prob, step, prev_c, chosen_c, false, probs, order, tprobs);
        } else if (!diff_fork_t) {
          push_children(cur_node, fork_prob, true_spine_prob, step, prev_c, chosen_c, false, probs, order, tprobs);
        } else {
          push_children(cur_node, fork_prob, true_spine_prob, step, prev_c, chosen_c, false, fprobs, forder, tprobs);
        }
      } else {
        push_children(cur_node, fork_prob, true_spine_prob, step, prev_c, chosen_c, false);
      }
      const int nxt = tree.add_child(cur_node, chosen_tok, cap);
      if (nxt < 0) break;
      n_prev2[nxt] = n_prev1[cur_node];
      n_prev1[nxt] = chosen_tok;
      cur_prob *= chosen_p;
      fork_prob *= step_fork_p;
      true_spine_prob *= step_true_p;
      etot_acc += true_spine_prob;
      if (nxt < 16) e16_acc += true_spine_prob;
      cur_node = nxt;
      prev_c = chosen_c;
    }
  }

  // Phase 2: Spend remaining budget on highest-probability side forks & their continuations.
  while (!pq_buf.empty() && tree.size() < cap) {
    std::pop_heap(pq_buf.begin(), pq_buf.end());
    const Frontier f = pq_buf.back();
    pq_buf.pop_back();
    if (tree.size() >= 16 && f.path_prob < eff_min_prob) continue;
    if (tree.find_child(f.par_node, f.token) >= 0) continue;
    const int nid = tree.add_child(f.par_node, f.token, cap);
    if (nid < 0) break;
    n_prev2[nid] = n_prev1[f.par_node];
    n_prev1[nid] = f.token;
    etot_acc += f.true_prob;
    if (nid < 16) e16_acc += f.true_prob;
    if (f.step + 1 < k) {
      push_children(nid, f.path_prob, f.true_prob, f.step + 1, f.cand_idx, -1, false);
    }
  }
  if (out_e16) *out_e16 = e16_acc;
  if (out_etot) *out_etot = etot_acc;
  return tree;
}

// Build a root-forked multi-branch tree (ideal for recurrent/linear-attention models like GDP/GDN):
//   - Primary chain: anchor -> drafts[0] -> drafts[1] -> ... -> drafts[k-1]
//   - Root-level alternative siblings: alt_root_toks (e.g. top-2, top-3 from MTP step-0 logits at zero extra draft cost)
//   - Optional suffix branch merged from root 0.
inline DraftTree build_root_fork_tree(int32_t anchor, const std::vector<int32_t>& drafts,
                                      const std::vector<int32_t>& alt_root_toks,
                                      const std::vector<int32_t>* suffix = nullptr,
                                      int budget = 16) {
  DraftTree tree;
  tree.reset(anchor);
  const int cap = std::clamp(budget, 2, kMaxTreeNodes);
  int cur = 0;
  for (int32_t t : drafts) {
    cur = tree.add_child(cur, t, cap);
    if (cur < 0) break;
  }
  for (int32_t alt : alt_root_toks) {
    if (tree.size() >= cap) break;
    tree.add_child(0, alt, cap);
  }
  if (suffix && !suffix->empty()) {
    merge_suffix_branch(tree, *suffix, cap);
  }
  return tree;
}

struct VerifyResult {
  std::vector<int16_t> accepted_nodes;  // node indices along the accepted path, always starting with 0 (anchor)
  std::vector<int32_t> emitted_tokens;  // accepted draft tokens (excluding anchor 0), followed by optional bonus_tok
  int32_t bonus_tok = -1;               // final token predicted from accepted_nodes.back()
  int n_accepted_drafts = 0;            // == accepted_nodes.size() - 1
};

// 100% mathematically lossless Zero-Entropy (ZE) tree verification via Exponential Racing.
// At each visited node `cur` at absolute position `base_pos + tree.depth[cur]`, draws the exact deterministic
// winner of P_cur under (seed, abs_pos). Output tokens are 100% identical to plain exp_race decoding regardless
// of draft tree topology, PMI rescoring, or suffix branches.
template <class DistRowFn, class LazyLogitsFn>
inline VerifyResult verify_tree_ze(const DraftTree& tree, uint64_t seed, int64_t base_pos,
                                   DistRowFn&& dist_row,
                                   LazyLogitsFn&& lazy_logits) {
  VerifyResult res;
  res.accepted_nodes.reserve(16);
  res.emitted_tokens.reserve(16);
  res.accepted_nodes.push_back(0);
  int cur = 0;
  while (true) {
    hive::spec::Dist p = dist_row(cur);
    if (p.dense && !p.logits() && !p.cands.valid) p.row = lazy_logits(cur);
    const int64_t abs_pos = base_pos + (int64_t)tree.depth[cur];
    const int32_t win = hive::ze::exp_race_draw_lazy(p, seed, abs_pos, [&] { return lazy_logits(cur); });
    const int child = tree.find_child(cur, win);
    if (child >= 0) {
      res.accepted_nodes.push_back((int16_t)child);
      res.emitted_tokens.push_back(win);
      ++res.n_accepted_drafts;
      cur = child;
    } else {
      res.bonus_tok = win;
      res.emitted_tokens.push_back(win);
      break;
    }
  }
  return res;
}

// 100% bit-exact greedy tree verification.
// `argmax_row(node_idx)` returns argmax token of target distribution at `node_idx`.
template <class ArgmaxFn>
inline VerifyResult verify_tree_greedy(const DraftTree& tree, ArgmaxFn&& argmax_row) {
  VerifyResult res;
  res.accepted_nodes.reserve(16);
  res.emitted_tokens.reserve(16);
  res.accepted_nodes.push_back(0);
  int cur = 0;
  while (true) {
    const int32_t best = argmax_row(cur);
    const int child = tree.find_child(cur, best);
    if (child >= 0) {
      res.accepted_nodes.push_back((int16_t)child);
      res.emitted_tokens.push_back(best);
      ++res.n_accepted_drafts;
      cur = child;
    } else {
      res.bonus_tok = best;
      res.emitted_tokens.push_back(best);
      break;
    }
  }
  return res;
}

// 100% mathematically lossless sampled tree verification (Sequoia Theorem 1 / Exact Without-Replacement Rejection).
// For any node `cur` with distinct sibling children x_1, ..., x_m and exact target distribution P_cur:
//   - Sibling x_j is accepted with probability P_cur(x_j) / (1 - sum_{i < j} P_cur(x_i)).
//   - If all m siblings are rejected, the bonus token is drawn from P_cur restricted to V \ {x_1, ..., x_m}.
// Exactness proof:
//   - Prob(accept x_j) = prod_{i < j}(1 - P(x_i) / (1 - S_{i-1})) * (P(x_j) / (1 - S_{j-1}))
//                      = (1 - S_{j-1}) * (P(x_j) / (1 - S_{j-1})) = P(x_j)  EXACTLY!
//   - Prob(all rejected & draw y not in children) = (1 - S_m) * (P(y) / (1 - S_m)) = P(y)  EXACTLY!
// This holds regardless of how children x_1..x_m were proposed (DFlash-2, MTP, Suffix, or any hybrid mix!).
// `dist_row(node_idx)` returns the target Dist at `node_idx` (and `lazy_logits(node_idx)` returns full row if dense).
template <class DistRowFn, class LazyLogitsFn>
inline VerifyResult verify_tree_sampled(const DraftTree& tree,
                                        DistRowFn&& dist_row,
                                        LazyLogitsFn&& lazy_logits,
                                        std::mt19937_64& rng) {
  VerifyResult res;
  res.accepted_nodes.reserve(16);
  res.emitted_tokens.reserve(16);
  res.accepted_nodes.push_back(0);
  std::uniform_real_distribution<double> uni(0.0, 1.0);
  int cur = 0;

  while (true) {
    hive::spec::Dist p = dist_row(cur);
    if (p.dense && !p.logits() && !p.cands.valid) p.row = lazy_logits(cur);
    const auto& ch = tree.children[cur];
    if (ch.empty()) {
      res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lazy_logits(cur); });
      res.emitted_tokens.push_back(res.bonus_tok);
      break;
    }

    // Hybrid Exact Verification:
    //   If node `cur` has a valid proposal distribution q0 for primary child ch[0]:
    //     1) Accept ch[0] with probability min(1, p(ch[0]) / q0(ch[0])) (standard SpecInfer / Leviathan rule!).
    //     2) If ch[0] is rejected, form exact residual target distribution r(x) = max(0, p(x) - q0(x)) / Z1,
    //        and run Sequoia Theorem 1 exact without-replacement rejection over remaining siblings ch[1..m-1] on r(x)!
    //   Exactness: min(p(x), q0(x)) + Z1 * r(x) = min(p(x), q0(x)) + max(0, p(x) - q0(x)) = p(x) identically!
    const bool has_q0 = (cur < (int)tree.node_q.size() && tree.node_q[cur].valid());
    if (has_q0) {
      const hive::spec::Dist& q0 = tree.node_q[cur];
      const int16_t c0 = ch[0];
      const int32_t tok0 = tree.tok[c0];
      const double p0 = p.prob_lazy(tok0, [&] { return lazy_logits(cur); });
      const double q0_p = q0.prob(tok0);
      const double a0 = (q0_p > 0.0) ? std::min(1.0, p0 / q0_p) : 0.0;
      if (a0 >= 1.0 || (a0 > 0.0 && uni(rng) < a0)) {
        res.accepted_nodes.push_back(c0);
        res.emitted_tokens.push_back(tok0);
        ++res.n_accepted_drafts;
        cur = c0;
        continue;
      }
      if (ch.size() == 1) {
        res.bonus_tok = hive::spec::residual_draw_lazy(p, q0, rng, [&] { return lazy_logits(cur); });
        res.emitted_tokens.push_back(res.bonus_tok);
        break;
      }
      // Compute exact residual normalization Z1 = 1 - sum_x min(p(x), q0(x)) in O(|q0.kept|)!
      double overlap = 0.0;
      if (!q0.dense) {
        for (const auto& kv : q0.kept) {
          const double qv = kv.second / q0.total;
          const double pv = p.prob_lazy(kv.first, [&] { return lazy_logits(cur); });
          overlap += std::min(pv, qv);
        }
      }
      const double Z1 = std::max(0.0, 1.0 - overlap);
      if (Z1 <= 1e-12) {
        res.bonus_tok = hive::spec::residual_draw_lazy(p, q0, rng, [&] { return lazy_logits(cur); });
        res.emitted_tokens.push_back(res.bonus_tok);
        break;
      }
      double rem_mass = Z1;
      int chosen_child = -1;
      int32_t rejected[kMaxTreeNodes];
      int n_rej = 0;
      auto is_rej = [&](int32_t t) {
        for (int r = 0; r < n_rej; ++r) if (rejected[r] == t) return true;
        return false;
      };
      for (size_t idx = 1; idx < ch.size(); ++idx) {
        const int16_t c = ch[idx];
        const int32_t tok_c = tree.tok[c];
        const double pc = p.prob_lazy(tok_c, [&] { return lazy_logits(cur); });
        const double qc = q0.prob(tok_c);
        const double rc = std::max(0.0, pc - qc);
        const double accept_p = (rem_mass > 1e-12) ? std::min(1.0, rc / rem_mass) : 0.0;
        if (accept_p > 0.0 && uni(rng) < accept_p) {
          chosen_child = c;
          break;
        }
        rejected[n_rej++] = tok_c;
        rem_mass = std::max(0.0, rem_mass - rc);
      }
      if (chosen_child >= 0) {
        res.accepted_nodes.push_back((int16_t)chosen_child);
        res.emitted_tokens.push_back(tree.tok[chosen_child]);
        ++res.n_accepted_drafts;
        cur = chosen_child;
        continue;
      }
      // All siblings rejected -> draw bonus token from r(x) = max(0, p(x) - q0(x)) restricted to x not in `rejected`.
      if (!p.dense) {
        double sum_keep = 0.0;
        for (const auto& kv : p.kept) {
          if (is_rej(kv.first)) continue;
          const double r_w = std::max(0.0, (double)kv.second / p.total - q0.prob(kv.first));
          sum_keep += r_w;
        }
        if (sum_keep > 1e-12) {
          double u = uni(rng) * sum_keep;
          int32_t picked = p.kept.back().first;
          for (const auto& kv : p.kept) {
            if (is_rej(kv.first)) continue;
            const double r_w = std::max(0.0, (double)kv.second / p.total - q0.prob(kv.first));
            if (r_w <= 0.0) continue;
            picked = kv.first;
            u -= r_w;
            if (u <= 0.0) break;
          }
          res.bonus_tok = picked;
        } else {
          res.bonus_tok = hive::spec::residual_draw_lazy(p, q0, rng, [&] { return lazy_logits(cur); });
        }
      } else {
        const float* lg = p.logits() ? p.logits() : lazy_logits(cur);
        if (lg && p.V > 0) {
          if (!p.logits()) p.row = lg;
          double sum_keep = 0.0;
          static thread_local std::vector<double> w;
          w.resize((size_t)p.V);
          size_t qj = 0;
          for (int i = 0; i < p.V; ++i) {
            if (is_rej(i)) { w[(size_t)i] = 0.0; continue; }
            double qi;
            if (!q0.dense) {
              while (qj < q0.kept.size() && q0.kept[qj].first < i) ++qj;
              qi = (qj < q0.kept.size() && q0.kept[qj].first == i) ? (q0.kept[qj].second / q0.total) : 0.0;
            } else {
              qi = q0.prob(i);
            }
            const double r_w = std::max(0.0, p.e_dense(i) / p.total - qi);
            w[(size_t)i] = r_w;
            sum_keep += r_w;
          }
          if (sum_keep > 1e-12) {
            double u = uni(rng) * sum_keep;
            int32_t picked = 0;
            for (int i = 0; i < p.V; ++i) {
              if (w[(size_t)i] <= 0.0) continue;
              picked = i;
              u -= w[(size_t)i];
              if (u <= 0.0) break;
            }
            res.bonus_tok = picked;
          } else {
            res.bonus_tok = hive::spec::residual_draw_lazy(p, q0, rng, [&] { return lg; });
          }
        } else {
          res.bonus_tok = hive::spec::residual_draw_lazy(p, q0, rng, [&] { return lg; });
        }
      }
      res.emitted_tokens.push_back(res.bonus_tok);
      break;
    }

    // Pure Sequoia Theorem 1 (when no proposal distribution q0 is supplied):
    // Evaluate each distinct child sequentially against the remaining unrejected probability mass.
    double rem_mass = 1.0;
    int chosen_child = -1;
    int32_t rejected[kMaxTreeNodes];
    int n_rej = 0;
    auto is_rej = [&](int32_t t) {
      for (int r = 0; r < n_rej; ++r) if (rejected[r] == t) return true;
      return false;
    };

    for (int16_t c : ch) {
      const int32_t tok_c = tree.tok[c];
      const double pc = p.prob_lazy(tok_c, [&] { return lazy_logits(cur); });
      const double accept_p = (rem_mass > 1e-12) ? std::min(1.0, pc / rem_mass) : 0.0;
      if (accept_p > 0.0 && uni(rng) < accept_p) {
        chosen_child = c;
        break;
      }
      rejected[n_rej++] = tok_c;
      rem_mass = std::max(0.0, rem_mass - pc);
    }

    if (chosen_child >= 0) {
      res.accepted_nodes.push_back((int16_t)chosen_child);
      res.emitted_tokens.push_back(tree.tok[chosen_child]);
      ++res.n_accepted_drafts;
      cur = chosen_child;
    } else {
      // Draw bonus token from P_cur restricted to tokens NOT in `rejected`.
      if (!p.dense) {
        double sum_keep = 0.0;
        for (const auto& kv : p.kept) {
          if (!is_rej(kv.first)) sum_keep += kv.second;
        }
        if (sum_keep > 1e-12) {
          double u = uni(rng) * sum_keep;
          int32_t picked = p.kept.back().first;
          for (const auto& kv : p.kept) {
            if (is_rej(kv.first)) continue;
            picked = kv.first;
            u -= kv.second;
            if (u <= 0.0) break;
          }
          res.bonus_tok = picked;
        } else {
          res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lazy_logits(cur); });
        }
      } else {
        // Dense target distribution: zero out rejected entries via full logits row.
        const float* lg = p.logits() ? p.logits() : lazy_logits(cur);
        if (lg && p.V > 0) {
          if (!p.logits()) p.row = lg;
          double sum_keep = 0.0;
          static thread_local std::vector<double> w;
          w.resize((size_t)p.V);
          for (int i = 0; i < p.V; ++i) {
            if (is_rej(i)) { w[(size_t)i] = 0.0; continue; }
            const double v = p.e_dense(i);
            w[(size_t)i] = v;
            sum_keep += v;
          }
          if (sum_keep > 1e-12) {
            double u = uni(rng) * sum_keep;
            int32_t picked = 0;
            for (int i = 0; i < p.V; ++i) {
              if (w[(size_t)i] <= 0.0) continue;
              picked = i;
              u -= w[(size_t)i];
              if (u <= 0.0) break;
            }
            res.bonus_tok = picked;
          } else {
            res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lg; });
          }
        } else {
          res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lg; });
        }
      }
      res.emitted_tokens.push_back(res.bonus_tok);
      break;
    }
  }
  return res;
}

// 100% mathematically lossless Traversal / Block-Spine + Residual Side-Tree Verification (T > 0).
// Combines Sun et al. (arXiv:2403.10444) joint Block Verification along the sampled primary spine
// (which evaluates joint prefix survival bottom-up / keeps the longest surviving prefix tau even if an
// intermediate parent would fail token-wise rejection) with exact Sequoia Theorem 1 continuation on
// all sibling side branches under the exact residual distribution r_tau(x) = max(0, w_tau*p_tau(x) - q_tau(x)) / Z_tau.
// Exactness: Sun et al. Theorem 1 guarantees P(accepted prefix = x_1..x_tau, next token ~ R_tau) matches P_target
// identically, and Sequoia Theorem 1 over distinct siblings preserves R_tau identically, followed by exact P_target
// recursion down any accepted side subtree.
template <class DistRowFn, class LazyLogitsFn>
inline VerifyResult verify_tree_traversal(const DraftTree& tree,
                                          DistRowFn&& dist_row,
                                          LazyLogitsFn&& lazy_logits,
                                          std::mt19937_64& rng) {
  // Collect the sampled primary spine: 0 = v_0 -> v_1 -> ... -> v_k where each v_{i-1} has valid sparse node_q.
  int16_t spine[kMaxTreeNodes + 1];
  int spine_len = 0;
  spine[spine_len++] = 0;
  {
    int cur = 0;
    while (cur < (int)tree.node_q.size() && tree.node_q[cur].valid() && !tree.node_q[cur].dense &&
           !tree.children[cur].empty() && spine_len <= kMaxTreeNodes) {
      const int16_t c0 = tree.children[cur][0];
      spine[spine_len++] = c0;
      cur = c0;
    }
  }
  const int k = spine_len - 1;
  if (k <= 0) {
    return verify_tree_sampled(tree, dist_row, lazy_logits, rng);
  }

  // Fetch target Dist along the spine nodes v_0 .. v_k (lazy candidate-only, zero full-vocab copy unless dense fallback).
  static thread_local std::vector<hive::spec::Dist> sp_p;
  static thread_local std::vector<hive::spec::Dist> sp_q;
  if ((int)sp_p.size() < k + 1) sp_p.resize((size_t)(k + 1));
  if ((int)sp_q.size() < k) sp_q.resize((size_t)k);
  int32_t sp_x[kMaxTreeNodes];
  bool all_block_ok = true;
  for (int i = 0; i <= k; ++i) {
    const int ni = spine[i];
    sp_p[(size_t)i] = dist_row(ni);
    if (sp_p[(size_t)i].dense && !sp_p[(size_t)i].logits() && !sp_p[(size_t)i].cands.valid) {
      sp_p[(size_t)i].row = lazy_logits(ni);
    }
    if (i < k) {
      sp_q[(size_t)i] = tree.node_q[(size_t)ni];
      sp_x[i] = tree.tok[(size_t)spine[i + 1]];
      if (!hive::spec::block_ok_pair(sp_p[(size_t)i], sp_q[(size_t)i])) all_block_ok = false;
    }
  }
  if (!all_block_ok) {
    return verify_tree_sampled(tree, dist_row, lazy_logits, rng);
  }

  // Step 1: Joint Block Verification on the sampled spine (keeps longest surviving prefix tau in [0..k]).
  double w_tau = 1.0;
  const int tau = hive::spec::block_accept_lazy(
      sp_p.data(), sp_q.data(), sp_x, k, rng, w_tau,
      [&](int idx) { return lazy_logits((int)spine[idx]); });

  VerifyResult res;
  res.accepted_nodes.reserve(16);
  res.emitted_tokens.reserve(16);
  res.accepted_nodes.push_back(0);
  for (int i = 1; i <= tau; ++i) {
    res.accepted_nodes.push_back(spine[i]);
    res.emitted_tokens.push_back(sp_x[i - 1]);
    ++res.n_accepted_drafts;
  }

  std::uniform_real_distribution<double> uni(0.0, 1.0);
  int cur = spine[tau];

  // Step 2: If tau < k, sample from exact residual r_tau(x) = norm(max(0, w_tau * p_tau(x) - q_tau(x)))
  // using exact Sequoia without-replacement over ALL children ch[0..m-1] before falling back to residual bonus draw.
  // Checking ch[0] too is exact because r_tau may still place positive mass on ch[0] when w_tau*p_tau(ch[0]) > q_tau(ch[0]),
  // allowing free continuation down ch[0]'s subtree in Step 3 under fresh Sequoia draws.
  if (tau < k) {
    hive::spec::Dist& p_tau = sp_p[(size_t)tau];
    const hive::spec::Dist& q_tau = sp_q[(size_t)tau];
    const auto& ch = tree.children[(size_t)cur];
    if (ch.empty()) {
      res.bonus_tok = hive::spec::block_residual_draw_lazy(p_tau, q_tau, w_tau, rng, [&] { return lazy_logits(cur); });
      res.emitted_tokens.push_back(res.bonus_tok);
      return res;
    }
    const double Z_tau = hive::spec::block_residual_mass_lazy(p_tau, q_tau, w_tau, [&] { return lazy_logits(cur); });
    if (Z_tau <= 1e-12) {
      res.bonus_tok = hive::spec::block_residual_draw_lazy(p_tau, q_tau, w_tau, rng, [&] { return lazy_logits(cur); });
      res.emitted_tokens.push_back(res.bonus_tok);
      return res;
    }
    double rem_mass = Z_tau;
    int chosen_child = -1;
    int32_t rejected[kMaxTreeNodes];
    int n_rej = 0;
    auto is_rej = [&](int32_t t) {
      for (int r = 0; r < n_rej; ++r) if (rejected[r] == t) return true;
      return false;
    };
    for (size_t idx = 0; idx < ch.size(); ++idx) {
      const int16_t c = ch[idx];
      const int32_t tok_c = tree.tok[(size_t)c];
      const double pc = p_tau.prob_lazy(tok_c, [&] { return lazy_logits(cur); });
      const double qc = q_tau.prob(tok_c);
      const double rc = std::max(0.0, w_tau * pc - qc);
      const double accept_p = (rem_mass > 1e-12) ? std::min(1.0, rc / rem_mass) : 0.0;
      if (accept_p > 0.0 && uni(rng) < accept_p) {
        chosen_child = c;
        break;
      }
      rejected[n_rej++] = tok_c;
      rem_mass = std::max(0.0, rem_mass - rc);
    }
    if (chosen_child >= 0) {
      res.accepted_nodes.push_back((int16_t)chosen_child);
      res.emitted_tokens.push_back(tree.tok[(size_t)chosen_child]);
      ++res.n_accepted_drafts;
      cur = chosen_child;
    } else {
      // Bonus draw from max(0, w_tau * p_tau(x) - q_tau(x)) restricted to x not in `rejected`.
      if (!p_tau.dense) {
        double sum_keep = 0.0;
        for (const auto& kv : p_tau.kept) {
          if (is_rej(kv.first)) continue;
          sum_keep += std::max(0.0, w_tau * ((double)kv.second / p_tau.total) - q_tau.prob(kv.first));
        }
        if (sum_keep > 1e-12) {
          double u = uni(rng) * sum_keep;
          int32_t picked = p_tau.kept.back().first;
          for (const auto& kv : p_tau.kept) {
            if (is_rej(kv.first)) continue;
            const double r_w = std::max(0.0, w_tau * ((double)kv.second / p_tau.total) - q_tau.prob(kv.first));
            if (r_w <= 0.0) continue;
            picked = kv.first;
            u -= r_w;
            if (u <= 0.0) break;
          }
          res.bonus_tok = picked;
        } else {
          res.bonus_tok = hive::spec::block_residual_draw_lazy(p_tau, q_tau, w_tau, rng, [&] { return lazy_logits(cur); });
        }
      } else {
        const float* lg = p_tau.logits() ? p_tau.logits() : lazy_logits(cur);
        if (lg && p_tau.V > 0) {
          if (!p_tau.logits()) p_tau.row = lg;
          double sum_keep = 0.0;
          static thread_local std::vector<double> wv;
          wv.resize((size_t)p_tau.V);
          size_t qj = 0;
          for (int i = 0; i < p_tau.V; ++i) {
            if (is_rej(i)) { wv[(size_t)i] = 0.0; continue; }
            double qi;
            if (!q_tau.dense) {
              while (qj < q_tau.kept.size() && q_tau.kept[qj].first < i) ++qj;
              qi = (qj < q_tau.kept.size() && q_tau.kept[qj].first == i) ? (q_tau.kept[qj].second / q_tau.total) : 0.0;
            } else {
              qi = q_tau.prob(i);
            }
            const double r_w = std::max(0.0, w_tau * (p_tau.e_dense(i) / p_tau.total) - qi);
            wv[(size_t)i] = r_w;
            sum_keep += r_w;
          }
          if (sum_keep > 1e-12) {
            double u = uni(rng) * sum_keep;
            int32_t picked = 0;
            for (int i = 0; i < p_tau.V; ++i) {
              if (wv[(size_t)i] <= 0.0) continue;
              picked = i;
              u -= wv[(size_t)i];
              if (u <= 0.0) break;
            }
            res.bonus_tok = picked;
          } else {
            res.bonus_tok = hive::spec::block_residual_draw_lazy(p_tau, q_tau, w_tau, rng, [&] { return lg; });
          }
        } else {
          res.bonus_tok = hive::spec::block_residual_draw_lazy(p_tau, q_tau, w_tau, rng, [&] { return lg; });
        }
      }
      res.emitted_tokens.push_back(res.bonus_tok);
      return res;
    }
  }

  // Step 3: Exact Sequoia Theorem 1 continuation down the remaining subtree rooted at `cur` (either v_k or chosen side child).
  while (true) {
    hive::spec::Dist p = (cur == spine[k]) ? sp_p[(size_t)k] : dist_row(cur);
    if (p.dense && !p.logits() && !p.cands.valid) p.row = lazy_logits(cur);
    const auto& ch = tree.children[(size_t)cur];
    if (ch.empty()) {
      res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lazy_logits(cur); });
      res.emitted_tokens.push_back(res.bonus_tok);
      break;
    }
    double rem_mass = 1.0;
    int chosen_child = -1;
    int32_t rejected[kMaxTreeNodes];
    int n_rej = 0;
    auto is_rej = [&](int32_t t) {
      for (int r = 0; r < n_rej; ++r) if (rejected[r] == t) return true;
      return false;
    };
    for (int16_t c : ch) {
      const int32_t tok_c = tree.tok[(size_t)c];
      const double pc = p.prob_lazy(tok_c, [&] { return lazy_logits(cur); });
      const double accept_p = (rem_mass > 1e-12) ? std::min(1.0, pc / rem_mass) : 0.0;
      if (accept_p > 0.0 && uni(rng) < accept_p) {
        chosen_child = c;
        break;
      }
      rejected[n_rej++] = tok_c;
      rem_mass = std::max(0.0, rem_mass - pc);
    }
    if (chosen_child >= 0) {
      res.accepted_nodes.push_back((int16_t)chosen_child);
      res.emitted_tokens.push_back(tree.tok[(size_t)chosen_child]);
      ++res.n_accepted_drafts;
      cur = chosen_child;
    } else {
      if (!p.dense) {
        double sum_keep = 0.0;
        for (const auto& kv : p.kept) {
          if (!is_rej(kv.first)) sum_keep += kv.second;
        }
        if (sum_keep > 1e-12) {
          double u = uni(rng) * sum_keep;
          int32_t picked = p.kept.back().first;
          for (const auto& kv : p.kept) {
            if (is_rej(kv.first)) continue;
            picked = kv.first;
            u -= kv.second;
            if (u <= 0.0) break;
          }
          res.bonus_tok = picked;
        } else {
          res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lazy_logits(cur); });
        }
      } else {
        const float* lg = p.logits() ? p.logits() : lazy_logits(cur);
        if (lg && p.V > 0) {
          if (!p.logits()) p.row = lg;
          double sum_keep = 0.0;
          static thread_local std::vector<double> wv;
          wv.resize((size_t)p.V);
          for (int i = 0; i < p.V; ++i) {
            if (is_rej(i)) { wv[(size_t)i] = 0.0; continue; }
            const double v = p.e_dense(i);
            wv[(size_t)i] = v;
            sum_keep += v;
          }
          if (sum_keep > 1e-12) {
            double u = uni(rng) * sum_keep;
            int32_t picked = 0;
            for (int i = 0; i < p.V; ++i) {
              if (wv[(size_t)i] <= 0.0) continue;
              picked = i;
              u -= wv[(size_t)i];
              if (u <= 0.0) break;
            }
            res.bonus_tok = picked;
          } else {
            res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lg; });
          }
        } else {
          res.bonus_tok = hive::spec::draw_lazy(p, rng, [&] { return lg; });
        }
      }
      res.emitted_tokens.push_back(res.bonus_tok);
      break;
    }
  }
  return res;
}

}  // namespace hive::tree
