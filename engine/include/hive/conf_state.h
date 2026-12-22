// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Token logprobs and Meta DeepConf (Deep Think with Confidence) online confidence state.
// Computes per-token logprob, optional top-K logprobs, and token confidence
//   C_i = -(1/k) * sum_{j=1..k} log P_i(j)
// directly from the host-resident sampler candidate buffer (zero extra GPU launches when Cands is valid),
// tracks sliding-window group confidence, and supports online early stopping.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

#include "hive/sampler.h"

namespace hive::conf {

struct TokenLogprob {
  int32_t id = -1;
  float lp = 0.f;
};

struct TokenStats {
  bool valid = false;
  float lp = 0.f;      // log P(chosen_token)
  float conf = 0.f;    // DeepConf token confidence: -(1/k) * sum_{j=1..k} log P(top_j)
  std::vector<TokenLogprob> top;
};

struct State {
  bool on = false;
  bool emit_lp = false;         // include per-token lp/c/tlp in token events
  int top_logprobs = 0;         // 0..20 top logprobs per token
  int conf_k = 20;              // k for DeepConf token confidence C_i
  int window = 512;             // sliding window size for group confidence
  float stop_threshold = 0.f;   // > 0: online early stop when group_conf < stop_threshold
  int min_tokens = 64;          // minimum generated tokens before online early stop triggers

  int count = 0;
  double conf_sum = 0.0;
  double win_sum = 0.0;
  std::deque<float> win;
  std::vector<float> group_confs;
  float min_group_conf = std::numeric_limits<float>::infinity();
  float last_group_conf = 0.f;

  void reset() {
    count = 0;
    conf_sum = 0.0;
    win_sum = 0.0;
    win.clear();
    group_confs.clear();
    min_group_conf = std::numeric_limits<float>::infinity();
    last_group_conf = 0.f;
  }

  // Compute token logprob, top_logprobs, and DeepConf token confidence C_i from Cands (fast path)
  // or full logits row (fallback for prefill first token / host-only paths).
  void compute(const hive::sampling::Cands& c, const float* full_logits, int V, int32_t tok, float temperature,
               TokenStats& out) const {
    out.valid = false;
    out.lp = 0.f;
    out.conf = 0.f;
    out.top.clear();
    if (!on) return;

    const int ck = std::max(1, conf_k);
    const int tk = std::clamp(top_logprobs, 0, 20);
    const int need = std::max(ck, tk);
    const float inv_t = temperature > 0.f ? 1.f / temperature : 1.f;

    if (c.valid && !c.idx.empty() && c.idx.size() == c.val.size() && std::isfinite(c.mx) && std::isfinite(c.sum) &&
        c.sum > 0.f) {
      const double log_z = (double)c.mx * (double)inv_t + std::log((double)c.sum);
      std::vector<std::pair<float, int32_t>> pairs;
      pairs.reserve(c.idx.size());
      float tok_logit = -std::numeric_limits<float>::infinity();
      bool found_tok = false;
      for (size_t i = 0; i < c.idx.size(); ++i) {
        const int32_t id = c.idx[i];
        const float v = c.val[i];
        if (id < 0 || !std::isfinite(v)) continue;
        if (id == tok) {
          tok_logit = v;
          found_tok = true;
        }
        pairs.push_back({v, id});
      }
      if (!pairs.empty()) {
        const int n_avail = std::min((int)pairs.size(), need);
        if ((int)pairs.size() > n_avail) {
          std::partial_sort(pairs.begin(), pairs.begin() + n_avail, pairs.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
        } else {
          std::sort(pairs.begin(), pairs.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        const int k_use = std::min(ck, (int)pairs.size());
        double neg_lp_sum = 0.0;
        for (int i = 0; i < k_use; ++i) {
          const double lp_i = std::min(0.0, (double)pairs[i].first * (double)inv_t - log_z);
          neg_lp_sum += -lp_i;
        }
        out.conf = k_use > 0 ? (float)(neg_lp_sum / (double)k_use) : 0.f;
        if (!found_tok && full_logits && tok >= 0 && tok < V) {
          tok_logit = full_logits[tok];
          found_tok = true;
        }
        if (found_tok && std::isfinite(tok_logit)) {
          out.lp = (float)std::min(0.0, (double)tok_logit * (double)inv_t - log_z);
        } else {
          out.lp = (float)std::min(0.0, (double)pairs.back().first * (double)inv_t - log_z);
        }
        if (tk > 0) {
          const int t_use = std::min(tk, (int)pairs.size());
          out.top.reserve((size_t)t_use);
          for (int i = 0; i < t_use; ++i) {
            const float lpi = (float)std::min(0.0, (double)pairs[i].first * (double)inv_t - log_z);
            out.top.push_back({pairs[i].second, lpi});
          }
        }
        out.valid = true;
        return;
      }
    }

    if (full_logits && V > 0) {
      float max_l = -std::numeric_limits<float>::infinity();
      for (int i = 0; i < V; ++i) {
        if (full_logits[i] > max_l) max_l = full_logits[i];
      }
      if (!std::isfinite(max_l)) return;
      double sum_exp = 0.0;
      for (int i = 0; i < V; ++i) {
        const float v = full_logits[i];
        if (std::isfinite(v)) sum_exp += std::exp(((double)v - (double)max_l) * (double)inv_t);
      }
      if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) return;
      const double log_z = (double)max_l * (double)inv_t + std::log(sum_exp);
      const int n_avail = std::min(V, need);
      std::vector<std::pair<float, int32_t>> topv;
      topv.reserve((size_t)n_avail + 1);
      auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
      for (int i = 0; i < V; ++i) {
        const float v = full_logits[i];
        if (!std::isfinite(v)) continue;
        if ((int)topv.size() < n_avail) {
          topv.push_back({v, i});
          if ((int)topv.size() == n_avail) std::make_heap(topv.begin(), topv.end(), cmp);
        } else if (v > topv.front().first) {
          std::pop_heap(topv.begin(), topv.end(), cmp);
          topv.back() = {v, i};
          std::push_heap(topv.begin(), topv.end(), cmp);
        }
      }
      std::sort(topv.begin(), topv.end(), cmp);
      const int k_use = std::min(ck, (int)topv.size());
      double neg_lp_sum = 0.0;
      for (int i = 0; i < k_use; ++i) {
        const double lp_i = std::min(0.0, (double)topv[i].first * (double)inv_t - log_z);
        neg_lp_sum += -lp_i;
      }
      out.conf = k_use > 0 ? (float)(neg_lp_sum / (double)k_use) : 0.f;
      if (tok >= 0 && tok < V && std::isfinite(full_logits[tok])) {
        out.lp = (float)std::min(0.0, (double)full_logits[tok] * (double)inv_t - log_z);
      }
      if (tk > 0) {
        const int t_use = std::min(tk, (int)topv.size());
        out.top.reserve((size_t)t_use);
        for (int i = 0; i < t_use; ++i) {
          const float lpi = (float)std::min(0.0, (double)topv[i].first * (double)inv_t - log_z);
          out.top.push_back({topv[i].second, lpi});
        }
      }
      out.valid = true;
    }
  }

  void feed(float c) {
    if (!on || !std::isfinite(c)) return;
    ++count;
    conf_sum += (double)c;
    const int w = std::max(1, window);
    win.push_back(c);
    win_sum += (double)c;
    if ((int)win.size() > w) {
      win_sum -= (double)win.front();
      win.pop_front();
    }
    const float gc = (float)(win_sum / (double)win.size());
    last_group_conf = gc;
    if ((int)win.size() >= std::min(w, 16)) {
      if (gc < min_group_conf) min_group_conf = gc;
      group_confs.push_back(gc);
    }
  }

  bool should_stop() const {
    if (!on || stop_threshold <= 0.f) return false;
    const int gate_n = std::max(1, std::min(min_tokens, std::max(16, window)));
    if (count < std::max(min_tokens, gate_n)) return false;
    return last_group_conf < stop_threshold;
  }

  float mean_conf() const { return count > 0 ? (float)(conf_sum / (double)count) : 0.f; }

  float min_group() const {
    if (std::isfinite(min_group_conf)) return min_group_conf;
    return count > 0 ? last_group_conf : 0.f;
  }

  float bottom10_group() const {
    if (group_confs.empty()) return min_group();
    std::vector<float> tmp = group_confs;
    const size_t k = std::max<size_t>(1, (tmp.size() + 9) / 10);
    std::nth_element(tmp.begin(), tmp.begin() + (ptrdiff_t)k, tmp.end());
    double s = 0.0;
    for (size_t i = 0; i < k; ++i) s += (double)tmp[i];
    return (float)(s / (double)k);
  }
};

}  // namespace hive::conf
