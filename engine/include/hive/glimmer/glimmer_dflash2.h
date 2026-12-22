// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Native DFlash-2 speculative drafter for Muse Glimmer 1.5 (5-layer W4A16 NVFP4, grouped 2-tap dynamic conv,
// 256-rank predecessor/successor codebook lattice selector, block_size=16, SWA-2048 ring KV cache).
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/glimmer/glimmer_config.h"
#include "hive/glimmer/glimmer_kernels.h"
#include "hive/spec_sample.h"
#include "hive/tree_spec.h"

namespace hive::glimmer {

const char* dflash2_dir();
int dflash2_max_drafts();
std::string dflash2_cache_identity();

struct GlimmerDFlash2State {
  static constexpr int kLayers = 5;
  static constexpr int kRingExtra = 2048;  // headroom for live turn rewind + tree verify rollback (power-of-2 capacity=4096)
  std::array<DevBuf, kLayers> key;         // bf16 [capacity, kv_dim=1024]
  std::array<DevBuf, kLayers> value;       // bf16 [capacity, kv_dim=1024]
  int capacity = 0;
  int kv_dim = 1024;
  int64_t length = 0;
  int64_t valid_lo = 0;  // earliest valid position in ring buffer (0 normally; set on deep rewind > kRingExtra)

  void alloc(int window, int kvd);
  void reset() { length = 0; valid_lo = 0; }
  void truncate(int64_t committed);
  void rewind_to(int64_t target);
  size_t vram_bytes() const {
    size_t n = 0;
    for (int l = 0; l < kLayers; ++l) n += key[l].n + value[l].n;
    return n;
  }
};

struct Df2SampleSpec {
  float temperature = 0.f;  // <= 0: greedy
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  std::mt19937_64* rng = nullptr;
};

class GlimmerDFlash2 {
 public:
  GlimmerDFlash2(const std::string& dir, const GlimmerConfig& target_cfg,
                 const k::Nvfp4Mat& target_embed, const k::Nvfp4Mat& target_lm_head,
                 Blas& blas, cudaStream_t st,
                 const uint8_t* lm_head_mxfp8_q = nullptr, const uint8_t* lm_head_mxfp8_s = nullptr,
                 bool cache_mxfp8 = false);
  ~GlimmerDFlash2();

  const GlimmerDFlash2Config& cfg() const;
  size_t weight_bytes() const;
  long graph_captures() const;
  int capture_slot(int target_layer) const;

  // Capture target layer hidden_states [rows, hidden] into capture_buf [rows, 5 * hidden] at slot s.
  void capture_layer(bf16* capture_buf, int slot, const bf16* h, int rows);

  // Project captured [rows, 5 * hidden] -> target_ctx -> ring KV cache of state starting at target position `start`.
  // When rows > window, only the last `window` rows are projected.
  void append(GlimmerDFlash2State& state, int64_t start, const bf16* capture_buf, int rows);

  // Gather accepted tree nodes on GPU (when need_gather=true) and append to DFlash-2 ring KV in one pass.
  void append_accepted_tree(GlimmerDFlash2State& state, int64_t start, const bf16* capture_buf,
                            const int16_t* acc_nodes_d, int n_keep, bool need_gather, bf16* gather_buf);

  // Graph-capturable batched append across S sequences (S <= 64, tot_rows <= 1024).
  // Call prepare_append_batch() before graph launch, append_batch_gpu() inside the captured graph,
  // and advance_append_batch() after launch.
  void prepare_append_batch(GlimmerDFlash2State* const* states, const int64_t* starts, const int* n_q_arr, int S);
  void append_batch_gpu(const bf16* capture_buf, int tot_rows, int S, int ring_cap);
  void advance_append_batch(GlimmerDFlash2State* const* states, const int64_t* starts, const int* n_q_arr, int S);

  // Tree verification ring append (RoPE at pos0 + depth[i], ring slot (pos0 + i) % ring_cap) + in-place compaction.
  void prepare_append_tree(GlimmerDFlash2State& state, int64_t pos0, const int16_t* depth, int B);
  void append_tree_gpu(const bf16* capture_buf, int B, int ring_cap);
  void compact_ring_kv(GlimmerDFlash2State& state, int64_t pos0, const int16_t* acc_nodes_d, int n_keep);

  // Build a multi-branch DDTree (budget <= 64) from the exact DFlash-2 candidate/score lattice + optional suffix branch.
  bool propose_tree(const GlimmerDFlash2State& state, int32_t anchor, int k_req, int budget, float temperature,
                    std::mt19937_64* rng, const std::vector<int32_t>* suffix, hive::tree::DraftTree& out_tree);

  // Propose up to `k` (<= 15) draft tokens for one sequence from `anchor` token.
  // If spec != nullptr and spec->temperature > 0, fills `q_dists` with sparse top-16 proposal distributions.
  int propose(const GlimmerDFlash2State& state, int32_t anchor, int k,
              std::vector<int32_t>& drafts, std::vector<float>& conf,
              const Df2SampleSpec* spec = nullptr, std::vector<hive::spec::Dist>* q_dists = nullptr);

  // Batched proposal for S sequences (each proposes `k` tokens; S <= 64, S * (k + 1) <= 1024).
  void propose_batch(const GlimmerDFlash2State* const* states, const int32_t* anchors, int S, int k,
                     std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                     const std::vector<Df2SampleSpec>* specs = nullptr,
                     std::vector<std::vector<hive::spec::Dist>>* q_dists = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace hive::glimmer
