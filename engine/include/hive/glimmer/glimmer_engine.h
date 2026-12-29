// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Native Muse Glimmer 1.5 engine (30B dense NVFP4 W4A4/W4A16, paged BF16 SWA+Global KV, ViT-G/14 vision, DFlash-2).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "hive/devbuf.h"
#include "hive/glimmer/glimmer_config.h"
#include "hive/glimmer/glimmer_dflash2.h"
#include "hive/glimmer/glimmer_kernels.h"
#include "hive/spec_sample.h"

namespace hive::glimmer {

class GlimmerEngine;

struct GlimmerSeq {
  int64_t pos = 0;
  std::vector<int32_t> tokens;
  int64_t swa_lo = 0;               // first position whose sliding page is still held (kPage-aligned)
  std::vector<bf16*> pages_s;       // sliding-layer page pointers (index = pos / kPage; released = nullptr)
  std::vector<bf16*> pages_f;       // full-layer page pointers
  DevBuf tab_s, tab_f;              // device copies of page pointer tables
  int64_t max_ctx = 0;
  size_t tb_s = 0, tb_f = 0;
  GlimmerDFlash2State df2;          // DFlash-2 ring KV state (allocated when DFlash-2 active)
  bool broken = false;
  GlimmerEngine* owner = nullptr;
  std::weak_ptr<bool> owner_alive;

  GlimmerSeq() = default;
  ~GlimmerSeq();
  GlimmerSeq(const GlimmerSeq&) = delete;
  GlimmerSeq& operator=(const GlimmerSeq&) = delete;
  GlimmerSeq(GlimmerSeq&& o) noexcept;
  GlimmerSeq& operator=(GlimmerSeq&& o) noexcept;

  struct Piece {
    const void* host;
    const void* dev;
    size_t n;
    bool append;
  };
  void save_plan(std::vector<Piece>& out, std::vector<std::vector<uint8_t>>& hold) const;
};

struct GlimmerImage {
  int row = 0;
  int gh = 0;  // patch grid height (multiple of 2)
  int gw = 0;  // patch grid width (multiple of 2)
  const bf16* patches = nullptr;  // device bf16 [gh * gw, 1176]
};

struct VramPrefixBlob {
  int64_t pos = 0;
  int64_t swa_lo = 0;
  int64_t df2_len = 0;
  int64_t df2_valid_lo = 0;
  size_t df2_slice_bytes = 0;
  bool has_df2 = false;
  DevBuf data;
};

class GlimmerEngine {
 public:
  GlimmerEngine(const std::string& ckpt_dir, const std::string& assistant_dir, int64_t max_ctx, int max_batch, int max_chunk = 1024);
  ~GlimmerEngine();

  const GlimmerConfig& cfg() const;
  int max_chunk() const;
  bool kv_fp8() const;
  void init_seq(GlimmerSeq& s, int64_t cap);
  void reset_seq(GlimmerSeq& s);
  void release_kv(GlimmerSeq& s);
  void register_seq(GlimmerSeq& s);
  void unregister_seq(GlimmerSeq& s);
  bool reclaim_excess_swa();
  size_t seq_vram_bytes(const GlimmerSeq& s) const;
  bool rewind(GlimmerSeq& s, int64_t n);
  bool capture_vram_prefix(const GlimmerSeq& s, VramPrefixBlob& out, size_t max_entry_bytes);
  void restore_vram_prefix(GlimmerSeq& s, const VramPrefixBlob& blob);
  void load_views(GlimmerSeq& s, const std::vector<std::pair<const uint8_t*, size_t>>& views,
                  const std::function<void(void*, const uint8_t*, size_t)>& h2d);
  void load_image_pieces(GlimmerSeq& s, int64_t pos, int64_t swa_lo, int64_t df2_len,
                         bool has_df2, bool reuse_full_pages,
                         const std::function<void(int piece_idx, void* dev_dst)>& copy_piece);
  const void* kv_alloc_base(const void* dev_ptr) const;

  std::function<bool()> kv_reclaim;
  std::function<void(int layer)> layer_boundary;
  std::function<bool()> layer_boundary_due;

  // Dedicated inner work-buffer bank for mid-prefill layer yields (Hy4 parity; zero D2D copy, full CUDA Graph replay).
  void alloc_yield_rows(int cap);
  int yield_rows_cap() const;
  void yield_enter();
  void yield_leave();

  void prefill(GlimmerSeq& s, const int32_t* ids, int T, float* logits_host,
               const std::vector<GlimmerImage>* images = nullptr,
               const std::function<void(int)>* on_layer = nullptr,
               bool compute_logits = true);
  void decode(GlimmerSeq* const* seqs, const int32_t* ids, int M, float* logits_host);
  void verify_batch(GlimmerSeq* const* seqs, const int* M_arr, int S, const int32_t* ids, float* logits_host,
                    bool compute_logits = true);
  // Capture exact 5-layer DFlash-2 tap hidden states ([T, 5 * hidden] bf16) and post-final_norm hidden states
  // ([T, hidden] bf16) for offline DFlash-2 teacher distillation without modifying the serving path.
  void capture_distill_features(GlimmerSeq& s, const int32_t* ids, int T, uint16_t* taps_out, uint16_t* final_h_out);
  void compute_logits_slice(int row0, int count);
  int max_logits_rows() const;
  void rollback_batch(const int* n_keep, int S);

  // Single-sequence speculative tree verification + in-place KV/DFlash-2 compaction (B <= 64, CUDA-Graphed).
  bool mtp_draft_tree(GlimmerSeq& s, int32_t tok, int k, int budget, float temperature,
                      std::mt19937_64* rng, const std::vector<int32_t>* suffix, hive::tree::DraftTree& out_tree,
                      const hive::tree::TreeBuildOpts* opts = nullptr);
  void verify_tree(GlimmerSeq& s, const hive::tree::DraftTree& tree, float* logits_host);
  void commit_tree(GlimmerSeq& s, const hive::tree::DraftTree& tree, const std::vector<int16_t>& acc_nodes);

  bool has_vision() const;
  bool vision_loaded() const;
  void ensure_vision();
  int vision_max_tokens() const;

  bool mtp_on() const;
  int mtp_k() const;
  int mtp_draft(GlimmerSeq& s, int32_t tok, int k, std::vector<int32_t>& drafts, std::vector<float>& conf,
                const Df2SampleSpec* spec = nullptr, std::vector<hive::spec::Dist>* q_dists = nullptr);
  void mtp_draft_batch(GlimmerSeq* const* seqs, const int32_t* toks, int S, int k,
                       std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                       const std::vector<Df2SampleSpec>* specs = nullptr,
                       std::vector<std::vector<hive::spec::Dist>>* q_dists = nullptr);

  const float* logits_dev() const;
  float* logits_dev_mut();
  float* logits_host_buf();
  void set_host_logits(bool on);
  cudaStream_t stream() const;
  size_t weight_bytes() const;
  long graph_captures() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace hive::glimmer
