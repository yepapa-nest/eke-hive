// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash DFly2 5-layer speculative drafter (`model.dfly_layers.*`):
//   block_size = 6 (1 anchor token + 5 mask tokens `120009`).
//   Applies `mtp_fusion` to slot 0 using target `h_last`, runs 5 Gated MLA + FP8 dense MLP layers reusing
//   target sparse KV caches & last top-2048 indices of layers `[25, 29, 33, 37, 41]`, then `final_norm`,
//   then sequentially for step = 0..4 applies `hidden_correction(hidden[step+1], embed(prev_tok))`,
//   projects through target `lm_head`, argmaxes draft token, and computes optional confidence via `confidence_head`.
#pragma once
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/hy4/hy4_model.h"
#include "hive/hy4/hy4_kv_fmt.h"
#include "hive/spec_sample.h"
#include "hive/tree_spec.h"

namespace hive::hy4 {

struct Hy4Seq;

struct Hy4DraftSampling {
  float temperature = 0.f;
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  std::mt19937_64* rng = nullptr;
};

class Hy4Dfly {
 public:
  explicit Hy4Dfly(Hy4Model& model, Hy4KvFmt kv_fmt = Hy4KvFmt::BF16);
  ~Hy4Dfly();

  bool enabled() const { return enabled_; }
  long graph_captures() const { return graph_captures_; }
  long graph_eager_runs() const { return graph_eager_; }
  long graph_replays() const { return graph_replays_; }
  int max_drafts() const { return block_size_ - 1; }  // 5

  // Propose up to `n_drafts` draft tokens starting from anchor token `anchor_tok` at `seq.pos`
  // using `seq.h_last` (target pre-lm_head hidden state of the previous token) and target sparse KV/topk snapshots.
  // Optional `sd` + `out_qd` enables lossless speculative sampling (`HIVE_MTP_SAMPLE_DRAFTS=1`) at T > 0.
  void draft(const Hy4Seq& seq, int32_t anchor_tok, int n_drafts, std::vector<int32_t>& out_tokens,
             std::vector<float>& out_conf, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
             const Hy4DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* out_qd = nullptr);

  // Staged single-sequence DFly2.1 proposal (`steps` k0 .. k1-1 out of `total_steps`):
  //   k0 == 0 runs the 5-layer transformer + batched own_lm_head + logit_correction[0..k1-1] in ONE CUDA Graph.
  //   k0 > 0 reuses resident `h_d_` + `logits_d_` and runs ONLY logit_correction[k0..k1-1] in ONE tiny CUDA Graph.
  //   Returns total drafts produced (`k1`) or `0` if staging is unsupported (non-DFly2.1).
  int draft_stage(const Hy4Seq& seq, int32_t anchor_tok, int k0, int k1, int total_steps,
                  std::vector<int32_t>& out_tokens, std::vector<float>& out_conf,
                  Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                  const Hy4DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* out_qd = nullptr);

  // Batched proposal for `S <= 32` sequences in a single 5-layer pass + batched correction/lm_head steps (1 sync total, CUDA-graphed).
  // Optional `sd` + `out_qd` enables CUDA-graphed lossless speculative sampling (`RtHasDraftBatchSampled`) for T > 0 batches.
  void draft_batch(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                   std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf,
                   Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                   const std::vector<Hy4DraftSampling>* sd = nullptr,
                   std::vector<std::vector<hive::spec::Dist>>* out_qd = nullptr);

  void draft_batch_sampled(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                           const std::vector<Hy4DraftSampling>& sd,
                           std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf,
                           std::vector<std::vector<hive::spec::Dist>>& out_qd,
                           Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
    draft_batch(seqs, anchor_toks, n_drafts, out_tokens, out_conf, blas, dequant_tmp, st, &sd, &out_qd);
  }

  // True token-conditioned autoregressive tree proposal (`RtHasTreeSpec`):
  //   1. Runs a single 5-layer DFly2.1 block pass + own_lm_head [Q, V] + depth-0 logit_correction top-16 in 1 CUDA Graph.
  //   2. Expands adaptive branches at depth 0..Q-1 using batched frontier `logit_correction(h_d_[step], embed(prev_tok))`
  //      (`M <= 3` parent branches per depth, ~0.04 ms/depth), attaching exact `node_q` for lossless SpecInfer/Traversal/ZE.
  //   3. Merges optional suffix continuation `*sfx` up to `budget`.
  bool propose_tree(const Hy4Seq& seq, int32_t anchor_tok, const std::vector<int32_t>* sfx,
                    int budget, int max_depth, float sample_temp, std::mt19937_64* sample_rng,
                    hive::tree::DraftTree& out_tree, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                    const hive::tree::TreeBuildOpts* opts = nullptr);

 private:
  static constexpr int kMaxBatch = 32;
  static constexpr int kMaxMetaLayers = 8;
  static constexpr int kMaxMetaSlots = kMaxMetaLayers * kMaxBatch;
  static constexpr int kSampNC = 64;
  static constexpr int kMaxSteps = 16;
  static constexpr int kTreeMaxBr = 4;
  static constexpr int kTreeTopK = 16;
  static constexpr int kTreeHistSlots = 16;

  struct GraphKey {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const GraphKey& o) const noexcept { return lo == o.lo && hi == o.hi; }
  };
  struct GraphEntry {
    GraphKey key;
    cudaGraphExec_t exec = nullptr;
    bool seen = false, disabled = false;
  };
  std::vector<GraphEntry> graphs_;
  GraphKey last_graph_key_[2] = {{~0ULL, ~0ULL}, {~0ULL, ~0ULL}};
  cudaGraphExec_t last_graph_exec_[2] = {nullptr, nullptr};
  void* graph_tmp_ = nullptr;
  size_t min_tmp_bytes_ = 0;
  long graph_captures_ = 0, graph_eager_ = 0, graph_replays_ = 0;
  void clear_graphs();
  void prepare_graphs(DevBuf& dequant_tmp);
  template <class Fn>
  void gpu_region(int batch, int region, int aux, int steps, cudaStream_t st, Fn&& body, uint64_t extra = 0);
  void run_dfly_layers(int S, int Q, const void* const* kvc_ptrs_d, const bf16* const* kpe_ptrs_d,
                       const int32_t* const* hidx_ptrs_d, const int32_t* hn_d, const uint8_t* dense_d,
                       const int32_t* pos3d_d, int n_splits, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st);

  // Active staged DFly2.1 state (`draft_stage` k0 == 0 -> k0 > 0 continuation)
  const Hy4Seq* stage_seq_ = nullptr;
  int64_t stage_pos_ = -1;
  int stage_steps_ = 0;
  int stage_done_ = 0;
  bool stage_do_sample_ = false;

  Hy4Model& model_;
  Hy4KvFmt kv_fmt_;
  bool enabled_ = false;
  bool fuse012_ = false;
  bool sample_from_anchor_ = false;
  bool use_logit_corr_ = false;
  bool has_own_lm_head_ = false;
  bool conf_with_lc_ = false;
  int block_size_ = 6;
  int mask_tok_ = 120009;
  int n_layers_ = 5;
  int H_ = 3072, V_ = 120832, I_ = 9216, hc_I_ = 3072, lc_I_ = 3072, lc_R_ = 128;
  int n_heads_ = 32, q_lora_ = 1024, kv_lora_ = 512, qk_nope_ = 192, qk_rope_ = 64, v_head_ = 256;
  std::vector<int> tgt_sparse_idx_;  // 5 indices into seq.sparse_kv_c (corresponding to layers 25,29,33,37,41)

  // Packed contiguous H2D metadata slabs (1 cudaMemcpyAsync replaces 7-8 separate H2D calls)
  struct alignas(16) SingleMeta {
    const void* tgt_kvc[kMaxMetaLayers];
    const bf16* tgt_kpe[kMaxMetaLayers];
    const int32_t* hist_idx[kMaxMetaLayers];
    int32_t hist_n[kMaxMetaLayers];
    int32_t ids[kMaxSteps];
    int32_t pos3d[kMaxSteps * 3];
    uint8_t dense[kMaxMetaLayers];
  };
  struct alignas(16) BatchMeta {
    const void* tgt_kvc[kMaxMetaSlots];
    const bf16* tgt_kpe[kMaxMetaSlots];
    const int32_t* hist_idx[kMaxMetaSlots];
    int32_t hist_n[kMaxMetaSlots];
    int32_t ids[kMaxBatch * kMaxSteps];
    int32_t pos3d[kMaxBatch * kMaxSteps * 3];
    int32_t prev_ids[kMaxBatch];
    uint8_t dense[kMaxMetaSlots];
  };
  SingleMeta* s_meta_h_ = nullptr;
  BatchMeta* b_meta_h_ = nullptr;
  DevBuf s_meta_d_, b_meta_d_;

  // Scratch device buffers sized for up to `kMaxBatch * block_size_` draft rows
  DevBuf rope_coeff_d_;
  DevBuf h_d_, ln_d_, sub_d_, h_last_batch_d_, fusion_cat_d_, fusion_out_d_;
  DevBuf q_a_d_, q_b_d_, q_nope_d_, q_pe_d_, q_abs_d_, kv_a_d_, draft_kv_c_d_, draft_k_pe_d_;
  DevBuf o_lat_d_, attn_out_d_, gate_d_, mlp_g_d_, mlp_u_d_, mlp_mid_d_;
  DevBuf hc_cat_d_, hc_g_d_, hc_u_d_, hc_mid_d_, hc_out_d_, prev_emb_d_;
  DevBuf lc_low_d_, step_h_d_;          // DFly2.1 logit_correction low-rank [S, lc_R] and [steps*S, H]
  DevBuf lc_blk_val_d_, lc_blk_idx_d_;  // Fused out_proj_add_argmax per-block reduction workspace
  DevBuf logits_d_;

  // Packed contiguous D2H output slabs (1 D2H copy replaces 2-7 separate cudaMemcpyAsync calls)
  struct alignas(16) SingleSampOut {
    int32_t argmax[kMaxSteps];           // Greedy prefix (128 B with conf)
    float conf[kMaxSteps];
    float mx[kMaxSteps];
    int32_t argmax_id[kMaxSteps];
    int32_t keep[kMaxSteps];
    int32_t ids[kMaxSteps * kSampNC];
    float probs[kMaxSteps * kSampNC];
  };
  struct alignas(16) BatchGreedyOut {
    int32_t argmax[kMaxSteps * kMaxBatch];
    float conf[kMaxSteps * kMaxBatch];
  };
  // Sampled drafting (`HIVE_MTP_SAMPLE_DRAFTS=1`) params: per-seq scalars first, u[] last so active prefix can be sliced.
  struct alignas(16) SampParams {
    float cands_it[kMaxBatch];
    float it[kMaxBatch];
    float top_p[kMaxBatch];
    float min_p[kMaxBatch];
    int32_t top_k[kMaxBatch];
    double u[kMaxSteps * kMaxBatch];
  };
  struct alignas(16) BatchSampOut {
    float mx[kMaxSteps * kMaxBatch];
    int32_t argmax_id[kMaxSteps * kMaxBatch];
    int32_t keep[kMaxSteps * kMaxBatch];
    int32_t ids[kMaxSteps * kMaxBatch * kSampNC];
    float probs[kMaxSteps * kMaxBatch * kSampNC];
  };
  DevBuf samp_cands_d_, samp_ws_d_, samp_params_d_, s_out_d_, b_greedy_out_d_, b_samp_out_d_;
  SampParams* samp_params_h_ = nullptr;
  SingleSampOut* s_out_h_ = nullptr;
  BatchGreedyOut* b_greedy_out_h_ = nullptr;
  BatchSampOut* b_samp_out_h_ = nullptr;

  // Packed tree drafting H2D/D2H slabs (1 H2D + 1 D2H per phase instead of 3-4 separate copies)
  struct alignas(16) TreeStep0Out {
    int32_t top_ids[kTreeMaxBr * kTreeTopK];
    float top_vals[kTreeMaxBr * kTreeTopK];
    float conf0;
  };
  struct alignas(16) TreeRolloutIn {
    int32_t prev_ids[kTreeMaxBr];
    double u[kMaxSteps];
  };
  struct alignas(16) TreeRolloutOut {
    int32_t hist_ids[kTreeHistSlots * kTreeTopK];
    float hist_vals[kTreeHistSlots * kTreeTopK];
    int32_t chosen[kTreeHistSlots];
    float conf[kMaxSteps];
  };
  DevBuf tree_blk_val_d_, tree_blk_idx_d_;
  DevBuf tree_step0_d_, tree_roll_in_d_, tree_roll_out_d_;
  TreeStep0Out* tree_step0_h_ = nullptr;
  TreeRolloutIn* tree_roll_in_h_ = nullptr;
  TreeRolloutOut* tree_roll_out_h_ = nullptr;
  size_t logits_cap_rows_ = 0;
  void ensure_logits(int rows);
};

}  // namespace hive::hy4
