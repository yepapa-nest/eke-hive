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
#include <functional>
#include <map>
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
  struct GraphRegion {
    cudaGraphExec_t exec = nullptr;
    bool seen = false, disabled = false;
  };
  std::map<uint64_t, GraphRegion> graphs_;
  void* graph_tmp_ = nullptr;
  long graph_captures_ = 0, graph_eager_ = 0, graph_replays_ = 0;
  void prepare_graphs(DevBuf& dequant_tmp);
  void gpu_region(int batch, int region, int aux, int steps, cudaStream_t st, const std::function<void()>& body);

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

  // Scratch device buffers sized for up to `kMaxBatch * block_size_` draft rows
  DevBuf ids_d_, pos3d_d_, prev_ids_d_;
  DevBuf h_d_, ln_d_, sub_d_, h_last_batch_d_, fusion_cat_d_, fusion_out_d_;
  DevBuf q_a_d_, q_b_d_, q_nope_d_, q_pe_d_, q_abs_d_, kv_a_d_, draft_kv_c_d_, draft_k_pe_d_;
  DevBuf o_lat_d_, attn_out_d_, gate_d_, mlp_g_d_, mlp_u_d_, mlp_mid_d_;
  DevBuf hc_cat_d_, hc_g_d_, hc_u_d_, hc_mid_d_, hc_out_d_, prev_emb_d_;
  DevBuf lc_low_d_, step_h_d_;       // DFly2.1 logit_correction low-rank [S, lc_R] and [steps*S, H]
  DevBuf lc_blk_val_d_, lc_blk_idx_d_;  // Fused out_proj_add_argmax per-block reduction workspace
  DevBuf logits_d_, conf_d_, argmax_d_;
  // Sampled drafting (`HIVE_MTP_SAMPLE_DRAFTS=1`) CUDA-graphed top-64 GPU candidate & draw scratch
  static constexpr int kSampNC = 64;
  static constexpr int kMaxSteps = 16;
  struct SampParams {
    double u[kMaxSteps * kMaxBatch];
    float cands_it[kMaxBatch];
    float it[kMaxBatch];
    float top_p[kMaxBatch];
    float min_p[kMaxBatch];
    int32_t top_k[kMaxBatch];
  };
  struct SampOut {
    float mx[kMaxSteps * kMaxBatch];
    int32_t argmax_id[kMaxSteps * kMaxBatch];
    int32_t keep[kMaxSteps * kMaxBatch];
    int32_t ids[kMaxSteps * kMaxBatch * kSampNC];
    float probs[kMaxSteps * kMaxBatch * kSampNC];
  };
  DevBuf samp_cands_d_, samp_ws_d_, samp_params_d_, samp_out_d_;
  SampParams* samp_params_h_ = nullptr;
  SampOut* samp_out_h_ = nullptr;
  static constexpr int kTreeMaxBr = 4;
  static constexpr int kTreeTopK = 16;
  static constexpr int kTreeHistSlots = 16;
  DevBuf tree_blk_val_d_, tree_blk_idx_d_, tree_top_ids_d_, tree_top_vals_d_;
  DevBuf tree_hist_ids_d_, tree_hist_vals_d_, tree_chosen_d_;
  int32_t* tree_top_ids_h_ = nullptr;
  float* tree_top_vals_h_ = nullptr;
  int32_t* tree_chosen_h_ = nullptr;
  size_t logits_cap_rows_ = 0;
  void ensure_logits(int rows);
  int32_t* ids_h_ = nullptr;
  int32_t* pos3d_h_ = nullptr;
  int32_t* prev_ids_h_ = nullptr;
  int32_t* argmax_h_ = nullptr;
  float* conf_h_ = nullptr;

  // Batched DFly2 attention per-layer host/device metadata (`n_layers_ * kMaxBatch` host slots prevent async race)
  const void** b_tgt_kvc_h_ = nullptr;
  const bf16** b_tgt_kpe_h_ = nullptr;
  const int32_t** b_hist_idx_h_ = nullptr;
  int32_t* b_hist_n_h_ = nullptr;
  uint8_t* b_dense_h_ = nullptr;
  DevBuf b_tgt_kvc_d_, b_tgt_kpe_d_, b_hist_idx_d_, b_hist_n_d_, b_dense_d_;
};

}  // namespace hive::hy4
