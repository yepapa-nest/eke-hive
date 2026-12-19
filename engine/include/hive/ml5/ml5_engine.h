// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Mistral Large 5 execution engine (Prefill, Decode single/batch, Sequential 3-token MTP, Session Snapshots).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/grow_buf.h"
#include "hive/host_image.h"
#include "hive/ml5/ml5_experts.h"
#include "hive/ml5/ml5_kernels.h"
#include "hive/ml5/ml5_model.h"
#include "hive/qwen/qwen_dflash2.h"

namespace hive::ml5 {

struct Ml5VerifyPart {
  struct Ml5Seq* seq = nullptr;
  const int32_t* ids = nullptr;
  int M = 0;
};

struct Ml5SampleSpec {
  float temperature = 0.f;
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  float u[8] = {};
};

struct Ml5ImagePatch {
  int start = 0;       // token index in current chunk where image spans start
  int n_vit_h = 0;     // patch grid height (even)
  int n_vit_w = 0;     // patch grid width (even)
  const bf16* emb_dev = nullptr;  // encoded vision embeddings [(gh/2)*(gw/2), dim]
};

// Per-sequence recurrent (GDP) and sparse KV (DSA + MTP) state.
struct Ml5Seq {
  int64_t pos = 0;
  int64_t mtp_pos = 0;
  bool h_last_valid = false;

  // GDP state per GDP layer:
  //   conv_state: [conv_dim, conv_kernel - 1] BF16
  //   ssm_state:  [n_v_heads, v_head_dim, qk_head_dim] FP32
  std::vector<DevBuf> gdp_conv;
  std::vector<DevBuf> gdp_ssm;

  // Speculative verification per-step rollback snapshots (allocated lazily on first verify):
  //   gdp_conv_snap[gi]: [kMaxVerifySteps, conv_dim, conv_kernel - 1] BF16 (post-token m state at slice m)
  //   gdp_ssm_snap[gi]:  [kMaxVerifySteps, n_v_heads, v_head_dim, qk_head_dim] FP32
  //   gdp_conv_pre[gi], gdp_ssm_pre[gi]: pre-verify snapshot (used only if n_keep == 0)
  //   h_verify_snap: [kMaxVerifySteps, dim] BF16 (post-token m final hidden state)
  static constexpr int kMaxVerifySteps = 8;
  std::vector<DevBuf> gdp_conv_snap;
  std::vector<DevBuf> gdp_ssm_snap;
  std::vector<DevBuf> gdp_conv_pre;
  std::vector<DevBuf> gdp_ssm_pre;
  DevBuf h_verify_snap;
  DevBuf h_pre_verify;  // [dim] BF16 pre-verify h_last for MTP KV sync if draft was skipped
  int verify_steps_recorded = 0;
  bool gdp_snap_valid = false;

  // DSA state per DSA layer (GrowBuf dynamically mapped in VRAM):
  //   kv:    [cap, 528] uint8 FP8 KV rows
  //   idx_k: [cap, 132] uint8 FP8 indexer K rows (only for layers with has_indexer)
  std::vector<GrowBuf> dsa_kv;
  std::vector<GrowBuf> dsa_idx_k;
  int64_t kv_cap = 0;

  // MTP layer DSA KV + indexer K cache
  GrowBuf mtp_kv;
  GrowBuf mtp_idx_k;
  int64_t mtp_kv_cap = 0;

  // Last token hidden state (post final RMSNorm) for sequential MTP drafting
  DevBuf h_last;  // [dim] BF16
};

class Ml5Engine {
 public:
  Ml5Engine(Ml5Model& model, Ml5Experts& experts, int64_t max_ctx, int max_batch, int max_chunk, bool enable_mtp);
  ~Ml5Engine();

  std::unique_ptr<Ml5Seq> new_seq() const;
  void reset_seq(Ml5Seq& s) const;
  bool kv_above_base(const Ml5Seq& s) const { return s.kv_cap > kKvBaseCap; }
  void ensure_kv_cap(Ml5Seq& s, int64_t need_pos) const;
  void ensure_mtp_kv_cap(Ml5Seq& s, int64_t need_pos) const;

  void save_image(const Ml5Seq& s, std::vector<HostImageBuffer>& bufs, int64_t& pos_out,
                  bool& h_valid_out, int64_t& mtp_pos_out) const;
  void load_image(Ml5Seq& s, const std::vector<HostImageBuffer>& bufs, int64_t pos,
                  bool h_valid, int64_t mtp_pos, int64_t keep_kv = 0, int64_t keep_mtp = 0) const;

  // Single-sequence prefill or decode forward. Writes last-row logits (or all rows if all_logits) to logits_dev_.
  // Returns argmax token id of the last row if compute_logits is true, else -1.
  int32_t forward(Ml5Seq& seq, const int32_t* ids_host, int M,
                  const std::vector<Ml5ImagePatch>* images,
                  bool compute_logits, bool all_logits,
                  const std::function<void()>& layer_yield = {});

  // Batched 1-token decode across B sequences. Writes [B, vocab] logits to logits_dev_.
  void forward_batch(std::vector<Ml5Seq*>& seqs, const int32_t* ids_host);

  // True batched speculative verify across S sequences (total rows R = sum(M_s) <= 32).
  // Saves GDP snapshots per part, batches all dense/MoE/lm_head ops, writes [R, vocab] into logits_dev_.
  void forward_verify_multi(const std::vector<Ml5VerifyPart>& parts);

  // Speculative verify: saves GDP state before verifying M tokens, runs forward with all_logits=true.
  // rollback_gdp() restores GDP state for accepted prefix; sync_mtp_after_verify() syncs exact MTP KV rows.
  void save_gdp_snapshot(Ml5Seq& seq);
  void rollback_gdp(Ml5Seq& seq, int n_keep, const int32_t* accepted_ids);
  void sync_mtp_after_verify(Ml5Seq& seq, int n_keep, const int32_t* verify_ids);

  // Sequential MTP drafting (full or staged k0..k1, greedy or lossless T>0 sampled).
  // When sd != nullptr (temperature > 0), writes top-sd_topk() sparse draft distributions into
  // q_ids_out/q_probs_out (size >= k1 * sd_topk()). Returns total drafts now present in drafts.
  int mtp_draft_stage(Ml5Seq& seq, int32_t last_tok, int k0, int k1,
                      std::vector<int32_t>& drafts, std::vector<float>& conf,
                      const Ml5SampleSpec* sd = nullptr,
                      int32_t* q_ids_out = nullptr, float* q_probs_out = nullptr);

  void mtp_draft(Ml5Seq& seq, int32_t last_tok, int k_draft,
                 std::vector<int32_t>& drafts, std::vector<float>& conf,
                 const Ml5SampleSpec* sd = nullptr,
                 int32_t* q_ids_out = nullptr, float* q_probs_out = nullptr) {
    mtp_draft_stage(seq, last_tok, 0, k_draft, drafts, conf, sd, q_ids_out, q_probs_out);
  }

  // True batched MTP drafting across S sequences simultaneously (greedy or per-sequence sampled).
  void mtp_draft_batch(std::vector<Ml5Seq*>& seqs, const std::vector<int32_t>& toks, int k_draft,
                       std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                       const std::vector<Ml5SampleSpec>* sd = nullptr,
                       std::vector<int32_t>* q_ids_out = nullptr, std::vector<float>* q_probs_out = nullptr);

  float* logits_dev() const { return static_cast<float*>(logits_dev_.p); }
  int vocab() const { return cfg_.vocab_size; }
  bool mtp_on() const { return mtp_on_; }
  int mtp_k() const { return mtp_k_; }
  int sd_topk() const { return sd_topk_; }
  cudaStream_t stream() const { return stream_; }
  long graph_captures() const { return graph_captures_; }
  long graph_replays() const { return graph_replays_; }
  void clear_decode_graphs();

  std::function<bool()> kv_reclaim_;

 private:
  static constexpr int64_t kKvBaseCap = 2048;
  static constexpr int64_t kKvStep = 2048;

  void run_block_single(Ml5Seq& seq, const Ml5BlockW& b, int M, int64_t pos0,
                        const int64_t* pos0_d, int T_stride, bool pre_read_done,
                        const Ml5BlockW* next_blk, bool is_last_block, bool record_verify_snaps);
  void run_block_batch(std::vector<Ml5Seq*>& seqs, const Ml5BlockW& b, int B, int T_max,
                       bool pre_read_done, const Ml5BlockW* next_blk, bool is_last_block);
  void run_block_verify_multi(const std::vector<Ml5VerifyPart>& parts, const std::vector<int>& row_off,
                              const Ml5BlockW& b, int R, bool pre_read_done,
                              const Ml5BlockW* next_blk, bool is_last_block,
                              bool use_batched_dsa = false, int T_arg = 0);
  void run_mtp_step(Ml5Seq& seq, const bf16* tok_emb_d, const bf16* h_in_d, bf16* h_out_d,
                    int64_t pos, const int64_t* pos_d = nullptr, int T_stride = 0);
  void run_mtp_step_batch(std::vector<Ml5Seq*>& seqs, const bf16* tok_embs_d, const bf16* h_in_d,
                          bf16* h_out_d, int B, int T_max, const int64_t* pos_d = nullptr);
  void run_mtp_kv_only(Ml5Seq& seq, const bf16* tok_embs_d, const bf16* h_in_d, int M, int64_t pos0);
  void run_mtp_kv_only_batch(const bf16* tok_embs_d, int B);
  void run_router(const MoeDenseW& moe, const bf16* x, int M, float* out_f32, cudaStream_t st,
                  float* f32_scratch = nullptr);
  void compute_lm_head(const bf16* h_normed, int rows);
  int compute_draft_head(const bf16* h_normed, int rows, float* out_f32);
  void embed_tokens(const int32_t* ids_host, int M, bf16* out_dev);
  void ensure_scratch(DevBuf& b, size_t need);

  Ml5Model& model_;
  Ml5Experts& experts_;
  Ml5Config cfg_;
  int64_t max_ctx_ = 65536;
  int max_batch_ = 8;
  int max_chunk_ = 512;
  bool mtp_on_ = false;
  int mtp_k_ = 3;
  int sd_topk_ = kMl5DraftSdMaxK;
  bool decode_graph_on_ = true;
  bool moe_overlap_on_ = true;
  cudaStream_t stream_ = nullptr;
  cudaStream_t moe_side_stream_ = nullptr;
  cudaEvent_t ev_moe_fork_ = nullptr;
  cudaEvent_t ev_moe_join_ = nullptr;

  // CUDA Graph cache for zero-sync single-seq decode / MTP verify (all-resident mode).
  struct DecodeGraphEntry {
    const Ml5Seq* seq = nullptr;
    const void* state_tag = nullptr;  // device ptr of seq.gdp_ssm[0] / dsa_kv[0]
    int M = 0;
    int64_t kv_cap = 0;
    int T_bucket = 0;  // -1: <256, 0: 256..dsa_topk, >0: bucketed T_stride
    bool compute_logits = false;
    bool all_logits = false;
    bool record_snaps = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<DecodeGraphEntry> decode_graphs_;
  struct MtpGraphEntry {
    const Ml5Seq* seq = nullptr;
    const void* kv_tag = nullptr;
    int64_t mtp_kv_cap = 0;
    int T_bucket = 0;
    int k0 = 0;
    int k1 = 0;
    bool sampled = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<MtpGraphEntry> mtp_graphs_;
  struct MtpBatchGraphEntry {
    int B = 0;
    int K = 0;
    int T_bucket = 0;
    bool sampled = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<MtpBatchGraphEntry> mtp_batch_graphs_;
  struct BatchGraphEntry {
    int B = 0;
    int T_bucket = 0;
    bool sync_mtp_all = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<BatchGraphEntry> batch_graphs_;
  struct VerifyMultiGraphEntry {
    int np = 0;
    int R = 0;
    int T_bucket = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<VerifyMultiGraphEntry> verify_multi_graphs_;
  long graph_captures_ = 0;
  long graph_replays_ = 0;
  int rollback_slot_ = 0;

  // Staged MTP chain continuation state
  const Ml5Seq* mtp_chain_seq_ = nullptr;
  int64_t mtp_chain_pos_ = -1;
  int mtp_chain_n_ = 0;
  int32_t mtp_chain_tok_ = 0;
  bool mtp_chain_sd_ = false;
  Ml5SampleSpec mtp_chain_sd_spec_{};

  // Scratch buffers
  DevBuf emb_d_, streams_d_, normed_d_, shortcut_d_, ffn_in_d_;
  DevBuf mixer_out_d_, ffn_out_d_, shared_out_d_, routed_out_d_;
  DevBuf gdp_qkv_gate_d_, gdp_decay_beta_d_, gdp_core_d_, gdp_normed_d_;
  DevBuf dsa_qkv_d_, dsa_attn_d_, idx_q_in_d_, idx_q_d_, idx_k_d_, idx_w_d_;
  DevBuf idx_q_fp8_d_, idx_w_eff_d_;
  DevBuf idx_scores_d_, topk_idx_d_, topk_ws_d_, splitk_scratch_d_;
  DevBuf dense_mid_d_, moe_router_logits_d_, moe_ids_d_, moe_w_d_;
  DevBuf moe_latent_d_, moe_acc_f32_d_, moe_latent_out_d_, moe_latent_norm_d_;
  DevBuf linear_deq_d_;
  size_t linear_deq_elems_ = 0;
  DevBuf side_linear_deq_d_;
  size_t side_linear_deq_elems_ = 0;

  // MTP scratch buffers
  DevBuf mtp_ne_d_, mtp_nh_d_, mtp_cat_d_, mtp_x_d_, mtp_res_d_, mtp_h_out_d_;
  DevBuf mtp_h_ping_d_;  // [2 * max_batch_, dim] BF16 ping-pong hidden for staged/batched MTP
  DevBuf mtp_tok_d_, mtp_pos_d_, mtp_stage_ids_d_, mtp_stage_prob_d_, draft_pick_part_d_;
  DevBuf mtp_sd_tval_d_, mtp_sd_tidx_d_, mtp_sd_params_d_;
  DevBuf mtp_stage_qids_d_, mtp_stage_qprobs_d_;
  Ml5DraftSdParams* mtp_sd_params_pin_ = nullptr;
  int32_t* mtp_stage_ids_pin_ = nullptr;
  float* mtp_stage_prob_pin_ = nullptr;
  int32_t* mtp_stage_qids_pin_ = nullptr;
  float* mtp_stage_qprobs_pin_ = nullptr;

  // Persistent pinned + device batch pointer tables (zero per-layer allocs / H2D copies in forward_batch / verify / rollback)
  bf16** batch_conv_pin_ = nullptr;
  bf16** batch_conv_snap_pin_ = nullptr;
  float** batch_ssm_pin_ = nullptr;
  float** batch_ssm_snap_pin_ = nullptr;
  uint8_t** batch_kv_pin_ = nullptr;
  uint8_t** batch_idx_pin_ = nullptr;
  bf16** batch_h_last_pin_ = nullptr;
  bf16** batch_h_snap_pin_ = nullptr;
  int32_t* batch_h_last_row_pin_ = nullptr;
  uint8_t** batch_mtp_kv_pin_ = nullptr;
  uint8_t** batch_mtp_idx_pin_ = nullptr;
  int64_t* batch_mtp_pos_pin_ = nullptr;
  int64_t* batch_pos_pin_ = nullptr;
  int32_t* batch_row_off_pin_ = nullptr;
  int32_t* batch_row_m_pin_ = nullptr;
  DevBuf batch_conv_d_, batch_conv_snap_d_, batch_ssm_d_, batch_ssm_snap_d_;
  DevBuf batch_kv_d_, batch_idx_d_, batch_h_last_d_, batch_h_snap_d_, batch_h_last_row_d_;
  DevBuf batch_mtp_kv_d_, batch_mtp_idx_d_, batch_mtp_pos_d_;
  DevBuf batch_row_off_d_, batch_row_m_d_;

  DevBuf logits_dev_;
  DevBuf ids_dev_, pos_d_, batch_ptrs_d_, batch_pos_d_;
  int32_t* ids_pin_ = nullptr;
  int64_t* pos_pin_ = nullptr;
  int32_t* argmax_d_ = nullptr;
  int32_t* argmax_pin_ = nullptr;
  float* conf_d_ = nullptr;
  float* conf_pin_ = nullptr;
};

}  // namespace hive::ml5
