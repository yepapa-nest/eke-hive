// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/grow_buf.h"

namespace hive::qwen {

// Empty and unset select the native MTP path. A nonempty path must load successfully.
const char* dflash2_dir();
bool dflash2_needs_mtp();
int dflash2_max_drafts();
std::string dflash2_cache_identity();

enum class DFlash2CaptureMode { HcMix = 0, HcMean = 1, HcMixSame = 2, HcMlpMix = 3, HcMixer = 4, HcStream0 = 5 };
DFlash2CaptureMode dflash2_capture_mode();
const char* dflash2_capture_mode_name(DFlash2CaptureMode m);

struct QwenDFlash2Config {
  static constexpr int hidden = 2048, layers = 5, heads = 16, kv_heads = 2;
  static constexpr int block = 8, conv_proj = 512, rank = 256, top_k = 16;
  static constexpr int hc_count = 4, hc_lowrank = 256;
  int head_dim = 128;
  int inter = 6144;
  int rope_dim = 128;
  int vocab = 248320, mask = 248077, window = 2048, full_cap = 16384;
  bool is_causal = true;
  bool use_hc = false;
  bool use_attn_output_gate = false;
  bool gemma_block_norm = false;
  bool gemma_hidden_norm = false;
  bool use_final_hc_mixer = false;
  bool has_final_layernorm = true;
  float clip_mlp_output = 0.f;
  std::array<bool, layers> is_full_attn{false, false, false, false, false};
  bool mtp_prefix = false;
  int mtp_t1_rank = 256;
  float mtp_t1_eps = 1e-6f;
  bool mtp_t1_gemma_norm = false;
  int tail_slots = 7;
  float eps = 1e-6f, theta = 10000000.f, embedding_scale = 1.f, output_multiplier = 1.f, softcap = 0.f;
  std::array<int, layers> target_layers{19, 23, 27, 31, 35};
  int kv_dim() const { return kv_heads * head_dim; }
  int q_dim() const { return heads * head_dim; }
  int hcw() const { return hc_count * hidden; }
  static QwenDFlash2Config load(const std::string& dir);
};

// Bounded ring of projected target-feature K/V per draft layer.
// Eight spare rows preserve every possible verify rollback (up to 7 drafts + 1 anchor).
struct QwenDFlash2State {
  std::array<GrowBuf, QwenDFlash2Config::layers> key, value;
  std::array<int, QwenDFlash2Config::layers> cap_l{};
  int capacity = 0;
  int kv_dim = 256;
  int64_t length = 0;
  void reserve(int64_t sequence_cap, const QwenDFlash2Config& cfg);
  size_t bytes_at(int l, int64_t positions) const;
  size_t bytes_at(int64_t positions) const { return bytes_at(0, positions); }
  size_t grow_cost(int64_t positions) const;
  bool ensure(int64_t positions);
  size_t trim(int64_t positions);
  void truncate(int64_t committed);
  size_t vram_bytes() const {
    size_t n = 0;
    for (int l = 0; l < QwenDFlash2Config::layers; ++l) n += key[l].mapped + value[l].mapped;
    return n;
  }
};

struct Df2SampleSpec {
  float temperature = 0.f;  // <= 0: greedy
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  float u[7] = {};          // per-slot uniform draws in [0, 1)
};

struct Df2StepParams {
  int64_t length = 0;
  int32_t anchor = 0;
  int capacity = 0;
  int capacity_l[QwenDFlash2Config::layers] = {};
  float inv_temp = 0.f;     // 0 = greedy argmax; >0 = 1/temperature
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  int u_offset = 0;         // 0 for DFlash2 (u[0..6]); 1 for DMTP tail (u[1..6])
  float u[7] = {};
  const bf16* ck[QwenDFlash2Config::layers] = {};
  const bf16* cv[QwenDFlash2Config::layers] = {};
};

struct Df2BatchParams {
  int64_t length[16] = {};
  int32_t anchor[16] = {};
  int capacity[16] = {};
  int capacity_l[16][QwenDFlash2Config::layers] = {};
  const bf16* ck[16][QwenDFlash2Config::layers] = {};
  const bf16* cv[16][QwenDFlash2Config::layers] = {};
};

class QwenDFlash2 {
 public:
  using Head = std::function<void(const bf16*, int, float*)>;
  using MakeRoom = std::function<void(size_t)>;
  QwenDFlash2(const std::string& dir, cudaStream_t stream, int max_chunk);
  ~QwenDFlash2();
  const QwenDFlash2Config& config() const { return cfg_; }
  bool is_dmtp() const { return cfg_.mtp_prefix; }
  DFlash2CaptureMode capture_mode() const { return cap_mode_; }
  size_t weight_bytes() const { return weight_bytes_; }
  int capture_slot(int layer) const;

  struct Capture {
    DevBuf hidden;
    int first = 0, rows = 0;
  };
  struct CaptureLease {
    QwenDFlash2* owner = nullptr;
    std::unique_ptr<Capture> data;
    CaptureLease() = default;
    CaptureLease(QwenDFlash2* o, std::unique_ptr<Capture> d) : owner(o), data(std::move(d)) {}
    CaptureLease(const CaptureLease&) = delete;
    CaptureLease& operator=(const CaptureLease&) = delete;
    CaptureLease(CaptureLease&& o) noexcept : owner(o.owner), data(std::move(o.data)) { o.owner = nullptr; }
    CaptureLease& operator=(CaptureLease&& o) noexcept {
      if (this != &o) {
        if (owner && data) owner->captures_.push_back(std::move(data));
        owner = o.owner; data = std::move(o.data); o.owner = nullptr;
      }
      return *this;
    }
    ~CaptureLease();
    explicit operator bool() const { return data != nullptr; }
  };
  CaptureLease capture(int rows, const MakeRoom& room);
  void capture_mixed(Capture& c, int layer, const bf16* x, int rows, int row_offset = 0);
  void capture_mean(Capture& c, int layer, const bf16* streams, int rows, int row_offset = 0);
  void capture_stream0(Capture& c, int layer, const bf16* streams, int rows, int row_offset = 0);
  // Direct capture into a fixed device buffer (used by CUDA-graph decode/verify paths).
  void capture_mixed_raw(bf16* dst, int layer, const bf16* x, int rows);
  void capture_mean_raw(bf16* dst, int layer, const bf16* streams, int rows);
  void capture_stream0_raw(bf16* dst, int layer, const bf16* streams, int rows);

  void append(QwenDFlash2State& state, int64_t start, const bf16* features, int rows);
  // Embeddings are raw shared target embeddings [anchor, mask, ...]. Returns normalized block rows [rows, H].
  const bf16* forward(const QwenDFlash2State& state, const bf16* embeddings, int rows);
  // Batched forward for S sequences (each block_rows in [2..8], S * block_rows <= 64). Returns [S * block_rows, H].
  const bf16* forward_batch(const QwenDFlash2State* const* states, int S, const bf16* embeddings, int block_rows);
  void propose(const bf16* hidden, int rows, int32_t anchor, const Head& head, bool skip_selector,
               int32_t* drafts, float* confidence, int32_t* raw_top1 = nullptr,
               int head_vocab = 0, const int32_t* vocab_map = nullptr);
  // Batched propose for S sequences from forward_batch output [S * block_rows, H] (uses rows 1..block_rows-1 of each block).
  void propose_batch(const bf16* hidden_blocks, int S, int block_rows, const int32_t* anchors, const Head& head,
                     int head_vocab, const int32_t* vocab_map, int32_t* drafts, float* confidence);
  // CUDA-graph-captured single-sequence draft (forward + propose + D2H in one graph launch).
  // When sample && sample->temperature > 0, draws sampled proposals and writes top-16 (q_ids, q_probs) [rps * 16].
  void draft_single_graphed(const QwenDFlash2State& state, const bf16* emb_host_pinned, int rows, int32_t anchor,
                            const Head& head, int head_vocab, const int32_t* vocab_map, int32_t* drafts, float* confidence,
                            const Df2SampleSpec* sample = nullptr, int32_t* q_ids_out = nullptr, float* q_probs_out = nullptr);
  // CUDA-graph-captured batched draft for S sequences (S * block_rows <= 64).
  void draft_batch_graphed(const QwenDFlash2State* const* states, int S, const bf16* emb_host_pinned, int block_rows,
                           const int32_t* anchors, const Head& head, int head_vocab, const int32_t* vocab_map,
                           int32_t* drafts, float* confidence);
  // DMTP (MTP + DFlash2 dual-anchor) single-sequence graphed draft:
  // emb_host_pinned holds [8, H] = [A, T1, MASK*6]; mtp_hidden_dev holds [H] (MTP xfin_ before lm_head).
  // Proposes cfg_.tail_slots (6) tail tokens [T2..T7] anchored at t1_tok.
  void draft_dmtp_graphed(const QwenDFlash2State& state, const bf16* emb_host_pinned, const bf16* mtp_hidden_dev,
                          int32_t t1_tok, const Head& head, int head_vocab, const int32_t* vocab_map,
                          int32_t* tail_drafts, float* tail_confidence,
                          const Df2SampleSpec* sample = nullptr, int32_t* q_ids_out = nullptr, float* q_probs_out = nullptr);
  // DMTP batched graphed draft for S sequences (S * 8 <= 64):
  // emb_host_pinned holds [S * 8, H]; mtp_hidden_dev holds [S, H]; t1_toks holds S MTP T1 token ids.
  // Writes S * cfg_.tail_slots (S * 6) tail tokens and confidences.
  void draft_dmtp_batch_graphed(const QwenDFlash2State* const* states, int S, const bf16* emb_host_pinned,
                                const bf16* mtp_hidden_dev, const int32_t* t1_toks, const Head& head,
                                int head_vocab, const int32_t* vocab_map, int32_t* tail_drafts, float* tail_confidence);
  // Helper for DMTP T>0 sampled T1 proposal from MTP xfin_ [H] via top-16 sparse sampling.
  void sample_t1_from_hidden(const bf16* mtp_hidden_dev, const Head& head, int head_vocab, const int32_t* vocab_map,
                             const Df2SampleSpec& sample, int32_t* t1_out, float* conf_out,
                             int32_t* q_ids_out, float* q_probs_out);

 private:
  struct DMat {
    DevBuf bf, q8, s8;
    int out = 0, in = 0;
  };
  struct Conv { DevBuf base; DMat projection; };
  struct HcBlock {
    DevBuf norm;
    DMat down, up, inject;
    bool has_combine = false;
  };
  struct Layer {
    DevBuf input_norm, post_norm, q_norm, k_norm;
    HcBlock attn_hc, mlp_hc;
    DMat qkv, kv, o, output_gate, gate_up, down;
    Conv attention_conv, mlp_conv;
  };
  static constexpr int kMaxBatchRows = 64;
  void linear(const DMat& w, const bf16* x, bf16* y, int rows);
  void hc_mix_run(const HcBlock& hc, const bf16* h, int rows, bf16* mixed_out);
  void hc_combine_run(const HcBlock& hc, bf16* h, const bf16* y, int rows);
  void apply_t1_conditioner(const bf16* mtp_hidden_dev, int S, int block_rows);
  void prepare(const Conv& conv, const bf16* x, int rows, int block_rows);
  void ensure_logits(int rows, int vocab);
  void ensure_partial(int max_keys, int max_rows);
  void forward_indirect_body(int rows, int parts_swa, int parts_full);
  void forward_batch_indirect_body(int S, int block_rows, int parts_swa, int parts_full);
  QwenDFlash2Config cfg_;
  DFlash2CaptureMode cap_mode_ = DFlash2CaptureMode::HcMix;
  bool use_int8_ = true;
  bool use_graph_ = true;
  cudaStream_t stream_;
  Blas blas_;
  size_t weight_bytes_ = 0;
  int context_rows_ = 0;
  std::array<Layer, QwenDFlash2Config::layers> layers_;
  HcBlock hc_mixer_;
  DevBuf t1_norm_;
  DMat t1_down_, t1_proj_;
  DMat fc_, selector_projection_;
  DevBuf hidden_norm_, norm_, predecessor_, successor_;
  DevBuf context_, context_norm_, context_kv_;
  DevBuf emb_d_, hidden_, hc_h_, hc_hn_, hc_dl_, hc_s_, hc_u_, hc_inj_, t1_n_, t1_r_, t1_d_;
  DevBuf normed_, convolved_, dynamic_, branch_, finished_, qkv_buf_, q_, k_, v_, attention_, gate_buf_, gu_buf_, activation_, packed_;
  DevBuf partial_, projected_, logits_, candidates_, topk_val_, topk_idx_, ids_, confidence_, raw_, anchors_d_, params_d_, bparams_d_;
  DevBuf q_ids_d_, q_probs_d_, t1_hid_d_;
  Df2StepParams* params_pin_ = nullptr;
  Df2BatchParams* bparams_pin_ = nullptr;
  int32_t* ids_pin_ = nullptr;
  float* conf_pin_ = nullptr;
  int32_t* q_ids_pin_ = nullptr;
  float* q_probs_pin_ = nullptr;
  std::unordered_map<uint64_t, cudaGraphExec_t> draft_graphs_;
  std::unordered_map<uint64_t, int> draft_graph_seen_;
  std::unordered_map<uint64_t, cudaGraphExec_t> batch_graphs_;
  std::unordered_map<uint64_t, int> batch_graph_seen_;
  std::vector<std::unique_ptr<Capture>> captures_;
};

namespace df2 {
void copy_mixed(const bf16* x, bf16* output, int rows, int slot, cudaStream_t stream);
void contract_mean(const bf16* streams, bf16* output, int rows, int slot, cudaStream_t stream);
void copy_stream0(const bf16* streams, bf16* output, int rows, int slot, cudaStream_t stream);
void norm(const bf16* x, const bf16* weight, bf16* y, int rows, int width, float eps, cudaStream_t stream, bool gemma = false);
void rope(bf16* x, int rows, int heads, int64_t start, float theta, cudaStream_t stream);
void qkv_split_norm_rope(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                         int rows, int64_t start, const Df2StepParams* params, float eps, float theta, cudaStream_t stream,
                         int head_dim = 128, int rope_dim = 128, bool gemma = false);
void qkv_split_norm_rope_batch(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                               int S, int block_rows, const Df2BatchParams* params, float eps, float theta, cudaStream_t stream,
                               int head_dim = 128, int rope_dim = 128, bool gemma = false);
void convolve(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int rows, int block_rows, int phase, cudaStream_t stream);
void silu_mul(const bf16* gate, const bf16* up, bf16* out, int count, cudaStream_t stream);
void silu_mul_gu(const bf16* gu, bf16* out, int rows, int inter, cudaStream_t stream);
void mul_sigmoid_gate(bf16* x, const bf16* gate, int count, cudaStream_t stream);
void clamp_bf16(bf16* x, int count, float limit, cudaStream_t stream);
void add_t1_residual(bf16* emb_blocks, const bf16* delta, int S, int block_rows, int H, cudaStream_t stream);
void scale_embedding(const bf16* in, bf16* out, int count, float scale, cudaStream_t stream);
void cache_write(const bf16* in, bf16* cache, int rows, int64_t start, int capacity, cudaStream_t stream);
void kv_norm_rope_cache(const bf16* kv, const bf16* k_norm, bf16* cache_k, bf16* cache_v,
                        int rows, int64_t start, int capacity, float eps, float theta, cudaStream_t stream,
                        int head_dim = 128, int rope_dim = 128, bool gemma = false);
size_t attention_bytes(int keys, int max_rows = 64, int head_dim = 128);
void attention(const bf16* q, const bf16* block_k, const bf16* block_v, const bf16* cache_k, const bf16* cache_v,
               int rows, int64_t start, int capacity, int window, bool is_causal, float* partial, bf16* out, cudaStream_t stream,
               int head_dim = 128);
void attention_indirect(const bf16* q, const bf16* block_k, const bf16* block_v, const Df2StepParams* params, int layer,
                        int rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t stream,
                        int head_dim = 128);
void attention_batch_indirect(const bf16* q, const bf16* block_k, const bf16* block_v, const Df2BatchParams* params, int layer,
                              int S, int block_rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t stream,
                              int head_dim = 128);
void logits_transform(float* logits, int count, float multiplier, float softcap, cudaStream_t stream);
int topk16_parts(int vocab);
void topk16(const float* logits, int rows, int vocab, float* part_val, int32_t* part_idx, int32_t* out_idx, cudaStream_t stream);
void select_batch(const bf16* hidden, const bf16* predecessor, const bf16* successor, const float* logits,
                  const int32_t* candidates, const int32_t* vocab_map, int seqs, int rows_per_seq, int vocab_stride,
                  const int32_t* anchors, int32_t* ids, float* confidence, cudaStream_t stream,
                  const Df2StepParams* sample_params = nullptr, int32_t* q_ids_out = nullptr, float* q_probs_out = nullptr);
void sample_t1_sparse(const float* logits, const int32_t* candidates, const int32_t* vocab_map, int vocab_stride,
                      const Df2StepParams* sample_params, int32_t* id_out, float* conf_out,
                      int32_t* q_ids_out, float* q_probs_out, cudaStream_t stream, int u_idx = 0);
void sample_t1_sparse_batch(const float* logits, const int32_t* candidates, const int32_t* vocab_map, int rows, int vocab_stride,
                            const Df2StepParams* sample_params, int32_t* ids_out, float* conf_out,
                            int32_t* q_ids_out, float* q_probs_out, cudaStream_t stream, int u_idx = 0);
void sample_sparse_1cta(const float* logits, int rows, int vocab, const int32_t* vocab_map,
                        const Df2StepParams* sample_params, int32_t* ids_out, float* conf_out,
                        int32_t* q_ids_out, float* q_probs_out, cudaStream_t stream, int u_idx = 0);
void raw_confidence(const float* logits, const int32_t* ids, int rows, int vocab, float* confidence, cudaStream_t stream);
}  // namespace df2
}  // namespace hive::qwen
