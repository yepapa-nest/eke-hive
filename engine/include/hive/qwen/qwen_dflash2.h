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
int dflash2_max_drafts();
std::string dflash2_cache_identity();

enum class DFlash2CaptureMode { HcMix = 0, HcMean = 1, HcMixSame = 2, HcMlpMix = 3, HcMixer = 4, HcStream0 = 5 };
DFlash2CaptureMode dflash2_capture_mode();
const char* dflash2_capture_mode_name(DFlash2CaptureMode m);

struct QwenDFlash2Config {
  static constexpr int hidden = 2048, layers = 5, heads = 16, kv_heads = 2, head_dim = 128;
  static constexpr int kv_dim = kv_heads * head_dim;  // 256
  static constexpr int inter = 6144, block = 8, conv_proj = 512, rank = 256, top_k = 16;
  int vocab = 248320, mask = 248077, window = 2048;
  bool is_causal = true;
  float eps = 1e-6f, theta = 10000000.f, embedding_scale = 1.f, output_multiplier = 1.f, softcap = 0.f;
  std::array<int, layers> target_layers{19, 23, 27, 31, 35};
  static QwenDFlash2Config load(const std::string& dir);
};

// Bounded ring of projected target-feature K/V per draft layer.
// Eight spare rows preserve every possible verify rollback (up to 7 drafts + 1 anchor).
struct QwenDFlash2State {
  std::array<GrowBuf, QwenDFlash2Config::layers> key, value;
  int capacity = 0;
  int64_t length = 0;
  void reserve(int64_t sequence_cap, const QwenDFlash2Config& cfg);
  size_t bytes_at(int64_t positions) const;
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
  float inv_temp = 0.f;     // 0 = greedy argmax; >0 = 1/temperature
  float top_p = 1.f;
  int top_k = 0;
  float min_p = 0.f;
  float u[7] = {};
  const bf16* ck[QwenDFlash2Config::layers] = {};
  const bf16* cv[QwenDFlash2Config::layers] = {};
};

struct Df2BatchParams {
  int64_t length[16] = {};
  int32_t anchor[16] = {};
  int capacity[16] = {};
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

 private:
  struct DMat {
    DevBuf bf, q8, s8;
    int out = 0, in = 0;
  };
  struct Conv { DevBuf base; DMat projection; };
  struct Layer {
    DevBuf input_norm, post_norm, q_norm, k_norm;
    DMat qkv, kv, o, gate_up, down;
    Conv attention_conv, mlp_conv;
  };
  static constexpr int kMaxBatchRows = 64;
  void linear(const DMat& w, const bf16* x, bf16* y, int rows);
  void prepare(const Conv& conv, const bf16* x, int rows, int block_rows);
  void ensure_logits(int rows, int vocab);
  void forward_indirect_body(int rows, int parts_bucket);
  void forward_batch_indirect_body(int S, int block_rows, int parts_bucket);
  QwenDFlash2Config cfg_;
  DFlash2CaptureMode cap_mode_ = DFlash2CaptureMode::HcMix;
  bool use_int8_ = true;
  bool use_graph_ = true;
  cudaStream_t stream_;
  Blas blas_;
  size_t weight_bytes_ = 0;
  int context_rows_ = 0;
  std::array<Layer, QwenDFlash2Config::layers> layers_;
  DMat fc_, selector_projection_;
  DevBuf hidden_norm_, norm_, predecessor_, successor_;
  DevBuf context_, context_norm_, context_kv_;
  DevBuf emb_d_, hidden_, normed_, convolved_, dynamic_, branch_, finished_, qkv_buf_, q_, k_, v_, attention_, gu_buf_, activation_, packed_;
  DevBuf partial_, projected_, logits_, candidates_, topk_val_, topk_idx_, ids_, confidence_, raw_, anchors_d_, params_d_, bparams_d_;
  DevBuf q_ids_d_, q_probs_d_;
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
void norm(const bf16* x, const bf16* weight, bf16* y, int rows, int width, float eps, cudaStream_t stream);
void rope(bf16* x, int rows, int heads, int64_t start, float theta, cudaStream_t stream);
void qkv_split_norm_rope(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                         int rows, int64_t start, const Df2StepParams* params, float eps, float theta, cudaStream_t stream);
void qkv_split_norm_rope_batch(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                               int S, int block_rows, const Df2BatchParams* params, float eps, float theta, cudaStream_t stream);
void convolve(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int rows, int block_rows, int phase, cudaStream_t stream);
void silu_mul(const bf16* gate, const bf16* up, bf16* out, int count, cudaStream_t stream);
void silu_mul_gu(const bf16* gu, bf16* out, int rows, int inter, cudaStream_t stream);
void scale_embedding(const bf16* in, bf16* out, int count, float scale, cudaStream_t stream);
void cache_write(const bf16* in, bf16* cache, int rows, int64_t start, int capacity, cudaStream_t stream);
void kv_norm_rope_cache(const bf16* kv, const bf16* k_norm, bf16* cache_k, bf16* cache_v,
                        int rows, int64_t start, int capacity, float eps, float theta, cudaStream_t stream);
size_t attention_bytes(int keys, int max_rows = 64);
void attention(const bf16* q, const bf16* block_k, const bf16* block_v, const bf16* cache_k, const bf16* cache_v,
               int rows, int64_t start, int capacity, int window, bool is_causal, float* partial, bf16* out, cudaStream_t stream);
void attention_indirect(const bf16* q, const bf16* block_k, const bf16* block_v, const Df2StepParams* params, int layer,
                        int rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t stream);
void attention_batch_indirect(const bf16* q, const bf16* block_k, const bf16* block_v, const Df2BatchParams* params, int layer,
                              int S, int block_rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t stream);
void logits_transform(float* logits, int count, float multiplier, float softcap, cudaStream_t stream);
int topk16_parts(int vocab);
void topk16(const float* logits, int rows, int vocab, float* part_val, int32_t* part_idx, int32_t* out_idx, cudaStream_t stream);
void select_batch(const bf16* hidden, const bf16* predecessor, const bf16* successor, const float* logits,
                  const int32_t* candidates, const int32_t* vocab_map, int seqs, int rows_per_seq, int vocab_stride,
                  const int32_t* anchors, int32_t* ids, float* confidence, cudaStream_t stream,
                  const Df2StepParams* sample_params = nullptr, int32_t* q_ids_out = nullptr, float* q_probs_out = nullptr);
void raw_confidence(const float* logits, const int32_t* ids, int rows, int vocab, float* confidence, cudaStream_t stream);
}  // namespace df2
}  // namespace hive::qwen
