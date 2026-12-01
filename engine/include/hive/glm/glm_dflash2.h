// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/grow_buf.h"

namespace hive::glm {

// Empty and unset select the original NextN path. A nonempty path must load successfully.
const char* dflash2_dir();
int dflash2_max_drafts();
std::string dflash2_cache_identity();

struct DFlash2Config {
  static constexpr int hidden = 4096, layers = 5, kv_dim = 1024, block = 8;
  int vocab = 154880, mask = 154856, window = 2048;
  float eps = 1e-5f, theta = 10000.f, embedding_scale = 1.f, output_multiplier = 1.f, softcap = 0.f;
  std::array<int, layers> target_layers{5, 14, 24, 33, 42};
  static DFlash2Config load(const std::string& dir);
};

// Absolute positions index a bounded ring. Eight spare rows preserve every possible verify rollback.
// Only target-feature K/V is stored; the masked block's K/V always stays in scratch.
struct DFlash2State {
  std::array<GrowBuf, DFlash2Config::layers> key, value;
  int capacity = 0;
  int64_t length = 0;
  void reserve(int64_t sequence_cap, const DFlash2Config& cfg);
  size_t bytes_at(int64_t positions) const;
  size_t grow_cost(int64_t positions) const;
  bool ensure(int64_t positions);
  size_t trim(int64_t positions);
  void truncate(int64_t committed);
};

class DFlash2 {
 public:
  using Head = std::function<void(const bf16*, int, float*)>;
  using MakeRoom = std::function<void(size_t)>;
  DFlash2(const std::string& dir, cudaStream_t stream, int max_chunk);
  const DFlash2Config& config() const { return cfg_; }
  size_t weight_bytes() const { return weight_bytes_; }
  int capture_slot(int layer) const;

  // A separate lease per nested forward preserves captured rows across prefill layer yields.
  struct Capture {
    DevBuf hidden;
    int first = 0, rows = 0;
  };
  struct CaptureLease {
    DFlash2* owner = nullptr;
    std::unique_ptr<Capture> data;
    CaptureLease() = default;
    CaptureLease(DFlash2* o, std::unique_ptr<Capture> d) : owner(o), data(std::move(d)) {}
    CaptureLease(const CaptureLease&) = delete;
    CaptureLease& operator=(const CaptureLease&) = delete;
    CaptureLease(CaptureLease&&) = default;
    ~CaptureLease();
    explicit operator bool() const { return data != nullptr; }
  };
  CaptureLease capture(int rows, const MakeRoom& room);
  void capture_layer(Capture& c, int layer, const bf16* streams, int rows, int row_offset = 0);
  void capture_cpu(Capture& c, int layer, const float* streams, int rows);
  void append(DFlash2State& state, int64_t start, const bf16* features, int rows);
  // Embeddings are raw shared target embeddings [anchor, mask, ...]. Returns all normalized block rows.
  const bf16* forward(const DFlash2State& state, const bf16* embeddings, int rows);
  void propose(const bf16* hidden, int rows, int32_t anchor, const Head& head, bool skip_selector,
               int32_t* drafts, float* confidence, int32_t* raw_top1 = nullptr);

 private:
  struct Conv { DevBuf base, projection; };
  struct Layer {
    DevBuf input_norm, post_norm, q, k, v, o, q_norm, k_norm, gate, up, down;
    Conv attention_conv, mlp_conv;
  };
  void linear(const DevBuf& w, const bf16* x, bf16* y, int rows, int out, int in);
  void prepare(const Conv& conv, const bf16* x, int rows);
  DFlash2Config cfg_;
  cudaStream_t stream_;
  Blas blas_;
  size_t weight_bytes_ = 0;
  int context_rows_ = 0;
  std::array<Layer, DFlash2Config::layers> layers_;
  DevBuf fc_, hidden_norm_, norm_, selector_projection_, predecessor_, successor_;
  DevBuf context_, context_norm_, context_k_, context_v_;
  DevBuf hidden_, normed_, convolved_, dynamic_, branch_, finished_, q_, k_, v_, attention_, gate_, up_, activation_;
  DevBuf partial_, projected_, logits_, candidates_, ids_, confidence_, raw_;
  std::vector<std::unique_ptr<Capture>> captures_;
  std::vector<bf16> cpu_capture_;
};

namespace df2 {
void contract(const bf16* streams, bf16* output, int rows, int slot, cudaStream_t stream);
void norm(const bf16* x, const bf16* weight, bf16* y, int rows, int width, float eps, cudaStream_t stream);
void rope(bf16* x, int rows, int heads, int64_t start, float theta, cudaStream_t stream);
void convolve(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int rows, int phase, cudaStream_t stream);
void silu_mul(const bf16* gate, const bf16* up, bf16* out, int count, cudaStream_t stream);
void scale_embedding(const bf16* in, bf16* out, int count, float scale, cudaStream_t stream);
void cache_write(const bf16* in, bf16* cache, int rows, int64_t start, int capacity, cudaStream_t stream);
size_t attention_bytes(int keys);
void attention(const bf16* q, const bf16* block_k, const bf16* block_v, const bf16* cache_k, const bf16* cache_v,
               int rows, int64_t start, int capacity, int window, float* partial, bf16* out, cudaStream_t stream);
void logits_transform(float* logits, int count, float multiplier, float softcap, cudaStream_t stream);
void select(const bf16* hidden, const bf16* predecessor, const bf16* successor, const float* logits,
            const int32_t* candidates, int rows, int vocab, int32_t anchor, int32_t* ids, float* confidence, cudaStream_t stream);
void raw_confidence(const float* logits, const int32_t* ids, int rows, int vocab, float* confidence, cudaStream_t stream);
}  // namespace df2
}  // namespace hive::glm
