// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Gemma 4 NVFP4 System One decision engine (hive_decision): prefill-only forward pass over block/branch layouts with
//   native Blackwell SM120 cuBLASLt NVFP4 (W4A4) projections, 27-layer Gemma4Vision tower, and float32 readout head.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "hive/decision/decision_capi.h"

namespace hive::decision {

struct DecisionConfig {
  // Text backbone (Gemma 4)
  int n_layers = 0;
  int hidden = 0;
  int inter = 0;
  int heads = 0;
  int vocab = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int g_kv_heads = 0;
  int g_head_dim = 0;
  bool k_eq_v = false;
  int window = 1024;
  float eps = 1e-6f;
  float softcap = 30.f;
  float embed_scale = 1.f;
  float theta_s = 1e4f;
  float theta_f = 1e6f;
  float partial_f = 0.25f;
  std::vector<bool> sliding;

  // Vision tower (gemma4_vision)
  bool has_vision = false;
  int v_layers = 0;
  int v_hidden = 0;
  int v_inter = 0;
  int v_heads = 0;
  int v_head_dim = 0;
  int v_patch_size = 16;
  int v_pool_k = 3;
  int v_pos_size = 10240;
  float v_eps = 1e-6f;
  float v_theta = 100.f;
  bool v_standardize = true;
  int image_token_id = 258880;

  // Decision head (decision_config.json)
  std::string template_id;
  std::string attention;  // "bidirectional" or "causal"
  bool bidirectional = true;
  int num_codes = 255;

  static DecisionConfig load(const std::string& model_dir);
};

struct EngineOptions {
  int max_tokens = 16384;
  size_t vram_limit_mb = 0;
  int device = 0;
};

struct EngineInfo {
  size_t weight_bytes = 0;
  size_t vision_weight_bytes = 0;
  size_t work_bytes = 0;
  size_t cublas_ws_bytes = 0;
  size_t process_bytes = 0;
  size_t limit_bytes = 0;
  int max_tokens = 0;
  int num_codes = 0;
  bool native_fp4 = false;
  bool has_vision = false;
  std::string attention;
};

class Engine {
 public:
  Engine(const std::string& model_dir, const EngineOptions& opt);
  ~Engine();

  const DecisionConfig& config() const;
  const EngineInfo& info() const;

  void forward(const int32_t* ids, const int32_t* positions, const int16_t* segments, int32_t n_tokens,
               const int32_t* markers, int32_t n_markers,
               const hive_decision_image* images, int32_t n_images,
               float* logits_out);

  struct Impl;
 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace hive::decision
