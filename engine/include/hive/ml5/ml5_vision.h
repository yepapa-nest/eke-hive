// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Pixtral 30-layer Vision Encoder for Mistral Large 5 (patch_size=14, spatial_merge=2,
// 2D RoPE theta=10000, SwiGLU FFN, pre_mm_projector_norm, PatchMerger unfold order, GELU-tanh adapter).
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/ml5/ml5_model.h"

namespace hive::ml5 {

struct Ml5VisLayerW {
  bf16* attn_norm = nullptr;
  bf16* wq = nullptr;
  bf16* wk = nullptr;
  bf16* wv = nullptr;
  bf16* wo = nullptr;
  bf16* ffn_norm = nullptr;
  bf16* w1 = nullptr;
  bf16* w2 = nullptr;
  bf16* w3 = nullptr;
};

class Ml5Vision {
 public:
  static constexpr int kPatchSize = 14;
  static constexpr int kPatchDim = 3 * kPatchSize * kPatchSize;  // 588 BF16 elements = 1176 B

  explicit Ml5Vision(Ml5Model& model);
  ~Ml5Vision();

  // Encode one image of grid (gh x gw) patches (gh, gw even; patches_dev is [gh*gw, 588] BF16).
  // Output: out_dev [(gh/2)*(gw/2), text_dim] BF16 (merged tokens in row-major order;
  // caller scatters them across [IMG] positions while keeping [IMG_BREAK]/[IMG_END] text embeddings).
  void encode(const bf16* patches_dev, int gh, int gw, bf16* out_dev, cudaStream_t st,
              const std::function<bool()>& kv_reclaim = {});

  int hidden_size() const { return H_; }
  int text_dim() const { return text_dim_; }

 private:
  void* alloc_dev(size_t bytes);
  bf16* upload_bf16(const std::string& name);

  Ml5Model& model_;
  int H_ = 2048;
  int I_ = 6144;
  int n_layers_ = 30;
  int n_heads_ = 16;
  int hd_ = 128;
  int merge_ = 2;
  int text_dim_ = 3072;
  float eps_ = 1e-5f;
  float rope_theta_ = 10000.0f;
  bool gelu_tanh_ = true;

  std::vector<DevBuf> slabs_;
  size_t slab_pos_ = 0;

  bf16* patch_conv_w_ = nullptr;       // [H, 588] (reshaped from [H, 3, 14, 14])
  bf16* ln_pre_w_ = nullptr;           // [H]
  std::vector<Ml5VisLayerW> layers_;
  bf16* pre_proj_norm_w_ = nullptr;    // [H] (optional)
  bf16* merge_w_ = nullptr;            // [H, H * 4]
  bf16* adapter_in_w_ = nullptr;       // [text_dim, H]
  bf16* adapter_out_w_ = nullptr;      // [text_dim, text_dim]

  DevBuf scratch_;
};

}  // namespace hive::ml5
