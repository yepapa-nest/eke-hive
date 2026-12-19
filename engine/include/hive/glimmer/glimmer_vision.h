// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// ViT-G/14 50-layer perception vision encoder for Muse Glimmer 1.5 (MXFP8 + W4A16_NVFP4 + SM120 BF16 TC FlashAttention).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/glimmer/glimmer_config.h"
#include "hive/safetensors.h"

namespace hive::glimmer {

class GlimmerVision {
 public:
  GlimmerVision(const GlimmerConfig& cfg, Checkpoint& ckpt, Blas& blas, cudaStream_t st,
                std::function<bool()>* reclaim = nullptr);
  ~GlimmerVision();

  // Encode one image of grid (t=1, gh, gw) patches (patches_dev: bf16 [gh * gw, 1176])
  // into dst: bf16 [(gh/2) * (gw/2), hidden=6656] already normalized by perception_emb_norm.
  void encode(const bf16* patches_dev, int gh, int gw, bf16* dst);

  size_t weight_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace hive::glimmer
