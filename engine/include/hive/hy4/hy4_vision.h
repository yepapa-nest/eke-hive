// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash Vision Encoder (`vit.*`): 27-layer SigLIP2-So400m (BF16, hidden=1152, heads=16, head_dim=72, inter=4304, GELU, LayerNorm 1e-5)
//   + bilinear position-embedding interpolation (`scale_factor=((h+0.1)/128, (w+0.1)/128)`, `align_corners=False`)
//   + full 2D RoPE (`theta=10000`, `is_neox_style=True`, `partial_rotary_factor=0.5`: first 36 dims row, last 36 dims col)
//   + `vit.perceive` (`RMSNorm(1152)` -> `Conv2d(1152->4608, k=2, s=2)` -> `GELU` -> `Conv2d(4608->3072, k=1)` -> append `image_newline [3072]` per merged row).
// Lazy-loaded on the first image request and released on sleep.
#pragma once
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/hy4/hy4_model.h"

namespace hive::hy4 {

struct Hy4VitBlockWeights {
  DevBuf ln1_w, ln1_b;        // BF16 [1152]
  DevBuf ln2_w, ln2_b;        // BF16 [1152]
  DevBuf q_w, q_b;            // BF16 [1152, 1152], [1152]
  DevBuf k_w, k_b;            // BF16 [1152, 1152], [1152]
  DevBuf v_w, v_b;            // BF16 [1152, 1152], [1152]
  DevBuf o_w, o_b;            // BF16 [1152, 1152], [1152]
  DevBuf fc1_w, fc1_b;        // BF16 [4304, 1152], [4304]
  DevBuf fc2_w, fc2_b;        // BF16 [1152, 4304], [1152]
};

class Hy4Vision {
 public:
  static constexpr int kPatchDim = 3 * 16 * 16;  // 768 BF16 values = 1536 bytes per patch

  explicit Hy4Vision(Hy4Model& model);
  ~Hy4Vision() = default;

  // Encode one image of `gh * gw` patches (`patches_dev`: BF16 [gh * gw, 768], row-major patches)
  // into `out_dev`: BF16 [(gh / 2) * (gw / 2 + 1), 3072].
  void encode(const bf16* patches_dev, int gh, int gw, bf16* out_dev, Blas& blas, cudaStream_t st);

  static int out_tokens(int gh, int gw) { return (gh / 2) * (gw / 2 + 1); }

 private:
  void ensure_scratch(int n_patches);

  int H_ = 1152, heads_ = 16, hd_ = 72, inter_ = 4304, out_H_ = 3072, pos_edge_ = 128;
  float eps_ = 1e-5f, rope_theta_ = 10000.0f;

  DevBuf patch_w_;        // BF16 [1152, 768] (reshaped from [1152, 3, 16, 16])
  DevBuf patch_b_;        // BF16 [1152]
  DevBuf pos_emb_;        // F32  [16384, 1152] (position_embedding.weight[1:] converted to F32)
  std::vector<Hy4VitBlockWeights> layers_;  // 27 layers

  // vit.perceive
  DevBuf perc_norm_;      // BF16 [1152]
  // proj.0: Conv2d(1152 -> 4608, k=2, s=2) -> reordered at load to [4608, 4 * 1152] for 2x2 patch GEMM!
  DevBuf perc_c0_w_;      // BF16 [4608, 4608]
  DevBuf perc_c0_b_;      // BF16 [4608]
  DevBuf perc_c2_w_;      // BF16 [3072, 4608]
  DevBuf perc_c2_b_;      // BF16 [3072]
  DevBuf img_newline_;    // BF16 [3072]

  // Scratch buffers (resized lazily to max image patch count)
  int scratch_cap_ = 0;
  DevBuf x_buf_, ln_buf_, q_buf_, k_buf_, v_buf_, attn_buf_, o_buf_, mlp_buf_;
  DevBuf merged_in_, merged_mid_, merged_out_;
};

}  // namespace hive::hy4
