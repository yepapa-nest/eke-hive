// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// CUDA kernels for the Gemma 4 NVFP4 decision engine:
//   - Vectorized NVFP4 (W4A4) activation quantization & cuBLASLt VEC16_UE4M3 scale swizzle
//     (standalone, fused RMSNorm, fused GELU-tanh * up, fused residual+post-norm+scalar+next-RMSNorm)
//   - Fused Q/K/V Gemma 4 head-norm + RoPE, embed, RMSNorm, residual+post-norm, row gather, softcap
//   - Contiguous BF16 Tensor-Core FlashAttention v2 (cp.async 16B + ldmatrix.x4/.trans, register P for D<=256,
//     flat tile worklist, zero-copy k_gather indexing, sliding causal + image spans, global bidirectional, vision D=72)
//   - Gemma 4 27-layer Vision Tower ops
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "hive/common.h"

namespace hive::decision::k {

constexpr int kTileRows = 128;
constexpr int kTileCols = 4;
constexpr int kTileRuns = 32;
constexpr int kGroup = 16;

inline size_t nvfp4_swizzled_scale_bytes(int rows, int K) {
  const int cols = K / kGroup;
  const size_t pr = (size_t)((rows + kTileRows - 1) / kTileRows) * kTileRows;
  const size_t pc = (size_t)((cols + kTileCols - 1) / kTileCols) * kTileCols;
  return pr * pc;
}

inline int nvfp4_padded_rows(int rows) {
  return ((rows + 15) / 16) * 16;
}

void nvfp4_swizzle_scales(const uint8_t* src, int rows, int K, uint8_t* dst, cudaStream_t st);

void nvfp4_quantize(const bf16* x, int rows, int K, float global_scale, uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st);

void nvfp4_rmsnorm_quantize(const bf16* x, const bf16* w, int rows, int K, float eps, float global_scale,
                            uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st);

void nvfp4_gelu_mul_quantize(const bf16* gate, const bf16* up, int rows, int K, float global_scale,
                             uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st);

// Fused: h = bf16((h + bf16(rmsnorm(y)*post_w)) * scalar) AND quantize(bf16(rmsnorm(h)*next_w), next_global_scale) -> NVFP4.
// Eliminates one full HBM round-trip of h per attention/MLP boundary (118 round-trips per forward).
void add_postnorm_rmsnorm_nvfp4(bf16* h, const bf16* y, const bf16* post_w, const bf16* scalar,
                                const bf16* next_w, int rows, int H, float eps, float next_global_scale,
                                uint8_t* packed, uint8_t* swizzled_scales, cudaStream_t st);

void nvfp4_dequant_bf16(const uint8_t* packed, const uint8_t* scales, float global_scale, int N, int K, bf16* out, cudaStream_t st);

void embed(const bf16* E, const int32_t* ids, int rows, int H, float scale, bf16* out, cudaStream_t st);
void rmsnorm(const bf16* x, const bf16* w, int rows, int H, float eps, bf16* out, cudaStream_t st);
void add_postnorm(bf16* h, const bf16* y, const bf16* w, int rows, int H, float eps, const bf16* scalar, cudaStream_t st);
void gelu_mul(const bf16* gate, const bf16* up, int rows, int I, bf16* out, cudaStream_t st);
void head_norm_rope(const bf16* x, int rows, int heads, int D, const bf16* w, float eps, const float* inv_freq,
                    const int32_t* pos, bf16* out, cudaStream_t st);
// Fused Q/K/V per-head norm + RoPE in one launch (supports k_eq_v when v_in == nullptr: reads k_in once for both K and V).
void head_norm_rope_qkv(bf16* q, bf16* k, const bf16* v_in, bf16* v_out,
                        int rows, int H, int Hkv, int D,
                        const bf16* q_w, const bf16* k_w, float eps,
                        const float* inv_freq, const int32_t* pos, cudaStream_t st);
void gather_rows(const bf16* src, const int32_t* indices, int n_idx, int row_elems, bf16* dst, cudaStream_t st);
void bf16_to_f32(const bf16* src, size_t n, float* dst, cudaStream_t st);
void softcap_f32(float* logits, size_t n, float cap, cudaStream_t st);

struct VSeq {
  int q_start;
  int q_len;
  int k_start;
  int k_len;
  int causal;
  int window;
};

struct FaTile {
  int seq_i;
  int mtile;
};

// Block row tile M used by flash_attn_bf16 for each head_dim (needed when building flat FaTile worklists).
inline int flash_attn_tile_m(int D) {
  if (D == 256) return 64;
  if (D == 512) return 48;
  return 64;  // D == 72 (vision)
}

// Contiguous BF16 Tensor-Core FlashAttention v2 (Gemma 4 scale = 1.0):
//   - tiles_dev / n_tiles: flat worklist of active (seq_i, mtile) pairs (zero wasted empty blocks across uneven branches)
//   - k_gather_dev: optional row gather table [sum k_len] so branched K/V are read directly without copying K/V buffers
//   - qlim_dev: optional per-query max visible local key index (for bidirectional image spans in sliding layers)
void flash_attn_bf16(const bf16* Q, const bf16* K, const bf16* V, bf16* O,
                     const VSeq* seqs_dev, const FaTile* tiles_dev, int n_tiles,
                     int H, int Hkv, int D,
                     const int32_t* k_gather_dev, const int32_t* qlim_dev, cudaStream_t st);

void vision_scale_pixels(const float* pv_f32, int num_patches, int patch_dim, bf16* pv_bf16, cudaStream_t st);
void vision_add_pos_emb(bf16* h, const bf16* pos_table, int pos_size, const int32_t* pos_xy, int num_patches, int H, cudaStream_t st);
void vision_head_norm_rope_2d(const bf16* q_in, const bf16* k_in, const bf16* v_in,
                              const bf16* q_w, const bf16* k_w, const int32_t* pos_xy,
                              int num_patches, int heads, int D, float eps, float theta,
                              bf16* q_out, bf16* k_out, bf16* v_out, cudaStream_t st);
void vision_flash_attn_bf16(const bf16* Q, const bf16* K, const bf16* V, bf16* O,
                            const VSeq* seq_dev, const FaTile* tiles_dev, int n_tiles,
                            int heads, int D, cudaStream_t st);
void vision_pool_standardize_norm(const bf16* h, const int32_t* pos_xy, int num_patches, int grid_w, int pool_k,
                                  int soft_tokens, int H, const bf16* std_bias, const bf16* std_scale, float eps,
                                  bf16* out, cudaStream_t st);

}  // namespace hive::decision::k
