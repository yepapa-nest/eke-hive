// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash Vision Encoder (`vit.*`): 27-layer SigLIP2-So400m + bilinear position-embedding
// interpolation + optional 2D RoPE + 2x2 perceive patch merger with per-row image_newline.
#include "hive/hy4/hy4_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "hive/common.h"
#include "hive/hy4/hy4_kernels.h"
#include "nlohmann/json.hpp"

namespace hive::hy4 {

namespace {

inline int grid_1d(size_t n, int threads = 256, int max_blocks = 65535) {
  if (n == 0) return 0;
  return static_cast<int>(std::min<size_t>((n + threads - 1) / threads, static_cast<size_t>(max_blocks)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem_red) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  if (lane == 0) smem_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < nwarps) ? smem_red[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) smem_red[0] = s;
  }
  __syncthreads();
  const float out = smem_red[0];
  __syncthreads();
  return out;
}

// Add patch_b [H] and bilinear-interpolated pos_emb [pos_edge, pos_edge, H] (F32) to x [gh*gw, H] (BF16).
// Matches F.interpolate(..., scale_factor=((gh+0.1)/pos_edge, (gw+0.1)/pos_edge), mode='bilinear', align_corners=False).
__global__ void vit_add_patch_bias_and_pos_k(bf16* __restrict__ x, const bf16* __restrict__ patch_b,
                                             const float* __restrict__ pos_emb,
                                             int gh, int gw, int pos_edge, int H) {
  const int p = static_cast<int>(blockIdx.x);
  const int r = p / gw;
  const int c = p % gw;

  const double scale_h = static_cast<double>(pos_edge) / (static_cast<double>(gh) + 0.1);
  const double scale_w = static_cast<double>(pos_edge) / (static_cast<double>(gw) + 0.1);
  double sy = (static_cast<double>(r) + 0.5) * scale_h - 0.5;
  double sx = (static_cast<double>(c) + 0.5) * scale_w - 0.5;
  const double max_coord = static_cast<double>(pos_edge - 1);
  if (sy < 0.0) sy = 0.0;
  if (sy > max_coord) sy = max_coord;
  if (sx < 0.0) sx = 0.0;
  if (sx > max_coord) sx = max_coord;

  const int y0 = static_cast<int>(floor(sy));
  const int x0 = static_cast<int>(floor(sx));
  const int y1 = (y0 + 1 < pos_edge) ? (y0 + 1) : y0;
  const int x1 = (x0 + 1 < pos_edge) ? (x0 + 1) : x0;
  const float wy = static_cast<float>(sy - static_cast<double>(y0));
  const float wx = static_cast<float>(sx - static_cast<double>(x0));
  const float w00 = (1.0f - wy) * (1.0f - wx);
  const float w01 = (1.0f - wy) * wx;
  const float w10 = wy * (1.0f - wx);
  const float w11 = wy * wx;

  const float* p00 = pos_emb + (static_cast<size_t>(y0) * pos_edge + x0) * H;
  const float* p01 = pos_emb + (static_cast<size_t>(y0) * pos_edge + x1) * H;
  const float* p10 = pos_emb + (static_cast<size_t>(y1) * pos_edge + x0) * H;
  const float* p11 = pos_emb + (static_cast<size_t>(y1) * pos_edge + x1) * H;
  bf16* row = x + static_cast<size_t>(p) * H;

  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float patch_val = bf2f(f2bf(bf2f(row[d]) + bf2f(patch_b[d])));
    const float pos_val = bf2f(f2bf(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]));
    row[d] = f2bf(patch_val + pos_val);
  }
}

// Two-pass FP32 LayerNorm (numerically stable variance) for ViT hidden size H (1152).
__global__ void vit_layernorm_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                const bf16* __restrict__ b, bf16* __restrict__ y, int H, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x);
  const bf16* xr = x + row * H;
  bf16* yr = y + row * H;
  __shared__ float red[32];

  float sum = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) sum += bf2f(xr[d]);
  const float mean = block_sum(sum, red) / static_cast<float>(H);

  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float diff = bf2f(xr[d]) - mean;
    var_sum = fmaf(diff, diff, var_sum);
  }
  const float inv = rsqrtf(block_sum(var_sum, red) / static_cast<float>(H) + eps);

  for (int d = threadIdx.x; d < H; d += blockDim.x) {
    const float norm = (bf2f(xr[d]) - mean) * inv;
    yr[d] = f2bf(fmaf(norm, bf2f(w[d]), bf2f(b[d])));
  }
}

// Optional full 2D RoPE on Q and K (vLLM ApplyRotaryEmb is_neox_style=True, partial_rotary_factor=0.5):
//   half = hd / 2 (36), axis_freqs = half / 2 (18).
//   cos[0..17] from row, cos[18..35] from col; rotates (x[0..35], x[36..71]).
__global__ void vit_rope_2d_k(bf16* __restrict__ q, bf16* __restrict__ k,
                              int gw, int heads, int hd, float theta) {
  const int p = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int j = threadIdx.x;
  const int half = hd >> 1;
  if (j >= half) return;

  const int axis_freqs = half >> 1;
  const int r = p / gw;
  const int c = p % gw;
  const int pos = (j < axis_freqs) ? r : c;
  const int fi = (j < axis_freqs) ? j : (j - axis_freqs);

  const double inv_freq = 1.0 / pow(static_cast<double>(theta), (2.0 * static_cast<double>(fi)) / static_cast<double>(half));
  const double angle = static_cast<double>(pos) * inv_freq;
  double ds, dc;
  sincos(angle, &ds, &dc);
  const float cs = static_cast<float>(dc);
  const float sn = static_cast<float>(ds);

  const size_t off = (static_cast<size_t>(p) * heads + h) * hd;
  bf16* qr = q + off;
  const float q0 = bf2f(qr[j]);
  const float q1 = bf2f(qr[j + half]);
  qr[j]        = f2bf(q0 * cs - q1 * sn);
  qr[j + half] = f2bf(q1 * cs + q0 * sn);

  bf16* kr = k + off;
  const float k0 = bf2f(kr[j]);
  const float k1 = bf2f(kr[j + half]);
  kr[j]        = f2bf(k0 * cs - k1 * sn);
  kr[j + half] = f2bf(k1 * cs + k0 * sn);
}

// Tiled FlashAttention-style bidirectional self-attention for head_dim = 72 (general hd <= 96).
// 8 warps (256 threads) per block handle BQ = 8 queries for 1 head, tiling BK = 32 keys/values in shared memory.
constexpr int kVitBQ = 8;
constexpr int kVitBK = 32;
constexpr int kVitHD = 72;

__global__ void __launch_bounds__(256) vit_flash_attn_k(const bf16* __restrict__ q,
                                                        const bf16* __restrict__ k,
                                                        const bf16* __restrict__ v,
                                                        bf16* __restrict__ out,
                                                        int N, int H, float scale) {
  const int q_base = static_cast<int>(blockIdx.x) * kVitBQ;
  const int h = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_idx = q_base + warp;
  const int h_off = h * kVitHD;

  __shared__ float s_K[kVitBK][kVitHD];
  __shared__ float s_V[kVitBK][kVitHD];
  __shared__ float s_scores[kVitBQ][kVitBK];

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (q_idx < N) {
    const bf16* qr = q + static_cast<size_t>(q_idx) * H + h_off;
    q0 = bf2f(qr[lane]);
    q1 = bf2f(qr[lane + 32]);
    if (lane < kVitHD - 64) q2 = bf2f(qr[lane + 64]);
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
  float m_max = -INFINITY;
  float l_sum = 0.0f;

  for (int k0 = 0; k0 < N; k0 += kVitBK) {
    const int bk = (N - k0 < kVitBK) ? (N - k0) : kVitBK;
    const int tile_elems = bk * kVitHD;
    for (int idx = threadIdx.x; idx < tile_elems; idx += 256) {
      const int j = idx / kVitHD;
      const int d = idx % kVitHD;
      const size_t g_off = static_cast<size_t>(k0 + j) * H + h_off + d;
      s_K[j][d] = bf2f(k[g_off]);
      s_V[j][d] = bf2f(v[g_off]);
    }
    __syncthreads();

    if (q_idx < N) {
      // Compute 32 QK^T logits for this warp's query row.
      for (int j = 0; j < bk; ++j) {
        float dot = fmaf(q0, s_K[j][lane], q1 * s_K[j][lane + 32]);
        if (lane < kVitHD - 64) dot = fmaf(q2, s_K[j][lane + 64], dot);
        dot = warp_sum(dot);
        if (lane == 0) s_scores[warp][j] = dot * scale;
      }
      __syncwarp();

      // Parallel softmax over the bk keys in this tile (1 key per lane).
      const float my_sc = (lane < bk) ? s_scores[warp][lane] : -INFINITY;
      float tile_max = my_sc;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, o));

      const float m_new = fmaxf(m_max, tile_max);
      const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
      const float my_p = (lane < bk) ? expf(my_sc - m_new) : 0.0f;
      s_scores[warp][lane] = my_p;
      const float tile_sum = warp_sum(my_p);
      __syncwarp();

      l_sum = l_sum * alpha + tile_sum;
      a0 *= alpha;
      a1 *= alpha;
      a2 *= alpha;
      m_max = m_new;

      for (int j = 0; j < bk; ++j) {
        const float p = s_scores[warp][j];
        a0 = fmaf(p, s_V[j][lane], a0);
        a1 = fmaf(p, s_V[j][lane + 32], a1);
        if (lane < kVitHD - 64) a2 = fmaf(p, s_V[j][lane + 64], a2);
      }
    }
    __syncthreads();
  }

  if (q_idx < N) {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16* dst = out + static_cast<size_t>(q_idx) * H + h_off;
    dst[lane] = f2bf(a0 * inv_l);
    dst[lane + 32] = f2bf(a1 * inv_l);
    if (lane < kVitHD - 64) dst[lane + 64] = f2bf(a2 * inv_l);
  }
}

// Fused x += bf16(proj_out + bias)
__global__ void vit_add_bias_residual_k(bf16* __restrict__ x, const bf16* __restrict__ proj_out,
                                        const bf16* __restrict__ bias, size_t total, int H) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = bf2f(f2bf(bf2f(proj_out[i]) + bf2f(bias[i % static_cast<size_t>(H)])));
    x[i] = f2bf(bf2f(x[i]) + v);
  }
}

// Fused bias + exact (erf) GELU in-place
__global__ void vit_bias_gelu_inplace_k(bf16* __restrict__ x, const bf16* __restrict__ bias, size_t total, int N) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const float v = bf2f(f2bf(bf2f(x[i]) + bf2f(bias[i % static_cast<size_t>(N)])));
    x[i] = f2bf(0.5f * v * (1.0f + erff(v * kInvSqrt2)));
  }
}

// Gather 2x2 spatial patches from [gh, gw, H] into [mh * mw, 4 * H] in row-major (dr, dc) order.
__global__ void vit_gather_2x2_k(const bf16* __restrict__ src, bf16* __restrict__ dst,
                                 int gw, int mw, int H) {
  const int cell = static_cast<int>(blockIdx.x);
  const int mr = cell / mw;
  const int mc = cell % mw;
  bf16* out_row = dst + static_cast<size_t>(cell) * (4 * H);

#pragma unroll
  for (int dr = 0; dr < 2; ++dr) {
#pragma unroll
    for (int dc = 0; dc < 2; ++dc) {
      const bf16* in_row = src + (static_cast<size_t>(2 * mr + dr) * gw + (2 * mc + dc)) * H;
      bf16* dst_slot = out_row + static_cast<size_t>(dr * 2 + dc) * H;
      for (int d = threadIdx.x; d < H; d += blockDim.x) dst_slot[d] = in_row[d];
    }
  }
}

// Add proj.2 bias and interleave image_newline at column `mw` of each merged row -> [mh * (mw + 1), out_H].
__global__ void vit_interleave_newline_k(const bf16* __restrict__ merged_out,
                                         const bf16* __restrict__ c2_bias,
                                         const bf16* __restrict__ img_newline,
                                         bf16* __restrict__ out_dev,
                                         int mw, int out_H) {
  const int out_row = static_cast<int>(blockIdx.x);
  const int row_stride = mw + 1;
  const int mr = out_row / row_stride;
  const int col = out_row % row_stride;
  bf16* dst = out_dev + static_cast<size_t>(out_row) * out_H;

  if (col < mw) {
    const bf16* src = merged_out + (static_cast<size_t>(mr) * mw + col) * out_H;
    for (int d = threadIdx.x; d < out_H; d += blockDim.x) {
      dst[d] = f2bf(bf2f(src[d]) + bf2f(c2_bias[d]));
    }
  } else {
    for (int d = threadIdx.x; d < out_H; d += blockDim.x) {
      dst[d] = img_newline[d];
    }
  }
}

inline uint16_t f32_to_bf16_bits_host(float v) {
  const bf16 b = f2bf(v);
  uint16_t u = 0;
  std::memcpy(&u, &b, sizeof(u));
  return u;
}

inline float bf16_bits_to_f32_host(uint16_t u) {
  bf16 b;
  std::memcpy(&b, &u, sizeof(u));
  return bf2f(b);
}

bool config_enables_vit_2d_rope(const std::string& ckpt_dir) {
  std::ifstream ifs(ckpt_dir + "/config.json");
  if (!ifs.is_open()) return false;
  try {
    nlohmann::json j;
    ifs >> j;
    if (j.contains("vision_config") && j["vision_config"].is_object()) {
      const auto& vc = j["vision_config"];
      if (vc.contains("use_2d_rope") && vc["use_2d_rope"].is_boolean()) {
        return vc["use_2d_rope"].get<bool>();
      }
    }
  } catch (...) {
  }
  return false;
}

}  // namespace

Hy4Vision::Hy4Vision(Hy4Model& model) {
  const Hy4Config& c = model.cfg();
  H_ = c.vit_hidden;
  heads_ = c.vit_heads;
  hd_ = H_ / heads_;
  inter_ = c.vit_inter;
  out_H_ = c.hidden;
  pos_edge_ = c.vit_max_image_size / c.vit_patch;
  eps_ = c.vit_eps;
  // Published Hy4 Flash checkpoints omit `use_2d_rope` (defaults to false in both HF and vLLM).
  rope_theta_ = config_enables_vit_2d_rope(model.ckpt().dir()) ? c.vit_rope_theta : 0.0f;

  HIVE_CHECK(hd_ == kVitHD && c.vit_patch == 16 && c.vit_merge == 2,
             "Hy4Vision: unsupported ViT head_dim/patch/merge geometry");

  auto& ckpt = model.ckpt();
  const std::vector<std::string> open_before_v = ckpt.open_shards();
  std::set<std::string> open_before(open_before_v.begin(), open_before_v.end());

  // Patch embedding: [1152, 3, 16, 16] == flat [1152, 768] BF16
  patch_w_ = model.load_bf16_dev("vit.embeddings.patch_embedding.weight");
  patch_b_ = model.load_bf16_dev("vit.embeddings.patch_embedding.bias");

  // Position embedding: [pos_edge^2 + 1, H] -> drop CLS row 0 -> [pos_edge^2, H] FP32
  {
    const TensorInfo& pt = ckpt.get("vit.embeddings.position_embedding.weight");
    const size_t grid_rows = static_cast<size_t>(pos_edge_) * pos_edge_;
    HIVE_CHECK(static_cast<size_t>(pt.numel()) == (grid_rows + 1) * static_cast<size_t>(H_),
               "Hy4Vision: unexpected position_embedding.weight numel");
    const size_t keep_elems = grid_rows * static_cast<size_t>(H_);
    std::vector<float> pos_f32(keep_elems);
    if (pt.dtype == "F32") {
      std::memcpy(pos_f32.data(), pt.data + static_cast<size_t>(H_) * sizeof(float), keep_elems * sizeof(float));
    } else if (pt.dtype == "BF16") {
      const auto* src = reinterpret_cast<const uint16_t*>(pt.data) + H_;
      for (size_t i = 0; i < keep_elems; ++i) pos_f32[i] = bf16_bits_to_f32_host(src[i]);
    } else {
      HIVE_CHECK(false, "Hy4Vision: unsupported position_embedding dtype: " + pt.dtype);
    }
    pos_emb_.alloc(keep_elems * sizeof(float));
    CUDA_CHECK(cudaMemcpy(pos_emb_.p, pos_f32.data(), pos_emb_.n, cudaMemcpyHostToDevice));
  }

  // 27 transformer blocks
  layers_.resize(c.vit_layers);
  for (int i = 0; i < c.vit_layers; ++i) {
    const std::string p = "vit.layers." + std::to_string(i) + ".";
    Hy4VitBlockWeights& L = layers_[i];
    L.ln1_w = model.load_bf16_dev(p + "input_layernorm.weight");
    L.ln1_b = model.load_bf16_dev(p + "input_layernorm.bias");
    L.ln2_w = model.load_bf16_dev(p + "post_attention_layernorm.weight");
    L.ln2_b = model.load_bf16_dev(p + "post_attention_layernorm.bias");
    L.q_w = model.load_bf16_dev(p + "self_attn.q_proj.weight");
    L.q_b = model.load_bf16_dev(p + "self_attn.q_proj.bias");
    L.k_w = model.load_bf16_dev(p + "self_attn.k_proj.weight");
    L.k_b = model.load_bf16_dev(p + "self_attn.k_proj.bias");
    L.v_w = model.load_bf16_dev(p + "self_attn.v_proj.weight");
    L.v_b = model.load_bf16_dev(p + "self_attn.v_proj.bias");
    L.o_w = model.load_bf16_dev(p + "self_attn.o_proj.weight");
    L.o_b = model.load_bf16_dev(p + "self_attn.o_proj.bias");
    L.fc1_w = model.load_bf16_dev(p + "mlp.dense_h_to_4h.weight");
    L.fc1_b = model.load_bf16_dev(p + "mlp.dense_h_to_4h.bias");
    L.fc2_w = model.load_bf16_dev(p + "mlp.dense_4h_to_h.weight");
    L.fc2_b = model.load_bf16_dev(p + "mlp.dense_4h_to_h.bias");
  }

  // vit.perceive patch merger
  perc_norm_ = model.load_bf16_dev("vit.perceive.norm.weight");
  img_newline_ = model.load_bf16_dev("vit.perceive.image_newline");
  perc_c0_b_ = model.load_bf16_dev("vit.perceive.proj.0.bias");
  perc_c2_w_ = model.load_bf16_dev("vit.perceive.proj.2.weight");
  perc_c2_b_ = model.load_bf16_dev("vit.perceive.proj.2.bias");

  // Reorder Conv2d weight [O=4608, C=1152, kh=2, kw=2] -> [4608, 4 * 1152] with inner index (dr*2+dc)*C + c.
  {
    const TensorInfo& t = ckpt.get("vit.perceive.proj.0.weight");
    const int O = 4 * H_;
    const size_t total = static_cast<size_t>(O) * static_cast<size_t>(H_) * 4;
    HIVE_CHECK(static_cast<size_t>(t.numel()) == total, "Hy4Vision: unexpected perceive.proj.0.weight shape");
    std::vector<uint16_t> dst(total);
    if (t.dtype == "BF16") {
      const auto* src = reinterpret_cast<const uint16_t*>(t.data);
      for (int o = 0; o < O; ++o) {
        for (int ch = 0; ch < H_; ++ch) {
          for (int ij = 0; ij < 4; ++ij) {
            dst[static_cast<size_t>(o) * (4 * H_) + static_cast<size_t>(ij) * H_ + ch] =
                src[(static_cast<size_t>(o) * H_ + ch) * 4 + ij];
          }
        }
      }
    } else if (t.dtype == "F32") {
      const auto* src = reinterpret_cast<const float*>(t.data);
      for (int o = 0; o < O; ++o) {
        for (int ch = 0; ch < H_; ++ch) {
          for (int ij = 0; ij < 4; ++ij) {
            dst[static_cast<size_t>(o) * (4 * H_) + static_cast<size_t>(ij) * H_ + ch] =
                f32_to_bf16_bits_host(src[(static_cast<size_t>(o) * H_ + ch) * 4 + ij]);
          }
        }
      }
    } else {
      HIVE_CHECK(false, "Hy4Vision: unsupported perceive.proj.0.weight dtype: " + t.dtype);
    }
    perc_c0_w_.alloc(total * sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpy(perc_c0_w_.p, dst.data(), perc_c0_w_.n, cudaMemcpyHostToDevice));
  }

  // Release any checkpoint shards opened solely for vision weight loading.
  for (const std::string& shard : ckpt.open_shards()) {
    if (open_before.find(shard) == open_before.end()) {
      ckpt.close_open_shard(shard);
    }
  }
}

void Hy4Vision::ensure_scratch(int n_patches) {
  if (n_patches <= scratch_cap_) return;
  const size_t N = static_cast<size_t>(n_patches);
  const size_t NM = static_cast<size_t>((n_patches + 3) / 4);
  x_buf_.alloc(N * H_ * sizeof(bf16));
  ln_buf_.alloc(N * H_ * sizeof(bf16));
  q_buf_.alloc(N * H_ * sizeof(bf16));
  k_buf_.alloc(N * H_ * sizeof(bf16));
  v_buf_.alloc(N * H_ * sizeof(bf16));
  attn_buf_.alloc(N * H_ * sizeof(bf16));
  o_buf_.alloc(N * H_ * sizeof(bf16));
  mlp_buf_.alloc(N * inter_ * sizeof(bf16));
  merged_in_.alloc(NM * (4 * H_) * sizeof(bf16));
  merged_mid_.alloc(NM * (4 * H_) * sizeof(bf16));
  merged_out_.alloc(NM * out_H_ * sizeof(bf16));
  scratch_cap_ = n_patches;
}

void Hy4Vision::encode(const bf16* patches_dev, int gh, int gw, bf16* out_dev, Blas& blas, cudaStream_t st) {
  HIVE_CHECK(gh > 0 && gw > 0 && (gh % 2 == 0) && (gw % 2 == 0), "Hy4Vision::encode: gh and gw must be positive even");
  const int N = gh * gw;
  ensure_scratch(N);
  blas.set_stream(st);

  bf16* X = x_buf_.as<bf16>();
  bf16* LN = ln_buf_.as<bf16>();
  bf16* Q = q_buf_.as<bf16>();
  bf16* K = k_buf_.as<bf16>();
  bf16* V = v_buf_.as<bf16>();
  bf16* ATT = attn_buf_.as<bf16>();
  bf16* O = o_buf_.as<bf16>();
  bf16* MLP = mlp_buf_.as<bf16>();

  // 1. Patch linear projection + bias + bilinear interpolated position embeddings
  blas.gemm_bf16(patches_dev, patch_w_.as<bf16>(), X, N, H_, kPatchDim);
  vit_add_patch_bias_and_pos_k<<<N, 256, 0, st>>>(X, patch_b_.as<bf16>(), pos_emb_.as<float>(), gh, gw, pos_edge_, H_);
  CUDA_CHECK(cudaGetLastError());

  // 2. 27 ViT layers
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd_));
  const int attn_gx = (N + kVitBQ - 1) / kVitBQ;
  const size_t nh = static_cast<size_t>(N) * H_;
  const size_t ni = static_cast<size_t>(N) * inter_;

  for (const Hy4VitBlockWeights& L : layers_) {
    // Pre-attention LayerNorm
    vit_layernorm_k<<<N, 256, 0, st>>>(X, L.ln1_w.as<bf16>(), L.ln1_b.as<bf16>(), LN, H_, eps_);
    CUDA_CHECK(cudaGetLastError());

    // Q, K, V projections + biases
    blas.gemm_bf16(LN, L.q_w.as<bf16>(), Q, N, H_, H_);
    hy4_add_bias_inplace(Q, L.q_b.as<bf16>(), N, H_, st);
    blas.gemm_bf16(LN, L.k_w.as<bf16>(), K, N, H_, H_);
    hy4_add_bias_inplace(K, L.k_b.as<bf16>(), N, H_, st);
    blas.gemm_bf16(LN, L.v_w.as<bf16>(), V, N, H_, H_);
    hy4_add_bias_inplace(V, L.v_b.as<bf16>(), N, H_, st);

    // Optional 2D RoPE (enabled only when vision_config.use_2d_rope == true)
    if (rope_theta_ > 0.0f) {
      vit_rope_2d_k<<<dim3(N, heads_), 64, 0, st>>>(Q, K, gw, heads_, hd_, rope_theta_);
      CUDA_CHECK(cudaGetLastError());
    }

    // Bidirectional multi-head self-attention
    vit_flash_attn_k<<<dim3(attn_gx, heads_), 256, 0, st>>>(Q, K, V, ATT, N, H_, attn_scale);
    CUDA_CHECK(cudaGetLastError());

    // Output projection + bias + residual
    blas.gemm_bf16(ATT, L.o_w.as<bf16>(), O, N, H_, H_);
    vit_add_bias_residual_k<<<grid_1d(nh), 256, 0, st>>>(X, O, L.o_b.as<bf16>(), nh, H_);
    CUDA_CHECK(cudaGetLastError());

    // Post-attention LayerNorm + MLP (exact GELU) + residual
    vit_layernorm_k<<<N, 256, 0, st>>>(X, L.ln2_w.as<bf16>(), L.ln2_b.as<bf16>(), LN, H_, eps_);
    CUDA_CHECK(cudaGetLastError());
    blas.gemm_bf16(LN, L.fc1_w.as<bf16>(), MLP, N, inter_, H_);
    vit_bias_gelu_inplace_k<<<grid_1d(ni), 256, 0, st>>>(MLP, L.fc1_b.as<bf16>(), ni, inter_);
    CUDA_CHECK(cudaGetLastError());
    blas.gemm_bf16(MLP, L.fc2_w.as<bf16>(), O, N, H_, inter_);
    vit_add_bias_residual_k<<<grid_1d(nh), 256, 0, st>>>(X, O, L.fc2_b.as<bf16>(), nh, H_);
    CUDA_CHECK(cudaGetLastError());
  }

  // 3. vit.perceive: RMSNorm -> 2x2 spatial gather -> Conv2d(k=2,s=2) -> GELU -> Conv2d(k=1) -> append image_newline per row
  const int mh = gh / 2;
  const int mw = gw / 2;
  const int M_merged = mh * mw;
  const int C0 = 4 * H_;

  hy4_rmsnorm(X, perc_norm_.as<bf16>(), LN, N, H_, eps_, st);
  vit_gather_2x2_k<<<M_merged, 256, 0, st>>>(LN, merged_in_.as<bf16>(), gw, mw, H_);
  CUDA_CHECK(cudaGetLastError());

  blas.gemm_bf16(merged_in_.as<bf16>(), perc_c0_w_.as<bf16>(), merged_mid_.as<bf16>(), M_merged, C0, C0);
  const size_t mid_n = static_cast<size_t>(M_merged) * C0;
  vit_bias_gelu_inplace_k<<<grid_1d(mid_n), 256, 0, st>>>(merged_mid_.as<bf16>(), perc_c0_b_.as<bf16>(), mid_n, C0);
  CUDA_CHECK(cudaGetLastError());

  blas.gemm_bf16(merged_mid_.as<bf16>(), perc_c2_w_.as<bf16>(), merged_out_.as<bf16>(), M_merged, out_H_, C0);
  const int total_out_rows = mh * (mw + 1);
  vit_interleave_newline_k<<<total_out_rows, 256, 0, st>>>(
      merged_out_.as<bf16>(), perc_c2_b_.as<bf16>(), img_newline_.as<bf16>(), out_dev, mw, out_H_);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::hy4
