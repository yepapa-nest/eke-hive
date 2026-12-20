// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/qwen/qwen_dflash2.h"
#include "hive/warp_reduce.cuh"

#include <algorithm>

namespace hive::qwen::df2 {
namespace {
constexpr int H = QwenDFlash2Config::hidden;        // 2048
constexpr int Heads = QwenDFlash2Config::heads;     // 16
constexpr int KvHeads = QwenDFlash2Config::kv_heads; // 2
constexpr int GqaRatio = Heads / KvHeads;           // 8
constexpr int ConvProj = QwenDFlash2Config::conv_proj; // 512
constexpr int ConvGroups = H / 16;                  // 128
constexpr int Tile = 256;

__device__ float rounded(float x) { return bf2f(f2bf(x)); }

__global__ void copy_mixed_kernel(const bf16* x, bf16* out, int n, int slot) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * H) return;
  const int r = i / H, d = i % H;
  out[(size_t)r * 5 * H + slot * H + d] = x[i];
}

__global__ void contract_mean_kernel(const bf16* h, bf16* out, int n, int slot) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * H) return;
  const int r = i / H, d = i % H;
  float v = 0;
  for (int c = 0; c < 4; ++c) v += bf2f(h[((size_t)r * 4 + c) * H + d]);
  out[(size_t)r * 5 * H + slot * H + d] = f2bf(v * .25f);
}

__global__ void copy_stream0_kernel(const bf16* h, bf16* out, int n, int slot) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * H) return;
  const int r = i / H, d = i % H;
  out[(size_t)r * 5 * H + slot * H + d] = h[(size_t)r * 4 * H + d];
}

// Qwen3RMSNorm (gemma=false) or GemmaRMSNorm (gemma=true: (1 + w)).
template <bool GEMMA>
__global__ void norm_kernel(const bf16* x, const bf16* w, bf16* y, int width, float eps) {
  __shared__ float red[8];
  const size_t base = (size_t)blockIdx.x * width;
  float sum = 0;
  for (int d = threadIdx.x; d < width; d += 256) { const float v = bf2f(x[base + d]); sum += v * v; }
  const float rs = rsqrtf(cu::block_allreduce<8>(sum, red, 0.f) / width + eps);
  for (int d = threadIdx.x; d < width; d += 256) {
    if constexpr (GEMMA) y[base + d] = f2bf(bf2f(x[base + d]) * rs * (1.f + bf2f(w[d])));
    else y[base + d] = f2bf(rounded(bf2f(x[base + d]) * rs) * bf2f(w[d]));
  }
}

// Split-half NeoX RoPE (full head_dim=128, 64 rotary pairs).
__global__ void rope_kernel(bf16* x, int count, int heads, int64_t start, float theta) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int pair = i % 64, head = i / 64;
  const size_t base = (size_t)head * 128 + pair;
  const float frequency = 1.f / powf(theta, (float)pair / 64.f);
  const float angle = (float)(start + head / heads) * frequency;
  const float cs = rounded(cosf(angle)), sn = rounded(sinf(angle));
  const float a = bf2f(x[base]), b = bf2f(x[base + 64]);
  x[base] = f2bf(rounded(a * cs) + rounded(-b * sn));
  x[base + 64] = f2bf(rounded(b * cs) + rounded(a * sn));
}

__global__ void conv_kernel(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int count, int block_rows, int phase) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int row = i / H, d = i % H, group = d / 16, r_in_blk = row % block_rows;
  float out = 0;
  for (int offset = 0; offset < 2; ++offset) {
    const float v = r_in_blk >= offset ? bf2f(x[(size_t)(row - offset) * H + d]) : 0.f;
    const float b = bf2f(base[(phase * 2 + offset) * H + d]);
    const float k = bf2f(dynamic[(size_t)row * ConvProj + phase * (2 * ConvGroups) + offset * ConvGroups + group]);
    out = rounded(out + rounded(b * v));
    out = rounded(fmaf(k, v, out));
  }
  y[i] = f2bf(out);
}

__global__ void silu_kernel(const bf16* gate, const bf16* up, bf16* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) { const float v = bf2f(gate[i]); out[i] = f2bf(rounded(v / (1.f + expf(-v))) * bf2f(up[i])); }
}

__global__ void silu_gu_kernel(const bf16* __restrict__ gu, bf16* __restrict__ out, int rows, int inter) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * inter) return;
  const int r = i / inter, d = i % inter;
  const float g = bf2f(gu[(size_t)r * (2 * inter) + d]);
  const float u = bf2f(gu[(size_t)r * (2 * inter) + inter + d]);
  out[i] = f2bf(rounded(g / (1.f + expf(-g))) * u);
}

__global__ void mul_sigmoid_gate_kernel(bf16* x, const bf16* gate, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float g = bf2f(gate[i]);
    const float s = 1.f / (1.f + expf(-g));
    x[i] = f2bf(bf2f(x[i]) * s);
  }
}

__global__ void clamp_bf16_kernel(bf16* x, int count, float limit) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float v = bf2f(x[i]);
    x[i] = f2bf(fminf(limit, fmaxf(-limit, v)));
  }
}

__global__ void add_t1_residual_kernel(bf16* emb_blocks, const bf16* delta, int S, int block_rows, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= S * width) return;
  const int b = i / width, d = i % width;
  const size_t idx = (size_t)(b * block_rows + 1) * width + d;
  emb_blocks[idx] = f2bf(bf2f(emb_blocks[idx]) + bf2f(delta[i]));
}

// Fused QKV split + RMSNorm(q_norm/k_norm) + Split-Half NeoX RoPE in 1 launch (grid = rows * (Heads + KvHeads + 1), block = D_HEAD).
template <int D_HEAD, int ROPE_DIM, bool GEMMA>
__global__ void qkv_split_norm_rope_kernel(const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                           bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                                           int rows, int64_t start_arg, const Df2StepParams* params, float eps, float theta) {
  constexpr int NW = D_HEAD / 32;
  constexpr int HALF = ROPE_DIM / 2;
  constexpr int Q_DIM = Heads * D_HEAD;
  constexpr int KV_DIM = KvHeads * D_HEAD;
  constexpr int QKV = Q_DIM + 2 * KV_DIM;
  __shared__ float red[NW];
  __shared__ float tmp[D_HEAD];
  const int blk = blockIdx.x, t = threadIdx.x;
  const int q_blocks = rows * Heads;
  const int k_blocks = rows * KvHeads;
  const int64_t start = params ? params->length : start_arg;
  if (blk < q_blocks) {
    const int r = blk / Heads, h = blk % Heads;
    const bf16* src = qkv + (size_t)r * QKV + h * D_HEAD;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<NW>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D_HEAD + eps);
    tmp[t] = GEMMA ? rounded(v * rs * (1.f + bf2f(q_norm[t]))) : rounded(rounded(v * rs) * bf2f(q_norm[t]));
    __syncthreads();
    bf16* dst = q_out + ((size_t)r * Heads + h) * D_HEAD;
    if (t < HALF) {
      const float freq = 1.f / powf(theta, (float)t / (float)HALF);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b = tmp[t + HALF];
      dst[t] = f2bf(rounded(a * cs) + rounded(-b * sn));
      dst[t + HALF] = f2bf(rounded(b * cs) + rounded(a * sn));
    } else if (t >= ROPE_DIM) {
      dst[t] = f2bf(tmp[t]);
    }
  } else if (blk < q_blocks + k_blocks) {
    const int kb = blk - q_blocks;
    const int r = kb / KvHeads, kh = kb % KvHeads;
    const bf16* src = qkv + (size_t)r * QKV + Q_DIM + kh * D_HEAD;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<NW>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D_HEAD + eps);
    tmp[t] = GEMMA ? rounded(v * rs * (1.f + bf2f(k_norm[t]))) : rounded(rounded(v * rs) * bf2f(k_norm[t]));
    __syncthreads();
    bf16* dst = k_out + ((size_t)r * KvHeads + kh) * D_HEAD;
    if (t < HALF) {
      const float freq = 1.f / powf(theta, (float)t / (float)HALF);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b = tmp[t + HALF];
      dst[t] = f2bf(rounded(a * cs) + rounded(-b * sn));
      dst[t + HALF] = f2bf(rounded(b * cs) + rounded(a * sn));
    } else if (t >= ROPE_DIM) {
      dst[t] = f2bf(tmp[t]);
    }
  } else {
    const int r = blk - (q_blocks + k_blocks);
    const bf16* src = qkv + (size_t)r * QKV + Q_DIM + KV_DIM;
    bf16* dst = v_out + (size_t)r * KV_DIM;
    dst[t] = src[t];
    dst[t + D_HEAD] = src[t + D_HEAD];
  }
}

// Batched QKV split + RMSNorm + RoPE for S sequences in 1 launch (grid = S * block_rows * (Heads + KvHeads + 1), block = D_HEAD).
template <int D_HEAD, int ROPE_DIM, bool GEMMA>
__global__ void qkv_split_norm_rope_batch_kernel(const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                                 bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                                                 int S, int block_rows, const Df2BatchParams* params, float eps, float theta) {
  constexpr int NW = D_HEAD / 32;
  constexpr int HALF = ROPE_DIM / 2;
  constexpr int Q_DIM = Heads * D_HEAD;
  constexpr int KV_DIM = KvHeads * D_HEAD;
  constexpr int QKV = Q_DIM + 2 * KV_DIM;
  __shared__ float red[NW];
  __shared__ float tmp[D_HEAD];
  const int rows = S * block_rows;
  const int blk = blockIdx.x, t = threadIdx.x;
  const int q_blocks = rows * Heads;
  const int k_blocks = rows * KvHeads;
  if (blk < q_blocks) {
    const int row = blk / Heads, h = blk % Heads;
    const int b = row / block_rows, r = row % block_rows;
    const int64_t start = params->length[b];
    const bf16* src = qkv + (size_t)row * QKV + h * D_HEAD;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<NW>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D_HEAD + eps);
    tmp[t] = GEMMA ? rounded(v * rs * (1.f + bf2f(q_norm[t]))) : rounded(rounded(v * rs) * bf2f(q_norm[t]));
    __syncthreads();
    bf16* dst = q_out + ((size_t)row * Heads + h) * D_HEAD;
    if (t < HALF) {
      const float freq = 1.f / powf(theta, (float)t / (float)HALF);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b2 = tmp[t + HALF];
      dst[t] = f2bf(rounded(a * cs) + rounded(-b2 * sn));
      dst[t + HALF] = f2bf(rounded(b2 * cs) + rounded(a * sn));
    } else if (t >= ROPE_DIM) {
      dst[t] = f2bf(tmp[t]);
    }
  } else if (blk < q_blocks + k_blocks) {
    const int kb = blk - q_blocks;
    const int row = kb / KvHeads, kh = kb % KvHeads;
    const int b = row / block_rows, r = row % block_rows;
    const int64_t start = params->length[b];
    const bf16* src = qkv + (size_t)row * QKV + Q_DIM + kh * D_HEAD;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<NW>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D_HEAD + eps);
    tmp[t] = GEMMA ? rounded(v * rs * (1.f + bf2f(k_norm[t]))) : rounded(rounded(v * rs) * bf2f(k_norm[t]));
    __syncthreads();
    bf16* dst = k_out + ((size_t)row * KvHeads + kh) * D_HEAD;
    if (t < HALF) {
      const float freq = 1.f / powf(theta, (float)t / (float)HALF);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b2 = tmp[t + HALF];
      dst[t] = f2bf(rounded(a * cs) + rounded(-b2 * sn));
      dst[t + HALF] = f2bf(rounded(b2 * cs) + rounded(a * sn));
    } else if (t >= ROPE_DIM) {
      dst[t] = f2bf(tmp[t]);
    }
  } else {
    const int row = blk - (q_blocks + k_blocks);
    const bf16* src = qkv + (size_t)row * QKV + Q_DIM + KV_DIM;
    bf16* dst = v_out + (size_t)row * KV_DIM;
    dst[t] = src[t];
    dst[t + D_HEAD] = src[t + D_HEAD];
  }
}

// Fused KV append: k_norm + RoPE + ring-buffer write for K, plus ring-buffer write for V, in 1 launch.
// Grid = rows * (KvHeads + 1), block = D_HEAD.
template <int D_HEAD, int ROPE_DIM, bool GEMMA>
__global__ void kv_norm_rope_cache_kernel(const bf16* __restrict__ kv, const bf16* __restrict__ k_norm,
                                          bf16* __restrict__ cache_k, bf16* __restrict__ cache_v,
                                          int rows, int64_t start, int capacity, float eps, float theta) {
  constexpr int NW = D_HEAD / 32;
  constexpr int HALF = ROPE_DIM / 2;
  constexpr int KV_DIM = KvHeads * D_HEAD;
  __shared__ float red[NW];
  __shared__ float tmp[D_HEAD];
  const int blk = blockIdx.x, t = threadIdx.x;
  const int k_blocks = rows * KvHeads;
  if (blk < k_blocks) {
    const int r = blk / KvHeads, kh = blk % KvHeads;
    const bf16* src = kv + (size_t)r * (2 * KV_DIM) + kh * D_HEAD;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<NW>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D_HEAD + eps);
    tmp[t] = GEMMA ? rounded(v * rs * (1.f + bf2f(k_norm[t]))) : rounded(rounded(v * rs) * bf2f(k_norm[t]));
    __syncthreads();
    const int64_t slot = (start + r) % capacity;
    bf16* dst = cache_k + ((size_t)slot * KvHeads + kh) * D_HEAD;
    if (t < HALF) {
      const float freq = 1.f / powf(theta, (float)t / (float)HALF);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b = tmp[t + HALF];
      dst[t] = f2bf(rounded(a * cs) + rounded(-b * sn));
      dst[t + HALF] = f2bf(rounded(b * cs) + rounded(a * sn));
    } else if (t >= ROPE_DIM) {
      dst[t] = f2bf(tmp[t]);
    }
  } else {
    const int r = blk - k_blocks;
    const int64_t slot = (start + r) % capacity;
    const bf16* src = kv + (size_t)r * (2 * KV_DIM) + KV_DIM;
    bf16* dst = cache_v + (size_t)slot * KV_DIM;
    dst[t] = src[t];
    dst[t + D_HEAD] = src[t + D_HEAD];
  }
}

__global__ void scale_kernel(const bf16* in, bf16* out, int count, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = f2bf(bf2f(in[i]) * scale);
}

__global__ void cache_kernel(const bf16* in, bf16* out, int count, int64_t start, int capacity) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[(size_t)((start + i / 256) % capacity) * 256 + i % 256] = in[i];
}

// GQA-shared online-softmax FlashAttention partition: 1 CTA = 1 KV head x 1 row x all 8 GQA query heads (256 threads = 8 warps).
// Vectorized uint4 cooperative load of K_TILE-key K/V tiles into shared memory cuts global K/V traffic 8x vs per-head blocks.
template <int D_HEAD>
__global__ void __launch_bounds__(256) attention_part_gqa(
    const bf16* __restrict__ q, const bf16* __restrict__ bk, const bf16* __restrict__ bv,
    const bf16* __restrict__ ck_arg, const bf16* __restrict__ cv_arg,
    const Df2StepParams* __restrict__ params, int layer,
    int rows, int64_t start_arg, int capacity_arg, int window, bool is_causal,
    int parts, float* __restrict__ partial) {
  constexpr int KV_DIM = KvHeads * D_HEAD;
  constexpr int K_TILE = D_HEAD == 256 ? 8 : 16;
  constexpr int E_PER_LANE = D_HEAD / 32;  // 4 (D=128) or 8 (D=256)
  constexpr float kScale = D_HEAD == 256 ? 0.0625f : 0.08838834764831845f;
  __shared__ bf16 sk[K_TILE][D_HEAD + 8];
  __shared__ bf16 sv[K_TILE][D_HEAD + 8];
  const int part = blockIdx.x, kh = blockIdx.y, row = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kh * GqaRatio + warp;

  const int64_t start = params ? params->length : start_arg;
  const int capacity = params ? (params->capacity_l[layer] > 0 ? params->capacity_l[layer] : params->capacity) : capacity_arg;
  const bf16* ck = params ? params->ck[layer] : ck_arg;
  const bf16* cv = params ? params->cv[layer] : cv_arg;
  const int64_t first = window > 0 ? max((int64_t)0, start - (int64_t)(window - 1))
                                   : max((int64_t)0, start - (int64_t)(capacity - 8));
  const int context = (int)(start - first);
  const int keys = context + rows;
  const int begin = part * Tile;
  const int end = min(keys, begin + Tile);

  float* dst = partial + (((size_t)row * Heads + h) * parts + part) * (D_HEAD + 2);
  if (begin >= keys) {
#pragma unroll
    for (int j = 0; j < E_PER_LANE; ++j) dst[lane * E_PER_LANE + j] = 0.f;
    if (lane == 0) { dst[D_HEAD] = -INFINITY; dst[D_HEAD + 1] = 0.f; }
    return;
  }

  const bf16* qp = q + ((size_t)row * Heads + h) * D_HEAD + lane * E_PER_LANE;
  float qv[E_PER_LANE], acc[E_PER_LANE];
#pragma unroll
  for (int j = 0; j < E_PER_LANE; ++j) { qv[j] = bf2f(qp[j]); acc[j] = 0.f; }
  float mx = -INFINITY, sum = 0.f;

  const int64_t qpos = start + row;
  constexpr int G_SHIFT = D_HEAD == 256 ? 5 : 4;  // 32 or 16 groups of 8 bf16 per row
  constexpr int G_MASK = (1 << G_SHIFT) - 1;
  const int kk_load = tid >> G_SHIFT;
  const int g_load = tid & G_MASK;

  for (int base = begin; base < end; base += K_TILE) {
    const int n_tile = min(K_TILE, end - base);
    if (kk_load < n_tile) {
      const int key = base + kk_load;
      const bf16* src_k = key < context ? ck + (size_t)((first + key) % capacity) * KV_DIM + kh * D_HEAD
                                        : bk + (size_t)(key - context) * KV_DIM + kh * D_HEAD;
      const bf16* src_v = key < context ? cv + (size_t)((first + key) % capacity) * KV_DIM + kh * D_HEAD
                                        : bv + (size_t)(key - context) * KV_DIM + kh * D_HEAD;
      *reinterpret_cast<uint4*>(&sk[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_k + g_load * 8);
      *reinterpret_cast<uint4*>(&sv[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_v + g_load * 8);
    }
    __syncthreads();

    for (int kk = 0; kk < n_tile; ++kk) {
      const int key = base + kk;
      const int64_t pos = key < context ? first + key : start + key - context;
      const bool visible = (window <= 0 || (qpos - pos) < window) && (is_causal ? (pos <= qpos) : (window <= 0 || (pos - qpos) < window));
      if (!visible) continue;
      const bf16* kp = &sk[kk][lane * E_PER_LANE];
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < E_PER_LANE; ++j) dot = fmaf(qv[j], bf2f(kp[j]), dot);
      dot = cu::warp_allreduce(dot) * kScale;
      const float m_new = fmaxf(mx, dot);
      const float alpha = mx == -INFINITY ? 0.f : expf(mx - m_new);
      const float p = expf(dot - m_new);
      sum = sum * alpha + p;
      mx = m_new;
      const bf16* vp = &sv[kk][lane * E_PER_LANE];
#pragma unroll
      for (int j = 0; j < E_PER_LANE; ++j) acc[j] = fmaf(p, bf2f(vp[j]), acc[j] * alpha);
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < E_PER_LANE; ++j) dst[lane * E_PER_LANE + j] = acc[j];
  if (lane == 0) { dst[D_HEAD] = mx; dst[D_HEAD + 1] = sum; }
}

// Batched GQA online-softmax FlashAttention partition across S sequences in 1 launch (grid = (parts, KvHeads, S * block_rows)).
template <int D_HEAD>
__global__ void __launch_bounds__(256) attention_part_gqa_batch(
    const bf16* __restrict__ q, const bf16* __restrict__ bk, const bf16* __restrict__ bv,
    const Df2BatchParams* __restrict__ params, int layer,
    int block_rows, int window, bool is_causal,
    int parts, float* __restrict__ partial) {
  constexpr int KV_DIM = KvHeads * D_HEAD;
  constexpr int K_TILE = D_HEAD == 256 ? 8 : 16;
  constexpr int E_PER_LANE = D_HEAD / 32;
  constexpr float kScale = D_HEAD == 256 ? 0.0625f : 0.08838834764831845f;
  __shared__ bf16 sk[K_TILE][D_HEAD + 8];
  __shared__ bf16 sv[K_TILE][D_HEAD + 8];
  const int part = blockIdx.x, kh = blockIdx.y, global_row = blockIdx.z;
  const int b = global_row / block_rows, row = global_row % block_rows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kh * GqaRatio + warp;

  const int64_t start = params->length[b];
  const int capacity = params->capacity_l[b][layer] > 0 ? params->capacity_l[b][layer] : params->capacity[b];
  const bf16* ck = params->ck[b][layer];
  const bf16* cv = params->cv[b][layer];
  const bf16* bkb = bk + (size_t)b * block_rows * KV_DIM;
  const bf16* bvb = bv + (size_t)b * block_rows * KV_DIM;
  const int64_t first = window > 0 ? max((int64_t)0, start - (int64_t)(window - 1))
                                   : max((int64_t)0, start - (int64_t)(capacity - 8));
  const int context = (int)(start - first);
  const int keys = context + block_rows;
  const int begin = part * Tile;
  const int end = min(keys, begin + Tile);

  float* dst = partial + (((size_t)global_row * Heads + h) * parts + part) * (D_HEAD + 2);
  if (begin >= keys) {
#pragma unroll
    for (int j = 0; j < E_PER_LANE; ++j) dst[lane * E_PER_LANE + j] = 0.f;
    if (lane == 0) { dst[D_HEAD] = -INFINITY; dst[D_HEAD + 1] = 0.f; }
    return;
  }

  const bf16* qp = q + ((size_t)global_row * Heads + h) * D_HEAD + lane * E_PER_LANE;
  float qv[E_PER_LANE], acc[E_PER_LANE];
#pragma unroll
  for (int j = 0; j < E_PER_LANE; ++j) { qv[j] = bf2f(qp[j]); acc[j] = 0.f; }
  float mx = -INFINITY, sum = 0.f;

  const int64_t qpos = start + row;
  constexpr int G_SHIFT = D_HEAD == 256 ? 5 : 4;
  constexpr int G_MASK = (1 << G_SHIFT) - 1;
  const int kk_load = tid >> G_SHIFT;
  const int g_load = tid & G_MASK;

  for (int base = begin; base < end; base += K_TILE) {
    const int n_tile = min(K_TILE, end - base);
    if (kk_load < n_tile) {
      const int key = base + kk_load;
      const bf16* src_k = key < context ? ck + (size_t)((first + key) % capacity) * KV_DIM + kh * D_HEAD
                                        : bkb + (size_t)(key - context) * KV_DIM + kh * D_HEAD;
      const bf16* src_v = key < context ? cv + (size_t)((first + key) % capacity) * KV_DIM + kh * D_HEAD
                                        : bvb + (size_t)(key - context) * KV_DIM + kh * D_HEAD;
      *reinterpret_cast<uint4*>(&sk[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_k + g_load * 8);
      *reinterpret_cast<uint4*>(&sv[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_v + g_load * 8);
    }
    __syncthreads();

    for (int kk = 0; kk < n_tile; ++kk) {
      const int key = base + kk;
      const int64_t pos = key < context ? first + key : start + key - context;
      const bool visible = (window <= 0 || (qpos - pos) < window) && (is_causal ? (pos <= qpos) : (window <= 0 || (pos - qpos) < window));
      if (!visible) continue;
      const bf16* kp = &sk[kk][lane * E_PER_LANE];
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < E_PER_LANE; ++j) dot = fmaf(qv[j], bf2f(kp[j]), dot);
      dot = cu::warp_allreduce(dot) * kScale;
      const float m_new = fmaxf(mx, dot);
      const float alpha = mx == -INFINITY ? 0.f : expf(mx - m_new);
      const float p = expf(dot - m_new);
      sum = sum * alpha + p;
      mx = m_new;
      const bf16* vp = &sv[kk][lane * E_PER_LANE];
#pragma unroll
      for (int j = 0; j < E_PER_LANE; ++j) acc[j] = fmaf(p, bf2f(vp[j]), acc[j] * alpha);
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < E_PER_LANE; ++j) dst[lane * E_PER_LANE + j] = acc[j];
  if (lane == 0) { dst[D_HEAD] = mx; dst[D_HEAD + 1] = sum; }
}

template <int D_HEAD>
__global__ void attention_merge(const float* partial, int parts, bf16* out) {
  const int d = threadIdx.x, head = blockIdx.x;
  const float* p = partial + (size_t)head * parts * (D_HEAD + 2);
  float mx = -INFINITY;
  for (int s = 0; s < parts; ++s) mx = fmaxf(mx, p[s * (D_HEAD + 2) + D_HEAD]);
  float sum = 0, value = 0;
  for (int s = 0; s < parts; ++s) {
    const float pm = p[s * (D_HEAD + 2) + D_HEAD];
    if (pm == -INFINITY) continue;
    const float scale = expf(pm - mx);
    sum += scale * p[s * (D_HEAD + 2) + D_HEAD + 1];
    value = fmaf(scale, p[s * (D_HEAD + 2) + d], value);
  }
  out[(size_t)head * D_HEAD + d] = f2bf(sum > 0.f ? value / sum : 0.f);
}

__global__ void logits_kernel(float* logits, int count, float mul, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float v = rounded(rounded(logits[i]) * mul);
  if (cap > 0) v = rounded(rounded(tanhf(rounded(v / cap))) * cap);
  logits[i] = v;
}

__device__ __forceinline__ bool topk_better(float v1, int i1, float v2, int i2) {
  return v1 > v2 || (v1 == v2 && i1 < i2);
}

__device__ __forceinline__ void block_argmax_256(float& v, int& idx, float* sv, int* si) {
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, v, off);
    const int oi = __shfl_down_sync(0xffffffffu, idx, off);
    if (topk_better(ov, oi, v, idx)) { v = ov; idx = oi; }
  }
  if (lane == 0) { sv[warp] = v; si[warp] = idx; }
  __syncthreads();
  if (warp == 0) {
    v = lane < 8 ? sv[lane] : -INFINITY;
    idx = lane < 8 ? si[lane] : INT_MAX;
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, v, off);
      const int oi = __shfl_down_sync(0xffffffffu, idx, off);
      if (topk_better(ov, oi, v, idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) { sv[0] = v; si[0] = idx; }
  }
  __syncthreads();
  v = sv[0];
  idx = si[0];
  // All warps must read the winner before the next rank reuses slot 0.
  __syncthreads();
}

template<int Width>
__global__ void topk16_part_kernel(const float* __restrict__ logits, int vocab, int parts,
                                   float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int part = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int begin = part * Width;
  const int end = min(vocab, begin + Width);
  const float* src = logits + (size_t)row * vocab;
  float rv[Width / 256];
  int ri[Width / 256];
  int n = 0;
  for (int j = begin + tid; j < end; j += 256) {
    rv[n] = src[j];
    ri[n] = j;
    ++n;
  }
  float* ov = part_val + ((size_t)row * parts + part) * 16;
  int32_t* oi = part_idx + ((size_t)row * parts + part) * 16;
  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    int bi = INT_MAX, bs = -1;
    for (int m = 0; m < n; ++m) {
      if (topk_better(rv[m], ri[m], bv, bi)) { bv = rv[m]; bi = ri[m]; bs = m; }
    }
    float wv = bv;
    int wi = bi;
    block_argmax_256(wv, wi, sv, si);
    if (bs >= 0 && ri[bs] == wi) rv[bs] = -INFINITY;
    if (tid == 0) { ov[k] = wv; oi[k] = wi; }
  }
}

__global__ void topk16_merge_kernel(const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
                                    int total_in, int32_t* __restrict__ out_idx) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  const float* pv = part_val + (size_t)row * total_in;
  const int32_t* pi = part_idx + (size_t)row * total_in;
  float rv[8];
  int ri[8];
  int n = 0;
  for (int j = tid; j < total_in && n < 8; j += 256) {
    rv[n] = pv[j];
    ri[n] = pi[j];
    ++n;
  }
  int32_t* dst = out_idx + (size_t)row * 16;
  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    int bi = INT_MAX, bs = -1;
    for (int m = 0; m < n; ++m) {
      if (topk_better(rv[m], ri[m], bv, bi)) { bv = rv[m]; bi = ri[m]; bs = m; }
    }
    float wv = bv;
    int wi = bi;
    block_argmax_256(wv, wi, sv, si);
    if (bs >= 0 && ri[bs] == wi) rv[bs] = -INFINITY;
    if (tid == 0) dst[k] = wi;
  }
}

__global__ void selector_kernel(const bf16* hidden, const bf16* pred, const bf16* succ, const float* logits,
                                const int32_t* candidates, const int32_t* vocab_map, int rows_per_seq, int vocab_stride,
                                const int32_t* anchors, int32_t* ids, float* conf,
                                const Df2StepParams* sample_params, int32_t* q_ids_out, float* q_probs_out) {
  __shared__ float scores[16];
  __shared__ int previous, order[16];
  const int b = blockIdx.x;
  const int t = threadIdx.x, lane = t % 32, candidate = t / 32;
  if (t == 0) previous = anchors[b];
  __syncthreads();
  const bool do_sample = (sample_params != nullptr && sample_params->inv_temp > 0.f && b == 0);
  for (int r = 0; r < rows_per_seq; ++r) {
    const int row = b * rows_per_seq + r;
    const int c_idx = candidates[row * 16 + candidate];
    const int id = vocab_map ? vocab_map[c_idx] : c_idx;
    float score = 0;
    for (int d = lane; d < 256; d += 32) {
      const float x = rounded(bf2f(pred[(size_t)previous * 256 + d]) * bf2f(hidden[row * 256 + d]));
      score = fmaf(x, bf2f(succ[(size_t)id * 256 + d]), score);
    }
    score = rounded(rounded(cu::warp_allreduce(score)) + logits[(size_t)row * vocab_stride + c_idx]);
    if (lane == 0) scores[candidate] = score;
    __syncthreads();
    if (t == 0) {
      if (do_sample) {
        const float it = sample_params->inv_temp;
        float mx = scores[0];
        for (int j = 1; j < 16; ++j) if (scores[j] > mx) mx = scores[j];
        float w[16];
        int cid[16];
        float sum_all = 0.f;
        for (int j = 0; j < 16; ++j) {
          const int cj = candidates[row * 16 + j];
          cid[j] = vocab_map ? vocab_map[cj] : cj;
          w[j] = expf((scores[j] - mx) * it);
          sum_all += w[j];
          order[j] = j;
        }
        // Sort 16 candidates descending by weight (tie-break by token id asc)
        for (int i = 1; i < 16; ++i) {
          const int key = order[i];
          int j = i;
          while (j > 0 && (w[order[j - 1]] < w[key] || (w[order[j - 1]] == w[key] && cid[order[j - 1]] > cid[key]))) {
            order[j] = order[j - 1]; --j;
          }
          order[j] = key;
        }
        int keep = 16;
        if (sample_params->top_k > 0 && sample_params->top_k < keep) keep = sample_params->top_k;
        if (sample_params->min_p > 0.f) {
          const float thr = w[order[0]] * sample_params->min_p;
          int k2 = 0;
          while (k2 < keep && w[order[k2]] >= thr) ++k2;
          keep = k2 > 0 ? k2 : 1;
        }
        if (sample_params->top_p > 0.f && sample_params->top_p < 1.f && sum_all > 0.f) {
          const float target = sample_params->top_p * sum_all;
          float cum = 0.f;
          int k2 = 0;
          while (k2 < keep) { cum += w[order[k2]]; ++k2; if (cum >= target) break; }
          keep = k2 > 0 ? k2 : 1;
        }
        float sum_keep = 0.f;
        for (int j = 0; j < keep; ++j) sum_keep += w[order[j]];
        const float inv_keep = sum_keep > 0.f ? 1.f / sum_keep : 1.f;
        const float u = sample_params->u[r + sample_params->u_offset] * sum_keep;
        float cum = 0.f;
        int picked = order[keep - 1];
        bool found = false;
        for (int j = 0; j < 16; ++j) {
          const int idx = order[j];
          const float pr = j < keep ? w[idx] * inv_keep : 0.f;
          if (q_ids_out) q_ids_out[row * 16 + j] = j < keep ? cid[idx] : -1;
          if (q_probs_out) q_probs_out[row * 16 + j] = pr;
          if (j < keep && !found) {
            cum += w[idx];
            if (u <= cum) { picked = idx; found = true; }
          }
        }
        previous = cid[picked];
        ids[row] = previous;
        conf[row] = w[order[0]] * inv_keep;
      } else {
        float boundary = INFINITY;
        for (int j = 0; j < 16; ++j) {
          order[j] = j;
          boundary = fminf(boundary, logits[(size_t)row * vocab_stride + candidates[row * 16 + j]]);
        }
        for (int i = 1; i < 16; ++i) {
          const int x = order[i], xc = candidates[row * 16 + x], xid = vocab_map ? vocab_map[xc] : xc;
          const bool xtie = logits[(size_t)row * vocab_stride + xc] == boundary;
          int j = i;
          while (j > 0) {
            const int yc = candidates[row * 16 + order[j - 1]], yid = vocab_map ? vocab_map[yc] : yc;
            const bool ytie = logits[(size_t)row * vocab_stride + yc] == boundary;
            if (ytie < xtie || (ytie == xtie && yid < xid)) break;
            order[j] = order[j - 1]; --j;
          }
          order[j] = x;
        }
        int best = order[0];
        for (int j = 1; j < 16; ++j) if (scores[order[j]] > scores[best]) best = order[j];
        float sum = 0;
        for (int j = 0; j < 16; ++j) sum += expf(scores[j] - scores[best]);
        const int best_c = candidates[row * 16 + best];
        previous = vocab_map ? vocab_map[best_c] : best_c;
        ids[row] = previous;
        conf[row] = 1.f / sum;
      }
    }
    __syncthreads();
  }
}

__global__ void sample_t1_sparse_kernel(const float* logits, const int32_t* candidates, const int32_t* vocab_map, int vocab_stride,
                                        const Df2StepParams* sample_params, int32_t* id_out, float* conf_out,
                                        int32_t* q_ids_out, float* q_probs_out, int u_idx) {
  if (threadIdx.x != 0) return;
  const int row = blockIdx.x;
  logits += (size_t)row * vocab_stride;
  candidates += (size_t)row * 16;
  const Df2StepParams* sp = sample_params ? sample_params + row : nullptr;
  id_out += row;
  conf_out += row;
  if (q_ids_out) q_ids_out += (size_t)row * 16;
  if (q_probs_out) q_probs_out += (size_t)row * 16;
  float scores[16], w[16];
  int cid[16], order[16];
  float mx = -INFINITY;
  for (int j = 0; j < 16; ++j) {
    const int cj = candidates[j];
    cid[j] = vocab_map ? vocab_map[cj] : cj;
    scores[j] = logits[cj];
    if (scores[j] > mx) mx = scores[j];
    order[j] = j;
  }
  const float it = sp && sp->inv_temp > 0.f ? sp->inv_temp : 0.f;
  if (it <= 0.f) {
    int best = 0;
    for (int j = 1; j < 16; ++j) {
      if (scores[j] > scores[best] || (scores[j] == scores[best] && cid[j] < cid[best])) best = j;
    }
    float sum = 0.f;
    for (int j = 0; j < 16; ++j) sum += expf(scores[j] - scores[best]);
    id_out[0] = cid[best];
    conf_out[0] = sum > 0.f ? 1.f / sum : 0.f;
    for (int j = 0; j < 16; ++j) {
      if (q_ids_out) q_ids_out[j] = j == 0 ? cid[best] : -1;
      if (q_probs_out) q_probs_out[j] = j == 0 ? 1.f : 0.f;
    }
    return;
  }
  float sum_all = 0.f;
  for (int j = 0; j < 16; ++j) {
    w[j] = expf((scores[j] - mx) * it);
    sum_all += w[j];
  }
  for (int i = 1; i < 16; ++i) {
    const int key = order[i];
    int j = i;
    while (j > 0 && (w[order[j - 1]] < w[key] || (w[order[j - 1]] == w[key] && cid[order[j - 1]] > cid[key]))) {
      order[j] = order[j - 1]; --j;
    }
    order[j] = key;
  }
  int keep = 16;
  if (sp->top_k > 0 && sp->top_k < keep) keep = sp->top_k;
  if (sp->min_p > 0.f) {
    const float thr = w[order[0]] * sp->min_p;
    int k2 = 0;
    while (k2 < keep && w[order[k2]] >= thr) ++k2;
    keep = k2 > 0 ? k2 : 1;
  }
  if (sp->top_p > 0.f && sp->top_p < 1.f && sum_all > 0.f) {
    const float target = sp->top_p * sum_all;
    float cum = 0.f;
    int k2 = 0;
    while (k2 < keep) { cum += w[order[k2]]; ++k2; if (cum >= target) break; }
    keep = k2 > 0 ? k2 : 1;
  }
  float sum_keep = 0.f;
  for (int j = 0; j < keep; ++j) sum_keep += w[order[j]];
  const float inv_keep = sum_keep > 0.f ? 1.f / sum_keep : 1.f;
  const float u = sp->u[u_idx] * sum_keep;
  float cum = 0.f;
  int picked = order[keep - 1];
  bool found = false;
  for (int j = 0; j < 16; ++j) {
    const int idx = order[j];
    const float pr = j < keep ? w[idx] * inv_keep : 0.f;
    if (q_ids_out) q_ids_out[j] = j < keep ? cid[idx] : -1;
    if (q_probs_out) q_probs_out[j] = pr;
    if (j < keep && !found) {
      cum += w[idx];
      if (u <= cum) { picked = idx; found = true; }
    }
  }
  id_out[0] = cid[picked];
  conf_out[0] = w[order[0]] * inv_keep;
}

__global__ void confidence_kernel(const float* logits, const int32_t* ids, int vocab, float* out) {
  __shared__ float red[8];
  const float* row = logits + (size_t)blockIdx.x * vocab;
  const float mx = row[ids[blockIdx.x]];
  float sum = 0;
  for (int j = threadIdx.x; j < vocab; j += 256) sum += expf(row[j] - mx);
  sum = cu::block_allreduce<8>(sum, red, 0.f);
  if (threadIdx.x == 0) out[blockIdx.x] = 1.f / sum;
}

__device__ __forceinline__ uint32_t df2_f32_to_ord(float v) {
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ bool df2_better_vi(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// Single-CTA 512-thread 11-bit Radix + 16-warp bucket scan + 128-elem bitonic sort sparse draft sampler (K=16).
// Replaces 3 launches (topk16_part + topk16_merge + 1-thread sample_t1_sparse) with 1 launch reading L2 logits directly.
__global__ void __launch_bounds__(512, 2)
sample_sparse_1cta_kernel(const float* __restrict__ logits, int V,
                          const int32_t* __restrict__ vocab_map,
                          const Df2StepParams* __restrict__ params,
                          int32_t* __restrict__ out_ids, float* __restrict__ out_conf,
                          int32_t* __restrict__ q_ids_out, float* __restrict__ q_probs_out,
                          int u_idx) {
  constexpr int K = 16;
  __shared__ uint32_t sh_hist[2048];
  __shared__ uint32_t sh_wsum[16];
  __shared__ uint32_t sh_wmask[16];
  __shared__ float sh_cv[128];
  __shared__ int32_t sh_ci[128];
  __shared__ float sh_tv[K];
  __shared__ int32_t sh_cid[K];
  __shared__ float sh_w[K];
  __shared__ uint32_t sh_thr_prefix;
  __shared__ uint32_t sh_thr_mask;
  __shared__ int32_t sh_gt_cnt;
  __shared__ int32_t sh_eq_cnt;
  __shared__ int32_t sh_valid_cnt;
  __shared__ int32_t sh_pos;
  __shared__ int sh_win_w;
  __shared__ int sh_pre_w;
  __shared__ int sh_b_sel;
  __shared__ int sh_gt_add;
  __shared__ int sh_eq_out;
  __shared__ int sh_nvalid;
  __shared__ float sh_it;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* lrow = logits + (size_t)row * V;

  auto find_bucket_16w = [&](int nbuckets, int need) {
    const int hi = 2047 - tid * 4;
    uint32_t s4 = 0u;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const int b = hi - d;
      s4 += (b < nbuckets) ? sh_hist[b] : 0u;
    }
    uint32_t ws = s4;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, ws, off);
      if (lane >= off) ws += n;
    }
    if (lane == 31) sh_wsum[warp] = ws;
    __syncthreads();
    if (warp == 0) {
      uint32_t wv = (lane < 16) ? sh_wsum[lane] : 0u;
      uint32_t wp = wv;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wp, off);
        if (lane >= off) wp += n;
      }
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, lane < 16 && (int)wp >= need);
      const int ww = (m != 0u) ? (__ffs(m) - 1) : 15;
      if (lane == ww) { sh_win_w = ww; sh_pre_w = (int)(wp - wv); }
    }
    __syncthreads();
    if (warp == sh_win_w) {
      const int tot = sh_pre_w + (int)ws;
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, tot >= need);
      const int wl = (m != 0u) ? (__ffs(m) - 1) : 31;
      if (lane == wl) {
        int acc = tot - (int)s4;
        int chosen = max(0, hi - 3);
        int eq_c = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const int b = hi - d;
          const int c = (b < nbuckets) ? (int)sh_hist[b] : 0;
          if (acc + c >= need) { chosen = b; eq_c = c; break; }
          acc += c;
        }
        sh_b_sel = chosen;
        sh_gt_add = acc;
        sh_eq_out = eq_c;
      }
    }
    __syncthreads();
  };

  for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0u;
  if (tid == 0) sh_valid_cnt = 0;
  __syncthreads();

  int local_valid = 0;
  if ((V & 3) == 0 && ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0)) {
    const int V4 = V >> 2;
    const float4* lrow4 = reinterpret_cast<const float4*>(lrow);
    for (int i4 = tid; i4 < V4; i4 += 512) {
      const float4 f = lrow4[i4];
      if (!isnan(f.x)) { atomicAdd(&sh_hist[df2_f32_to_ord(f.x) >> 21], 1u); ++local_valid; }
      if (!isnan(f.y)) { atomicAdd(&sh_hist[df2_f32_to_ord(f.y) >> 21], 1u); ++local_valid; }
      if (!isnan(f.z)) { atomicAdd(&sh_hist[df2_f32_to_ord(f.z) >> 21], 1u); ++local_valid; }
      if (!isnan(f.w)) { atomicAdd(&sh_hist[df2_f32_to_ord(f.w) >> 21], 1u); ++local_valid; }
    }
  } else {
    for (int i = tid; i < V; i += 512) {
      const float v = lrow[i];
      if (!isnan(v)) { atomicAdd(&sh_hist[df2_f32_to_ord(v) >> 21], 1u); ++local_valid; }
    }
  }
  if (local_valid > 0) atomicAdd(&sh_valid_cnt, local_valid);
  __syncthreads();

  if (sh_valid_cnt <= K) {
    if (tid == 0) sh_pos = 0;
    __syncthreads();
    for (int i = tid; i < V; i += 512) {
      const float v = lrow[i];
      if (!isnan(v)) {
        const int p = atomicAdd(&sh_pos, 1);
        if (p < 128) { sh_cv[p] = v; sh_ci[p] = i; }
      }
    }
    __syncthreads();
    for (int p = sh_pos + tid; p < 128; p += 512) { sh_cv[p] = -INFINITY; sh_ci[p] = -1; }
    __syncthreads();
  } else {
    find_bucket_16w(2048, K);
    if (tid == 0) {
      sh_thr_prefix = (uint32_t)sh_b_sel << 21;
      sh_thr_mask = 0xFFE00000u;
      sh_gt_cnt = sh_gt_add;
      sh_eq_cnt = sh_eq_out;
    }
    __syncthreads();

    if (sh_gt_cnt + sh_eq_cnt > 128) {
      const uint32_t pfx1 = sh_thr_prefix;
      for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0u;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v)) {
          const uint32_t ord = df2_f32_to_ord(v);
          if ((ord & 0xFFE00000u) == pfx1) atomicAdd(&sh_hist[(ord >> 10) & 0x7FFu], 1u);
        }
      }
      __syncthreads();
      find_bucket_16w(2048, K - sh_gt_cnt);
      if (tid == 0) {
        sh_thr_prefix = pfx1 | ((uint32_t)sh_b_sel << 10);
        sh_thr_mask = 0xFFFFFC00u;
        sh_gt_cnt += sh_gt_add;
        sh_eq_cnt = sh_eq_out;
      }
      __syncthreads();
    }

    if (sh_gt_cnt + sh_eq_cnt > 128) {
      const uint32_t pfx2 = sh_thr_prefix;
      for (int b = tid; b < 2048; b += 512) sh_hist[b] = 0u;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v)) {
          const uint32_t ord = df2_f32_to_ord(v);
          if ((ord & 0xFFFFFC00u) == pfx2) atomicAdd(&sh_hist[ord & 0x3FFu], 1u);
        }
      }
      __syncthreads();
      find_bucket_16w(1024, K - sh_gt_cnt);
      if (tid == 0) {
        sh_thr_prefix = pfx2 | (uint32_t)sh_b_sel;
        sh_thr_mask = 0xFFFFFFFFu;
        sh_gt_cnt += sh_gt_add;
        sh_eq_cnt = sh_eq_out;
      }
      __syncthreads();
    }

    const uint32_t pfx = sh_thr_prefix;
    const uint32_t msk = sh_thr_mask;
    if (sh_gt_cnt + sh_eq_cnt <= 128) {
      if (tid == 0) sh_pos = 0;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v) && (df2_f32_to_ord(v) & msk) >= pfx) {
          const int p = atomicAdd(&sh_pos, 1);
          if (p < 128) { sh_cv[p] = v; sh_ci[p] = i; }
        }
      }
      __syncthreads();
      for (int p = sh_pos + tid; p < 128; p += 512) { sh_cv[p] = -INFINITY; sh_ci[p] = -1; }
      __syncthreads();
    } else {
      if (tid == 0) sh_pos = 0;
      __syncthreads();
      for (int i = tid; i < V; i += 512) {
        const float v = lrow[i];
        if (!isnan(v) && df2_f32_to_ord(v) > pfx) {
          const int p = atomicAdd(&sh_pos, 1);
          if (p < 128) { sh_cv[p] = v; sh_ci[p] = i; }
        }
      }
      __syncthreads();
      for (int i0 = 0; i0 < V; i0 += 512) {
        if (sh_pos >= 128) break;
        const int i = i0 + tid;
        float v = -INFINITY;
        bool eq = false;
        if (i < V) {
          v = lrow[i];
          eq = (!isnan(v) && df2_f32_to_ord(v) == pfx);
        }
        const uint32_t mw = __ballot_sync(0xFFFFFFFFu, eq);
        if (lane == 0) sh_wmask[warp] = mw;
        __syncthreads();
        const int base_p = sh_pos;
        if (eq) {
          int off = __popc(mw & ((1u << lane) - 1u));
          for (int w = 0; w < warp; ++w) off += __popc(sh_wmask[w]);
          if (base_p + off < 128) { sh_cv[base_p + off] = v; sh_ci[base_p + off] = i; }
        }
        __syncthreads();
        if (tid == 0) {
          int tot = 0;
          for (int w = 0; w < 16; ++w) tot += __popc(sh_wmask[w]);
          sh_pos = min(128, base_p + tot);
        }
        __syncthreads();
      }
      for (int p = sh_pos + tid; p < 128; p += 512) { sh_cv[p] = -INFINITY; sh_ci[p] = -1; }
      __syncthreads();
    }
  }

  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < 64) {
        const int low = tid & (j - 1);
        const int i0 = ((tid - low) << 1) + low;
        const int i1 = i0 ^ j;
        const bool desc_dir = ((i0 & k) == 0);
        const float v0 = sh_cv[i0], v1 = sh_cv[i1];
        const int32_t id0 = sh_ci[i0], id1 = sh_ci[i1];
        const bool swap = desc_dir ? df2_better_vi(v1, id1, v0, id0) : df2_better_vi(v0, id0, v1, id1);
        if (swap) {
          sh_cv[i0] = v1; sh_ci[i0] = id1;
          sh_cv[i1] = v0; sh_ci[i1] = id0;
        }
      }
      __syncthreads();
    }
  }

  const Df2StepParams* sp = params ? params + row : nullptr;
  int32_t* qid = q_ids_out ? q_ids_out + (size_t)row * K : nullptr;
  float* qpr = q_probs_out ? q_probs_out + (size_t)row * K : nullptr;

  if (tid == 0) {
    int nv = 0;
    for (int j = 0; j < K; ++j) {
      if (sh_ci[j] >= 0 && isfinite(sh_cv[j])) {
        sh_cid[nv] = vocab_map ? vocab_map[sh_ci[j]] : sh_ci[j];
        sh_tv[nv] = sh_cv[j];
        ++nv;
      }
    }
    sh_nvalid = nv;
    sh_it = (sp && sp->inv_temp > 0.f) ? sp->inv_temp : 0.f;
  }
  __syncthreads();

  const int nvalid = sh_nvalid;
  if (nvalid == 0) {
    if (tid == 0) { out_ids[row] = 0; out_conf[row] = 0.f; }
    if (tid < K) {
      if (qid) qid[tid] = -1;
      if (qpr) qpr[tid] = 0.f;
    }
    return;
  }

  const float mx = sh_tv[0];
  const float it = sh_it;
  if (tid < nvalid) {
    sh_w[tid] = (it <= 0.f) ? expf(sh_tv[tid] - mx) : expf((sh_tv[tid] - mx) * it);
  }
  __syncthreads();

  if (tid != 0) return;

  if (it <= 0.f) {
    float sum = 0.f;
    for (int j = 0; j < nvalid; ++j) sum += sh_w[j];
    out_ids[row] = sh_cid[0];
    out_conf[row] = (sum > 0.f) ? (1.f / sum) : 0.f;
    for (int j = 0; j < K; ++j) {
      if (qid) qid[j] = (j == 0) ? sh_cid[0] : -1;
      if (qpr) qpr[j] = (j == 0) ? 1.f : 0.f;
    }
    return;
  }

  float sum_all = 0.f;
  for (int j = 0; j < nvalid; ++j) sum_all += sh_w[j];

  int keep = nvalid;
  if (sp->top_k > 0 && sp->top_k < keep) keep = sp->top_k;
  if (sp->min_p > 0.f) {
    const float thr = sh_w[0] * sp->min_p;
    int k2 = 0;
    while (k2 < keep && sh_w[k2] >= thr) ++k2;
    keep = k2 > 0 ? k2 : 1;
  }
  if (sp->top_p > 0.f && sp->top_p < 1.f && sum_all > 0.f) {
    const float target = sp->top_p * sum_all;
    float cum = 0.f;
    int k2 = 0;
    while (k2 < keep) { cum += sh_w[k2]; ++k2; if (cum >= target) break; }
    keep = k2 > 0 ? k2 : 1;
  }

  float sum_keep = 0.f;
  for (int j = 0; j < keep; ++j) sum_keep += sh_w[j];
  const float inv_keep = (sum_keep > 0.f) ? (1.f / sum_keep) : 1.f;
  const float u = sp->u[u_idx] * sum_keep;
  float cum = 0.f;
  int picked = keep - 1;
  bool found = false;
  for (int j = 0; j < K; ++j) {
    const float pr = (j < keep) ? (sh_w[j] * inv_keep) : 0.f;
    if (qid) qid[j] = (j < keep) ? sh_cid[j] : -1;
    if (qpr) qpr[j] = pr;
    if (j < keep && !found) {
      cum += sh_w[j];
      if (u <= cum) { picked = j; found = true; }
    }
  }
  out_ids[row] = sh_cid[picked];
  out_conf[row] = sh_w[0] * inv_keep;
}
}  // namespace

void copy_mixed(const bf16* x, bf16* out, int rows, int slot, cudaStream_t s) {
  copy_mixed_kernel<<<(rows * H + 255) / 256, 256, 0, s>>>(x, out, rows, slot); CUDA_CHECK(cudaGetLastError());
}
void contract_mean(const bf16* h, bf16* out, int rows, int slot, cudaStream_t s) {
  contract_mean_kernel<<<(rows * H + 255) / 256, 256, 0, s>>>(h, out, rows, slot); CUDA_CHECK(cudaGetLastError());
}
void copy_stream0(const bf16* h, bf16* out, int rows, int slot, cudaStream_t s) {
  copy_stream0_kernel<<<(rows * H + 255) / 256, 256, 0, s>>>(h, out, rows, slot); CUDA_CHECK(cudaGetLastError());
}
void norm(const bf16* x, const bf16* w, bf16* y, int rows, int width, float eps, cudaStream_t s, bool gemma) {
  if (gemma) norm_kernel<true><<<rows, 256, 0, s>>>(x, w, y, width, eps);
  else norm_kernel<false><<<rows, 256, 0, s>>>(x, w, y, width, eps);
  CUDA_CHECK(cudaGetLastError());
}
void rope(bf16* x, int rows, int heads, int64_t start, float theta, cudaStream_t s) {
  rope_kernel<<<(rows * heads * 64 + 255) / 256, 256, 0, s>>>(x, rows * heads * 64, heads, start, theta); CUDA_CHECK(cudaGetLastError());
}
void qkv_split_norm_rope(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                         int rows, int64_t start, const Df2StepParams* params, float eps, float theta, cudaStream_t s,
                         int head_dim, int rope_dim, bool gemma) {
  const int grid = rows * (Heads + KvHeads + 1);
  if (head_dim == 256 && rope_dim == 64 && gemma) {
    qkv_split_norm_rope_kernel<256, 64, true><<<grid, 256, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, rows, start, params, eps, theta);
  } else if (head_dim == 256 && rope_dim == 64 && !gemma) {
    qkv_split_norm_rope_kernel<256, 64, false><<<grid, 256, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, rows, start, params, eps, theta);
  } else if (head_dim == 128 && rope_dim == 128 && gemma) {
    qkv_split_norm_rope_kernel<128, 128, true><<<grid, 128, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, rows, start, params, eps, theta);
  } else {
    HIVE_CHECK(head_dim == 128 && rope_dim == 128, "df2::qkv_split_norm_rope unsupported head_dim/rope_dim");
    qkv_split_norm_rope_kernel<128, 128, false><<<grid, 128, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, rows, start, params, eps, theta);
  }
  CUDA_CHECK(cudaGetLastError());
}
void qkv_split_norm_rope_batch(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                               int S, int block_rows, const Df2BatchParams* params, float eps, float theta, cudaStream_t s,
                               int head_dim, int rope_dim, bool gemma) {
  const int grid = S * block_rows * (Heads + KvHeads + 1);
  if (head_dim == 256 && rope_dim == 64 && gemma) {
    qkv_split_norm_rope_batch_kernel<256, 64, true><<<grid, 256, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, S, block_rows, params, eps, theta);
  } else if (head_dim == 256 && rope_dim == 64 && !gemma) {
    qkv_split_norm_rope_batch_kernel<256, 64, false><<<grid, 256, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, S, block_rows, params, eps, theta);
  } else if (head_dim == 128 && rope_dim == 128 && gemma) {
    qkv_split_norm_rope_batch_kernel<128, 128, true><<<grid, 128, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, S, block_rows, params, eps, theta);
  } else {
    HIVE_CHECK(head_dim == 128 && rope_dim == 128, "df2::qkv_split_norm_rope_batch unsupported head_dim/rope_dim");
    qkv_split_norm_rope_batch_kernel<128, 128, false><<<grid, 128, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, S, block_rows, params, eps, theta);
  }
  CUDA_CHECK(cudaGetLastError());
}
void convolve(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int rows, int block_rows, int phase, cudaStream_t s) {
  conv_kernel<<<(rows * H + 255) / 256, 256, 0, s>>>(x, dynamic, base, y, rows * H, block_rows, phase); CUDA_CHECK(cudaGetLastError());
}
void silu_mul(const bf16* g, const bf16* u, bf16* out, int count, cudaStream_t s) {
  silu_kernel<<<(count + 255) / 256, 256, 0, s>>>(g, u, out, count); CUDA_CHECK(cudaGetLastError());
}
void silu_mul_gu(const bf16* gu, bf16* out, int rows, int inter, cudaStream_t s) {
  silu_gu_kernel<<<(rows * inter + 255) / 256, 256, 0, s>>>(gu, out, rows, inter); CUDA_CHECK(cudaGetLastError());
}
void mul_sigmoid_gate(bf16* x, const bf16* gate, int count, cudaStream_t s) {
  mul_sigmoid_gate_kernel<<<(count + 255) / 256, 256, 0, s>>>(x, gate, count); CUDA_CHECK(cudaGetLastError());
}
void clamp_bf16(bf16* x, int count, float limit, cudaStream_t s) {
  if (limit <= 0.f) return;
  clamp_bf16_kernel<<<(count + 255) / 256, 256, 0, s>>>(x, count, limit); CUDA_CHECK(cudaGetLastError());
}
void add_t1_residual(bf16* emb_blocks, const bf16* delta, int S, int block_rows, int width, cudaStream_t s) {
  add_t1_residual_kernel<<<(S * width + 255) / 256, 256, 0, s>>>(emb_blocks, delta, S, block_rows, width); CUDA_CHECK(cudaGetLastError());
}
void scale_embedding(const bf16* in, bf16* out, int count, float scale, cudaStream_t s) {
  scale_kernel<<<(count + 255) / 256, 256, 0, s>>>(in, out, count, scale); CUDA_CHECK(cudaGetLastError());
}
void cache_write(const bf16* in, bf16* out, int rows, int64_t start, int capacity, cudaStream_t s) {
  cache_kernel<<<(rows * 256 + 255) / 256, 256, 0, s>>>(in, out, rows * 256, start, capacity); CUDA_CHECK(cudaGetLastError());
}
void kv_norm_rope_cache(const bf16* kv, const bf16* k_norm, bf16* cache_k, bf16* cache_v,
                        int rows, int64_t start, int capacity, float eps, float theta, cudaStream_t s,
                        int head_dim, int rope_dim, bool gemma) {
  const int grid = rows * (KvHeads + 1);
  if (head_dim == 256 && rope_dim == 64 && gemma) {
    kv_norm_rope_cache_kernel<256, 64, true><<<grid, 256, 0, s>>>(kv, k_norm, cache_k, cache_v, rows, start, capacity, eps, theta);
  } else if (head_dim == 256 && rope_dim == 64 && !gemma) {
    kv_norm_rope_cache_kernel<256, 64, false><<<grid, 256, 0, s>>>(kv, k_norm, cache_k, cache_v, rows, start, capacity, eps, theta);
  } else if (head_dim == 128 && rope_dim == 128 && gemma) {
    kv_norm_rope_cache_kernel<128, 128, true><<<grid, 128, 0, s>>>(kv, k_norm, cache_k, cache_v, rows, start, capacity, eps, theta);
  } else {
    HIVE_CHECK(head_dim == 128 && rope_dim == 128, "df2::kv_norm_rope_cache unsupported head_dim/rope_dim");
    kv_norm_rope_cache_kernel<128, 128, false><<<grid, 128, 0, s>>>(kv, k_norm, cache_k, cache_v, rows, start, capacity, eps, theta);
  }
  CUDA_CHECK(cudaGetLastError());
}
size_t attention_bytes(int keys, int max_rows, int head_dim) {
  return (size_t)max_rows * Heads * ((keys + Tile - 1) / Tile) * (head_dim + 2) * sizeof(float);
}
void attention(const bf16* q, const bf16* bk, const bf16* bv, const bf16* ck, const bf16* cv, int rows, int64_t start,
               int capacity, int window, bool is_causal, float* partial, bf16* out, cudaStream_t s, int head_dim) {
  const int64_t first = window > 0 ? std::max<int64_t>(0, start - (window - 1))
                                   : std::max<int64_t>(0, start - (capacity - 8));
  const int context = (int)(start - first);
  const int parts = std::max(1, (context + rows + Tile - 1) / Tile);
  if (head_dim == 256) {
    attention_part_gqa<256><<<dim3(parts, KvHeads, rows), 256, 0, s>>>(q, bk, bv, ck, cv, nullptr, 0, rows, start, capacity, window, is_causal, parts, partial);
    CUDA_CHECK(cudaGetLastError());
    attention_merge<256><<<rows * Heads, 256, 0, s>>>(partial, parts, out);
  } else {
    attention_part_gqa<128><<<dim3(parts, KvHeads, rows), 256, 0, s>>>(q, bk, bv, ck, cv, nullptr, 0, rows, start, capacity, window, is_causal, parts, partial);
    CUDA_CHECK(cudaGetLastError());
    attention_merge<128><<<rows * Heads, 128, 0, s>>>(partial, parts, out);
  }
  CUDA_CHECK(cudaGetLastError());
}
void attention_indirect(const bf16* q, const bf16* bk, const bf16* bv, const Df2StepParams* params, int layer,
                        int rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t s, int head_dim) {
  if (head_dim == 256) {
    attention_part_gqa<256><<<dim3(parts_bucket, KvHeads, rows), 256, 0, s>>>(q, bk, bv, nullptr, nullptr, params, layer, rows, 0, 0, window, is_causal, parts_bucket, partial);
    CUDA_CHECK(cudaGetLastError());
    attention_merge<256><<<rows * Heads, 256, 0, s>>>(partial, parts_bucket, out);
  } else {
    attention_part_gqa<128><<<dim3(parts_bucket, KvHeads, rows), 256, 0, s>>>(q, bk, bv, nullptr, nullptr, params, layer, rows, 0, 0, window, is_causal, parts_bucket, partial);
    CUDA_CHECK(cudaGetLastError());
    attention_merge<128><<<rows * Heads, 128, 0, s>>>(partial, parts_bucket, out);
  }
  CUDA_CHECK(cudaGetLastError());
}
void attention_batch_indirect(const bf16* q, const bf16* bk, const bf16* bv, const Df2BatchParams* params, int layer,
                              int S, int block_rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t s, int head_dim) {
  if (head_dim == 256) {
    attention_part_gqa_batch<256><<<dim3(parts_bucket, KvHeads, S * block_rows), 256, 0, s>>>(q, bk, bv, params, layer, block_rows, window, is_causal, parts_bucket, partial);
    CUDA_CHECK(cudaGetLastError());
    attention_merge<256><<<S * block_rows * Heads, 256, 0, s>>>(partial, parts_bucket, out);
  } else {
    attention_part_gqa_batch<128><<<dim3(parts_bucket, KvHeads, S * block_rows), 256, 0, s>>>(q, bk, bv, params, layer, block_rows, window, is_causal, parts_bucket, partial);
    CUDA_CHECK(cudaGetLastError());
    attention_merge<128><<<S * block_rows * Heads, 128, 0, s>>>(partial, parts_bucket, out);
  }
  CUDA_CHECK(cudaGetLastError());
}
void logits_transform(float* logits, int count, float mul, float cap, cudaStream_t s) {
  if (mul == 1.f && cap <= 0.f) return;
  logits_kernel<<<(count + 255) / 256, 256, 0, s>>>(logits, count, mul, cap); CUDA_CHECK(cudaGetLastError());
}
// A 32K draft head needs more independent blocks at low batch sizes.
// Every partition must retain at least the global top 16 before merging.
int topk16_parts(int vocab) {
  const int width = vocab == 32768 ? 1024 : 4096;
  return std::max(1, (vocab + width - 1) / width);
}
void topk16(const float* logits, int rows, int vocab, float* part_val, int32_t* part_idx, int32_t* out_idx, cudaStream_t s) {
  const int parts = topk16_parts(vocab);
  HIVE_CHECK(parts <= 128, "df2::topk16 vocab too large");
  if (vocab == 32768)
    topk16_part_kernel<1024><<<dim3(parts, rows), 256, 0, s>>>(logits, vocab, parts, part_val, part_idx);
  else
    topk16_part_kernel<4096><<<dim3(parts, rows), 256, 0, s>>>(logits, vocab, parts, part_val, part_idx);
  CUDA_CHECK(cudaGetLastError());
  topk16_merge_kernel<<<rows, 256, 0, s>>>(part_val, part_idx, parts * 16, out_idx);
  CUDA_CHECK(cudaGetLastError());
}
void select_batch(const bf16* hidden, const bf16* pred, const bf16* succ, const float* logits,
                  const int32_t* candidates, const int32_t* vocab_map, int seqs, int rows_per_seq, int vocab_stride,
                  const int32_t* anchors, int32_t* ids, float* conf, cudaStream_t s,
                  const Df2StepParams* sample_params, int32_t* q_ids_out, float* q_probs_out) {
  selector_kernel<<<seqs, 512, 0, s>>>(hidden, pred, succ, logits, candidates, vocab_map, rows_per_seq, vocab_stride, anchors, ids, conf, sample_params, q_ids_out, q_probs_out);
  CUDA_CHECK(cudaGetLastError());
}
void sample_t1_sparse(const float* logits, const int32_t* candidates, const int32_t* vocab_map, int vocab_stride,
                      const Df2StepParams* sample_params, int32_t* id_out, float* conf_out,
                      int32_t* q_ids_out, float* q_probs_out, cudaStream_t s, int u_idx) {
  sample_t1_sparse_kernel<<<1, 1, 0, s>>>(logits, candidates, vocab_map, vocab_stride, sample_params, id_out, conf_out, q_ids_out, q_probs_out, u_idx);
  CUDA_CHECK(cudaGetLastError());
}
void sample_t1_sparse_batch(const float* logits, const int32_t* candidates, const int32_t* vocab_map, int rows, int vocab_stride,
                            const Df2StepParams* sample_params, int32_t* ids_out, float* conf_out,
                            int32_t* q_ids_out, float* q_probs_out, cudaStream_t s, int u_idx) {
  if (rows <= 0) return;
  sample_t1_sparse_kernel<<<rows, 1, 0, s>>>(logits, candidates, vocab_map, vocab_stride, sample_params, ids_out, conf_out, q_ids_out, q_probs_out, u_idx);
  CUDA_CHECK(cudaGetLastError());
}
void sample_sparse_1cta(const float* logits, int rows, int vocab, const int32_t* vocab_map,
                        const Df2StepParams* sample_params, int32_t* ids_out, float* conf_out,
                        int32_t* q_ids_out, float* q_probs_out, cudaStream_t s, int u_idx) {
  if (rows <= 0 || vocab <= 0) return;
  sample_sparse_1cta_kernel<<<rows, 512, 0, s>>>(logits, vocab, vocab_map, sample_params,
                                                 ids_out, conf_out, q_ids_out, q_probs_out, u_idx);
  CUDA_CHECK(cudaGetLastError());
}
void raw_confidence(const float* logits, const int32_t* ids, int rows, int vocab, float* out, cudaStream_t s) {
  confidence_kernel<<<rows, 256, 0, s>>>(logits, ids, vocab, out); CUDA_CHECK(cudaGetLastError());
}
}  // namespace hive::qwen::df2
