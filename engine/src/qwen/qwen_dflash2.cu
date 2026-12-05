// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/qwen/qwen_dflash2.h"
#include "hive/warp_reduce.cuh"

#include <algorithm>

namespace hive::qwen::df2 {
namespace {
constexpr int H = QwenDFlash2Config::hidden;        // 2048
constexpr int KV = QwenDFlash2Config::kv_dim;       // 256
constexpr int Heads = QwenDFlash2Config::heads;     // 16
constexpr int KvHeads = QwenDFlash2Config::kv_heads; // 2
constexpr int GqaRatio = Heads / KvHeads;           // 8
constexpr int D = QwenDFlash2Config::head_dim;      // 128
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

// Qwen3RMSNorm casts the normalized value to BF16 before multiplying weight.
__global__ void norm_kernel(const bf16* x, const bf16* w, bf16* y, int width, float eps) {
  __shared__ float red[8];
  const size_t base = (size_t)blockIdx.x * width;
  float sum = 0;
  for (int d = threadIdx.x; d < width; d += 256) { const float v = bf2f(x[base + d]); sum += v * v; }
  const float rs = rsqrtf(cu::block_allreduce<8>(sum, red, 0.f) / width + eps);
  for (int d = threadIdx.x; d < width; d += 256) y[base + d] = f2bf(rounded(bf2f(x[base + d]) * rs) * bf2f(w[d]));
}

// Split-half NeoX RoPE (full head_dim=128, 64 rotary pairs).
__global__ void rope_kernel(bf16* x, int count, int heads, int64_t start, float theta) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int pair = i % 64, head = i / 64;
  const size_t base = (size_t)head * D + pair;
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

// Fused QKV split + RMSNorm(q_norm/k_norm) + Split-Half NeoX RoPE in 1 launch (grid = rows * (Heads + KvHeads + 1), 128 threads).
__global__ void qkv_split_norm_rope_kernel(const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                           bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                                           int rows, int64_t start_arg, const Df2StepParams* params, float eps, float theta) {
  __shared__ float red[4];
  __shared__ float tmp[128];
  const int QKV = H + 2 * KV;
  const int blk = blockIdx.x, t = threadIdx.x;
  const int q_blocks = rows * Heads;
  const int k_blocks = rows * KvHeads;
  const int64_t start = params ? params->length : start_arg;
  if (blk < q_blocks) {
    const int r = blk / Heads, h = blk % Heads;
    const bf16* src = qkv + (size_t)r * QKV + h * D;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<4>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D + eps);
    tmp[t] = rounded(rounded(v * rs) * bf2f(q_norm[t]));
    __syncthreads();
    if (t < 64) {
      const float freq = 1.f / powf(theta, (float)t / 64.f);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b = tmp[t + 64];
      bf16* dst = q_out + ((size_t)r * Heads + h) * D;
      dst[t] = f2bf(rounded(a * cs) + rounded(-b * sn));
      dst[t + 64] = f2bf(rounded(b * cs) + rounded(a * sn));
    }
  } else if (blk < q_blocks + k_blocks) {
    const int kb = blk - q_blocks;
    const int r = kb / KvHeads, kh = kb % KvHeads;
    const bf16* src = qkv + (size_t)r * QKV + H + kh * D;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<4>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D + eps);
    tmp[t] = rounded(rounded(v * rs) * bf2f(k_norm[t]));
    __syncthreads();
    if (t < 64) {
      const float freq = 1.f / powf(theta, (float)t / 64.f);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b = tmp[t + 64];
      bf16* dst = k_out + ((size_t)r * KvHeads + kh) * D;
      dst[t] = f2bf(rounded(a * cs) + rounded(-b * sn));
      dst[t + 64] = f2bf(rounded(b * cs) + rounded(a * sn));
    }
  } else {
    const int r = blk - (q_blocks + k_blocks);
    const bf16* src = qkv + (size_t)r * QKV + H + KV;
    bf16* dst = v_out + (size_t)r * KV;
    dst[t] = src[t];
    dst[t + 128] = src[t + 128];
  }
}

// Batched QKV split + RMSNorm + RoPE for S sequences in 1 launch (grid = S * block_rows * (Heads + KvHeads + 1), block = 128).
__global__ void qkv_split_norm_rope_batch_kernel(const bf16* __restrict__ qkv, const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                                 bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                                                 int S, int block_rows, const Df2BatchParams* params, float eps, float theta) {
  __shared__ float red[4];
  __shared__ float tmp[128];
  const int QKV = H + 2 * KV;
  const int rows = S * block_rows;
  const int blk = blockIdx.x, t = threadIdx.x;
  const int q_blocks = rows * Heads;
  const int k_blocks = rows * KvHeads;
  if (blk < q_blocks) {
    const int row = blk / Heads, h = blk % Heads;
    const int b = row / block_rows, r = row % block_rows;
    const int64_t start = params->length[b];
    const bf16* src = qkv + (size_t)row * QKV + h * D;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<4>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D + eps);
    tmp[t] = rounded(rounded(v * rs) * bf2f(q_norm[t]));
    __syncthreads();
    if (t < 64) {
      const float freq = 1.f / powf(theta, (float)t / 64.f);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b2 = tmp[t + 64];
      bf16* dst = q_out + ((size_t)row * Heads + h) * D;
      dst[t] = f2bf(rounded(a * cs) + rounded(-b2 * sn));
      dst[t + 64] = f2bf(rounded(b2 * cs) + rounded(a * sn));
    }
  } else if (blk < q_blocks + k_blocks) {
    const int kb = blk - q_blocks;
    const int row = kb / KvHeads, kh = kb % KvHeads;
    const int b = row / block_rows, r = row % block_rows;
    const int64_t start = params->length[b];
    const bf16* src = qkv + (size_t)row * QKV + H + kh * D;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<4>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D + eps);
    tmp[t] = rounded(rounded(v * rs) * bf2f(k_norm[t]));
    __syncthreads();
    if (t < 64) {
      const float freq = 1.f / powf(theta, (float)t / 64.f);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b2 = tmp[t + 64];
      bf16* dst = k_out + ((size_t)row * KvHeads + kh) * D;
      dst[t] = f2bf(rounded(a * cs) + rounded(-b2 * sn));
      dst[t + 64] = f2bf(rounded(b2 * cs) + rounded(a * sn));
    }
  } else {
    const int row = blk - (q_blocks + k_blocks);
    const bf16* src = qkv + (size_t)row * QKV + H + KV;
    bf16* dst = v_out + (size_t)row * KV;
    dst[t] = src[t];
    dst[t + 128] = src[t + 128];
  }
}

// Fused KV append: k_norm + RoPE + ring-buffer write for K, plus ring-buffer write for V, in 1 launch.
// Grid = rows * (KvHeads + 1), block = 128.
__global__ void kv_norm_rope_cache_kernel(const bf16* __restrict__ kv, const bf16* __restrict__ k_norm,
                                          bf16* __restrict__ cache_k, bf16* __restrict__ cache_v,
                                          int rows, int64_t start, int capacity, float eps, float theta) {
  __shared__ float red[4];
  __shared__ float tmp[128];
  const int blk = blockIdx.x, t = threadIdx.x;
  const int k_blocks = rows * KvHeads;
  if (blk < k_blocks) {
    const int r = blk / KvHeads, kh = blk % KvHeads;
    const bf16* src = kv + (size_t)r * (2 * KV) + kh * D;
    const float v = bf2f(src[t]);
    const float sum = cu::block_allreduce<4>(v * v, red, 0.f);
    const float rs = rsqrtf(sum / D + eps);
    tmp[t] = rounded(rounded(v * rs) * bf2f(k_norm[t]));
    __syncthreads();
    if (t < 64) {
      const float freq = 1.f / powf(theta, (float)t / 64.f);
      const float ang = (float)(start + r) * freq;
      const float cs = rounded(cosf(ang)), sn = rounded(sinf(ang));
      const float a = tmp[t], b = tmp[t + 64];
      const int64_t slot = (start + r) % capacity;
      bf16* dst = cache_k + ((size_t)slot * KvHeads + kh) * D;
      dst[t] = f2bf(rounded(a * cs) + rounded(-b * sn));
      dst[t + 64] = f2bf(rounded(b * cs) + rounded(a * sn));
    }
  } else {
    const int r = blk - k_blocks;
    const int64_t slot = (start + r) % capacity;
    const bf16* src = kv + (size_t)r * (2 * KV) + KV;
    bf16* dst = cache_v + (size_t)slot * KV;
    dst[t] = src[t];
    dst[t + 128] = src[t + 128];
  }
}

__global__ void scale_kernel(const bf16* in, bf16* out, int count, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = f2bf(bf2f(in[i]) * scale);
}

__global__ void cache_kernel(const bf16* in, bf16* out, int count, int64_t start, int capacity) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[(size_t)((start + i / KV) % capacity) * KV + i % KV] = in[i];
}

// GQA-shared online-softmax FlashAttention partition: 1 CTA = 1 KV head x 1 row x all 8 GQA query heads (256 threads = 8 warps).
// Vectorized uint4 cooperative load of 16-key K/V tiles into shared memory cuts global K/V traffic 8x vs per-head blocks.
__global__ void __launch_bounds__(256) attention_part_gqa(
    const bf16* __restrict__ q, const bf16* __restrict__ bk, const bf16* __restrict__ bv,
    const bf16* __restrict__ ck_arg, const bf16* __restrict__ cv_arg,
    const Df2StepParams* __restrict__ params, int layer,
    int rows, int64_t start_arg, int capacity_arg, int window, bool is_causal,
    int parts, float* __restrict__ partial) {
  __shared__ bf16 sk[16][136];
  __shared__ bf16 sv[16][136];
  const int part = blockIdx.x, kh = blockIdx.y, row = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kh * GqaRatio + warp;

  const int64_t start = params ? params->length : start_arg;
  const int capacity = params ? params->capacity : capacity_arg;
  const bf16* ck = params ? params->ck[layer] : ck_arg;
  const bf16* cv = params ? params->cv[layer] : cv_arg;
  const int64_t first = max((int64_t)0, start - (int64_t)(window - 1));
  const int context = (int)(start - first);
  const int keys = context + rows;
  const int begin = part * Tile;
  const int end = min(keys, begin + Tile);

  float* dst = partial + (((size_t)row * Heads + h) * parts + part) * (D + 2);
  if (begin >= keys) {
    dst[lane * 4 + 0] = 0.f; dst[lane * 4 + 1] = 0.f; dst[lane * 4 + 2] = 0.f; dst[lane * 4 + 3] = 0.f;
    if (lane == 0) { dst[D] = -INFINITY; dst[D + 1] = 0.f; }
    return;
  }

  const bf16* qp = q + ((size_t)row * Heads + h) * D + lane * 4;
  const float q0 = bf2f(qp[0]), q1 = bf2f(qp[1]), q2 = bf2f(qp[2]), q3 = bf2f(qp[3]);
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  float mx = -INFINITY, sum = 0.f;

  const int64_t qpos = start + row;
  const int kk_load = tid >> 4;
  const int g_load = tid & 15;

  for (int base = begin; base < end; base += 16) {
    const int n_tile = min(16, end - base);
    if (kk_load < n_tile) {
      const int key = base + kk_load;
      const bf16* src_k = key < context ? ck + (size_t)((first + key) % capacity) * KV + kh * D
                                        : bk + (size_t)(key - context) * KV + kh * D;
      const bf16* src_v = key < context ? cv + (size_t)((first + key) % capacity) * KV + kh * D
                                        : bv + (size_t)(key - context) * KV + kh * D;
      *reinterpret_cast<uint4*>(&sk[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_k + g_load * 8);
      *reinterpret_cast<uint4*>(&sv[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_v + g_load * 8);
    }
    __syncthreads();

    for (int kk = 0; kk < n_tile; ++kk) {
      const int key = base + kk;
      const int64_t pos = key < context ? first + key : start + key - context;
      const bool visible = (qpos - pos) < window && (is_causal ? (pos <= qpos) : ((pos - qpos) < window));
      if (!visible) continue;
      const bf16* kp = &sk[kk][lane * 4];
      float dot = fmaf(q0, bf2f(kp[0]), fmaf(q1, bf2f(kp[1]), fmaf(q2, bf2f(kp[2]), q3 * bf2f(kp[3]))));
      dot = cu::warp_allreduce(dot) * 0.08838834764831845f;
      const float m_new = fmaxf(mx, dot);
      const float alpha = mx == -INFINITY ? 0.f : expf(mx - m_new);
      const float p = expf(dot - m_new);
      sum = sum * alpha + p;
      mx = m_new;
      const bf16* vp = &sv[kk][lane * 4];
      acc0 = fmaf(p, bf2f(vp[0]), acc0 * alpha);
      acc1 = fmaf(p, bf2f(vp[1]), acc1 * alpha);
      acc2 = fmaf(p, bf2f(vp[2]), acc2 * alpha);
      acc3 = fmaf(p, bf2f(vp[3]), acc3 * alpha);
    }
    __syncthreads();
  }

  dst[lane * 4 + 0] = acc0;
  dst[lane * 4 + 1] = acc1;
  dst[lane * 4 + 2] = acc2;
  dst[lane * 4 + 3] = acc3;
  if (lane == 0) { dst[D] = mx; dst[D + 1] = sum; }
}

// Batched GQA online-softmax FlashAttention partition across S sequences in 1 launch (grid = (parts, KvHeads, S * block_rows)).
__global__ void __launch_bounds__(256) attention_part_gqa_batch(
    const bf16* __restrict__ q, const bf16* __restrict__ bk, const bf16* __restrict__ bv,
    const Df2BatchParams* __restrict__ params, int layer,
    int block_rows, int window, bool is_causal,
    int parts, float* __restrict__ partial) {
  __shared__ bf16 sk[16][136];
  __shared__ bf16 sv[16][136];
  const int part = blockIdx.x, kh = blockIdx.y, global_row = blockIdx.z;
  const int b = global_row / block_rows, row = global_row % block_rows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kh * GqaRatio + warp;

  const int64_t start = params->length[b];
  const int capacity = params->capacity[b];
  const bf16* ck = params->ck[b][layer];
  const bf16* cv = params->cv[b][layer];
  const bf16* bkb = bk + (size_t)b * block_rows * KV;
  const bf16* bvb = bv + (size_t)b * block_rows * KV;
  const int64_t first = max((int64_t)0, start - (int64_t)(window - 1));
  const int context = (int)(start - first);
  const int keys = context + block_rows;
  const int begin = part * Tile;
  const int end = min(keys, begin + Tile);

  float* dst = partial + (((size_t)global_row * Heads + h) * parts + part) * (D + 2);
  if (begin >= keys) {
    dst[lane * 4 + 0] = 0.f; dst[lane * 4 + 1] = 0.f; dst[lane * 4 + 2] = 0.f; dst[lane * 4 + 3] = 0.f;
    if (lane == 0) { dst[D] = -INFINITY; dst[D + 1] = 0.f; }
    return;
  }

  const bf16* qp = q + ((size_t)global_row * Heads + h) * D + lane * 4;
  const float q0 = bf2f(qp[0]), q1 = bf2f(qp[1]), q2 = bf2f(qp[2]), q3 = bf2f(qp[3]);
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  float mx = -INFINITY, sum = 0.f;

  const int64_t qpos = start + row;
  const int kk_load = tid >> 4;
  const int g_load = tid & 15;

  for (int base = begin; base < end; base += 16) {
    const int n_tile = min(16, end - base);
    if (kk_load < n_tile) {
      const int key = base + kk_load;
      const bf16* src_k = key < context ? ck + (size_t)((first + key) % capacity) * KV + kh * D
                                        : bkb + (size_t)(key - context) * KV + kh * D;
      const bf16* src_v = key < context ? cv + (size_t)((first + key) % capacity) * KV + kh * D
                                        : bvb + (size_t)(key - context) * KV + kh * D;
      *reinterpret_cast<uint4*>(&sk[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_k + g_load * 8);
      *reinterpret_cast<uint4*>(&sv[kk_load][g_load * 8]) = *reinterpret_cast<const uint4*>(src_v + g_load * 8);
    }
    __syncthreads();

    for (int kk = 0; kk < n_tile; ++kk) {
      const int key = base + kk;
      const int64_t pos = key < context ? first + key : start + key - context;
      const bool visible = (qpos - pos) < window && (is_causal ? (pos <= qpos) : ((pos - qpos) < window));
      if (!visible) continue;
      const bf16* kp = &sk[kk][lane * 4];
      float dot = fmaf(q0, bf2f(kp[0]), fmaf(q1, bf2f(kp[1]), fmaf(q2, bf2f(kp[2]), q3 * bf2f(kp[3]))));
      dot = cu::warp_allreduce(dot) * 0.08838834764831845f;
      const float m_new = fmaxf(mx, dot);
      const float alpha = mx == -INFINITY ? 0.f : expf(mx - m_new);
      const float p = expf(dot - m_new);
      sum = sum * alpha + p;
      mx = m_new;
      const bf16* vp = &sv[kk][lane * 4];
      acc0 = fmaf(p, bf2f(vp[0]), acc0 * alpha);
      acc1 = fmaf(p, bf2f(vp[1]), acc1 * alpha);
      acc2 = fmaf(p, bf2f(vp[2]), acc2 * alpha);
      acc3 = fmaf(p, bf2f(vp[3]), acc3 * alpha);
    }
    __syncthreads();
  }

  dst[lane * 4 + 0] = acc0;
  dst[lane * 4 + 1] = acc1;
  dst[lane * 4 + 2] = acc2;
  dst[lane * 4 + 3] = acc3;
  if (lane == 0) { dst[D] = mx; dst[D + 1] = sum; }
}

__global__ void attention_merge(const float* partial, int parts, bf16* out) {
  const int d = threadIdx.x, head = blockIdx.x;
  const float* p = partial + (size_t)head * parts * (D + 2);
  float mx = -INFINITY;
  for (int s = 0; s < parts; ++s) mx = fmaxf(mx, p[s * (D + 2) + D]);
  float sum = 0, value = 0;
  for (int s = 0; s < parts; ++s) {
    const float pm = p[s * (D + 2) + D];
    if (pm == -INFINITY) continue;
    const float scale = expf(pm - mx);
    sum += scale * p[s * (D + 2) + D + 1];
    value = fmaf(scale, p[s * (D + 2) + d], value);
  }
  out[(size_t)head * D + d] = f2bf(sum > 0.f ? value / sum : 0.f);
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
}

__global__ void topk16_part_kernel(const float* __restrict__ logits, int vocab, int parts,
                                   float* __restrict__ part_val, int32_t* __restrict__ part_idx) {
  __shared__ float sv[8];
  __shared__ int si[8];
  const int part = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int begin = part * 4096;
  const int end = min(vocab, begin + 4096);
  const float* src = logits + (size_t)row * vocab;
  float rv[16];
  int ri[16];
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
        const float u = sample_params->u[r] * sum_keep;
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

__global__ void confidence_kernel(const float* logits, const int32_t* ids, int vocab, float* out) {
  __shared__ float red[8];
  const float* row = logits + (size_t)blockIdx.x * vocab;
  const float mx = row[ids[blockIdx.x]];
  float sum = 0;
  for (int j = threadIdx.x; j < vocab; j += 256) sum += expf(row[j] - mx);
  sum = cu::block_allreduce<8>(sum, red, 0.f);
  if (threadIdx.x == 0) out[blockIdx.x] = 1.f / sum;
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
void norm(const bf16* x, const bf16* w, bf16* y, int rows, int width, float eps, cudaStream_t s) {
  norm_kernel<<<rows, 256, 0, s>>>(x, w, y, width, eps); CUDA_CHECK(cudaGetLastError());
}
void rope(bf16* x, int rows, int heads, int64_t start, float theta, cudaStream_t s) {
  rope_kernel<<<(rows * heads * 64 + 255) / 256, 256, 0, s>>>(x, rows * heads * 64, heads, start, theta); CUDA_CHECK(cudaGetLastError());
}
void qkv_split_norm_rope(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                         int rows, int64_t start, const Df2StepParams* params, float eps, float theta, cudaStream_t s) {
  qkv_split_norm_rope_kernel<<<rows * (Heads + KvHeads + 1), 128, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, rows, start, params, eps, theta);
  CUDA_CHECK(cudaGetLastError());
}
void qkv_split_norm_rope_batch(const bf16* qkv, const bf16* q_norm, const bf16* k_norm, bf16* q_out, bf16* k_out, bf16* v_out,
                               int S, int block_rows, const Df2BatchParams* params, float eps, float theta, cudaStream_t s) {
  qkv_split_norm_rope_batch_kernel<<<S * block_rows * (Heads + KvHeads + 1), 128, 0, s>>>(qkv, q_norm, k_norm, q_out, k_out, v_out, S, block_rows, params, eps, theta);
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
void scale_embedding(const bf16* in, bf16* out, int count, float scale, cudaStream_t s) {
  scale_kernel<<<(count + 255) / 256, 256, 0, s>>>(in, out, count, scale); CUDA_CHECK(cudaGetLastError());
}
void cache_write(const bf16* in, bf16* out, int rows, int64_t start, int capacity, cudaStream_t s) {
  cache_kernel<<<(rows * KV + 255) / 256, 256, 0, s>>>(in, out, rows * KV, start, capacity); CUDA_CHECK(cudaGetLastError());
}
void kv_norm_rope_cache(const bf16* kv, const bf16* k_norm, bf16* cache_k, bf16* cache_v,
                        int rows, int64_t start, int capacity, float eps, float theta, cudaStream_t s) {
  kv_norm_rope_cache_kernel<<<rows * (KvHeads + 1), 128, 0, s>>>(kv, k_norm, cache_k, cache_v, rows, start, capacity, eps, theta);
  CUDA_CHECK(cudaGetLastError());
}
size_t attention_bytes(int keys, int max_rows) {
  return (size_t)max_rows * Heads * ((keys + Tile - 1) / Tile) * (D + 2) * sizeof(float);
}
void attention(const bf16* q, const bf16* bk, const bf16* bv, const bf16* ck, const bf16* cv, int rows, int64_t start,
               int capacity, int window, bool is_causal, float* partial, bf16* out, cudaStream_t s) {
  const int64_t first = std::max<int64_t>(0, start - (window - 1));
  const int context = (int)(start - first);
  const int parts = std::max(1, (context + rows + Tile - 1) / Tile);
  attention_part_gqa<<<dim3(parts, KvHeads, rows), 256, 0, s>>>(q, bk, bv, ck, cv, nullptr, 0, rows, start, capacity, window, is_causal, parts, partial);
  CUDA_CHECK(cudaGetLastError());
  attention_merge<<<rows * Heads, D, 0, s>>>(partial, parts, out);
  CUDA_CHECK(cudaGetLastError());
}
void attention_indirect(const bf16* q, const bf16* bk, const bf16* bv, const Df2StepParams* params, int layer,
                        int rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t s) {
  attention_part_gqa<<<dim3(parts_bucket, KvHeads, rows), 256, 0, s>>>(q, bk, bv, nullptr, nullptr, params, layer, rows, 0, 0, window, is_causal, parts_bucket, partial);
  CUDA_CHECK(cudaGetLastError());
  attention_merge<<<rows * Heads, D, 0, s>>>(partial, parts_bucket, out);
  CUDA_CHECK(cudaGetLastError());
}
void attention_batch_indirect(const bf16* q, const bf16* bk, const bf16* bv, const Df2BatchParams* params, int layer,
                              int S, int block_rows, int parts_bucket, int window, bool is_causal, float* partial, bf16* out, cudaStream_t s) {
  attention_part_gqa_batch<<<dim3(parts_bucket, KvHeads, S * block_rows), 256, 0, s>>>(q, bk, bv, params, layer, block_rows, window, is_causal, parts_bucket, partial);
  CUDA_CHECK(cudaGetLastError());
  attention_merge<<<S * block_rows * Heads, D, 0, s>>>(partial, parts_bucket, out);
  CUDA_CHECK(cudaGetLastError());
}
void logits_transform(float* logits, int count, float mul, float cap, cudaStream_t s) {
  if (mul == 1.f && cap <= 0.f) return;
  logits_kernel<<<(count + 255) / 256, 256, 0, s>>>(logits, count, mul, cap); CUDA_CHECK(cudaGetLastError());
}
int topk16_parts(int vocab) { return std::max(1, (vocab + 4095) / 4096); }
void topk16(const float* logits, int rows, int vocab, float* part_val, int32_t* part_idx, int32_t* out_idx, cudaStream_t s) {
  const int parts = topk16_parts(vocab);
  HIVE_CHECK(parts <= 128, "df2::topk16 vocab too large");
  topk16_part_kernel<<<dim3(parts, rows), 256, 0, s>>>(logits, vocab, parts, part_val, part_idx);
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
void raw_confidence(const float* logits, const int32_t* ids, int rows, int vocab, float* out, cudaStream_t s) {
  confidence_kernel<<<rows, 256, 0, s>>>(logits, ids, vocab, out); CUDA_CHECK(cudaGetLastError());
}
}  // namespace hive::qwen::df2
