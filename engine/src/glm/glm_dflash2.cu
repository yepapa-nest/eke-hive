// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/glm/glm_dflash2.h"
#include "hive/warp_reduce.cuh"

#include <algorithm>

namespace hive::glm::df2 {
namespace {
constexpr int H = 4096, KV = 1024, Heads = 32, D = 128, Tile = 256;
__device__ float rounded(float x) { return bf2f(f2bf(x)); }

__global__ void contract_kernel(const bf16* h, bf16* out, int n, int slot) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * H) return;
  const int r = i / H, d = i % H;
  float v = 0;
  for (int c = 0; c < 4; ++c) v += bf2f(h[((size_t)r * 4 + c) * H + d]);
  out[(size_t)r * 5 * H + slot * H + d] = f2bf(v * .25f);
}
// Qwen3RMSNorm casts the normalized value to the input dtype BEFORE multiplying the weight.
__global__ void norm_kernel(const bf16* x, const bf16* w, bf16* y, int width, float eps) {
  __shared__ float red[8];
  const size_t base = (size_t)blockIdx.x * width;
  float sum = 0;
  for (int d = threadIdx.x; d < width; d += 256) { const float v = bf2f(x[base + d]); sum += v * v; }
  const float rs = rsqrtf(cu::block_allreduce<8>(sum, red, 0.f) / width + eps);
  for (int d = threadIdx.x; d < width; d += 256) y[base + d] = f2bf(rounded(bf2f(x[base + d]) * rs) * bf2f(w[d]));
}
// Split-half RoPE, with the same BF16 product and sum boundaries as the eager reference.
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
__global__ void conv_kernel(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int count, int phase) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int row = i / H, d = i % H, group = d / 16;
  float out = 0;
  for (int offset = 0; offset < 2; ++offset) {
    const float v = row >= offset ? bf2f(x[(size_t)(row - offset) * H + d]) : 0.f;
    const float b = bf2f(base[(phase * 2 + offset) * H + d]);
    const float k = bf2f(dynamic[(size_t)row * 1024 + phase * 512 + offset * 256 + group]);
    out = rounded(out + rounded(b * v));
    out = rounded(fmaf(k, v, out));
  }
  y[i] = f2bf(out);
}
__global__ void silu_kernel(const bf16* gate, const bf16* up, bf16* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) { const float v = bf2f(gate[i]); out[i] = f2bf(rounded(v / (1.f + expf(-v))) * bf2f(up[i])); }
}
__global__ void scale_kernel(const bf16* in, bf16* out, int count, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = f2bf(bf2f(in[i]) * scale);
}
__global__ void cache_kernel(const bf16* in, bf16* out, int count, int64_t start, int capacity) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[(size_t)((start + i / KV) % capacity) * KV + i % KV] = in[i];
}

// Each CTA computes one query head against a 256-key partition. FP32 softmax and accumulation;
// partitions are merged with their maxima and normalizers, so storage is independent of prompt length.
__global__ void attention_part(const bf16* q, const bf16* bk, const bf16* bv, const bf16* ck, const bf16* cv,
                               int rows, int64_t start, int64_t first, int context, int capacity, int window, int parts, float* partial) {
  __shared__ float score[Tile], red[4];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int row = blockIdx.z, h = blockIdx.y, kh = h / 4, part = blockIdx.x;
  const int keys = context + rows, begin = part * Tile;
  for (int j = warp; j < Tile; j += 4) {
    const int key = begin + j;
    const int64_t pos = key < context ? first + key : start + key - context;
    float dot = 0;
    if (key < keys && pos - (start + row) < window && (start + row) - pos < window) {
      const bf16* k = key < context ? ck + (size_t)(pos % capacity) * KV : bk + (size_t)(key - context) * KV;
      for (int d = lane; d < D; d += 32) dot = fmaf(bf2f(q[((size_t)row * Heads + h) * D + d]), bf2f(k[kh * D + d]), dot);
      dot = cu::warp_allreduce(dot) * 0.08838834764831845f;
    } else dot = -INFINITY;
    if (lane == 0) score[j] = dot;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int j = t; j < Tile; j += 128) mx = fmaxf(mx, score[j]);
  mx = cu::block_allreduce<4>(mx, red, -INFINITY, cu::Max{});
  float sum = 0;
  for (int j = t; j < Tile; j += 128) { const float p = mx == -INFINITY ? 0.f : expf(score[j] - mx); score[j] = p; sum += p; }
  sum = cu::block_allreduce<4>(sum, red, 0.f);
  float value = 0;
  for (int j = 0; j < Tile && begin + j < keys; ++j) {
    const int key = begin + j;
    const bf16* v = key < context ? cv + (size_t)((first + key) % capacity) * KV : bv + (size_t)(key - context) * KV;
    value = fmaf(score[j], bf2f(v[kh * D + t]), value);
  }
  float* dst = partial + (((size_t)row * Heads + h) * parts + part) * (D + 2);
  dst[t] = value;
  if (t == 0) { dst[D] = mx; dst[D + 1] = sum; }
}
__global__ void attention_merge(const float* partial, int parts, bf16* out) {
  const int d = threadIdx.x, head = blockIdx.x;
  const float* p = partial + (size_t)head * parts * (D + 2);
  float mx = -INFINITY;
  for (int s = 0; s < parts; ++s) mx = fmaxf(mx, p[s * (D + 2) + D]);
  float sum = 0, value = 0;
  for (int s = 0; s < parts; ++s) {
    const float scale = expf(p[s * (D + 2) + D] - mx);
    sum += scale * p[s * (D + 2) + D + 1];
    value = fmaf(scale, p[s * (D + 2) + d], value);
  }
  out[(size_t)head * D + d] = f2bf(value / sum);
}
__global__ void logits_kernel(float* logits, int count, float mul, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float v = rounded(rounded(logits[i]) * mul);
  if (cap > 0) v = rounded(rounded(tanhf(rounded(v / cap))) * cap);
  logits[i] = v;
}
// CandidateSelector is a greedy chain. Products, dot output, and score addition are BF16 in the reference.
// For tied scores, use the CUDA unsorted top-k order: values above the boundary by id, then boundary ties by id.
__global__ void selector_kernel(const bf16* hidden, const bf16* pred, const bf16* succ, const float* logits,
                                const int32_t* candidates, int rows, int vocab, int32_t anchor, int32_t* ids, float* conf) {
  __shared__ float scores[16];
  __shared__ int previous, order[16];
  const int t = threadIdx.x, lane = t % 32, candidate = t / 32;
  if (t == 0) previous = anchor;
  __syncthreads();
  for (int r = 0; r < rows; ++r) {
    const int id = candidates[r * 16 + candidate];
    float score = 0;
    for (int d = lane; d < 256; d += 32) {
      const float x = rounded(bf2f(pred[(size_t)previous * 256 + d]) * bf2f(hidden[r * 256 + d]));
      score = fmaf(x, bf2f(succ[(size_t)id * 256 + d]), score);
    }
    score = rounded(rounded(cu::warp_allreduce(score)) + logits[(size_t)r * vocab + id]);
    if (lane == 0) scores[candidate] = score;
    __syncthreads();
    if (t == 0) {
      float boundary = INFINITY;
      for (int j = 0; j < 16; ++j) { order[j] = j; boundary = fminf(boundary, logits[(size_t)r * vocab + candidates[r * 16 + j]]); }
      for (int i = 1; i < 16; ++i) {
        const int x = order[i], xid = candidates[r * 16 + x];
        const bool xtie = logits[(size_t)r * vocab + xid] == boundary;
        int j = i;
        while (j > 0) {
          const int yid = candidates[r * 16 + order[j - 1]];
          const bool ytie = logits[(size_t)r * vocab + yid] == boundary;
          if (ytie < xtie || (ytie == xtie && yid < xid)) break;
          order[j] = order[j - 1]; --j;
        }
        order[j] = x;
      }
      int best = order[0];
      for (int j = 1; j < 16; ++j) if (scores[order[j]] > scores[best]) best = order[j];
      float sum = 0;
      for (int j = 0; j < 16; ++j) sum += expf(scores[j] - scores[best]);
      previous = candidates[r * 16 + best]; ids[r] = previous; conf[r] = 1.f / sum;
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

void contract(const bf16* h, bf16* out, int rows, int slot, cudaStream_t s) {
  contract_kernel<<<(rows * H + 255) / 256, 256, 0, s>>>(h, out, rows, slot); CUDA_CHECK(cudaGetLastError());
}
void norm(const bf16* x, const bf16* w, bf16* y, int rows, int width, float eps, cudaStream_t s) {
  norm_kernel<<<rows, 256, 0, s>>>(x, w, y, width, eps); CUDA_CHECK(cudaGetLastError());
}
void rope(bf16* x, int rows, int heads, int64_t start, float theta, cudaStream_t s) {
  rope_kernel<<<(rows * heads * 64 + 255) / 256, 256, 0, s>>>(x, rows * heads * 64, heads, start, theta); CUDA_CHECK(cudaGetLastError());
}
void convolve(const bf16* x, const bf16* dynamic, const bf16* base, bf16* y, int rows, int phase, cudaStream_t s) {
  conv_kernel<<<(rows * H + 255) / 256, 256, 0, s>>>(x, dynamic, base, y, rows * H, phase); CUDA_CHECK(cudaGetLastError());
}
void silu_mul(const bf16* g, const bf16* u, bf16* out, int count, cudaStream_t s) {
  silu_kernel<<<(count + 255) / 256, 256, 0, s>>>(g, u, out, count); CUDA_CHECK(cudaGetLastError());
}
void scale_embedding(const bf16* in, bf16* out, int count, float scale, cudaStream_t s) {
  scale_kernel<<<(count + 255) / 256, 256, 0, s>>>(in, out, count, scale); CUDA_CHECK(cudaGetLastError());
}
void cache_write(const bf16* in, bf16* out, int rows, int64_t start, int capacity, cudaStream_t s) {
  cache_kernel<<<(rows * KV + 255) / 256, 256, 0, s>>>(in, out, rows * KV, start, capacity); CUDA_CHECK(cudaGetLastError());
}
size_t attention_bytes(int keys) { return (size_t)8 * Heads * ((keys + Tile - 1) / Tile) * (D + 2) * sizeof(float); }
void attention(const bf16* q, const bf16* bk, const bf16* bv, const bf16* ck, const bf16* cv, int rows, int64_t start,
               int capacity, int window, float* partial, bf16* out, cudaStream_t s) {
  const int64_t first = std::max<int64_t>(0, start - window + 1);
  const int context = (int)(start - first), parts = (context + rows + Tile - 1) / Tile;
  attention_part<<<dim3(parts, Heads, rows), 128, 0, s>>>(q, bk, bv, ck, cv, rows, start, first, context, capacity, window, parts, partial);
  CUDA_CHECK(cudaGetLastError());
  attention_merge<<<rows * Heads, 128, 0, s>>>(partial, parts, out); CUDA_CHECK(cudaGetLastError());
}
void logits_transform(float* logits, int count, float multiplier, float cap, cudaStream_t s) {
  logits_kernel<<<(count + 255) / 256, 256, 0, s>>>(logits, count, multiplier, cap); CUDA_CHECK(cudaGetLastError());
}
void select(const bf16* hidden, const bf16* pred, const bf16* succ, const float* logits, const int32_t* candidates,
            int rows, int vocab, int32_t anchor, int32_t* ids, float* confidence, cudaStream_t s) {
  selector_kernel<<<1, 512, 0, s>>>(hidden, pred, succ, logits, candidates, rows, vocab, anchor, ids, confidence); CUDA_CHECK(cudaGetLastError());
}
void raw_confidence(const float* logits, const int32_t* ids, int rows, int vocab, float* confidence, cudaStream_t s) {
  confidence_kernel<<<rows, 256, 0, s>>>(logits, ids, vocab, confidence); CUDA_CHECK(cudaGetLastError());
}
}  // namespace hive::glm::df2
