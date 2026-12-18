// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Pixtral 30-layer Vision Encoder for Mistral Large 5.
#include "hive/ml5/ml5_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "hive/ckpt_quant.h"
#include "hive/cublas_ops.h"
#include "hive/kernels.h"
#include "hive/ml5/ml5_kernels.h"

namespace hive::ml5 {

namespace {

// 2D RoPE on Pixtral Q/K [N, H, hd] (hd=128):
//   freqs = 1 / theta^(2k/hd) for k=0..63; even k -> height (32 freqs), odd k -> width (32 freqs).
//   Complex adjacent pairs (2*i, 2*i+1) rotated by freqs_h[i] for i<32 and freqs_w[i-32] for i>=32.
__global__ void pixtral_rope2d_k(bf16* __restrict__ q, bf16* __restrict__ k,
                                 int N, int gh, int gw, int n_heads, int hd, float theta) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int pair = threadIdx.x;  // 0..hd/2 - 1 (0..63)
  if (p >= N || pair >= hd / 2) return;
  const int y = p / gw;
  const int x = p % gw;
  const int half = hd / 4;  // 32
  const bool is_h = (pair < half);
  const int k_idx = is_h ? (2 * pair) : (2 * (pair - half) + 1);
  const float freq = 1.0f / powf(theta, (float)(2 * k_idx) / (float)hd);
  const float ang = (is_h ? (float)y : (float)x) * freq;
  const float cs = cosf(ang);
  const float sn = sinf(ang);

  const int64_t base = ((int64_t)p * n_heads + h) * hd + 2 * pair;
  const float q0 = bf2f(q[base]), q1 = bf2f(q[base + 1]);
  q[base] = f2bf(q0 * cs - q1 * sn);
  q[base + 1] = f2bf(q0 * sn + q1 * cs);

  const float k0 = bf2f(k[base]), k1 = bf2f(k[base + 1]);
  k[base] = f2bf(k0 * cs - k1 * sn);
  k[base + 1] = f2bf(k0 * sn + k1 * cs);
}

// Tiled Shared-Memory FlashAttention for Pixtral ViT (hd == 128):
//   Block = 256 threads = 8 warps (BR = 8 queries per CTA, 1 query per warp, 4 dims per lane).
//   Co-loads BC = 32 keys & values into 16 KiB SMEM via coalesced uint2 loads (8x global KV reuse).
__global__ void __launch_bounds__(256)
pixtral_flash_attn_k(const bf16* __restrict__ q, const bf16* __restrict__ k,
                     const bf16* __restrict__ v, int N, int n_heads,
                     float scale, bf16* __restrict__ out) {
  constexpr int HD = 128;
  constexpr int BR = 8;
  constexpr int BC = 32;

  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int p = blockIdx.x * BR + warp;
  const int64_t row_stride = (int64_t)n_heads * HD;
  const int64_t h_off = (int64_t)h * HD;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (p < N) {
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + (int64_t)p * row_stride + h_off + lane * 4));
    q0 = __uint_as_float(qv.x << 16) * scale;
    q1 = __uint_as_float(qv.x & 0xFFFF0000u) * scale;
    q2 = __uint_as_float(qv.y << 16) * scale;
    q3 = __uint_as_float(qv.y & 0xFFFF0000u) * scale;
  }

  __shared__ uint2 sK[BC][32];  // 32 * 32 * 8B = 8 KiB (32 rows x 128 bf16)
  __shared__ uint2 sV[BC][32];  // 8 KiB

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int j0 = 0; j0 < N; j0 += BC) {
    // 8 warps collaboratively load 32 rows (4 rows per warp, 1 uint2 per lane = 128 bf16 per row)
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r = step * 8 + warp;
      const int j = j0 + r;
      if (j < N) {
        const int64_t base = (int64_t)j * row_stride + h_off + lane * 4;
        sK[r][lane] = __ldg(reinterpret_cast<const uint2*>(k + base));
        sV[r][lane] = __ldg(reinterpret_cast<const uint2*>(v + base));
      } else {
        sK[r][lane] = make_uint2(0u, 0u);
        sV[r][lane] = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    if (p < N) {
      const int j_lim = min(BC, N - j0);
      for (int r = 0; r < j_lim; ++r) {
        const uint2 kv = sK[r][lane];
        const float k0 = __uint_as_float(kv.x << 16);
        const float k1 = __uint_as_float(kv.x & 0xFFFF0000u);
        const float k2 = __uint_as_float(kv.y << 16);
        const float k3 = __uint_as_float(kv.y & 0xFFFF0000u);
        float s = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);

        const float new_max = fmaxf(m_max, s);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        const float w = expf(s - new_max);
        l_sum = fmaf(l_sum, alpha, w);

        const uint2 vv = sV[r][lane];
        o0 = fmaf(o0, alpha, w * __uint_as_float(vv.x << 16));
        o1 = fmaf(o1, alpha, w * __uint_as_float(vv.x & 0xFFFF0000u));
        o2 = fmaf(o2, alpha, w * __uint_as_float(vv.y << 16));
        o3 = fmaf(o3, alpha, w * __uint_as_float(vv.y & 0xFFFF0000u));
        m_max = new_max;
      }
    }
    __syncthreads();
  }

  if (p < N) {
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    bf16* op = out + (int64_t)p * row_stride + h_off + lane * 4;
    op[0] = f2bf(o0 * inv);
    op[1] = f2bf(o1 * inv);
    op[2] = f2bf(o2 * inv);
    op[3] = f2bf(o3 * inv);
  }
}

// General fallback for non-128 head_dim.
__global__ void pixtral_attn_k(const bf16* __restrict__ q, const bf16* __restrict__ k,
                               const bf16* __restrict__ v, int N, int n_heads, int hd,
                               float scale, bf16* __restrict__ out) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..127
  const int warp = d >> 5;
  const int lane = d & 31;

  const float qv = bf2f(q[((int64_t)p * n_heads + h) * hd + d]) * scale;
  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc = 0.0f;
  __shared__ float wdot[4];

  for (int j = 0; j < N; ++j) {
    const int64_t kbase = ((int64_t)j * n_heads + h) * hd + d;
    float dot = qv * bf2f(k[kbase]);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) wdot[warp] = dot;
    __syncthreads();
    const float s = wdot[0] + wdot[1] + wdot[2] + wdot[3];
    const float new_max = fmaxf(m_max, s);
    const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
    const float w = expf(s - new_max);
    l_sum = fmaf(l_sum, alpha, w);
    acc = fmaf(acc, alpha, w * bf2f(v[kbase]));
    m_max = new_max;
    __syncthreads();
  }
  const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  out[((int64_t)p * n_heads + h) * hd + d] = f2bf(acc * inv);
}

__global__ void swiglu_k(const bf16* __restrict__ g, const bf16* __restrict__ u,
                         bf16* __restrict__ out, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gv = bf2f(g[i]);
  const float sg = gv / (1.0f + expf(-gv));
  out[i] = f2bf(sg * bf2f(u[i]));
}

// Pixtral PatchMerger permute (matches F.unfold channel-first order):
//   Input x: [gh * gw, H], Output y: [(gh/2) * (gw/2), H * 4]
//   y[by * (gw/2) + bx, c * 4 + dy * 2 + dx] = x[(by * 2 + dy) * gw + (bx * 2 + dx), c]
__global__ void pixtral_patch_merge_permute_k(const bf16* __restrict__ x, int gh, int gw, int H,
                                              bf16* __restrict__ out) {
  const int mh = gh / 2;
  const int mw = gw / 2;
  const int64_t total = (int64_t)mh * mw * H * 4;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int out_w = H * 4;
  const int p = (int)(idx / out_w);
  const int col = (int)(idx % out_w);
  const int by = p / mw;
  const int bx = p % mw;
  const int c = col >> 2;
  const int sub = col & 3;
  const int dy = sub >> 1;
  const int dx = sub & 1;
  const int src_p = (by * 2 + dy) * gw + (bx * 2 + dx);
  out[idx] = x[(int64_t)src_p * H + c];
}

__global__ void gelu_k(bf16* __restrict__ x, int64_t n, bool tanh_approx) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = bf2f(x[i]);
  float r;
  if (tanh_approx) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    r = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
  } else {
    r = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  }
  x[i] = f2bf(r);
}

}  // namespace

void* Ml5Vision::alloc_dev(size_t bytes) {
  const size_t aligned = (bytes + 255u) & ~size_t(255u);
  constexpr size_t kSlab = 256ull << 20;
  if (slabs_.empty() || slab_pos_ + aligned > slabs_.back().n) {
    slabs_.emplace_back();
    slabs_.back().alloc(std::max(kSlab, aligned));
    slab_pos_ = 0;
  }
  uint8_t* p = static_cast<uint8_t*>(slabs_.back().p) + slab_pos_;
  slab_pos_ += aligned;
  return p;
}

bf16* Ml5Vision::upload_bf16(const std::string& name) {
  const TensorInfo& t = model_.ckpt().get(name);
  const size_t n = (size_t)t.numel();
  std::vector<bf16> host(n);
  if (t.dtype == "BF16") {
    std::memcpy(host.data(), t.data, n * 2);
  } else if (t.dtype == "F32") {
    const float* src = reinterpret_cast<const float*>(t.data);
    uint16_t* dst = reinterpret_cast<uint16_t*>(host.data());
    for (size_t i = 0; i < n; ++i) dst[i] = ckq::f32_bf16(src[i]);
  } else {
    throw std::runtime_error("Unsupported vision tensor dtype: " + t.dtype);
  }
  bf16* d = static_cast<bf16*>(alloc_dev(n * 2));
  CUDA_CHECK(cudaMemcpy(d, host.data(), n * 2, cudaMemcpyHostToDevice));
  return d;
}

Ml5Vision::Ml5Vision(Ml5Model& model) : model_(model) {
  const auto& c = model.cfg();
  H_ = c.vis_hidden_size;
  I_ = c.vis_intermediate_size;
  n_layers_ = c.vis_num_layers;
  n_heads_ = c.vis_num_heads;
  hd_ = H_ / n_heads_;
  merge_ = c.vis_spatial_merge_size;
  text_dim_ = c.dim;
  eps_ = c.norm_eps;
  rope_theta_ = c.vis_rope_theta;
  gelu_tanh_ = c.vis_gelu_tanh;

  auto& ck = model_.ckpt();
  const std::string vp = ck.has("vision_encoder.patch_conv.weight") ? "" : "mm_embeddings.";
  patch_conv_w_ = upload_bf16(vp + "vision_encoder.patch_conv.weight");
  ln_pre_w_ = upload_bf16(vp + "vision_encoder.ln_pre.weight");

  layers_.resize(n_layers_);
  for (int i = 0; i < n_layers_; ++i) {
    const std::string lp = vp + "vision_encoder.transformer.layers." + std::to_string(i);
    layers_[i].attn_norm = upload_bf16(lp + ".attention_norm.weight");
    layers_[i].wq = upload_bf16(lp + ".attention.wq.weight");
    layers_[i].wk = upload_bf16(lp + ".attention.wk.weight");
    layers_[i].wv = upload_bf16(lp + ".attention.wv.weight");
    layers_[i].wo = upload_bf16(lp + ".attention.wo.weight");
    layers_[i].ffn_norm = upload_bf16(lp + ".ffn_norm.weight");
    layers_[i].w1 = upload_bf16(lp + ".feed_forward.w1.weight");
    layers_[i].w2 = upload_bf16(lp + ".feed_forward.w2.weight");
    layers_[i].w3 = upload_bf16(lp + ".feed_forward.w3.weight");
  }
  if (ck.has(vp + "pre_mm_projector_norm.weight")) {
    pre_proj_norm_w_ = upload_bf16(vp + "pre_mm_projector_norm.weight");
  }
  merge_w_ = upload_bf16(vp + "patch_merger.merging_layer.weight");
  const std::string ap = ck.has(vp + "vision_language_adapter.w_in.weight")
                             ? (vp + "vision_language_adapter.")
                             : (vp + "vision_language_projection.");
  adapter_in_w_ = upload_bf16(ck.has(ap + "w_in.weight") ? (ap + "w_in.weight") : (ap + "0.weight"));
  adapter_out_w_ = upload_bf16(ck.has(ap + "w_out.weight") ? (ap + "w_out.weight") : (ap + "2.weight"));
  fprintf(stderr, "[ml5] loaded Pixtral vision encoder (%d layers, H=%d -> dim=%d)\n", n_layers_, H_, text_dim_);
}

Ml5Vision::~Ml5Vision() = default;

void Ml5Vision::encode(const bf16* patches_dev, int gh, int gw, bf16* out_dev, cudaStream_t st) {
  const int N = gh * gw;
  const int M_merged = (gh / merge_) * (gw / merge_);
  HIVE_CHECK(gh % merge_ == 0 && gw % merge_ == 0 && N > 0, "Pixtral grid must be divisible by spatial_merge_size");

  // Scratch allocation: x[N,H], norm[N,H], q[N,H], k[N,H], v[N,H], attn[N,H], f1[N,I], f3[N,I], merged[M_merged, H*4], m_proj[M_merged, H], ad[M_merged, text_dim]
  auto up = [](size_t n) { return (n + 127u) & ~size_t(127u); };
  const size_t s_nh = up((size_t)N * H_);
  const size_t s_ni = up((size_t)N * I_);
  const size_t s_m4 = up((size_t)M_merged * H_ * 4);
  const size_t s_mh = up((size_t)M_merged * H_);
  const size_t s_md = up((size_t)M_merged * text_dim_);
  const size_t total_elems = s_nh * 6 + s_ni * 2 + s_m4 + s_mh + s_md;
  if (scratch_.n < total_elems * sizeof(bf16)) scratch_.alloc(total_elems * sizeof(bf16));

  bf16* p = static_cast<bf16*>(scratch_.p);
  bf16* x = p; p += s_nh;
  bf16* xn = p; p += s_nh;
  bf16* q = p; p += s_nh;
  bf16* k = p; p += s_nh;
  bf16* v = p; p += s_nh;
  bf16* ao = p; p += s_nh;
  bf16* f1 = p; p += s_ni;
  bf16* f3 = p; p += s_ni;
  bf16* m_in = p; p += s_m4;
  bf16* m_out = p; p += s_mh;
  bf16* ad_mid = p;

  static thread_local Blas blas(st);
  blas.set_stream(st);
  // 1. patch_conv: [N, 588] x [H, 588]^T -> [N, H], then ln_pre RMSNorm(1e-5)
  blas.gemm_bf16(patches_dev, patch_conv_w_, xn, N, H_, kPatchDim);
  k::rmsnorm(xn, ln_pre_w_, 1e-5f, N, H_, x, st);

  // 2. 30 Transformer layers (RMSNorm + 2D RoPE full attention + SwiGLU FFN)
  const float attn_scale = 1.0f / sqrtf((float)hd_);
  for (int i = 0; i < n_layers_; ++i) {
    const auto& L = layers_[i];
    k::rmsnorm(x, L.attn_norm, 1e-5f, N, H_, xn, st);
    blas.gemm_bf16(xn, L.wq, q, N, H_, H_);
    blas.gemm_bf16(xn, L.wk, k, N, H_, H_);
    blas.gemm_bf16(xn, L.wv, v, N, H_, H_);
    pixtral_rope2d_k<<<dim3(N, n_heads_), hd_ / 2, 0, st>>>(q, k, N, gh, gw, n_heads_, hd_, rope_theta_);
    if (hd_ == 128) {
      pixtral_flash_attn_k<<<dim3((N + 7) / 8, n_heads_), 256, 0, st>>>(q, k, v, N, n_heads_, attn_scale, ao);
    } else {
      pixtral_attn_k<<<dim3(N, n_heads_), hd_, 0, st>>>(q, k, v, N, n_heads_, hd_, attn_scale, ao);
    }
    blas.gemm_bf16(ao, L.wo, xn, N, H_, H_);
    ml5_add_bf16(x, xn, x, (int64_t)N * H_, st);

    k::rmsnorm(x, L.ffn_norm, 1e-5f, N, H_, xn, st);
    blas.gemm_bf16(xn, L.w1, f1, N, I_, H_);
    blas.gemm_bf16(xn, L.w3, f3, N, I_, H_);
    const int64_t ni = (int64_t)N * I_;
    swiglu_k<<<(int)((ni + 255) / 256), 256, 0, st>>>(f1, f3, f1, ni);
    blas.gemm_bf16(f1, L.w2, xn, N, H_, I_);
    ml5_add_bf16(x, xn, x, (int64_t)N * H_, st);
  }

  // 3. pre_mm_projector_norm -> PatchMerger -> VisionLanguageAdapter
  bf16* feats = x;
  if (pre_proj_norm_w_) {
    k::rmsnorm(x, pre_proj_norm_w_, eps_, N, H_, xn, st);
    feats = xn;
  }
  const int64_t m4_n = (int64_t)M_merged * H_ * 4;
  pixtral_patch_merge_permute_k<<<(int)((m4_n + 255) / 256), 256, 0, st>>>(feats, gh, gw, H_, m_in);
  blas.gemm_bf16(m_in, merge_w_, m_out, M_merged, H_, H_ * 4);
  blas.gemm_bf16(m_out, adapter_in_w_, ad_mid, M_merged, text_dim_, H_);
  const int64_t md_n = (int64_t)M_merged * text_dim_;
  gelu_k<<<(int)((md_n + 255) / 256), 256, 0, st>>>(ad_mid, md_n, gelu_tanh_);
  blas.gemm_bf16(ad_mid, adapter_out_w_, out_dev, M_merged, text_dim_, text_dim_);
}

}  // namespace hive::ml5
