// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Native DFlash-2 speculative drafter for Muse Glimmer 1.5 (W4A16 NVFP4, 2-tap grouped conv, codebook lattice selector).
#include "hive/glimmer/glimmer_dflash2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <thread>

#include "hive/q27/q27_lowp.h"
#include "hive/safetensors.h"
#include "hive/warp_reduce.cuh"

namespace hive::glimmer {
namespace {

struct DfNvfp4 {
  DevBuf packed;
  DevBuf scales;
  DevBuf mxfp8_q;
  DevBuf mxfp8_s;
  int N = 0, K = 0;
  float scale2 = 1.f;
  int n_segs = 1;
  int seg_end[k::Nvfp4Mat::kMaxSegs] = {};
  float seg_s2[k::Nvfp4Mat::kMaxSegs] = {1.f};

  k::Nvfp4Mat view() const {
    k::Nvfp4Mat m{packed.as<uint8_t>(), scales.as<uint8_t>(), nullptr, N, K, scale2, 0.f, n_segs};
    for (int i = 0; i < k::Nvfp4Mat::kMaxSegs; ++i) {
      m.seg_end[i] = seg_end[i];
      m.seg_s2[i] = seg_s2[i];
    }
    return m;
  }
};

struct DfConv {
  DevBuf base;  // bf16 [2, 2, H]
  DevBuf proj;  // bf16 [1664, H]
  int proj_dim = 1664;
};

struct DfLayer {
  DevBuf in_norm, post_norm, q_norm, k_norm;
  DfNvfp4 qkv, o, gu, down;
  int q_dim = 4096, kv_dim = 1024;
  float k_s2 = 1.f, v_s2 = 1.f;
  DfConv attn_conv, mlp_conv;
};

DevBuf upload_bf16(const TensorInfo* t, const std::string& name, size_t& total, cudaStream_t st) {
  HIVE_CHECK(t && t->dtype == "BF16", "glimmer-dflash2: missing or non-BF16 tensor " + name);
  DevBuf b(t->nbytes);
  CUDA_CHECK(cudaMemcpyAsync(b.p, t->data, t->nbytes, cudaMemcpyHostToDevice, st));
  total += t->nbytes;
  return b;
}

float read_f32(const TensorInfo* t, const std::string& name) {
  HIVE_CHECK(t && t->dtype == "F32" && t->numel() == 1, "glimmer-dflash2: missing F32 scalar " + name);
  float v = 1.f;
  memcpy(&v, t->data, 4);
  return v;
}

const TensorInfo* find_df_tensor(Checkpoint* idx, const SafetensorsFile* sf, const std::string& n) {
  const TensorInfo* t = idx ? (idx->has(n) ? &idx->get(n) : nullptr) : sf->find(n);
  if (!t) {
    const std::string alt = "model." + n;
    t = idx ? (idx->has(alt) ? &idx->get(alt) : nullptr) : sf->find(alt);
  }
  return t;
}

DfNvfp4 load_df_nvfp4(Checkpoint* idx, const SafetensorsFile* sf, const std::string& pfx,
                      size_t& total, cudaStream_t st) {
  const TensorInfo* tw = find_df_tensor(idx, sf, pfx + ".weight");
  const TensorInfo* ts = find_df_tensor(idx, sf, pfx + ".weight_scale");
  const TensorInfo* ts2 = find_df_tensor(idx, sf, pfx + ".weight_scale_2");
  HIVE_CHECK(tw && ts && ts2, "glimmer-dflash2: missing NVFP4 " + pfx);
  DfNvfp4 m;
  m.N = (int)tw->shape[0];
  m.K = (int)tw->shape[1] * 2;
  m.packed.alloc(tw->nbytes);
  m.scales.alloc(ts->nbytes);
  CUDA_CHECK(cudaMemcpyAsync(m.packed.p, tw->data, tw->nbytes, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(m.scales.p, ts->data, ts->nbytes, cudaMemcpyHostToDevice, st));
  m.scale2 = read_f32(ts2, pfx + ".weight_scale_2");
  m.n_segs = 1;
  m.seg_end[0] = m.N;
  m.seg_s2[0] = m.scale2;
  total += tw->nbytes + ts->nbytes;
  return m;
}

DfNvfp4 load_df_nvfp4_concat(Checkpoint* idx, const SafetensorsFile* sf, const std::vector<std::string>& pfxs,
                             size_t& total, cudaStream_t st) {
  HIVE_CHECK(!pfxs.empty() && (int)pfxs.size() <= k::Nvfp4Mat::kMaxSegs, "glimmer-dflash2: invalid concat count");
  DfNvfp4 m;
  size_t w_tot = 0, s_tot = 0;
  std::vector<const TensorInfo*> tws, tss;
  m.n_segs = (int)pfxs.size();
  int n_acc = 0;
  for (size_t i = 0; i < pfxs.size(); ++i) {
    const TensorInfo* tw = find_df_tensor(idx, sf, pfxs[i] + ".weight");
    const TensorInfo* ts = find_df_tensor(idx, sf, pfxs[i] + ".weight_scale");
    const TensorInfo* ts2 = find_df_tensor(idx, sf, pfxs[i] + ".weight_scale_2");
    HIVE_CHECK(tw && ts && ts2, "glimmer-dflash2: missing NVFP4 " + pfxs[i]);
    const int k = (int)tw->shape[1] * 2;
    if (i == 0) m.K = k;
    else HIVE_CHECK(k == m.K, "glimmer-dflash2: concat K mismatch");
    n_acc += (int)tw->shape[0];
    m.seg_end[i] = n_acc;
    m.seg_s2[i] = read_f32(ts2, pfxs[i] + ".weight_scale_2");
    w_tot += tw->nbytes;
    s_tot += ts->nbytes;
    tws.push_back(tw);
    tss.push_back(ts);
  }
  m.N = n_acc;
  m.scale2 = m.seg_s2[0];
  m.packed.alloc(w_tot);
  m.scales.alloc(s_tot);
  size_t wo = 0, so = 0;
  for (size_t i = 0; i < pfxs.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(m.packed.p) + wo, tws[i]->data, tws[i]->nbytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(m.scales.p) + so, tss[i]->data, tss[i]->nbytes, cudaMemcpyHostToDevice, st));
    wo += tws[i]->nbytes;
    so += tss[i]->nbytes;
  }
  total += w_tot + s_tot;
  return m;
}

// ---- SM120 PTX helpers for TensorCore block attention ------------------------------------------------------------------
__device__ __forceinline__ uint32_t df_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void df_cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(df_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void df_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void df_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}
__device__ __forceinline__ void df_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(df_smem_u32(p)));
}
__device__ __forceinline__ void df_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(df_smem_u32(p)));
}
__device__ __forceinline__ void df_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(df_smem_u32(p)));
}
__device__ __forceinline__ void df_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t df_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float df_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ __half2 df_bf162_to_clamped_h2(__nv_bfloat162 v) {
  const float2 f = __bfloat1622float2(v);
  return __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f),
                           fminf(fmaxf(f.y, -65504.f), 65504.f));
}

// ---- DFlash-2 CUDA kernels ---------------------------------------------------------------------------------------------
__global__ void capture_slot_k(const bf16* __restrict__ h, bf16* __restrict__ dst, int rows, int H, int slot) {
  if ((H & 7) == 0) {
    const int h8 = H >> 3;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * h8) return;
    const int r = (int)(idx / h8);
    const int c = (int)(idx - (size_t)r * h8) << 3;
    *reinterpret_cast<uint4*>(dst + ((size_t)r * 5 + slot) * H + c) =
        __ldg(reinterpret_cast<const uint4*>(h + (size_t)r * H + c));
  } else {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)rows * H;
    if (i >= tot) return;
    const int r = (int)(i / H), d = (int)(i % H);
    dst[((size_t)r * 5 + slot) * H + d] = h[i];
  }
}

// Gather accepted tree capture rows [n_keep, cols] on GPU (optional direct padded FP16 output for DFlash-2::fc).
__global__ void df_gather_acc_cap_k(const bf16* __restrict__ src, const int16_t* __restrict__ acc_nodes,
                                    bf16* __restrict__ dst, int cols,
                                    __half* __restrict__ f16_out = nullptr, int n_keep = 0) {
  const int j = blockIdx.x;
  if (f16_out && j >= n_keep) {
    __half* fr = f16_out + (size_t)j * cols;
    for (int c8 = threadIdx.x * 8; c8 < cols; c8 += blockDim.x * 8) {
      *reinterpret_cast<uint4*>(fr + c8) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const int src_row = (int)acc_nodes[j];
  const bf16* sr = src + (size_t)src_row * cols;
  bf16* dr = dst ? (dst + (size_t)j * cols) : nullptr;
  __half* fr = f16_out ? (f16_out + (size_t)j * cols) : nullptr;
  for (int c8 = threadIdx.x * 8; c8 < cols; c8 += blockDim.x * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(sr + c8);
    if (dr) *reinterpret_cast<uint4*>(dr + c8) = v;
    if (fr) {
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
      __half2 hp[4] = {df_bf162_to_clamped_h2(bp[0]), df_bf162_to_clamped_h2(bp[1]),
                       df_bf162_to_clamped_h2(bp[2]), df_bf162_to_clamped_h2(bp[3])};
      *reinterpret_cast<uint4*>(fr + c8) = *reinterpret_cast<const uint4*>(hp);
    }
  }
}

// Warp-per-head fused 5-layer K RMSNorm + shared-SMEM NeoX RoPE + Ring KV write for single-sequence context append.
// Optional raw_k_out/raw_v_out ([5, rows, kv_dim] bf16) captures pre-RoPE k_norm(K) and V for HiDraft pages.
// Grid: (rows, (5 * kv_heads + 3) / 4), Block: 128 (4 warps = 4 heads/CTA; warp 0 computes 64 __sincosf once before PDL wait!).
// kv_all_in layout: [rows, 5 * 2 * kv_dim] where layer l occupies [2*l*kv_dim .. (2*l+2)*kv_dim).
__global__ void __launch_bounds__(128)
df_head_norm_rope_ring_all5_k(const bf16* __restrict__ kv_all_in, const bf16* __restrict__ k_norms_all,
                              bf16* const* __restrict__ ring_k_ptrs, bf16* const* __restrict__ ring_v_ptrs,
                              int rows, int kv_heads, int64_t start_pos,
                              int ring_cap, float eps, const float* __restrict__ inv_freq,
                              bf16* __restrict__ raw_k_out, bf16* __restrict__ raw_v_out) {
  constexpr int D = 128;
  constexpr int HALF = 64;
  __shared__ float2 s_cs[HALF];
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = lane << 1;
  const int d1 = d0 + HALF;
  const int64_t pos = start_pos + r;

  if (warp == 0) {
    const float pf = (float)pos;
    const float2 fr = __ldg(reinterpret_cast<const float2*>(inv_freq + d0));
    float sn0, cs0, sn1, cs1;
    __sincosf(pf * fr.x, &sn0, &cs0);
    __sincosf(pf * fr.y, &sn1, &cs1);
    s_cs[d0] = make_float2(sn0, cs0);
    s_cs[d0 + 1] = make_float2(sn1, cs1);
  }
  k::gl_pdl_wait();
  __syncthreads();

  const int lkh = (int)blockIdx.y * 4 + warp;
  if (lkh >= 5 * kv_heads) return;

  const int l = lkh / kv_heads;
  const int kh = lkh - l * kv_heads;
  const int slot = (int)(pos % ring_cap);
  const int kv_dim = kv_heads * D;
  const int ld_all = 5 * 2 * kv_dim;
  const bf16* layer_base = kv_all_in + (size_t)r * ld_all + (size_t)l * (2 * kv_dim);
  const bf16* k_row = layer_base + (size_t)kh * D;
  const bf16* v_row = layer_base + kv_dim + (size_t)kh * D;
  const size_t dst_off = ((size_t)slot * kv_heads + kh) * D;

  bf16* rk = ring_k_ptrs[l];
  bf16* rv = ring_v_ptrs[l];
  const uint32_t v_lo = *reinterpret_cast<const uint32_t*>(v_row + d0);
  const uint32_t v_hi = *reinterpret_cast<const uint32_t*>(v_row + d1);

  const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_row + d0));
  const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_row + d1));
  float sq = (klo.x * klo.x + klo.y * klo.y) + (khi.x * khi.x + khi.y * khi.y);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  const float rs = rsqrtf(sq * (1.f / 128.f) + eps);

  const bf16* nw = k_norms_all + (size_t)l * D;
  const float2 wlo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(nw + d0)));
  const float2 whi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(nw + d1)));
  const float2 nlo = __bfloat1622float2(__floats2bfloat162_rn(klo.x * rs, klo.y * rs));
  const float2 nhi = __bfloat1622float2(__floats2bfloat162_rn(khi.x * rs, khi.y * rs));
  const float a0 = nlo.x * wlo.x, a1 = nlo.y * wlo.y;
  const float b0 = nhi.x * whi.x, b1 = nhi.y * whi.y;

  const float2 sc0 = s_cs[d0];
  const float2 sc1 = s_cs[d0 + 1];
  k::gl_pdl_trigger();
  *reinterpret_cast<uint32_t*>(rv + dst_off + d0) = v_lo;
  *reinterpret_cast<uint32_t*>(rv + dst_off + d1) = v_hi;
  if (raw_k_out && raw_v_out) {
    const size_t raw_off = (((size_t)l * rows + r) * kv_heads + kh) * D;
    *reinterpret_cast<__nv_bfloat162*>(raw_k_out + raw_off + d0) = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<__nv_bfloat162*>(raw_k_out + raw_off + d1) = __floats2bfloat162_rn(b0, b1);
    *reinterpret_cast<uint32_t*>(raw_v_out + raw_off + d0) = v_lo;
    *reinterpret_cast<uint32_t*>(raw_v_out + raw_off + d1) = v_hi;
  }
  *reinterpret_cast<__nv_bfloat162*>(rk + dst_off + d0) = __floats2bfloat162_rn(a0 * sc0.y - b0 * sc0.x, a1 * sc1.y - b1 * sc1.x);
  *reinterpret_cast<__nv_bfloat162*>(rk + dst_off + d1) = __floats2bfloat162_rn(b0 * sc0.y + a0 * sc0.x, b1 * sc1.y + a1 * sc1.x);
}

// Re-positioning NeoX RoPE kernel for HiDraft selected far pages (arXiv:2612.14420 Section 3.1).
// Applies contiguous positions [base_pos[0] - kLocalTok - n_far .. base_pos[0] - kLocalTok - 1] to
// pre-RoPE k_norm(K) across all 5 DFlash-2 layers. Shared s_cs[64] cuts __sincosf 4x.
__global__ void __launch_bounds__(128)
df_hidraft_rope_k(const bf16* __restrict__ k_raw, bf16* __restrict__ k_rope,
                  const int64_t* __restrict__ base_pos, const int32_t* __restrict__ n_far_ptr,
                  int max_far, int local_tok, int kv_heads, const float* __restrict__ inv_freq) {
  constexpr int D = 128;
  constexpr int HALF = 64;
  __shared__ float2 s_cs[HALF];
  const int r = blockIdx.x;
  const int n_far = n_far_ptr[0];
  if (r >= n_far) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = lane << 1;
  const int d1 = d0 + HALF;

  if (warp == 0) {
    const int64_t far_base = base_pos[0] - (int64_t)local_tok - (int64_t)n_far;
    const float pf = (float)(far_base + r);
    const float2 fr = __ldg(reinterpret_cast<const float2*>(inv_freq + d0));
    float sn0, cs0, sn1, cs1;
    __sincosf(pf * fr.x, &sn0, &cs0);
    __sincosf(pf * fr.y, &sn1, &cs1);
    s_cs[d0] = make_float2(sn0, cs0);
    s_cs[d0 + 1] = make_float2(sn1, cs1);
  }
  __syncthreads();

  const int lkh = (int)blockIdx.y * 4 + warp;
  if (lkh >= 5 * kv_heads) return;

  const int l = lkh / kv_heads;
  const int kh = lkh - l * kv_heads;
  const size_t off = (((size_t)l * max_far + r) * kv_heads + kh) * D;

  const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_raw + off + d0));
  const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_raw + off + d1));
  const float2 sc0 = s_cs[d0];
  const float2 sc1 = s_cs[d0 + 1];
  k::gl_pdl_trigger();
  *reinterpret_cast<__nv_bfloat162*>(k_rope + off + d0) =
      __floats2bfloat162_rn(klo.x * sc0.y - khi.x * sc0.x, klo.y * sc1.y - khi.y * sc1.x);
  *reinterpret_cast<__nv_bfloat162*>(k_rope + off + d1) =
      __floats2bfloat162_rn(khi.x * sc0.y + klo.x * sc0.x, khi.y * sc1.y + klo.y * sc1.x);
}

// Compute layer-0 64-token page K-mean summaries on GPU (~4 us for 32 pages, zero stack/spill).
// raw_k layout: [5, rows, kKvDim] bf16; layer 0 occupies [0 .. rows * kKvDim).
__global__ void __launch_bounds__(256)
df_hidraft_page_mean_k(const bf16* __restrict__ raw_k_l0, float* __restrict__ out_means, int n_pages) {
  const int p = blockIdx.x;
  if (p >= n_pages) return;
  constexpr int kPageTok = 64;
  constexpr int kKvDim = 1024;
  const bf16* base = raw_k_l0 + (size_t)p * kPageTok * kKvDim;
  float* dst = out_means + (size_t)p * kKvDim;
  for (int d = threadIdx.x; d < kKvDim; d += blockDim.x) {
    float acc = 0.f;
    #pragma unroll 4
    for (int t = 0; t < kPageTok; ++t) {
      acc += bf2f(base[(size_t)t * kKvDim + d]);
    }
    dst[d] = acc * (1.f / (float)kPageTok);
  }
}

// Warp-per-head device-indirect batched 5-layer context ring KV append (graph-capturable across S sequences).
// Shared s_cs[64] computed by warp 0 BEFORE gl_pdl_wait() hides 100% of RoPE trig behind ctx_kv_all GEMV tail.
__global__ void __launch_bounds__(128)
df_head_norm_rope_ring_batch_all5_k(const bf16* __restrict__ kv_all_in, const bf16* __restrict__ k_norms_all,
                                    bf16* const* __restrict__ ring_k_ptrs, bf16* const* __restrict__ ring_v_ptrs,
                                    const int32_t* __restrict__ row_seq, const int64_t* __restrict__ row_pos,
                                    const int64_t* __restrict__ row_slot_pos,
                                    int rows, int S, int kv_heads, int ring_cap, float eps,
                                    const float* __restrict__ inv_freq) {
  constexpr int D = 128;
  constexpr int HALF = 64;
  __shared__ float2 s_cs[HALF];
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = lane << 1;
  const int d1 = d0 + HALF;
  const int64_t pos = row_pos[r];

  if (warp == 0) {
    const float pf = (float)pos;
    const float2 fr = __ldg(reinterpret_cast<const float2*>(inv_freq + d0));
    float sn0, cs0, sn1, cs1;
    __sincosf(pf * fr.x, &sn0, &cs0);
    __sincosf(pf * fr.y, &sn1, &cs1);
    s_cs[d0] = make_float2(sn0, cs0);
    s_cs[d0 + 1] = make_float2(sn1, cs1);
  }
  k::gl_pdl_wait();
  __syncthreads();

  const int lkh = (int)blockIdx.y * 4 + warp;
  if (lkh >= 5 * kv_heads) return;

  const int l = lkh / kv_heads;
  const int kh = lkh - l * kv_heads;

  const int s = row_seq[r];
  const int64_t spos = row_slot_pos ? row_slot_pos[r] : pos;
  const int slot = (int)(spos % ring_cap);
  const int kv_dim = kv_heads * D;
  const int ld_all = 5 * 2 * kv_dim;
  const bf16* layer_base = kv_all_in + (size_t)r * ld_all + (size_t)l * (2 * kv_dim);
  const bf16* k_row = layer_base + (size_t)kh * D;
  const bf16* v_row = layer_base + kv_dim + (size_t)kh * D;
  const size_t dst_off = ((size_t)slot * kv_heads + kh) * D;

  bf16* rk = ring_k_ptrs[l * S + s];
  bf16* rv = ring_v_ptrs[l * S + s];
  const uint32_t v_lo = *reinterpret_cast<const uint32_t*>(v_row + d0);
  const uint32_t v_hi = *reinterpret_cast<const uint32_t*>(v_row + d1);

  const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_row + d0));
  const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(k_row + d1));
  float sq = (klo.x * klo.x + klo.y * klo.y) + (khi.x * khi.x + khi.y * khi.y);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  const float rs = rsqrtf(sq * (1.f / 128.f) + eps);

  const bf16* nw = k_norms_all + (size_t)l * D;
  const float2 wlo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(nw + d0)));
  const float2 whi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(nw + d1)));
  const float2 nlo = __bfloat1622float2(__floats2bfloat162_rn(klo.x * rs, klo.y * rs));
  const float2 nhi = __bfloat1622float2(__floats2bfloat162_rn(khi.x * rs, khi.y * rs));
  const float a0 = nlo.x * wlo.x, a1 = nlo.y * wlo.y;
  const float b0 = nhi.x * whi.x, b1 = nhi.y * whi.y;

  const float2 sc0 = s_cs[d0];
  const float2 sc1 = s_cs[d0 + 1];
  k::gl_pdl_trigger();
  *reinterpret_cast<uint32_t*>(rv + dst_off + d0) = v_lo;
  *reinterpret_cast<uint32_t*>(rv + dst_off + d1) = v_hi;
  *reinterpret_cast<__nv_bfloat162*>(rk + dst_off + d0) = __floats2bfloat162_rn(a0 * sc0.y - b0 * sc0.x, a1 * sc1.y - b1 * sc1.x);
  *reinterpret_cast<__nv_bfloat162*>(rk + dst_off + d1) = __floats2bfloat162_rn(b0 * sc0.y + a0 * sc0.x, b1 * sc1.y + a1 * sc1.x);
}

// Warp-per-head Q/K RMSNorm + shared-SMEM NeoX RoPE + QKV split (Grid: (tot_rows, (heads + kv_heads + 3)/4), Block: 128).
// Warp 0 computes s_cs[64] BEFORE gl_pdl_wait(), cutting __sincosf 4x and hiding trig behind qkv GEMV tail!
// Optional q_tap_out ([kv_heads, 128] f32) accumulates GQA-averaged pre-RoPE q_norm(Q) for row 0 (HiDraft scoring).
__global__ void __launch_bounds__(128)
df_qk_norm_rope_split_k(const bf16* __restrict__ qkv, int ld_qkv,
                        bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                        const bf16* __restrict__ q_norm_w, const bf16* __restrict__ k_norm_w,
                        const int64_t* __restrict__ base_pos, int S, int block_rows,
                        int heads, int kv_heads, float eps, const float* __restrict__ inv_freq,
                        float* __restrict__ q_tap_out) {
  constexpr int D = 128;
  constexpr int HALF = 64;
  __shared__ float2 s_cs[HALF];
  const int row = blockIdx.x;
  const int tot_rows = S * block_rows;
  if (row >= tot_rows) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = lane << 1;
  const int d1 = d0 + HALF;

  if (warp == 0) {
    const int s = row / block_rows;
    const int r = row - s * block_rows;
    const float pf = (float)(base_pos[s] + r);
    const float2 fr = __ldg(reinterpret_cast<const float2*>(inv_freq + d0));
    float sn0, cs0, sn1, cs1;
    __sincosf(pf * fr.x, &sn0, &cs0);
    __sincosf(pf * fr.y, &sn1, &cs1);
    s_cs[d0] = make_float2(sn0, cs0);
    s_cs[d0 + 1] = make_float2(sn1, cs1);
  }
  k::gl_pdl_wait();
  __syncthreads();

  const int blk = (int)blockIdx.y * 4 + warp;
  if (blk >= heads + kv_heads) return;

  const float2 sc0 = s_cs[d0];
  const float2 sc1 = s_cs[d0 + 1];
  const bf16* qkv_r = qkv + (size_t)row * ld_qkv;
  const int q_dim = heads * D;
  const int kv_dim = kv_heads * D;

  if (blk < heads) {
    const bf16* qs = qkv_r + (size_t)blk * D;
    bf16* qd = q_out + ((size_t)row * heads + blk) * D;
    const float2 qlo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qs + d0));
    const float2 qhi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qs + d1));
    float sq = (qlo.x * qlo.x + qlo.y * qlo.y) + (qhi.x * qhi.x + qhi.y * qhi.y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rs = rsqrtf(sq * (1.f / 128.f) + eps);
    const float2 wlo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d0)));
    const float2 whi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_norm_w + d1)));
    const float2 nlo = __bfloat1622float2(__floats2bfloat162_rn(qlo.x * rs, qlo.y * rs));
    const float2 nhi = __bfloat1622float2(__floats2bfloat162_rn(qhi.x * rs, qhi.y * rs));
    const float a0 = nlo.x * wlo.x, a1 = nlo.y * wlo.y;
    const float b0 = nhi.x * whi.x, b1 = nhi.y * whi.y;
    if (q_tap_out && row == 0) {
      const int kh = blk / (heads / kv_heads);
      const float w = 1.f / (float)(heads / kv_heads);
      float* qt = q_tap_out + (size_t)kh * D;
      atomicAdd(qt + d0, a0 * w);
      atomicAdd(qt + d0 + 1, a1 * w);
      atomicAdd(qt + d1, b0 * w);
      atomicAdd(qt + d1 + 1, b1 * w);
    }
    k::gl_pdl_trigger();
    *reinterpret_cast<__nv_bfloat162*>(qd + d0) = __floats2bfloat162_rn(a0 * sc0.y - b0 * sc0.x, a1 * sc1.y - b1 * sc1.x);
    *reinterpret_cast<__nv_bfloat162*>(qd + d1) = __floats2bfloat162_rn(b0 * sc0.y + a0 * sc0.x, b1 * sc1.y + a1 * sc1.x);
  } else {
    const int kh = blk - heads;
    const bf16* ks = qkv_r + q_dim + (size_t)kh * D;
    const bf16* vs = qkv_r + q_dim + kv_dim + (size_t)kh * D;
    bf16* kd = k_out + ((size_t)row * kv_heads + kh) * D;
    bf16* vd = v_out + ((size_t)row * kv_heads + kh) * D;
    const uint32_t v_lo = *reinterpret_cast<const uint32_t*>(vs + d0);
    const uint32_t v_hi = *reinterpret_cast<const uint32_t*>(vs + d1);

    const float2 klo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ks + d0));
    const float2 khi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ks + d1));
    float sq = (klo.x * klo.x + klo.y * klo.y) + (khi.x * khi.x + khi.y * khi.y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rs = rsqrtf(sq * (1.f / 128.f) + eps);
    const float2 wlo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d0)));
    const float2 whi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(k_norm_w + d1)));
    const float2 nlo = __bfloat1622float2(__floats2bfloat162_rn(klo.x * rs, klo.y * rs));
    const float2 nhi = __bfloat1622float2(__floats2bfloat162_rn(khi.x * rs, khi.y * rs));
    const float a0 = nlo.x * wlo.x, a1 = nlo.y * wlo.y;
    const float b0 = nhi.x * whi.x, b1 = nhi.y * whi.y;
    k::gl_pdl_trigger();
    *reinterpret_cast<uint32_t*>(vd + d0) = v_lo;
    *reinterpret_cast<uint32_t*>(vd + d1) = v_hi;
    *reinterpret_cast<__nv_bfloat162*>(kd + d0) = __floats2bfloat162_rn(a0 * sc0.y - b0 * sc0.x, a1 * sc1.y - b1 * sc1.x);
    *reinterpret_cast<__nv_bfloat162*>(kd + d1) = __floats2bfloat162_rn(b0 * sc0.y + a0 * sc0.x, b1 * sc1.y + a1 * sc1.x);
  }
}

// SM120 BF16 TensorCore Shared-KV Split-K DFlash-2 Block Attention (32Q / 8KV = GQA 4:1, D=128, block_rows <= 16).
// HIDRAFT=true prepends selected far-page K/V tiles (re-positioned RoPE) ahead of the local 512-token ring tail.
// Grid: (S, kv_heads, n_splits), Block: 128 (4 warps = all 4 Q heads of the KV head x all block_rows <= 16 queries!).
template <bool HIDRAFT = false>
__global__ void __launch_bounds__(128, 2)
df_block_attn_tc_k(const bf16* __restrict__ q, const bf16* __restrict__ k_blk, const bf16* __restrict__ v_blk,
                   const bf16* const* __restrict__ ring_k, const bf16* const* __restrict__ ring_v,
                   const int64_t* __restrict__ ctx_len, const int64_t* __restrict__ ctx_valid_lo,
                   int ring_cap, int window,
                   int S, int block_rows, int heads, int kv_heads, float scale_log2e,
                   int n_splits, float* __restrict__ split_buf, bf16* __restrict__ out,
                   const bf16* __restrict__ hi_k = nullptr, const bf16* __restrict__ hi_v = nullptr,
                   const int32_t* __restrict__ hi_n_far_ptr = nullptr, int hi_local_tok = 512) {
  constexpr int HD = 128;
  constexpr int GQA = 4;
  constexpr int MQ = 16;
  constexpr int KT = 32;
  constexpr int NT = 128;
  constexpr int NQ = KT / 8;    // 4
  constexpr int NO = HD / 8;    // 16
  constexpr int QS = HD + 8;    // 136
  constexpr int KS = HD + 8;
  constexpr int kVec = HD / 8;  // 16

  __shared__ __align__(128) bf16 sQ[GQA * MQ * QS];
  __shared__ __align__(128) bf16 sK[KT * KS];
  __shared__ __align__(128) bf16 sV[KT * KS];

  const int s = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int sp = blockIdx.z;
  if (s >= S || kv_h >= kv_heads) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = gq;
  const int rowB = gq + 8;
  const int qh = kv_h * GQA + warp;

  const size_t q_stride = (size_t)heads * HD;
  const size_t kv_stride = (size_t)kv_heads * HD;
  const size_t kv_head_off = (size_t)kv_h * HD;
  const int row0 = s * block_rows;

  const int64_t L = ctx_len[s];
  const int64_t vlo = ctx_valid_lo[s];
  const int n_far = (HIDRAFT && s == 0 && hi_n_far_ptr) ? hi_n_far_ptr[0] : 0;
  const int n_far_tiles = HIDRAFT ? (n_far / KT) : 0;
  const int64_t q_pos_min = L;
  const int64_t q_pos_max = L + block_rows - 1;
  const int64_t ctx_lo_min = (HIDRAFT && n_far > 0)
                                 ? min(L, max(vlo, L - (int64_t)hi_local_tok))
                                 : min(L, max(vlo, q_pos_min - (int64_t)(window - 1)));
  const int64_t ctx_lo_max = (HIDRAFT && n_far > 0)
                                 ? ctx_lo_min
                                 : min(L, max(vlo, q_pos_max - (int64_t)(window - 1)));
  const int64_t ctx_n = L - ctx_lo_min;
  const int n_local_tiles = (int)((ctx_n + KT - 1) / KT);
  const int n_ctx_tiles = n_far_tiles + n_local_tiles;
  const int total_tiles = n_ctx_tiles + 1;  // last tile = bidirectional current block [0, block_rows)
  const int tiles_per_sp = (total_tiles + n_splits - 1) / n_splits;
  const int t_start = sp * tiles_per_sp;
  const int t_end = min(total_tiles, t_start + tiles_per_sp);

  k::gl_pdl_wait();
  if (t_start < t_end) {
    for (int x = tid; x < GQA * MQ * kVec; x += NT) {
      const int w = x >> 8;
      const int rr = (x >> 4) & 15;
      const int cv = x & 15;
      bf16* dst = sQ + (w * MQ + rr) * QS + cv * 8;
      if (rr < block_rows) {
        df_cp_async16(dst, q + (size_t)(row0 + rr) * q_stride + (size_t)(kv_h * GQA + w) * HD + cv * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    df_cp_async_commit();
  }

  const bf16* rk = ring_k[s];
  const bf16* rv = ring_v[s];

  auto load_tile = [&](int t, bool is_v) {
    bf16* dst_base = is_v ? sV : sK;
    if (HIDRAFT && t < n_far_tiles) {
      const int j0 = t * KT;
      const bf16* src_hi = is_v ? hi_v : hi_k;
      for (int x = tid; x < KT * kVec; x += NT) {
        const int kk = x / kVec;
        const int cv = x % kVec;
        const int j = j0 + kk;
        bf16* dst = dst_base + kk * KS + cv * 8;
        if (j < n_far) {
          df_cp_async16(dst, src_hi + (size_t)j * kv_stride + kv_head_off + cv * 8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else if (t < n_ctx_tiles) {
      const int64_t j0 = ctx_lo_min + (int64_t)(t - n_far_tiles) * KT;
      const bf16* src_ring = is_v ? rv : rk;
      for (int x = tid; x < KT * kVec; x += NT) {
        const int kk = x / kVec;
        const int cv = x % kVec;
        const int64_t j = j0 + kk;
        bf16* dst = dst_base + kk * KS + cv * 8;
        if (j < L) {
          const int slot = (int)(j % ring_cap);
          df_cp_async16(dst, src_ring + (size_t)slot * kv_stride + kv_head_off + cv * 8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      const bf16* src_blk = is_v ? v_blk : k_blk;
      for (int x = tid; x < KT * kVec; x += NT) {
        const int kk = x / kVec;
        const int cv = x % kVec;
        bf16* dst = dst_base + kk * KS + cv * 8;
        if (kk < block_rows) {
          df_cp_async16(dst, src_blk + (size_t)(row0 + kk) * kv_stride + kv_head_off + cv * 8);
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    df_cp_async_commit();
  };

  if (t_start < t_end) load_tile(t_start, false);

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * MQ + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  const int64_t loA = (HIDRAFT && n_far > 0) ? ctx_lo_min : max(vlo, (L + rowA) - (int64_t)(window - 1));
  const int64_t loB = (HIDRAFT && n_far > 0) ? ctx_lo_min : max(vlo, (L + rowB) - (int64_t)(window - 1));

  for (int t = t_start; t < t_end; ++t) {
    df_cp_async_wait<0>();
    __syncthreads();
    load_tile(t, true);

    float sc[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      df_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        df_ldmatrix_x2(kb, sK + (nt * 8 + k_ld_row) * KS + d0 + k_ld_col);
        df_mma_bf16(sc[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool is_far_tile = (HIDRAFT && t < n_far_tiles);
    const bool is_blk_tile = (t == n_ctx_tiles);
    const int64_t j0 = ctx_lo_min + (int64_t)(t - n_far_tiles) * KT;
    const bool full_vis = is_far_tile || ((!is_blk_tile) && (j0 >= ctx_lo_max) && (j0 + KT <= L));
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) {
      if (full_vis) {
        sc[nt][0] *= scale_log2e; sc[nt][1] *= scale_log2e;
        sc[nt][2] *= scale_log2e; sc[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(sc[nt][0], sc[nt][1]));
        xB = fmaxf(xB, fmaxf(sc[nt][2], sc[nt][3]));
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int kk = nt * 8 + 2 * c + (e & 1);
          bool ok = false;
          if (is_blk_tile) {
            ok = (kk < block_rows);
          } else {
            const int64_t j = j0 + kk;
            const int64_t p_lo = (e < 2) ? loA : loB;
            ok = (j >= p_lo) && (j < L);
          }
          const float val = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
          sc[nt][e] = val;
          if (e < 2) xA = fmaxf(xA, val);
          else xB = fmaxf(xB, val);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    float scA = 1.f, scB = 1.f;
    if (xA > mA) {
      scA = (mA == -INFINITY) ? 0.f : df_exp2f(mA - xA);
      mA = xA;
    }
    if (xB > mB) {
      scB = (mB == -INFINITY) ? 0.f : df_exp2f(mB - xB);
      mB = xB;
    }

    if (t > t_start) {
      if (scA < 1.f) {
        lA *= scA;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][0] *= scA; acc[no][1] *= scA; }
      }
      if (scB < 1.f) {
        lB *= scB;
#pragma unroll
        for (int no = 0; no < NO; ++no) { acc[no][2] *= scB; acc[no][3] *= scB; }
      }
    }

    uint32_t pA[2][4];
    float sumA = 0.f, sumB = 0.f;
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) {
      const float p0 = (sc[nt][0] == -INFINITY) ? 0.f : df_exp2f(sc[nt][0] - mA);
      const float p1 = (sc[nt][1] == -INFINITY) ? 0.f : df_exp2f(sc[nt][1] - mA);
      const float p2 = (sc[nt][2] == -INFINITY) ? 0.f : df_exp2f(sc[nt][2] - mB);
      const float p3 = (sc[nt][3] == -INFINITY) ? 0.f : df_exp2f(sc[nt][3] - mB);
      sumA += p0 + p1;
      sumB += p2 + p3;
      const int k_half = nt >> 1;
      const int sub = nt & 1;
      if (sub == 0) {
        pA[k_half][0] = df_pack_bf16x2(p0, p1);
        pA[k_half][1] = df_pack_bf16x2(p2, p3);
      } else {
        pA[k_half][2] = df_pack_bf16x2(p0, p1);
        pA[k_half][3] = df_pack_bf16x2(p2, p3);
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

    df_cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < t_end) load_tile(t + 1, false);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        df_ldmatrix_x4_trans(vb, sV + (k_base + v_ld_row) * KS + np * 8 + v_ld_col);
        df_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        df_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }
  }

  k::gl_pdl_trigger();
  if (n_splits == 1) {
    const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
    const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
    bf16* O_base = out + (size_t)row0 * q_stride + (size_t)qh * HD;
    if (rowA < block_rows) {
      bf16* oa = O_base + (size_t)rowA * q_stride;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<__nv_bfloat162*>(oa + no * 8 + 2 * c) =
            __floats2bfloat162_rn(acc[no][0] * invA, acc[no][1] * invA);
      }
    }
    if (rowB < block_rows) {
      bf16* ob = O_base + (size_t)rowB * q_stride;
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<__nv_bfloat162*>(ob + no * 8 + 2 * c) =
            __floats2bfloat162_rn(acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  } else {
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr size_t stride_sp = HD + 2;
    if (rowA < block_rows) {
      float* dst = split_buf + (((size_t)(row0 + rowA) * heads + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
        dst[1] = lA;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][0], acc[no][1]);
      }
    }
    if (rowB < block_rows) {
      float* dst = split_buf + (((size_t)(row0 + rowB) * heads + qh) * n_splits + sp) * stride_sp;
      if (c == 0) {
        dst[0] = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);
        dst[1] = lB;
      }
#pragma unroll
      for (int no = 0; no < NO; ++no) {
        *reinterpret_cast<float2*>(dst + 2 + no * 8 + 2 * c) = make_float2(acc[no][2], acc[no][3]);
      }
    }
  }
}

__device__ __forceinline__ __half2 df_bf162_to_h2(__nv_bfloat162 b) {
  const float2 f = __bfloat1622float2(b);
  return __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f),
                           fminf(fmaxf(f.y, -65504.f), 65504.f));
}

__global__ void __launch_bounds__(128)
df_attn_reduce_k(const float* __restrict__ split_buf, bf16* __restrict__ out, __half* __restrict__ f16_out,
                 int rows, int rows_pad, int H, int n_splits) {
  constexpr int D = 128;
  constexpr int stride_sp = D + 2;
  __shared__ float s_w[32];
  __shared__ float s_l[32];
  __shared__ float s_inv;
  const int r = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (h >= H || d >= D) return;
  if (r >= rows) {
    if (f16_out && r < rows_pad) f16_out[((size_t)r * H + h) * D + d] = __float2half(0.f);
    return;
  }
  const float* base = split_buf + ((size_t)r * H + h) * n_splits * stride_sp;
  k::gl_pdl_wait();
  if (d < 32) {
    float ms = -INFINITY;
    float ls = 0.f;
    if (d < n_splits) {
      ms = base[d * stride_sp];
      ls = base[d * stride_sp + 1];
    }
    float m_max = ms;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
    const float w = (d < n_splits && ls > 0.f && ms > -INFINITY) ? expf(ms - m_max) : 0.f;
    s_w[d] = w;
    s_l[d] = ls * w;
    __syncwarp();
    if (d == 0) {
      float l_tot = 0.f;
      for (int s = 0; s < n_splits; ++s) l_tot += s_l[s];
      s_inv = (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
    }
  }
  __syncthreads();
  float v_tot = 0.f;
  for (int s = 0; s < n_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.f) v_tot += base[s * stride_sp + 2 + d] * w;
  }
  const bf16 ob = f2bf(v_tot * s_inv);
  k::gl_pdl_trigger();
  if (out) out[((size_t)r * H + h) * D + d] = ob;
  if (f16_out) {
    const float fv = bf2f(ob);
    f16_out[((size_t)r * H + h) * D + d] = __float2half_rn(fminf(fmaxf(fv, -65504.f), 65504.f));
  }
}

inline int df2_w4a4_mode() {
  static const int m = [] {
    const char* v = getenv("HIVE_GLIMMER_DF2_W4A4");
    return (v && *v) ? atoi(v) : 2;
  }();
  return m;
}

__device__ __forceinline__ float df_e4m3_to_f32(uint8_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(x)));
  return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
  const __half_raw hr = __nv_cvt_fp8_to_halfraw(x, __NV_E4M3);
  return __half2float(*reinterpret_cast<const __half*>(&hr));
#endif
}

// In-register 2-lane warp-shuffle NVFP4 (gs=16, UE4M3 scale + E2M1x2 packed) row-major quantizer.
// Requires (H & 31) == 0 so every active warp has all 32 lanes inside [0, rows * (H/8)) and sibling (lane ^ 1)
// holds the adjacent 8 bf16 elements of the exact same 16-element block (STACK:0, LOCAL:0, 0 SMEM).
__device__ __forceinline__ void df_pack_nvfp4_pair8(const __nv_bfloat162 yb[4], float ga,
                                                    uint8_t* __restrict__ nvfp4_q,
                                                    uint8_t* __restrict__ nvfp4_s,
                                                    int row, int d, int H) {
  float v[8];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(yb[j]);
    v[2 * j] = f.x;
    v[2 * j + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  const __nv_fp8_storage_t se = __nv_cvt_float_to_fp8(amax * (ga / 6.f), __NV_SATFINITE, __NV_E4M3);
  const float sv = df_e4m3_to_f32(static_cast<uint8_t>(se));
  const float inv = (sv > 0.f) ? (ga / sv) : 0.f;
  uint8_t q4[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q4[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest);
  }
  *reinterpret_cast<uint32_t*>(nvfp4_q + (size_t)row * (H >> 1) + (d >> 1)) = *reinterpret_cast<const uint32_t*>(q4);
  if ((d & 8) == 0) {
    nvfp4_s[(size_t)row * (H >> 4) + (d >> 4)] = (uint8_t)se;
  }
}

// Gather proposal rows [1..k] from each sequence's [k+1] block into contiguous [S*k, H] (optional padded FP16 or fused NVFP4).
__global__ void df_gather_prop_k(const bf16* __restrict__ src, bf16* __restrict__ dst, __half* __restrict__ f16_out,
                                 int S, int k, int rows_pad, int blk_rows, int H,
                                 uint8_t* __restrict__ nvfp4_q,
                                 uint8_t* __restrict__ nvfp4_s,
                                 float nvfp4_ga) {
  const int prop_rows = S * k;
  const int tot_rows = (f16_out && rows_pad > prop_rows) ? rows_pad : prop_rows;
  if ((H & 7) == 0) {
    const int h8 = H >> 3;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)tot_rows * h8) return;
    const int r = (int)(idx / h8);
    const int d = (int)(idx - (size_t)r * h8) << 3;
    if (r >= prop_rows) {
      if (f16_out) *reinterpret_cast<uint4*>(f16_out + (size_t)r * H + d) = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const int s = r / k;
    const int e = r % k;
    k::gl_pdl_wait();
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + (size_t)(s * blk_rows + 1 + e) * H + d));
    k::gl_pdl_trigger();
    if (dst) *reinterpret_cast<uint4*>(dst + (size_t)r * H + d) = v;
    if (nvfp4_q && nvfp4_s && ((H & 255) == 0)) {
      df_pack_nvfp4_pair8(reinterpret_cast<const __nv_bfloat162*>(&v), nvfp4_ga, nvfp4_q, nvfp4_s, r, d, H);
    }
    if (f16_out) {
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
      __half2 hp[4] = {df_bf162_to_h2(bp[0]), df_bf162_to_h2(bp[1]),
                       df_bf162_to_h2(bp[2]), df_bf162_to_h2(bp[3])};
      *reinterpret_cast<uint4*>(f16_out + (size_t)r * H + d) = *reinterpret_cast<const uint4*>(hp);
    }
  } else {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t)tot_rows * H;
    if (i >= tot) return;
    const int r = (int)(i / H);
    const int d = (int)(i % H);
    if (r >= prop_rows) {
      if (f16_out) f16_out[i] = __float2half(0.f);
      return;
    }
    const int s = r / k;
    const int e = r % k;
    k::gl_pdl_wait();
    const bf16 b = src[(size_t)(s * blk_rows + 1 + e) * H + d];
    k::gl_pdl_trigger();
    dst[i] = b;
    if (f16_out) {
      const float fv = bf2f(b);
      f16_out[i] = __float2half_rn(fminf(fmaxf(fv, -65504.f), 65504.f));
    }
  }
}

// Register-resident 448-thread single-pass fused output conv (phase=1) + optional Split-K FP32 reduction +
// residual add into `h` + next RMSNorm into `next_out` (for H % 16 == 0, H / 16 <= 448, group_size == 16).
// Eliminates global re-read of h_blk AND eliminates reduce_sk_bf16_vec4_k launches on both o_proj & mlp_down!
__global__ void __launch_bounds__(448)
df_conv_finish_add_rmsnorm_reg16_k(bf16* __restrict__ h, const bf16* __restrict__ y,
                                   const bf16* __restrict__ delta, const bf16* __restrict__ base,
                                   const bf16* __restrict__ norm_w, bf16* __restrict__ next_out,
                                   int H, int block_rows, int tot_rows, float eps,
                                   const float* __restrict__ y_partial_f32, int sk_splits) {
  __shared__ float red[14];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int n16 = H >> 4;
  const bool active = (tid < n16);
  const int d = tid << 4;
  const int r_in_blk = row % block_rows;
  const int proj_dim = 4 * n16;

  bf16* hr = h + (size_t)row * H;
  const bf16* dr = delta + (size_t)row * proj_dim;
  const bf16* b0_p = base + (size_t)2 * H;
  const bf16* b1_p = base + (size_t)3 * H;

  // Preload h, delta, conv base, and norm_w BEFORE PDL wait (none depend on the preceding o_proj/mlp_down GEMV!).
  uint4 hv0 = make_uint4(0u, 0u, 0u, 0u), hv1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 b0_0 = make_uint4(0u, 0u, 0u, 0u), b0_1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 b1_0 = make_uint4(0u, 0u, 0u, 0u), b1_1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
  float k0 = 0.f, k1 = 0.f;
  if (active) {
    hv0 = *reinterpret_cast<const uint4*>(hr + d);
    hv1 = *reinterpret_cast<const uint4*>(hr + d + 8);
    b0_0 = __ldg(reinterpret_cast<const uint4*>(b0_p + d));
    b0_1 = __ldg(reinterpret_cast<const uint4*>(b0_p + d + 8));
    nw0 = __ldg(reinterpret_cast<const uint4*>(norm_w + d));
    nw1 = __ldg(reinterpret_cast<const uint4*>(norm_w + d + 8));
    k0 = bf2f(__ldg(dr + 2 * n16 + tid));
    if (r_in_blk >= 1) {
      b1_0 = __ldg(reinterpret_cast<const uint4*>(b1_p + d));
      b1_1 = __ldg(reinterpret_cast<const uint4*>(b1_p + d + 8));
      k1 = bf2f(__ldg(dr + 3 * n16 + tid));
    }
  }

  k::gl_pdl_wait();

  auto load_y16 = [&](int r_idx, __nv_bfloat162 (&dst0)[4], __nv_bfloat162 (&dst1)[4]) {
    if (y_partial_f32 != nullptr && sk_splits > 1) {
      const size_t split_stride = (size_t)tot_rows * H;
      const size_t base_off = (size_t)r_idx * H + d;
      float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 s3 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int s = 0; s < sk_splits; ++s) {
        const float* sp = y_partial_f32 + (size_t)s * split_stride + base_off;
        const float4 a0 = *reinterpret_cast<const float4*>(sp);
        const float4 a1 = *reinterpret_cast<const float4*>(sp + 4);
        const float4 a2 = *reinterpret_cast<const float4*>(sp + 8);
        const float4 a3 = *reinterpret_cast<const float4*>(sp + 12);
        s0.x += a0.x; s0.y += a0.y; s0.z += a0.z; s0.w += a0.w;
        s1.x += a1.x; s1.y += a1.y; s1.z += a1.z; s1.w += a1.w;
        s2.x += a2.x; s2.y += a2.y; s2.z += a2.z; s2.w += a2.w;
        s3.x += a3.x; s3.y += a3.y; s3.z += a3.z; s3.w += a3.w;
      }
      dst0[0] = __floats2bfloat162_rn(s0.x, s0.y);
      dst0[1] = __floats2bfloat162_rn(s0.z, s0.w);
      dst0[2] = __floats2bfloat162_rn(s1.x, s1.y);
      dst0[3] = __floats2bfloat162_rn(s1.z, s1.w);
      dst1[0] = __floats2bfloat162_rn(s2.x, s2.y);
      dst1[1] = __floats2bfloat162_rn(s2.z, s2.w);
      dst1[2] = __floats2bfloat162_rn(s3.x, s3.y);
      dst1[3] = __floats2bfloat162_rn(s3.z, s3.w);
    } else {
      const bf16* yr = y + (size_t)r_idx * H + d;
      const uint4 v0 = *reinterpret_cast<const uint4*>(yr);
      const uint4 v1 = *reinterpret_cast<const uint4*>(yr + 8);
      *reinterpret_cast<uint4*>(dst0) = v0;
      *reinterpret_cast<uint4*>(dst1) = v1;
    }
  };

  float sq = 0.f;
  __nv_bfloat162 oh0[4], oh1[4];
  if (active) {
    __nv_bfloat162 y0[4], y1[4];
    load_y16(row, y0, y1);
    __nv_bfloat162 yp0[4], yp1[4];
    if (r_in_blk >= 1) load_y16(row - 1, yp0, yp1);

    const __nv_bfloat162* hp0 = reinterpret_cast<const __nv_bfloat162*>(&hv0);
    const __nv_bfloat162* hp1 = reinterpret_cast<const __nv_bfloat162*>(&hv1);
    const __nv_bfloat162* b0p0 = reinterpret_cast<const __nv_bfloat162*>(&b0_0);
    const __nv_bfloat162* b0p1 = reinterpret_cast<const __nv_bfloat162*>(&b0_1);
    const __nv_bfloat162* b1p0 = reinterpret_cast<const __nv_bfloat162*>(&b1_0);
    const __nv_bfloat162* b1p1 = reinterpret_cast<const __nv_bfloat162*>(&b1_1);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp0[j]);
      const float2 fy = __bfloat1622float2(y0[j]);
      const float2 fb0 = __bfloat1622float2(b0p0[j]);
      float c0 = (fb0.x + k0) * fy.x;
      float c1 = (fb0.y + k0) * fy.y;
      if (r_in_blk >= 1) {
        const float2 fyp = __bfloat1622float2(yp0[j]);
        const float2 fb1 = __bfloat1622float2(b1p0[j]);
        c0 += (fb1.x + k1) * fyp.x;
        c1 += (fb1.y + k1) * fyp.y;
      }
      const __nv_bfloat162 nh = __floats2bfloat162_rn(fh.x + bf2f(f2bf(c0)), fh.y + bf2f(f2bf(c1)));
      oh0[j] = nh;
      const float2 fn = __bfloat1622float2(nh);
      sq += fn.x * fn.x + fn.y * fn.y;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp1[j]);
      const float2 fy = __bfloat1622float2(y1[j]);
      const float2 fb0 = __bfloat1622float2(b0p1[j]);
      float c0 = (fb0.x + k0) * fy.x;
      float c1 = (fb0.y + k0) * fy.y;
      if (r_in_blk >= 1) {
        const float2 fyp = __bfloat1622float2(yp1[j]);
        const float2 fb1 = __bfloat1622float2(b1p1[j]);
        c0 += (fb1.x + k1) * fyp.x;
        c1 += (fb1.y + k1) * fyp.y;
      }
      const __nv_bfloat162 nh = __floats2bfloat162_rn(fh.x + bf2f(f2bf(c0)), fh.y + bf2f(f2bf(c1)));
      oh1[j] = nh;
      const float2 fn = __bfloat1622float2(nh);
      sq += fn.x * fn.x + fn.y * fn.y;
    }
    *reinterpret_cast<uint4*>(hr + d) = *reinterpret_cast<const uint4*>(oh0);
    *reinterpret_cast<uint4*>(hr + d + 8) = *reinterpret_cast<const uint4*>(oh1);
  }

  const float rs = rsqrtf(cu::block_allreduce<14>(sq, red, 0.f) / (float)H + eps);
  k::gl_pdl_trigger();
  if (active) {
    const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
    const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
    __nv_bfloat162 np0[4], np1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(oh0[j]);
      const float2 fw = __bfloat1622float2(wp0[j]);
      np0[j] = __floats2bfloat162_rn(fh.x * rs * fw.x, fh.y * rs * fw.y);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(oh1[j]);
      const float2 fw = __bfloat1622float2(wp1[j]);
      np1[j] = __floats2bfloat162_rn(fh.x * rs * fw.x, fh.y * rs * fw.y);
    }
    bf16* nr = next_out + (size_t)row * H;
    *reinterpret_cast<uint4*>(nr + d) = *reinterpret_cast<const uint4*>(np0);
    *reinterpret_cast<uint4*>(nr + d + 8) = *reinterpret_cast<const uint4*>(np1);
  }
}

// Fused output conv (phase=1) + residual add into `h` + next RMSNorm into `next_out` (1 kernel instead of 3!).
// Grid: rows, Block: 256 (each thread handles 8-bf16 vectors -> H=6656 = 832 vectors).
__global__ void df_conv_finish_add_rmsnorm_k(bf16* __restrict__ h, const bf16* __restrict__ y,
                                             const bf16* __restrict__ delta, const bf16* __restrict__ base,
                                             const bf16* __restrict__ norm_w, bf16* __restrict__ next_out,
                                             int H, int block_rows, int group_size, float eps) {
  __shared__ float red[8];
  const int row = blockIdx.x;
  const int r_in_blk = row % block_rows;
  const int num_groups = H / group_size;
  const int proj_dim = 4 * num_groups;
  bf16* hr = h + (size_t)row * H;
  const bf16* yr = y + (size_t)row * H;
  const bf16* yr_prev = (r_in_blk >= 1) ? (y + (size_t)(row - 1) * H) : nullptr;
  const bf16* dr = delta + (size_t)row * proj_dim;
  const bf16* b0_p = base + (size_t)2 * H;  // phase=1, tap=0
  const bf16* b1_p = base + (size_t)3 * H;  // phase=1, tap=1

  float sq = 0.f;
  for (int d = threadIdx.x * 8; d < H; d += blockDim.x * 8) {
    const int grp = d / group_size;  // group_size=16, aligned to 8 -> all 8 elems share same group!
    const float k0 = bf2f(dr[2 * num_groups + grp]);
    const float k1 = (yr_prev != nullptr) ? bf2f(dr[3 * num_groups + grp]) : 0.f;

    const uint4 hv = *reinterpret_cast<const uint4*>(hr + d);
    const uint4 yv = *reinterpret_cast<const uint4*>(yr + d);
    const uint4 b0v = *reinterpret_cast<const uint4*>(b0_p + d);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);

    uint4 ypv, b1v;
    const __nv_bfloat162* ypp = nullptr;
    const __nv_bfloat162* b1p = nullptr;
    if (yr_prev) {
      ypv = *reinterpret_cast<const uint4*>(yr_prev + d);
      b1v = *reinterpret_cast<const uint4*>(b1_p + d);
      ypp = reinterpret_cast<const __nv_bfloat162*>(&ypv);
      b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
    }

    __nv_bfloat162 oh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp[j]);
      const float2 fy = __bfloat1622float2(yp[j]);
      const float2 fb0 = __bfloat1622float2(b0p[j]);
      float c0 = (fb0.x + k0) * fy.x;
      float c1 = (fb0.y + k0) * fy.y;
      if (yr_prev) {
        const float2 fyp = __bfloat1622float2(ypp[j]);
        const float2 fb1 = __bfloat1622float2(b1p[j]);
        c0 += (fb1.x + k1) * fyp.x;
        c1 += (fb1.y + k1) * fyp.y;
      }
      // Round conv output to bf16 before residual add to match unfused path
      const float nh0 = fh.x + bf2f(f2bf(c0));
      const float nh1 = fh.y + bf2f(f2bf(c1));
      const __nv_bfloat162 nh = __floats2bfloat162_rn(nh0, nh1);
      oh[j] = nh;
      const float2 fn = __bfloat1622float2(nh);
      sq += fn.x * fn.x + fn.y * fn.y;
    }
    *reinterpret_cast<uint4*>(hr + d) = *reinterpret_cast<const uint4*>(oh);
  }
  const float rs = rsqrtf(cu::block_allreduce<8>(sq, red, 0.f) / (float)H + eps);
  bf16* nr = next_out + (size_t)row * H;
  for (int d = threadIdx.x * 8; d < H; d += blockDim.x * 8) {
    const uint4 hv = *reinterpret_cast<const uint4*>(hr + d);
    const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + d);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __nv_bfloat162 np[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp[j]);
      const float2 fw = __bfloat1622float2(wp[j]);
      np[j] = __floats2bfloat162_rn(fh.x * rs * fw.x, fh.y * rs * fw.y);
    }
    *reinterpret_cast<uint4*>(nr + d) = *reinterpret_cast<const uint4*>(np);
  }
}

// Vectorized 8-bf16 grouped 2-tap dynamic depthwise convolution (phase 0 = input, optional direct padded FP16 or fused NVFP4 output, STACK:0).
__global__ void df_grouped_conv_vec_k(const bf16* __restrict__ x, const bf16* __restrict__ delta,
                                      const bf16* __restrict__ base, bf16* __restrict__ y, __half* __restrict__ f16_out,
                                      int rows, int rows_pad, int H, int block_rows, int group_size,
                                      uint8_t* __restrict__ nvfp4_q,
                                      uint8_t* __restrict__ nvfp4_s,
                                      float nvfp4_ga) {
  const int h8 = H >> 3;
  const int tot_rows = (f16_out && rows_pad > rows) ? rows_pad : rows;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)tot_rows * h8) return;
  const int row = (int)(idx / h8);
  const int d = (int)(idx % h8) << 3;
  if (row >= rows) {
    if (f16_out) *reinterpret_cast<uint4*>(f16_out + (size_t)row * H + d) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int num_groups = H / group_size;
  const int grp = d / group_size;
  const int r_in_blk = row % block_rows;
  const int proj_dim = 4 * num_groups;

  const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)row * H + d);
  const uint4 b0v = __ldg(reinterpret_cast<const uint4*>(base + d));
  const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
  const uint32_t b0a[4] = {b0v.x, b0v.y, b0v.z, b0v.w};

  uint32_t xpa[4] = {0u, 0u, 0u, 0u};
  uint32_t b1a[4] = {0u, 0u, 0u, 0u};
  if (r_in_blk >= 1) {
    const uint4 xpv = *reinterpret_cast<const uint4*>(x + (size_t)(row - 1) * H + d);
    const uint4 b1v = __ldg(reinterpret_cast<const uint4*>(base + H + d));
    xpa[0] = xpv.x; xpa[1] = xpv.y; xpa[2] = xpv.z; xpa[3] = xpv.w;
    b1a[0] = b1v.x; b1a[1] = b1v.y; b1a[2] = b1v.z; b1a[3] = b1v.w;
  }
  // Only delta depends on the immediately preceding conv.proj GEMM; x and base preloaded before PDL wait!
  k::gl_pdl_wait();
  const float k0 = bf2f(delta[(size_t)row * proj_dim + grp]);
  const float k1 = (r_in_blk >= 1) ? bf2f(delta[(size_t)row * proj_dim + num_groups + grp]) : 0.f;
  __nv_bfloat162 yb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[j]));
    const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0a[j]));
    float o0 = (fb0.x + k0) * fx.x;
    float o1 = (fb0.y + k0) * fx.y;
    if (r_in_blk >= 1) {
      const float2 fxp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xpa[j]));
      const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1a[j]));
      o0 += (fb1.x + k1) * fxp.x;
      o1 += (fb1.y + k1) * fxp.y;
    }
    yb[j] = __floats2bfloat162_rn(o0, o1);
  }
  k::gl_pdl_trigger();
  if (y) *reinterpret_cast<uint4*>(y + (size_t)row * H + d) = *reinterpret_cast<const uint4*>(yb);
  if (nvfp4_q && nvfp4_s && ((H & 255) == 0)) {
    df_pack_nvfp4_pair8(yb, nvfp4_ga, nvfp4_q, nvfp4_s, row, d, H);
  }
  if (f16_out) {
    __half2 hp[4] = {df_bf162_to_h2(yb[0]), df_bf162_to_h2(yb[1]),
                     df_bf162_to_h2(yb[2]), df_bf162_to_h2(yb[3])};
    *reinterpret_cast<uint4*>(f16_out + (size_t)row * H + d) = *reinterpret_cast<const uint4*>(hp);
  }
}

// Single-pass 1-CTA-per-row exact Top-16 over [M, V] fp32 logits for high-batch DFlash-2 (M >= 48).
// Eliminates intermediate part_ids/part_vals global traffic and stage-2 launch overhead (STACK:0, LOCAL:0).
__global__ void __launch_bounds__(256)
df_topk16_single_row_k(const float* __restrict__ logits, int V,
                       int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
  constexpr int K = 16;
  const int m = blockIdx.x;
  const float* row = logits + (size_t)m * V;

  __shared__ float s_vals[8];
  __shared__ int32_t s_ids[8];

  float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t ti[4] = {0, 0, 0, 0};
  auto push_cand = [&](float v, int32_t i) {
    if (v > tv[3]) {
      tv[3] = v; ti[3] = i;
      if (tv[3] > tv[2]) { float fv = tv[2]; int32_t fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
      if (tv[2] > tv[1]) { float fv = tv[1]; int32_t fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
      if (tv[1] > tv[0]) { float fv = tv[0]; int32_t fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
    }
  };

  auto scan_row = [&](float upper_val, int32_t upper_id, bool bounded) {
    tv[0] = tv[1] = tv[2] = tv[3] = -INFINITY;
    ti[0] = ti[1] = ti[2] = ti[3] = 0;
    auto accept = [&](float v, int32_t idx) {
      if (!bounded || v < upper_val || (v == upper_val && idx > upper_id)) push_cand(v, idx);
    };
    if ((V & 3) == 0) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      const int V4 = V >> 2;
      for (int i4 = threadIdx.x; i4 < V4; i4 += blockDim.x) {
        const float4 v4 = __ldg(row4 + i4);
        const int base = i4 << 2;
        accept(v4.x, base);
        accept(v4.y, base + 1);
        accept(v4.z, base + 2);
        accept(v4.w, base + 3);
      }
    } else {
      for (int i = threadIdx.x; i < V; i += blockDim.x) accept(row[i], i);
    }
  };

  k::gl_pdl_wait();
  scan_row(INFINITY, -1, false);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  int cur = 0;
  for (int k = 0; k < K; ++k) {
    float v = (cur < 4) ? tv[cur] : -INFINITY;
    int32_t id = (cur < 4) ? ti[cur] : -1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) {
      s_vals[warp] = v;
      s_ids[warp] = id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = s_vals[0];
      int32_t bi = s_ids[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float ov = s_vals[w];
        const int32_t oi = s_ids[w];
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      s_vals[0] = bv;
      s_ids[0] = bi;
      out_ids[(size_t)m * K + k] = bi;
      out_vals[(size_t)m * K + k] = bv;
    }
    __syncthreads();
    const float win_val = s_vals[0];
    const int32_t win_id = s_ids[0];
    if (cur < 4 && ti[cur] == win_id) {
      ++cur;
      if (cur == 4 && k + 1 < K) {
        scan_row(win_val, win_id, true);
        cur = 0;
      }
    }
  }
}

// Per-row Top-16 over [M, V] fp32 logits (float4 vectorized + warp-shuffle 2-stage: 32 barriers vs 144/160!).
__global__ void __launch_bounds__(128)
df_topk16_stage1_k(const float* __restrict__ logits, int V,
                   int32_t* __restrict__ part_ids, float* __restrict__ part_vals) {
  constexpr int K = 16;
  const int m = blockIdx.y;
  const int ch = blockIdx.x;
  const float* row = logits + (size_t)m * V;
  const int chunk_sz = (((V + 63) / 64) + 3) & ~3;
  const int lo = ch * chunk_sz;
  const int hi = min(V, lo + chunk_sz);

  __shared__ float s_vals[4];
  __shared__ int32_t s_ids[4];

  float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t ti[4] = {0, 0, 0, 0};
  auto push_cand = [&](float v, int32_t i) {
    if (v > tv[3]) {
      tv[3] = v; ti[3] = i;
      if (tv[3] > tv[2]) { float fv = tv[2]; int32_t fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
      if (tv[2] > tv[1]) { float fv = tv[1]; int32_t fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
      if (tv[1] > tv[0]) { float fv = tv[0]; int32_t fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
    }
  };

  k::gl_pdl_wait();
  if (lo < hi && ((lo & 3) == 0) && ((hi & 3) == 0)) {
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int lo4 = lo >> 2, hi4 = hi >> 2;
    for (int i4 = lo4 + threadIdx.x; i4 < hi4; i4 += blockDim.x) {
      const float4 v4 = __ldg(row4 + i4);
      const int base = i4 << 2;
      push_cand(v4.x, base);
      push_cand(v4.y, base + 1);
      push_cand(v4.z, base + 2);
      push_cand(v4.w, base + 3);
    }
  } else {
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      push_cand(row[i], i);
    }
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  int cur = 0;
  for (int k = 0; k < K; ++k) {
    float v = (cur < 4) ? tv[cur] : -INFINITY;
    int32_t id = (cur < 4) ? ti[cur] : -1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) {
      s_vals[warp] = v;
      s_ids[warp] = id;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = s_vals[0];
      int32_t bi = s_ids[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        const float ov = s_vals[w];
        const int32_t oi = s_ids[w];
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      s_ids[0] = bi;
      part_ids[((size_t)m * 64 + ch) * K + k] = bi;
      part_vals[((size_t)m * 64 + ch) * K + k] = bv;
    }
    __syncthreads();
    const int32_t win_id = s_ids[0];
    if (cur < 4 && ti[cur] == win_id) ++cur;
  }
}

__global__ void __launch_bounds__(256)
df_topk16_stage2_k(const int32_t* __restrict__ part_ids, const float* __restrict__ part_vals,
                   int M, int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
  constexpr int K = 16;
  constexpr int N = 64 * K;
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  const int m = blockIdx.x;
  if (m >= M) return;
  const int32_t* pids = part_ids + (size_t)m * N;
  const float* pvals = part_vals + (size_t)m * N;
  k::gl_pdl_wait();
  const float4 lv4 = __ldg(reinterpret_cast<const float4*>(pvals) + threadIdx.x);
  const int4 li4 = __ldg(reinterpret_cast<const int4*>(pids) + threadIdx.x);
  float lv[4] = {lv4.x, lv4.y, lv4.z, lv4.w};
  int32_t li[4] = {li4.x, li4.y, li4.z, li4.w};

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t bi = -1;
    int bj = -1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bj = j; }
    }
    float wv = bv;
    int32_t wi = bi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
      if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
    }
    if (lane == 0) {
      sv[warp] = wv;
      si[warp] = wi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float gv = sv[0];
      int32_t gi = si[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        const float ov = sv[w];
        const int32_t oi = si[w];
        if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
      }
      si[0] = gi;
      out_ids[(size_t)m * K + k] = gi;
      out_vals[(size_t)m * K + k] = gv;
    }
    __syncthreads();
    const int32_t win = si[0];
    if (bj >= 0 && li[bj] == win) lv[bj] = -INFINITY;
  }
}

// Shared-SMEM 1-CTA-per-row warp-shuffle transition scorer for rank == 256:
// Loads 16 succ_cb rows ONCE into SMEM (8 KiB) across all 16 predecessors -> 9x fewer HBM reads on 103 MB codebook,
// 1 __syncthreads() instead of 32/CTA x 16 CTAs, vectorized uint4 loads, coalesced 16-lane float stores!
__global__ void __launch_bounds__(512)
df_score_edges_r256_k(const bf16* __restrict__ pred_cb, const bf16* __restrict__ succ_cb,
                      const bf16* __restrict__ proj_h, const int32_t* __restrict__ cand_ids,
                      const float* __restrict__ unary, const int32_t* __restrict__ anchors,
                      int S, int k_slots, float* __restrict__ scores) {
  constexpr int K = 16;
  constexpr int R = 256;
  __shared__ __align__(16) bf16 s_succ[K][R];
  __shared__ float s_un[K];
  const int row = blockIdx.x;
  if (row >= S * k_slots) return;
  const int warp = threadIdx.x >> 5;  // 0..15
  const int lane = threadIdx.x & 31;  // 0..31
  const int d = lane << 3;            // 0, 8, ..., 248

  k::gl_pdl_wait();

  const int32_t cid = __ldg(cand_ids + (size_t)row * K + warp);
  *reinterpret_cast<uint4*>(&s_succ[warp][d]) = __ldg(reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * R + d));
  if (lane == 0) s_un[warp] = __ldg(unary + (size_t)row * K + warp);
  __syncthreads();

  const int b = row / k_slots;
  const int e = row - b * k_slots;
  const int p = warp;
  if (e == 0 && p > 0) return;

  const int32_t pred_id = (e == 0) ? __ldg(anchors + b) : __ldg(cand_ids + (size_t)(b * k_slots + (e - 1)) * K + p);
  const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pred_cb + (size_t)pred_id * R + d));
  const uint4 hv = __ldg(reinterpret_cast<const uint4*>(proj_h + (size_t)row * R + d));
  const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
  const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
  float ph[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fp = __bfloat1622float2(pp[j]);
    const float2 fh = __bfloat1622float2(hp[j]);
    ph[2 * j] = fp.x * fh.x;
    ph[2 * j + 1] = fp.y * fh.y;
  }

  float my_score = 0.f;
#pragma unroll
  for (int c = 0; c < K; ++c) {
    const uint4 sv = *reinterpret_cast<const uint4*>(&s_succ[c][d]);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fs = __bfloat1622float2(sp[j]);
      acc = fmaf(ph[2 * j], fs.x, fmaf(ph[2 * j + 1], fs.y, acc));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == c) my_score = s_un[c] + acc;
  }
  k::gl_pdl_trigger();
  if (lane < K) {
    scores[((size_t)row * K + p) * K + lane] = my_score;
  }
}

// Score K x K transitions for CandidateSelector (general-rank fallback):
//   score[b, e, p, c] = unary[b, e, c] + dot(pred_cb[pred_id] * proj_h[b, e], succ_cb[cand[b, e, c]])
__global__ void df_score_edges_k(const bf16* __restrict__ pred_cb, const bf16* __restrict__ succ_cb,
                                 const bf16* __restrict__ proj_h, const int32_t* __restrict__ cand_ids,
                                 const float* __restrict__ unary, const int32_t* __restrict__ anchors,
                                 int S, int k_slots, int rank, float* __restrict__ scores) {
  constexpr int K = 16;
  __shared__ float red[8];
  const int row = blockIdx.x;
  const int p = blockIdx.y;
  const int r = threadIdx.x;
  if (row >= S * k_slots || r >= rank) return;
  const int b = row / k_slots;
  const int e = row % k_slots;
  if (e == 0 && p > 0) return;

  const int32_t pred_id = (e == 0) ? anchors[b] : cand_ids[(size_t)(b * k_slots + (e - 1)) * K + p];
  const float ph = bf2f(pred_cb[(size_t)pred_id * rank + r]) * bf2f(proj_h[(size_t)row * rank + r]);

  const int32_t* cands = cand_ids + (size_t)row * K;
  const float* un = unary + (size_t)row * K;
  float* out = scores + ((size_t)row * K + p) * K;

  for (int c = 0; c < K; ++c) {
    const int32_t cid = cands[c];
    const float prod = ph * bf2f(succ_cb[(size_t)cid * rank + r]);
    const float dot = cu::block_allreduce<8>(prod, red, 0.f);
    if (r == 0) out[c] = un[c] + dot;
  }
}

// In-place sequential ring KV compaction for 5 DFlash-2 layers after tree verification.
__global__ void df_compact_ring_kv_k(bf16* const* __restrict__ ring_k_ptrs, bf16* const* __restrict__ ring_v_ptrs,
                                     int kv_dim, int ring_cap, int64_t pos0,
                                     const int16_t* __restrict__ acc_nodes, int n_keep) {
  const int l = blockIdx.x;
  const int tid = threadIdx.x;
  const int vecs = kv_dim >> 3;  // 1024 / 8 = 128 uint4 vectors
  if (l >= 5 || tid >= vecs) return;
  bf16* rk = ring_k_ptrs[l];
  bf16* rv = ring_v_ptrs[l];
  for (int j = 1; j < n_keep; ++j) {
    const int src_node = (int)acc_nodes[j];
    if (src_node != j) {
      const int src_slot = (int)((pos0 + src_node) % ring_cap);
      const int dst_slot = (int)((pos0 + j) % ring_cap);
      const uint4 vk = *reinterpret_cast<const uint4*>(rk + (size_t)src_slot * kv_dim + tid * 8);
      const uint4 vv = *reinterpret_cast<const uint4*>(rv + (size_t)src_slot * kv_dim + tid * 8);
      *reinterpret_cast<uint4*>(rk + (size_t)dst_slot * kv_dim + tid * 8) = vk;
      *reinterpret_cast<uint4*>(rv + (size_t)dst_slot * kv_dim + tid * 8) = vv;
    }
    __syncthreads();
  }
}

bool env_on_df(const char* name, bool def) {
  const char* v = getenv(name);
  if (!v || !*v) return def;
  return std::atoi(v) != 0;
}

}  // namespace

const char* dflash2_dir() {
  const char* v = getenv("HIVE_GLIMMER_DFLASH2_DIR");
  return (v && *v && std::strcmp(v, "0") != 0) ? v : nullptr;
}

int dflash2_max_drafts() {
  int k = 15;
  if (const char* v = getenv("HIVE_GLIMMER_DFLASH2_K"); v && *v) k = std::clamp(std::atoi(v), 1, 15);
  if (const char* m = getenv("HIVE_GLIMMER_MTP_K"); m && *m) k = std::min(k, std::clamp(std::atoi(m), 0, 15));
  return k;
}

std::string dflash2_cache_identity() {
  const char* dir = dflash2_dir();
  if (!dir) return {};
  std::map<std::string, std::string> files;
  if (std::filesystem::exists(dir)) {
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
      const auto ext = e.path().extension();
      if (e.is_regular_file() && (ext == ".json" || ext == ".safetensors")) {
        files[e.path().filename().string()] =
            std::to_string(e.file_size()) + ":" + std::to_string(e.last_write_time().time_since_epoch().count());
      }
    }
  }
  std::string id = "\nGlimmerDFlash2-v3:" + std::string(dir);
  for (const auto& [name, val] : files) id += "\n" + name + ":" + val;
  return id;
}

namespace {
inline float bf16_u16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}
}  // namespace

HiDraftStore::HiDraftStore() {
  const char* v = getenv("HIVE_GLIMMER_HIDRAFT_MAX_PAGES");
  if (v && *v) max_pages = std::clamp(atoi(v), 64, 16384);
  partial_k.resize(kPageElems);
  partial_v.resize(kPageElems);
}

void HiDraftStore::wait_idle() {
  std::unique_lock<std::mutex> lk(mu);
  cv.wait(lk, [&] { return pending_jobs == 0; });
}

void HiDraftStore::reset() {
  gen.fetch_add(1, std::memory_order_acq_rel);
  wait_idle();
  pages.clear();
  partial_page = -1;
  partial_fill = 0;
  q_count = 0;
  q_head = 0;
  last_selected.clear();
  last_scored_len = -1;
  last_decision_valid = false;
  ++version;
}

void HiDraftStore::truncate_to(int64_t target) {
  if (target <= 0) {
    reset();
    return;
  }
  gen.fetch_add(1, std::memory_order_acq_rel);
  wait_idle();
  const int64_t keep_pages = target / kPageTok;
  if ((int64_t)pages.size() > keep_pages) {
    pages.resize((size_t)keep_pages);
  }
  const int rem = (int)(target % kPageTok);
  if (partial_page > keep_pages) {
    partial_page = -1;
    partial_fill = 0;
  } else if (partial_page == keep_pages && partial_fill > rem) {
    partial_fill = rem;
  }
  last_selected.clear();
  last_scored_len = -1;
  last_decision_valid = false;
  ++version;
}

void HiDraftStore::ingest_rows(int64_t pos0, int rows, const uint16_t* raw_k, const uint16_t* raw_v,
                               const float* gpu_page_means) {
  if (rows <= 0 || !raw_k || !raw_v) return;
  auto finish_norm = [](Page& pg) {
    float sq = 0.f;
    for (int d = 0; d < kKvDim; ++d) sq += pg.k_mean[d] * pg.k_mean[d];
    pg.k_norm_inv = (sq > 1e-12f) ? (1.f / std::sqrt(sq)) : 0.f;
  };
  auto commit_page = [&](int64_t pid, const uint16_t* pk, const uint16_t* pv) {
    if (pid < 0 || pid >= max_pages) return;
    if ((int64_t)pages.size() <= pid) pages.resize((size_t)pid + 1);
    Page& pg = pages[(size_t)pid];
    pg.k_raw.assign(pk, pk + kPageElems);
    pg.v.assign(pv, pv + kPageElems);
    pg.k_mean.fill(0.f);
    // Compute layer-0 mean pre-RoPE k_norm(K) over 64 tokens for semantic page scoring.
    for (int t = 0; t < kPageTok; ++t) {
      const uint16_t* row = pk + (size_t)t * kKvDim;
      for (int d = 0; d < kKvDim; ++d) pg.k_mean[d] += bf16_u16_to_f32(row[d]);
    }
    const float inv = 1.f / (float)kPageTok;
    for (int d = 0; d < kKvDim; ++d) pg.k_mean[d] *= inv;
    finish_norm(pg);
    pg.valid = true;
    ++version;
  };

  int r = 0;
  int gpu_page_idx = 0;
  while (r < rows) {
    const int64_t pos = pos0 + r;
    const int64_t pid = pos / kPageTok;
    const int off = (int)(pos % kPageTok);
    const int take = std::min(rows - r, kPageTok - off);
    if (pid >= max_pages) break;

    if (off == 0 && take == kPageTok) {
      // Fast aligned full-page ingest directly from [5, rows, kv_dim] into Page.
      if ((int64_t)pages.size() <= pid) pages.resize((size_t)pid + 1);
      Page& pg = pages[(size_t)pid];
      pg.k_raw.resize(kPageElems);
      pg.v.resize(kPageElems);
      for (int l = 0; l < kLayers; ++l) {
        const size_t src_off = ((size_t)l * rows + r) * kKvDim;
        const size_t dst_off = (size_t)l * kPageLayerElems;
        memcpy(pg.k_raw.data() + dst_off, raw_k + src_off, kPageLayerElems * sizeof(uint16_t));
        memcpy(pg.v.data() + dst_off, raw_v + src_off, kPageLayerElems * sizeof(uint16_t));
      }
      if (gpu_page_means != nullptr && (pos0 % kPageTok) == 0) {
        memcpy(pg.k_mean.data(), gpu_page_means + (size_t)gpu_page_idx * kKvDim, kKvDim * sizeof(float));
      } else {
        pg.k_mean.fill(0.f);
        for (int t = 0; t < kPageTok; ++t) {
          const uint16_t* row = pg.k_raw.data() + (size_t)t * kKvDim;
          for (int d = 0; d < kKvDim; ++d) pg.k_mean[d] += bf16_u16_to_f32(row[d]);
        }
        const float inv = 1.f / (float)kPageTok;
        for (int d = 0; d < kKvDim; ++d) pg.k_mean[d] *= inv;
      }
      finish_norm(pg);
      pg.valid = true;
      if (partial_page == pid) {
        partial_page = -1;
        partial_fill = 0;
      }
      ++version;
      ++gpu_page_idx;
    } else {
      if (partial_page != pid) {
        partial_page = pid;
        partial_fill = (off == 0) ? 0 : -1;  // only complete pages started cleanly at offset 0
      }
      if (partial_fill == off) {
        for (int l = 0; l < kLayers; ++l) {
          const size_t src_off = ((size_t)l * rows + r) * kKvDim;
          const size_t dst_off = ((size_t)l * kPageTok + off) * kKvDim;
          memcpy(partial_k.data() + dst_off, raw_k + src_off, (size_t)take * kKvDim * sizeof(uint16_t));
          memcpy(partial_v.data() + dst_off, raw_v + src_off, (size_t)take * kKvDim * sizeof(uint16_t));
        }
        partial_fill += take;
        if (partial_fill == kPageTok) {
          commit_page(pid, partial_k.data(), partial_v.data());
          partial_page = -1;
          partial_fill = 0;
        }
      }
    }
    r += take;
  }
}

void HiDraftStore::push_q(const float* q_summary) {
  if (!q_summary) return;
  memcpy(q_ring[q_head].data(), q_summary, kKvDim * sizeof(float));
  q_head = (q_head + 1) % kQRing;
  if (q_count < kQRing) ++q_count;
}

int HiDraftStore::select_pages(int64_t cur_len, std::vector<int32_t>& out_pages) {
  out_pages.clear();
  if (cur_len < kMinLen) return 0;
  // Require at least one Q tap from layer-0 draft query before evicting recent local context.
  if (q_count == 0) return 0;
  wait_idle();

  const int64_t local_start = std::max<int64_t>(0, cur_len - kLocalTok);
  const int32_t far_limit = (int32_t)std::min<int64_t>((int64_t)pages.size(), local_start / kPageTok);
  if (far_limit <= 0) return 0;

  // Reuse recent selection (including "stay local") for up to 64 generated tokens (~10-15 steps).
  if (last_decision_valid && last_scored_len >= 0 && cur_len >= last_scored_len &&
      (cur_len - last_scored_len) < 64 &&
      (last_selected.empty() || last_selected.back() < far_limit)) {
    out_pages = last_selected;
    return (int)out_pages.size();
  }

  std::array<float, kKvDim> q{};
  const float inv = 1.f / (float)q_count;
  for (int i = 0; i < q_count; ++i) {
    for (int d = 0; d < kKvDim; ++d) q[d] += q_ring[i][d] * inv;
  }
  float q_sq = 0.f;
  for (int d = 0; d < kKvDim; ++d) q_sq += q[d] * q[d];
  const float q_norm_inv = (q_sq > 1e-12f) ? (1.f / std::sqrt(q_sq)) : 0.f;
  if (q_norm_inv == 0.f) return 0;

  // Compare distant pages (outside contiguous 2048 window) against the evicted [1024..2048] local band.
  // Only activate HiDraft when distant pages clearly outperform the local band they would replace.
  static const float gate_ratio = [] {
    const char* v = getenv("HIVE_GLIMMER_HIDRAFT_GATE");
    return (v && *v) ? std::max(0.f, (float)std::atof(v)) : 1.08f;
  }();
  const int32_t win2048_lo = (int32_t)std::max<int64_t>(0, (cur_len - 2048) / kPageTok);

  struct Cand {
    float score;
    int32_t pid;
  };
  std::vector<Cand> cands;
  cands.reserve((size_t)far_limit);
  float local_band_sum = 0.f;
  int local_band_cnt = 0;
  float far_top4[4] = {-1e9f, -1e9f, -1e9f, -1e9f};
  int far_cnt = 0;

  for (int32_t p = 0; p < far_limit; ++p) {
    if (!pages[p].valid || pages[p].k_norm_inv == 0.f) continue;
    const auto& km = pages[p].k_mean;
    float dot = 0.f;
    for (int d = 0; d < kKvDim; ++d) dot += q[d] * km[d];
    const float cos_s = dot * q_norm_inv * pages[p].k_norm_inv;
    cands.push_back({cos_s, p});
    if (p >= win2048_lo) {
      local_band_sum += cos_s;
      ++local_band_cnt;
    } else {
      ++far_cnt;
      if (cos_s > far_top4[3]) {
        int pos = 3;
        while (pos > 0 && cos_s > far_top4[pos - 1]) {
          far_top4[pos] = far_top4[pos - 1];
          --pos;
        }
        far_top4[pos] = cos_s;
      }
    }
  }
  if (cands.empty() || far_cnt == 0) {
    last_selected.clear();
    last_scored_len = cur_len;
    last_decision_valid = true;
    return 0;
  }

  if (gate_ratio > 0.f && local_band_cnt > 0) {
    const int k_top = std::min(4, far_cnt);
    float far_sum = 0.f;
    for (int i = 0; i < k_top; ++i) far_sum += far_top4[i];
    const float far_mean = far_sum / (float)k_top;
    const float local_mean = local_band_sum / (float)local_band_cnt;
    if (far_mean <= local_mean * gate_ratio) {
      last_selected.clear();
      last_scored_len = cur_len;
      last_decision_valid = true;
      return 0;
    }
  }

  const int n_sel = std::min<int>((int)cands.size(), kTopPages);
  if ((int)cands.size() > n_sel) {
    std::partial_sort(cands.begin(), cands.begin() + n_sel, cands.end(),
                      [](const Cand& a, const Cand& b) {
                        return a.score != b.score ? a.score > b.score : a.pid > b.pid;
                      });
    cands.resize((size_t)n_sel);
  }
  // Restore original ascending position order (arXiv:2612.14420 Section 3.1 re-positioning).
  out_pages.resize((size_t)n_sel);
  for (int i = 0; i < n_sel; ++i) out_pages[i] = cands[i].pid;
  std::sort(out_pages.begin(), out_pages.end());
  last_selected = out_pages;
  last_scored_len = cur_len;
  last_decision_valid = true;
  return n_sel;
}

void GlimmerDFlash2State::alloc(int window, int kvd) {
  kv_dim = kvd;
  capacity = window + kRingExtra;
  length = 0;
  valid_lo = 0;
  const size_t bytes = (size_t)capacity * kv_dim * sizeof(bf16);
  for (int l = 0; l < kLayers; ++l) {
    key[l].alloc(bytes);
    value[l].alloc(bytes);
  }
  if (hidraft) hidraft->reset();
}

void GlimmerDFlash2State::truncate(int64_t committed) {
  HIVE_CHECK(committed >= 0 && committed <= length && length - committed <= kRingExtra,
             "glimmer-dflash2: rollback exceeds ring extra headroom");
  length = committed;
  if (valid_lo > length) valid_lo = length;
  if (hidraft) hidraft->truncate_to(committed);
}

void GlimmerDFlash2State::rewind_to(int64_t target) {
  if (target <= 0) {
    length = 0;
    valid_lo = 0;
    if (hidraft) hidraft->reset();
    return;
  }
  if (target > length) return;
  if (length - target <= kRingExtra) {
    length = target;
    if (valid_lo > length) valid_lo = length;
  } else {
    // Deep rewind past ring headroom: drop stale wrapped ring entries cleanly; target KV remains exact.
    length = target;
    valid_lo = target;
  }
  if (hidraft) hidraft->truncate_to(target);
}

struct GlimmerDFlash2::Impl {
  GlimmerDFlash2Config c;
  GlimmerConfig tc;
  k::Nvfp4Mat target_embed;
  k::Nvfp4Mat target_lm_head;
  const uint8_t* lm_head_mxfp8_q = nullptr;
  const uint8_t* lm_head_mxfp8_s = nullptr;
  Blas& blas;
  cudaStream_t st;
  size_t w_bytes = 0;
  bool graph_on = true;
  bool prefill_mxfp8 = true;
  bool cache_mxfp8 = false;

  DfNvfp4 fc;
  DfNvfp4 ctx_kv_all;  // concatenated 5-layer [K0, V0, K1, V1, ..., K4, V4] [10240, 6656]
  DevBuf k_norms_all;  // concatenated 5-layer k_norm [5, 128] bf16
  DevBuf hidden_norm, final_norm;
  std::array<DfLayer, 5> L;
  DevBuf sel_proj, pred_cb, succ_cb;

  static constexpr int kMaxDraftRows = 1024;
  static constexpr int kMaxBatch = 64;
  static constexpr int kLogitsChunk = 256;
  static constexpr int kMaxAttnSplits = 8;
  DevBuf w_deq;
  DevBuf x_f16;
  DevBuf inv_freq_d;
  DevBuf ctx_proj, ctx_norm, ctx_kv;
  DevBuf df_split_buf;
  DevBuf prop_in_slab_d;
  int32_t* ids_d_ptr = nullptr;
  int64_t* base_pos_d_ptr = nullptr;
  int64_t* valid_lo_d_ptr = nullptr;
  int32_t* anchors_d_ptr = nullptr;
  DevBuf h_blk, h_norm, h_conv, conv_delta, qkv_blk, q_blk, k_blk, v_blk, o_blk, gu_blk, act_blk, y_blk;
  DevBuf prop_h, logits_d, part_ids_d, part_vals_d, cand_ids_d, unary_d, proj_h_d, scores_d;
  DevBuf prop_out_small_d;
  DevBuf ring_kv_ptrs_d;
  const bf16** ring_k_ptrs_d_ptr = nullptr;
  const bf16** ring_v_ptrs_d_ptr = nullptr;
  DevBuf app_meta_slab_d;
  bf16** app_ring_k_d_ptr = nullptr;
  bf16** app_ring_v_d_ptr = nullptr;
  int32_t* app_row_seq_d_ptr = nullptr;
  int64_t* app_row_pos_d_ptr = nullptr;
  int64_t* app_row_slot_d_ptr = nullptr;
  // HiDraft double-buffered async GPU->Host capture + staging buffers.
  static constexpr int kHiSlots = 2;
  DevBuf raw_k_d[kHiSlots], raw_v_d[kHiSlots], hi_mean_d[kHiSlots];
  DevBuf hi_k_raw_d, hi_k_rope_d, hi_v_d, hi_n_far_d, q_tap_d;
  uint16_t* h_raw_k_pin[kHiSlots] = {};
  uint16_t* h_raw_v_pin[kHiSlots] = {};
  float* h_hi_mean_pin[kHiSlots] = {};
  uint16_t* h_hi_k_pin = nullptr;
  uint16_t* h_hi_v_pin = nullptr;
  cudaStream_t hi_copy_st = nullptr;
  cudaEvent_t hi_gpu_ev[kHiSlots] = {};
  cudaEvent_t hi_d2h_ev[kHiSlots] = {};
  int hi_slot_cursor = 0;

  struct HiJob {
    std::shared_ptr<HiDraftStore> store;
    uint64_t gen = 0;
    int64_t pos0 = 0;
    int rows = 0;
    int slot = 0;
    bool has_gpu_means = false;
  };
  std::mutex hi_q_mu;
  std::condition_variable hi_q_cv;
  std::deque<HiJob> hi_q;
  bool hi_slot_busy[kHiSlots] = {};
  bool hi_stop = false;
  std::thread hi_worker;

  const GlimmerDFlash2State* hi_staged_owner = nullptr;
  uint64_t hi_staged_ver = 0;
  std::vector<int32_t> hi_staged_pages;
  const GlimmerDFlash2State* last_app_state = nullptr;
  const bf16* last_app_k0 = nullptr;
  int last_prop_S = 0;
  std::array<const bf16*, kMaxBatch> last_prop_k0s{};
  bool next_app_f16_ready = false;
  long n_graph_captures = 0;

  struct alignas(64) PropInPack {
    int64_t pos[kMaxBatch];
    int64_t valid_lo[kMaxBatch];
    int32_t anchors[kMaxBatch];
    int32_t ids[kMaxDraftRows];
  };

  struct alignas(64) RingKvPack {
    const bf16* ring_k[5 * kMaxBatch];
    const bf16* ring_v[5 * kMaxBatch];
  };

  struct alignas(64) AppMetaPack {
    bf16* ring_k[5 * kMaxBatch];
    bf16* ring_v[5 * kMaxBatch];
    int32_t row_seq[kMaxDraftRows];
    int64_t row_pos[kMaxDraftRows];
    int64_t row_slot[kMaxDraftRows];
  };

  struct alignas(64) PropOutSmall {
    int32_t cands[64 * 16];
    float scores[64 * 16 * 16];
  };

  struct HostStage {
    PropInPack in;
    RingKvPack ring_kv;
    PropOutSmall out_small;
    int32_t cands[kMaxDraftRows * 16];
    float scores[kMaxDraftRows * 16 * 16];
    AppMetaPack app;
    int32_t hi_n_far;
    float q_tap[HiDraftStore::kKvDim];
  };
  HostStage* h_stage = nullptr;

  struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  static inline uint64_t pack_prop_graph_key(int S, int k, int ring_cap, int hm) {
    return (1ULL << 63) | ((uint64_t)(S & 0xFF) << 40) | ((uint64_t)(k & 0xFF) << 32) |
           ((uint64_t)(hm & 0xFF) << 24) | (uint64_t)(ring_cap & 0xFFFFFF);
  }
  struct FlatPropGraphCache {
    static constexpr size_t kCap = 256;
    static constexpr size_t kMask = kCap - 1;
    struct Slot {
      uint64_t key = 0;
      GraphEntry val{};
    };
    std::array<Slot, kCap> slots{};
    size_t count = 0;
    uint64_t mru_key = 0;
    cudaGraphExec_t mru_exec = nullptr;

    static inline size_t hash_key(uint64_t k) {
      k ^= k >> 33;
      k *= 0xff51afd7ed558ccdULL;
      k ^= k >> 33;
      return (size_t)k & kMask;
    }
    cudaGraphExec_t find(uint64_t key) {
      if (key == mru_key && mru_exec) return mru_exec;
      size_t idx = hash_key(key);
      for (size_t probe = 0; probe < kCap; ++probe) {
        const uint64_t sk = slots[idx].key;
        if (sk == key) {
          mru_key = key;
          mru_exec = slots[idx].val.exec;
          return mru_exec;
        }
        if (sk == 0) return nullptr;
        idx = (idx + 1) & kMask;
      }
      return nullptr;
    }
    void insert(uint64_t key, GraphEntry ge) {
      size_t idx = hash_key(key);
      for (size_t probe = 0; probe < kCap; ++probe) {
        if (slots[idx].key == 0 || slots[idx].key == key) {
          if (slots[idx].key == 0) ++count;
          slots[idx] = {key, ge};
          mru_key = key;
          mru_exec = ge.exec;
          return;
        }
        idx = (idx + 1) & kMask;
      }
    }
    void clear() {
      for (auto& s : slots) {
        if (s.key != 0) {
          if (s.val.exec) cudaGraphExecDestroy(s.val.exec);
          if (s.val.graph) cudaGraphDestroy(s.val.graph);
          s = {};
        }
      }
      count = 0;
      mru_key = 0;
      mru_exec = nullptr;
    }
  };
  FlatPropGraphCache propose_graphs;

  ~Impl() {
    {
      std::lock_guard<std::mutex> lk(hi_q_mu);
      hi_stop = true;
    }
    hi_q_cv.notify_all();
    if (hi_worker.joinable()) hi_worker.join();
    for (int s = 0; s < kHiSlots; ++s) {
      if (hi_gpu_ev[s]) cudaEventDestroy(hi_gpu_ev[s]);
      if (hi_d2h_ev[s]) cudaEventDestroy(hi_d2h_ev[s]);
      if (h_raw_k_pin[s]) cudaFreeHost(h_raw_k_pin[s]);
      if (h_raw_v_pin[s]) cudaFreeHost(h_raw_v_pin[s]);
      if (h_hi_mean_pin[s]) cudaFreeHost(h_hi_mean_pin[s]);
    }
    if (hi_copy_st) cudaStreamDestroy(hi_copy_st);
    propose_graphs.clear();
    if (h_stage) cudaFreeHost(h_stage);
    if (h_hi_k_pin) cudaFreeHost(h_hi_k_pin);
    if (h_hi_v_pin) cudaFreeHost(h_hi_v_pin);
  }

  Impl(const std::string& dir, const GlimmerConfig& tcfg, const k::Nvfp4Mat& emb, const k::Nvfp4Mat& head,
       Blas& b, cudaStream_t s, const uint8_t* lm_q, const uint8_t* lm_s, bool want_cache_mxfp8)
      : c(GlimmerDFlash2Config::load(dir)),
        tc(tcfg),
        target_embed(emb),
        target_lm_head(head),
        lm_head_mxfp8_q(lm_q),
        lm_head_mxfp8_s(lm_s),
        blas(b),
        st(s),
        cache_mxfp8(want_cache_mxfp8) {
    HIVE_CHECK(c.n_layers == 5 && c.hidden == tc.hidden && c.head_dim == 128 && c.selector_top_k == 16,
               "glimmer-dflash2: unexpected assistant architecture dims");
    graph_on = env_on_df("HIVE_GLIMMER_GRAPH", true);
    prefill_mxfp8 = env_on_df("HIVE_GLIMMER_PREFILL_MXFP8", true);

    std::unique_ptr<Checkpoint> idx;
    std::unique_ptr<SafetensorsFile> sf;
    if (std::ifstream(dir + "/model.safetensors.index.json").good()) idx = std::make_unique<Checkpoint>(dir);
    else sf = std::make_unique<SafetensorsFile>(dir + "/model.safetensors");

    auto find_t = [&](const std::string& n) { return find_df_tensor(idx.get(), sf.get(), n); };

    fc = load_df_nvfp4(idx.get(), sf.get(), "fc", w_bytes, st);
    hidden_norm = upload_bf16(find_t("hidden_norm.weight"), "hidden_norm.weight", w_bytes, st);
    final_norm = upload_bf16(find_t("norm.weight"), "norm.weight", w_bytes, st);

    for (int l = 0; l < 5; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      DfLayer& ly = L[l];
      ly.in_norm = upload_bf16(find_t(p + "input_layernorm.weight"), p + "input_layernorm.weight", w_bytes, st);
      ly.post_norm = upload_bf16(find_t(p + "post_attention_layernorm.weight"), p + "post_attention_layernorm.weight", w_bytes, st);
      ly.q_norm = upload_bf16(find_t(p + "self_attn.q_norm.weight"), p + "self_attn.q_norm.weight", w_bytes, st);
      ly.k_norm = upload_bf16(find_t(p + "self_attn.k_norm.weight"), p + "self_attn.k_norm.weight", w_bytes, st);
      ly.q_dim = c.q_dim();
      ly.kv_dim = c.kv_dim();
      ly.qkv = load_df_nvfp4_concat(idx.get(), sf.get(),
                                    {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"},
                                    w_bytes, st);
      ly.k_s2 = ly.qkv.seg_s2[1];
      ly.v_s2 = ly.qkv.seg_s2[2];
      ly.o = load_df_nvfp4(idx.get(), sf.get(), p + "self_attn.o_proj", w_bytes, st);
      ly.gu = load_df_nvfp4_concat(idx.get(), sf.get(), {p + "mlp.gate_proj", p + "mlp.up_proj"}, w_bytes, st);
      ly.down = load_df_nvfp4(idx.get(), sf.get(), p + "mlp.down_proj", w_bytes, st);
      ly.attn_conv.base = upload_bf16(find_t(p + "attention_conv.base_kernel"), p + "attention_conv.base_kernel", w_bytes, st);
      ly.attn_conv.proj = upload_bf16(find_t(p + "attention_conv.kernel_projection.weight"), p + "attention_conv.kernel_projection.weight", w_bytes, st);
      ly.attn_conv.proj_dim = c.conv_proj_dim();
      ly.mlp_conv.base = upload_bf16(find_t(p + "mlp_conv.base_kernel"), p + "mlp_conv.base_kernel", w_bytes, st);
      ly.mlp_conv.proj = upload_bf16(find_t(p + "mlp_conv.kernel_projection.weight"), p + "mlp_conv.kernel_projection.weight", w_bytes, st);
      ly.mlp_conv.proj_dim = c.conv_proj_dim();
    }

    {
      std::vector<std::string> kv_pfxs;
      kv_pfxs.reserve(10);
      for (int l = 0; l < 5; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".self_attn.";
        kv_pfxs.push_back(p + "k_proj");
        kv_pfxs.push_back(p + "v_proj");
      }
      ctx_kv_all = load_df_nvfp4_concat(idx.get(), sf.get(), kv_pfxs, w_bytes, st);
      k_norms_all.alloc(5 * (size_t)c.head_dim * sizeof(bf16));
      for (int l = 0; l < 5; ++l) {
        CUDA_CHECK(cudaMemcpyAsync(k_norms_all.as<bf16>() + (size_t)l * c.head_dim,
                                   L[l].k_norm.as<bf16>(), (size_t)c.head_dim * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, st));
      }
    }

    sel_proj = upload_bf16(find_t("candidate_selector.hidden_projection.weight"), "candidate_selector.hidden_projection.weight", w_bytes, st);
    pred_cb = upload_bf16(find_t("candidate_selector.predecessor_codebook"), "candidate_selector.predecessor_codebook", w_bytes, st);
    succ_cb = upload_bf16(find_t("candidate_selector.successor_codebook"), "candidate_selector.successor_codebook", w_bytes, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const size_t max_mat_elems = std::max((size_t)c.inter * c.hidden, (size_t)c.hidden * c.hidden);
    w_deq.alloc(max_mat_elems * sizeof(bf16));
    x_f16.alloc((size_t)64 * (5 * c.hidden) * sizeof(uint16_t));  // <= 4.26 MiB for M <= 64, K <= 33280
    {
      std::vector<float> inv(c.head_dim / 2);
      for (int i = 0; i < c.head_dim / 2; ++i) {
        inv[i] = 1.f / std::pow(c.rope_theta, (float)i / (float)(c.head_dim / 2));
      }
      inv_freq_d.alloc(inv.size() * sizeof(float));
      CUDA_CHECK(cudaMemcpy(inv_freq_d.p, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    const int max_ctx = (c.window + 15) & ~15;
    ctx_proj.alloc((size_t)max_ctx * c.hidden * sizeof(bf16));
    ctx_norm.alloc((size_t)max_ctx * c.hidden * sizeof(bf16));
    ctx_kv.alloc((size_t)max_ctx * 5 * 2 * c.kv_dim() * sizeof(bf16));
    // Split-K attention in run_propose_gpu is only active for S <= 4 (tot_rows <= 64).
    df_split_buf.alloc((size_t)64 * c.heads * kMaxAttnSplits * (c.head_dim + 2) * sizeof(float));

    // Optional persistent MXFP8 weight cache for batched DFlash-2 (M > 64) when VRAM headroom is abundant.
    if (prefill_mxfp8 && cache_mxfp8) {
      size_t cb = 0;
      auto cache_mat = [&](DfNvfp4& W) {
        if ((W.K % 128) != 0 || (W.N % 16) != 0) return;
        const size_t qb = (size_t)W.N * W.K;
        const size_t sb = k::mxfp8_swz_bytes(W.N, W.K);
        W.mxfp8_q.alloc(qb);
        W.mxfp8_s.alloc(sb);
        k::nvfp4_to_mxfp8_swz(W.view(), W.mxfp8_q.as<uint8_t>(), W.mxfp8_s.as<uint8_t>(), st);
        cb += qb + sb;
      };
      for (auto& ly : L) {
        cache_mat(ly.qkv);
        cache_mat(ly.o);
        cache_mat(ly.gu);
        cache_mat(ly.down);
      }
      cache_mat(fc);
      cache_mat(ctx_kv_all);
      CUDA_CHECK(cudaStreamSynchronize(st));
      w_bytes += cb;
      fprintf(stderr, "glimmer-dflash2: cached MXFP8 weights for batched drafts (%.1f MiB)\n", cb / 1048576.0);
    }

    prop_in_slab_d.alloc(sizeof(PropInPack));
    {
      auto* ps = prop_in_slab_d.as<PropInPack>();
      base_pos_d_ptr = ps->pos;
      valid_lo_d_ptr = ps->valid_lo;
      anchors_d_ptr = ps->anchors;
      ids_d_ptr = ps->ids;
    }
    h_blk.alloc((size_t)kMaxDraftRows * c.hidden * sizeof(bf16));
    h_norm.alloc((size_t)kMaxDraftRows * c.hidden * sizeof(bf16));
    h_conv.alloc((size_t)kMaxDraftRows * c.hidden * sizeof(bf16));
    conv_delta.alloc((size_t)kMaxDraftRows * c.conv_proj_dim() * sizeof(bf16));
    qkv_blk.alloc((size_t)kMaxDraftRows * (c.q_dim() + 2 * c.kv_dim()) * sizeof(bf16));
    q_blk.alloc((size_t)kMaxDraftRows * c.q_dim() * sizeof(bf16));
    k_blk.alloc((size_t)kMaxDraftRows * c.kv_dim() * sizeof(bf16));
    v_blk.alloc((size_t)kMaxDraftRows * c.kv_dim() * sizeof(bf16));
    o_blk.alloc((size_t)kMaxDraftRows * c.q_dim() * sizeof(bf16));
    gu_blk.alloc((size_t)kMaxDraftRows * (2 * c.inter) * sizeof(bf16));
    act_blk.alloc((size_t)kMaxDraftRows * c.inter * sizeof(bf16));
    y_blk.alloc((size_t)kMaxDraftRows * c.hidden * sizeof(bf16));

    prop_h.alloc((size_t)kMaxDraftRows * c.hidden * sizeof(bf16));
    logits_d.alloc((size_t)kLogitsChunk * c.vocab * sizeof(float));
    part_ids_d.alloc((size_t)64 * 64 * 16 * sizeof(int32_t));
    part_vals_d.alloc((size_t)64 * 64 * 16 * sizeof(float));
    cand_ids_d.alloc((size_t)kMaxDraftRows * 16 * sizeof(int32_t));
    unary_d.alloc((size_t)kMaxDraftRows * 16 * sizeof(float));
    proj_h_d.alloc((size_t)kMaxDraftRows * c.selector_rank * sizeof(bf16));
    scores_d.alloc((size_t)kMaxDraftRows * 16 * 16 * sizeof(float));
    prop_out_small_d.alloc(sizeof(PropOutSmall));
    ring_kv_ptrs_d.alloc(sizeof(RingKvPack));
    {
      auto* rk = ring_kv_ptrs_d.as<RingKvPack>();
      ring_k_ptrs_d_ptr = rk->ring_k;
      ring_v_ptrs_d_ptr = rk->ring_v;
    }
    app_meta_slab_d.alloc(sizeof(AppMetaPack));
    {
      auto* am = app_meta_slab_d.as<AppMetaPack>();
      app_ring_k_d_ptr = am->ring_k;
      app_ring_v_d_ptr = am->ring_v;
      app_row_seq_d_ptr = am->row_seq;
      app_row_pos_d_ptr = am->row_pos;
      app_row_slot_d_ptr = am->row_slot;
    }
    CUDA_CHECK(cudaHostAlloc(&h_stage, sizeof(HostStage), cudaHostAllocDefault));

    // HiDraft staging buffers: double-buffered async raw capture [5, max_ctx, kv_dim] + far staging [5, kMaxFarTok, kv_dim]
    const size_t raw_cap_bytes = (size_t)5 * max_ctx * c.kv_dim() * sizeof(bf16);
    const size_t mean_cap_bytes = (size_t)((max_ctx + HiDraftStore::kPageTok - 1) / HiDraftStore::kPageTok) * c.kv_dim() * sizeof(float);
    const size_t hi_stage_bytes = (size_t)5 * HiDraftStore::kMaxFarTok * c.kv_dim() * sizeof(bf16);
    CUDA_CHECK(cudaStreamCreateWithFlags(&hi_copy_st, cudaStreamNonBlocking));
    for (int s = 0; s < kHiSlots; ++s) {
      raw_k_d[s].alloc(raw_cap_bytes);
      raw_v_d[s].alloc(raw_cap_bytes);
      hi_mean_d[s].alloc(mean_cap_bytes);
      CUDA_CHECK(cudaHostAlloc(&h_raw_k_pin[s], raw_cap_bytes, cudaHostAllocDefault));
      CUDA_CHECK(cudaHostAlloc(&h_raw_v_pin[s], raw_cap_bytes, cudaHostAllocDefault));
      CUDA_CHECK(cudaHostAlloc(&h_hi_mean_pin[s], mean_cap_bytes, cudaHostAllocDefault));
      CUDA_CHECK(cudaEventCreateWithFlags(&hi_gpu_ev[s], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&hi_d2h_ev[s], cudaEventDisableTiming));
    }
    hi_k_raw_d.alloc(hi_stage_bytes);
    hi_k_rope_d.alloc(hi_stage_bytes);
    hi_v_d.alloc(hi_stage_bytes);
    hi_n_far_d.alloc(sizeof(int32_t));
    q_tap_d.alloc((size_t)HiDraftStore::kKvDim * sizeof(float));
    CUDA_CHECK(cudaHostAlloc(&h_hi_k_pin, hi_stage_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_hi_v_pin, hi_stage_bytes, cudaHostAllocDefault));

    hi_worker = std::thread([this]() {
      while (true) {
        HiJob job;
        {
          std::unique_lock<std::mutex> lk(hi_q_mu);
          hi_q_cv.wait(lk, [&] { return hi_stop || !hi_q.empty(); });
          if (hi_stop && hi_q.empty()) break;
          job = std::move(hi_q.front());
          hi_q.pop_front();
        }
        cudaEventSynchronize(hi_d2h_ev[job.slot]);
        if (job.store && job.store->gen.load(std::memory_order_acquire) == job.gen) {
          job.store->ingest_rows(job.pos0, job.rows, h_raw_k_pin[job.slot], h_raw_v_pin[job.slot],
                                 job.has_gpu_means ? h_hi_mean_pin[job.slot] : nullptr);
        }
        if (job.store) {
          std::lock_guard<std::mutex> slk(job.store->mu);
          if (--job.store->pending_jobs == 0) job.store->cv.notify_all();
        }
        {
          std::lock_guard<std::mutex> lk(hi_q_mu);
          hi_slot_busy[job.slot] = false;
        }
        hi_q_cv.notify_all();
      }
    });

    // Pre-warm cuBLAS BF16 GEMM plans for multi-batch DFlash-2 draft shapes (S=1..4, M=16/32/48/64)
    // so live concurrent sessions never hit a one-time cuBLAS heuristic JIT stall mid-decode.
    if (env_on_df("HIVE_WARMUP", true)) {
      CUDA_CHECK(cudaMemsetAsync(h_norm.p, 0, (size_t)64 * c.hidden * sizeof(bf16), st));
      CUDA_CHECK(cudaMemsetAsync(w_deq.p, 0, (size_t)c.hidden * c.hidden * sizeof(bf16), st));
      for (int wm : {16, 32, 48, 64}) {
        blas.gemm_bf16(h_norm.as<bf16>(), L[0].attn_conv.proj.as<bf16>(), conv_delta.as<bf16>(), wm, L[0].attn_conv.proj_dim, c.hidden);
        blas.gemm_bf16(h_norm.as<bf16>(), sel_proj.as<bf16>(), proj_h_d.as<bf16>(), wm, c.selector_rank, c.hidden);
        if (wm > 16) {
          blas.gemm_bf16(h_norm.as<bf16>(), w_deq.as<bf16>(), y_blk.as<bf16>(), wm, c.hidden, c.hidden);
          blas.gemm_bf16(h_norm.as<bf16>(), w_deq.as<bf16>(), qkv_blk.as<bf16>(), wm, L[0].qkv.N, c.hidden);
        }
      }
      if (graph_on) {
        GlimmerDFlash2State wst;
        wst.alloc(c.window, c.kv_dim());
        const int wk = std::clamp(15, 1, c.block_size - 1);
        for (int s = 0; s < 8; ++s) {
          h_stage->in.pos[s] = 16;
          h_stage->in.valid_lo[s] = 0;
          h_stage->in.anchors[s] = 1;
          for (int l = 0; l < 5; ++l) {
            h_stage->ring_kv.ring_k[l * 8 + s] = wst.key[l].as<bf16>();
            h_stage->ring_kv.ring_v[l * 8 + s] = wst.value[l].as<bf16>();
          }
        }
        for (int i = 0; i < 64; ++i) h_stage->in.ids[i] = (i == 0) ? 1 : c.mask_token_id;
        CUDA_CHECK(cudaMemcpyAsync(prop_in_slab_d.p, &h_stage->in, offsetof(PropInPack, ids) + 64 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(ring_kv_ptrs_d.p, &h_stage->ring_kv, offsetof(RingKvPack, ring_v) + (size_t)5 * 8 * sizeof(bf16*), cudaMemcpyHostToDevice, st));
        auto pre_prop = [&](int S_p, int k_p, bool w4) {
          if (k_p > c.block_size - 1) return;
          const int hm = w4 ? 4 : 0;
          const uint64_t gkey = pack_prop_graph_key(S_p, k_p, wst.capacity, hm);
          if (propose_graphs.find(gkey) != nullptr) return;
          run_propose_gpu(S_p, k_p, wst.capacity, false, false, w4);
          CUDA_CHECK(cudaStreamSynchronize(st));
          GraphEntry ge;
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
          run_propose_gpu(S_p, k_p, wst.capacity, false, false, w4);
          CUDA_CHECK(cudaStreamEndCapture(st, &ge.graph));
          CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
          propose_graphs.insert(gkey, ge);
        };
        for (bool w4 : {false, true}) {
          pre_prop(1, wk, w4);
          if (df2_w4a4_mode() >= 2 || !w4) {
            pre_prop(2, std::min(7, wk), w4);
            pre_prop(3, std::min(4, wk), w4);
            pre_prop(4, std::min(3, wk), w4);
          }
        }
        pre_prop(8, std::min(3, wk), false);
        last_prop_S = 0;
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }

  void matmul_nvfp4_mat(const k::Nvfp4Mat& W, const bf16* x, int M, bf16* y, bool x_f16_ready = false,
                        const uint8_t* w_mxfp8_q = nullptr, const uint8_t* w_mxfp8_s = nullptr) {
    // Direct SM120 NVFP4 W4A16 TensorCore GEMV reads 0.5625 B/param (eliminates 6,951x dequant + BF16 GEMM on batched drafts!)
    if (M <= 64) {
      k::nvfp4_w4a16_gemv(W, x, W.K, M, y, nullptr, W.N, st, 1.f, 0.f, x_f16.p, x_f16_ready);
      return;
    }
    // High-batch / prefill append (M > 64): SM120 cuBLASLt MXFP8 (zero weight dequant when cached!).
    if (prefill_mxfp8 && (W.K % 128) == 0 && (W.N % 16) == 0) {
      auto a256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
      if (w_mxfp8_q != nullptr && w_mxfp8_s != nullptr) {
        const int M_pad = ((M + 15) / 16) * 16;
        const size_t xq_b = a256((size_t)M_pad * W.K);
        const size_t xs_b = a256(k::mxfp8_swz_bytes(M_pad, W.K));
        if (xq_b + xs_b <= w_deq.n) {
          uint8_t* xq = w_deq.as<uint8_t>();
          uint8_t* xs = xq + xq_b;
          k::act_quant_mxfp8_swz(x, M, M_pad, W.K, xq, xs, st);
          if (blas.gemm_mxfp8(xq, xs, w_mxfp8_q, w_mxfp8_s, y, nullptr, M_pad, W.N, W.K)) return;
        }
      }
      const size_t wq_b = a256((size_t)W.N * W.K);
      const size_t ws_b = a256(k::mxfp8_swz_bytes(W.N, W.K));
      const size_t min_x = a256((size_t)16 * W.K) + a256(k::mxfp8_swz_bytes(16, W.K));
      if (wq_b + ws_b + min_x <= w_deq.n) {
        uint8_t* base = w_deq.as<uint8_t>();
        uint8_t* wq = base;
        uint8_t* ws = wq + wq_b;
        uint8_t* xq = ws + ws_b;
        const size_t rem_b = w_deq.n - (wq_b + ws_b);
        int m_step = std::min(M, 2048);
        m_step = ((m_step + 15) / 16) * 16;
        while (m_step > 16 && (a256((size_t)m_step * W.K) + a256(k::mxfp8_swz_bytes(m_step, W.K)) > rem_b)) {
          m_step = std::max(16, (m_step / 2) & ~15);
        }
        k::nvfp4_to_mxfp8_swz(W, wq, ws, st);
        bool all_ok = true;
        for (int m0 = 0; m0 < M; m0 += m_step) {
          const int mc = std::min(m_step, M - m0);
          const int mc_pad = ((mc + 15) / 16) * 16;
          uint8_t* xs = xq + a256((size_t)mc_pad * W.K);
          k::act_quant_mxfp8_swz(x + (size_t)m0 * W.K, mc, mc_pad, W.K, xq, xs, st);
          if (!blas.gemm_mxfp8(xq, xs, wq, ws, y + (size_t)m0 * W.N, nullptr, mc_pad, W.N, W.K)) {
            all_ok = false;
            break;
          }
        }
        if (all_ok) return;
      }
    }
    const size_t cap_elems = w_deq.n / sizeof(bf16);
    if ((size_t)W.N * W.K <= cap_elems) {
      k::nvfp4_w4a16_dequant(W, w_deq.as<bf16>(), st);
      blas.gemm_bf16(x, w_deq.as<bf16>(), y, M, W.N, W.K);
    } else {
      // Tile along N (for fc [6656, 33280] or merged gu [39936, 6656])
      const int max_n = std::max(64, (int)(cap_elems / W.K) & ~63);
      for (int n0 = 0; n0 < W.N; n0 += max_n) {
        const int nc = std::min(max_n, W.N - n0);
        k::Nvfp4Mat sub = W;
        sub.packed = W.packed + (size_t)n0 * (W.K >> 1);
        sub.scales = W.scales + (size_t)n0 * (W.K >> 4);
        sub.N = nc;
        if (W.n_segs > 1) {
          // Rebase segment boundaries for this N-tile
          int ns = 0;
          for (int s = 0; s < W.n_segs; ++s) {
            const int seg_lo = (s == 0) ? 0 : W.seg_end[s - 1];
            const int seg_hi = W.seg_end[s];
            if (seg_hi <= n0 || seg_lo >= n0 + nc) continue;
            sub.seg_end[ns] = std::min(seg_hi, n0 + nc) - n0;
            sub.seg_s2[ns] = W.seg_s2[s];
            ++ns;
          }
          sub.n_segs = ns;
          sub.scale2 = sub.seg_s2[0];
        }
        k::nvfp4_w4a16_dequant(sub, w_deq.as<bf16>(), st);
        blas.gemm_bf16_batched_ld(x, W.K, 0, w_deq.as<bf16>(), W.K, 0, y + n0, W.N, 0, M, nc, W.K, 1);
      }
    }
  }

  void matmul_nvfp4(const DfNvfp4& W, const bf16* x, int M, bf16* y, bool x_f16_ready = false) {
    matmul_nvfp4_mat(W.view(), x, M, y, x_f16_ready,
                     W.mxfp8_q.p ? W.mxfp8_q.as<uint8_t>() : nullptr,
                     W.mxfp8_s.p ? W.mxfp8_s.as<uint8_t>() : nullptr);
  }

  void run_propose_gpu(int S, int k, int ring_cap, bool use_hidraft = false, bool tap_q = false,
                       bool allow_w4a4 = true) {
    const int blk_rows = k + 1;
    const int tot_rows = S * blk_rows;
    const int prop_rows = S * k;
    const int ld_qkv = c.q_dim() + 2 * c.kv_dim();
    const float scale_log2e = (1.f / sqrtf((float)c.head_dim)) * 1.4426950408889634f;
    const bool use_f16 = (tot_rows >= 3 && tot_rows <= 64 && (c.hidden % 256) == 0);
    const int tot_pad_f16 = use_f16 ? k::w4a16_f16_mpad(tot_rows) : tot_rows;
    const size_t tot_h8 = (size_t)tot_pad_f16 * (c.hidden >> 3);

    if (use_hidraft && S == 1) {
      k::gl_launch_pdl(df_hidraft_rope_k, dim3(HiDraftStore::kMaxFarTok, (5 * c.kv_heads + 3) / 4), dim3(128), 0, st,
                       hi_k_raw_d.as<bf16>(), hi_k_rope_d.as<bf16>(),
                       base_pos_d_ptr, hi_n_far_d.as<int32_t>(),
                       HiDraftStore::kMaxFarTok, HiDraftStore::kLocalTok, c.kv_heads, inv_freq_d.as<float>());
    }
    if (tap_q && S == 1) {
      CUDA_CHECK(cudaMemsetAsync(q_tap_d.p, 0, (size_t)HiDraftStore::kKvDim * sizeof(float), st));
    }

    k::embed_nvfp4(target_embed, ids_d_ptr, tot_rows, false, tc.eps, h_blk.as<bf16>(), c.hidden, st);
    // Initial layer 0 input_layernorm (subsequent layers fuse conv_finish + add_res + next_rmsnorm!)
    k::rmsnorm(h_blk.as<bf16>(), c.hidden, L[0].in_norm.as<bf16>(), tot_rows, c.hidden, c.eps, h_norm.as<bf16>(), c.hidden, st);

    const int df2_w4a4 = df2_w4a4_mode();
    static const bool df2_sk = env_on_df("HIVE_GLIMMER_R14_SK", true);
    const bool use_df_reg16 = ((c.hidden & 15) == 0) && ((c.hidden >> 4) <= 448) && (c.conv_group_size == 16);
    const bool w4a4_active = (df2_w4a4 >= 3) || allow_w4a4;
    const bool use_df_w4a4_attn = w4a4_active && (df2_w4a4 >= 4) && (tot_rows <= 16) && ((c.hidden % 256) == 0) && ((c.q_dim() % 128) == 0);
    // Fused W4A4 5-layer MLP runs on BOTH greedy (T==0) and sampled (T>0) when df2_w4a4 >= 2, while 202K-vocab draft lm_head
    // keeps exact W4A16 on single-stream T==0 greedy (10.1 tok/step = 630 tok/s tool calls!) and fast W4A4 on T>0 / batched!
    const bool use_df_w4a4_mlp = ((df2_w4a4 >= 2) || w4a4_active) && (df2_w4a4 >= 1) && (tot_rows <= 16) && ((c.hidden % 256) == 0) && ((c.inter % 128) == 0);
    const bool use_df_w4a4_lmh = w4a4_active && (df2_w4a4 >= 2) && (prop_rows <= 16) && ((c.hidden % 256) == 0);
    constexpr float kDfActGa = 32.0f;
    constexpr float kDfActScale = 1.0f / kDfActGa;
    uint8_t* df_aq = x_f16.as<uint8_t>();
    uint8_t* df_as = df_aq + (size_t)262144;  // 256 KiB >= 16 * 19968 / 2 (160 KiB)
    const bf16* const null_bf16 = nullptr;
    const int32_t* const null_i32 = nullptr;
    const float* const null_f32 = nullptr;

    for (int l = 0; l < 5; ++l) {
      const DfLayer& ly = L[l];

      blas.gemm_bf16(h_norm.as<bf16>(), ly.attn_conv.proj.as<bf16>(), conv_delta.as<bf16>(), tot_rows, ly.attn_conv.proj_dim, c.hidden);
      const bool qkv_f16 = use_f16 && !use_df_w4a4_attn;
      k::gl_launch_pdl(df_grouped_conv_vec_k, dim3((unsigned)((tot_h8 + 255) / 256)), dim3(256), 0, st,
                       h_norm.as<bf16>(), conv_delta.as<bf16>(), ly.attn_conv.base.as<bf16>(),
                       (qkv_f16 || use_df_w4a4_attn) ? static_cast<bf16*>(nullptr) : h_conv.as<bf16>(),
                       qkv_f16 ? x_f16.as<__half>() : static_cast<__half*>(nullptr),
                       tot_rows, tot_pad_f16, c.hidden, blk_rows, c.conv_group_size,
                       use_df_w4a4_attn ? df_aq : static_cast<uint8_t*>(nullptr),
                       use_df_w4a4_attn ? df_as : static_cast<uint8_t*>(nullptr),
                       kDfActGa);

      // Merged QKV projection + warp-per-head shared-RoPE QK norm/RoPE/split
      if (use_df_w4a4_attn) {
        k::nvfp4_w4a4_nostall16_seg(df_aq, df_as, tot_rows, ly.qkv.view(), kDfActScale, qkv_blk.as<bf16>(), ld_qkv, st);
      } else {
        matmul_nvfp4(ly.qkv, h_conv.as<bf16>(), tot_rows, qkv_blk.as<bf16>(), qkv_f16);
      }
      k::gl_launch_pdl(df_qk_norm_rope_split_k, dim3(tot_rows, (c.heads + c.kv_heads + 3) / 4), dim3(128), 0, st,
                       qkv_blk.as<bf16>(), ld_qkv, q_blk.as<bf16>(), k_blk.as<bf16>(), v_blk.as<bf16>(),
                       ly.q_norm.as<bf16>(), ly.k_norm.as<bf16>(),
                       base_pos_d_ptr, S, blk_rows, c.heads, c.kv_heads, c.eps, inv_freq_d.as<float>(),
                       (tap_q && S == 1 && l == 0) ? q_tap_d.as<float>() : static_cast<float*>(nullptr));

      // Shared-KV Split-K TensorCore ring + bidirectional block attention (64 CTAs across S=1..8!)
      const int n_splits = (S == 1) ? 8 : ((S == 2) ? 4 : ((S <= 4) ? 2 : 1));
      const bool o_f16 = !use_df_w4a4_attn && use_f16 && (n_splits > 1) && ((c.q_dim() % 256) == 0);
      if (use_hidraft && S == 1) {
        const size_t hi_l_off = (size_t)l * HiDraftStore::kMaxFarTok * c.kv_dim();
        k::gl_launch_pdl(df_block_attn_tc_k<true>, dim3(S, c.kv_heads, n_splits), dim3(128), 0, st,
                         q_blk.as<bf16>(), k_blk.as<bf16>(), v_blk.as<bf16>(),
                         ring_k_ptrs_d_ptr + l * S, ring_v_ptrs_d_ptr + l * S,
                         base_pos_d_ptr, valid_lo_d_ptr, ring_cap, c.window,
                         S, blk_rows, c.heads, c.kv_heads, scale_log2e, n_splits, df_split_buf.as<float>(), o_blk.as<bf16>(),
                         hi_k_rope_d.as<bf16>() + hi_l_off, hi_v_d.as<bf16>() + hi_l_off,
                         hi_n_far_d.as<int32_t>(), HiDraftStore::kLocalTok);
      } else {
        k::gl_launch_pdl(df_block_attn_tc_k<false>, dim3(S, c.kv_heads, n_splits), dim3(128), 0, st,
                         q_blk.as<bf16>(), k_blk.as<bf16>(), v_blk.as<bf16>(),
                         ring_k_ptrs_d_ptr + l * S, ring_v_ptrs_d_ptr + l * S,
                         base_pos_d_ptr, valid_lo_d_ptr, ring_cap, c.window,
                         S, blk_rows, c.heads, c.kv_heads, scale_log2e, n_splits, df_split_buf.as<float>(), o_blk.as<bf16>(),
                         null_bf16, null_bf16, null_i32, 512);
      }
      if (n_splits > 1) {
        const int r_rows = o_f16 ? tot_pad_f16 : tot_rows;
        k::gl_launch_pdl(df_attn_reduce_k, dim3(r_rows, c.heads), dim3(128), 0, st,
                         df_split_buf.as<float>(), o_f16 ? static_cast<bf16*>(nullptr) : o_blk.as<bf16>(),
                         o_f16 ? x_f16.as<__half>() : static_cast<__half*>(nullptr), tot_rows, tot_pad_f16, c.heads, n_splits);
      }

      int o_sk = 1;
      if (use_df_w4a4_attn) {
        hive::q27::lowp::quant_nvfp4_rm(o_blk.as<bf16>(), c.q_dim(), tot_rows, c.q_dim(), kDfActGa, df_aq, df_as, st);
        k::nvfp4_w4a4_nostall16_seg(df_aq, df_as, tot_rows, ly.o.view(), kDfActScale, y_blk.as<bf16>(), c.hidden, st);
      } else if (df2_sk && use_df_reg16 && (tot_rows >= 3 && tot_rows <= 32) && ((c.q_dim() % 256) == 0) &&
                 ((size_t)((tot_rows <= 16) ? 4 : 2) * tot_rows * c.hidden * sizeof(float) <= gu_blk.n)) {
        o_sk = (tot_rows <= 16) ? 4 : 2;
        k::nvfp4_w4a16_gemv(ly.o.view(), o_blk.as<bf16>(), ly.o.K, tot_rows, y_blk.as<bf16>(), nullptr, c.hidden, st,
                            1.f, 0.f, x_f16.p, o_f16, gu_blk.as<float>(), o_sk, /*reduce_sk_to_yb=*/false);
      } else {
        matmul_nvfp4(ly.o, o_blk.as<bf16>(), tot_rows, y_blk.as<bf16>(), o_f16);
      }
      // Fused attn_conv.finish + optional Split-K reduce + residual add + post_attention_layernorm (single pass!)
      if (use_df_reg16) {
        k::gl_launch_pdl(df_conv_finish_add_rmsnorm_reg16_k, dim3(tot_rows), dim3(448), 0, st,
                         h_blk.as<bf16>(), y_blk.as<bf16>(), conv_delta.as<bf16>(), ly.attn_conv.base.as<bf16>(),
                         ly.post_norm.as<bf16>(), h_norm.as<bf16>(), c.hidden, blk_rows, tot_rows, c.eps,
                         (o_sk > 1) ? gu_blk.as<float>() : null_f32, o_sk);
      } else {
        df_conv_finish_add_rmsnorm_k<<<tot_rows, 256, 0, st>>>(
            h_blk.as<bf16>(), y_blk.as<bf16>(), conv_delta.as<bf16>(), ly.attn_conv.base.as<bf16>(),
            ly.post_norm.as<bf16>(), h_norm.as<bf16>(), c.hidden, blk_rows, c.conv_group_size, c.eps);
      }

      blas.gemm_bf16(h_norm.as<bf16>(), ly.mlp_conv.proj.as<bf16>(), conv_delta.as<bf16>(), tot_rows, ly.mlp_conv.proj_dim, c.hidden);
      const bool gu_f16 = use_f16 && !use_df_w4a4_mlp;
      k::gl_launch_pdl(df_grouped_conv_vec_k, dim3((unsigned)((tot_h8 + 255) / 256)), dim3(256), 0, st,
                       h_norm.as<bf16>(), conv_delta.as<bf16>(), ly.mlp_conv.base.as<bf16>(),
                       (gu_f16 || use_df_w4a4_mlp) ? static_cast<bf16*>(nullptr) : h_conv.as<bf16>(),
                       gu_f16 ? x_f16.as<__half>() : static_cast<__half*>(nullptr),
                       tot_rows, tot_pad_f16, c.hidden, blk_rows, c.conv_group_size,
                       use_df_w4a4_mlp ? df_aq : static_cast<uint8_t*>(nullptr),
                       use_df_w4a4_mlp ? df_as : static_cast<uint8_t*>(nullptr),
                       kDfActGa);

      // Merged gate+up projection + SwiGLU + down
      int dn_sk = 1;
      if (use_df_w4a4_mlp) {
        k::nvfp4_w4a4_nostall16_seg(df_aq, df_as, tot_rows, ly.gu.view(), kDfActScale, gu_blk.as<bf16>(), 2 * c.inter, st);
        k::silu_mul_gu_quant_nvfp4_rm(gu_blk.as<bf16>(), tot_rows, c.inter, kDfActGa, df_aq, df_as, st);
        if (df2_sk && ly.down.N <= 8192 && ly.down.K >= 8192 &&
            (size_t)4 * tot_rows * c.hidden * sizeof(float) <= gu_blk.n) {
          if (use_df_reg16) {
            dn_sk = 4;
            k::nvfp4_w4a4_nostall16_seg_sk(df_aq, df_as, tot_rows, ly.down.view(), kDfActScale,
                                           gu_blk.as<float>(), 4, nullptr, c.hidden, st);
          } else {
            k::nvfp4_w4a4_nostall16_seg_sk(df_aq, df_as, tot_rows, ly.down.view(), kDfActScale,
                                           gu_blk.as<float>(), 4, y_blk.as<bf16>(), c.hidden, st);
          }
        } else {
          k::nvfp4_w4a4_nostall16_seg(df_aq, df_as, tot_rows, ly.down.view(), kDfActScale, y_blk.as<bf16>(), c.hidden, st);
        }
      } else {
        matmul_nvfp4(ly.gu, h_conv.as<bf16>(), tot_rows, gu_blk.as<bf16>(), gu_f16);
        const bool down_f16 = (tot_rows >= 3 && tot_rows <= 64 && (c.inter % 256) == 0);
        k::silu_mul_gu(gu_blk.as<bf16>(), tot_rows, c.inter, down_f16 ? nullptr : act_blk.as<bf16>(), st,
                       down_f16 ? x_f16.p : nullptr, down_f16 ? k::w4a16_f16_mpad(tot_rows) : 0);
        matmul_nvfp4(ly.down, act_blk.as<bf16>(), tot_rows, y_blk.as<bf16>(), down_f16);
      }

      // Fused mlp_conv.finish + optional Split-K reduce + residual add + next layer input_layernorm (or final_norm)!
      const bf16* next_w = (l + 1 < 5) ? L[l + 1].in_norm.as<bf16>() : final_norm.as<bf16>();
      if (use_df_reg16) {
        k::gl_launch_pdl(df_conv_finish_add_rmsnorm_reg16_k, dim3(tot_rows), dim3(448), 0, st,
                         h_blk.as<bf16>(), y_blk.as<bf16>(), conv_delta.as<bf16>(), ly.mlp_conv.base.as<bf16>(),
                         next_w, h_norm.as<bf16>(), c.hidden, blk_rows, tot_rows, c.eps,
                         (dn_sk > 1) ? gu_blk.as<float>() : null_f32, dn_sk);
      } else {
        df_conv_finish_add_rmsnorm_k<<<tot_rows, 256, 0, st>>>(
            h_blk.as<bf16>(), y_blk.as<bf16>(), conv_delta.as<bf16>(), ly.mlp_conv.base.as<bf16>(),
            next_w, h_norm.as<bf16>(), c.hidden, blk_rows, c.conv_group_size, c.eps);
      }
    }

    const bool prop_f16 = !use_df_w4a4_lmh && (prop_rows >= 3 && prop_rows <= 64 && (c.hidden % 256) == 0);
    const int prop_pad = prop_f16 ? k::w4a16_f16_mpad(prop_rows) : prop_rows;
    const size_t prop_elems = ((c.hidden & 7) == 0) ? ((size_t)prop_pad * (c.hidden >> 3)) : ((size_t)prop_pad * c.hidden);
    // Note: prop_h is STILL required downstream for selector projection (sel_proj * prop_h_d), while fused df_aq/df_as eliminates quant_nvfp4_rm!
    k::gl_launch_pdl(df_gather_prop_k, dim3((unsigned)((prop_elems + 255) / 256)), dim3(256), 0, st,
                     h_norm.as<bf16>(), prop_h.as<bf16>(), prop_f16 ? x_f16.as<__half>() : static_cast<__half*>(nullptr),
                     S, k, prop_pad, blk_rows, c.hidden,
                     use_df_w4a4_lmh ? df_aq : static_cast<uint8_t*>(nullptr),
                     use_df_w4a4_lmh ? df_as : static_cast<uint8_t*>(nullptr),
                     kDfActGa);

    // Target lm_head + exact Top-16 in kLogitsChunk (256) row chunks (caps logits_d at 206 MiB even at c=64!).
    // For mc > 64 with shared MXFP8 lm_head cache, run 1-pass cuBLASLt MXFP8 FP32 GEMM instead of looping 64-row W4A16.
    auto run_lm_head_chunk = [&](const bf16* x_in, int mc, bool f16_ok) {
      if (use_df_w4a4_lmh && mc <= 16) {
        if (x_in != prop_h.as<bf16>()) {
          hive::q27::lowp::quant_nvfp4_rm(x_in, c.hidden, mc, c.hidden, kDfActGa, df_aq, df_as, st);
        }
        k::nvfp4_w4a4_nostall16_f32(df_aq, df_as, mc, target_lm_head, kDfActScale,
                                    logits_d.as<float>(), c.vocab, c.output_multiplier, c.softcap, st);
        return;
      }
      if (mc > 64 && prefill_mxfp8 && lm_head_mxfp8_q != nullptr && lm_head_mxfp8_s != nullptr &&
          (c.hidden % 128) == 0 && (c.vocab % 16) == 0) {
        const int mc_pad = ((mc + 15) / 16) * 16;
        auto a256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
        const size_t xq_b = a256((size_t)mc_pad * c.hidden);
        const size_t xs_b = a256(k::mxfp8_swz_bytes(mc_pad, c.hidden));
        if (mc_pad <= kLogitsChunk && xq_b + xs_b <= w_deq.n) {
          uint8_t* xq = w_deq.as<uint8_t>();
          uint8_t* xs = xq + xq_b;
          k::act_quant_mxfp8_swz(x_in, mc, mc_pad, c.hidden, xq, xs, st);
          if (blas.gemm_mxfp8(xq, xs, lm_head_mxfp8_q, lm_head_mxfp8_s, nullptr, logits_d.as<float>(),
                              mc_pad, c.vocab, c.hidden)) {
            if (c.output_multiplier != 1.f || c.softcap > 0.f) {
              k::scale_softcap_f32(logits_d.as<float>(), (size_t)mc * c.vocab, c.output_multiplier, c.softcap, st);
            }
            return;
          }
        }
      }
      k::nvfp4_w4a16_gemv(target_lm_head, x_in, c.hidden, mc,
                          nullptr, logits_d.as<float>(), c.vocab, st, c.output_multiplier, c.softcap,
                          x_f16.p, f16_ok);
    };
    const bool small_out = (prop_rows <= 64);
    int32_t* cid_base = small_out ? prop_out_small_d.as<PropOutSmall>()->cands : cand_ids_d.as<int32_t>();
    float* sc_base = small_out ? prop_out_small_d.as<PropOutSmall>()->scores : scores_d.as<float>();
    for (int r0 = 0; r0 < prop_rows; r0 += kLogitsChunk) {
      const int mc = std::min(kLogitsChunk, prop_rows - r0);
      run_lm_head_chunk(prop_h.as<bf16>() + (size_t)r0 * c.hidden, mc, prop_f16 && r0 == 0);
      int32_t* cid_dst = cid_base + (size_t)r0 * 16;
      float* un_dst = unary_d.as<float>() + (size_t)r0 * 16;
      if (mc >= 48) {
        k::gl_launch_pdl(df_topk16_single_row_k, dim3(mc), dim3(256), 0, st,
                         logits_d.as<float>(), c.vocab, cid_dst, un_dst);
      } else {
        k::gl_launch_pdl(df_topk16_stage1_k, dim3(64, mc), dim3(128), 0, st,
                         logits_d.as<float>(), c.vocab, part_ids_d.as<int32_t>(), part_vals_d.as<float>());
        k::gl_launch_pdl(df_topk16_stage2_k, dim3(mc), dim3(256), 0, st,
                         part_ids_d.as<int32_t>(), part_vals_d.as<float>(), mc, cid_dst, un_dst);
      }
    }

    blas.gemm_bf16(prop_h.as<bf16>(), sel_proj.as<bf16>(), proj_h_d.as<bf16>(), prop_rows, c.selector_rank, c.hidden);
    if (c.selector_rank == 256) {
      k::gl_launch_pdl(df_score_edges_r256_k, dim3(prop_rows), dim3(512), 0, st,
                       pred_cb.as<bf16>(), succ_cb.as<bf16>(), proj_h_d.as<bf16>(),
                       cid_base, unary_d.as<float>(), anchors_d_ptr, S, k, sc_base);
    } else {
      df_score_edges_k<<<dim3(prop_rows, 16), c.selector_rank, 0, st>>>(
          pred_cb.as<bf16>(), succ_cb.as<bf16>(), proj_h_d.as<bf16>(),
          cid_base, unary_d.as<float>(), anchors_d_ptr, S, k, c.selector_rank, sc_base);
    }
    CUDA_CHECK(cudaGetLastError());
  }

  void sync_prop_ring_ptrs(const GlimmerDFlash2State* const* states, int S) {
    bool same = (last_prop_S == S);
    if (same) {
      for (int s = 0; s < S; ++s) {
        if (last_prop_k0s[s] != states[s]->key[0].as<bf16>()) {
          same = false;
          break;
        }
      }
    }
    if (same) return;
    for (int s = 0; s < S; ++s) {
      last_prop_k0s[s] = states[s]->key[0].as<bf16>();
      for (int l = 0; l < 5; ++l) {
        h_stage->ring_kv.ring_k[l * S + s] = states[s]->key[l].as<bf16>();
        h_stage->ring_kv.ring_v[l * S + s] = states[s]->value[l].as<bf16>();
      }
    }
    last_prop_S = S;
    CUDA_CHECK(cudaMemcpyAsync(ring_kv_ptrs_d.p, &h_stage->ring_kv,
                               offsetof(RingKvPack, ring_v) + (size_t)5 * S * sizeof(bf16*),
                               cudaMemcpyHostToDevice, st));
  }

  void run_propose_batch_and_d2h(const GlimmerDFlash2State* const* states, const int32_t* anchors,
                                 int S, int k, bool any_sampled,
                                 const int32_t*& cands_out, const float*& scores_out) {
    const int blk_rows = k + 1;
    const int tot_rows = S * blk_rows;
    const int prop_rows = S * k;
    const int ring_cap = states[0]->capacity;
    HIVE_CHECK(S >= 1 && S <= kMaxBatch && tot_rows <= kMaxDraftRows, "glimmer-dflash2: batch exceeds scratch");

    for (int s = 0; s < S; ++s) {
      const int base = s * blk_rows;
      h_stage->in.ids[base] = anchors[s];
      for (int i = 1; i < blk_rows; ++i) h_stage->in.ids[base + i] = c.mask_token_id;
      h_stage->in.pos[s] = states[s]->length;
      h_stage->in.valid_lo[s] = states[s]->valid_lo;
      h_stage->in.anchors[s] = anchors[s];
    }
    CUDA_CHECK(cudaMemcpyAsync(prop_in_slab_d.p, &h_stage->in,
                               offsetof(PropInPack, ids) + (size_t)tot_rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
    sync_prop_ring_ptrs(states, S);

    const int w4_mode = df2_w4a4_mode();
    // Use W4A4_1X8 draft lm_head + fused gather quant on batched S >= 2 (tot_rows <= 16) and T > 0 sampled requests,
    // while keeping exact W4A16_M16_DBL on single-stream T == 0 greedy!
    const bool batch_w4a4 = (tot_rows <= 16) && ((w4_mode >= 3) || (w4_mode >= 2 && (S >= 2 || any_sampled)));
    if (graph_on && S <= 16) {
      const uint64_t gkey = pack_prop_graph_key(S, k, ring_cap, batch_w4a4 ? 4 : 0);
      cudaGraphExec_t exec = propose_graphs.find(gkey);
      if (exec) {
        CUDA_CHECK(cudaGraphLaunch(exec, st));
      } else if (propose_graphs.count < 128) {
        // Warmup once eagerly so cuBLAS initializes any workspace/plans outside capture
        run_propose_gpu(S, k, ring_cap, false, false, batch_w4a4);
        CUDA_CHECK(cudaStreamSynchronize(st));
        GraphEntry ge;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        run_propose_gpu(S, k, ring_cap, false, false, batch_w4a4);
        CUDA_CHECK(cudaStreamEndCapture(st, &ge.graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
        propose_graphs.insert(gkey, ge);
        ++n_graph_captures;
      } else {
        run_propose_gpu(S, k, ring_cap, false, false, batch_w4a4);
      }
    } else {
      run_propose_gpu(S, k, ring_cap, false, false, batch_w4a4);
    }

    if (prop_rows <= 64) {
      CUDA_CHECK(cudaMemcpyAsync(&h_stage->out_small, prop_out_small_d.p,
                                 offsetof(PropOutSmall, scores) + (size_t)prop_rows * 16 * 16 * sizeof(float),
                                 cudaMemcpyDeviceToHost, st));
      cands_out = h_stage->out_small.cands;
      scores_out = h_stage->out_small.scores;
    } else {
      CUDA_CHECK(cudaMemcpyAsync(h_stage->cands, cand_ids_d.p, (size_t)prop_rows * 16 * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(h_stage->scores, scores_d.p, (size_t)prop_rows * 16 * 16 * 4, cudaMemcpyDeviceToHost, st));
      cands_out = h_stage->cands;
      scores_out = h_stage->scores;
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
  }

  static void decode_seq_drafts(const int32_t* cands_base, const float* scores_base, int k,
                                const Df2SampleSpec* sp,
                                std::vector<int32_t>& out_drafts, std::vector<float>& out_conf,
                                std::vector<hive::spec::Dist>* out_q) {
    const bool sampled = (sp != nullptr && sp->temperature > 0.f && sp->rng != nullptr);
    const float inv_t = sampled ? (1.f / sp->temperature) : 1.f;
    out_drafts.resize(k);
    out_conf.resize(k);
    if (out_q) out_q->resize(k);

    int prev_idx = 0;
    for (int e = 0; e < k; ++e) {
      const int32_t* cands = cands_base + (size_t)e * 16;
      const float* sc = scores_base + ((size_t)e * 16 + prev_idx) * 16;

      float mx = sc[0];
      int best_c = 0;
      for (int c = 1; c < 16; ++c) {
        if (sc[c] > mx) { mx = sc[c]; best_c = c; }
      }
      float probs[16];
      float sum = 0.f;
      for (int c = 0; c < 16; ++c) {
        probs[c] = std::exp((sc[c] - mx) * inv_t);
        sum += probs[c];
      }
      const float inv_sum = sum > 0.f ? (1.f / sum) : 0.f;
      for (int c = 0; c < 16; ++c) probs[c] *= inv_sum;

      int chosen = best_c;
      if (sampled) {
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double u = uni(*sp->rng);
        double cdf = 0.0;
        chosen = 15;
        for (int c = 0; c < 16; ++c) {
          cdf += probs[c];
          if (u < cdf) { chosen = c; break; }
        }
      }
      out_drafts[e] = cands[chosen];
      out_conf[e] = probs[chosen];
      if (out_q) {
        auto& dist = (*out_q)[e];
        dist.dense = false;
        dist.kept.clear();
        if (sampled) {
          dist.kept.reserve(16);
          for (int c = 0; c < 16; ++c) dist.kept.push_back({cands[c], probs[c]});
          std::sort(dist.kept.begin(), dist.kept.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
        } else {
          dist.kept.push_back({cands[chosen], 1.f});
        }
        dist.total = 1.0;
      }
      prev_idx = chosen;
    }
  }
};

GlimmerDFlash2::GlimmerDFlash2(const std::string& dir, const GlimmerConfig& target_cfg,
                               const k::Nvfp4Mat& target_embed, const k::Nvfp4Mat& target_lm_head,
                               Blas& blas, cudaStream_t st,
                               const uint8_t* lm_head_mxfp8_q, const uint8_t* lm_head_mxfp8_s,
                               bool cache_mxfp8)
    : p_(std::make_unique<Impl>(dir, target_cfg, target_embed, target_lm_head, blas, st,
                                lm_head_mxfp8_q, lm_head_mxfp8_s, cache_mxfp8)) {}
GlimmerDFlash2::~GlimmerDFlash2() = default;
const GlimmerDFlash2Config& GlimmerDFlash2::cfg() const { return p_->c; }
size_t GlimmerDFlash2::weight_bytes() const { return p_->w_bytes; }
long GlimmerDFlash2::graph_captures() const { return p_->n_graph_captures; }

int GlimmerDFlash2::capture_slot(int target_layer) const {
  const auto& tl = p_->c.target_layers;
  for (int i = 0; i < (int)tl.size(); ++i) {
    if (tl[i] == target_layer) return i;
  }
  return -1;
}

void GlimmerDFlash2::capture_layer(bf16* capture_buf, int slot, const bf16* h, int rows) {
  if (rows <= 0 || slot < 0) return;
  const int H = p_->c.hidden;
  const size_t tot = ((H & 7) == 0) ? ((size_t)rows * (H >> 3)) : ((size_t)rows * H);
  capture_slot_k<<<(unsigned)((tot + 255) / 256), 256, 0, p_->st>>>(h, capture_buf, rows, H, slot);
  CUDA_CHECK(cudaGetLastError());
}

void GlimmerDFlash2::append(GlimmerDFlash2State& state, int64_t start, const bf16* capture_buf, int rows) {
  if (rows <= 0) return;
  Impl& I = *p_;
  const bool src_f16_ready = I.next_app_f16_ready;
  I.next_app_f16_ready = false;
  const bool want_hi = hive::tree::hidraft_enabled();

  if (I.last_app_state != &state || I.last_app_k0 != state.key[0].as<bf16>()) {
    for (int l = 0; l < 5; ++l) {
      I.h_stage->app.ring_k[l] = state.key[l].as<bf16>();
      I.h_stage->app.ring_v[l] = state.value[l].as<bf16>();
    }
    CUDA_CHECK(cudaMemcpyAsync(I.app_meta_slab_d.p, &I.h_stage->app,
                               offsetof(Impl::AppMetaPack, ring_v) + 5 * sizeof(bf16*),
                               cudaMemcpyHostToDevice, I.st));
    I.last_app_state = &state;
    I.last_app_k0 = state.key[0].as<bf16>();
  }

  if (!want_hi) {
    const int keep = std::min(rows, I.c.window);
    const int skip = rows - keep;
    const int64_t pos0 = start + skip;
    const bf16* src = capture_buf + (size_t)skip * (5 * I.c.hidden);

    static const bool fc_sk = env_on_df("HIVE_GLIMMER_R14_SK", true);
    if (fc_sk && keep >= 3 && keep <= 16 && (I.fc.K % 256) == 0 && (I.fc.N & 3) == 0 &&
        (size_t)2 * keep * I.fc.N * sizeof(float) <= I.gu_blk.n) {
      k::nvfp4_w4a16_gemv(I.fc.view(), src, I.fc.K, keep, I.ctx_proj.as<bf16>(), nullptr, I.fc.N, I.st,
                          1.f, 0.f, I.x_f16.p, src_f16_ready && skip == 0, I.gu_blk.as<float>(), 2, true);
    } else {
      I.matmul_nvfp4(I.fc, src, keep, I.ctx_proj.as<bf16>(), src_f16_ready && skip == 0);
    }
    const bool kv_f16 = (keep >= 3 && keep <= 64 && (I.c.hidden % 256) == 0);
    k::rmsnorm(I.ctx_proj.as<bf16>(), I.c.hidden, I.hidden_norm.as<bf16>(), keep, I.c.hidden, I.c.eps,
               kv_f16 ? nullptr : I.ctx_norm.as<bf16>(), I.c.hidden, I.st,
               kv_f16 ? I.x_f16.p : nullptr, kv_f16 ? k::w4a16_f16_mpad(keep) : 0);
    I.matmul_nvfp4(I.ctx_kv_all, I.ctx_norm.as<bf16>(), keep, I.ctx_kv.as<bf16>(), kv_f16);
    bf16* const null_raw = nullptr;
    k::gl_launch_pdl(df_head_norm_rope_ring_all5_k, dim3(keep, (5 * I.c.kv_heads + 3) / 4), dim3(128), 0, I.st,
                     I.ctx_kv.as<bf16>(), I.k_norms_all.as<bf16>(),
                     I.app_ring_k_d_ptr, I.app_ring_v_d_ptr,
                     keep, I.c.kv_heads, pos0, state.capacity, I.c.eps, I.inv_freq_d.as<float>(),
                     null_raw, null_raw);
    state.length = start + rows;
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  if (!state.hidraft) state.hidraft = std::make_shared<HiDraftStore>();
  // Tile across full chunk in `window` (2048) slices with async double-buffered D2H + background CPU ingest
  // so the main GPU prefill stream never stalls on cudaStreamSynchronize or host page allocations.
  for (int off = 0; off < rows; off += I.c.window) {
    const int chunk = std::min(I.c.window, rows - off);
    const int64_t pos0 = start + off;
    const bf16* src = capture_buf + (size_t)off * (5 * I.c.hidden);

    const int slot = I.hi_slot_cursor;
    I.hi_slot_cursor ^= 1;
    {
      std::unique_lock<std::mutex> lk(I.hi_q_mu);
      I.hi_q_cv.wait(lk, [&] { return !I.hi_slot_busy[slot]; });
    }
    CUDA_CHECK(cudaStreamWaitEvent(I.st, I.hi_d2h_ev[slot], 0));

    I.matmul_nvfp4(I.fc, src, chunk, I.ctx_proj.as<bf16>());
    const bool kv_f16 = (chunk >= 3 && chunk <= 64 && (I.c.hidden % 256) == 0);
    k::rmsnorm(I.ctx_proj.as<bf16>(), I.c.hidden, I.hidden_norm.as<bf16>(), chunk, I.c.hidden, I.c.eps,
               kv_f16 ? nullptr : I.ctx_norm.as<bf16>(), I.c.hidden, I.st,
               kv_f16 ? I.x_f16.p : nullptr, kv_f16 ? k::w4a16_f16_mpad(chunk) : 0);
    I.matmul_nvfp4(I.ctx_kv_all, I.ctx_norm.as<bf16>(), chunk, I.ctx_kv.as<bf16>(), kv_f16);
    k::gl_launch_pdl(df_head_norm_rope_ring_all5_k, dim3(chunk, (5 * I.c.kv_heads + 3) / 4), dim3(128), 0, I.st,
                     I.ctx_kv.as<bf16>(), I.k_norms_all.as<bf16>(),
                     I.app_ring_k_d_ptr, I.app_ring_v_d_ptr,
                     chunk, I.c.kv_heads, pos0, state.capacity, I.c.eps, I.inv_freq_d.as<float>(),
                     I.raw_k_d[slot].as<bf16>(), I.raw_v_d[slot].as<bf16>());
    const bool aligned_means = ((pos0 % HiDraftStore::kPageTok) == 0) && (chunk >= HiDraftStore::kPageTok);
    const int n_full_pages = aligned_means ? (chunk / HiDraftStore::kPageTok) : 0;
    if (n_full_pages > 0) {
      df_hidraft_page_mean_k<<<n_full_pages, 256, 0, I.st>>>(
          I.raw_k_d[slot].as<bf16>(), I.hi_mean_d[slot].as<float>(), n_full_pages);
    }
    CUDA_CHECK(cudaEventRecord(I.hi_gpu_ev[slot], I.st));

    const size_t copy_bytes = (size_t)5 * chunk * I.c.kv_dim() * sizeof(bf16);
    CUDA_CHECK(cudaStreamWaitEvent(I.hi_copy_st, I.hi_gpu_ev[slot], 0));
    CUDA_CHECK(cudaMemcpyAsync(I.h_raw_k_pin[slot], I.raw_k_d[slot].p, copy_bytes, cudaMemcpyDeviceToHost, I.hi_copy_st));
    CUDA_CHECK(cudaMemcpyAsync(I.h_raw_v_pin[slot], I.raw_v_d[slot].p, copy_bytes, cudaMemcpyDeviceToHost, I.hi_copy_st));
    if (n_full_pages > 0) {
      CUDA_CHECK(cudaMemcpyAsync(I.h_hi_mean_pin[slot], I.hi_mean_d[slot].p,
                                 (size_t)n_full_pages * I.c.kv_dim() * sizeof(float),
                                 cudaMemcpyDeviceToHost, I.hi_copy_st));
    }
    CUDA_CHECK(cudaEventRecord(I.hi_d2h_ev[slot], I.hi_copy_st));

    const uint64_t g = state.hidraft->gen.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> slk(state.hidraft->mu);
      ++state.hidraft->pending_jobs;
    }
    {
      std::lock_guard<std::mutex> lk(I.hi_q_mu);
      I.hi_slot_busy[slot] = true;
      I.hi_q.push_back(Impl::HiJob{state.hidraft, g, pos0, chunk, slot, n_full_pages > 0});
    }
    I.hi_q_cv.notify_one();
  }
  state.length = start + rows;
  CUDA_CHECK(cudaGetLastError());
}

void GlimmerDFlash2::append_accepted_tree(GlimmerDFlash2State& state, int64_t start, const bf16* capture_buf,
                                          const int16_t* acc_nodes_d, int n_keep, bool need_gather, bf16* gather_buf) {
  if (n_keep <= 0) return;
  Impl& I = *p_;
  if (need_gather) {
    const bool direct_f16 = !hive::tree::hidraft_enabled() && (n_keep >= 3 && n_keep <= 64) && ((5 * I.c.hidden) % 256 == 0);
    const int grid_rows = direct_f16 ? k::w4a16_f16_mpad(n_keep) : n_keep;
    df_gather_acc_cap_k<<<grid_rows, 256, 0, I.st>>>(
        capture_buf, acc_nodes_d, direct_f16 ? nullptr : gather_buf, 5 * I.c.hidden,
        direct_f16 ? I.x_f16.as<__half>() : nullptr, n_keep);
    I.next_app_f16_ready = direct_f16;
    append(state, start, gather_buf, n_keep);
  } else {
    append(state, start, capture_buf, n_keep);
  }
}

void GlimmerDFlash2::prepare_append_batch(GlimmerDFlash2State* const* states, const int64_t* starts, const int* n_q_arr, int S) {
  Impl& I = *p_;
  I.last_app_state = nullptr;
  int tot = 0;
  for (int s = 0; s < S; ++s) {
    for (int q = 0; q < n_q_arr[s]; ++q) {
      I.h_stage->app.row_seq[tot] = s;
      I.h_stage->app.row_pos[tot] = starts[s] + q;
      ++tot;
    }
    for (int l = 0; l < 5; ++l) {
      I.h_stage->app.ring_k[l * S + s] = states[s]->key[l].as<bf16>();
      I.h_stage->app.ring_v[l * S + s] = states[s]->value[l].as<bf16>();
    }
  }
  HIVE_CHECK(S <= Impl::kMaxBatch && tot <= Impl::kMaxDraftRows, "glimmer-dflash2: append_batch exceeds scratch");
  // Single packed H2D DMA replaces 4 separate cudaMemcpyAsync calls!
  CUDA_CHECK(cudaMemcpyAsync(I.app_meta_slab_d.p, &I.h_stage->app,
                             offsetof(Impl::AppMetaPack, row_pos) + (size_t)tot * sizeof(int64_t),
                             cudaMemcpyHostToDevice, I.st));
}

void GlimmerDFlash2::append_batch_gpu(const bf16* capture_buf, int tot_rows, int S, int ring_cap) {
  if (tot_rows <= 0) return;
  Impl& I = *p_;
  I.matmul_nvfp4(I.fc, capture_buf, tot_rows, I.ctx_proj.as<bf16>());
  const bool kv_f16 = (tot_rows >= 3 && tot_rows <= 64 && (I.c.hidden % 256) == 0);
  k::rmsnorm(I.ctx_proj.as<bf16>(), I.c.hidden, I.hidden_norm.as<bf16>(), tot_rows, I.c.hidden, I.c.eps,
             kv_f16 ? nullptr : I.ctx_norm.as<bf16>(), I.c.hidden, I.st,
             kv_f16 ? I.x_f16.p : nullptr, kv_f16 ? k::w4a16_f16_mpad(tot_rows) : 0);
  I.matmul_nvfp4(I.ctx_kv_all, I.ctx_norm.as<bf16>(), tot_rows, I.ctx_kv.as<bf16>(), kv_f16);
  const int64_t* const null_slot = nullptr;
  k::gl_launch_pdl(df_head_norm_rope_ring_batch_all5_k, dim3(tot_rows, (5 * I.c.kv_heads + 3) / 4), dim3(128), 0, I.st,
                   I.ctx_kv.as<bf16>(), I.k_norms_all.as<bf16>(),
                   I.app_ring_k_d_ptr, I.app_ring_v_d_ptr,
                   I.app_row_seq_d_ptr, I.app_row_pos_d_ptr, null_slot,
                   tot_rows, S, I.c.kv_heads, ring_cap, I.c.eps, I.inv_freq_d.as<float>());
  CUDA_CHECK(cudaGetLastError());
}

void GlimmerDFlash2::advance_append_batch(GlimmerDFlash2State* const* states, const int64_t* starts, const int* n_q_arr, int S) {
  for (int s = 0; s < S; ++s) states[s]->length = starts[s] + n_q_arr[s];
}

void GlimmerDFlash2::prepare_append_tree(GlimmerDFlash2State& state, int64_t pos0, const int16_t* depth, int B) {
  Impl& I = *p_;
  I.last_app_state = nullptr;
  HIVE_CHECK(B >= 1 && B <= Impl::kMaxDraftRows, "glimmer-dflash2: append_tree exceeds scratch");
  for (int i = 0; i < B; ++i) {
    I.h_stage->app.row_seq[i] = 0;
    I.h_stage->app.row_pos[i] = pos0 + depth[i];
    I.h_stage->app.row_slot[i] = pos0 + i;
  }
  for (int l = 0; l < 5; ++l) {
    I.h_stage->app.ring_k[l] = state.key[l].as<bf16>();
    I.h_stage->app.ring_v[l] = state.value[l].as<bf16>();
  }
  // Single packed H2D DMA replaces 5 separate cudaMemcpyAsync calls!
  CUDA_CHECK(cudaMemcpyAsync(I.app_meta_slab_d.p, &I.h_stage->app,
                             offsetof(Impl::AppMetaPack, row_slot) + (size_t)B * sizeof(int64_t),
                             cudaMemcpyHostToDevice, I.st));
}

void GlimmerDFlash2::append_tree_gpu(const bf16* capture_buf, int B, int ring_cap) {
  if (B <= 0) return;
  Impl& I = *p_;
  I.matmul_nvfp4(I.fc, capture_buf, B, I.ctx_proj.as<bf16>());
  const bool kv_f16 = (B >= 3 && B <= 64 && (I.c.hidden % 256) == 0);
  k::rmsnorm(I.ctx_proj.as<bf16>(), I.c.hidden, I.hidden_norm.as<bf16>(), B, I.c.hidden, I.c.eps,
             kv_f16 ? nullptr : I.ctx_norm.as<bf16>(), I.c.hidden, I.st,
             kv_f16 ? I.x_f16.p : nullptr, kv_f16 ? k::w4a16_f16_mpad(B) : 0);
  I.matmul_nvfp4(I.ctx_kv_all, I.ctx_norm.as<bf16>(), B, I.ctx_kv.as<bf16>(), kv_f16);
  k::gl_launch_pdl(df_head_norm_rope_ring_batch_all5_k, dim3(B, (5 * I.c.kv_heads + 3) / 4), dim3(128), 0, I.st,
                   I.ctx_kv.as<bf16>(), I.k_norms_all.as<bf16>(),
                   I.app_ring_k_d_ptr, I.app_ring_v_d_ptr,
                   I.app_row_seq_d_ptr, I.app_row_pos_d_ptr, I.app_row_slot_d_ptr,
                   B, 1, I.c.kv_heads, ring_cap, I.c.eps, I.inv_freq_d.as<float>());
  CUDA_CHECK(cudaGetLastError());
}

void GlimmerDFlash2::compact_ring_kv(GlimmerDFlash2State& state, int64_t pos0, const int16_t* acc_nodes_d, int n_keep) {
  Impl& I = *p_;
  if (n_keep > 1) {
    if (I.last_app_state != &state || I.last_app_k0 != state.key[0].as<bf16>()) {
      for (int l = 0; l < 5; ++l) {
        I.h_stage->app.ring_k[l] = state.key[l].as<bf16>();
        I.h_stage->app.ring_v[l] = state.value[l].as<bf16>();
      }
      CUDA_CHECK(cudaMemcpyAsync(I.app_meta_slab_d.p, &I.h_stage->app,
                                 offsetof(Impl::AppMetaPack, ring_v) + 5 * sizeof(bf16*),
                                 cudaMemcpyHostToDevice, I.st));
      I.last_app_state = &state;
      I.last_app_k0 = state.key[0].as<bf16>();
    }
    df_compact_ring_kv_k<<<5, I.c.kv_dim() >> 3, 0, I.st>>>(
        I.app_ring_k_d_ptr, I.app_ring_v_d_ptr,
        I.c.kv_dim(), state.capacity, pos0, acc_nodes_d, n_keep);
    CUDA_CHECK(cudaGetLastError());
  }
  state.length = pos0 + n_keep;
}

void GlimmerDFlash2::propose_batch(const GlimmerDFlash2State* const* states, const int32_t* anchors, int S, int k_req,
                                   std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                                   const std::vector<Df2SampleSpec>* specs,
                                   std::vector<std::vector<hive::spec::Dist>>* q_dists) {
  Impl& I = *p_;
  const int k = std::clamp(k_req, 1, I.c.block_size - 1);
  const bool any_sampled = (specs != nullptr && !specs->empty() && (*specs)[0].temperature > 0.f);
  const int32_t* cands_all = nullptr;
  const float* scores_all = nullptr;
  I.run_propose_batch_and_d2h(states, anchors, S, k, any_sampled, cands_all, scores_all);

  // Reuse inner vector capacities across steps instead of assign(S, {}) freeing and reallocating 3*S buffers/step.
  drafts.resize(S);
  conf.resize(S);
  if (q_dists) q_dists->resize(S);

  for (int s = 0; s < S; ++s) {
    const Df2SampleSpec* sp = (specs && s < (int)specs->size()) ? &(*specs)[s] : nullptr;
    Impl::decode_seq_drafts(cands_all + (size_t)s * k * 16, scores_all + (size_t)s * k * 16 * 16, k, sp,
                            drafts[s], conf[s], q_dists ? &(*q_dists)[s] : nullptr);
  }
}

int GlimmerDFlash2::propose(const GlimmerDFlash2State& state, int32_t anchor, int k_req,
                            std::vector<int32_t>& drafts, std::vector<float>& conf,
                            const Df2SampleSpec* spec, std::vector<hive::spec::Dist>* q_dists) {
  Impl& I = *p_;
  const int k = std::clamp(k_req, 1, I.c.block_size - 1);
  const GlimmerDFlash2State* st_arr[1] = {&state};
  const int32_t* cands_all = nullptr;
  const float* scores_all = nullptr;
  I.run_propose_batch_and_d2h(st_arr, &anchor, 1, k, (spec != nullptr && spec->temperature > 0.f), cands_all, scores_all);
  Impl::decode_seq_drafts(cands_all, scores_all, k, spec, drafts, conf, q_dists);
  return (int)drafts.size();
}

bool GlimmerDFlash2::propose_tree(GlimmerDFlash2State& state, int32_t anchor, int k_req, int budget,
                                  float temperature, std::mt19937_64* rng, const std::vector<int32_t>* suffix,
                                  hive::tree::DraftTree& out_tree, const hive::tree::TreeBuildOpts* opts) {
  Impl& I = *p_;
  const int k = std::clamp(k_req, 1, I.c.block_size - 1);
  const int blk_rows = k + 1;
  const int ring_cap = state.capacity;

  // HiDraft (arXiv:2612.14420): select up to 23 top distant 64-token pages when seq length >= HIVE_GLIMMER_HIDRAFT_MIN_CTX (default 32768).
  static const int64_t hi_min_ctx = [] {
    const char* v = getenv("HIVE_GLIMMER_HIDRAFT_MIN_CTX");
    return (v && *v) ? std::max<int64_t>(HiDraftStore::kMinLen, std::atoll(v)) : 32768;
  }();
  bool use_hidraft = false;
  const bool want_hi = hive::tree::hidraft_enabled() && state.hidraft != nullptr;
  const bool tap_q = want_hi && state.length >= std::max<int64_t>(2048, hi_min_ctx - 2048);
  if (want_hi && state.length >= hi_min_ctx) {
    std::vector<int32_t> sel_pages;
    const int n_sel = state.hidraft->select_pages(state.length, sel_pages);
    if (n_sel > 0) {
      const int n_far = n_sel * HiDraftStore::kPageTok;
      const bool cache_hit = (I.hi_staged_owner == &state && I.hi_staged_ver == state.hidraft->version &&
                              I.hi_staged_pages == sel_pages);
      if (!cache_hit) {
        for (int l = 0; l < 5; ++l) {
          uint16_t* dk_l = I.h_hi_k_pin + (size_t)l * HiDraftStore::kMaxFarTok * HiDraftStore::kKvDim;
          uint16_t* dv_l = I.h_hi_v_pin + (size_t)l * HiDraftStore::kMaxFarTok * HiDraftStore::kKvDim;
          for (int i = 0; i < n_sel; ++i) {
            const auto& pg = state.hidraft->pages[(size_t)sel_pages[i]];
            const size_t src_off = (size_t)l * HiDraftStore::kPageLayerElems;
            const size_t dst_off = (size_t)i * HiDraftStore::kPageLayerElems;
            memcpy(dk_l + dst_off, pg.k_raw.data() + src_off, HiDraftStore::kPageLayerElems * sizeof(uint16_t));
            memcpy(dv_l + dst_off, pg.v.data() + src_off, HiDraftStore::kPageLayerElems * sizeof(uint16_t));
          }
        }
        const size_t layer_copy_bytes = (size_t)n_sel * HiDraftStore::kPageLayerElems * sizeof(uint16_t);
        for (int l = 0; l < 5; ++l) {
          const size_t l_off = (size_t)l * HiDraftStore::kMaxFarTok * HiDraftStore::kKvDim;
          CUDA_CHECK(cudaMemcpyAsync(I.hi_k_raw_d.as<uint16_t>() + l_off, I.h_hi_k_pin + l_off,
                                     layer_copy_bytes, cudaMemcpyHostToDevice, I.st));
          CUDA_CHECK(cudaMemcpyAsync(I.hi_v_d.as<uint16_t>() + l_off, I.h_hi_v_pin + l_off,
                                     layer_copy_bytes, cudaMemcpyHostToDevice, I.st));
        }
        I.hi_staged_owner = &state;
        I.hi_staged_ver = state.hidraft->version;
        I.hi_staged_pages = sel_pages;
      }
      I.h_stage->hi_n_far = n_far;
      CUDA_CHECK(cudaMemcpyAsync(I.hi_n_far_d.p, &I.h_stage->hi_n_far, sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
      use_hidraft = true;
    }
  }

  I.h_stage->in.ids[0] = anchor;
  for (int i = 1; i < blk_rows; ++i) I.h_stage->in.ids[i] = I.c.mask_token_id;
  I.h_stage->in.pos[0] = state.length;
  I.h_stage->in.valid_lo[0] = state.valid_lo;
  I.h_stage->in.anchors[0] = anchor;
  // Single packed H2D DMA replaces 4 separate per-step cudaMemcpyAsync calls, and ring pointer arrays
  // are uploaded only when the sequence/allocation changes (saving 5 of 6 H2D driver calls per step!).
  CUDA_CHECK(cudaMemcpyAsync(I.prop_in_slab_d.p, &I.h_stage->in,
                             offsetof(Impl::PropInPack, ids) + (size_t)blk_rows * sizeof(int32_t),
                             cudaMemcpyHostToDevice, I.st));
  const GlimmerDFlash2State* st_one[1] = {&state};
  I.sync_prop_ring_ptrs(st_one, 1);

  const bool allow_w4a4 = (temperature > 0.f) || (df2_w4a4_mode() >= 3);
  const int hi_mode = (use_hidraft ? 2 : 0) | (tap_q ? 1 : 0) | (allow_w4a4 ? 4 : 0);
  if (I.graph_on) {
    const uint64_t gkey = Impl::pack_prop_graph_key(1, k, ring_cap, hi_mode);
    cudaGraphExec_t exec = I.propose_graphs.find(gkey);
    if (exec) {
      CUDA_CHECK(cudaGraphLaunch(exec, I.st));
    } else if (I.propose_graphs.count < 128) {
      I.run_propose_gpu(1, k, ring_cap, use_hidraft, tap_q, allow_w4a4);
      CUDA_CHECK(cudaStreamSynchronize(I.st));
      Impl::GraphEntry ge;
      CUDA_CHECK(cudaStreamBeginCapture(I.st, cudaStreamCaptureModeRelaxed));
      I.run_propose_gpu(1, k, ring_cap, use_hidraft, tap_q, allow_w4a4);
      CUDA_CHECK(cudaStreamEndCapture(I.st, &ge.graph));
      CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
      I.propose_graphs.insert(gkey, ge);
      ++I.n_graph_captures;
    } else {
      I.run_propose_gpu(1, k, ring_cap, use_hidraft, tap_q, allow_w4a4);
    }
  } else {
    I.run_propose_gpu(1, k, ring_cap, use_hidraft, tap_q, allow_w4a4);
  }

  // Single packed D2H DMA for cands + scores (k <= 15 <= 64).
  CUDA_CHECK(cudaMemcpyAsync(&I.h_stage->out_small, I.prop_out_small_d.p,
                             offsetof(Impl::PropOutSmall, scores) + (size_t)k * 16 * 16 * sizeof(float),
                             cudaMemcpyDeviceToHost, I.st));
  if (tap_q) {
    CUDA_CHECK(cudaMemcpyAsync(I.h_stage->q_tap, I.q_tap_d.p, (size_t)HiDraftStore::kKvDim * sizeof(float), cudaMemcpyDeviceToHost, I.st));
  }
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  if (tap_q && state.hidraft) {
    state.hidraft->push_q(I.h_stage->q_tap);
  }
  const int32_t* tree_cands = I.h_stage->out_small.cands;
  const float* tree_scores = I.h_stage->out_small.scores;

  static const float base_tree_temp = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_TEMP");
    return (v && *v) ? std::max(0.25f, (float)std::atof(v)) : 1.5f;
  }();
  static const int max_branch = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_BRANCH");
    return (v && *v) ? std::clamp(std::atoi(v), 2, 8) : 4;
  }();
  static const float min_prob = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_MINP");
    return (v && *v) ? std::clamp((float)std::atof(v), 0.001f, 0.5f) : 0.015f;
  }();
  static const float spine_min_prob = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_SPINE_MINP");
    return (v && *v) ? std::max(0.f, (float)std::atof(v)) : 0.02f;
  }();
  static const int min_spine_depth = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_MIN_SPINE");
    return (v && *v) ? std::clamp(std::atoi(v), 1, 15) : 4;
  }();
  const float eff_temp = (temperature > 0.f) ? std::clamp(temperature * 1.6f, 1.25f, base_tree_temp) : base_tree_temp;

  // Optional adaptive tree budget (HIVE_GLIMMER_TREE_ADAPTIVE=1): when DFlash-2's top-1 spine already has high
  // expected acceptance length (>= HIVE_GLIMMER_TREE_ADAPT_E, default 7.5), shrink verify tree to B=16 so verification
  // takes the faster M<=16 nostall16 + single-tile path without wasting FLOPs on unused side branches (100% lossless).
  static const bool adapt_budget = env_on_df("HIVE_GLIMMER_TREE_ADAPTIVE", false);
  static const float adapt_e_thresh = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_ADAPT_E");
    return (v && *v) ? std::max(1.f, (float)std::atof(v)) : 7.5f;
  }();
  int eff_budget = budget;
  if (adapt_budget && budget >= 24 && k >= 8) {
    int prev_c = 0;
    float surv = 1.f;
    float e_chain = 0.f;
    const float inv_t_check = (temperature > 0.f) ? (1.f / temperature) : 1.f;
    for (int step = 0; step < k; ++step) {
      const float* sc = tree_scores + ((size_t)step * 16 + prev_c) * 16;
      float mx = sc[0];
      int best_c = 0;
      for (int c = 1; c < 16; ++c) {
        if (sc[c] > mx) { mx = sc[c]; best_c = c; }
      }
      float sum = 0.f;
      for (int c = 0; c < 16; ++c) sum += std::exp((sc[c] - mx) * inv_t_check);
      const float p_top = (sum > 0.f) ? (1.f / sum) : 0.f;
      surv *= p_top;
      e_chain += surv;
      prev_c = best_c;
      if (surv < 0.01f) break;
    }
    if (e_chain >= adapt_e_thresh) eff_budget = 16;
  }

  static const float tree_prune_gain = [] {
    const char* v = getenv("HIVE_GLIMMER_TREE_PRUNE");
    return (v && *v) ? std::max(0.f, (float)atof(v)) : 0.f;
  }();
  float e16 = 1.f, etot = 1.f;
  const float min_exp = (tree_prune_gain > 0.f && temperature > 0.f) ? (0.5f * min_prob) : 0.f;
  out_tree = hive::tree::build_dflash2_tree(anchor, tree_cands, tree_scores, k, 16,
                                            eff_budget, eff_temp, max_branch, min_prob,
                                            temperature, rng,
                                            (temperature > 0.f) ? spine_min_prob : std::max(spine_min_prob, 0.04f),
                                            (temperature > 0.f) ? min_spine_depth : std::max(min_spine_depth, 5),
                                            min_exp, &e16, &etot, opts);
  const int adapt_prose_b = hive::tree::adapt_prose_budget();
  const float adapt_prose_r = hive::tree::adapt_prose_ratio();
  static const bool tree_roofline = env_on_df("HIVE_GLIMMER_TREE_ROOFLINE", true);
  static const float adapt_greedy_r = [] {
    const char* v = getenv("HIVE_TREE_ADAPT_GREEDY_RATIO");
    return (v && *v) ? std::clamp((float)std::atof(v), 0.f, 3.0f) : -1.f;
  }();
  // Context-length-aware SM120 roofline cost model: B=16 runs 1 global Split-K wave + M<=16 nostall16/SK=4 GEMMs,
  // whereas B=32 runs 2 global Split-K waves + cuBLASLt M_pad=64 GEMMs (T_32/T_16 rises from ~1.21 at 0K to ~1.37 at 210K).
  const float ctx_k = (float)std::max<int64_t>(0, state.length) * (1.f / 1024.f);
  const float t16_ms = (ctx_k <= 32.f) ? (12.8f + 0.020f * ctx_k) : (13.44f + 0.015f * (ctx_k - 32.f));
  const float t32_ms = (ctx_k <= 32.f) ? (15.5f + 0.032f * ctx_k) : (16.52f + 0.031f * (ctx_k - 32.f));
  const float roofline_scale = tree_roofline ? ((t32_ms / t16_ms) * (12.8f / 15.5f)) : 1.0f;

  int target_b = eff_budget;
  if (temperature > 0.f) {
    const float eff_prose_r = adapt_prose_r * roofline_scale;
    if (adapt_prose_b >= 8 && adapt_prose_b <= 16 && out_tree.size() > adapt_prose_b && etot < e16 * eff_prose_r) {
      target_b = adapt_prose_b;
    } else if (tree_prune_gain > 0.f && out_tree.size() > 16 && e16 < 2.8f && (etot - e16) < tree_prune_gain) {
      target_b = 16;
    }
  } else {
    const float base_gr = (adapt_greedy_r >= 0.f) ? adapt_greedy_r : ((tree_roofline && ctx_k >= 96.f) ? 1.16f : 0.f);
    const float eff_greedy_r = base_gr * roofline_scale;
    if ((eff_greedy_r >= 1.0f && out_tree.size() > 16 && etot < e16 * eff_greedy_r) ||
        (tree_roofline && out_tree.size() > 16 && e16 >= 8.0f && etot < e16 * 1.08f)) {
      target_b = 16;
    }
  }

  if (suffix && !suffix->empty()) {
    // Merge suffix branch INSIDE target_b (e.g. 16 on long context / confident trees, or 32 on broad trees)
    // so incidental 6-gram suffix hits in 100K-250K histories never force B=32 2-wave global KV reads!
    const int max_sfx = (target_b <= 16) ? std::min<int>((int)suffix->size(), 3)
                                         : std::min<int>((int)suffix->size(), (target_b >= 24) ? 8 : 3);
    int cur = 0, shared = 0;
    for (int si = 0; si < (int)suffix->size(); ++si) {
      const int ex = out_tree.find_child(cur, (*suffix)[(size_t)si]);
      if (ex >= 0 && ex < target_b) {
        cur = ex;
        ++shared;
      } else {
        break;
      }
    }
    const int need_new = std::min(max_sfx, (int)suffix->size() - shared);
    const int keep_neural = std::max(4, target_b - std::max(0, need_new));
    if (out_tree.size() > keep_neural) out_tree.truncate(keep_neural);
    hive::tree::merge_suffix_branch(out_tree, *suffix, target_b);
  } else if (out_tree.size() > target_b) {
    out_tree.truncate(target_b);
  }
  return out_tree.size() >= 2;
}

}  // namespace hive::glimmer
