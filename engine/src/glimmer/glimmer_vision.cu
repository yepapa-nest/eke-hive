// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// ViT-G/14 50-layer perception vision encoder for Muse Glimmer 1.5.
// Weights: patch_embedding / adapter / projection in BF16, attn.{q,k,v,proj} & mlp.fc2 in MXFP8, mlp.fc1 in W4A16_NVFP4.
#include "hive/glimmer/glimmer_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_fp8.h>

#include "hive/devbuf.h"
#include "hive/glimmer/glimmer_kernels.h"
#include "hive/warp_reduce.cuh"

namespace hive::glimmer {
namespace {

const TensorInfo* ckpt_find(Checkpoint& ckpt, const std::string& name) {
  return ckpt.has(name) ? &ckpt.get(name) : nullptr;
}

__device__ __forceinline__ float2 vt_e4m3x2_to_f2(uint16_t raw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  __nv_fp8_e4m3 lo, hi;
  lo.__x = (uint8_t)(raw & 0xFFu);
  hi.__x = (uint8_t)(raw >> 8);
  return make_float2(float(lo), float(hi));
#endif
}

__global__ void mxfp8_dequant_vec16_k(const uint8_t* __restrict__ q, const uint8_t* __restrict__ sc,
                                      int N, int K, bf16* __restrict__ out) {
  const int k16 = K >> 4;
  const int k_grp = K >> 5;
  const size_t tot16 = (size_t)N * k16;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot16; i += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(i / k16);
    const int c16 = (int)(i - (size_t)n * k16);
    const uint8_t e = __ldg(sc + (size_t)n * k_grp + (c16 >> 1));
    const float s = (e == 0u) ? 0.f : __uint_as_float((uint32_t)e << 23);
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + (i << 4)));
    const uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
    __nv_bfloat162 o0[4], o1[4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t a = w[j];
      const float2 f0 = vt_e4m3x2_to_f2((uint16_t)(a & 0xFFFFu));
      const float2 f1 = vt_e4m3x2_to_f2((uint16_t)(a >> 16));
      o0[j * 2 + 0] = __floats2bfloat162_rn(f0.x * s, f0.y * s);
      o0[j * 2 + 1] = __floats2bfloat162_rn(f1.x * s, f1.y * s);
      const uint32_t b = w[2 + j];
      const float2 g0 = vt_e4m3x2_to_f2((uint16_t)(b & 0xFFFFu));
      const float2 g1 = vt_e4m3x2_to_f2((uint16_t)(b >> 16));
      o1[j * 2 + 0] = __floats2bfloat162_rn(g0.x * s, g0.y * s);
      o1[j * 2 + 1] = __floats2bfloat162_rn(g1.x * s, g1.y * s);
    }
    bf16* dst = out + (i << 4);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o0);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(o1);
  }
}

__global__ void mxfp8_dequant_k(const uint8_t* __restrict__ q, const uint8_t* __restrict__ sc,
                                int N, int K, bf16* __restrict__ out) {
  const size_t tot = (size_t)N * K;
  const int k_grp = K >> 5;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(i / K), k = (int)(i % K);
    const uint8_t e = sc[(size_t)n * k_grp + (k >> 5)];
    const uint32_t bits = (uint32_t)e << 23;
    const float s = (e == 0) ? 0.f : __uint_as_float(bits);
    __nv_fp8_e4m3 v;
    v.__x = q[i];
    out[i] = f2bf(float(v) * s);
  }
}

struct Mxfp8Mat {
  DevBuf q;      // F8_E4M3 [N, K]
  DevBuf sc;     // U8 UE8M0 [N, K/32]
  DevBuf sc_swz; // U8 UE8M0 cuBLASLt 128x4 swizzled
  DevBuf b;      // BF16 [N] (optional)
  int N = 0, K = 0;
};

struct Nvfp4Owned {
  DevBuf packed;
  DevBuf scales;
  DevBuf mxfp8_q;
  DevBuf mxfp8_s;
  DevBuf b;   // BF16 [N] (optional)
  int N = 0, K = 0;
  float scale2 = 1.f;
  k::Nvfp4Mat view() const {
    return {packed.as<uint8_t>(), scales.as<uint8_t>(), nullptr, N, K, scale2, 0.f};
  }
};

struct VisLayer {
  DevBuf norm1_w, norm1_b, norm2_w, norm2_b;
  Mxfp8Mat qkv, proj, fc2;
  Nvfp4Owned fc1;
};

DevBuf upload_t(const TensorInfo* t, const char* name) {
  HIVE_CHECK(t != nullptr, std::string("glimmer-vision: missing tensor ") + name);
  DevBuf b(t->nbytes);
  CUDA_CHECK(cudaMemcpy(b.p, t->data, t->nbytes, cudaMemcpyHostToDevice));
  return b;
}

float read_f32(const TensorInfo* t, const char* name) {
  HIVE_CHECK(t != nullptr && t->dtype == "F32" && t->numel() == 1, std::string("glimmer-vision: missing F32 ") + name);
  float v = 1.f;
  memcpy(&v, t->data, 4);
  return v;
}

Mxfp8Mat load_mxfp8(Checkpoint& ckpt, const std::string& pfx, cudaStream_t st) {
  Mxfp8Mat m;
  const TensorInfo* tw = ckpt_find(ckpt, pfx + ".weight");
  const TensorInfo* ts = ckpt_find(ckpt, pfx + ".weight_scale_inv");
  HIVE_CHECK(tw && ts, "glimmer-vision: missing MXFP8 " + pfx);
  m.N = (int)tw->shape[0];
  m.K = (int)tw->shape[1];
  m.q = upload_t(tw, (pfx + ".weight").c_str());
  m.sc = upload_t(ts, (pfx + ".weight_scale_inv").c_str());
  if ((m.K % 128) == 0 && (m.N % 16) == 0) {
    m.sc_swz.alloc(k::mxfp8_swz_bytes(m.N, m.K));
    k::swizzle_mxfp8_scales(m.sc.as<uint8_t>(), m.N, m.K, m.sc_swz.as<uint8_t>(), st);
  }
  if (const TensorInfo* tb = ckpt_find(ckpt, pfx + ".bias")) m.b = upload_t(tb, (pfx + ".bias").c_str());
  return m;
}

Mxfp8Mat load_mxfp8_concat(Checkpoint& ckpt, const std::vector<std::string>& pfxs, cudaStream_t st) {
  Mxfp8Mat m;
  size_t q_bytes = 0, s_bytes = 0, b_bytes = 0;
  std::vector<const TensorInfo*> tws, tss, tbs;
  bool any_bias = false;
  for (size_t i = 0; i < pfxs.size(); ++i) {
    const TensorInfo* tw = ckpt_find(ckpt, pfxs[i] + ".weight");
    const TensorInfo* ts = ckpt_find(ckpt, pfxs[i] + ".weight_scale_inv");
    const TensorInfo* tb = ckpt_find(ckpt, pfxs[i] + ".bias");
    HIVE_CHECK(tw && ts, "glimmer-vision: missing MXFP8 " + pfxs[i]);
    if (i == 0) m.K = (int)tw->shape[1];
    else HIVE_CHECK((int)tw->shape[1] == m.K, "glimmer-vision: MXFP8 concat K mismatch");
    m.N += (int)tw->shape[0];
    q_bytes += tw->nbytes;
    s_bytes += ts->nbytes;
    b_bytes += (size_t)tw->shape[0] * sizeof(bf16);
    if (tb) any_bias = true;
    tws.push_back(tw);
    tss.push_back(ts);
    tbs.push_back(tb);
  }
  m.q.alloc(q_bytes);
  m.sc.alloc(s_bytes);
  if (any_bias) {
    m.b.alloc(b_bytes);
    CUDA_CHECK(cudaMemset(m.b.p, 0, b_bytes));
  }
  size_t qo = 0, so = 0, bo = 0;
  for (size_t i = 0; i < pfxs.size(); ++i) {
    CUDA_CHECK(cudaMemcpy(m.q.as<uint8_t>() + qo, tws[i]->data, tws[i]->nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(m.sc.as<uint8_t>() + so, tss[i]->data, tss[i]->nbytes, cudaMemcpyHostToDevice));
    if (any_bias && tbs[i]) {
      CUDA_CHECK(cudaMemcpy(m.b.as<uint8_t>() + bo, tbs[i]->data, tbs[i]->nbytes, cudaMemcpyHostToDevice));
    }
    qo += tws[i]->nbytes;
    so += tss[i]->nbytes;
    bo += (size_t)tws[i]->shape[0] * sizeof(bf16);
  }
  if ((m.K % 128) == 0 && (m.N % 16) == 0) {
    m.sc_swz.alloc(k::mxfp8_swz_bytes(m.N, m.K));
    k::swizzle_mxfp8_scales(m.sc.as<uint8_t>(), m.N, m.K, m.sc_swz.as<uint8_t>(), st);
  }
  return m;
}

__device__ __forceinline__ uint8_t vt_f32_ceil_pow2_e8m0(float v) {
  if (!(v > 0.0f)) return 0u;
  const uint32_t bits = __float_as_uint(v);
  int exp = (int)((bits >> 23) & 0xFFu);
  if ((bits & 0x7FFFFFu) != 0u) ++exp;
  if (exp < 0) exp = 0;
  if (exp > 254) exp = 254;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t vt_cvt_f32x2_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
#else
  const __nv_fp8_storage_t lo = __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8_storage_t hi = __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3);
  return (uint16_t)lo | ((uint16_t)hi << 8);
#endif
}

Nvfp4Owned load_nvfp4(Checkpoint& ckpt, const std::string& pfx) {
  Nvfp4Owned m;
  const TensorInfo* tw = ckpt_find(ckpt, pfx + ".weight");
  const TensorInfo* ts = ckpt_find(ckpt, pfx + ".weight_scale");
  const TensorInfo* ts2 = ckpt_find(ckpt, pfx + ".weight_scale_2");
  HIVE_CHECK(tw && ts && ts2, "glimmer-vision: missing NVFP4 " + pfx);
  m.N = (int)tw->shape[0];
  m.K = (int)tw->shape[1] * 2;
  m.packed = upload_t(tw, (pfx + ".weight").c_str());
  m.scales = upload_t(ts, (pfx + ".weight_scale").c_str());
  m.scale2 = read_f32(ts2, (pfx + ".weight_scale_2").c_str());
  if (const TensorInfo* tb = ckpt_find(ckpt, pfx + ".bias")) m.b = upload_t(tb, (pfx + ".bias").c_str());
  return m;
}

// ---- Vision CUDA kernels -----------------------------------------------------------------------------------------------
__global__ void add_bilinear_pos_k(bf16* __restrict__ h, const bf16* __restrict__ pos_tab,
                                   int N, int gh, int gw, int side, bool use_ij, int H) {
  const int p = blockIdx.x;
  if (p >= N) return;
  const int hi = p / gw;
  const int wi = p % gw;
  // use_ij=true -> (gh, gw); use_ij=false -> swap (gw, gh)
  const int eff_h = use_ij ? gh : gw;
  const int eff_w = use_ij ? gw : gh;
  const int y = use_ij ? hi : wi;
  const int x = use_ij ? wi : hi;

  const float hg = ((float)y + 0.5f) * ((float)side / (float)eff_h) - 0.5f;
  const float wg = ((float)x + 0.5f) * ((float)side / (float)eff_w) - 0.5f;
  const int hf = (int)floorf(hg), wf = (int)floorf(wg);
  const int hc = hf + 1, wc = wf + 1;
  const float hfr = hg - (float)hf, wfr = wg - (float)wf;

  const bool hfv = (hf >= 0 && hf < side);
  const bool hcv = (hc >= 0 && hc < side);
  const bool wfv = (wf >= 0 && wf < side);
  const bool wcv = (wc >= 0 && wc < side);
  const int hfc = max(0, min(side - 1, hf));
  const int hcc = max(0, min(side - 1, hc));
  const int wfc = max(0, min(side - 1, wf));
  const int wcc = max(0, min(side - 1, wc));

  const int i00 = hfc * side + wfc;
  const int i01 = hfc * side + wcc;
  const int i10 = hcc * side + wfc;
  const int i11 = hcc * side + wcc;
  const float w00 = (hfv && wfv) ? (1.f - hfr) * (1.f - wfr) : 0.f;
  const float w01 = (hfv && wcv) ? (1.f - hfr) * wfr : 0.f;
  const float w10 = (hcv && wfv) ? hfr * (1.f - wfr) : 0.f;
  const float w11 = (hcv && wcv) ? hfr * wfr : 0.f;

  bf16* hr = h + (size_t)p * H;
  if ((H & 7) == 0) {
    const bf16* p00 = pos_tab + (size_t)i00 * H;
    const bf16* p01 = pos_tab + (size_t)i01 * H;
    const bf16* p10 = pos_tab + (size_t)i10 * H;
    const bf16* p11 = pos_tab + (size_t)i11 * H;
    for (int d = threadIdx.x * 8; d < H; d += blockDim.x * 8) {
      const uint4 hv = *reinterpret_cast<const uint4*>(hr + d);
      const uint4 v00 = __ldg(reinterpret_cast<const uint4*>(p00 + d));
      const uint4 v01 = __ldg(reinterpret_cast<const uint4*>(p01 + d));
      const uint4 v10 = __ldg(reinterpret_cast<const uint4*>(p10 + d));
      const uint4 v11 = __ldg(reinterpret_cast<const uint4*>(p11 + d));
      const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
      const __nv_bfloat162* q00 = reinterpret_cast<const __nv_bfloat162*>(&v00);
      const __nv_bfloat162* q01 = reinterpret_cast<const __nv_bfloat162*>(&v01);
      const __nv_bfloat162* q10 = reinterpret_cast<const __nv_bfloat162*>(&v10);
      const __nv_bfloat162* q11 = reinterpret_cast<const __nv_bfloat162*>(&v11);
      __nv_bfloat162 op[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fh = __bfloat1622float2(hp[j]);
        const float2 f00 = __bfloat1622float2(q00[j]);
        const float2 f01 = __bfloat1622float2(q01[j]);
        const float2 f10 = __bfloat1622float2(q10[j]);
        const float2 f11 = __bfloat1622float2(q11[j]);
        const float pe0 = w00 * f00.x + w01 * f01.x + w10 * f10.x + w11 * f11.x;
        const float pe1 = w00 * f00.y + w01 * f01.y + w10 * f10.y + w11 * f11.y;
        const float2 pe_bf = __bfloat1622float2(__floats2bfloat162_rn(pe0, pe1));
        op[j] = __floats2bfloat162_rn(fh.x + pe_bf.x, fh.y + pe_bf.y);
      }
      *reinterpret_cast<uint4*>(hr + d) = *reinterpret_cast<const uint4*>(op);
    }
  } else {
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
      const float pe = w00 * bf2f(pos_tab[(size_t)i00 * H + d]) +
                       w01 * bf2f(pos_tab[(size_t)i01 * H + d]) +
                       w10 * bf2f(pos_tab[(size_t)i10 * H + d]) +
                       w11 * bf2f(pos_tab[(size_t)i11 * H + d]);
      hr[d] = f2bf(bf2f(hr[d]) + bf2f(f2bf(pe)));
    }
  }
}

__global__ void __launch_bounds__(256)
layernorm_k(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b,
            int K, float eps, bf16* __restrict__ out) {
  extern __shared__ __align__(16) bf16 sH[];
  __shared__ float red[8];
  const bf16* xr = x + (size_t)blockIdx.x * K;
  bf16* yr = out + (size_t)blockIdx.x * K;
  float sum = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + i));
    *reinterpret_cast<uint4*>(sH + i) = xv;
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      sum += f.x + f.y;
    }
  }
  const float mean = cu::block_allreduce<8>(sum, red, 0.f) / (float)K;
  float var = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(sH + i);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      const float d0 = f.x - mean, d1 = f.y - mean;
      var += d0 * d0 + d1 * d1;
    }
  }
  const float rs = rsqrtf(cu::block_allreduce<8>(var, red, 0.f) / (float)K + eps);
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(sH + i);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + i));
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + i));
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    __nv_bfloat162 yp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(xp[j]);
      const float2 fw = __bfloat1622float2(wp[j]);
      const float2 fb = __bfloat1622float2(bp[j]);
      yp[j] = __floats2bfloat162_rn((fx.x - mean) * rs * fw.x + fb.x, (fx.y - mean) * rs * fw.y + fb.y);
    }
    *reinterpret_cast<uint4*>(yr + i) = *reinterpret_cast<const uint4*>(yp);
  }
}

// Fused optional Bias+Residual update (h = bf16(h + bf16(y_res + b_res))) + Shared-Memory Cached LayerNorm
// + SM120 cuBLASLt MXFP8 (VEC32_UE8M0 swizzled) activation quantization (1 global read pass instead of 5, saves 99 launches/image!).
__global__ void __launch_bounds__(256)
layernorm_quant_mxfp8_swz_k(bf16* __restrict__ h, const bf16* __restrict__ y_res, const bf16* __restrict__ b_res,
                            const bf16* __restrict__ w, const bf16* __restrict__ b,
                            int P, int P_pad, int K, float eps,
                            uint8_t* __restrict__ yq, uint8_t* __restrict__ ys_swz) {
  extern __shared__ __align__(16) bf16 sH[];
  __shared__ float red[8];
  const int row = (int)blockIdx.x;
  const int nb = K >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int sub = threadIdx.x & 3;
  const int grp = threadIdx.x >> 2;  // 0..63

  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;

  if (row >= P) {
    for (int kb = grp; kb < nb; kb += 64) {
      if (row < P_pad) {
        *reinterpret_cast<uint2*>(yq + (size_t)row * K + (size_t)kb * 32 + sub * 8) = make_uint2(0u, 0u);
      }
      if (sub == 0) {
        const size_t soff = (((tr * (size_t)n_ktiles + (size_t)(kb >> 2)) * 32u + rsub) * 4u + rgrp) * 4u + (size_t)(kb & 3);
        ys_swz[soff] = 127u;
      }
    }
    return;
  }

  bf16* hr = h + (size_t)row * K;
  const bf16* yr = y_res ? (y_res + (size_t)row * K) : nullptr;
  float sum = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    uint4 hv = *reinterpret_cast<const uint4*>(hr + i);
    if (yr) {
      const uint4 yv = __ldg(reinterpret_cast<const uint4*>(yr + i));
      const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
      const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
      __nv_bfloat162 op[4];
      if (b_res) {
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b_res + i));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fh = __bfloat1622float2(hp[j]);
          const float2 fy = __bfloat1622float2(yp[j]);
          const float2 fb = __bfloat1622float2(bp[j]);
          op[j] = __floats2bfloat162_rn(fh.x + bf2f(f2bf(fy.x + fb.x)), fh.y + bf2f(f2bf(fy.y + fb.y)));
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fh = __bfloat1622float2(hp[j]);
          const float2 fy = __bfloat1622float2(yp[j]);
          op[j] = __floats2bfloat162_rn(fh.x + fy.x, fh.y + fy.y);
        }
      }
      hv = *reinterpret_cast<const uint4*>(op);
      *reinterpret_cast<uint4*>(hr + i) = hv;
    }
    *reinterpret_cast<uint4*>(sH + i) = hv;
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&hv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      sum += f.x + f.y;
    }
  }
  const float mean = cu::block_allreduce<8>(sum, red, 0.f) / (float)K;
  float var = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(sH + i);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      const float d0 = f.x - mean, d1 = f.y - mean;
      var += d0 * d0 + d1 * d1;
    }
  }
  const float rs = rsqrtf(cu::block_allreduce<8>(var, red, 0.f) / (float)K + eps);

  for (int kb = grp; kb < nb; kb += 64) {
    const int off = kb * 32 + sub * 8;
    const uint4 xv = *reinterpret_cast<const uint4*>(sH + off);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + off));
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + off));
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float2 f[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(xp[j]);
      const float2 fw = __bfloat1622float2(wp[j]);
      const float2 fb = __bfloat1622float2(bp[j]);
      f[j] = __bfloat1622float2(__floats2bfloat162_rn((fx.x - mean) * rs * fw.x + fb.x,
                                                      (fx.y - mean) * rs * fw.y + fb.y));
    }
    float amax = fmaxf(fmaxf(fabsf(f[0].x), fabsf(f[0].y)), fmaxf(fabsf(f[1].x), fabsf(f[1].y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[2].x), fabsf(f[2].y)), fmaxf(fabsf(f[3].x), fabsf(f[3].y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t e8 = vt_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);
    uint2 out_q;
    out_q.x = (uint32_t)vt_cvt_f32x2_e4m3x2(f[0].x * inv, f[0].y * inv) |
              ((uint32_t)vt_cvt_f32x2_e4m3x2(f[1].x * inv, f[1].y * inv) << 16);
    out_q.y = (uint32_t)vt_cvt_f32x2_e4m3x2(f[2].x * inv, f[2].y * inv) |
              ((uint32_t)vt_cvt_f32x2_e4m3x2(f[3].x * inv, f[3].y * inv) << 16);
    *reinterpret_cast<uint2*>(yq + (size_t)row * K + off) = out_q;
    if (sub == 0) {
      const size_t soff = (((tr * (size_t)n_ktiles + (size_t)(kb >> 2)) * 32u + rsub) * 4u + rgrp) * 4u + (size_t)(kb & 3);
      ys_swz[soff] = e8;
    }
  }
}

__global__ void permute_rows_k(const bf16* __restrict__ src, const int32_t* __restrict__ idx,
                               bf16* __restrict__ dst, int N, int H) {
  const int p = blockIdx.x;
  if (p >= N) return;
  const bf16* s = src + (size_t)idx[p] * H;
  bf16* d = dst + (size_t)p * H;
  for (int i = threadIdx.x * 8; i < H; i += blockDim.x * 8) {
    *reinterpret_cast<uint4*>(d + i) = *reinterpret_cast<const uint4*>(s + i);
  }
}

// Fused inverse-window row permute + Shared-Memory Cached LayerNorm (1 global read + 1 write instead of 4!).
__global__ void __launch_bounds__(256)
permute_layernorm_k(const bf16* __restrict__ src, const int32_t* __restrict__ idx,
                    const bf16* __restrict__ w, const bf16* __restrict__ b,
                    int N, int K, float eps, bf16* __restrict__ out) {
  extern __shared__ __align__(16) bf16 sH[];
  __shared__ float red[8];
  const int p = blockIdx.x;
  if (p >= N) return;
  const bf16* xr = src + (size_t)idx[p] * K;
  bf16* yr = out + (size_t)p * K;
  float sum = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + i));
    *reinterpret_cast<uint4*>(sH + i) = xv;
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      sum += f.x + f.y;
    }
  }
  const float mean = cu::block_allreduce<8>(sum, red, 0.f) / (float)K;
  float var = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(sH + i);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(xp[j]);
      const float d0 = f.x - mean, d1 = f.y - mean;
      var += d0 * d0 + d1 * d1;
    }
  }
  const float rs = rsqrtf(cu::block_allreduce<8>(var, red, 0.f) / (float)K + eps);
  for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(sH + i);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + i));
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + i));
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    __nv_bfloat162 yp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(xp[j]);
      const float2 fw = __bfloat1622float2(wp[j]);
      const float2 fb = __bfloat1622float2(bp[j]);
      yp[j] = __floats2bfloat162_rn((fx.x - mean) * rs * fw.x + fb.x, (fx.y - mean) * rs * fw.y + fb.y);
    }
    *reinterpret_cast<uint4*>(yr + i) = *reinterpret_cast<const uint4*>(yp);
  }
}

__global__ void add_bias_vec8_k(bf16* __restrict__ y, const bf16* __restrict__ b, int N, int C) {
  const int c8 = C >> 3;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)N * c8) return;
  const int c = (int)(idx % c8) << 3;
  const uint4 yv = *reinterpret_cast<const uint4*>(y + idx * 8);
  const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + c));
  const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fy = __bfloat1622float2(yp[j]);
    const float2 fb = __bfloat1622float2(bp[j]);
    op[j] = __floats2bfloat162_rn(fy.x + fb.x, fy.y + fb.y);
  }
  *reinterpret_cast<uint4*>(y + idx * 8) = *reinterpret_cast<const uint4*>(op);
}

__global__ void add_bias_residual_vec8_k(bf16* __restrict__ h, const bf16* __restrict__ y, const bf16* __restrict__ b, int N, int C) {
  const int c8 = C >> 3;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)N * c8) return;
  const int c = (int)(idx % c8) << 3;
  const uint4 hv = *reinterpret_cast<const uint4*>(h + idx * 8);
  const uint4 yv = *reinterpret_cast<const uint4*>(y + idx * 8);
  const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
  const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
  __nv_bfloat162 op[4];
  if (b) {
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + c));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp[j]);
      const float2 fy = __bfloat1622float2(yp[j]);
      const float2 fb = __bfloat1622float2(bp[j]);
      op[j] = __floats2bfloat162_rn(fh.x + bf2f(f2bf(fy.x + fb.x)), fh.y + bf2f(f2bf(fy.y + fb.y)));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fh = __bfloat1622float2(hp[j]);
      const float2 fy = __bfloat1622float2(yp[j]);
      op[j] = __floats2bfloat162_rn(fh.x + fy.x, fh.y + fy.y);
    }
  }
  *reinterpret_cast<uint4*>(h + idx * 8) = *reinterpret_cast<const uint4*>(op);
}

__global__ void gelu_exact_vec8_k(bf16* __restrict__ x, size_t n8) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n8) return;
  const uint4 xv = *reinterpret_cast<const uint4*>(x + idx * 8);
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  __nv_bfloat162 op[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 f = __bfloat1622float2(xp[j]);
    op[j] = __floats2bfloat162_rn(
        0.5f * f.x * (1.f + erff(f.x * 0.70710678118654752440f)),
        0.5f * f.y * (1.f + erff(f.y * 0.70710678118654752440f)));
  }
  *reinterpret_cast<uint4*>(x + idx * 8) = *reinterpret_cast<const uint4*>(op);
}

__global__ void add_bias_gelu_vec8_k(bf16* __restrict__ y, const bf16* __restrict__ b, int N, int C) {
  const int c8 = C >> 3;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)N * c8) return;
  const int c = (int)(idx % c8) << 3;
  const uint4 yv = *reinterpret_cast<const uint4*>(y + idx * 8);
  const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
  __nv_bfloat162 op[4];
  if (b) {
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + c));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fy = __bfloat1622float2(yp[j]);
      const float2 fb = __bfloat1622float2(bp[j]);
      const float v0 = bf2f(f2bf(fy.x + fb.x));
      const float v1 = bf2f(f2bf(fy.y + fb.y));
      op[j] = __floats2bfloat162_rn(
          0.5f * v0 * (1.f + erff(v0 * 0.70710678118654752440f)),
          0.5f * v1 * (1.f + erff(v1 * 0.70710678118654752440f)));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(yp[j]);
      op[j] = __floats2bfloat162_rn(
          0.5f * f.x * (1.f + erff(f.x * 0.70710678118654752440f)),
          0.5f * f.y * (1.f + erff(f.y * 0.70710678118654752440f)));
    }
  }
  *reinterpret_cast<uint4*>(y + idx * 8) = *reinterpret_cast<const uint4*>(op);
}

// Fused Bias + Exact GELU + MXFP8 (VEC32_UE8M0 swizzled) activation quantization (eliminates 2.4 GB HBM traffic on 896x896!).
__global__ void __launch_bounds__(256)
add_bias_gelu_quant_mxfp8_swz_k(const bf16* __restrict__ y, const bf16* __restrict__ b,
                                int P, int P_pad, int C,
                                uint8_t* __restrict__ yq, uint8_t* __restrict__ ys_swz) {
  const int nb = C >> 5;
  const int n_ktiles = (nb + 3) >> 2;
  const int rows_s = ((P_pad + 127) >> 7) << 7;
  const int64_t gtid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t blk_id = gtid >> 2;
  const int sub = (int)(gtid & 3);
  const int64_t total_blks = (int64_t)rows_s * nb;
  if (blk_id >= total_blks) return;
  const int row = (int)(blk_id / nb);
  const int kb = (int)(blk_id - (int64_t)row * nb);

  const size_t tr = (size_t)(row >> 7);
  const size_t rin = (size_t)(row & 127);
  const size_t rsub = rin & 31u;
  const size_t rgrp = rin >> 5;
  const size_t tk = (size_t)(kb >> 2);
  const size_t kin = (size_t)(kb & 3);
  const size_t soff = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;
  const int col = kb * 32 + sub * 8;

  if (row >= P) {
    if (row < P_pad) {
      *reinterpret_cast<uint2*>(yq + (size_t)row * C + col) = make_uint2(0u, 0u);
    }
    if (sub == 0) ys_swz[soff] = 127u;
    return;
  }

  const uint4 yv = __ldg(reinterpret_cast<const uint4*>(y + (size_t)row * C + col));
  const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&yv);
  float2 f[4];
  if (b) {
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + col));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fy = __bfloat1622float2(yp[j]);
      const float2 fb = __bfloat1622float2(bp[j]);
      const float v0 = bf2f(f2bf(fy.x + fb.x));
      const float v1 = bf2f(f2bf(fy.y + fb.y));
      f[j] = __bfloat1622float2(__floats2bfloat162_rn(
          0.5f * v0 * (1.f + erff(v0 * 0.70710678118654752440f)),
          0.5f * v1 * (1.f + erff(v1 * 0.70710678118654752440f))));
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fy = __bfloat1622float2(yp[j]);
      f[j] = __bfloat1622float2(__floats2bfloat162_rn(
          0.5f * fy.x * (1.f + erff(fy.x * 0.70710678118654752440f)),
          0.5f * fy.y * (1.f + erff(fy.y * 0.70710678118654752440f))));
    }
  }

  float amax = fmaxf(fmaxf(fabsf(f[0].x), fabsf(f[0].y)), fmaxf(fabsf(f[1].x), fabsf(f[1].y)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[2].x), fabsf(f[2].y)), fmaxf(fabsf(f[3].x), fabsf(f[3].y))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  const uint8_t e8 = vt_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  const float inv = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);
  uint2 out_q;
  out_q.x = (uint32_t)vt_cvt_f32x2_e4m3x2(f[0].x * inv, f[0].y * inv) |
            ((uint32_t)vt_cvt_f32x2_e4m3x2(f[1].x * inv, f[1].y * inv) << 16);
  out_q.y = (uint32_t)vt_cvt_f32x2_e4m3x2(f[2].x * inv, f[2].y * inv) |
            ((uint32_t)vt_cvt_f32x2_e4m3x2(f[3].x * inv, f[3].y * inv) << 16);
  *reinterpret_cast<uint2*>(yq + (size_t)row * C + col) = out_q;
  if (sub == 0) ys_swz[soff] = e8;
}

// Shared-RoPE 1-CTA-per-patch fused QKV bias add + 2D NeoX half-rotate RoPE + split for hd == 96 (half == 48).
// Computes 48 __sincosf once per patch instead of once per head (16x fewer trig ops) with 0% warp idle (192 threads = 6 full warps).
__global__ void __launch_bounds__(192)
vision_qkv_bias_rope2d_split_hd96_k(const bf16* __restrict__ qkv, const bf16* __restrict__ qkv_bias,
                                    bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                                    const int32_t* __restrict__ pos_wh, int N, int heads,
                                    const float* __restrict__ inv_freq) {
  constexpr int HD = 96;
  constexpr int HALF = 48;
  constexpr int QUARTER = 24;
  __shared__ float2 s_cs[HALF];
  const int p = blockIdx.x;
  if (p >= N) return;
  const int tid = threadIdx.x;
  if (tid < HALF) {
    const float coord = (tid < QUARTER) ? (float)__ldg(pos_wh + 2 * p) : (float)__ldg(pos_wh + 2 * p + 1);
    const int fi = (tid < QUARTER) ? tid : (tid - QUARTER);
    float sn, cs;
    __sincosf(coord * __ldg(inv_freq + fi), &sn, &cs);
    s_cs[tid] = make_float2(sn, cs);
  }
  __syncthreads();

  const int h_sub = tid / HALF;  // 0..3
  const int d = tid - h_sub * HALF;  // 0..47
  const float2 sc = s_cs[d];
  const float sn = sc.x, cs = sc.y;
  const int Hv = heads * HD;
  const bf16* row_in = qkv + (size_t)p * (3 * Hv);
  const size_t p_out = (size_t)p * Hv;

  for (int h = h_sub; h < heads; h += 4) {
    const size_t h_off = (size_t)h * HD;
    const float qb0 = qkv_bias ? bf2f(__ldg(qkv_bias + h_off + d)) : 0.f;
    const float qb1 = qkv_bias ? bf2f(__ldg(qkv_bias + h_off + d + HALF)) : 0.f;
    const float kb0 = qkv_bias ? bf2f(__ldg(qkv_bias + Hv + h_off + d)) : 0.f;
    const float kb1 = qkv_bias ? bf2f(__ldg(qkv_bias + Hv + h_off + d + HALF)) : 0.f;
    const float vb0 = qkv_bias ? bf2f(__ldg(qkv_bias + 2 * Hv + h_off + d)) : 0.f;
    const float vb1 = qkv_bias ? bf2f(__ldg(qkv_bias + 2 * Hv + h_off + d + HALF)) : 0.f;

    const float q0 = bf2f(f2bf(bf2f(__ldg(row_in + h_off + d)) + qb0));
    const float q1 = bf2f(f2bf(bf2f(__ldg(row_in + h_off + d + HALF)) + qb1));
    const float k0 = bf2f(f2bf(bf2f(__ldg(row_in + Hv + h_off + d)) + kb0));
    const float k1 = bf2f(f2bf(bf2f(__ldg(row_in + Hv + h_off + d + HALF)) + kb1));

    const size_t out_base = p_out + h_off;
    q_out[out_base + d] = f2bf(q0 * cs - q1 * sn);
    q_out[out_base + d + HALF] = f2bf(q1 * cs + q0 * sn);
    k_out[out_base + d] = f2bf(k0 * cs - k1 * sn);
    k_out[out_base + d + HALF] = f2bf(k1 * cs + k0 * sn);
    v_out[out_base + d] = f2bf(bf2f(__ldg(row_in + 2 * Hv + h_off + d)) + vb0);
    v_out[out_base + d + HALF] = f2bf(bf2f(__ldg(row_in + 2 * Hv + h_off + d + HALF)) + vb1);
  }
}

// Fused QKV bias add + 2D NeoX half-rotate RoPE + split from merged [P, 3 * Hv] into contiguous q, k, v [P, Hv].
__global__ void __launch_bounds__(64)
vision_qkv_bias_rope2d_split_k(const bf16* __restrict__ qkv, const bf16* __restrict__ qkv_bias,
                               bf16* __restrict__ q_out, bf16* __restrict__ k_out, bf16* __restrict__ v_out,
                               const int32_t* __restrict__ pos_wh, int N, int heads, int hd,
                               const float* __restrict__ inv_freq) {
  const int p = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;  // 0..47 (hd/2 = 48)
  const int half = hd >> 1;
  if (p >= N || h >= heads || d >= half) return;

  const int Hv = heads * hd;
  const bf16* row_in = qkv + (size_t)p * (3 * Hv);
  const size_t h_off = (size_t)h * hd;

  const int quarter = half >> 1;  // 24
  const float coord = (d < quarter) ? (float)pos_wh[2 * p] : (float)pos_wh[2 * p + 1];
  const int fi = (d < quarter) ? d : (d - quarter);
  float sn, cs;
  __sincosf(coord * inv_freq[fi], &sn, &cs);

  const float qb0 = qkv_bias ? bf2f(qkv_bias[h_off + d]) : 0.f;
  const float qb1 = qkv_bias ? bf2f(qkv_bias[h_off + d + half]) : 0.f;
  const float kb0 = qkv_bias ? bf2f(qkv_bias[Hv + h_off + d]) : 0.f;
  const float kb1 = qkv_bias ? bf2f(qkv_bias[Hv + h_off + d + half]) : 0.f;
  const float vb0 = qkv_bias ? bf2f(qkv_bias[2 * Hv + h_off + d]) : 0.f;
  const float vb1 = qkv_bias ? bf2f(qkv_bias[2 * Hv + h_off + d + half]) : 0.f;

  // Match exact BF16 bias-add rounding before RoPE
  const float q0 = bf2f(f2bf(bf2f(row_in[h_off + d]) + qb0));
  const float q1 = bf2f(f2bf(bf2f(row_in[h_off + d + half]) + qb1));
  const float k0 = bf2f(f2bf(bf2f(row_in[Hv + h_off + d]) + kb0));
  const float k1 = bf2f(f2bf(bf2f(row_in[Hv + h_off + d + half]) + kb1));

  const size_t out_base = (size_t)p * Hv + h_off;
  q_out[out_base + d] = f2bf(q0 * cs - q1 * sn);
  q_out[out_base + d + half] = f2bf(q1 * cs + q0 * sn);
  k_out[out_base + d] = f2bf(k0 * cs - k1 * sn);
  k_out[out_base + d + half] = f2bf(k1 * cs + k0 * sn);
  v_out[out_base + d] = f2bf(bf2f(row_in[2 * Hv + h_off + d]) + vb0);
  v_out[out_base + d + half] = f2bf(bf2f(row_in[2 * Hv + h_off + d + half]) + vb1);
}

// 2x2 pixel shuffle matching MuseGlimmerVisionModel.pixel_shuffle:
//   merged = chunk[block_perm].view(out_toks, 4, dim).permute(0, 2, 1).reshape(out_toks, dim * 4)
__global__ void pixel_shuffle_2x2_k(const bf16* __restrict__ src, bf16* __restrict__ dst,
                                    int gh, int gw, int dim) {
  const int oh = gh / 2, ow = gw / 2;
  const int tok = blockIdx.x;
  if (tok >= oh * ow) return;
  const int oy = tok / ow, ox = tok % ow;
  const int r0 = (2 * oy) * gw + (2 * ox);
  const int r1 = r0 + 1;
  const int r2 = (2 * oy + 1) * gw + (2 * ox);
  const int r3 = r2 + 1;
  bf16* out = dst + (size_t)tok * (dim * 4);
  if ((dim & 7) == 0) {
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(src + (size_t)r0 * dim);
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(src + (size_t)r1 * dim);
    const uint16_t* s2 = reinterpret_cast<const uint16_t*>(src + (size_t)r2 * dim);
    const uint16_t* s3 = reinterpret_cast<const uint16_t*>(src + (size_t)r3 * dim);
    auto pk2 = [](uint16_t lo, uint16_t hi) -> uint32_t { return (uint32_t)lo | ((uint32_t)hi << 16); };
    for (int d = threadIdx.x * 8; d < dim; d += blockDim.x * 8) {
      const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(s0 + d));
      const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(s1 + d));
      const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(s2 + d));
      const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(s3 + d));
      const uint16_t* a = reinterpret_cast<const uint16_t*>(&v0);
      const uint16_t* b = reinterpret_cast<const uint16_t*>(&v1);
      const uint16_t* c = reinterpret_cast<const uint16_t*>(&v2);
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&v3);
      uint4* od = reinterpret_cast<uint4*>(out + d * 4);
      od[0] = make_uint4(pk2(a[0], b[0]), pk2(c[0], e[0]), pk2(a[1], b[1]), pk2(c[1], e[1]));
      od[1] = make_uint4(pk2(a[2], b[2]), pk2(c[2], e[2]), pk2(a[3], b[3]), pk2(c[3], e[3]));
      od[2] = make_uint4(pk2(a[4], b[4]), pk2(c[4], e[4]), pk2(a[5], b[5]), pk2(c[5], e[5]));
      od[3] = make_uint4(pk2(a[6], b[6]), pk2(c[6], e[6]), pk2(a[7], b[7]), pk2(c[7], e[7]));
    }
  } else {
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
      out[d * 4 + 0] = src[(size_t)r0 * dim + d];
      out[d * 4 + 1] = src[(size_t)r1 * dim + d];
      out[d * 4 + 2] = src[(size_t)r2 * dim + d];
      out[d * 4 + 3] = src[(size_t)r3 * dim + d];
    }
  }
}

// ---- SM120 BF16 Tensor Core Vision FlashAttention (HD=96, M=64, KT=32, 4 warps) ----------------------------------------
struct VisTile {
  int start;
  int len;
  int r0;
};

__device__ __forceinline__ uint32_t vt_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void vt_cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(vt_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void vt_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void vt_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}
__device__ __forceinline__ void vt_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(vt_smem_u32(p)));
}
__device__ __forceinline__ void vt_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(vt_smem_u32(p)));
}
__device__ __forceinline__ void vt_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(vt_smem_u32(p)));
}
__device__ __forceinline__ void vt_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t vt_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float vt_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__global__ void __launch_bounds__(128, 3)
vision_flash_attn_96_k(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
                       const VisTile* __restrict__ tiles, int n_tiles, int heads, float scale_log2e,
                       bf16* __restrict__ out,
                       uint8_t* __restrict__ yq_out = nullptr, uint8_t* __restrict__ ys_swz_out = nullptr) {
  constexpr int HD = 96;
  constexpr int M = 64;
  constexpr int KT = 32;
  constexpr int NT = 128;
  constexpr int NQ = KT / 8;    // 4
  constexpr int NO = HD / 8;    // 12 (6 pairs of ldmatrix.x4.trans)
  constexpr int QS = HD + 8;    // 104
  constexpr int KS = HD + 8;
  constexpr int kVec = HD / 8;  // 12

  __shared__ __align__(128) bf16 sQ[M * QS];
  __shared__ __align__(128) bf16 sK[KT * KS];
  __shared__ __align__(128) bf16 sV[KT * KS];

  if ((int)blockIdx.x >= n_tiles) return;
  const VisTile vt = tiles[blockIdx.x];
  const int h = blockIdx.y;
  const int seg_start = vt.start;
  const int N = vt.len;
  const int r0 = vt.r0;

  const size_t stride = (size_t)heads * HD;
  const bf16* Q_base = q + (size_t)seg_start * stride + (size_t)h * HD;
  const bf16* K_base = k + (size_t)seg_start * stride + (size_t)h * HD;
  const bf16* V_base = v + (size_t)seg_start * stride + (size_t)h * HD;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = warp * 16 + gq;
  const int rowB = rowA + 8;

  for (int x = tid; x < M * kVec; x += NT) {
    const int rr = x / kVec;
    const int cv = x % kVec;
    const int row = r0 + rr;
    bf16* dst = sQ + rr * QS + cv * 8;
    if (row < N) {
      vt_cp_async16(dst, Q_base + (size_t)row * stride + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  vt_cp_async_commit();

  const int n_kt = (N + KT - 1) / KT;
  auto load_kv = [&](int t, bool is_v) {
    const int j0 = t * KT;
    const bf16* src_base = is_v ? V_base : K_base;
    bf16* dst_base = is_v ? sV : sK;
    for (int x = tid; x < KT * kVec; x += NT) {
      const int kk = x / kVec;
      const int cv = x % kVec;
      const int j = j0 + kk;
      bf16* dst = dst_base + kk * KS + cv * 8;
      if (j < N) {
        vt_cp_async16(dst, src_base + (size_t)j * stride + cv * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    vt_cp_async_commit();
  };

  if (n_kt > 0) load_kv(0, false);

  float mA = -INFINITY, mB = -INFINITY;
  float lA = 0.f, lB = 0.f;
  float acc[NO][4];
#pragma unroll
  for (int no = 0; no < NO; ++no) acc[no][0] = acc[no][1] = acc[no][2] = acc[no][3] = 0.f;

  const int q_ld_row = warp * 16 + (lane & 15);
  const int q_ld_col = (lane >> 4) * 8;
  const int k_ld_row = lane & 7;
  const int k_ld_col = ((lane >> 3) & 1) * 8;
  const int v_ld_row = lane & 15;
  const int v_ld_col = (lane >> 4) * 8;

  for (int t = 0; t < n_kt; ++t) {
    const int j0 = t * KT;
    vt_cp_async_wait<0>();
    __syncthreads();
    load_kv(t, true);

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < HD; d0 += 16) {
      uint32_t qa[4];
      vt_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        vt_ldmatrix_x2(kb, sK + (nt * 8 + k_ld_row) * KS + d0 + k_ld_col);
        vt_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
      }
    }

    const bool full_vis = (j0 + KT <= N);
    float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) {
      if (full_vis) {
        s[nt][0] *= scale_log2e; s[nt][1] *= scale_log2e;
        s[nt][2] *= scale_log2e; s[nt][3] *= scale_log2e;
        xA = fmaxf(xA, fmaxf(s[nt][0], s[nt][1]));
        xB = fmaxf(xB, fmaxf(s[nt][2], s[nt][3]));
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = j0 + nt * 8 + 2 * c + (e & 1);
          const float val = (j < N) ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = val;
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
      scA = (mA == -INFINITY) ? 0.f : vt_exp2f(mA - xA);
      mA = xA;
    }
    if (xB > mB) {
      scB = (mB == -INFINITY) ? 0.f : vt_exp2f(mB - xB);
      mB = xB;
    }

    if (t > 0) {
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
      const float p0 = (s[nt][0] == -INFINITY) ? 0.f : vt_exp2f(s[nt][0] - mA);
      const float p1 = (s[nt][1] == -INFINITY) ? 0.f : vt_exp2f(s[nt][1] - mA);
      const float p2 = (s[nt][2] == -INFINITY) ? 0.f : vt_exp2f(s[nt][2] - mB);
      const float p3 = (s[nt][3] == -INFINITY) ? 0.f : vt_exp2f(s[nt][3] - mB);
      sumA += p0 + p1;
      sumB += p2 + p3;
      const int k_half = nt >> 1;
      const int sub = nt & 1;
      if (sub == 0) {
        pA[k_half][0] = vt_pack_bf16x2(p0, p1);
        pA[k_half][1] = vt_pack_bf16x2(p2, p3);
      } else {
        pA[k_half][2] = vt_pack_bf16x2(p0, p1);
        pA[k_half][3] = vt_pack_bf16x2(p2, p3);
      }
    }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA += sumA;
    lB += sumB;

    vt_cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < n_kt) load_kv(t + 1, false);

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int k_base = kh * 16;
#pragma unroll
      for (int np = 0; np < NO; np += 2) {
        uint32_t vb[4];
        vt_ldmatrix_x4_trans(vb, sV + (k_base + v_ld_row) * KS + np * 8 + v_ld_col);
        vt_mma_bf16(acc[np], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[0], vb[1]);
        vt_mma_bf16(acc[np + 1], pA[kh][0], pA[kh][1], pA[kh][2], pA[kh][3], vb[2], vb[3]);
      }
    }
  }

  const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
  const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
  if (yq_out && ys_swz_out) {
    // Register-fused 3-block (HD=96 = 3*32) MXFP8 VEC32_UE8M0 swizzled epilogue: lanes c=0..3 already hold
    // all 32 elements of block kb = h*3 + bg, eliminating 50 act_quant_mxfp8_swz_k launches + 50 o_buf HBM roundtrips!
    const int nb = (heads * HD) >> 5;
    const int n_ktiles = (nb + 3) >> 2;
    if (r0 + rowA < N) {
      const int grow = seg_start + r0 + rowA;
      const size_t tr = (size_t)(grow >> 7);
      const size_t rin = (size_t)(grow & 127);
      uint8_t* yq_row = yq_out + (size_t)grow * stride;
#pragma unroll
      for (int bg = 0; bg < 3; ++bg) {
        const int kb = h * 3 + bg;
        float2 fv[4];
        float amax = 0.f;
#pragma unroll
        for (int s_no = 0; s_no < 4; ++s_no) {
          const int no = bg * 4 + s_no;
          fv[s_no] = __bfloat1622float2(__floats2bfloat162_rn(acc[no][0] * invA, acc[no][1] * invA));
          amax = fmaxf(amax, fmaxf(fabsf(fv[s_no].x), fabsf(fv[s_no].y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t e8 = vt_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float inv_s = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);
#pragma unroll
        for (int s_no = 0; s_no < 4; ++s_no) {
          *reinterpret_cast<uint16_t*>(yq_row + (size_t)kb * 32 + s_no * 8 + 2 * c) =
              vt_cvt_f32x2_e4m3x2(fv[s_no].x * inv_s, fv[s_no].y * inv_s);
        }
        if (c == 0) {
          const size_t soff =
              (((tr * (size_t)n_ktiles + (size_t)(kb >> 2)) * 32u + (rin & 31u)) * 4u + (rin >> 5)) * 4u + (size_t)(kb & 3);
          ys_swz_out[soff] = e8;
        }
      }
    }
    if (r0 + rowB < N) {
      const int grow = seg_start + r0 + rowB;
      const size_t tr = (size_t)(grow >> 7);
      const size_t rin = (size_t)(grow & 127);
      uint8_t* yq_row = yq_out + (size_t)grow * stride;
#pragma unroll
      for (int bg = 0; bg < 3; ++bg) {
        const int kb = h * 3 + bg;
        float2 fv[4];
        float amax = 0.f;
#pragma unroll
        for (int s_no = 0; s_no < 4; ++s_no) {
          const int no = bg * 4 + s_no;
          fv[s_no] = __bfloat1622float2(__floats2bfloat162_rn(acc[no][2] * invB, acc[no][3] * invB));
          amax = fmaxf(amax, fmaxf(fabsf(fv[s_no].x), fabsf(fv[s_no].y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t e8 = vt_f32_ceil_pow2_e8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float inv_s = (e8 == 0u) ? 0.0f : __int_as_float((254 - (int)e8) << 23);
#pragma unroll
        for (int s_no = 0; s_no < 4; ++s_no) {
          *reinterpret_cast<uint16_t*>(yq_row + (size_t)kb * 32 + s_no * 8 + 2 * c) =
              vt_cvt_f32x2_e4m3x2(fv[s_no].x * inv_s, fv[s_no].y * inv_s);
        }
        if (c == 0) {
          const size_t soff =
              (((tr * (size_t)n_ktiles + (size_t)(kb >> 2)) * 32u + (rin & 31u)) * 4u + (rin >> 5)) * 4u + (size_t)(kb & 3);
          ys_swz_out[soff] = e8;
        }
      }
    }
    return;
  }
  bf16* O_base = out + (size_t)seg_start * stride + (size_t)h * HD;
  if (r0 + rowA < N) {
    bf16* oa = O_base + (size_t)(r0 + rowA) * stride;
#pragma unroll
    for (int no = 0; no < NO; ++no) {
      *reinterpret_cast<__nv_bfloat162*>(oa + no * 8 + 2 * c) =
          __floats2bfloat162_rn(acc[no][0] * invA, acc[no][1] * invA);
    }
  }
  if (r0 + rowB < N) {
    bf16* ob = O_base + (size_t)(r0 + rowB) * stride;
#pragma unroll
    for (int no = 0; no < NO; ++no) {
      *reinterpret_cast<__nv_bfloat162*>(ob + no * 8 + 2 * c) =
          __floats2bfloat162_rn(acc[no][2] * invB, acc[no][3] * invB);
    }
  }
}

}  // namespace

struct GlimmerVision::Impl {
  GlimmerConfig c;
  Blas& blas;
  cudaStream_t st;
  size_t w_bytes = 0;

  DevBuf patch_w, pos_tab, ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
  DevBuf adapter_fc1, adapter_fc2, proj_w;
  DevBuf inv_freq_d;
  std::vector<VisLayer> L;
  bool use_mxfp8_tc = true;
  std::function<bool()>* reclaim = nullptr;

  // Scratch (allocated lazily and reused across images)
  int max_p = 0;
  int cached_gh = 0, cached_gw = 0, cached_n_win_tiles = 0, cached_n_full_tiles = 0;
  DevBuf w_deq;      // max(1536*8960) bf16 = 26.25 MiB (fallback when fc1 MXFP8 cache is off)
  DevBuf act_q_buf;  // [cap, max(Hv, Iv)] fp8
  DevBuf act_s_buf;  // swizzled UE8M0 scales for [cap, max(Hv, Iv)]
  DevBuf h_a, h_b, hn, q_buf, k_buf, v_buf, o_buf, mlp_buf, shuf_buf, ad1_buf, ad2_buf, out_buf;
  DevBuf win_idx_d, inv_idx_d, pos_wh_d, full_tiles_d, win_tiles_d;

  Impl(const GlimmerConfig& cfg, Checkpoint& ckpt, Blas& b, cudaStream_t s, std::function<bool()>* rec)
      : c(cfg), blas(b), st(s), reclaim(rec) {
    const char* mv = getenv("HIVE_GLIMMER_VISION_MXFP8");
    use_mxfp8_tc = !(mv && *mv && std::atoi(mv) == 0);
    patch_w = upload_t(ckpt_find(ckpt, "model.vision_tower.patch_embedder.patch_embedding.weight"), "patch_embedding");
    pos_tab = upload_t(ckpt_find(ckpt, "model.vision_tower.patch_embedder.position_embedding_table.weight"), "position_embedding_table");
    ln_pre_w = upload_t(ckpt_find(ckpt, "model.vision_tower.ln_pre.weight"), "ln_pre.weight");
    ln_pre_b = upload_t(ckpt_find(ckpt, "model.vision_tower.ln_pre.bias"), "ln_pre.bias");
    ln_post_w = upload_t(ckpt_find(ckpt, "model.vision_tower.ln_post.weight"), "ln_post.weight");
    ln_post_b = upload_t(ckpt_find(ckpt, "model.vision_tower.ln_post.bias"), "ln_post.bias");
    adapter_fc1 = upload_t(ckpt_find(ckpt, "model.vision_adapter.fc1.weight"), "vision_adapter.fc1");
    adapter_fc2 = upload_t(ckpt_find(ckpt, "model.vision_adapter.fc2.weight"), "vision_adapter.fc2");
    proj_w = upload_t(ckpt_find(ckpt, "model.vision_projection.weight"), "vision_projection");

    {
      const int quarter = c.v_head_dim / 4;
      const int half = c.v_head_dim / 2;
      std::vector<float> inv(quarter);
      for (int fi = 0; fi < quarter; ++fi) inv[fi] = 1.f / std::pow(c.v_rope_theta, (float)(2 * fi) / (float)half);
      inv_freq_d.alloc(inv.size() * sizeof(float));
      CUDA_CHECK(cudaMemcpy(inv_freq_d.p, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    w_bytes = patch_w.n + pos_tab.n + ln_pre_w.n + ln_pre_b.n + ln_post_w.n + ln_post_b.n +
              adapter_fc1.n + adapter_fc2.n + proj_w.n;

    const char* fc1_cv = getenv("HIVE_GLIMMER_VISION_FC1_CACHE");
    size_t free_b = 0, total_b = 0;
    const bool ok_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    const bool cache_fc1 = use_mxfp8_tc &&
                           ((fc1_cv && *fc1_cv) ? (std::atoi(fc1_cv) != 0) : (ok_mem && free_b >= (16ull << 30)));
    bool any_uncached_fc1 = false;

    L.resize(c.v_layers);
    for (int i = 0; i < c.v_layers; ++i) {
      const std::string p = "model.vision_tower.layers." + std::to_string(i);
      VisLayer& ly = L[i];
      ly.norm1_w = upload_t(ckpt_find(ckpt, p + ".norm1.weight"), "norm1.w");
      ly.norm1_b = upload_t(ckpt_find(ckpt, p + ".norm1.bias"), "norm1.b");
      ly.norm2_w = upload_t(ckpt_find(ckpt, p + ".norm2.weight"), "norm2.w");
      ly.norm2_b = upload_t(ckpt_find(ckpt, p + ".norm2.bias"), "norm2.b");
      ly.qkv = load_mxfp8_concat(ckpt, {p + ".attn.q_proj", p + ".attn.k_proj", p + ".attn.v_proj"}, st);
      ly.proj = load_mxfp8(ckpt, p + ".attn.proj", st);
      ly.fc1 = load_nvfp4(ckpt, p + ".mlp.fc1");
      if (cache_fc1 && (ly.fc1.K % 128) == 0 && (ly.fc1.N % 16) == 0) {
        ly.fc1.mxfp8_q.alloc((size_t)ly.fc1.N * ly.fc1.K);
        ly.fc1.mxfp8_s.alloc(k::mxfp8_swz_bytes(ly.fc1.N, ly.fc1.K));
        k::nvfp4_to_mxfp8_swz(ly.fc1.view(), ly.fc1.mxfp8_q.as<uint8_t>(), ly.fc1.mxfp8_s.as<uint8_t>(), st);
      } else {
        any_uncached_fc1 = true;
      }
      ly.fc2 = load_mxfp8(ckpt, p + ".mlp.fc2", st);
      w_bytes += ly.norm1_w.n + ly.norm1_b.n + ly.norm2_w.n + ly.norm2_b.n +
                 ly.qkv.q.n + ly.qkv.sc.n + ly.qkv.sc_swz.n + ly.proj.q.n + ly.proj.sc.n + ly.proj.sc_swz.n +
                 ly.fc1.packed.n + ly.fc1.scales.n + ly.fc1.mxfp8_q.n + ly.fc1.mxfp8_s.n +
                 ly.fc2.q.n + ly.fc2.sc.n + ly.fc2.sc_swz.n;
    }
    if (any_uncached_fc1 || !use_mxfp8_tc) {
      w_deq.alloc((size_t)c.v_inter * c.v_hidden * sizeof(bf16));
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
  }

  void alloc_buf(DevBuf& buf, size_t bytes) {
    buf.free();
    while (true) {
      try {
        buf.alloc(bytes);
        return;
      } catch (const DeviceOutOfMemory&) {
        if (reclaim && *reclaim && (*reclaim)()) continue;
        throw;
      }
    }
  }

  void ensure_scratch(int P) {
    const int P_pad = (P + 15) & ~15;
    if (P_pad <= max_p) return;
    max_p = 0;
    cached_gh = 0;
    cached_gw = 0;
    const int cap = (std::max(P_pad, 4096) + 15) & ~15;
    const int S = cap / 4 + 16;
    const int Hv = c.v_hidden, Iv = c.v_inter;
    const int Kmax = std::max(Hv, Iv);
    alloc_buf(act_q_buf, (size_t)cap * Kmax);
    alloc_buf(act_s_buf, k::mxfp8_swz_bytes(cap, Kmax));
    alloc_buf(h_a, (size_t)cap * Hv * 2);
    alloc_buf(h_b, (size_t)cap * Hv * 2);
    alloc_buf(hn, (size_t)cap * Hv * 2);
    alloc_buf(q_buf, (size_t)cap * Hv * 2);
    alloc_buf(k_buf, (size_t)cap * Hv * 2);
    alloc_buf(v_buf, (size_t)cap * Hv * 2);
    alloc_buf(o_buf, (size_t)cap * Hv * 2);
    alloc_buf(mlp_buf, (size_t)cap * Iv * 2);
    alloc_buf(shuf_buf, (size_t)S * c.v_out_hidden * 2);
    alloc_buf(ad1_buf, (size_t)S * c.v_proj_hidden * 2);
    alloc_buf(ad2_buf, (size_t)S * c.v_proj_hidden * 2);
    alloc_buf(out_buf, (size_t)S * c.hidden * 2);
    alloc_buf(win_idx_d, (size_t)cap * sizeof(int32_t));
    alloc_buf(inv_idx_d, (size_t)cap * sizeof(int32_t));
    alloc_buf(pos_wh_d, (size_t)cap * 2 * sizeof(int32_t));
    alloc_buf(full_tiles_d, (size_t)((cap + 63) / 64 + 4) * sizeof(VisTile));
    alloc_buf(win_tiles_d, (size_t)((cap + 63) / 64 + 64) * sizeof(VisTile));
    max_p = cap;
  }

  bool gemm_mxfp8_prequant(const Mxfp8Mat& W, int P_pad, bf16* y) {
    if (!use_mxfp8_tc || !W.sc_swz.p || (W.K % 128) != 0 || (W.N % 16) != 0) return false;
    return blas.gemm_mxfp8(act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(),
                           W.q.as<uint8_t>(), W.sc_swz.as<uint8_t>(), y, nullptr, P_pad, W.N, W.K);
  }

  void linear_mxfp8(const Mxfp8Mat& W, const bf16* x, int P, bf16* y, bool add_b = true, bool x_already_quant = false) {
    const int P_pad = (P + 15) & ~15;
    bool ok = false;
    if (use_mxfp8_tc && W.sc_swz.p && (W.K % 128) == 0 && (W.N % 16) == 0) {
      if (!x_already_quant) {
        k::act_quant_mxfp8_swz(x, P, P_pad, W.K, act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(), st);
      }
      ok = blas.gemm_mxfp8(act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(),
                           W.q.as<uint8_t>(), W.sc_swz.as<uint8_t>(), y, nullptr, P_pad, W.N, W.K);
    }
    if (!ok) {
      if ((W.K & 31) == 0) {
        const size_t tot16 = (size_t)W.N * (W.K >> 4);
        const int blocks = (int)std::min<size_t>((tot16 + 255) / 256, 65535);
        mxfp8_dequant_vec16_k<<<blocks, 256, 0, st>>>(W.q.as<uint8_t>(), W.sc.as<uint8_t>(), W.N, W.K, w_deq.as<bf16>());
      } else {
        const size_t tot = (size_t)W.N * W.K;
        const int blocks = (int)std::min<size_t>((tot + 255) / 256, 65535);
        mxfp8_dequant_k<<<blocks, 256, 0, st>>>(W.q.as<uint8_t>(), W.sc.as<uint8_t>(), W.N, W.K, w_deq.as<bf16>());
      }
      blas.gemm_bf16(x, w_deq.as<bf16>(), y, P, W.N, W.K);
    }
    if (add_b && W.b.p) {
      const size_t n8 = (size_t)P * (W.N >> 3);
      add_bias_vec8_k<<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(y, W.b.as<bf16>(), P, W.N);
    }
  }

  void linear_nvfp4(const Nvfp4Owned& W, const bf16* x, int P, bf16* y, bool add_b = true, bool x_already_quant = false) {
    const int P_pad = (P + 15) & ~15;
    bool ok = false;
    if (use_mxfp8_tc && W.mxfp8_q.p && W.mxfp8_s.p && (W.K % 128) == 0 && (W.N % 16) == 0) {
      if (!x_already_quant) {
        k::act_quant_mxfp8_swz(x, P, P_pad, W.K, act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(), st);
      }
      ok = blas.gemm_mxfp8(act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(),
                           W.mxfp8_q.as<uint8_t>(), W.mxfp8_s.as<uint8_t>(), y, nullptr, P_pad, W.N, W.K);
    } else if (use_mxfp8_tc && (W.K % 128) == 0 && (W.N % 16) == 0) {
      const size_t wq_bytes = ((size_t)W.N * W.K + 255u) & ~size_t(255u);
      const size_t ws_bytes = k::mxfp8_swz_bytes(W.N, W.K);
      if (w_deq.n >= wq_bytes + ws_bytes) {
        uint8_t* wq = w_deq.as<uint8_t>();
        uint8_t* ws = wq + wq_bytes;
        k::nvfp4_to_mxfp8_swz(W.view(), wq, ws, st);
        if (!x_already_quant) {
          k::act_quant_mxfp8_swz(x, P, P_pad, W.K, act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(), st);
        }
        ok = blas.gemm_mxfp8(act_q_buf.as<uint8_t>(), act_s_buf.as<uint8_t>(), wq, ws, y, nullptr, P_pad, W.N, W.K);
      }
    }
    if (!ok) {
      if (w_deq.n < (size_t)W.N * W.K * sizeof(bf16)) alloc_buf(w_deq, (size_t)W.N * W.K * sizeof(bf16));
      k::nvfp4_w4a16_dequant(W.view(), w_deq.as<bf16>(), st);
      blas.gemm_bf16(x, w_deq.as<bf16>(), y, P, W.N, W.K);
    }
    if (add_b && W.b.p) {
      const size_t n8 = (size_t)P * (W.N >> 3);
      add_bias_vec8_k<<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(y, W.b.as<bf16>(), P, W.N);
    }
  }
};

GlimmerVision::GlimmerVision(const GlimmerConfig& cfg, Checkpoint& ckpt, Blas& blas, cudaStream_t st,
                             std::function<bool()>* reclaim)
    : p_(std::make_unique<Impl>(cfg, ckpt, blas, st, reclaim)) {}
GlimmerVision::~GlimmerVision() = default;
size_t GlimmerVision::weight_bytes() const { return p_->w_bytes; }

void GlimmerVision::encode(const bf16* patches_dev, int gh, int gw, bf16* dst) {
  Impl& I = *p_;
  const int P = gh * gw;
  HIVE_CHECK(P > 0 && (gh % 2 == 0) && (gw % 2 == 0), "glimmer-vision: invalid patch grid");
  I.ensure_scratch(P);
  const int Hv = I.c.v_hidden, Iv = I.c.v_inter;

  // Build & upload window_index, inv_window_index, pos_wh, and VisTile worklists only when (gh, gw) changes!
  if (gh != I.cached_gh || gw != I.cached_gw) {
    const int win_p = I.c.v_pos_h;  // 32 patches per window side (window_size / patch_size)
    const int nh_w = (gh + win_p - 1) / win_p;
    const int nw_w = (gw + win_p - 1) / win_p;
    std::vector<int32_t> win_idx, inv_idx(P), pos_wh;
    win_idx.reserve(P);
    pos_wh.reserve(P * 2);
    std::vector<VisTile> win_tiles, full_tiles;

    int seg_start = 0;
    for (int wy = 0; wy < nh_w; ++wy) {
      const int y0 = wy * win_p, y1 = std::min(gh, y0 + win_p);
      for (int wx = 0; wx < nw_w; ++wx) {
        const int x0 = wx * win_p, x1 = std::min(gw, x0 + win_p);
        const int len = (y1 - y0) * (x1 - x0);
        for (int y = y0; y < y1; ++y) {
          for (int x = x0; x < x1; ++x) {
            const int orig = y * gw + x;
            inv_idx[orig] = (int32_t)win_idx.size();
            win_idx.push_back(orig);
            pos_wh.push_back(x + 1);
            pos_wh.push_back(y + 1);
          }
        }
        for (int r0 = 0; r0 < len; r0 += 64) win_tiles.push_back({seg_start, len, r0});
        seg_start += len;
      }
    }
    for (int r0 = 0; r0 < P; r0 += 64) full_tiles.push_back({0, P, r0});

    CUDA_CHECK(cudaMemcpyAsync(I.win_idx_d.p, win_idx.data(), (size_t)P * 4, cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.inv_idx_d.p, inv_idx.data(), (size_t)P * 4, cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.pos_wh_d.p, pos_wh.data(), (size_t)P * 8, cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.full_tiles_d.p, full_tiles.data(), full_tiles.size() * sizeof(VisTile), cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.win_tiles_d.p, win_tiles.data(), win_tiles.size() * sizeof(VisTile), cudaMemcpyHostToDevice, I.st));
    I.cached_gh = gh;
    I.cached_gw = gw;
    I.cached_n_win_tiles = (int)win_tiles.size();
    I.cached_n_full_tiles = (int)full_tiles.size();
  }

  // 1. Patch embedding + bilinear pos embed + ln_pre + window permute
  const size_t ln_smem = (size_t)Hv * sizeof(bf16);
  I.blas.gemm_bf16(patches_dev, I.patch_w.as<bf16>(), I.h_a.as<bf16>(), P, Hv, I.c.v_patch_dim());
  add_bilinear_pos_k<<<P, 256, 0, I.st>>>(I.h_a.as<bf16>(), I.pos_tab.as<bf16>(), P, gh, gw, I.c.v_pos_h, I.c.v_use_ij_pos, Hv);
  layernorm_k<<<P, 256, ln_smem, I.st>>>(I.h_a.as<bf16>(), I.ln_pre_w.as<bf16>(), I.ln_pre_b.as<bf16>(), Hv, I.c.v_eps, I.h_b.as<bf16>());
  permute_rows_k<<<P, 256, 0, I.st>>>(I.h_b.as<bf16>(), I.win_idx_d.as<int32_t>(), I.h_a.as<bf16>(), P, Hv);

  // 2. 50 ViT layers (window / full attention, merged QKV MXFP8 + fused LN/GELU MXFP8 quant + 3-CTA/SM FlashAttn)
  const float scale_log2e = (1.f / sqrtf((float)I.c.v_head_dim)) * 1.4426950408889634f;
  const size_t tot_h8 = (size_t)P * (Hv >> 3);
  const size_t tot_i8 = (size_t)P * (Iv >> 3);
  const int P_pad = (P + 15) & ~15;
  const int rows_s = ((P_pad + 127) >> 7) << 7;
  const int64_t gelu_q_threads = (int64_t)rows_s * (Iv >> 5) * 4;

  const bf16* pend_res_y = nullptr;
  const bf16* pend_res_b = nullptr;

  for (int l = 0; l < I.c.v_layers; ++l) {
    const VisLayer& ly = I.L[l];
    const bool mxfp8_qkv = I.use_mxfp8_tc && ly.qkv.sc_swz.p && (Hv % 128) == 0;
    if (mxfp8_qkv) {
      layernorm_quant_mxfp8_swz_k<<<rows_s, 256, ln_smem, I.st>>>(
          I.h_a.as<bf16>(), pend_res_y, pend_res_b, ly.norm1_w.as<bf16>(), ly.norm1_b.as<bf16>(),
          P, P_pad, Hv, I.c.v_eps, I.act_q_buf.as<uint8_t>(), I.act_s_buf.as<uint8_t>());
      pend_res_y = nullptr;
      pend_res_b = nullptr;
      I.linear_mxfp8(ly.qkv, nullptr, P, I.mlp_buf.as<bf16>(), false, true);
    } else {
      if (pend_res_y) {
        add_bias_residual_vec8_k<<<(unsigned)((tot_h8 + 255) / 256), 256, 0, I.st>>>(
            I.h_a.as<bf16>(), pend_res_y, pend_res_b, P, Hv);
        pend_res_y = nullptr;
        pend_res_b = nullptr;
      }
      layernorm_k<<<P, 256, ln_smem, I.st>>>(I.h_a.as<bf16>(), ly.norm1_w.as<bf16>(), ly.norm1_b.as<bf16>(), Hv, I.c.v_eps, I.hn.as<bf16>());
      I.linear_mxfp8(ly.qkv, I.hn.as<bf16>(), P, I.mlp_buf.as<bf16>(), false, false);
    }

    if (I.c.v_head_dim == 96) {
      vision_qkv_bias_rope2d_split_hd96_k<<<P, 192, 0, I.st>>>(
          I.mlp_buf.as<bf16>(), ly.qkv.b.as<bf16>(),
          I.q_buf.as<bf16>(), I.k_buf.as<bf16>(), I.v_buf.as<bf16>(),
          I.pos_wh_d.as<int32_t>(), P, I.c.v_heads, I.inv_freq_d.as<float>());
    } else {
      vision_qkv_bias_rope2d_split_k<<<dim3(P, I.c.v_heads), 64, 0, I.st>>>(
          I.mlp_buf.as<bf16>(), ly.qkv.b.as<bf16>(),
          I.q_buf.as<bf16>(), I.k_buf.as<bf16>(), I.v_buf.as<bf16>(),
          I.pos_wh_d.as<int32_t>(), P, I.c.v_heads, I.c.v_head_dim, I.inv_freq_d.as<float>());
    }

    const bool is_win = I.c.v_window_attn[l];
    const VisTile* td = is_win ? I.win_tiles_d.as<VisTile>() : I.full_tiles_d.as<VisTile>();
    const int nt = is_win ? I.cached_n_win_tiles : I.cached_n_full_tiles;
    const bool fuse_attn_mxfp8 = mxfp8_qkv && I.use_mxfp8_tc && ly.proj.sc_swz.p &&
                                 (ly.proj.K == Hv) && (ly.proj.N % 16) == 0;
    vision_flash_attn_96_k<<<dim3(nt, I.c.v_heads), 128, 0, I.st>>>(
        I.q_buf.as<bf16>(), I.k_buf.as<bf16>(), I.v_buf.as<bf16>(), td, nt, I.c.v_heads, scale_log2e,
        fuse_attn_mxfp8 ? nullptr : I.o_buf.as<bf16>(),
        fuse_attn_mxfp8 ? I.act_q_buf.as<uint8_t>() : nullptr,
        fuse_attn_mxfp8 ? I.act_s_buf.as<uint8_t>() : nullptr);

    I.linear_mxfp8(ly.proj, fuse_attn_mxfp8 ? nullptr : I.o_buf.as<bf16>(), P, I.hn.as<bf16>(), false, fuse_attn_mxfp8);

    const size_t fc1_wq_b = ((size_t)ly.fc1.N * ly.fc1.K + 255u) & ~size_t(255u);
    const bool mxfp8_fc1 = I.use_mxfp8_tc && (ly.fc1.K % 128) == 0 && (ly.fc1.N % 16) == 0 &&
                           ((ly.fc1.mxfp8_q.p && ly.fc1.mxfp8_s.p) ||
                            (I.w_deq.n >= fc1_wq_b + k::mxfp8_swz_bytes(ly.fc1.N, ly.fc1.K)));
    if (mxfp8_fc1) {
      layernorm_quant_mxfp8_swz_k<<<rows_s, 256, ln_smem, I.st>>>(
          I.h_a.as<bf16>(), I.hn.as<bf16>(), ly.proj.b.as<bf16>(), ly.norm2_w.as<bf16>(), ly.norm2_b.as<bf16>(),
          P, P_pad, Hv, I.c.v_eps, I.act_q_buf.as<uint8_t>(), I.act_s_buf.as<uint8_t>());
      I.linear_nvfp4(ly.fc1, nullptr, P, I.mlp_buf.as<bf16>(), false, true);
    } else {
      add_bias_residual_vec8_k<<<(unsigned)((tot_h8 + 255) / 256), 256, 0, I.st>>>(
          I.h_a.as<bf16>(), I.hn.as<bf16>(), ly.proj.b.as<bf16>(), P, Hv);
      layernorm_k<<<P, 256, ln_smem, I.st>>>(I.h_a.as<bf16>(), ly.norm2_w.as<bf16>(), ly.norm2_b.as<bf16>(), Hv, I.c.v_eps, I.hn.as<bf16>());
      I.linear_nvfp4(ly.fc1, I.hn.as<bf16>(), P, I.mlp_buf.as<bf16>(), false, false);
    }

    const bool mxfp8_fc2 = I.use_mxfp8_tc && ly.fc2.sc_swz.p && (Iv % 128) == 0 && (ly.fc2.N % 16) == 0;
    if (mxfp8_fc2) {
      add_bias_gelu_quant_mxfp8_swz_k<<<(int)((gelu_q_threads + 255) / 256), 256, 0, I.st>>>(
          I.mlp_buf.as<bf16>(), ly.fc1.b.as<bf16>(), P, P_pad, Iv,
          I.act_q_buf.as<uint8_t>(), I.act_s_buf.as<uint8_t>());
      I.linear_mxfp8(ly.fc2, nullptr, P, I.hn.as<bf16>(), false, true);
    } else {
      add_bias_gelu_vec8_k<<<(unsigned)((tot_i8 + 255) / 256), 256, 0, I.st>>>(
          I.mlp_buf.as<bf16>(), ly.fc1.b.as<bf16>(), P, Iv);
      I.linear_mxfp8(ly.fc2, I.mlp_buf.as<bf16>(), P, I.hn.as<bf16>(), false, false);
    }
    const bool next_fuses_res = (l + 1 < I.c.v_layers) && I.use_mxfp8_tc && I.L[l + 1].qkv.sc_swz.p && (Hv % 128) == 0;
    if (next_fuses_res) {
      pend_res_y = I.hn.as<bf16>();
      pend_res_b = ly.fc2.b.as<bf16>();
    } else {
      add_bias_residual_vec8_k<<<(unsigned)((tot_h8 + 255) / 256), 256, 0, I.st>>>(
          I.h_a.as<bf16>(), I.hn.as<bf16>(), ly.fc2.b.as<bf16>(), P, Hv);
    }
  }

  // 3. Fused inverse window permute + ln_post + 2x2 pixel shuffle + adapter (fc1->gelu->fc2->gelu) + projection + perception_emb_norm
  permute_layernorm_k<<<P, 256, ln_smem, I.st>>>(
      I.h_a.as<bf16>(), I.inv_idx_d.as<int32_t>(), I.ln_post_w.as<bf16>(), I.ln_post_b.as<bf16>(),
      P, Hv, I.c.v_eps, I.h_b.as<bf16>());

  const int S = (gh / 2) * (gw / 2);
  pixel_shuffle_2x2_k<<<S, 256, 0, I.st>>>(I.h_b.as<bf16>(), I.shuf_buf.as<bf16>(), gh, gw, Hv);

  I.blas.gemm_bf16(I.shuf_buf.as<bf16>(), I.adapter_fc1.as<bf16>(), I.ad1_buf.as<bf16>(), S, I.c.v_proj_hidden, I.c.v_out_hidden);
  const size_t tot_ad8 = (size_t)S * (I.c.v_proj_hidden >> 3);
  gelu_exact_vec8_k<<<(unsigned)((tot_ad8 + 255) / 256), 256, 0, I.st>>>(I.ad1_buf.as<bf16>(), tot_ad8);
  I.blas.gemm_bf16(I.ad1_buf.as<bf16>(), I.adapter_fc2.as<bf16>(), I.ad2_buf.as<bf16>(), S, I.c.v_proj_hidden, I.c.v_proj_hidden);
  gelu_exact_vec8_k<<<(unsigned)((tot_ad8 + 255) / 256), 256, 0, I.st>>>(I.ad2_buf.as<bf16>(), tot_ad8);

  I.blas.gemm_bf16(I.ad2_buf.as<bf16>(), I.proj_w.as<bf16>(), I.out_buf.as<bf16>(), S, I.c.hidden, I.c.v_proj_hidden);
  k::rmsnorm(I.out_buf.as<bf16>(), I.c.hidden, nullptr, S, I.c.hidden, I.c.eps, dst, I.c.hidden, I.st);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hive::glimmer
