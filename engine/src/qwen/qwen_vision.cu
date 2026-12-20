// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Qwen3.8-Flash-Next vision encoder — see hive/qwen/qwen_vision.h. Structure adapted from hive/glm/glm_vision.cu (attention in query tiles of
//   1024 rows with fp32 scores, so N×N is never held).
#include "hive/qwen/qwen_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "hive/ckpt_quant.h"
#include "hive/glm/glm_kernels.h"

namespace hive::qwen {

namespace {

__global__ void add_bias_k(bf16* x, const bf16* b, int M, int N) {
  const size_t total = (size_t)M * N;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(b[i % N]));
}
__global__ void add_bias_vec8_k(bf16* __restrict__ x, const bf16* __restrict__ b, int M, int N8) {
  const size_t total = (size_t)M * N8;
  uint4* xv = reinterpret_cast<uint4*>(x);
  const uint4* bv = reinterpret_cast<const uint4*>(b);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    uint4 a = xv[i];
    const uint4 c = __ldg(bv + (i % (size_t)N8));
    bf16* ap = reinterpret_cast<bf16*>(&a);
    const bf16* cp = reinterpret_cast<const bf16*>(&c);
#pragma unroll
    for (int j = 0; j < 8; ++j) ap[j] = __float2bfloat16(__bfloat162float(ap[j]) + __bfloat162float(cp[j]));
    xv[i] = a;
  }
}
void add_bias(bf16* x, const bf16* b, int M, int N, cudaStream_t st) {
  if (N % 8 == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)b & 15) == 0) {
    const int N8 = N >> 3;
    const size_t total = (size_t)M * N8;
    add_bias_vec8_k<<<(unsigned)std::min<size_t>((total + 255) / 256, 65535), 256, 0, st>>>(x, b, M, N8);
    return;
  }
  const size_t total = (size_t)M * N;
  add_bias_k<<<(unsigned)std::min<size_t>((total + 255) / 256, 65535), 256, 0, st>>>(x, b, M, N);
}

// Fused in-place bias add on X + LayerNorm into XN (single-pass uint4 register-resident for D <= 2048, D % 8 == 0).
// Eliminates separate add_bias + layernorm HBM round-trips across all 27 ViT blocks (-54 launches/image).
__global__ void __launch_bounds__(256)
add_bias_layernorm_vec8_k(bf16* __restrict__ x, const bf16* __restrict__ bias,
                          const bf16* __restrict__ nw, const bf16* __restrict__ nb,
                          float eps, int D, bf16* __restrict__ xn) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int D8 = D >> 3;
  uint4* xr = reinterpret_cast<uint4*>(x + (size_t)r * D);
  uint4* xnr = reinterpret_cast<uint4*>(xn + (size_t)r * D);
  const uint4* br = reinterpret_cast<const uint4*>(bias);
  const uint4* nwr = reinterpret_cast<const uint4*>(nw);
  const uint4* nbr = reinterpret_cast<const uint4*>(nb);
  __shared__ float sm_sum[8];
  __shared__ float sm_sq[8];

  float vals[8];
  float s = 0.f, sq = 0.f;
  const bool active = tid < D8;
  if (active) {
    uint4 xv = xr[tid];
    const uint4 bv = __ldg(br + tid);
    bf16* xp = reinterpret_cast<bf16*>(&xv);
    const bf16* bp = reinterpret_cast<const bf16*>(&bv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const bf16 sum_bf = __float2bfloat16(__bfloat162float(xp[j]) + __bfloat162float(bp[j]));
      xp[j] = sum_bf;
      const float vf = __bfloat162float(sum_bf);
      vals[j] = vf;
      s += vf;
      sq = fmaf(vf, vf, sq);
    }
    xr[tid] = xv;
  }
  // Warp + block reduction (8 warps = 256 threads)
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    sq += __shfl_xor_sync(0xffffffffu, sq, o);
  }
  const int warp = tid >> 5, lane = tid & 31;
  if (lane == 0) { sm_sum[warp] = s; sm_sq[warp] = sq; }
  __syncthreads();
  float ts = 0.f, tsq = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) { ts += sm_sum[w]; tsq += sm_sq[w]; }
  const float mean = ts / (float)D;
  const float var = fmaxf(0.f, tsq / (float)D - mean * mean);
  const float inv = rsqrtf(var + eps);
  if (active) {
    const uint4 wv = __ldg(nwr + tid);
    const uint4 bv2 = __ldg(nbr + tid);
    const bf16* wp = reinterpret_cast<const bf16*>(&wv);
    const bf16* bp2 = reinterpret_cast<const bf16*>(&bv2);
    uint4 ov;
    bf16* op = reinterpret_cast<bf16*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      op[j] = __float2bfloat16((vals[j] - mean) * inv * __bfloat162float(wp[j]) + __bfloat162float(bp2[j]));
    }
    xnr[tid] = ov;
  }
}

void add_bias_layernorm(bf16* x, const bf16* bias, const bf16* nw, const bf16* nb,
                        float eps, int N, int D, bf16* xn, cudaStream_t st) {
  if (D % 8 == 0 && (D >> 3) <= 256 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)xn & 15) == 0 &&
      ((uintptr_t)bias & 15) == 0 && ((uintptr_t)nw & 15) == 0 && ((uintptr_t)nb & 15) == 0) {
    add_bias_layernorm_vec8_k<<<N, 256, 0, st>>>(x, bias, nw, nb, eps, D, xn);
    return;
  }
  add_bias(x, bias, N, D, st);
  glm::layernorm(x, nw, nb, eps, N, D, xn, st);
}

// x[r, :] = bf16(x[r, :] + bf16(Σ_i w[r, i] · pos[idx[r, i], :]))  — the bilinear position embedding of patch row r (4 corners)
__global__ void add_pos_k(bf16* x, const bf16* pos, const int32_t* idx, const float* w, int N, int D) {
  const int r = blockIdx.x;
  const int32_t* ir = idx + (size_t)r * 4;
  const float* wr = w + (size_t)r * 4;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s = fmaf(wr[i], __bfloat162float(pos[(size_t)ir[i] * D + d]), s);
    const float p = __bfloat162float(__float2bfloat16(s));
    x[(size_t)r * D + d] = __float2bfloat16(__bfloat162float(x[(size_t)r * D + d]) + p);
  }
}

// q and k of one (row, head): the axial 2D rotary embedding in place in qkv [M, 3·heads·72]. pos [M, 2] (row, column), inv [18].
__global__ void qk_rope_k(bf16* qkv, int heads, const int32_t* pos, const float* inv) {
  constexpr int HD = 72, HALF = 36, NF = 18;
  const int row = blockIdx.x, head = blockIdx.y, which = blockIdx.z;  // which 0 = q, 1 = k
  const int d = threadIdx.x;                                          // 72 threads
  bf16* p = qkv + (size_t)row * 3 * heads * HD + (size_t)which * heads * HD + (size_t)head * HD;
  __shared__ float v[HD];
  v[d] = __bfloat162float(p[d]);
  __syncthreads();
  const int j = d < HALF ? d : d - HALF;  // dims [0,36) and [36,72) carry the same angles
  const float ang = (float)(j < NF ? pos[row * 2] : pos[row * 2 + 1]) * inv[j < NF ? j : j - NF];
  float sn, cs;
  sincosf(ang, &sn, &cs);
  const float rot = d < HALF ? -v[d + HALF] : v[d - HALF];  // rotate-half
  p[d] = __float2bfloat16(v[d] * cs + rot * sn);
}

// Row softmax of fp32 scores [R, C] (scaled) → bf16 probabilities.
template<int Items>
__global__ void softmax_rows_k(const float* S, int C, float scale, bf16* P) {
  const float* s = S + (size_t)blockIdx.x * C;
  bf16* p = P + (size_t)blockIdx.x * C;
  __shared__ float red[32];
  float mx = -INFINITY;
  // Cache only the common small grids. Preserve the strided reduction order.
  float values[Items ? Items : 1];
  if constexpr (Items > 0) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int c = threadIdx.x + i * blockDim.x;
      if (c < C) {
        values[i] = s[c];
        mx = fmaxf(mx, values[i] * scale);
      }
    }
  } else {
    for (int c = threadIdx.x; c < C; c += blockDim.x) mx = fmaxf(mx, s[c] * scale);
  }
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, o));
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  mx = red[0];
  __syncthreads();
  float sum = 0.f;
  if constexpr (Items > 0) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      if (threadIdx.x + i * blockDim.x < C) {
        // Preserve the fused multiply-subtract of the original exponent.
        values[i] = __expf(values[i] * scale - mx);
        sum += values[i];
      }
    }
  } else {
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __expf(s[c] * scale - mx);
  }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  const float inv = 1.f / red[0];
  if constexpr (Items > 0) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int c = threadIdx.x + i * blockDim.x;
      if (c < C) p[c] = __float2bfloat16(values[i] * inv);
    }
  } else {
    for (int c = threadIdx.x; c < C; c += blockDim.x) p[c] = __float2bfloat16(__expf(s[c] * scale - mx) * inv);
  }
}

// GELU in place: tanh approximation (blocks) or exact erf (merger)
__global__ void gelu_k(bf16* x, const bf16* bias, int width, size_t n, bool tanh_form) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    // Keep the intermediate BF16 rounding of the separate bias operation.
    const bf16 biased = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(bias[i % width]));
    const float v = __bfloat162float(biased);
    float y;
    if (tanh_form) y = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    else y = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
    x[i] = __float2bfloat16(y);
  }
}
__global__ void gelu_vec8_k(bf16* __restrict__ x, const bf16* __restrict__ bias, int w8, size_t n8, bool tanh_form) {
  uint4* xv = reinterpret_cast<uint4*>(x);
  const uint4* bv = reinterpret_cast<const uint4*>(bias);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    uint4 a = xv[i];
    const uint4 b = __ldg(bv + (i % (size_t)w8));
    bf16* ap = reinterpret_cast<bf16*>(&a);
    const bf16* bp = reinterpret_cast<const bf16*>(&b);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const bf16 biased = __float2bfloat16(__bfloat162float(ap[j]) + __bfloat162float(bp[j]));
      const float v = __bfloat162float(biased);
      float y;
      if (tanh_form) y = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
      else y = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
      ap[j] = __float2bfloat16(y);
    }
    xv[i] = a;
  }
}
void bias_gelu(bf16* x, const bf16* bias, int rows, int width, bool tanh_form, cudaStream_t st) {
  if (width % 8 == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)bias & 15) == 0) {
    const int w8 = width >> 3;
    const size_t n8 = size_t(rows) * w8;
    gelu_vec8_k<<<(unsigned)std::min<size_t>((n8 + 255) / 256, 65535), 256, 0, st>>>(x, bias, w8, n8, tanh_form);
    return;
  }
  const size_t n = size_t(rows) * width;
  gelu_k<<<(unsigned)std::min<size_t>((n + 255) / 256, 65535), 256, 0, st>>>(x, bias, width, n, tanh_form);
}

constexpr int kQTile = 1024;

inline bool vision_fa_enabled() {
  static const bool on = [] { const char* v = std::getenv("HIVE_QWEN_VISION_FA"); return !(v && std::strcmp(v, "0") == 0); }();
  return on;
}

__device__ __forceinline__ uint32_t vit_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void vit_cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(vit_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void vit_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void vit_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}
__device__ __forceinline__ void vit_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(vit_smem_u32(p)));
}
__device__ __forceinline__ void vit_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(vit_smem_u32(p)));
}
__device__ __forceinline__ void vit_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(vit_smem_u32(p)));
}
__device__ __forceinline__ void vit_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t vit_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Bidirectional BF16 Tensor Core FlashAttention for Qwen ViT (HD=72 padded to 80, M=64, KT=64, 4 warps, 33.8 KB smem).
// Reads interleaved QKV [N, 3*D] directly and writes ATT [N, D] with zero HBM score materialization.
__global__ void __launch_bounds__(128, 2)
qwen_vit_flash_attn_kernel(const bf16* __restrict__ qkv, bf16* __restrict__ att, int N, int heads, float scale_log2e) {
  constexpr int D_REAL = 72, D_PAD = 80;
  constexpr int M = 64, KT = 64, NT = 128;
  constexpr int NQ = KT / 8;       // 8 (8-key tiles per warp)
  constexpr int NO = D_PAD / 8;    // 10 (even -> paired ldmatrix.x4.trans)
  constexpr int QS = D_PAD + 8;    // 88 bf16 = 176 B (16B aligned, low bank conflict)
  constexpr int KS = D_PAD + 8;
  constexpr int kVecReal = D_REAL / 8;  // 9 x 16B
  constexpr int kVecPad = D_PAD / 8;    // 10 x 16B

  __shared__ __align__(128) bf16 sQ[M * QS];
  __shared__ __align__(128) bf16 sK[KT * KS];
  __shared__ __align__(128) bf16 sV[KT * KS];

  const int r0 = blockIdx.x * M;
  const int h = blockIdx.y;
  if (r0 >= N) return;

  const int D = heads * D_REAL;
  const size_t stride_qkv = (size_t)3 * D;
  const bf16* Q_base = qkv + (size_t)h * D_REAL;
  const bf16* K_base = qkv + (size_t)D + (size_t)h * D_REAL;
  const bf16* V_base = qkv + (size_t)2 * D + (size_t)h * D_REAL;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int c = lane & 3;
  const int rowA = warp * 16 + gq;
  const int rowB = rowA + 8;

  // Load Q tile [M, 72] -> sQ [M, 80] (pad cols 72..79 zeroed)
  for (int x = tid; x < M * kVecPad; x += NT) {
    const int rr = x / kVecPad;
    const int cv = x % kVecPad;
    const int row = r0 + rr;
    bf16* dst = sQ + rr * QS + cv * 8;
    if (row < N && cv < kVecReal) {
      vit_cp_async16(dst, Q_base + (size_t)row * stride_qkv + cv * 8);
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  vit_cp_async_commit();

  const int n_kt = (N + KT - 1) / KT;
  auto load_kv = [&](int t, bool is_v) {
    const int j0 = t * KT;
    const bf16* src_base = is_v ? V_base : K_base;
    bf16* dst_base = is_v ? sV : sK;
    for (int x = tid; x < KT * kVecPad; x += NT) {
      const int kk = x / kVecPad;
      const int cv = x % kVecPad;
      const int j = j0 + kk;
      bf16* dst = dst_base + kk * KS + cv * 8;
      if (j < N && cv < kVecReal) {
        vit_cp_async16(dst, src_base + (size_t)j * stride_qkv + cv * 8);
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    vit_cp_async_commit();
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
    // Wait for K[t] (and Q on t == 0), then overlap V[t] load with Q @ K[t]^T
    vit_cp_async_wait<0>();
    __syncthreads();
    load_kv(t, true);

    float s[NQ][4];
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;

#pragma unroll
    for (int d0 = 0; d0 < D_PAD; d0 += 16) {
      uint32_t qa[4];
      vit_ldmatrix_x4(qa, sQ + q_ld_row * QS + d0 + q_ld_col);
#pragma unroll
      for (int nt = 0; nt < NQ; ++nt) {
        uint32_t kb[2];
        vit_ldmatrix_x2(kb, sK + (nt * 8 + k_ld_row) * KS + d0 + k_ld_col);
        vit_mma_bf16(s[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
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
          const float v = (j < N) ? (s[nt][e] * scale_log2e) : -INFINITY;
          s[nt][e] = v;
          if (e < 2) xA = fmaxf(xA, v);
          else xB = fmaxf(xB, v);
        }
      }
    }
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
    xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
    xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));

    const float nA = fmaxf(mA, xA);
    const float nB = fmaxf(mB, xB);
    const float scA = (mA == -INFINITY) ? 0.f : exp2f(mA - nA);
    const float scB = (mB == -INFINITY) ? 0.f : exp2f(mB - nB);
    mA = nA;
    mB = nB;

#pragma unroll
    for (int no = 0; no < NO; ++no) {
      acc[no][0] *= scA; acc[no][1] *= scA;
      acc[no][2] *= scB; acc[no][3] *= scB;
    }

    uint32_t pA_reg[NQ], pB_reg[NQ];
    float psumA = 0.f, psumB = 0.f;
#pragma unroll
    for (int nt = 0; nt < NQ; ++nt) {
      const float p0 = (s[nt][0] == -INFINITY) ? 0.f : exp2f(s[nt][0] - nA);
      const float p1 = (s[nt][1] == -INFINITY) ? 0.f : exp2f(s[nt][1] - nA);
      const float p2 = (s[nt][2] == -INFINITY) ? 0.f : exp2f(s[nt][2] - nB);
      const float p3 = (s[nt][3] == -INFINITY) ? 0.f : exp2f(s[nt][3] - nB);
      const uint32_t pkA = vit_pack_bf16x2(p0, p1);
      const uint32_t pkB = vit_pack_bf16x2(p2, p3);
      pA_reg[nt] = pkA;
      pB_reg[nt] = pkB;
      const __nv_bfloat162 bA = *reinterpret_cast<const __nv_bfloat162*>(&pkA);
      const __nv_bfloat162 bB = *reinterpret_cast<const __nv_bfloat162*>(&pkB);
      psumA += __bfloat162float(bA.x) + __bfloat162float(bA.y);
      psumB += __bfloat162float(bB.x) + __bfloat162float(bB.y);
    }
    psumA += __shfl_xor_sync(0xffffffffu, psumA, 1);
    psumA += __shfl_xor_sync(0xffffffffu, psumA, 2);
    psumB += __shfl_xor_sync(0xffffffffu, psumB, 1);
    psumB += __shfl_xor_sync(0xffffffffu, psumB, 2);
    lA = lA * scA + psumA;
    lB = lB * scB + psumB;

    // Wait for V[t], then overlap K[t+1] load with P @ V[t]
    vit_cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < n_kt) load_kv(t + 1, false);

#pragma unroll
    for (int k2 = 0; k2 < NQ; k2 += 2) {
      const int kk = k2 * 8;
      const uint32_t pa0 = pA_reg[k2], pa1 = pB_reg[k2], pa2 = pA_reg[k2 + 1], pa3 = pB_reg[k2 + 1];
#pragma unroll
      for (int no = 0; no < NO; no += 2) {
        uint32_t vb[4];
        vit_ldmatrix_x4_trans(vb, sV + (kk + v_ld_row) * KS + no * 8 + v_ld_col);
        vit_mma_bf16(acc[no],     pa0, pa1, pa2, pa3, vb[0], vb[1]);
        vit_mma_bf16(acc[no + 1], pa0, pa1, pa2, pa3, vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  const float invA = (lA > 0.f) ? (1.f / lA) : 0.f;
  const float invB = (lB > 0.f) ? (1.f / lB) : 0.f;
  if (r0 + rowA < N) {
    bf16* dstA = att + (size_t)(r0 + rowA) * D + (size_t)h * D_REAL;
#pragma unroll
    for (int no = 0; no < NO; ++no) {
      const int col0 = no * 8 + 2 * c;
      if (col0 + 1 < D_REAL) {
        *reinterpret_cast<uint32_t*>(dstA + col0) = vit_pack_bf16x2(acc[no][0] * invA, acc[no][1] * invA);
      }
    }
  }
  if (r0 + rowB < N) {
    bf16* dstB = att + (size_t)(r0 + rowB) * D + (size_t)h * D_REAL;
#pragma unroll
    for (int no = 0; no < NO; ++no) {
      const int col0 = no * 8 + 2 * c;
      if (col0 + 1 < D_REAL) {
        *reinterpret_cast<uint32_t*>(dstB + col0) = vit_pack_bf16x2(acc[no][2] * invB, acc[no][3] * invB);
      }
    }
  }
}

}  // namespace

// BF16 tensors are copied. The FP4-Local checkpoint quantizes the linear weights (attention qkv / proj MXFP8, MLP and merger NVFP4 W4A16):
//   they are expanded to bf16 here (MXFP8 exactly, NVFP4 with one rounding — hive/ckpt_quant.h), so the encoder's kernels are unchanged.
DevBuf QwenVision::load(QwenModel& m, const std::string& name, size_t expect_elems) {
  const TensorInfo& t = m.ckpt().get(name);
  if (t.dtype != "BF16" && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
    const std::string base = name.substr(0, name.size() - 6);
    const ckq::Dense f = ckq::dense_format(m.ckpt(), base);
    if (f == ckq::Dense::MXFP8 || f == ckq::Dense::NVFP4) {
      const std::vector<uint16_t> h = ckq::expand_bf16(m.ckpt(), base, 8);
      HIVE_CHECK(h.size() == expect_elems, "Qwen vision: unexpected tensor size " + name);
      DevBuf b(h.size() * 2);
      CUDA_CHECK(cudaMemcpy(b.p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
      bytes_ += h.size() * 2;
      return b;
    }
  }
  HIVE_CHECK(t.dtype == "BF16" && (size_t)t.numel() == expect_elems, "Qwen vision: unexpected tensor " + name + " (" + t.dtype + ")");
  DevBuf b(t.nbytes);
  CUDA_CHECK(cudaMemcpy(b.p, t.data, t.nbytes, cudaMemcpyHostToDevice));
  bytes_ += t.nbytes;
  return b;
}

// A single grid per encoder. The executable never references request buffers.
struct QwenVision::Workspace {
  int gh = 0, gw = 0;
  DevBuf x, xn, att, qkv, f1, S, P, posd, cid, cwd, mh;
  DevBuf input, output, mismatch;
  bool valid = false, attempted = false;
  cudaGraphExec_t graph = nullptr;
  ~Workspace() { if (graph) cudaGraphExecDestroy(graph); }
};

QwenVision::~QwenVision() = default;
void QwenVision::discard_workspace() {
  workspace_.reset();
  workspace_bytes_ = 0;
}

size_t QwenVision::prepare(int gh, int gw, bool retain) {
  retain_ = retain;
  if (workspace_ && workspace_->gh == gh && workspace_->gw == gw && retain) return 0;
  discard_workspace();
  const size_t n = size_t(gh) * gw;
  return scratch_bytes(n) + (retain ? n * (kPatchDim * 2 + out_ / 2) + 4 : 0);
}

__global__ void compare_patches(const uint32_t* a, const uint32_t* b, size_t words, int* changed) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (__any_sync(0xffffffff, i < words && a[i] != b[i]) && (threadIdx.x & 31) == 0)
    atomicExch(changed, 1);
}

QwenVision::QwenVision(QwenModel& m) : blas_(nullptr) {
  const QwenConfig& c = m.cfg();
  dim_ = c.vision_dim; heads_ = c.vision_heads; inter_ = c.vision_inter; out_ = c.vision_out; depth_ = c.vision_layers;
  side_ = (int)std::lround(std::sqrt((double)c.vision_pos));
  HIVE_CHECK(dim_ / heads_ == 72 && dim_ % heads_ == 0 && c.vision_patch == 16 && c.vision_temporal == 2 && c.vision_merge == 2 &&
                 side_ * side_ == c.vision_pos,
             "Qwen vision: unsupported geometry");
  const std::string p = "model.visual.";
  patch_w_ = load(m, p + "patch_embed.proj.weight", (size_t)dim_ * kPatchDim);  // conv3d [dim, 3, 2, 16, 16] = linear [dim, 1536]
  patch_b_ = load(m, p + "patch_embed.proj.bias", dim_);
  pos_ = load(m, p + "pos_embed.weight", (size_t)c.vision_pos * dim_);
  blocks_.resize(depth_);
  for (int l = 0; l < depth_; ++l) {
    const std::string b = p + "blocks." + std::to_string(l) + ".";
    Block& B = blocks_[l];
    B.n1w = load(m, b + "norm1.weight", dim_); B.n1b = load(m, b + "norm1.bias", dim_);
    B.n2w = load(m, b + "norm2.weight", dim_); B.n2b = load(m, b + "norm2.bias", dim_);
    B.qkv_w = load(m, b + "attn.qkv.weight", (size_t)3 * dim_ * dim_); B.qkv_b = load(m, b + "attn.qkv.bias", 3 * dim_);
    B.proj_w = load(m, b + "attn.proj.weight", (size_t)dim_ * dim_); B.proj_b = load(m, b + "attn.proj.bias", dim_);
    B.fc1_w = load(m, b + "mlp.linear_fc1.weight", (size_t)inter_ * dim_); B.fc1_b = load(m, b + "mlp.linear_fc1.bias", inter_);
    B.fc2_w = load(m, b + "mlp.linear_fc2.weight", (size_t)dim_ * inter_); B.fc2_b = load(m, b + "mlp.linear_fc2.bias", dim_);
  }
  const size_t md = (size_t)4 * dim_;
  mn_w_ = load(m, p + "merger.norm.weight", dim_); mn_b_ = load(m, p + "merger.norm.bias", dim_);
  m1_w_ = load(m, p + "merger.linear_fc1.weight", md * md); m1_b_ = load(m, p + "merger.linear_fc1.bias", md);
  m2_w_ = load(m, p + "merger.linear_fc2.weight", (size_t)out_ * md); m2_b_ = load(m, p + "merger.linear_fc2.bias", out_);
  float inv[18];
  for (int j = 0; j < 18; ++j) inv[j] = 1.f / std::pow(10000.f, (2.f * j) / 36.f);  // rotary dim = head_dim / 2 = 36
  inv_freq_.alloc(sizeof inv);
  CUDA_CHECK(cudaMemcpy(inv_freq_.p, inv, sizeof inv, cudaMemcpyHostToDevice));
}

size_t QwenVision::scratch_bytes(int n) {
  const size_t N = (size_t)n, D = 1152, I = 4304, MD = 4 * 1152;
  // x, xn, att [N,D] · qkv [N,3D] · fc1 [N,I] · (optional score tile fp32 + bf16 [1024,N] when FA is off) · positions (pos 8 + interp 32 B per row) ·
  //   merger [N/4,4D] · allocator slack
  const size_t sp_bytes = vision_fa_enabled() ? 0 : (size_t)std::min(kQTile, n) * N * (4 + 2);
  return N * D * 2 * 3 + N * 3 * D * 2 + N * I * 2 + sp_bytes + N * 40 + (N / 4) * MD * 2 + (64u << 20);
}

void QwenVision::encode(const bf16* patches, int gh, int gw, bf16* out, cudaStream_t st) {
  HIVE_CHECK(gh > 0 && gw > 0 && gh % 2 == 0 && gw % 2 == 0, "Qwen vision: grid must be even");
  const int N = gh * gw, D = dim_, NB = N / 4, HD = dim_ / heads_;
  blas_.set_stream(st);
  const int qt = std::min(kQTile, N);
  const size_t input_bytes = size_t(N) * kPatchDim * 2, output_bytes = size_t(NB) * out_ * 2;
  if (!workspace_ || workspace_->gh != gh || workspace_->gw != gw) {
    auto next = std::make_unique<Workspace>();
    next->gh = gh;
    next->gw = gw;
    next->x.alloc(size_t(N) * D * 2);
    next->xn.alloc(size_t(N) * D * 2);
    next->att.alloc(size_t(N) * D * 2);
    next->qkv.alloc(size_t(N) * 3 * D * 2);
    next->f1.alloc(size_t(N) * inter_ * 2);
    if (!vision_fa_enabled()) {
      next->S.alloc(size_t(qt) * N * 4);
      next->P.alloc(size_t(qt) * N * 2);
    }
    next->mh.alloc(size_t(NB) * 4 * D * 2);
    if (retain_) {
      next->input.alloc(input_bytes);
      next->output.alloc(output_bytes);
      next->mismatch.alloc(sizeof(int));
    }
    // per patch row (merge-block order): grid position and the 4 bilinear corners of the position embedding
    std::vector<int32_t> pos((size_t)N * 2), cidx((size_t)N * 4);
    std::vector<float> cw((size_t)N * 4);
    {
      auto samples = [&](int n, std::vector<int>& f, std::vector<int>& cl, std::vector<float>& fr) {
        f.resize(n); cl.resize(n); fr.resize(n);
        for (int i = 0; i < n; ++i) {
          const float t = n == 1 ? 0.f : (float)i * (float)(side_ - 1) / (float)(n - 1);  // linspace(0, side − 1, n)
          const int fl = std::min((int)t, side_ - 1);
          f[i] = fl; cl[i] = std::min(fl + 1, side_ - 1); fr[i] = t - (float)fl;
        }
      };
      std::vector<int> hf, hc, wf, wc;
      std::vector<float> dh, dw;
      samples(gh, hf, hc, dh);
      samples(gw, wf, wc, dw);
      size_t r = 0;
      for (int bh = 0; bh < gh / 2; ++bh)
        for (int bw = 0; bw < gw / 2; ++bw)
          for (int mh = 0; mh < 2; ++mh)
            for (int mw = 0; mw < 2; ++mw) {
              const int y = bh * 2 + mh, xx = bw * 2 + mw;
              pos[r * 2] = y; pos[r * 2 + 1] = xx;
              const float a = dh[y], b = dw[xx];
              cidx[r * 4 + 0] = hf[y] * side_ + wf[xx]; cw[r * 4 + 0] = (1.f - a) * (1.f - b);
              cidx[r * 4 + 1] = hf[y] * side_ + wc[xx]; cw[r * 4 + 1] = (1.f - a) * b;
              cidx[r * 4 + 2] = hc[y] * side_ + wf[xx]; cw[r * 4 + 2] = a * (1.f - b);
              cidx[r * 4 + 3] = hc[y] * side_ + wc[xx]; cw[r * 4 + 3] = a * b;
              ++r;
            }
    }
    next->posd.alloc(pos.size() * 4);
    next->cid.alloc(cidx.size() * 4);
    next->cwd.alloc(cw.size() * 4);
    CUDA_CHECK(cudaMemcpyAsync(next->posd.p, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(next->cid.p, cidx.data(), cidx.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(next->cwd.p, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    workspace_ = std::move(next);
    workspace_bytes_ = scratch_bytes(N) - (64u << 20) + (retain_ ? input_bytes + output_bytes + 4 : 0);
  }
  auto& w = *workspace_;
  bf16* destination = out;
  const bool warm = w.valid;
  if (retain_) {
    if (warm) {
      int changed = 0;
      CUDA_CHECK(cudaMemsetAsync(w.mismatch.p, 0, sizeof(int), st));
      compare_patches<<<(input_bytes / 4 + 255) / 256, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(patches), w.input.as<uint32_t>(), input_bytes / 4, w.mismatch.as<int>());
      CUDA_CHECK(cudaMemcpyAsync(&changed, w.mismatch.p, sizeof(int), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      if (!changed) {
        CUDA_CHECK(cudaMemcpyAsync(out, w.output.p, output_bytes, cudaMemcpyDeviceToDevice, st));
        return;
      }
    }
    w.valid = false;
    CUDA_CHECK(cudaMemcpyAsync(w.input.p, patches, input_bytes, cudaMemcpyDeviceToDevice, st));
    patches = w.input.as<bf16>();
    out = w.output.as<bf16>();
  }
  auto run = [&] {
    auto& x = w.x;
    auto& xn = w.xn;
    auto& qkv = w.qkv;
    auto& att = w.att;
    auto& f1 = w.f1;
    auto& S = w.S;
    auto& P = w.P;
    auto& posd = w.posd;
    auto& cid = w.cid;
    auto& cwd = w.cwd;
    auto& mh = w.mh;
    bf16* X = x.as<bf16>(); bf16* XN = xn.as<bf16>(); bf16* QKV = qkv.as<bf16>(); bf16* ATT = att.as<bf16>();
    // patch embedding + position embedding
    blas_.gemm_bf16(patches, patch_w_.as<bf16>(), X, N, D, kPatchDim);
    add_bias(X, patch_b_.as<bf16>(), N, D, st);
    add_pos_k<<<N, 256, 0, st>>>(X, pos_.as<bf16>(), cid.as<int32_t>(), cwd.as<float>(), N, D);
    const float scale = 1.f / std::sqrt((float)HD);
    const float scale_log2e = scale * 1.4426950408889634f;
    const bool use_fa = vision_fa_enabled();
    if (!blocks_.empty()) {
      glm::layernorm(X, blocks_[0].n1w.as<bf16>(), blocks_[0].n1b.as<bf16>(), eps_, N, D, XN, st);
    }
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
      const Block& B = blocks_[bi];
      blas_.gemm_bf16(XN, B.qkv_w.as<bf16>(), QKV, N, 3 * D, D);
      add_bias(QKV, B.qkv_b.as<bf16>(), N, 3 * D, st);
      qk_rope_k<<<dim3(N, heads_, 2), HD, 0, st>>>(QKV, heads_, posd.as<int32_t>(), inv_freq_.as<float>());
      if (use_fa) {
        qwen_vit_flash_attn_kernel<<<dim3((N + 63) / 64, heads_), 128, 0, st>>>(QKV, ATT, N, heads_, scale_log2e);
      } else {
        for (int h = 0; h < heads_; ++h) {
          const bf16* Q = QKV + (size_t)h * HD;
          const bf16* K = QKV + (size_t)D + (size_t)h * HD;
          const bf16* V = QKV + (size_t)2 * D + (size_t)h * HD;
          for (int q0 = 0; q0 < N; q0 += qt) {
            const int rows = std::min(qt, N - q0);
            blas_.gemm_bf16_f32out_ld(Q + (size_t)q0 * 3 * D, 3 * D, K, 3 * D, S.as<float>(), N, rows, N, HD);
            if (N <= 4096) softmax_rows_k<16><<<rows, 256, 0, st>>>(S.as<float>(), N, scale, P.as<bf16>());
            else softmax_rows_k<0><<<rows, 256, 0, st>>>(S.as<float>(), N, scale, P.as<bf16>());
            blas_.gemm_bf16_nn_ld(P.as<bf16>(), N, V, 3 * D, ATT + (size_t)q0 * D + (size_t)h * HD, D, rows, HD, N);
          }
        }
      }
      blas_.gemm_bf16_acc(ATT, B.proj_w.as<bf16>(), X, N, D, D);  // x += proj(att)
      add_bias_layernorm(X, B.proj_b.as<bf16>(), B.n2w.as<bf16>(), B.n2b.as<bf16>(), eps_, N, D, XN, st);
      blas_.gemm_bf16(XN, B.fc1_w.as<bf16>(), f1.as<bf16>(), N, inter_, D);
      bias_gelu(f1.as<bf16>(), B.fc1_b.as<bf16>(), N, inter_, true, st);
      blas_.gemm_bf16_acc(f1.as<bf16>(), B.fc2_w.as<bf16>(), X, N, D, inter_);  // x += fc2(…)
      if (bi + 1 < blocks_.size()) {
        const Block& BN = blocks_[bi + 1];
        add_bias_layernorm(X, B.fc2_b.as<bf16>(), BN.n1w.as<bf16>(), BN.n1b.as<bf16>(), eps_, N, D, XN, st);
      } else {
        add_bias_layernorm(X, B.fc2_b.as<bf16>(), mn_w_.as<bf16>(), mn_b_.as<bf16>(), eps_, N, D, XN, st);
      }
    }
    if (blocks_.empty()) {
      glm::layernorm(X, mn_w_.as<bf16>(), mn_b_.as<bf16>(), eps_, N, D, XN, st);
    }
    // merger: LayerNorm already computed into XN above, then each group of 4 consecutive rows (one merge block) is one [4·D] row
    const int MD = 4 * D;
    blas_.gemm_bf16(XN, m1_w_.as<bf16>(), mh.as<bf16>(), NB, MD, MD);
    bias_gelu(mh.as<bf16>(), m1_b_.as<bf16>(), NB, MD, false, st);
    blas_.gemm_bf16(mh.as<bf16>(), m2_w_.as<bf16>(), out, NB, out_, MD);
    add_bias(out, m2_b_.as<bf16>(), NB, out_, st);
  };
  // Capture is expensive for a grid that changes on the next request.
  static const bool graphs = getenv("HIVE_QWEN_VISION_GRAPH") && atoi(getenv("HIVE_QWEN_VISION_GRAPH")) > 0;
  if (graphs && warm && !w.attempted) {
    w.attempted = true;
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    try {
      run();
    } catch (...) {
      cudaStreamEndCapture(st, &graph);
      if (graph) cudaGraphDestroy(graph);
      throw;
    }
    cudaError_t status = cudaStreamEndCapture(st, &graph);
    if (status == cudaSuccess) status = cudaGraphInstantiate(&w.graph, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (status != cudaSuccess) {
      w.graph = nullptr;
      cudaGetLastError();
    }
  }
  if (w.graph) CUDA_CHECK(cudaGraphLaunch(w.graph, st));
  else run();
  if (retain_) CUDA_CHECK(cudaMemcpyAsync(destination, out, output_bytes, cudaMemcpyDeviceToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  w.valid = retain_;
  if (!retain_) discard_workspace();
}

}  // namespace hive::qwen
