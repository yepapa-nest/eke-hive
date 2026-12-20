// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Gated DeltaNet kernels for Qwen3.8-Flash-Next (48 value heads) and Qwen4-35B-A3B (32 value heads) — see hive/qwen/gdn.h for the math contract.
// Adapted from hive/glm/kda.cu (same work split and state layout); instantiated per value-head count HV ∈ {48, 32} so compile-time strides stay constant.
#include "hive/qwen/gdn.h"

#include <algorithm>
#include <cstdlib>

#include "hive/common.h"
#include "hive/qwen/fn_pdl.h"

namespace hive::qwen {
namespace {

constexpr int HK = kGdnKHeads;
constexpr int D = kGdnDim;
constexpr int kKOff = kGdnKWidth;          // k channels start (2048)
constexpr int kVOff = 2 * kGdnKWidth;      // v channels start (4096)
constexpr int kChunk = 2048;               // tokens per internal prefill chunk (bounds the workspace)
constexpr int kSB = 16;                    // tokens per shared-memory stage in the recurrence
constexpr int kGS = 36;                    // padded stride of one ksub group (32 rows + 4) — keeps the 4 groups on distinct banks
constexpr int kRowS = 4 * kGS;             // 144 floats per token for q / k
constexpr int kRecurWarps = 4;             // warps per recurrence block (8 columns each) — 4 column tiles per value head
constexpr float kQScale = 0.08838834764831845f;   // 1/sqrt(128)
constexpr float kL2Eps = 1e-6f;

template <int HV>
struct GdnGeom {
  static constexpr int kVWidth = HV * D;
  static constexpr int kConvCh = 2 * kGdnKWidth + kVWidth;
  static constexpr int kGroup = HV / HK;
  static constexpr int kZOff = kConvCh;
  static constexpr int kBOff = kConvCh + kVWidth;
  static constexpr int kAOff = kBOff + HV;
  static constexpr int kProjWidth = kAOff + HV;
};

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ int perm_row(int r) { return (r & 3) * 32 + (r >> 2); }
__device__ __forceinline__ int perm_row_padded(int r) { return (r & 3) * kGS + (r >> 2); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float conv_silu(const float* w4, float x0, float x1, float x2, float x3) {
  float y = w4[0] * x0;
  y = fmaf(w4[1], x1, y);
  y = fmaf(w4[2], x2, y);
  y = fmaf(w4[3], x3, y);
  return rbf(y / (1.0f + expf(-y)));
}
template <int HV>
__device__ __forceinline__ float conv_in(const bf16* __restrict__ proj, int ld, const float* __restrict__ cs, int tt, int c) {
  return tt >= 0 ? __bfloat162float(proj[(size_t)tt * ld + c]) : cs[(size_t)(tt + 3) * GdnGeom<HV>::kConvCh + c];
}
template <int HV>
__device__ __forceinline__ float conv_at(const float* __restrict__ conv_w, const bf16* __restrict__ proj, int ld, const float* __restrict__ cs,
                                         int t, int c) {
  return conv_silu(conv_w + (size_t)c * 4, conv_in<HV>(proj, ld, cs, t - 3, c), conv_in<HV>(proj, ld, cs, t - 2, c),
                   conv_in<HV>(proj, ld, cs, t - 1, c), conv_in<HV>(proj, ld, cs, t, c));
}

struct PrepK { float qn, kn, kq; };
__device__ __forceinline__ PrepK prep_key(float xq, float xk, float* red) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float sq = xq * xq, sk = xk * xk, qk = xq * xk;
  sq = warp_sum(sq); sk = warp_sum(sk); qk = warp_sum(qk);
  if (warp < 4 && lane == 0) { red[warp] = sq; red[4 + warp] = sk; red[8 + warp] = qk; }
  __syncthreads();
  const float tq = ((red[0] + red[1]) + red[2]) + red[3];
  const float tk = ((red[4] + red[5]) + red[6]) + red[7];
  const float tqk = ((red[8] + red[9]) + red[10]) + red[11];
  __syncthreads();
  const float nq = sqrtf(tq + kL2Eps), nk = sqrtf(tk + kL2Eps);
  PrepK r;
  r.qn = (xq / nq) * kQScale;
  r.kn = xk / nk;
  r.kq = ((tqk / nq) / nk) * kQScale;
  return r;
}
template <int HV>
__device__ __forceinline__ float3 prep_value3(const bf16* __restrict__ row, int h, const float* __restrict__ A_log, const float* __restrict__ dt_bias) {
  const float b = __bfloat162float(row[GdnGeom<HV>::kBOff + h]), a = __bfloat162float(row[GdnGeom<HV>::kAOff + h]);
  const float g = -expf(A_log[h]) * softplusf_(a + dt_bias[h]);
  return make_float3(rbf(sigmoidf_(b)), expf(g), g);
}
template <int HV>
__device__ __forceinline__ float2 prep_value(const bf16* __restrict__ row, int h, const float* __restrict__ A_log, const float* __restrict__ dt_bias) {
  const float3 r = prep_value3<HV>(row, h, A_log, dt_bias);
  return make_float2(r.x, r.y);
}

__device__ __forceinline__ float gdn_step(float (&s)[32], const float* __restrict__ q, const float* __restrict__ k, float v, float beta,
                                          float decay, float kq) {
  float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f, so0 = 0.f, so1 = 0.f, so2 = 0.f, so3 = 0.f;
  float4 ks[8];
#pragma unroll
  for (int j4 = 0; j4 < 8; ++j4) {
    ks[j4] = *reinterpret_cast<const float4*>(k + 4 * j4);
    const float4 q4 = *reinterpret_cast<const float4*>(q + 4 * j4);
    s[4 * j4 + 0] *= decay; s[4 * j4 + 1] *= decay; s[4 * j4 + 2] *= decay; s[4 * j4 + 3] *= decay;
    kv0 = fmaf(s[4 * j4 + 0], ks[j4].x, kv0); so0 = fmaf(s[4 * j4 + 0], q4.x, so0);
    kv1 = fmaf(s[4 * j4 + 1], ks[j4].y, kv1); so1 = fmaf(s[4 * j4 + 1], q4.y, so1);
    kv2 = fmaf(s[4 * j4 + 2], ks[j4].z, kv2); so2 = fmaf(s[4 * j4 + 2], q4.z, so2);
    kv3 = fmaf(s[4 * j4 + 3], ks[j4].w, kv3); so3 = fmaf(s[4 * j4 + 3], q4.w, so3);
  }
  float kv = (kv0 + kv1) + (kv2 + kv3), so = (so0 + so1) + (so2 + so3);
  kv += __shfl_xor_sync(0xffffffffu, kv, 8);
  so += __shfl_xor_sync(0xffffffffu, so, 8);
  kv += __shfl_xor_sync(0xffffffffu, kv, 16);
  so += __shfl_xor_sync(0xffffffffu, so, 16);
  const float delta = (v - kv) * beta;
#pragma unroll
  for (int j4 = 0; j4 < 8; ++j4) {
    s[4 * j4 + 0] = fmaf(ks[j4].x, delta, s[4 * j4 + 0]);
    s[4 * j4 + 1] = fmaf(ks[j4].y, delta, s[4 * j4 + 1]);
    s[4 * j4 + 2] = fmaf(ks[j4].z, delta, s[4 * j4 + 2]);
    s[4 * j4 + 3] = fmaf(ks[j4].w, delta, s[4 * j4 + 3]);
  }
  return fmaf(delta, kq, so);
}

__device__ __forceinline__ void norm_gate_warp(const float (&o)[4], const bf16* __restrict__ z, const bf16* __restrict__ w, float eps,
                                               bf16* __restrict__ out, int lane) {
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) ss = fmaf(o[j], o[j], ss);
  ss = warp_sum(ss);
  const float r = 1.0f / sqrtf(ss * (1.0f / D) + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float y = __bfloat162float(w[lane + 32 * j]) * (o[j] * r);
    out[lane + 32 * j] = __float2bfloat16(y * sigmoidf_(__bfloat162float(z[lane + 32 * j])));
  }
}

// ---- prefill -------------------------------------------------------------------------------------------------------
struct PrefillArgs {
  const float* conv_w; const float* A_log; const float* dt_bias; const bf16* norm_w; float eps;
  const bf16* proj; int ld;
  const float* conv_state; float* state; bf16* out;
  float* qp; float* kp;   // [n][16][128] lane-permuted (recur)
  float* vw;              // [n][HV·128] (recur)
  bf16* qp_b; bf16* kp_b; // [n][16][128] linear bf16 (chunk)
  bf16* vw_b;             // [n][HV·128] V -> U -> V_new bf16 (chunk)
  bf16* W_b;              // [n][HV·128] WY W bf16 (chunk)
  bf16* o_inter_b;        // [n][HV·128] inter-chunk Q@S bf16 (chunk)
  float4* rec;            // [n][HV] (beta, decay/gcum, k·q, log_g)
  bf16* ow;               // [n][HV·128] (recur mode)
  int t0, n;
  int chunk_mode;
};

constexpr int kPrepBlk = 16;

template <int HV>
__global__ void __launch_bounds__(128) gdn_prep_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  __shared__ float red[12];
  const int tl0 = blockIdx.x * kPrepBlk, y = blockIdx.y, i = threadIdx.x;
  const int cnt = min(kPrepBlk, a.n - tl0);
  if (cnt <= 0) return;
  const int t0 = a.t0 + tl0;
  if (y < HK) {
    const int kh = y;
    const int cq = kh * D + i, ck = kKOff + kh * D + i;
    const float* wq = a.conv_w + (size_t)cq * 4;
    const float* wk = a.conv_w + (size_t)ck * 4;
    const float wq0 = wq[0], wq1 = wq[1], wq2 = wq[2], wq3 = wq[3];
    const float wk0 = wk[0], wk1 = wk[1], wk2 = wk[2], wk3 = wk[3];
    float q0 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 3, cq);
    float q1 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 2, cq);
    float q2 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 1, cq);
    float k0 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 3, ck);
    float k1 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 2, ck);
    float k2 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 1, ck);
    for (int dt = 0; dt < cnt; ++dt) {
      const int tl = tl0 + dt, t = t0 + dt;
      const bf16* prow = a.proj + (size_t)t * a.ld;
      const float q3 = __bfloat162float(prow[cq]);
      const float k3 = __bfloat162float(prow[ck]);
      const float yq = fmaf(wq3, q3, fmaf(wq2, q2, fmaf(wq1, q1, wq0 * q0)));
      const float yk = fmaf(wk3, k3, fmaf(wk2, k2, fmaf(wk1, k1, wk0 * k0)));
      const float xq = rbf(yq / (1.0f + expf(-yq)));
      const float xk = rbf(yk / (1.0f + expf(-yk)));
      q0 = q1; q1 = q2; q2 = q3;
      k0 = k1; k1 = k2; k2 = k3;
      const PrepK r = prep_key(xq, xk, red);
      const size_t base = ((size_t)tl * HK + kh) * D;
      if (a.chunk_mode) {
        a.qp_b[base + i] = __float2bfloat16(r.qn);
        a.kp_b[base + i] = __float2bfloat16(r.kn);
      } else {
        a.qp[base + perm_row(i)] = r.qn;
        a.kp[base + perm_row(i)] = r.kn;
      }
      if (i < G::kGroup) a.rec[(size_t)tl * HV + kh * G::kGroup + i].z = r.kq;
    }
  } else {
    const int h = y - HK;
    const int cv = kVOff + h * D + i;
    const float* wv = a.conv_w + (size_t)cv * 4;
    const float wv0 = wv[0], wv1 = wv[1], wv2 = wv[2], wv3 = wv[3];
    float v0 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 3, cv);
    float v1 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 2, cv);
    float v2 = conv_in<HV>(a.proj, a.ld, a.conv_state, t0 - 1, cv);
    for (int dt = 0; dt < cnt; ++dt) {
      const int tl = tl0 + dt, t = t0 + dt;
      const bf16* prow = a.proj + (size_t)t * a.ld;
      const float v3 = __bfloat162float(prow[cv]);
      const float yv = fmaf(wv3, v3, fmaf(wv2, v2, fmaf(wv1, v1, wv0 * v0)));
      const float xv = rbf(yv / (1.0f + expf(-yv)));
      v0 = v1; v1 = v2; v2 = v3;
      if (a.chunk_mode) a.vw_b[(size_t)tl * G::kVWidth + h * D + i] = __float2bfloat16(xv);
      else a.vw[(size_t)tl * G::kVWidth + h * D + i] = xv;
      if (i == 0) {
        const float3 bd = prep_value3<HV>(prow, h, a.A_log, a.dt_bias);
        float4& r = a.rec[(size_t)tl * HV + h];
        r.x = bd.x; r.y = bd.y; r.w = bd.z;
      }
    }
  }
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int WARPS>
struct RecurSmem {
  static constexpr int kCols = 8 * WARPS;
  static constexpr int kStageFloats = kSB * (2 * kRowS + kCols + 4);
  static constexpr size_t kOutBytes = (size_t)kSB * kCols * sizeof(bf16);
  static constexpr size_t kBytes = 2 * (size_t)kStageFloats * sizeof(float) + kOutBytes;
};

template <int HV, int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 2) gdn_recur_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  constexpr int kCols = 8 * WARPS;
  constexpr int kStage = RecurSmem<WARPS>::kStageFloats;
  extern __shared__ __align__(16) float sm[];
  bf16* sm_out = reinterpret_cast<bf16*>(sm + 2 * (size_t)kStage);
  const int h = blockIdx.y, kh = h / G::kGroup, tile = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ksub = lane >> 3, colw = warp * 8 + (lane & 7), col = tile * kCols + colw;
  float* st = a.state + (size_t)h * D * D;

  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = st[(size_t)(ksub + 4 * j) * D + col];

  auto issue = [&](int b, int buf) {
    float* base = sm + (size_t)buf * kStage;
    const int tb = b * kSB, cnt = min(kSB, a.n - tb);
    for (int idx = tid; idx < cnt * 64; idx += 32 * WARPS) {
      const int tok = idx / 64, rem = idx % 64, arr = rem >> 5, g = (rem >> 3) & 3, ch = rem & 7;
      const float* src = (arr == 0 ? a.qp : a.kp) + ((size_t)(tb + tok) * HK + kh) * D + g * 32 + ch * 4;
      float* dst = base + (size_t)arr * kSB * kRowS + tok * kRowS + g * kGS + ch * 4;
      cp_async16(dst, src);
    }
    constexpr int vch = kCols / 4;
    for (int idx = tid; idx < cnt * vch; idx += 32 * WARPS) {
      const int tok = idx / vch, ch = idx % vch;
      cp_async16(base + 2 * kSB * kRowS + tok * kCols + ch * 4, a.vw + (size_t)(tb + tok) * G::kVWidth + h * D + tile * kCols + ch * 4);
    }
    for (int idx = tid; idx < cnt; idx += 32 * WARPS)
      cp_async16(base + 2 * kSB * kRowS + kSB * kCols + 4 * idx, a.rec + (size_t)(tb + idx) * HV + h);
  };

  const int nb = (a.n + kSB - 1) / kSB;
  issue(0, 0);
  cp_async_commit();
  for (int b = 0; b < nb; ++b) {
    if (b + 1 < nb) issue(b + 1, (b + 1) & 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    const float* base = sm + (size_t)(b & 1) * kStage;
    const int tb = b * kSB, cnt = min(kSB, a.n - tb);
    for (int tok = 0; tok < cnt; ++tok) {
      const float* q = base + tok * kRowS + ksub * kGS;
      const float* k = q + kSB * kRowS;
      const float v = base[2 * kSB * kRowS + tok * kCols + colw];
      const float4 r = *reinterpret_cast<const float4*>(base + 2 * kSB * kRowS + kSB * kCols + 4 * tok);
      const float o = gdn_step(s, q, k, v, r.x, r.y, r.z);
      if (ksub == 0) sm_out[tok * kCols + colw] = __float2bfloat16(o);
    }
    __syncthreads();
    // Coalesced 16-byte (8 bf16) stores of sm_out[cnt][kCols] -> a.ow (bit-identical, eliminates 2B strided stores).
    // The sync above protects sm[b&1] before the next iteration's issue() and makes sm_out visible; the next iteration's
    // sync after cp_async_wait<1>() completes these stores before sm_out is overwritten.
    constexpr int och = kCols / 8;
    for (int idx = tid; idx < cnt * och; idx += 32 * WARPS) {
      const int tok = idx / och, ch = idx % och;
      *reinterpret_cast<uint4*>(a.ow + (size_t)(tb + tok) * G::kVWidth + h * D + tile * kCols + ch * 8) =
          *reinterpret_cast<const uint4*>(sm_out + tok * kCols + ch * 8);
    }
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) st[(size_t)(ksub + 4 * j) * D + col] = s[j];
}


// ---- 3-Stage Parallel Chunkwise Gated DeltaNet Prefill (WY C=64, BF16 Tensor Core MMA + FP32 state/inv) ----------
constexpr int kGC = 64;
constexpr int kGD_B = 136;   // 128 + 8 bf16 padding (16-byte aligned, bank-conflict-free)
constexpr int kGM_B = 72;    // 64 + 8 bf16 padding
constexpr int kGM_F = 68;    // 64 + 4 float padding

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned pack_bf2_g(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&v);
}

// BF16 GEMM NT: C_f32[M, N] = A_bf16[M, K] @ B_bf16[N, K]^T   (both A and B stored row-major with K contiguous!)
template <int M, int N, int K, int LDA, int LDB, int LDC, int NW = 8, int MODE = 0>
// MODE 0: C=AB, MODE 1: C=-AB, MODE 2: C+=AB, MODE 3: C-=AB
__device__ __forceinline__ void smem_bf_gemm_nt_f(const bf16* A, const bf16* B, float* C, int warp, int lane) {
  constexpr int MT = M / 16, NT = N / 8, TILES = MT * NT;
  const int g = lane >> 2, t = lane & 3;
  for (int ti = warp; ti < TILES; ti += NW) {
    const int mt = ti / NT, nt = ti % NT;
    const int m0 = mt * 16, n0 = nt * 8;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
      const unsigned a0 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t);
      const unsigned a1 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t);
      const unsigned a2 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t + 8);
      const unsigned a3 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t + 8);
      const unsigned b0 = *reinterpret_cast<const unsigned*>(B + (n0 + g) * LDB + k0 + 2 * t);
      const unsigned b1 = *reinterpret_cast<const unsigned*>(B + (n0 + g) * LDB + k0 + 2 * t + 8);
      mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
    }
    const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
    if constexpr (MODE == 0) {
      C[r0 * LDC + c0] = c[0]; C[r0 * LDC + c0 + 1] = c[1];
      C[r1 * LDC + c0] = c[2]; C[r1 * LDC + c0 + 1] = c[3];
    } else if constexpr (MODE == 1) {
      C[r0 * LDC + c0] = -c[0]; C[r0 * LDC + c0 + 1] = -c[1];
      C[r1 * LDC + c0] = -c[2]; C[r1 * LDC + c0 + 1] = -c[3];
    } else if constexpr (MODE == 2) {
      C[r0 * LDC + c0] += c[0]; C[r0 * LDC + c0 + 1] += c[1];
      C[r1 * LDC + c0] += c[2]; C[r1 * LDC + c0 + 1] += c[3];
    } else {
      C[r0 * LDC + c0] -= c[0]; C[r0 * LDC + c0 + 1] -= c[1];
      C[r1 * LDC + c0] -= c[2]; C[r1 * LDC + c0 + 1] -= c[3];
    }
  }
}

// BF16 GEMM NT accumulating into FP32 C with decay: C = beta_c * C + A[M,K] @ B[N,K]^T
template <int M, int N, int K, int LDA, int LDB, int LDC, int NW = 4>
__device__ __forceinline__ void smem_bf_gemm_nt_accum_f(const bf16* A, const bf16* B, float* C, int warp, int lane, float beta_c) {
  constexpr int MT = M / 16, NT = N / 8, TILES = MT * NT;
  const int g = lane >> 2, t = lane & 3;
  for (int ti = warp; ti < TILES; ti += NW) {
    const int mt = ti / NT, nt = ti % NT;
    const int m0 = mt * 16, n0 = nt * 8;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
      const unsigned a0 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t);
      const unsigned a1 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t);
      const unsigned a2 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t + 8);
      const unsigned a3 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t + 8);
      const unsigned b0 = *reinterpret_cast<const unsigned*>(B + (n0 + g) * LDB + k0 + 2 * t);
      const unsigned b1 = *reinterpret_cast<const unsigned*>(B + (n0 + g) * LDB + k0 + 2 * t + 8);
      mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
    }
    const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
    C[r0 * LDC + c0] = fmaf(beta_c, C[r0 * LDC + c0], c[0]);
    C[r0 * LDC + c0 + 1] = fmaf(beta_c, C[r0 * LDC + c0 + 1], c[1]);
    C[r1 * LDC + c0] = fmaf(beta_c, C[r1 * LDC + c0], c[2]);
    C[r1 * LDC + c0 + 1] = fmaf(beta_c, C[r1 * LDC + c0 + 1], c[3]);
  }
}

// BF16 GEMM NT storing bf16 directly to global (with optional row scale)
template <int M, int N, int K, int LDA, int LDB, int NW = 8, bool ROW_SCALE = false>
__device__ __forceinline__ void smem_bf_gemm_nt_gstore(const bf16* A, const bf16* B, bf16* Gdst, size_t gld, int cnt,
                                                       const float* rscale, int warp, int lane) {
  constexpr int MT = M / 16, NT = N / 8, TILES = MT * NT;
  const int g = lane >> 2, t = lane & 3;
  for (int ti = warp; ti < TILES; ti += NW) {
    const int mt = ti / NT, nt = ti % NT;
    const int m0 = mt * 16, n0 = nt * 8;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
      const unsigned a0 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t);
      const unsigned a1 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t);
      const unsigned a2 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t + 8);
      const unsigned a3 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t + 8);
      const unsigned b0 = *reinterpret_cast<const unsigned*>(B + (n0 + g) * LDB + k0 + 2 * t);
      const unsigned b1 = *reinterpret_cast<const unsigned*>(B + (n0 + g) * LDB + k0 + 2 * t + 8);
      mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
    }
    const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
    if (r0 < cnt) {
      const float s0 = ROW_SCALE ? rscale[r0] : 1.f;
      *reinterpret_cast<unsigned*>(Gdst + (size_t)r0 * gld + c0) = pack_bf2_g(c[0] * s0, c[1] * s0);
    }
    if (r1 < cnt) {
      const float s1 = ROW_SCALE ? rscale[r1] : 1.f;
      *reinterpret_cast<unsigned*>(Gdst + (size_t)r1 * gld + c0) = pack_bf2_g(c[2] * s1, c[3] * s1);
    }
  }
}

// BF16 GEMM NN (B stored row-major [K, N], packed on the fly): C_bf16/f32 = A[M,K] @ B[K,N]
template <int M, int N, int K, int LDA, int LDB, int NW = 8>
__device__ __forceinline__ void smem_bf_gemm_nn_gstore(const bf16* A, const bf16* B, bf16* Gdst, size_t gld, int cnt, int warp, int lane) {
  constexpr int MT = M / 16, NT = N / 8, TILES = MT * NT;
  const int g = lane >> 2, t = lane & 3;
  for (int ti = warp; ti < TILES; ti += NW) {
    const int mt = ti / NT, nt = ti % NT;
    const int m0 = mt * 16, n0 = nt * 8;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
      const unsigned a0 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t);
      const unsigned a1 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t);
      const unsigned a2 = *reinterpret_cast<const unsigned*>(A + (m0 + g) * LDA + k0 + 2 * t + 8);
      const unsigned a3 = *reinterpret_cast<const unsigned*>(A + (m0 + g + 8) * LDA + k0 + 2 * t + 8);
      const uint16_t b00 = *reinterpret_cast<const uint16_t*>(B + (k0 + 2 * t) * LDB + n0 + g);
      const uint16_t b01 = *reinterpret_cast<const uint16_t*>(B + (k0 + 2 * t + 1) * LDB + n0 + g);
      const uint16_t b10 = *reinterpret_cast<const uint16_t*>(B + (k0 + 2 * t + 8) * LDB + n0 + g);
      const uint16_t b11 = *reinterpret_cast<const uint16_t*>(B + (k0 + 2 * t + 9) * LDB + n0 + g);
      const unsigned b0 = (unsigned)b00 | ((unsigned)b01 << 16);
      const unsigned b1 = (unsigned)b10 | ((unsigned)b11 << 16);
      mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
    }
    const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
    if (r0 < cnt) *reinterpret_cast<unsigned*>(Gdst + (size_t)r0 * gld + c0) = pack_bf2_g(c[0], c[1]);
    if (r1 < cnt) *reinterpret_cast<unsigned*>(Gdst + (size_t)r1 * gld + c0) = pack_bf2_g(c[2], c[3]);
  }
}

// FP32 exact lower-triangular 32x32 / 16x16 multiply helper for T = (I+L)^{-1} (tiny, stays in FP32!)
template <int M, int N, int K, int LDA, int LDB, int LDC, int NW, bool NEG>
__device__ __forceinline__ void smem_f32_gemm_nn(const float* A, const float* B, float* C, int tid, int nthr) {
  for (int idx = tid; idx < M * N; idx += nthr) {
    const int i = idx / N, j = idx % N;
    float s = 0.f;
#pragma unroll 4
    for (int k = 0; k < K; ++k) s = fmaf(A[i * LDA + k], B[k * LDB + j], s);
    C[i * LDC + j] = NEG ? -s : s;
  }
}

// ---- Stage 1: Parallel WY Transform (C=64, 256 threads, ~45.8 KB smem -> 2 blocks/SM!) ----------------------------
struct WySmem {
  bf16 K[kGC][kGD_B];     // 17,408 B
  float M[kGC][kGM_F];    // 17,408 B (KK -> L -> T in full FP32!)
  bf16 T_b[kGC][kGM_B];   //  9,216 B (T or T_scaled in bf16; also holds Tmp for 32x32 inv via alias)
  float Tmp[32][36];      //  4,608 B (FP32 scratch for 16x16 & 32x32 inv merge)
  float beta[kGC];
  float gcum[kGC];
};
// Total WySmem: 17408 + 17408 + 9216 + 4608 + 512 = 49,152 B (48 KB -> 2 blocks/SM on Blackwell!)

template <int HV>
__global__ void __launch_bounds__(256, 2) gdn_chunk_wy_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  WySmem& sm = *reinterpret_cast<WySmem*>(sm_raw);
  const int cb = blockIdx.x, h = blockIdx.y, kh = h / G::kGroup;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tb = cb * kGC;
  const int cnt = min(kGC, a.n - tb);

  // 1. Coalesced uint4 (8 bf16) load of K[64, 128]
  for (int idx = tid; idx < kGC * 16; idx += 256) {
    const int i = idx >> 4, d8 = (idx & 15) * 8;
    if (i < cnt) {
      *reinterpret_cast<uint4*>(&sm.K[i][d8]) = *reinterpret_cast<const uint4*>(a.kp_b + ((size_t)(tb + i) * HK + kh) * D + d8);
    } else {
      *reinterpret_cast<uint4*>(&sm.K[i][d8]) = make_uint4(0, 0, 0, 0);
    }
  }
  if (warp < 2) {
    const int i = warp * 32 + lane;
    const float4 rv = i < cnt ? a.rec[(size_t)(tb + i) * HV + h] : make_float4(0.f, 1.f, 0.f, 0.f);
    sm.beta[i] = i < cnt ? rv.x : 0.f;
    float gi = i < cnt ? rv.w : 0.f;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, gi, o);
      if (lane >= o) gi += prev;
    }
    sm.gcum[i] = gi;
  }
  __syncthreads();
  if (warp == 1) sm.gcum[32 + lane] += sm.gcum[31];
  __syncthreads();
  if (tid < cnt) a.rec[(size_t)(tb + tid) * HV + h].y = sm.gcum[tid];

  // 2. KK[64, 64] = K @ K^T (BF16 MMA -> FP32 sm.M) -> strictly lower L
  smem_bf_gemm_nt_f<kGC, kGC, D, kGD_B, kGD_B, kGM_F, 8, 0>(&sm.K[0][0], &sm.K[0][0], &sm.M[0][0], warp, lane);
  __syncthreads();
  for (int idx = tid; idx < kGC * kGC; idx += 256) {
    const int i = idx >> 6, j = idx & 63;
    sm.M[i][j] = (i > j && i < cnt) ? (sm.beta[i] * expf(sm.gcum[i] - sm.gcum[j]) * sm.M[i][j]) : 0.f;
  }
  __syncthreads();

  // 3. Exact FP32 Blockwise Lower-Triangular Inversion T = (I + L)^{-1} (64x64)
  if (warp < 4 && lane < 16) {
    const int b = warp * 16, j = lane;
    sm.M[b + 0][b + j] = (j == 0) ? 1.f : 0.f;
    __syncwarp(0xffffu);
    for (int i = 1; i < 16; ++i) {
      float val;
      if (j < i) {
        float sum = 0.f;
        for (int k = j; k < i; ++k) sum = fmaf(sm.M[b + i][b + k], sm.M[b + k][b + j], sum);
        val = -sum;
      } else val = (j == i) ? 1.f : 0.f;
      __syncwarp(0xffffu);
      sm.M[b + i][b + j] = val;
      __syncwarp(0xffffu);
    }
  }
  __syncthreads();
  // Merge two 16x16 pairs in parallel (all 256 threads: 0..127 -> T10, 128..255 -> T32)
  if (tid < 128) smem_f32_gemm_nn<16, 16, 16, kGM_F, kGM_F, 36, 128, false>(&sm.M[16][16], &sm.M[16][0], &sm.Tmp[0][0], tid, 128);
  else smem_f32_gemm_nn<16, 16, 16, kGM_F, kGM_F, 36, 128, false>(&sm.M[48][48], &sm.M[48][32], &sm.Tmp[16][0], tid - 128, 128);
  __syncthreads();
  if (tid < 128) smem_f32_gemm_nn<16, 16, 16, 36, kGM_F, kGM_F, 128, true>(&sm.Tmp[0][0], &sm.M[0][0], &sm.M[16][0], tid, 128);
  else smem_f32_gemm_nn<16, 16, 16, 36, kGM_F, kGM_F, 128, true>(&sm.Tmp[16][0], &sm.M[32][32], &sm.M[48][32], tid - 128, 128);
  __syncthreads();
  // Merge two 32x32 blocks (all 256 threads)
  smem_f32_gemm_nn<32, 32, 32, kGM_F, kGM_F, 36, 256, false>(&sm.M[32][32], &sm.M[32][0], &sm.Tmp[0][0], tid, 256);
  __syncthreads();
  smem_f32_gemm_nn<32, 32, 32, 36, kGM_F, kGM_F, 256, true>(&sm.Tmp[0][0], &sm.M[0][0], &sm.M[32][0], tid, 256);
  __syncthreads();

  // 4. W[64, 128] = (T * diag(beta * exp(G))) @ K -> straight to a.W_b (K is already in sm.K!)
  for (int idx = tid; idx < kGC * kGC; idx += 256) {
    const int i = idx >> 6, k = idx & 63;
    sm.T_b[i][k] = __float2bfloat16(sm.M[i][k] * sm.beta[k] * expf(sm.gcum[k]));
  }
  __syncthreads();
  smem_bf_gemm_nn_gstore<kGC, D, kGC, kGM_B, kGD_B, 8>(&sm.T_b[0][0], &sm.K[0][0],
                                                      a.W_b + (size_t)tb * G::kVWidth + h * D, G::kVWidth, cnt, warp, lane);
  __syncthreads();

  // 5. U[64, 128] = (T * diag(beta)) @ V -> reuse sm.K for V[64, 128]!
  for (int idx = tid; idx < kGC * kGC; idx += 256) {
    const int i = idx >> 6, k = idx & 63;
    sm.T_b[i][k] = __float2bfloat16(sm.M[i][k] * sm.beta[k]);
  }
  for (int idx = tid; idx < kGC * 16; idx += 256) {
    const int i = idx >> 4, d8 = (idx & 15) * 8;
    if (i < cnt) {
      *reinterpret_cast<uint4*>(&sm.K[i][d8]) = *reinterpret_cast<const uint4*>(a.vw_b + (size_t)(tb + i) * G::kVWidth + h * D + d8);
    } else {
      *reinterpret_cast<uint4*>(&sm.K[i][d8]) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();
  smem_bf_gemm_nn_gstore<kGC, D, kGC, kGM_B, kGD_B, 8>(&sm.T_b[0][0], &sm.K[0][0],
                                                      a.vw_b + (size_t)tb * G::kVWidth + h * D, G::kVWidth, cnt, warp, lane);
}

// ---- Stage 2: Inter-Chunk State Scan (grid=[D/32, HV]=128 blk, 256 thr=8 warps, cp.async double-buffered A) -----
constexpr int kG32_F = 36;   // 32 + 4 float padding

// Register-scaled TN BF16 MMA into FP32 C: C[M, N] = beta_c * C[M, N] + (diag(rscale) A[K, M])^T @ B_t[N, K]^T
template <int M, int N, int K, int LDA, int LDB, int LDC, int NW = 8>
__device__ __forceinline__ void smem_bf_gemm_tn_scaled_accum_f(const bf16* A, const bf16* Bt, const float* rscale, float* C,
                                                               int warp, int lane, float beta_c) {
  constexpr int MT = M / 16, NT = N / 8, TILES = MT * NT;
  const int g = lane >> 2, t = lane & 3;
  for (int ti = warp; ti < TILES; ti += NW) {
    const int mt = ti / NT, nt = ti % NT;
    const int m0 = mt * 16, n0 = nt * 8;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
      const int k_a0 = k0 + 2 * t, k_a1 = k0 + 2 * t + 1;
      const int k_b0 = k0 + 2 * t + 8, k_b1 = k0 + 2 * t + 9;
      const float sa0 = rscale[k_a0], sa1 = rscale[k_a1], sb0 = rscale[k_b0], sb1 = rscale[k_b1];
      const unsigned a0 = pack_bf2_g(__bfloat162float(A[k_a0 * LDA + m0 + g]) * sa0, __bfloat162float(A[k_a1 * LDA + m0 + g]) * sa1);
      const unsigned a1 = pack_bf2_g(__bfloat162float(A[k_a0 * LDA + m0 + g + 8]) * sa0, __bfloat162float(A[k_a1 * LDA + m0 + g + 8]) * sa1);
      const unsigned a2 = pack_bf2_g(__bfloat162float(A[k_b0 * LDA + m0 + g]) * sb0, __bfloat162float(A[k_b1 * LDA + m0 + g]) * sb1);
      const unsigned a3 = pack_bf2_g(__bfloat162float(A[k_b0 * LDA + m0 + g + 8]) * sb0, __bfloat162float(A[k_b1 * LDA + m0 + g + 8]) * sb1);
      const unsigned b0 = *reinterpret_cast<const unsigned*>(Bt + (n0 + g) * LDB + k0 + 2 * t);
      const unsigned b1 = *reinterpret_cast<const unsigned*>(Bt + (n0 + g) * LDB + k0 + 2 * t + 8);
      mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
    }
    const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
    C[r0 * LDC + c0] = fmaf(beta_c, C[r0 * LDC + c0], c[0]);
    C[r0 * LDC + c0 + 1] = fmaf(beta_c, C[r0 * LDC + c0 + 1], c[1]);
    C[r1 * LDC + c0] = fmaf(beta_c, C[r1 * LDC + c0], c[2]);
    C[r1 * LDC + c0 + 1] = fmaf(beta_c, C[r1 * LDC + c0 + 1], c[3]);
  }
}

struct StateSmem {
  bf16 A[2][kGC][kGD_B];   // 34,816 B (double-buffered W, Q, K via cp.async!)
  float S[D][kG32_F];      // 18,432 B (FP32 state [128, 32])
  bf16 St[32][kGD_B];      //  8,704 B (S^T[32, 128] bf16)
  float V[kGC][kG32_F];    //  9,216 B (U -> V_new FP32)
  bf16 Vt[32][kGM_B];      //  4,608 B (V_new^T[32, 64] bf16)
  float gcum[kGC];         //    256 B
  float exp_g[kGC];        //    256 B
  float exp_glast[kGC];    //    256 B
};
// Total StateSmem: ~76.5 KB

template <int HV>
__global__ void __launch_bounds__(256, 1) gdn_chunk_state_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  StateSmem& sm = *reinterpret_cast<StateSmem*>(sm_raw);
  const int tile = blockIdx.x, h = blockIdx.y, kh = h / G::kGroup;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int col0 = tile * 32;
  float* st = a.state + (size_t)h * D * D;

  for (int idx = tid; idx < D * 8; idx += 256) {
    const int r = idx >> 3, c4 = (idx & 7) * 4;
    *reinterpret_cast<float4*>(&sm.S[r][c4]) = *reinterpret_cast<const float4*>(st + (size_t)r * D + col0 + c4);
  }
  __syncthreads();

  auto issue_A = [&](int buf, const bf16* src_base, size_t stride, int cnt) {
    // 64 * 16 = 1024 chunks of 16B -> 4 per thread
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = tid + p * 256;
      const int i = idx >> 4, d8 = (idx & 15) * 8;
      if (i < cnt) cp_async16(&sm.A[buf][i][d8], src_base + (size_t)i * stride + d8);
      else *reinterpret_cast<uint4*>(&sm.A[buf][i][d8]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit();
  };

  const int nchunks = (a.n + kGC - 1) / kGC;
  // Pre-issue W[0] into A[0]
  issue_A(0, a.W_b + h * D, G::kVWidth, min(kGC, a.n));

  for (int cb = 0; cb < nchunks; ++cb) {
    const int tb = cb * kGC;
    const int cnt = min(kGC, a.n - tb);
    const int sW = (3 * cb) & 1;
    const int sQ = (3 * cb + 1) & 1;
    const int sK = (3 * cb + 2) & 1;

    // 1. Issue Q[cb] into A[sQ] while waiting for W[cb] in A[sW]; also prepare St, U, gcum
    issue_A(sQ, a.qp_b + ((size_t)tb * HK + kh) * D, (size_t)HK * D, cnt);
    for (int idx = tid; idx < D * 32; idx += 256) {
      const int r = idx >> 5, c = idx & 31;
      sm.St[c][r] = __float2bfloat16(sm.S[r][c]);
    }
    for (int idx = tid; idx < kGC * 4; idx += 256) {
      const int i = idx >> 2, c8 = (idx & 3) * 8;
      if (i < cnt) {
        const uint4 u8 = *reinterpret_cast<const uint4*>(a.vw_b + (size_t)(tb + i) * G::kVWidth + h * D + col0 + c8);
        const bf16* p = reinterpret_cast<const bf16*>(&u8);
#pragma unroll
        for (int k = 0; k < 8; ++k) sm.V[i][c8 + k] = __bfloat162float(p[k]);
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sm.V[i][c8 + k] = 0.f;
      }
    }
    if (tid < kGC) {
      const float gc = tid < cnt ? a.rec[(size_t)(tb + tid) * HV + h].y : 0.f;
      sm.gcum[tid] = gc;
      sm.exp_g[tid] = tid < cnt ? __expf(gc) : 0.f;
    }
    cp_async_wait<1>();
    __syncthreads();
    const float g_last = sm.gcum[cnt - 1];
    if (tid < kGC) sm.exp_glast[tid] = tid < cnt ? __expf(g_last - sm.gcum[tid]) : 0.f;

    // 2. V_new[64, 32] = U - W @ S
    smem_bf_gemm_nt_f<kGC, 32, D, kGD_B, kGD_B, kG32_F, 8, 3>(&sm.A[sW][0][0], &sm.St[0][0], &sm.V[0][0], warp, lane);
    __syncthreads();

    // 3. Issue K[cb] into A[sK] (== sW, now free!) while storing V_new to global & sm.Vt
    issue_A(sK, a.kp_b + ((size_t)tb * HK + kh) * D, (size_t)HK * D, cnt);
    for (int idx = tid; idx < kGC * 4; idx += 256) {
      const int i = idx >> 2, c8 = (idx & 3) * 8;
      uint4 v8;
      bf16* vp = reinterpret_cast<bf16*>(&v8);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const bf16 bv = i < cnt ? __float2bfloat16(sm.V[i][c8 + k]) : __float2bfloat16(0.f);
        vp[k] = bv;
        sm.Vt[c8 + k][i] = bv;
      }
      if (i < cnt) *reinterpret_cast<uint4*>(a.vw_b + (size_t)(tb + i) * G::kVWidth + h * D + col0 + c8) = v8;
    }
    cp_async_wait<1>();   // wait for Q[cb] in A[sQ]
    __syncthreads();

    // 4. O_inter = diag(exp(G)) * (Q @ S) straight to global a.o_inter_b
    smem_bf_gemm_nt_gstore<kGC, 32, D, kGD_B, kGD_B, 8, true>(&sm.A[sQ][0][0], &sm.St[0][0],
                                                              a.o_inter_b + (size_t)tb * G::kVWidth + h * D + col0, G::kVWidth, cnt, sm.exp_g, warp, lane);
    __syncthreads();

    // 5. Issue W[cb+1] into A[sQ] (now free!) while waiting for K[cb] in A[sK]
    if (cb + 1 < nchunks) {
      const int tb1 = (cb + 1) * kGC;
      issue_A(sQ, a.W_b + (size_t)tb1 * G::kVWidth + h * D, G::kVWidth, min(kGC, a.n - tb1));
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    // 6. S = exp(G_last) * S + K_decay^T @ V_new directly from A[sK] and sm.Vt (no Kt transpose!)
    smem_bf_gemm_tn_scaled_accum_f<D, 32, kGC, kGD_B, kGM_B, kG32_F, 8>(&sm.A[sK][0][0], &sm.Vt[0][0], sm.exp_glast, &sm.S[0][0], warp, lane, __expf(g_last));
    __syncthreads();
  }

  for (int idx = tid; idx < D * 8; idx += 256) {
    const int r = idx >> 3, c4 = (idx & 7) * 4;
    *reinterpret_cast<float4*>(st + (size_t)r * D + col0 + c4) = *reinterpret_cast<const float4*>(&sm.S[r][c4]);
  }
}

// ---- Stage 2 v2: Split-8 Register-Resident Inter-Chunk State Scan (grid=[D/16, HV]=256 CTAs, 256 thr, ~42.2 KB -> 2 blk/SM!) ----
struct StateSmemV2 {
  bf16 A[2][kGC][kGD_B];   // 34,816 B (double-buffered W, Q, K via cp.async)
  bf16 St[16][kGD_B];      //  4,352 B (S^T[16, 128] bf16)
  bf16 Vt[16][kGM_B];      //  2,304 B ((exp(g_last - g) * V_new)^T [16, 64] bf16)
  float gcum[kGC];         //    256 B
  float exp_g[kGC];        //    256 B
  float exp_glast[kGC];    //    256 B
};  // Total ~42.2 KB (2 blocks/SM on SM120, 256 CTAs saturating all 188 SMs)

template <int HV>
__global__ void __launch_bounds__(256, 2) gdn_chunk_state_v2_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  StateSmemV2& sm = *reinterpret_cast<StateSmemV2*>(sm_raw);
  const int tile = blockIdx.x, h = blockIdx.y, kh = h / G::kGroup;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int col0 = tile * 16;
  float* st = a.state + (size_t)h * D * D;

  // Each warp owns a 16x16 slice of FP32 state S[warp*16..warp*16+15, col0..col0+15] in registers
  // matching mma.m16n8k16 accumulator layout (nt=0: cols 0..7, nt=1: cols 8..15).
  float s_reg[2][4];
  const int sr0 = warp * 16 + g;
  const int sr1 = sr0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int sc0 = col0 + nt * 8 + 2 * t;
    s_reg[nt][0] = st[(size_t)sr0 * D + sc0];
    s_reg[nt][1] = st[(size_t)sr0 * D + sc0 + 1];
    s_reg[nt][2] = st[(size_t)sr1 * D + sc0];
    s_reg[nt][3] = st[(size_t)sr1 * D + sc0 + 1];
  }

  auto issue_A = [&](int buf, const bf16* src_base, size_t stride, int cnt) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = tid + p * 256;
      const int i = idx >> 4, d8 = (idx & 15) * 8;
      if (i < cnt) cp_async16(&sm.A[buf][i][d8], src_base + (size_t)i * stride + d8);
      else *reinterpret_cast<uint4*>(&sm.A[buf][i][d8]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit();
  };

  const int nchunks = (a.n + kGC - 1) / kGC;
  issue_A(0, a.W_b + h * D, G::kVWidth, min(kGC, a.n));

  for (int cb = 0; cb < nchunks; ++cb) {
    const int tb = cb * kGC;
    const int cnt = min(kGC, a.n - tb);
    const int sW = (3 * cb) & 1;
    const int sQ = (3 * cb + 1) & 1;
    const int sK = (3 * cb + 2) & 1;

    // 1. Issue Q[cb] into A[sQ] while staging FP32 s_reg -> BF16 sm.St[16][128] and gcum
    issue_A(sQ, a.qp_b + ((size_t)tb * HK + kh) * D, (size_t)HK * D, cnt);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = nt * 8 + 2 * t;
      sm.St[c0][sr0] = __float2bfloat16(s_reg[nt][0]);
      sm.St[c0 + 1][sr0] = __float2bfloat16(s_reg[nt][1]);
      sm.St[c0][sr1] = __float2bfloat16(s_reg[nt][2]);
      sm.St[c0 + 1][sr1] = __float2bfloat16(s_reg[nt][3]);
    }
    if (tid < kGC) {
      const float gc = tid < cnt ? a.rec[(size_t)(tb + tid) * HV + h].y : 0.f;
      sm.gcum[tid] = gc;
      sm.exp_g[tid] = tid < cnt ? __expf(gc) : 0.f;
    }
    cp_async_wait<1>();
    __syncthreads();
    const float g_last = sm.gcum[cnt - 1];
    if (tid < kGC) sm.exp_glast[tid] = tid < cnt ? __expf(g_last - sm.gcum[tid]) : 0.f;
    __syncthreads();

    // 2. V_new[64, 16] = U - W[64, 128] @ St[16, 128]^T: 8 warps = 4 (M=16) x 2 (N=8) tiles
    {
      const int mt = warp >> 1, nt = warp & 1;
      const int m0 = mt * 16, n0 = nt * 8;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const bf16* Aw = &sm.A[sW][0][0];
      const bf16* Stp = &sm.St[0][0];
#pragma unroll
      for (int k0 = 0; k0 < D; k0 += 16) {
        const unsigned a0 = *reinterpret_cast<const unsigned*>(Aw + (m0 + g) * kGD_B + k0 + 2 * t);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(Aw + (m0 + g + 8) * kGD_B + k0 + 2 * t);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(Aw + (m0 + g) * kGD_B + k0 + 2 * t + 8);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(Aw + (m0 + g + 8) * kGD_B + k0 + 2 * t + 8);
        const unsigned b0 = *reinterpret_cast<const unsigned*>(Stp + (n0 + g) * kGD_B + k0 + 2 * t);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(Stp + (n0 + g) * kGD_B + k0 + 2 * t + 8);
        mma_bf16_16816(d, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
      bf16* vbase = a.vw_b + (size_t)tb * G::kVWidth + h * D + col0;
      const float dec0 = sm.exp_glast[r0], dec1 = sm.exp_glast[r1];
      if (r0 < cnt) {
        const bf16* ur0 = vbase + (size_t)r0 * G::kVWidth + c0;
        const float vn0 = __bfloat162float(ur0[0]) - d[0];
        const float vn1 = __bfloat162float(ur0[1]) - d[1];
        const bf16 b0 = __float2bfloat16(vn0), b1 = __float2bfloat16(vn1);
        *reinterpret_cast<unsigned*>(vbase + (size_t)r0 * G::kVWidth + c0) = pack_bf2_g(__bfloat162float(b0), __bfloat162float(b1));
        sm.Vt[c0][r0] = __float2bfloat16(__bfloat162float(b0) * dec0);
        sm.Vt[c0 + 1][r0] = __float2bfloat16(__bfloat162float(b1) * dec0);
      } else {
        sm.Vt[c0][r0] = __float2bfloat16(0.f);
        sm.Vt[c0 + 1][r0] = __float2bfloat16(0.f);
      }
      if (r1 < cnt) {
        const bf16* ur1 = vbase + (size_t)r1 * G::kVWidth + c0;
        const float vn2 = __bfloat162float(ur1[0]) - d[2];
        const float vn3 = __bfloat162float(ur1[1]) - d[3];
        const bf16 b2 = __float2bfloat16(vn2), b3 = __float2bfloat16(vn3);
        *reinterpret_cast<unsigned*>(vbase + (size_t)r1 * G::kVWidth + c0) = pack_bf2_g(__bfloat162float(b2), __bfloat162float(b3));
        sm.Vt[c0][r1] = __float2bfloat16(__bfloat162float(b2) * dec1);
        sm.Vt[c0 + 1][r1] = __float2bfloat16(__bfloat162float(b3) * dec1);
      } else {
        sm.Vt[c0][r1] = __float2bfloat16(0.f);
        sm.Vt[c0 + 1][r1] = __float2bfloat16(0.f);
      }
    }
    __syncthreads();

    // 3. Issue K[cb] into A[sK] (== sW, now free!) while waiting for Q[cb] in A[sQ]
    issue_A(sK, a.kp_b + ((size_t)tb * HK + kh) * D, (size_t)HK * D, cnt);
    cp_async_wait<1>();
    __syncthreads();

    // 4. O_inter[64, 16] = diag(exp(G)) * (Q[64, 128] @ St[16, 128]^T) straight to global a.o_inter_b
    {
      const int mt = warp >> 1, nt = warp & 1;
      const int m0 = mt * 16, n0 = nt * 8;
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const bf16* Aq = &sm.A[sQ][0][0];
      const bf16* Stp = &sm.St[0][0];
#pragma unroll
      for (int k0 = 0; k0 < D; k0 += 16) {
        const unsigned a0 = *reinterpret_cast<const unsigned*>(Aq + (m0 + g) * kGD_B + k0 + 2 * t);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(Aq + (m0 + g + 8) * kGD_B + k0 + 2 * t);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(Aq + (m0 + g) * kGD_B + k0 + 2 * t + 8);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(Aq + (m0 + g + 8) * kGD_B + k0 + 2 * t + 8);
        const unsigned b0 = *reinterpret_cast<const unsigned*>(Stp + (n0 + g) * kGD_B + k0 + 2 * t);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(Stp + (n0 + g) * kGD_B + k0 + 2 * t + 8);
        mma_bf16_16816(d, a0, a1, a2, a3, b0, b1);
      }
      const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
      bf16* obase = a.o_inter_b + (size_t)tb * G::kVWidth + h * D + col0;
      if (r0 < cnt) {
        const float eg0 = sm.exp_g[r0];
        *reinterpret_cast<unsigned*>(obase + (size_t)r0 * G::kVWidth + c0) = pack_bf2_g(d[0] * eg0, d[1] * eg0);
      }
      if (r1 < cnt) {
        const float eg1 = sm.exp_g[r1];
        *reinterpret_cast<unsigned*>(obase + (size_t)r1 * G::kVWidth + c0) = pack_bf2_g(d[2] * eg1, d[3] * eg1);
      }
    }
    __syncthreads();

    // 5. Issue W[cb+1] into A[sQ] (now free!) while waiting for K[cb] in A[sK]
    if (cb + 1 < nchunks) {
      const int tb1 = (cb + 1) * kGC;
      issue_A(sQ, a.W_b + (size_t)tb1 * G::kVWidth + h * D, G::kVWidth, min(kGC, a.n - tb1));
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    // 6. Register-resident FP32 state update: s_reg = exp(g_last) * s_reg + K^T[128, 64] @ Vt[16, 64]^T (no SMEM S!)
    const float beta_c = __expf(g_last);
    const bf16* Ak = &sm.A[sK][0][0];
    const bf16* Vtp = &sm.Vt[0][0];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int n0 = nt * 8;
      s_reg[nt][0] *= beta_c;
      s_reg[nt][1] *= beta_c;
      s_reg[nt][2] *= beta_c;
      s_reg[nt][3] *= beta_c;
#pragma unroll
      for (int k0 = 0; k0 < kGC; k0 += 16) {
        const int ka0 = k0 + 2 * t, ka1 = ka0 + 1;
        const int kb0 = k0 + 2 * t + 8, kb1 = kb0 + 1;
        auto pack_raw = [](bf16 lo, bf16 hi) -> unsigned {
          return (unsigned)__bfloat16_as_ushort(lo) | ((unsigned)__bfloat16_as_ushort(hi) << 16);
        };
        const unsigned a0 = pack_raw(Ak[ka0 * kGD_B + sr0], Ak[ka1 * kGD_B + sr0]);
        const unsigned a1 = pack_raw(Ak[ka0 * kGD_B + sr1], Ak[ka1 * kGD_B + sr1]);
        const unsigned a2 = pack_raw(Ak[kb0 * kGD_B + sr0], Ak[kb1 * kGD_B + sr0]);
        const unsigned a3 = pack_raw(Ak[kb0 * kGD_B + sr1], Ak[kb1 * kGD_B + sr1]);
        const unsigned b0 = *reinterpret_cast<const unsigned*>(Vtp + (n0 + g) * kGM_B + ka0);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(Vtp + (n0 + g) * kGM_B + kb0);
        mma_bf16_16816(s_reg[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  // Write final register-resident FP32 state back to global memory
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int sc0 = col0 + nt * 8 + 2 * t;
    st[(size_t)sr0 * D + sc0] = s_reg[nt][0];
    st[(size_t)sr0 * D + sc0 + 1] = s_reg[nt][1];
    st[(size_t)sr1 * D + sc0] = s_reg[nt][2];
    st[(size_t)sr1 * D + sc0 + 1] = s_reg[nt][3];
  }
}

// ---- Stage 3: Parallel Intra-Chunk Output + Fused Norm-Gate (grid=[nchunks, HV], 256 thr, ~44 KB smem -> 2 blk/SM!)
struct OutSmem {
  bf16 B0[kGC][kGD_B];     // 17,408 B (Q -> V_new)
  bf16 B1[kGC][kGD_B];     // 17,408 B (K -> O_inter)
  float Af[kGC][kGM_F];    // 17,408 B? Wait: keep under 49 KB -> compute A into B0? No, use bf16 A[64][72] = 9,216 B!
  bf16 A[kGC][kGM_B];      //  9,216 B
  float gcum[kGC];
};
// Wait: remove Af, store Q@K^T directly to bf16 A inside custom masked NT MMA! Total smem = 17408 + 17408 + 9216 + 256 = 44.3 KB (2 blk/SM!)

struct OutSmemCompact {
  bf16 B0[kGC][kGD_B];     // 17,408 B (Q -> V_new)
  bf16 B1[kGC][kGD_B];     // 17,408 B (K -> O_inter -> O_bf)
  bf16 A[kGC][kGM_B];      //  9,216 B (causal exp(G_i - G_j) * Q@K^T)
  float gcum[kGC];         //    256 B
};

template <int HV>
__global__ void __launch_bounds__(256, 2) gdn_chunk_out_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  OutSmemCompact& sm = *reinterpret_cast<OutSmemCompact*>(sm_raw);
  const int cb = blockIdx.x, h = blockIdx.y, kh = h / G::kGroup;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tb = cb * kGC;
  const int cnt = min(kGC, a.n - tb);

  // 1. Load Q into B0, K into B1, G_cum into gcum
  for (int idx = tid; idx < kGC * 16; idx += 256) {
    const int i = idx >> 4, d8 = (idx & 15) * 8;
    if (i < cnt) {
      const size_t off = ((size_t)(tb + i) * HK + kh) * D + d8;
      *reinterpret_cast<uint4*>(&sm.B0[i][d8]) = *reinterpret_cast<const uint4*>(a.qp_b + off);
      *reinterpret_cast<uint4*>(&sm.B1[i][d8]) = *reinterpret_cast<const uint4*>(a.kp_b + off);
    } else {
      *reinterpret_cast<uint4*>(&sm.B0[i][d8]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sm.B1[i][d8]) = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid < kGC) sm.gcum[tid] = tid < cnt ? a.rec[(size_t)(tb + tid) * HV + h].y : 0.f;
  __syncthreads();

  // 2. Causal decayed A[64, 64] = tril(exp(G[i] - G[j]) * (Q @ K^T)) directly into bf16 sm.A!
  {
    constexpr int MT = kGC / 16, NT = kGC / 8, TILES = MT * NT;
    for (int ti = warp; ti < TILES; ti += 8) {
      const int mt = ti / NT, nt = ti % NT;
      const int m0 = mt * 16, n0 = nt * 8;
      const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
      if (m0 + 15 < n0) {
        // Strictly upper-triangular tile -> all zeros! Skip MMA completely!
        *reinterpret_cast<unsigned*>(&sm.A[r0][c0]) = 0u;
        *reinterpret_cast<unsigned*>(&sm.A[r1][c0]) = 0u;
        continue;
      }
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k0 = 0; k0 < D; k0 += 16) {
        const unsigned a0 = *reinterpret_cast<const unsigned*>(&sm.B0[r0][k0 + 2 * t]);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(&sm.B0[r1][k0 + 2 * t]);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(&sm.B0[r0][k0 + 2 * t + 8]);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(&sm.B0[r1][k0 + 2 * t + 8]);
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&sm.B1[n0 + g][k0 + 2 * t]);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(&sm.B1[n0 + g][k0 + 2 * t + 8]);
        mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
      }
      const float v00 = (r0 >= c0 && r0 < cnt && c0 < cnt) ? c[0] * expf(sm.gcum[r0] - sm.gcum[c0]) : 0.f;
      const float v01 = (r0 >= c0 + 1 && r0 < cnt && c0 + 1 < cnt) ? c[1] * expf(sm.gcum[r0] - sm.gcum[c0 + 1]) : 0.f;
      const float v10 = (r1 >= c0 && r1 < cnt && c0 < cnt) ? c[2] * expf(sm.gcum[r1] - sm.gcum[c0]) : 0.f;
      const float v11 = (r1 >= c0 + 1 && r1 < cnt && c0 + 1 < cnt) ? c[3] * expf(sm.gcum[r1] - sm.gcum[c0 + 1]) : 0.f;
      *reinterpret_cast<unsigned*>(&sm.A[r0][c0]) = pack_bf2_g(v00, v01);
      *reinterpret_cast<unsigned*>(&sm.A[r1][c0]) = pack_bf2_g(v10, v11);
    }
  }
  __syncthreads();

  // 3. Reuse B0 for V_new[64, 128], B1 for O_inter[64, 128]
  for (int idx = tid; idx < kGC * 16; idx += 256) {
    const int i = idx >> 4, d8 = (idx & 15) * 8;
    if (i < cnt) {
      const size_t off = (size_t)(tb + i) * G::kVWidth + h * D + d8;
      *reinterpret_cast<uint4*>(&sm.B0[i][d8]) = *reinterpret_cast<const uint4*>(a.vw_b + off);
      *reinterpret_cast<uint4*>(&sm.B1[i][d8]) = *reinterpret_cast<const uint4*>(a.o_inter_b + off);
    } else {
      *reinterpret_cast<uint4*>(&sm.B0[i][d8]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sm.B1[i][d8]) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  // 4. O[64, 128] = O_inter + A @ V_new directly into sm.B1 (bf16)
  {
    constexpr int MT = kGC / 16, NT = D / 8, TILES = MT * NT;
    for (int ti = warp; ti < TILES; ti += 8) {
      const int mt = ti / NT, nt = ti % NT;
      const int m0 = mt * 16, n0 = nt * 8;
      const int r0 = m0 + g, r1 = m0 + g + 8, c0 = n0 + 2 * t;
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k0 = 0; k0 < kGC; k0 += 16) {
        if (k0 > m0 + 15) break;   // A is lower-triangular! Skip strictly upper K blocks!
        const unsigned a0 = *reinterpret_cast<const unsigned*>(&sm.A[r0][k0 + 2 * t]);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(&sm.A[r1][k0 + 2 * t]);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(&sm.A[r0][k0 + 2 * t + 8]);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(&sm.A[r1][k0 + 2 * t + 8]);
        const uint16_t b00 = *reinterpret_cast<const uint16_t*>(&sm.B0[k0 + 2 * t][n0 + g]);
        const uint16_t b01 = *reinterpret_cast<const uint16_t*>(&sm.B0[k0 + 2 * t + 1][n0 + g]);
        const uint16_t b10 = *reinterpret_cast<const uint16_t*>(&sm.B0[k0 + 2 * t + 8][n0 + g]);
        const uint16_t b11 = *reinterpret_cast<const uint16_t*>(&sm.B0[k0 + 2 * t + 9][n0 + g]);
        const unsigned b0 = (unsigned)b00 | ((unsigned)b01 << 16);
        const unsigned b1 = (unsigned)b10 | ((unsigned)b11 << 16);
        mma_bf16_16816(c, a0, a1, a2, a3, b0, b1);
      }
      const float o00 = __bfloat162float(sm.B1[r0][c0]) + c[0];
      const float o01 = __bfloat162float(sm.B1[r0][c0 + 1]) + c[1];
      const float o10 = __bfloat162float(sm.B1[r1][c0]) + c[2];
      const float o11 = __bfloat162float(sm.B1[r1][c0 + 1]) + c[3];
      *reinterpret_cast<unsigned*>(&sm.B1[r0][c0]) = pack_bf2_g(o00, o01);
      *reinterpret_cast<unsigned*>(&sm.B1[r1][c0]) = pack_bf2_g(o10, o11);
    }
  }
  __syncthreads();

  // 5. Fused RMSNorm + SiLU gate directly to a.out
  for (int i = warp; i < cnt; i += 8) {
    const int t_abs = a.t0 + tb + i;
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __bfloat162float(sm.B1[i][lane + 32 * j]);
    const bf16* z = a.proj + (size_t)t_abs * a.ld + G::kZOff + h * D;
    bf16* out = a.out + (size_t)t_abs * G::kVWidth + h * D;
    norm_gate_warp(o, z, a.norm_w, a.eps, out, lane);
  }
}

template <int HV>
__global__ void __launch_bounds__(256) gdn_norm_kernel(PrefillArgs a) {
  using G = GdnGeom<HV>;
  const int idx = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (idx >= a.n * HV) return;
  const int tl = idx / HV, h = idx % HV;
  const bf16* ow = a.ow + (size_t)tl * G::kVWidth + h * D;
  float o[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) o[j] = rbf(__bfloat162float(ow[lane + 32 * j]));
  const int t = a.t0 + tl;
  norm_gate_warp(o, a.proj + (size_t)t * a.ld + G::kZOff + h * D, a.norm_w, a.eps, a.out + (size_t)t * G::kVWidth + h * D, lane);
}

template <int HV>
__global__ void gdn_conv_tail_kernel(const bf16* __restrict__ proj, int ld, int R, float* cs_single, float* const* cs_arr,
                                     float* const* snap, float* const* snap0 = nullptr) {
  constexpr int C = GdnGeom<HV>::kConvCh;
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (c >= C) return;
  float* cs = cs_arr ? cs_arr[m] : cs_single;
  const bf16* pr = proj + (size_t)m * R * ld;
  const float o0 = cs[c], o1 = cs[(size_t)C + c], o2 = cs[(size_t)2 * C + c];
  if (snap0) { float* s0 = *snap0; s0[c] = o0; s0[(size_t)C + c] = o1; s0[(size_t)2 * C + c] = o2; }
  auto in = [&](int tt) { return tt >= 0 ? __bfloat162float(pr[(size_t)tt * ld + c]) : (tt == -3 ? o0 : tt == -2 ? o1 : o2); };
  if (snap)
    for (int r = 0; r + 1 < R; ++r) {
      float* sc = snap[r];
#pragma unroll
      for (int j = 0; j < 3; ++j) sc[(size_t)j * C + c] = in(r - 2 + j);
    }
  const float n0 = in(R - 3), n1 = in(R - 2), n2 = in(R - 1);
  cs[c] = n0; cs[(size_t)C + c] = n1; cs[(size_t)2 * C + c] = n2;
}

// ---- decode --------------------------------------------------------------------------------------------------------
struct DecodeArgs {
  const float* conv_w; const float* A_log; const float* dt_bias; const bf16* norm_w; float eps;
  const bf16* proj; int ld;
  float* const* conv_states; float* const* states; bf16* out;
};

struct DecodeSmem {
  float red[12];
  float xs[3][D];
  __align__(16) float sq[kRowS];
  __align__(16) float sk[kRowS];
  float so[D];
  float4 srec;
};
template <int HV>
__device__ __forceinline__ float decode_token(const DecodeArgs& a, DecodeSmem& S, const bf16* __restrict__ proj, const float* __restrict__ cs,
                                              int t, int h, float (&s)[32]) {
  using G = GdnGeom<HV>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, kh = h / G::kGroup;
  const int ksub = lane >> 3, col = warp * 8 + (lane & 7);
  if (tid < 3 * D) {
    const int part = tid / D, i = tid % D;
    const int c = part == 0 ? kh * D + i : part == 1 ? kKOff + kh * D + i : kVOff + h * D + i;
    S.xs[part][i] = conv_at<HV>(a.conv_w, proj, a.ld, cs, t, c);
  }
  __syncthreads();
  const int i = tid & (D - 1);
  const PrepK r = prep_key(S.xs[0][i], S.xs[1][i], S.red);
  if (tid < D) {
    const int pr = perm_row_padded(tid);
    S.sq[pr] = r.qn; S.sk[pr] = r.kn;
    if (tid == 0) {
      const float2 bd = prep_value<HV>(proj + (size_t)t * a.ld, h, a.A_log, a.dt_bias);
      S.srec = make_float4(bd.x, bd.y, r.kq, 0.f);
    }
  }
  __syncthreads();
  const float4 rc = S.srec;
  return gdn_step(s, S.sq + ksub * kGS, S.sk + ksub * kGS, S.xs[2][col], rc.x, rc.y, rc.z);
}

template <int HV>
__global__ void __launch_bounds__(512) gdn_decode_kernel(DecodeArgs a) {
  using G = GdnGeom<HV>;
  pdl_trigger();
  pdl_wait();
  __shared__ DecodeSmem S;
  const int m = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ksub = lane >> 3, col = warp * 8 + (lane & 7);
  float* st = a.states[m] + (size_t)h * D * D;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = st[(size_t)(ksub + 4 * j) * D + col];
  const bf16* proj = a.proj + (size_t)m * a.ld;
  const float o = decode_token<HV>(a, S, proj, a.conv_states[m], 0, h, s);
#pragma unroll
  for (int j = 0; j < 32; ++j) st[(size_t)(ksub + 4 * j) * D + col] = s[j];
  if (ksub == 0) S.so[col] = rbf(o);
  __syncthreads();
  if (warp == 0) {
    float ov[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) ov[j] = S.so[lane + 32 * j];
    norm_gate_warp(ov, proj + G::kZOff + h * D, a.norm_w, a.eps, a.out + (size_t)m * G::kVWidth + h * D, lane);
  }
}

struct DecodeRowsArgs { DecodeArgs d; float* const* snap_state; int R; int snap_init; };

template <int HV>
__global__ void __launch_bounds__(512) gdn_decode_rows_kernel(DecodeRowsArgs ra) {
  using G = GdnGeom<HV>;
  pdl_wait();
  const DecodeArgs& a = ra.d;
  __shared__ DecodeSmem S;
  const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ksub = lane >> 3, col = warp * 8 + (lane & 7);
  const float* cs = a.conv_states[0];
  float* st = a.states[0] + (size_t)h * D * D;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = st[(size_t)(ksub + 4 * j) * D + col];
  for (int r = 0; r < ra.R; ++r) {
    const float o = decode_token<HV>(a, S, a.proj, cs, r, h, s);
    if (r + 1 < ra.R) {
      float* sn = ra.snap_state[r] + (size_t)h * D * D;
#pragma unroll
      for (int j = 0; j < 32; ++j) sn[(size_t)(ksub + 4 * j) * D + col] = s[j];
    }
    if (ksub == 0) S.so[col] = rbf(o);
    __syncthreads();
    if (warp == 0) {
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) ov[j] = S.so[lane + 32 * j];
      norm_gate_warp(ov, a.proj + (size_t)r * a.ld + G::kZOff + h * D, a.norm_w, a.eps, a.out + (size_t)r * G::kVWidth + h * D, lane);
    }
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) st[(size_t)(ksub + 4 * j) * D + col] = s[j];
}

constexpr int kPrepRows = 8;
struct RowsSmem {
  float xs[kPrepRows][3][D];
  __align__(16) float sq[kPrepRows][kRowS];
  __align__(16) float sk[kPrepRows][kRowS];
  float so[kPrepRows][D];
  float red[kPrepRows][12];
  float4 srec[kPrepRows];
};
template <int HV>
__device__ __forceinline__ void rows2_body(const DecodeRowsArgs& ra) {
  using G = GdnGeom<HV>;
  const DecodeArgs& a = ra.d;
  __shared__ RowsSmem S;
  const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kh = h / G::kGroup, R = ra.R;
  const int ksub = lane >> 3, col = warp * 8 + (lane & 7);
  const float* cs = a.conv_states[0];
  float* st = a.states[0] + (size_t)h * D * D;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = st[(size_t)(ksub + 4 * j) * D + col];
  if (ra.snap_init && ra.snap_state) {
    float* sn = ra.snap_state[0] + (size_t)h * D * D;
#pragma unroll
    for (int j = 0; j < 32; ++j) sn[(size_t)(ksub + 4 * j) * D + col] = s[j];
  }
  for (int e = tid; e < R * 3 * D; e += blockDim.x) {
    const int r = e / (3 * D), part = (e / D) % 3, i = e % D;
    const int c = part == 0 ? kh * D + i : part == 1 ? kKOff + kh * D + i : kVOff + h * D + i;
    S.xs[r][part][i] = conv_at<HV>(a.conv_w, a.proj, a.ld, cs, r, c);
  }
  __syncthreads();
  const int i = tid & (D - 1), sub = tid >> 7, wk = (tid >> 5) & 3;
  for (int r = sub; r < R; r += 4) {
    const float xq = S.xs[r][0][i], xk = S.xs[r][1][i];
    float sq = warp_sum(xq * xq), sk = warp_sum(xk * xk), qk = warp_sum(xq * xk);
    if (lane == 0) { S.red[r][wk] = sq; S.red[r][4 + wk] = sk; S.red[r][8 + wk] = qk; }
  }
  __syncthreads();
  for (int r = sub; r < R; r += 4) {
    const float* rd = S.red[r];
    const float tq = ((rd[0] + rd[1]) + rd[2]) + rd[3];
    const float tk = ((rd[4] + rd[5]) + rd[6]) + rd[7];
    const float tqk = ((rd[8] + rd[9]) + rd[10]) + rd[11];
    const float nq = sqrtf(tq + kL2Eps), nk = sqrtf(tk + kL2Eps);
    const int pr = perm_row_padded(i);
    S.sq[r][pr] = (S.xs[r][0][i] / nq) * kQScale;
    S.sk[r][pr] = S.xs[r][1][i] / nk;
    if (i == 0) {
      const float2 bd = prep_value<HV>(a.proj + (size_t)r * a.ld, h, a.A_log, a.dt_bias);
      S.srec[r] = make_float4(bd.x, bd.y, ((tqk / nq) / nk) * kQScale, 0.f);
    }
  }
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    const float4 rc = S.srec[r];
    const float o = gdn_step(s, S.sq[r] + ksub * kGS, S.sk[r] + ksub * kGS, S.xs[r][2][col], rc.x, rc.y, rc.z);
    if (r + 1 < R && !ra.snap_init && ra.snap_state) {
      float* sn = ra.snap_state[r] + (size_t)h * D * D;
#pragma unroll
      for (int j = 0; j < 32; ++j) sn[(size_t)(ksub + 4 * j) * D + col] = s[j];
    }
    if (ksub == 0) S.so[r][col] = rbf(o);
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) st[(size_t)(ksub + 4 * j) * D + col] = s[j];
  __syncthreads();
  if (warp < R) {
    float ov[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) ov[j] = S.so[warp][lane + 32 * j];
    norm_gate_warp(ov, a.proj + (size_t)warp * a.ld + G::kZOff + h * D, a.norm_w, a.eps, a.out + (size_t)warp * G::kVWidth + h * D, lane);
  }
}

template <int HV>
__global__ void __launch_bounds__(512) gdn_decode_rows2_kernel(DecodeRowsArgs ra) {
  pdl_trigger();
  pdl_wait();
  rows2_body<HV>(ra);
}
constexpr int kMultiParts = 16;
struct RowsMulti { DecodeRowsArgs a[kMultiParts]; };
template <int HV>
__global__ void __launch_bounds__(512) gdn_decode_rows2_multi_kernel(const __grid_constant__ RowsMulti m) {
  pdl_trigger();
  pdl_wait();
  rows2_body<HV>(m.a[blockIdx.x]);
}
struct TailPart { const bf16* proj; int R; float* const* cs; float* const* snap; float* const* snap0; };
struct TailMulti { TailPart a[kMultiParts]; };
template <int HV>
__device__ __forceinline__ void tail_body(const TailPart& t, int ld) {
  constexpr int C = GdnGeom<HV>::kConvCh;
  constexpr int C4 = C / 4;
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c4 >= C4) return;
  const int c = c4 * 4;
  float* cs = t.cs[0];
  const bf16* pr = t.proj;
  const int R = t.R;
  const float4 o0 = *reinterpret_cast<const float4*>(cs + c);
  const float4 o1 = *reinterpret_cast<const float4*>(cs + (size_t)C + c);
  const float4 o2 = *reinterpret_cast<const float4*>(cs + (size_t)2 * C + c);
  if (t.snap0) {
    float* s0 = *t.snap0;
    *reinterpret_cast<float4*>(s0 + c) = o0;
    *reinterpret_cast<float4*>(s0 + (size_t)C + c) = o1;
    *reinterpret_cast<float4*>(s0 + (size_t)2 * C + c) = o2;
  }
  auto in4 = [&](int tt) -> float4 {
    if (tt >= 0) {
      const uint2 v = *reinterpret_cast<const uint2*>(pr + (size_t)tt * ld + c);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return tt == -3 ? o0 : (tt == -2 ? o1 : o2);
  };
  if (t.snap) {
    for (int r = 0; r + 1 < R; ++r) {
      float* sc = t.snap[r];
#pragma unroll
      for (int j = 0; j < 3; ++j) *reinterpret_cast<float4*>(sc + (size_t)j * C + c) = in4(r - 2 + j);
    }
  }
  *reinterpret_cast<float4*>(cs + c) = in4(R - 3);
  *reinterpret_cast<float4*>(cs + (size_t)C + c) = in4(R - 2);
  *reinterpret_cast<float4*>(cs + (size_t)2 * C + c) = in4(R - 1);
}
template <int HV>
__global__ void gdn_conv_tail_multi_kernel(const __grid_constant__ TailMulti m, int ld) {
  pdl_trigger();
  pdl_wait();
  tail_body<HV>(m.a[blockIdx.y], ld);
}
struct RowsDyn { DecodeArgs base; float* const* snap; int snap_stride, replay_from; };
template <int HV>
__global__ void __launch_bounds__(512) gdn_decode_rows2_dyn_kernel(const __grid_constant__ RowsDyn m, const int* __restrict__ vpt) {
  pdl_trigger();
  pdl_wait();
  const int p = blockIdx.x, r0 = vpt[2 * p], R = vpt[2 * p + 1];
  DecodeArgs a = m.base;
  a.proj += (size_t)r0 * a.ld; a.conv_states += r0; a.states += r0; a.out += (size_t)r0 * GdnGeom<HV>::kVWidth;
  float* const* sp = m.snap + (size_t)p * m.snap_stride;
  rows2_body<HV>(DecodeRowsArgs{a, sp + 8, R, p >= m.replay_from ? 1 : 0});
}
template <int HV>
__global__ void gdn_conv_tail_dyn_kernel(const __grid_constant__ RowsDyn m, int ld, const int* __restrict__ vpt) {
  pdl_trigger();
  pdl_wait();
  const int p = blockIdx.y, r0 = vpt[2 * p];
  float* const* sp = m.snap + (size_t)p * m.snap_stride;
  tail_body<HV>(TailPart{m.base.proj + (size_t)r0 * ld, vpt[2 * p + 1], m.base.conv_states + r0, sp, p >= m.replay_from ? sp + 7 : nullptr}, ld);
}

// Column-tiled decode / verify kernels (TILES ∈ {2, 4}: 64 or 32 columns per block → 2× or 4× more blocks to saturate SMs at small P/M).
// Writes rbf(o) to a.out, followed by a lightweight in-place norm_gate pass — 100% bit-identical to the single-block kernels.
template <int TILES>
struct SplitRowsSmem {
  static constexpr int kCols = D / TILES;
  float xq[kPrepRows][D];
  float xk[kPrepRows][D];
  float xv[kPrepRows][kCols];
  __align__(16) float sq[kPrepRows][kRowS];
  __align__(16) float sk[kPrepRows][kRowS];
  float red[kPrepRows][12];
  float4 srec[kPrepRows];
};

template <int HV, int TILES>
__device__ __forceinline__ void rows2_split_body(const DecodeRowsArgs& ra, int tile) {
  using G = GdnGeom<HV>;
  constexpr int kCols = D / TILES;
  constexpr int kThreads = 512 / TILES;   // 256 (TILES=2) or 128 (TILES=4)
  constexpr int kSubStride = kThreads / D; // 2 or 1
  const DecodeArgs& a = ra.d;
  __shared__ SplitRowsSmem<TILES> S;
  const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kh = h / G::kGroup, R = ra.R;
  const int ksub = lane >> 3, colw = warp * 8 + (lane & 7), col = tile * kCols + colw;
  const float* cs = a.conv_states[0];
  float* st = a.states[0] + (size_t)h * D * D;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = st[(size_t)(ksub + 4 * j) * D + col];
  if (ra.snap_init && ra.snap_state) {
    float* sn = ra.snap_state[0] + (size_t)h * D * D;
#pragma unroll
    for (int j = 0; j < 32; ++j) sn[(size_t)(ksub + 4 * j) * D + col] = s[j];
  }
  const int row_elems = 2 * D + kCols;
  for (int e = tid; e < R * row_elems; e += kThreads) {
    const int r = e / row_elems, rem = e % row_elems;
    if (rem < D) {
      S.xq[r][rem] = conv_at<HV>(a.conv_w, a.proj, a.ld, cs, r, kh * D + rem);
    } else if (rem < 2 * D) {
      const int i = rem - D;
      S.xk[r][i] = conv_at<HV>(a.conv_w, a.proj, a.ld, cs, r, kKOff + kh * D + i);
    } else {
      const int ic = rem - 2 * D;
      S.xv[r][ic] = conv_at<HV>(a.conv_w, a.proj, a.ld, cs, r, kVOff + h * D + tile * kCols + ic);
    }
  }
  __syncthreads();
  const int i = tid & (D - 1), sub = tid >> 7, wk = (tid >> 5) & 3;
  for (int r = sub; r < R; r += kSubStride) {
    const float xq = S.xq[r][i], xk = S.xk[r][i];
    const float sq = warp_sum(xq * xq), sk = warp_sum(xk * xk), qk = warp_sum(xq * xk);
    if (lane == 0) { S.red[r][wk] = sq; S.red[r][4 + wk] = sk; S.red[r][8 + wk] = qk; }
  }
  __syncthreads();
  for (int r = sub; r < R; r += kSubStride) {
    const float* rd = S.red[r];
    const float tq = ((rd[0] + rd[1]) + rd[2]) + rd[3];
    const float tk = ((rd[4] + rd[5]) + rd[6]) + rd[7];
    const float tqk = ((rd[8] + rd[9]) + rd[10]) + rd[11];
    const float nq = sqrtf(tq + kL2Eps), nk = sqrtf(tk + kL2Eps);
    const int pr = perm_row_padded(i);
    S.sq[r][pr] = (S.xq[r][i] / nq) * kQScale;
    S.sk[r][pr] = S.xk[r][i] / nk;
    if (i == 0) {
      const float2 bd = prep_value<HV>(a.proj + (size_t)r * a.ld, h, a.A_log, a.dt_bias);
      S.srec[r] = make_float4(bd.x, bd.y, ((tqk / nq) / nk) * kQScale, 0.f);
    }
  }
  __syncthreads();
  for (int r = 0; r < R; ++r) {
    const float4 rc = S.srec[r];
    const float o = gdn_step(s, S.sq[r] + ksub * kGS, S.sk[r] + ksub * kGS, S.xv[r][colw], rc.x, rc.y, rc.z);
    if (r + 1 < R && !ra.snap_init && ra.snap_state) {
      float* sn = ra.snap_state[r] + (size_t)h * D * D;
#pragma unroll
      for (int j = 0; j < 32; ++j) sn[(size_t)(ksub + 4 * j) * D + col] = s[j];
    }
    if (ksub == 0) a.out[(size_t)r * G::kVWidth + h * D + col] = __float2bfloat16(o);
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) st[(size_t)(ksub + 4 * j) * D + col] = s[j];
}

template <int HV, int TILES>
__global__ void __launch_bounds__(512 / TILES) gdn_decode_rows2_dyn_split_kernel(const __grid_constant__ RowsDyn m, const int* __restrict__ vpt) {
  pdl_trigger();
  pdl_wait();
  const int p = blockIdx.x, r0 = vpt[2 * p], R = vpt[2 * p + 1];
  DecodeArgs a = m.base;
  a.proj += (size_t)r0 * a.ld; a.conv_states += r0; a.states += r0; a.out += (size_t)r0 * GdnGeom<HV>::kVWidth;
  float* const* sp = m.snap + (size_t)p * m.snap_stride;
  rows2_split_body<HV, TILES>(DecodeRowsArgs{a, sp + 8, R, p >= m.replay_from ? 1 : 0}, blockIdx.z);
}

template <int HV, int TILES>
__global__ void __launch_bounds__(512 / TILES) gdn_decode_rows2_multi_split_kernel(const __grid_constant__ RowsMulti m) {
  pdl_trigger();
  pdl_wait();
  rows2_split_body<HV, TILES>(m.a[blockIdx.x], blockIdx.z);
}

template <int HV, int TILES>
__global__ void __launch_bounds__(512 / TILES) gdn_decode_batch_split_kernel(DecodeArgs a) {
  using G = GdnGeom<HV>;
  constexpr int kCols = D / TILES;
  constexpr int kThreads = 512 / TILES;
  pdl_trigger();
  pdl_wait();
  __shared__ float red[12];
  __shared__ float xq[D], xk[D], xv[kCols];
  __shared__ __align__(16) float sq[kRowS];
  __shared__ __align__(16) float sk[kRowS];
  __shared__ float4 srec;
  const int m = blockIdx.x, h = blockIdx.y, tile = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kh = h / G::kGroup;
  const int ksub = lane >> 3, colw = warp * 8 + (lane & 7), col = tile * kCols + colw;
  float* st = a.states[m] + (size_t)h * D * D;
  float s[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) s[j] = st[(size_t)(ksub + 4 * j) * D + col];
  const bf16* proj = a.proj + (size_t)m * a.ld;
  const float* cs = a.conv_states[m];
  const int row_elems = 2 * D + kCols;
  for (int e = tid; e < row_elems; e += kThreads) {
    if (e < D) xq[e] = conv_at<HV>(a.conv_w, proj, a.ld, cs, 0, kh * D + e);
    else if (e < 2 * D) xk[e - D] = conv_at<HV>(a.conv_w, proj, a.ld, cs, 0, kKOff + kh * D + (e - D));
    else xv[e - 2 * D] = conv_at<HV>(a.conv_w, proj, a.ld, cs, 0, kVOff + h * D + tile * kCols + (e - 2 * D));
  }
  __syncthreads();
  const int i = tid & (D - 1);
  const PrepK r = prep_key(xq[i], xk[i], red);
  if (tid < D) {
    const int pr = perm_row_padded(tid);
    sq[pr] = r.qn; sk[pr] = r.kn;
    if (tid == 0) {
      const float2 bd = prep_value<HV>(proj, h, a.A_log, a.dt_bias);
      srec = make_float4(bd.x, bd.y, r.kq, 0.f);
    }
  }
  __syncthreads();
  const float4 rc = srec;
  const float o = gdn_step(s, sq + ksub * kGS, sk + ksub * kGS, xv[colw], rc.x, rc.y, rc.z);
#pragma unroll
  for (int j = 0; j < 32; ++j) st[(size_t)(ksub + 4 * j) * D + col] = s[j];
  if (ksub == 0) a.out[(size_t)m * G::kVWidth + h * D + col] = __float2bfloat16(o);
}

template <int HV>
__global__ void __launch_bounds__(256) gdn_norm_dec_dyn_kernel(const __grid_constant__ RowsDyn m, const int* __restrict__ vpt) {
  using G = GdnGeom<HV>;
  pdl_trigger();
  pdl_wait();
  const int p = blockIdx.x, h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = vpt[2 * p], R = vpt[2 * p + 1];
  if (warp >= R) return;
  const int r = r0 + warp;
  bf16* row_out = m.base.out + (size_t)r * G::kVWidth + h * D;
  float ov[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ov[j] = __bfloat162float(row_out[lane + 32 * j]);
  norm_gate_warp(ov, m.base.proj + (size_t)r * m.base.ld + G::kZOff + h * D, m.base.norm_w, m.base.eps, row_out, lane);
}

template <int HV>
__global__ void __launch_bounds__(256) gdn_norm_dec_multi_kernel(const __grid_constant__ RowsMulti m) {
  using G = GdnGeom<HV>;
  pdl_trigger();
  pdl_wait();
  const int p = blockIdx.x, h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const DecodeRowsArgs& ra = m.a[p];
  if (warp >= ra.R) return;
  bf16* row_out = ra.d.out + (size_t)warp * G::kVWidth + h * D;
  float ov[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ov[j] = __bfloat162float(row_out[lane + 32 * j]);
  norm_gate_warp(ov, ra.d.proj + (size_t)warp * ra.d.ld + G::kZOff + h * D, ra.d.norm_w, ra.d.eps, row_out, lane);
}

template <int HV>
__global__ void __launch_bounds__(256) gdn_norm_dec_batch_kernel(DecodeArgs a, int M) {
  using G = GdnGeom<HV>;
  pdl_trigger();
  pdl_wait();
  const int idx = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (idx >= M * HV) return;
  const int m = idx / HV, h = idx % HV;
  bf16* row_out = a.out + (size_t)m * G::kVWidth + h * D;
  float ov[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ov[j] = __bfloat162float(row_out[lane + 32 * j]);
  norm_gate_warp(ov, a.proj + (size_t)m * a.ld + G::kZOff + h * D, a.norm_w, a.eps, row_out, lane);
}

inline int gdn_dec_tiles_for(int P, bool snap_all) {
  static const int cfg = [] { const char* v = getenv("HIVE_QWEN_GDN_DEC_TILES"); return v && *v ? atoi(v) : 0; }();
  if (cfg == 1 || cfg == 2 || cfg == 4) return cfg;
  // Single-launch fused norm (TILES=1) avoids the extra gdn_norm_dec_dyn launch and PDL stall (+7% c1 decode on SM120).
  (void)P; (void)snap_all;
  return 1;
}

struct WsLayout { size_t qp, kp, vw, qp_b, kp_b, vw_b, W_b, o_inter_b, rec, ow, total; };
WsLayout ws_layout(int n, int v_heads) {
  const size_t vw = (size_t)v_heads * D;
  WsLayout L{};
  // Recurrence layout (fp32 qp/kp/vw + bf16 ow)
  size_t off_r = 0;
  auto take_r = [&](size_t bytes) { const size_t o = off_r; off_r = align_up(off_r + bytes, 256); return o; };
  L.qp = take_r((size_t)n * kGdnKWidth * sizeof(float));
  L.kp = take_r((size_t)n * kGdnKWidth * sizeof(float));
  L.vw = take_r((size_t)n * vw * sizeof(float));
  L.ow = take_r((size_t)n * vw * sizeof(bf16));
  // Chunkwise layout (bf16 qp_b/kp_b/vw_b/W_b/o_inter_b) — overlaps recurrence buffers (disjoint modes)
  size_t off_c = 0;
  auto take_c = [&](size_t bytes) { const size_t o = off_c; off_c = align_up(off_c + bytes, 256); return o; };
  L.qp_b = take_c((size_t)n * kGdnKWidth * sizeof(bf16));
  L.kp_b = take_c((size_t)n * kGdnKWidth * sizeof(bf16));
  L.vw_b = take_c((size_t)n * vw * sizeof(bf16));
  L.W_b = take_c((size_t)n * vw * sizeof(bf16));
  L.o_inter_b = take_c((size_t)n * vw * sizeof(bf16));
  size_t off = std::max(off_r, off_c);
  L.rec = off;
  off = align_up(off + (size_t)n * v_heads * sizeof(float4), 256);
  L.total = off;
  return L;
}

template <int HV>
void gdn_forward_seq_impl(const GdnParams& p, const bf16* proj, int ld, int T, float* conv_state, float* state, bf16* out, void* workspace,
                          size_t ws_bytes, cudaStream_t st) {
  using G = GdnGeom<HV>;
  HIVE_CHECK(ws_bytes >= gdn_workspace_bytes(T, HV), "gdn_forward_seq: workspace too small");
  HIVE_CHECK(((uintptr_t)workspace & 255) == 0, "gdn_forward_seq: workspace must be 256-byte aligned");
  HIVE_CHECK(ld >= G::kProjWidth && ld % 8 == 0, "gdn_forward_seq: projection row stride");
  static const int warps = [] { const char* e = getenv("HIVE_QWEN_GDN_WARPS"); const int w = e ? atoi(e) : kRecurWarps; return w == 2 || w == 8 ? w : 4; }();
  static const int chunk_cfg = [] { const char* e = getenv("HIVE_QWEN_GDN_CHUNK"); return e && *e ? atoi(e) : 1; }();
  static bool attr_set = false;
  if (!attr_set) {
    CUDA_CHECK(cudaFuncSetAttribute(gdn_recur_kernel<HV, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RecurSmem<8>::kBytes));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_recur_kernel<HV, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RecurSmem<4>::kBytes));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_recur_kernel<HV, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RecurSmem<2>::kBytes));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_wy_kernel<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(WySmem)));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_state_kernel<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(StateSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_state_v2_kernel<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(StateSmemV2)));
    CUDA_CHECK(cudaFuncSetAttribute(gdn_chunk_out_kernel<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(OutSmemCompact)));
    attr_set = true;
  }
  const WsLayout L = ws_layout(std::min(T, kChunk), HV);
  char* w = static_cast<char*>(workspace);
  PrefillArgs a{p.conv_w, p.A_log, p.dt_bias, p.norm_w, p.norm_eps, proj, ld, conv_state, state, out,
                reinterpret_cast<float*>(w + L.qp), reinterpret_cast<float*>(w + L.kp), reinterpret_cast<float*>(w + L.vw),
                reinterpret_cast<bf16*>(w + L.qp_b), reinterpret_cast<bf16*>(w + L.kp_b), reinterpret_cast<bf16*>(w + L.vw_b),
                reinterpret_cast<bf16*>(w + L.W_b), reinterpret_cast<bf16*>(w + L.o_inter_b),
                reinterpret_cast<float4*>(w + L.rec), reinterpret_cast<bf16*>(w + L.ow), 0, 0, 0};
  for (int t0 = 0; t0 < T; t0 += kChunk) {
    a.t0 = t0;
    a.n = std::min(kChunk, T - t0);
    const int cm = (chunk_cfg > 0 && a.n >= 64) ? chunk_cfg : 0;
    a.chunk_mode = cm ? 1 : 0;
    gdn_prep_kernel<HV><<<dim3((a.n + kPrepBlk - 1) / kPrepBlk, HK + HV), D, 0, st>>>(a);
    if (cm) {
      const int nchunks = (a.n + kGC - 1) / kGC;
      gdn_chunk_wy_kernel<HV><<<dim3(nchunks, HV), 256, sizeof(WySmem), st>>>(a);
      if (cm == 2) gdn_chunk_state_kernel<HV><<<dim3(D / 32, HV), 256, sizeof(StateSmem), st>>>(a);
      else gdn_chunk_state_v2_kernel<HV><<<dim3(D / 16, HV), 256, sizeof(StateSmemV2), st>>>(a);
      gdn_chunk_out_kernel<HV><<<dim3(nchunks, HV), 256, sizeof(OutSmemCompact), st>>>(a);
    } else {
      if (warps == 2) gdn_recur_kernel<HV, 2><<<dim3(D / 16, HV), 64, RecurSmem<2>::kBytes, st>>>(a);
      else if (warps == 8) gdn_recur_kernel<HV, 8><<<dim3(D / 64, HV), 256, RecurSmem<8>::kBytes, st>>>(a);
      else gdn_recur_kernel<HV, 4><<<dim3(D / 32, HV), 128, RecurSmem<4>::kBytes, st>>>(a);
      gdn_norm_kernel<HV><<<(a.n * HV + 7) / 8, 256, 0, st>>>(a);
    }
  }
  launch_pdl(gdn_conv_tail_kernel<HV>, dim3(dim3((G::kConvCh + 255) / 256, 1)), dim3(256), 0, st, proj, ld, T, conv_state, nullptr, nullptr, nullptr);
  CUDA_CHECK(cudaGetLastError());
}

template <int HV>
void gdn_decode_batch_impl(const GdnParams& p, const bf16* proj, int ld, int M, float* const* conv_states, float* const* states, bf16* out,
                           cudaStream_t st) {
  using G = GdnGeom<HV>;
  HIVE_CHECK(ld >= G::kProjWidth && ld % 8 == 0, "gdn_decode_batch: projection row stride");
  DecodeArgs a{p.conv_w, p.A_log, p.dt_bias, p.norm_w, p.norm_eps, proj, ld, conv_states, states, out};
  const int tiles = gdn_dec_tiles_for(M, false);
  if (tiles == 4) {
    launch_pdl(gdn_decode_batch_split_kernel<HV, 4>, dim3(M, HV, 4), dim3(128), 0, st, a);
    launch_pdl(gdn_norm_dec_batch_kernel<HV>, dim3((M * HV + 7) / 8), dim3(256), 0, st, a, M);
  } else if (tiles == 2) {
    launch_pdl(gdn_decode_batch_split_kernel<HV, 2>, dim3(M, HV, 2), dim3(256), 0, st, a);
    launch_pdl(gdn_norm_dec_batch_kernel<HV>, dim3((M * HV + 7) / 8), dim3(256), 0, st, a, M);
  } else {
    launch_pdl(gdn_decode_kernel<HV>, dim3(dim3(M, HV)), dim3(512), 0, st, a);
  }
  launch_pdl(gdn_conv_tail_kernel<HV>, dim3(dim3((G::kConvCh + 255) / 256, M)), dim3(256), 0, st, proj, ld, 1, nullptr, conv_states, nullptr, nullptr);
  CUDA_CHECK(cudaGetLastError());
}

template <int HV>
void gdn_decode_rows_impl(const GdnParams& p, const bf16* proj, int ld, int R, float* const* conv_state, float* const* state, float* const* snap_conv,
                          float* const* snap_state, bf16* out, cudaStream_t st, int snap_init, float* const* snap_conv0) {
  using G = GdnGeom<HV>;
  HIVE_CHECK(ld >= G::kProjWidth && ld % 8 == 0, "gdn_decode_rows: projection row stride");
  DecodeRowsArgs a{{p.conv_w, p.A_log, p.dt_bias, p.norm_w, p.norm_eps, proj, ld, conv_state, state, out}, snap_state, R, snap_init};
  static const bool legacy = getenv("HIVE_QWEN_GDN_ROWS_LEGACY") && atoi(getenv("HIVE_QWEN_GDN_ROWS_LEGACY")) > 0;
  if (R <= kPrepRows && !legacy) launch_pdl(gdn_decode_rows2_kernel<HV>, dim3(dim3(1, HV)), dim3(512), 0, st, a);
  else launch_pdl(gdn_decode_rows_kernel<HV>, dim3(dim3(1, HV)), dim3(512), 0, st, a);
  launch_pdl(gdn_conv_tail_kernel<HV>, dim3(dim3((G::kConvCh + 255) / 256, 1)), dim3(256), 0, st, proj, ld, R, nullptr, conv_state, snap_conv, snap_conv0);
  CUDA_CHECK(cudaGetLastError());
}

template <int HV>
void gdn_decode_rows_multi_dyn_impl(const GdnParams& p, int ld, int P, const int* vpt, const bf16* proj, float* const* conv_state, float* const* state,
                                    float* const* snap, int snap_stride, int replay_from, bf16* out, cudaStream_t st) {
  using G = GdnGeom<HV>;
  HIVE_CHECK(P <= kMultiParts && ld >= G::kProjWidth && ld % 8 == 0, "gdn_decode_rows_multi_dyn");
  const RowsDyn m{{p.conv_w, p.A_log, p.dt_bias, p.norm_w, p.norm_eps, proj, ld, conv_state, state, out}, snap, snap_stride, replay_from};
  const int tiles = gdn_dec_tiles_for(P, replay_from > 0);
  if (tiles == 4) {
    launch_pdl(gdn_decode_rows2_dyn_split_kernel<HV, 4>, dim3(P, HV, 4), dim3(128), 0, st, m, vpt);
    launch_pdl(gdn_norm_dec_dyn_kernel<HV>, dim3(P, HV), dim3(256), 0, st, m, vpt);
  } else if (tiles == 2) {
    launch_pdl(gdn_decode_rows2_dyn_split_kernel<HV, 2>, dim3(P, HV, 2), dim3(256), 0, st, m, vpt);
    launch_pdl(gdn_norm_dec_dyn_kernel<HV>, dim3(P, HV), dim3(256), 0, st, m, vpt);
  } else {
    launch_pdl(gdn_decode_rows2_dyn_kernel<HV>, dim3(dim3(P, HV)), dim3(512), 0, st, m, vpt);
  }
  launch_pdl(gdn_conv_tail_dyn_kernel<HV>, dim3(dim3((G::kConvCh / 4 + 255) / 256, P)), dim3(256), 0, st, m, ld, vpt);
  CUDA_CHECK(cudaGetLastError());
}

template <int HV>
void gdn_decode_rows_multi_impl(const GdnParams& p, int ld, int P, const GdnRowsPart* parts, cudaStream_t st) {
  using G = GdnGeom<HV>;
  bool fit = P <= kMultiParts;
  for (int i = 0; i < P && fit; ++i) fit = parts[i].R >= 1 && parts[i].R <= kPrepRows;
  static const bool legacy = getenv("HIVE_QWEN_GDN_ROWS_LEGACY") && atoi(getenv("HIVE_QWEN_GDN_ROWS_LEGACY")) > 0;
  if (!fit || legacy) {
    for (int i = 0; i < P; ++i) {
      const GdnRowsPart& q = parts[i];
      gdn_decode_rows_impl<HV>(p, q.proj, ld, q.R, q.conv_state, q.state, q.snap_conv, q.snap_state, q.out, st, q.snap_init, q.snap_conv0);
    }
    return;
  }
  HIVE_CHECK(ld >= G::kProjWidth && ld % 8 == 0, "gdn_decode_rows_multi: projection row stride");
  RowsMulti rm{};
  TailMulti tm{};
  for (int i = 0; i < P; ++i) {
    const GdnRowsPart& q = parts[i];
    rm.a[i] = DecodeRowsArgs{{p.conv_w, p.A_log, p.dt_bias, p.norm_w, p.norm_eps, q.proj, ld, q.conv_state, q.state, q.out}, q.snap_state, q.R, q.snap_init};
    tm.a[i] = TailPart{q.proj, q.R, q.conv_state, q.snap_conv, q.snap_conv0};
  }
  const bool snap_all = P == 1 && parts[0].snap_init == 0 && parts[0].snap_state != nullptr;
  const int tiles = gdn_dec_tiles_for(P, snap_all);
  if (tiles == 4) {
    launch_pdl(gdn_decode_rows2_multi_split_kernel<HV, 4>, dim3(P, HV, 4), dim3(128), 0, st, rm);
    launch_pdl(gdn_norm_dec_multi_kernel<HV>, dim3(P, HV), dim3(256), 0, st, rm);
  } else if (tiles == 2) {
    launch_pdl(gdn_decode_rows2_multi_split_kernel<HV, 2>, dim3(P, HV, 2), dim3(256), 0, st, rm);
    launch_pdl(gdn_norm_dec_multi_kernel<HV>, dim3(P, HV), dim3(256), 0, st, rm);
  } else {
    launch_pdl(gdn_decode_rows2_multi_kernel<HV>, dim3(dim3(P, HV)), dim3(512), 0, st, rm);
  }
  launch_pdl(gdn_conv_tail_multi_kernel<HV>, dim3(dim3((G::kConvCh / 4 + 255) / 256, P)), dim3(256), 0, st, tm, ld);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

size_t gdn_workspace_bytes(int T, int v_heads) {
  HIVE_CHECK(v_heads == 48 || v_heads == 32, "gdn_workspace_bytes: unsupported v_heads");
  return T <= 0 ? 0 : ws_layout(std::min(T, kChunk), v_heads).total;
}

void gdn_forward_seq(const GdnParams& p, const bf16* proj, int ld, int T, float* conv_state, float* state, bf16* out, void* workspace,
                     size_t ws_bytes, cudaStream_t st) {
  if (T <= 0) return;
  if (p.v_heads == 32) gdn_forward_seq_impl<32>(p, proj, ld, T, conv_state, state, out, workspace, ws_bytes, st);
  else { HIVE_CHECK(p.v_heads == 48, "gdn_forward_seq: unsupported v_heads"); gdn_forward_seq_impl<48>(p, proj, ld, T, conv_state, state, out, workspace, ws_bytes, st); }
}

void gdn_decode_batch(const GdnParams& p, const bf16* proj, int ld, int M, float* const* conv_states, float* const* states, bf16* out,
                      cudaStream_t st) {
  if (M <= 0) return;
  if (p.v_heads == 32) gdn_decode_batch_impl<32>(p, proj, ld, M, conv_states, states, out, st);
  else { HIVE_CHECK(p.v_heads == 48, "gdn_decode_batch: unsupported v_heads"); gdn_decode_batch_impl<48>(p, proj, ld, M, conv_states, states, out, st); }
}

void gdn_decode_rows(const GdnParams& p, const bf16* proj, int ld, int R, float* const* conv_state, float* const* state, float* const* snap_conv,
                     float* const* snap_state, bf16* out, cudaStream_t st, int snap_init, float* const* snap_conv0) {
  if (R <= 0) return;
  if (p.v_heads == 32) gdn_decode_rows_impl<32>(p, proj, ld, R, conv_state, state, snap_conv, snap_state, out, st, snap_init, snap_conv0);
  else { HIVE_CHECK(p.v_heads == 48, "gdn_decode_rows: unsupported v_heads"); gdn_decode_rows_impl<48>(p, proj, ld, R, conv_state, state, snap_conv, snap_state, out, st, snap_init, snap_conv0); }
}

void gdn_decode_rows_multi_dyn(const GdnParams& p, int ld, int P, const int* vpt, const bf16* proj, float* const* conv_state, float* const* state,
                               float* const* snap, int snap_stride, int replay_from, bf16* out, cudaStream_t st) {
  if (P <= 0) return;
  if (p.v_heads == 32) gdn_decode_rows_multi_dyn_impl<32>(p, ld, P, vpt, proj, conv_state, state, snap, snap_stride, replay_from, out, st);
  else { HIVE_CHECK(p.v_heads == 48, "gdn_decode_rows_multi_dyn: unsupported v_heads"); gdn_decode_rows_multi_dyn_impl<48>(p, ld, P, vpt, proj, conv_state, state, snap, snap_stride, replay_from, out, st); }
}

void gdn_decode_rows_multi(const GdnParams& p, int ld, int P, const GdnRowsPart* parts, cudaStream_t st) {
  if (P <= 0) return;
  if (p.v_heads == 32) gdn_decode_rows_multi_impl<32>(p, ld, P, parts, st);
  else { HIVE_CHECK(p.v_heads == 48, "gdn_decode_rows_multi: unsupported v_heads"); gdn_decode_rows_multi_impl<48>(p, ld, P, parts, st); }
}

}  // namespace hive::qwen
