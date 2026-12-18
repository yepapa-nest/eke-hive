// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Gated DeltaProduct (GDP) linear attention kernels for Mistral Large 5:
//   - Causal depthwise conv1d (K=4 scalar register fast path, 0B stack) + SiLU on strided qkv_gate
//   - 4x Split-V Householder-3 gated delta rule recurrence on FP32 state S[H, v_dim=64, qk_dim=128]
//     (4 CTAs per head -> 96 CTAs Nano / 160 CTAs Flash, 4 rows/warp, low reg pressure, 0 spills)
//   - Mamba2 gated per-head RMSNorm (norm_before_gate = False): RMSNorm(x * silu(gate)) * w
#include "hive/ml5/ml5_kernels.h"

#include <cmath>

#include "hive/warp_reduce.cuh"

namespace hive::ml5 {

namespace {

__device__ __forceinline__ float siluf_dev(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf_dev(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_dev(float x) {
  return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

// Fast zero-stack scalar-register specialization for K_conv == 4 (all Mistral 5 Nano & Flash layers).
__global__ void gdp_conv1d_silu_k4_k(bf16* __restrict__ mixed_qkv,
                                     const bf16* __restrict__ conv_w,
                                     bf16* __restrict__ state,
                                     bf16* __restrict__ conv_snaps,
                                     int M, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const bf16* wr = conv_w + (int64_t)c * 4;
  const float w0 = bf2f(wr[0]);
  const float w1 = bf2f(wr[1]);
  const float w2 = bf2f(wr[2]);
  const float w3 = bf2f(wr[3]);
  bf16* st_row = state + (int64_t)c * 3;
  float b0 = bf2f(st_row[0]);
  float b1 = bf2f(st_row[1]);
  float b2 = bf2f(st_row[2]);

  for (int m = 0; m < M; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)m * qkv_stride + c]);
    const float acc = fmaf(cur, w3, fmaf(b2, w2, fmaf(b1, w1, b0 * w0)));
    mixed_qkv[(int64_t)m * qkv_stride + c] = f2bf(siluf_dev(acc));
    b0 = b1;
    b1 = b2;
    b2 = cur;
    if (conv_snaps && m + 1 < M) {
      bf16* snap_row = conv_snaps + ((int64_t)m * C + c) * 3;
      snap_row[0] = f2bf(b0);
      snap_row[1] = f2bf(b1);
      snap_row[2] = f2bf(b2);
    }
  }
  st_row[0] = f2bf(b0);
  st_row[1] = f2bf(b1);
  st_row[2] = f2bf(b2);
}

__global__ void gdp_conv1d_silu_batch_k4_k(bf16* __restrict__ mixed_qkv,
                                           const bf16* __restrict__ conv_w,
                                           bf16* const* __restrict__ state_ptrs,
                                           int B, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= C || b >= B) return;
  const bf16* wr = conv_w + (int64_t)c * 4;
  bf16* st_row = state_ptrs[b] + (int64_t)c * 3;
  const float b0 = bf2f(st_row[0]);
  const float b1 = bf2f(st_row[1]);
  const float b2 = bf2f(st_row[2]);
  const float cur = bf2f(mixed_qkv[(int64_t)b * qkv_stride + c]);
  const float acc = fmaf(cur, bf2f(wr[3]), fmaf(b2, bf2f(wr[2]), fmaf(b1, bf2f(wr[1]), b0 * bf2f(wr[0]))));
  mixed_qkv[(int64_t)b * qkv_stride + c] = f2bf(siluf_dev(acc));
  st_row[0] = f2bf(b1);
  st_row[1] = f2bf(b2);
  st_row[2] = f2bf(cur);
}

__global__ void gdp_conv1d_silu_k(bf16* __restrict__ mixed_qkv,
                                  const bf16* __restrict__ conv_w,
                                  bf16* __restrict__ state,
                                  bf16* __restrict__ conv_snaps,
                                  int M, int C, int qkv_stride, int K_conv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int S = K_conv - 1;
  float w[8], buf[8];
  for (int k = 0; k < K_conv; ++k) w[k] = bf2f(conv_w[(int64_t)c * K_conv + k]);
  bf16* st_row = state + (int64_t)c * S;
  for (int s = 0; s < S; ++s) buf[s] = bf2f(st_row[s]);

  for (int m = 0; m < M; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)m * qkv_stride + c]);
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc = fmaf(buf[s], w[s], acc);
    acc = fmaf(cur, w[S], acc);
    mixed_qkv[(int64_t)m * qkv_stride + c] = f2bf(siluf_dev(acc));
    for (int s = 0; s + 1 < S; ++s) buf[s] = buf[s + 1];
    if (S > 0) buf[S - 1] = cur;
    if (conv_snaps) {
      bf16* snap_row = conv_snaps + ((int64_t)m * C + c) * S;
      for (int s = 0; s < S; ++s) snap_row[s] = f2bf(buf[s]);
    }
  }
  for (int s = 0; s < S; ++s) st_row[s] = f2bf(buf[s]);
}

__global__ void gdp_conv1d_silu_batch_k(bf16* __restrict__ mixed_qkv,
                                        const bf16* __restrict__ conv_w,
                                        bf16* const* __restrict__ state_ptrs,
                                        int B, int C, int qkv_stride, int K_conv) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= C || b >= B) return;
  const int S = K_conv - 1;
  bf16* st_row = state_ptrs[b] + (int64_t)c * S;
  float acc = 0.0f;
  float buf[8];
  for (int s = 0; s < S; ++s) {
    buf[s] = bf2f(st_row[s]);
    acc = fmaf(buf[s], bf2f(conv_w[(int64_t)c * K_conv + s]), acc);
  }
  const float cur = bf2f(mixed_qkv[(int64_t)b * qkv_stride + c]);
  acc = fmaf(cur, bf2f(conv_w[(int64_t)c * K_conv + S]), acc);
  mixed_qkv[(int64_t)b * qkv_stride + c] = f2bf(siluf_dev(acc));
  for (int s = 0; s + 1 < S; ++s) st_row[s] = f2bf(buf[s + 1]);
  if (S > 0) st_row[S - 1] = f2bf(cur);
}

__global__ void gdp_conv1d_silu_multi_k4_k(bf16* __restrict__ mixed_qkv,
                                           const bf16* __restrict__ conv_w,
                                           bf16* const* __restrict__ state_ptrs,
                                           bf16* const* __restrict__ snap_ptrs,
                                           const int32_t* __restrict__ row_off_d,
                                           const int32_t* __restrict__ row_m_d,
                                           int S, int C, int qkv_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y;
  if (c >= C || s >= S) return;
  const int r0 = row_off_d[s];
  const int M = row_m_d[s];
  const bf16* wr = conv_w + (int64_t)c * 4;
  const float w0 = bf2f(wr[0]);
  const float w1 = bf2f(wr[1]);
  const float w2 = bf2f(wr[2]);
  const float w3 = bf2f(wr[3]);
  bf16* st_row = state_ptrs[s] + (int64_t)c * 3;
  bf16* snaps = snap_ptrs ? snap_ptrs[s] : nullptr;
  float b0 = bf2f(st_row[0]);
  float b1 = bf2f(st_row[1]);
  float b2 = bf2f(st_row[2]);

  for (int m = 0; m < M; ++m) {
    const float cur = bf2f(mixed_qkv[(int64_t)(r0 + m) * qkv_stride + c]);
    const float acc = fmaf(cur, w3, fmaf(b2, w2, fmaf(b1, w1, b0 * w0)));
    mixed_qkv[(int64_t)(r0 + m) * qkv_stride + c] = f2bf(siluf_dev(acc));
    b0 = b1;
    b1 = b2;
    b2 = cur;
    if (snaps && m + 1 < M) {
      bf16* snap_row = snaps + ((int64_t)m * C + c) * 3;
      snap_row[0] = f2bf(b0);
      snap_row[1] = f2bf(b1);
      snap_row[2] = f2bf(b2);
    }
  }
  st_row[0] = f2bf(b0);
  st_row[1] = f2bf(b1);
  st_row[2] = f2bf(b2);
}

// 8x Split-V Gated DeltaProduct recurrence kernel:
//   Grid: (H * 8, B_or_S). Each CTA handles 8 rows of v_dim=64 for one head h = blockIdx.x >> 3,
//   v_block = (blockIdx.x & 7) * 8. Block = 128 threads (4 warps, 2 rows/warp, 4 cols/lane).
//   Only 8 state floats/thread (S[2][4]) -> ~32 regs, 0 spills, 192 CTAs (Nano) / 320 CTAs (Flash) -> 100% SM fill!
//   MODE: 0 = single seq (M steps), 1 = batched 1-token (B seqs), 2 = batched multi-step verify (S seqs).
template <int MODE>
__global__ void __launch_bounds__(128)
gdp_recur_splitv_k(const bf16* __restrict__ mixed_qkv,
                   int qkv_stride,
                   const bf16* __restrict__ decay_beta,
                   const float* __restrict__ A_log,
                   const float* __restrict__ dt_bias,
                   bool has_lower_bound, float lower_bound,
                   float* __restrict__ single_state,
                   float* __restrict__ ssm_snaps,
                   float* const* __restrict__ batch_states,
                   float* const* __restrict__ batch_snaps,
                   const int32_t* __restrict__ row_off_d,
                   const int32_t* __restrict__ row_m_d,
                   bf16* __restrict__ out,
                   int M_or_B, int H, int num_hh) {
  constexpr int QK = 128;
  constexpr int VD = 64;
  constexpr int V_TILE = 8;
  constexpr int WARPS = 4;
  constexpr int ROWS_PER_WARP = V_TILE / WARPS;  // 2
  constexpr float kEps = 1e-6f;
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

  const int h = blockIdx.x >> 3;
  const int v_blk = (blockIdx.x & 7) * V_TILE;
  const int b = (MODE != 0) ? blockIdx.y : 0;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v0 = v_blk + warp * ROWS_PER_WARP;

  float* state_base = (MODE != 0) ? batch_states[b] : single_state;
  float* sh = state_base + (int64_t)h * VD * QK;
  float* snaps = (MODE == 0) ? ssm_snaps : ((MODE == 2 && batch_snaps) ? batch_snaps[b] : nullptr);

  float S[ROWS_PER_WARP][4];
  #pragma unroll
  for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
    const float* srow = sh + (v0 + rv) * QK + lane * 4;
    const float4 v4 = *reinterpret_cast<const float4*>(srow);
    S[rv][0] = v4.x;
    S[rv][1] = v4.y;
    S[rv][2] = v4.z;
    S[rv][3] = v4.w;
  }

  const int q_dim = H * QK;
  const int k_dim = H * num_hh * QK;
  const int db_stride = H * (1 + num_hh);
  const float neg_exp_a = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  const int t_start = (MODE == 0) ? 0 : ((MODE == 1) ? b : row_off_d[b]);
  const int t_end = (MODE == 0) ? M_or_B : ((MODE == 1) ? (b + 1) : (t_start + row_m_d[b]));

  for (int t = t_start; t < t_end; ++t) {
    const bf16* row_qkv = mixed_qkv + (int64_t)t * qkv_stride;
    const bf16* row_db = decay_beta + (int64_t)t * db_stride;

    float log_g = neg_exp_a * softplusf_dev(bf2f(row_db[h]) + bias_h);
    if (has_lower_bound && log_g < lower_bound) log_g = lower_bound;
    const float decay_fac = expf(log_g);
    #pragma unroll
    for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
      S[rv][0] *= decay_fac;
      S[rv][1] *= decay_fac;
      S[rv][2] *= decay_fac;
      S[rv][3] *= decay_fac;
    }

    for (int r = 0; r < num_hh; ++r) {
      const bf16* k_ptr = row_qkv + q_dim + ((int64_t)h * num_hh + r) * QK + lane * 4;
      const uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(k_ptr));
      float k0 = __uint_as_float(k_raw.x << 16);
      float k1 = __uint_as_float(k_raw.x & 0xFFFF0000u);
      float k2 = __uint_as_float(k_raw.y << 16);
      float k3 = __uint_as_float(k_raw.y & 0xFFFF0000u);
      float kn2 = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) kn2 += __shfl_xor_sync(0xFFFFFFFFu, kn2, d);
      const float k_inv = rsqrtf(kn2 + kEps);
      k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

      const float beta = sigmoidf_dev(bf2f(row_db[H + h * num_hh + r]));
      const bf16* v_ptr = row_qkv + q_dim + k_dim + ((int64_t)h * num_hh + r) * VD;

      #pragma unroll
      for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
        float vp = fmaf(S[rv][0], k0, fmaf(S[rv][1], k1, fmaf(S[rv][2], k2, S[rv][3] * k3)));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) vp += __shfl_xor_sync(0xFFFFFFFFu, vp, d);
        const float delta = beta * (bf2f(v_ptr[v0 + rv]) - vp);
        S[rv][0] = fmaf(delta, k0, S[rv][0]);
        S[rv][1] = fmaf(delta, k1, S[rv][1]);
        S[rv][2] = fmaf(delta, k2, S[rv][2]);
        S[rv][3] = fmaf(delta, k3, S[rv][3]);
      }
    }

    const bf16* q_ptr = row_qkv + (int64_t)h * QK + lane * 4;
    const uint2 q_raw = __ldg(reinterpret_cast<const uint2*>(q_ptr));
    float q0 = __uint_as_float(q_raw.x << 16);
    float q1 = __uint_as_float(q_raw.x & 0xFFFF0000u);
    float q2 = __uint_as_float(q_raw.y << 16);
    float q3 = __uint_as_float(q_raw.y & 0xFFFF0000u);
    float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) qn2 += __shfl_xor_sync(0xFFFFFFFFu, qn2, d);
    const float q_inv = rsqrtf(qn2 + kEps) * kScale;
    q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

    bf16* o_ptr = out + (int64_t)t * H * VD + (int64_t)h * VD;
    #pragma unroll
    for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
      float ov = fmaf(S[rv][0], q0, fmaf(S[rv][1], q1, fmaf(S[rv][2], q2, S[rv][3] * q3)));
      #pragma unroll
      for (int d = 16; d > 0; d >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, d);
      if (lane == 0) o_ptr[v0 + rv] = f2bf(ov);
    }

    if constexpr (MODE != 1) {
      if (snaps && (t + 1 < t_end)) {
        const int snap_idx = t - t_start;
        float* snap_h = snaps + ((int64_t)snap_idx * H + h) * VD * QK;
        #pragma unroll
        for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
          float* srow = snap_h + (v0 + rv) * QK + lane * 4;
          *reinterpret_cast<float4*>(srow) = make_float4(S[rv][0], S[rv][1], S[rv][2], S[rv][3]);
        }
      }
    }
  }

  #pragma unroll
  for (int rv = 0; rv < ROWS_PER_WARP; ++rv) {
    float* srow = sh + (v0 + rv) * QK + lane * 4;
    *reinterpret_cast<float4*>(srow) = make_float4(S[rv][0], S[rv][1], S[rv][2], S[rv][3]);
  }
}

__global__ void gdp_o_norm_k(const bf16* __restrict__ x, const bf16* __restrict__ gate,
                             int gate_stride, const bf16* __restrict__ weight, float eps,
                             int M, int H, int v_dim, bf16* __restrict__ out) {
  const int mh = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  const int lane = threadIdx.x & 31;
  if (mh >= M * H) return;
  const int m = mh / H;
  const int h = mh - m * H;
  const int64_t xbase = (int64_t)mh * v_dim;
  const int64_t gbase = (int64_t)m * gate_stride + (int64_t)h * v_dim;
  const int wbase = h * v_dim;

  float y0 = bf2f(x[xbase + lane]) * siluf_dev(bf2f(gate[gbase + lane]));
  float y1 = (lane + 32 < v_dim)
                 ? (bf2f(x[xbase + lane + 32]) * siluf_dev(bf2f(gate[gbase + lane + 32])))
                 : 0.0f;
  float sum2 = y0 * y0 + y1 * y1;
  for (int d = 16; d > 0; d >>= 1) sum2 += __shfl_xor_sync(0xFFFFFFFFu, sum2, d);
  const float rstd = rsqrtf(sum2 / (float)v_dim + eps);

  out[xbase + lane] = f2bf(y0 * rstd * bf2f(weight[wbase + lane]));
  if (lane + 32 < v_dim) {
    out[xbase + lane + 32] = f2bf(y1 * rstd * bf2f(weight[wbase + lane + 32]));
  }
}

}  // namespace

void ml5_gdp_conv1d_silu(bf16* mixed_qkv, const bf16* conv_w, bf16* conv_state,
                         int M, int C, int qkv_stride, int K_conv, cudaStream_t st,
                         bf16* conv_snaps) {
  if (M <= 0 || C <= 0) return;
  if (K_conv == 4) {
    gdp_conv1d_silu_k4_k<<<(C + 255) / 256, 256, 0, st>>>(mixed_qkv, conv_w, conv_state, conv_snaps, M, C, qkv_stride);
  } else {
    gdp_conv1d_silu_k<<<(C + 255) / 256, 256, 0, st>>>(mixed_qkv, conv_w, conv_state, conv_snaps, M, C, qkv_stride, K_conv);
  }
}

void ml5_gdp_conv1d_silu_batch(bf16* mixed_qkv, const bf16* conv_w, bf16* const* state_ptrs,
                               int B, int C, int qkv_stride, int K_conv, cudaStream_t st) {
  if (B <= 0 || C <= 0) return;
  dim3 g((C + 255) / 256, B);
  if (K_conv == 4) {
    gdp_conv1d_silu_batch_k4_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, state_ptrs, B, C, qkv_stride);
  } else {
    gdp_conv1d_silu_batch_k<<<g, 256, 0, st>>>(mixed_qkv, conv_w, state_ptrs, B, C, qkv_stride, K_conv);
  }
}

void ml5_gdp_conv1d_silu_multi(bf16* mixed_qkv, const bf16* conv_w,
                               bf16* const* state_ptrs, bf16* const* snap_ptrs,
                               const int32_t* row_off_d, const int32_t* row_m_d,
                               int S, int C, int qkv_stride, int K_conv, cudaStream_t st) {
  if (S <= 0 || C <= 0) return;
  HIVE_CHECK(K_conv == 4, "ml5_gdp_conv1d_silu_multi requires K_conv == 4");
  dim3 g((C + 255) / 256, S);
  gdp_conv1d_silu_multi_k4_k<<<g, 256, 0, st>>>(
      mixed_qkv, conv_w, state_ptrs, snap_ptrs, row_off_d, row_m_d, S, C, qkv_stride);
}

void ml5_gdp_recur(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                   const float* A_log, const float* dt_bias,
                   bool has_lower_bound, float lower_bound,
                   float* ssm_state, bf16* out,
                   int M, int H, int num_hh, int qk_dim, int v_dim,
                   cudaStream_t st, float* ssm_snaps) {
  if (M <= 0) return;
  HIVE_CHECK(qk_dim == 128 && v_dim == 64, "ml5_gdp_recur requires qk_dim=128 and v_dim=64");
  gdp_recur_splitv_k<0><<<dim3(H * 8, 1), 128, 0, st>>>(
      mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
      ssm_state, ssm_snaps, nullptr, nullptr, nullptr, nullptr, out, M, H, num_hh);
}

void ml5_gdp_recur_batch(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                         const float* A_log, const float* dt_bias,
                         bool has_lower_bound, float lower_bound,
                         float* const* ssm_ptrs, bf16* out,
                         int B, int H, int num_hh, int qk_dim, int v_dim,
                         cudaStream_t st) {
  if (B <= 0) return;
  HIVE_CHECK(qk_dim == 128 && v_dim == 64, "ml5_gdp_recur_batch requires qk_dim=128 and v_dim=64");
  gdp_recur_splitv_k<1><<<dim3(H * 8, B), 128, 0, st>>>(
      mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
      nullptr, nullptr, ssm_ptrs, nullptr, nullptr, nullptr, out, B, H, num_hh);
}

void ml5_gdp_recur_multi(const bf16* mixed_qkv, int qkv_stride, const bf16* decay_beta,
                         const float* A_log, const float* dt_bias,
                         bool has_lower_bound, float lower_bound,
                         float* const* ssm_ptrs, float* const* snap_ptrs,
                         const int32_t* row_off_d, const int32_t* row_m_d,
                         bf16* out, int S, int H, int num_hh, int qk_dim, int v_dim,
                         cudaStream_t st) {
  if (S <= 0) return;
  HIVE_CHECK(qk_dim == 128 && v_dim == 64, "ml5_gdp_recur_multi requires qk_dim=128 and v_dim=64");
  gdp_recur_splitv_k<2><<<dim3(H * 8, S), 128, 0, st>>>(
      mixed_qkv, qkv_stride, decay_beta, A_log, dt_bias, has_lower_bound, lower_bound,
      nullptr, nullptr, ssm_ptrs, snap_ptrs, row_off_d, row_m_d, out, S, H, num_hh);
}

void ml5_gdp_o_norm(const bf16* x, const bf16* gate, int gate_stride, const bf16* weight, float eps,
                    int M, int H, int v_dim, bf16* out, cudaStream_t st) {
  if (M <= 0) return;
  HIVE_CHECK(v_dim <= 64, "ml5_gdp_o_norm supports v_dim <= 64");
  constexpr int kWarps = 8;
  const int total = M * H;
  gdp_o_norm_k<<<(total + kWarps - 1) / kWarps, kWarps * 32, 0, st>>>(
      x, gate, gate_stride, weight, eps, M, H, v_dim, out);
}

}  // namespace hive::ml5
