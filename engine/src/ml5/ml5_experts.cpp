// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/ml5/ml5_experts.h"

#include <immintrin.h>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>

#include "hive/ckpt_quant.h"
#include "hive/clock.h"
#include "hive/kernels.h"
#include "hive/ml5/ml5_kernels.h"

namespace hive::ml5 {

namespace {

inline void ensure_dev(DevBuf& b, size_t need) {
  if (b.n < need) b.alloc(need);
}

size_t mem_available_bytes() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  size_t val = 0;
  std::string unit;
  while (f >> key >> val >> unit) {
    if (key == "MemAvailable:") return val * 1024ull;
  }
  return 0;
}

inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}

inline float e8m0_fast(uint8_t b) {
  const uint32_t bits = b ? ((uint32_t)b << 23) : 0x00400000u;
  float f;
  __builtin_memcpy(&f, &bits, 4);
  return f;
}

// Zen2/AVX2 v2 direct nibble -> FP32 unpack (no cvtph2ps):
//   w0 = elements 0..7, w1 = 16..23, w2 = 8..15, w3 = 24..31.
alignas(32) const uint8_t kV2IdxLo[32] = {
    0x00, 0x80, 0x01, 0x80, 0x08, 0x80, 0x09, 0x80, 0x04, 0x80, 0x05, 0x80, 0x0C, 0x80, 0x0D, 0x80,
    0x02, 0x80, 0x03, 0x80, 0x0A, 0x80, 0x0B, 0x80, 0x06, 0x80, 0x07, 0x80, 0x0E, 0x80, 0x0F, 0x80};
alignas(32) const uint8_t kV2IdxHi[32] = {
    0x80, 0x00, 0x80, 0x01, 0x80, 0x08, 0x80, 0x09, 0x80, 0x04, 0x80, 0x05, 0x80, 0x0C, 0x80, 0x0D,
    0x80, 0x02, 0x80, 0x03, 0x80, 0x0A, 0x80, 0x0B, 0x80, 0x06, 0x80, 0x07, 0x80, 0x0E, 0x80, 0x0F};
alignas(32) const uint8_t kV2B3[32] = {
    0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0,
    0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};
alignas(32) const uint8_t kV2B2[32] = {
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
    0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0, 0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0};

struct V2Tabs {
  __m256i lo, hi, b3, b2, m0f, zero;
  V2Tabs()
      : lo(_mm256_load_si256(reinterpret_cast<const __m256i*>(kV2IdxLo))),
        hi(_mm256_load_si256(reinterpret_cast<const __m256i*>(kV2IdxHi))),
        b3(_mm256_load_si256(reinterpret_cast<const __m256i*>(kV2B3))),
        b2(_mm256_load_si256(reinterpret_cast<const __m256i*>(kV2B2))),
        m0f(_mm256_set1_epi8(0x0F)),
        zero(_mm256_setzero_si256()) {}
};

inline void nib_to_f32x4_v2(const uint8_t* wp, const V2Tabs& t,
                            __m256& w0, __m256& w1, __m256& w2, __m256& w3) {
  const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp)));
  const __m256i lo = _mm256_and_si256(raw, t.m0f);
  const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), t.m0f);
  const __m256i x = _mm256_or_si256(_mm256_shuffle_epi8(lo, t.lo), _mm256_shuffle_epi8(hi, t.hi));
  const __m256i b3 = _mm256_shuffle_epi8(t.b3, x);
  const __m256i b2 = _mm256_shuffle_epi8(t.b2, x);
  const __m256i wl = _mm256_unpacklo_epi8(b2, b3);
  const __m256i wh = _mm256_unpackhi_epi8(b2, b3);
  w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(t.zero, wl));  // 0..7
  w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(t.zero, wl));  // 16..23
  w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(t.zero, wh));  // 8..15
  w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(t.zero, wh));  // 24..31
}

inline void e8m0_8_to_f32(const uint8_t* sp, float* dst8) {
  const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp));
  const __m256i u32 = _mm256_cvtepu8_epi32(raw8);
  const __m256i sh = _mm256_slli_epi32(u32, 23);
  const __m256i isz = _mm256_cmpeq_epi32(u32, _mm256_setzero_si256());
  const __m256i bits = _mm256_blendv_epi8(sh, _mm256_set1_epi32(0x00400000), isz);
  _mm256_storeu_ps(dst8, _mm256_castsi256_ps(bits));
}

inline float clamped_relu2_host(float x, float scale, float inv_scale) {
  if (x <= 0.0f) return 0.0f;
  float c = scale * std::tanh(x * inv_scale);
  uint16_t b = ckq::f32_bf16(c);
  uint32_t u = (uint32_t)b << 16;
  std::memcpy(&c, &u, 4);
  if (c <= 0.0f) return 0.0f;
  return c * c;
}

inline float bf16_to_f32_host(bf16 v) {
  uint16_t b = 0;
  std::memcpy(&b, &v, 2);
  uint32_t u = (uint32_t)b << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline void bf16_to_f32_avx2(const bf16* src, float* dst, size_t n) {
  const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
    const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
  }
  for (; i < n; ++i) dst[i] = bf16_to_f32_host(src[i]);
}

inline void v2_prefetch(const uint8_t* p) {
  _mm_prefetch(reinterpret_cast<const char*>(p + 2048), _MM_HINT_T0);
  _mm_prefetch(reinterpret_cast<const char*>(p + 2112), _MM_HINT_T0);
}

// Two-row unrolled AVX2 v2 GEMV over MXFP4 weights W[n0..n1, K/2] + S[n0..n1, K/32] with FP32 activation x[K].
void gemv_mxfp4_v2_1row(const uint8_t* W, const uint8_t* S, int n0, int n1, int K,
                        const float* x, float* y_out, bool accum, float out_scale) {
  const int nb = K / 32;
  const size_t w_stride = (size_t)(K / 2);
  const V2Tabs tabs;
  alignas(32) float sc0[8], sc1[8];

  int n = n0;
  for (; n + 1 < n1; n += 2) {
    const uint8_t* wr0 = W + (size_t)n * w_stride;
    const uint8_t* wr1 = wr0 + w_stride;
    const uint8_t* sr0 = S + (size_t)n * nb;
    const uint8_t* sr1 = sr0 + nb;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 7 < nb; b += 8) {
      e8m0_8_to_f32(sr0 + b, sc0);
      e8m0_8_to_f32(sr1 + b, sc1);
      v2_prefetch(wr0 + b * 16);
      v2_prefetch(wr1 + b * 16);
      for (int k = 0; k < 8; ++k) {
        const int bb = b + k;
        const float* ap = x + bb * 32;
        const __m256 a0 = _mm256_loadu_ps(ap + 0);
        const __m256 a1 = _mm256_loadu_ps(ap + 16);
        const __m256 a2 = _mm256_loadu_ps(ap + 8);
        const __m256 a3 = _mm256_loadu_ps(ap + 24);
        __m256 w0, w1, w2, w3;
        nib_to_f32x4_v2(wr0 + bb * 16, tabs, w0, w1, w2, w3);
        __m256 d0 = _mm256_mul_ps(w0, a0);
        d0 = _mm256_fmadd_ps(w1, a1, d0);
        d0 = _mm256_fmadd_ps(w2, a2, d0);
        d0 = _mm256_fmadd_ps(w3, a3, d0);
        acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(sc0[k]), acc0);

        nib_to_f32x4_v2(wr1 + bb * 16, tabs, w0, w1, w2, w3);
        __m256 d1 = _mm256_mul_ps(w0, a0);
        d1 = _mm256_fmadd_ps(w1, a1, d1);
        d1 = _mm256_fmadd_ps(w2, a2, d1);
        d1 = _mm256_fmadd_ps(w3, a3, d1);
        acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(sc1[k]), acc1);
      }
    }
    for (; b < nb; ++b) {
      const float* ap = x + b * 32;
      const __m256 a0 = _mm256_loadu_ps(ap + 0);
      const __m256 a1 = _mm256_loadu_ps(ap + 16);
      const __m256 a2 = _mm256_loadu_ps(ap + 8);
      const __m256 a3 = _mm256_loadu_ps(ap + 24);
      __m256 w0, w1, w2, w3;
      nib_to_f32x4_v2(wr0 + b * 16, tabs, w0, w1, w2, w3);
      __m256 d0 = _mm256_mul_ps(w0, a0);
      d0 = _mm256_fmadd_ps(w1, a1, d0);
      d0 = _mm256_fmadd_ps(w2, a2, d0);
      d0 = _mm256_fmadd_ps(w3, a3, d0);
      acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(e8m0_fast(sr0[b])), acc0);

      nib_to_f32x4_v2(wr1 + b * 16, tabs, w0, w1, w2, w3);
      __m256 d1 = _mm256_mul_ps(w0, a0);
      d1 = _mm256_fmadd_ps(w1, a1, d1);
      d1 = _mm256_fmadd_ps(w2, a2, d1);
      d1 = _mm256_fmadd_ps(w3, a3, d1);
      acc1 = _mm256_fmadd_ps(d1, _mm256_set1_ps(e8m0_fast(sr1[b])), acc1);
    }
    const float v0 = hsum256(acc0) * out_scale;
    const float v1 = hsum256(acc1) * out_scale;
    if (accum) {
      y_out[n] += v0;
      y_out[n + 1] += v1;
    } else {
      y_out[n] = v0;
      y_out[n + 1] = v1;
    }
  }
  for (; n < n1; ++n) {
    const uint8_t* wr0 = W + (size_t)n * w_stride;
    const uint8_t* sr0 = S + (size_t)n * nb;
    __m256 acc0 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
      const float* ap = x + b * 32;
      __m256 w0, w1, w2, w3;
      nib_to_f32x4_v2(wr0 + b * 16, tabs, w0, w1, w2, w3);
      __m256 d0 = _mm256_mul_ps(w0, _mm256_loadu_ps(ap + 0));
      d0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(ap + 16), d0);
      d0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(ap + 8), d0);
      d0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(ap + 24), d0);
      acc0 = _mm256_fmadd_ps(d0, _mm256_set1_ps(e8m0_fast(sr0[b])), acc0);
    }
    const float v0 = hsum256(acc0) * out_scale;
    if (accum) y_out[n] += v0;
    else y_out[n] = v0;
  }
}

// Compile-time R-specialized AVX2 v2 multi-row GEMV (keeps acc[R] in YMM registers, zero stack spills).
template <int R>
void gemv_mxfp4_v2_multi_t(const uint8_t* W, const uint8_t* S, int n0, int n1, int K,
                           const float* const* x_ptrs, float* const* y_ptrs,
                           bool accum, const float* scales) {
  const int nb = K / 32;
  const size_t w_stride = (size_t)(K / 2);
  const V2Tabs tabs;
  alignas(32) float sc[8];
  for (int n = n0; n < n1; ++n) {
    const uint8_t* wr = W + (size_t)n * w_stride;
    const uint8_t* sr = S + (size_t)n * nb;
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    int b = 0;
    for (; b + 7 < nb; b += 8) {
      e8m0_8_to_f32(sr + b, sc);
      v2_prefetch(wr + b * 16);
      for (int k = 0; k < 8; ++k) {
        const int bb = b + k;
        __m256 w0, w1, w2, w3;
        nib_to_f32x4_v2(wr + bb * 16, tabs, w0, w1, w2, w3);
        const __m256 sv = _mm256_broadcast_ss(sc + k);
        for (int r = 0; r < R; ++r) {
          const float* ap = x_ptrs[r] + bb * 32;
          __m256 d = _mm256_mul_ps(w0, _mm256_loadu_ps(ap + 0));
          d = _mm256_fmadd_ps(w1, _mm256_loadu_ps(ap + 16), d);
          d = _mm256_fmadd_ps(w2, _mm256_loadu_ps(ap + 8), d);
          d = _mm256_fmadd_ps(w3, _mm256_loadu_ps(ap + 24), d);
          acc[r] = _mm256_fmadd_ps(d, sv, acc[r]);
        }
      }
    }
    for (; b < nb; ++b) {
      __m256 w0, w1, w2, w3;
      nib_to_f32x4_v2(wr + b * 16, tabs, w0, w1, w2, w3);
      const __m256 sv = _mm256_set1_ps(e8m0_fast(sr[b]));
      for (int r = 0; r < R; ++r) {
        const float* ap = x_ptrs[r] + b * 32;
        __m256 d = _mm256_mul_ps(w0, _mm256_loadu_ps(ap + 0));
        d = _mm256_fmadd_ps(w1, _mm256_loadu_ps(ap + 16), d);
        d = _mm256_fmadd_ps(w2, _mm256_loadu_ps(ap + 8), d);
        d = _mm256_fmadd_ps(w3, _mm256_loadu_ps(ap + 24), d);
        acc[r] = _mm256_fmadd_ps(d, sv, acc[r]);
      }
    }
    for (int r = 0; r < R; ++r) {
      const float v = hsum256(acc[r]) * (scales ? scales[r] : 1.0f);
      if (accum) y_ptrs[r][n] += v;
      else y_ptrs[r][n] = v;
    }
  }
}

// Multi-row AVX2 v2 GEMV over rows [n0..n1): zero-spill 4-row chunks tiled over 32 output rows so
// weights stay resident in L1/L2 across chunks (supports any R >= 1 without YMM spills).
void gemv_mxfp4_v2_multi(const uint8_t* W, const uint8_t* S, int n0, int n1, int K,
                         const float* const* x_ptrs, int R,
                         float* const* y_ptrs, bool accum, const float* scales) {
  if (R == 1) {
    gemv_mxfp4_v2_1row(W, S, n0, n1, K, x_ptrs[0], y_ptrs[0], accum, scales ? scales[0] : 1.0f);
    return;
  }
  if (R == 2) { gemv_mxfp4_v2_multi_t<2>(W, S, n0, n1, K, x_ptrs, y_ptrs, accum, scales); return; }
  if (R == 3) { gemv_mxfp4_v2_multi_t<3>(W, S, n0, n1, K, x_ptrs, y_ptrs, accum, scales); return; }
  if (R == 4) { gemv_mxfp4_v2_multi_t<4>(W, S, n0, n1, K, x_ptrs, y_ptrs, accum, scales); return; }
  for (int nb0 = n0; nb0 < n1; nb0 += 32) {
    const int nb1 = std::min(nb0 + 32, n1);
    for (int r0 = 0; r0 < R; r0 += 4) {
      const int rem = std::min(4, R - r0);
      const float* sc = scales ? (scales + r0) : nullptr;
      if (rem == 4) {
        gemv_mxfp4_v2_multi_t<4>(W, S, nb0, nb1, K, x_ptrs + r0, y_ptrs + r0, accum, sc);
      } else if (rem == 3) {
        gemv_mxfp4_v2_multi_t<3>(W, S, nb0, nb1, K, x_ptrs + r0, y_ptrs + r0, accum, sc);
      } else if (rem == 2) {
        gemv_mxfp4_v2_multi_t<2>(W, S, nb0, nb1, K, x_ptrs + r0, y_ptrs + r0, accum, sc);
      } else {
        gemv_mxfp4_v2_1row(W, S, nb0, nb1, K, x_ptrs[r0], y_ptrs[r0], accum, sc ? sc[0] : 1.0f);
      }
    }
  }
}

}  // namespace

void ml5_expert_cpu_phase1(const uint8_t* rec, const Ml5ExpertLayout& L,
                           const float* const* x_ptrs, int R, float clamp_scale,
                           int i0, int i1, float* mid_flat) {
  if (R <= 0 || i0 >= i1) return;
  float* mid_ptrs[16];
  HIVE_CHECK(R <= 16, "ml5_expert_cpu_phase1 max R=16");
  for (int r = 0; r < R; ++r) mid_ptrs[r] = mid_flat + (size_t)r * L.I;
  gemv_mxfp4_v2_multi(rec + L.off_w1, rec + L.off_s1, i0, i1, L.H, x_ptrs, R, mid_ptrs, false, nullptr);
  const float inv_scale = 1.0f / clamp_scale;
  for (int r = 0; r < R; ++r) {
    float* mp = mid_ptrs[r];
    for (int i = i0; i < i1; ++i) mp[i] = clamped_relu2_host(mp[i], clamp_scale, inv_scale);
  }
}

void ml5_expert_cpu_phase2(const uint8_t* rec, const Ml5ExpertLayout& L,
                           const float* mid_flat, const float* weights, int R,
                           int h0, int h1, float* const* out_ptrs) {
  if (R <= 0 || h0 >= h1) return;
  const float* mid_cptrs[16];
  HIVE_CHECK(R <= 16, "ml5_expert_cpu_phase2 max R=16");
  for (int r = 0; r < R; ++r) mid_cptrs[r] = mid_flat + (size_t)r * L.I;
  gemv_mxfp4_v2_multi(rec + L.off_w2, rec + L.off_s2, h0, h1, L.I, mid_cptrs, R, out_ptrs, true, weights);
}

void ml5_expert_cpu_accum(const uint8_t* rec, const Ml5ExpertLayout& L,
                          const float* x_f32, float weight, float clamp_scale,
                          float* out_f32) {
  thread_local std::vector<float> mid;
  if ((int)mid.size() < L.I) mid.resize(L.I);
  const float* xp[1] = {x_f32};
  float* op[1] = {out_f32};
  ml5_expert_cpu_phase1(rec, L, xp, 1, clamp_scale, 0, L.I, mid.data());
  ml5_expert_cpu_phase2(rec, L, mid.data(), &weight, 1, 0, L.H, op);
}

void ml5_expert_cpu_accum_multi(const uint8_t* rec, const Ml5ExpertLayout& L,
                                const float* const* x_ptrs, const float* weights, int R,
                                float clamp_scale, float* const* out_ptrs) {
  if (R <= 0) return;
  if (R == 1) {
    ml5_expert_cpu_accum(rec, L, x_ptrs[0], weights[0], clamp_scale, out_ptrs[0]);
    return;
  }
  HIVE_CHECK(R <= 16, "ml5_expert_cpu_accum_multi max R=16");
  thread_local std::vector<float> mid_flat;
  if ((int)mid_flat.size() < R * L.I) mid_flat.resize((size_t)R * L.I);
  ml5_expert_cpu_phase1(rec, L, x_ptrs, R, clamp_scale, 0, L.I, mid_flat.data());
  ml5_expert_cpu_phase2(rec, L, mid_flat.data(), weights, R, 0, L.H, out_ptrs);
}

Ml5Experts::Ml5Experts(Ml5Model& model, size_t cache_bytes, int cpu_threads, int staging_slots)
    : model_(model),
      lay_(Ml5ExpertLayout::make(model.cfg().expert_latent_dim, model.cfg().expert_hidden_dim)),
      half_lay_(Ml5HalfLayout::make(lay_)),
      n_main_moe_(model.cfg().n_moe),
      n_moe_total_(model.cfg().n_moe + (model.cfg().has_mtp && model.cfg().mtp_is_moe ? 1 : 0)),
      E_(model.cfg().num_experts),
      top_k_(model.cfg().top_k),
      clamp_scale_(model.cfg().clamp_scale),
      cache_bytes_req_(cache_bytes),
      cpu_threads_(std::max(1, cpu_threads)),
      staging_slots_(std::max(4, staging_slots)) {
  mx_direct_ = !(getenv("HIVE_ML5_MX_DIRECT") && strcmp(getenv("HIVE_ML5_MX_DIRECT"), "0") == 0);
  const char* pl = getenv("HIVE_ML5_PROMOTE_PER_LAYER");
  if (pl && *pl) {
    promote_per_layer_ = std::max(0, std::min(8, atoi(pl)));
  }
  numa_split_ = (numa_available() >= 0 && numa_max_node() >= 1 && cpu_threads_ >= 2);
  by_exp_.resize(E_);
  active_exps_.reserve(E_);
  gpu_exps_.reserve(E_);
  stream_exps_.reserve(E_);

  const int total_keys = n_moe_total_ * E_;
  key_to_slot_.assign(total_keys, -1);
  key_score_.assign(total_keys, 0.0f);
  grp_pin_cap_ = 384;
  CUDA_CHECK(cudaMallocHost(&grp_ptrs_pin_, (size_t)grp_pin_cap_ * sizeof(const uint8_t*)));
  CUDA_CHECK(cudaMallocHost(&grp_off_pin_, (size_t)grp_pin_cap_ * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&grp_cnt_pin_, (size_t)grp_pin_cap_ * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&pair_row_pin_, (size_t)grp_pin_cap_ * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&pair_w_pin_, (size_t)grp_pin_cap_ * sizeof(float)));
  if (cache_bytes_req_ > 0) alloc_cache(cache_bytes_req_);
  start_workers();
}

Ml5Experts::~Ml5Experts() {
  stop_workers();
  if (copy_stream_) {
    cudaStreamSynchronize(copy_stream_);
    cudaStreamDestroy(copy_stream_);
  }
  if (comp_ev_) cudaEventDestroy(comp_ev_);
  if (prom_ev_) cudaEventDestroy(prom_ev_);
  for (auto ev : stage_ready_ev_) if (ev) cudaEventDestroy(ev);
  for (auto ev : stage_done_ev_) if (ev) cudaEventDestroy(ev);
  stage_ready_ev_.clear();
  stage_done_ev_.clear();
  for (void* p : {(void*)ids_pin_, (void*)w_pin_, (void*)x_pin_, (void*)cpu_out_pin_,
                  (void*)grp_ptrs_pin_, (void*)grp_off_pin_, (void*)grp_cnt_pin_,
                  (void*)pair_row_pin_, (void*)pair_w_pin_,
                  (void*)pre_rows_pin_, (void*)pre_w_pin_, pre_g1_pin_, pre_g2_pin_}) {
    if (p) cudaFreeHost(p);
  }
  if (slots_dev_) cudaFree(slots_dev_);
  if (stage_dev_) cudaFree(stage_dev_);
  for (int k = 0; k < 2; ++k) {
    if (half_arena_[k]) {
      numa_free(half_arena_[k], half_bytes_);
      half_arena_[k] = nullptr;
    }
  }
  if (host_arena_) {
    if (host_registered_) cudaHostUnregister(host_arena_);
    if (host_numa_interleaved_) numa_free(host_arena_, host_bytes_);
    else if (host_mmap_) munmap(host_arena_, host_bytes_);
    else if (host_pinned_) cudaFreeHost(host_arena_);
    else free(host_arena_);
  }
}

void Ml5Experts::start_workers() {
  int nw = std::min(cpu_threads_, 28);
  if (numa_split_ && nw >= 2 && (nw & 1)) --nw;
  const int nw0 = numa_split_ ? (nw / 2) : nw;
  const int nw1 = numa_split_ ? (nw - nw0) : 0;

  for (int t = 0; t < nw; ++t) {
    const int node = numa_split_ ? ((t < nw0) ? 0 : 1) : -1;
    const int lt = (node == 1) ? (t - nw0) : t;
    const int ln = (node == 1) ? nw1 : nw0;

    workers_.emplace_back([this, t, nw, node, lt, ln] {
      if (node >= 0) {
        bitmask* bm = numa_allocate_cpumask();
        if (numa_node_to_cpus(node, bm) == 0) {
          cpu_set_t cs;
          CPU_ZERO(&cs);
          for (unsigned i = 0; i < bm->size && i < CPU_SETSIZE; ++i) {
            if (numa_bitmask_isbitset(bm, i)) CPU_SET(i, &cs);
          }
          pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
        numa_free_cpumask(bm);
      }

      uint64_t my_gen = 0;
      while (true) {
        // Short spin on atomic generation (~250 us) avoids futex wake jitter between consecutive layers.
        uint64_t g = wgen_atomic_.load(std::memory_order_acquire);
        for (int sp = 0; sp < 4000 && g == my_gen; ++sp) {
          _mm_pause();
          g = wgen_atomic_.load(std::memory_order_acquire);
        }
        if (g == my_gen) {
          std::unique_lock<std::mutex> lk(wmu_);
          wcv_.wait(lk, [&] { return wstop_ || wgen_ != my_gen; });
          if (wstop_) return;
          g = wgen_;
        } else if (wstop_) {
          return;
        }
        my_gen = g;

        const auto* tasks = wtasks_;
        const float* xf = wx_f32_;
        float* out_pin = wout_pin_;
        const int M = wM_;
        const int rstride = wrow_stride_;
        const int nt = (int)tasks->size();
        const bool use_halves = (node >= 0 && half_arena_[0] != nullptr && half_arena_[1] != nullptr);
        const float inv_scale = 1.0f / clamp_scale_;

        // Phase 1: static row-stripe over W1 (100% load balanced across all workers, local NUMA DRAM when split).
        if (use_halves) {
          const int Ih = half_lay_.Ih;
          const int li0 = ((Ih / 2) * lt / ln) * 2;
          const int li1 = ((Ih / 2) * (lt + 1) / ln) * 2;
          if (li0 < li1) {
            for (int ti = 0; ti < nt; ++ti) {
              const auto& tk = (*tasks)[ti];
              const uint8_t* hr = half_rec(node, tk.key);
              const float* xp[kMaxCpuRows];
              float* mp[kMaxCpuRows];
              float* mid_flat = wmid_buf_.data() + (size_t)ti * rstride * lay_.I;
              for (int r = 0; r < tk.n_rows; ++r) {
                xp[r] = xf + (size_t)tk.rows[r] * lay_.H;
                mp[r] = mid_flat + (size_t)r * lay_.I + (size_t)node * Ih;
              }
              gemv_mxfp4_v2_multi(hr + half_lay_.off_w1, hr + half_lay_.off_s1,
                                  li0, li1, lay_.H, xp, tk.n_rows, mp, false, nullptr);
              for (int r = 0; r < tk.n_rows; ++r) {
                float* mpr = mp[r];
                for (int i = li0; i < li1; ++i) mpr[i] = clamped_relu2_host(mpr[i], clamp_scale_, inv_scale);
              }
            }
          }
        } else {
          const int i0 = ((lay_.I / 2) * t / nw) * 2;
          const int i1 = ((lay_.I / 2) * (t + 1) / nw) * 2;
          if (i0 < i1) {
            for (int ti = 0; ti < nt; ++ti) {
              const auto& tk = (*tasks)[ti];
              const float* xp[kMaxCpuRows];
              for (int r = 0; r < tk.n_rows; ++r) xp[r] = xf + (size_t)tk.rows[r] * lay_.H;
              float* mid_dst = wmid_buf_.data() + (size_t)ti * rstride * lay_.I;
              ml5_expert_cpu_phase1(host_rec(tk.key), lay_, xp, tk.n_rows, clamp_scale_, i0, i1, mid_dst);
            }
          }
        }

        // Lock-free spin barrier between Phase 1 (W1) and Phase 2 (W2).
        wphase1_done_.fetch_add(1, std::memory_order_acq_rel);
        while (wphase1_done_.load(std::memory_order_acquire) < nw) {
          _mm_pause();
        }

        // Phase 2: static 64B-aligned row-stripe over W2 writing DIRECTLY into cpu_out_pin_ (zero reduction!).
        if (use_halves) {
          const int Hh = half_lay_.Hh;
          const int lh0 = ((Hh / 16) * lt / ln) * 16;
          const int lh1 = ((Hh / 16) * (lt + 1) / ln) * 16;
          if (lh0 < lh1) {
            const int gh0 = node * Hh + lh0;
            const size_t zbytes = (size_t)(lh1 - lh0) * sizeof(float);
            for (int r = 0; r < M; ++r) std::memset(out_pin + (size_t)r * lay_.H + gh0, 0, zbytes);
            for (int ti = 0; ti < nt; ++ti) {
              const auto& tk = (*tasks)[ti];
              const uint8_t* hr = half_rec(node, tk.key);
              const float* mid_cptrs[kMaxCpuRows];
              float* out_ptrs[kMaxCpuRows];
              const float* mid_flat = wmid_buf_.data() + (size_t)ti * rstride * lay_.I;
              for (int r = 0; r < tk.n_rows; ++r) {
                mid_cptrs[r] = mid_flat + (size_t)r * lay_.I;
                out_ptrs[r] = out_pin + (size_t)tk.rows[r] * lay_.H + (size_t)node * Hh;
              }
              gemv_mxfp4_v2_multi(hr + half_lay_.off_w2, hr + half_lay_.off_s2,
                                  lh0, lh1, lay_.I, mid_cptrs, tk.n_rows, out_ptrs, true, tk.weights);
            }
          }
        } else {
          const int h0 = ((lay_.H / 16) * t / nw) * 16;
          const int h1 = ((lay_.H / 16) * (t + 1) / nw) * 16;
          if (h0 < h1) {
            const size_t zbytes = (size_t)(h1 - h0) * sizeof(float);
            for (int r = 0; r < M; ++r) std::memset(out_pin + (size_t)r * lay_.H + h0, 0, zbytes);
            for (int ti = 0; ti < nt; ++ti) {
              const auto& tk = (*tasks)[ti];
              float* op[kMaxCpuRows];
              for (int r = 0; r < tk.n_rows; ++r) op[r] = out_pin + (size_t)tk.rows[r] * lay_.H;
              const float* mid_src = wmid_buf_.data() + (size_t)ti * rstride * lay_.I;
              ml5_expert_cpu_phase2(host_rec(tk.key), lay_, mid_src, tk.weights, tk.n_rows, h0, h1, op);
            }
          }
        }

        if (wactive_atomic_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(wmu_);
          wactive_ = 0;
          wdone_.notify_one();
        }
      }
    });
  }
}

void Ml5Experts::stop_workers() {
  {
    std::lock_guard<std::mutex> lk(wmu_);
    wstop_ = true;
    ++wgen_;
    wgen_atomic_.store(wgen_, std::memory_order_release);
  }
  wcv_.notify_all();
  for (auto& t : workers_) if (t.joinable()) t.join();
  workers_.clear();
}

void Ml5Experts::build_numa_halves(int threads) {
  if (!loaded_ || !numa_split_ || all_resident_ || half_arena_[0] != nullptr) return;
  const size_t total_keys = (size_t)n_moe_total_ * E_;
  const size_t need = total_keys * half_lay_.total;
  const size_t avail = mem_available_bytes();
  if (avail > 0 && avail < need * 2 + (64ull << 30)) {
    fprintf(stderr, "[ml5] skipping NUMA half-records (need %.1f GiB, MemAvailable %.1f GiB)\n",
            (double)(need * 2) / (1024.0 * 1024.0 * 1024.0), (double)avail / (1024.0 * 1024.0 * 1024.0));
    return;
  }
  const double t0 = hive::mono_ms();
  half_bytes_ = need;
  for (int k = 0; k < 2; ++k) {
    half_arena_[k] = static_cast<uint8_t*>(numa_alloc_onnode(half_bytes_, k));
    if (!half_arena_[k]) {
      for (int j = 0; j < k; ++j) { numa_free(half_arena_[j], half_bytes_); half_arena_[j] = nullptr; }
      return;
    }
  }
  const int per = std::max(1, std::min(16, threads / 2));
  std::vector<std::thread> th;
  for (int k = 0; k < 2; ++k) {
    for (int t = 0; t < per; ++t) {
      th.emplace_back([this, k, t, per, total_keys] {
        numa_run_on_node(k);
        for (size_t key = (size_t)t; key < total_keys; key += (size_t)per) {
          const uint8_t* r = host_rec((int)key);
          uint8_t* d = half_arena_[k] + key * half_lay_.total;
          std::memcpy(d + half_lay_.off_w1, r + lay_.off_w1 + (size_t)k * half_lay_.w1_bytes, half_lay_.w1_bytes);
          std::memcpy(d + half_lay_.off_s1, r + lay_.off_s1 + (size_t)k * half_lay_.s1_bytes, half_lay_.s1_bytes);
          std::memcpy(d + half_lay_.off_w2, r + lay_.off_w2 + (size_t)k * half_lay_.w2_bytes, half_lay_.w2_bytes);
          std::memcpy(d + half_lay_.off_s2, r + lay_.off_s2 + (size_t)k * half_lay_.s2_bytes, half_lay_.s2_bytes);
        }
      });
    }
  }
  for (auto& x : th) x.join();
  fprintf(stderr, "[ml5] NUMA half-records: 2 x %.2f GiB built in %.1f ms (CPU pool %zu workers split across 2 nodes)\n",
          (double)half_bytes_ / (1024.0 * 1024.0 * 1024.0), hive::mono_ms() - t0, workers_.size());
}

void Ml5Experts::load_layer_from_ckpt(int moe_li, int sublayer_idx, bool is_mtp) {
  Checkpoint& ck = model_.ckpt();
  const std::string pfx = is_mtp
                              ? std::string("mtp_layers.0.experts.")
                              : ("layers." + std::to_string(sublayer_idx) + ".experts.");
  for (int e = 0; e < E_; ++e) {
    const std::string ep = pfx + std::to_string(e);
    const TensorInfo& w1 = ck.get(ep + ".w1.weight");
    const TensorInfo& s1 = ck.get(ep + ".w1.weight_scale");
    const TensorInfo& w2 = ck.get(ep + ".w2.weight");
    const TensorInfo& s2 = ck.get(ep + ".w2.weight_scale");
    HIVE_CHECK(w1.nbytes == lay_.w1_bytes && s1.nbytes == lay_.s1_bytes &&
                   w2.nbytes == lay_.w2_bytes && s2.nbytes == lay_.s2_bytes,
               "ML5 MXFP4 expert tensor byte size mismatch at " + ep);
    uint8_t* dst = host_arena_ + (size_t)key_of(moe_li, e) * lay_.total;
    std::memcpy(dst + lay_.off_w1, w1.data, lay_.w1_bytes);
    std::memcpy(dst + lay_.off_s1, s1.data, lay_.s1_bytes);
    std::memcpy(dst + lay_.off_w2, w2.data, lay_.w2_bytes);
    std::memcpy(dst + lay_.off_s2, s2.data, lay_.s2_bytes);
  }
}

void Ml5Experts::load_all(int threads) {
  if (loaded_) return;
  const double t0 = hive::mono_ms();
  const size_t total_keys = (size_t)n_moe_total_ * E_;
  host_bytes_ = total_keys * lay_.total;
  if (numa_available() >= 0) {
    host_arena_ = static_cast<uint8_t*>(numa_alloc_interleaved(host_bytes_));
    host_numa_interleaved_ = (host_arena_ != nullptr);
  }
  if (!host_arena_) {
    void* p = mmap(nullptr, host_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p && p != MAP_FAILED) {
      host_arena_ = static_cast<uint8_t*>(p);
      host_mmap_ = true;
    } else {
      HIVE_CHECK(posix_memalign(reinterpret_cast<void**>(&host_arena_), 4096, host_bytes_) == 0,
                 "Failed to allocate ML5 expert host arena");
    }
  }

  struct Job { int moe_li; int sub; bool is_mtp; };
  std::vector<Job> jobs;
  for (const auto& b : model_.blocks()) {
    if (b.spec.ffn != FfnKind::MoE) continue;
    const std::string apfx = "layers." + std::to_string(b.spec.attn_sublayer);
    const int sub = model_.ckpt().has(apfx + ".experts.0.w1.weight")
                        ? b.spec.attn_sublayer
                        : b.spec.ffn_sublayer;
    jobs.push_back({b.spec.moe_idx, sub, false});
  }
  if (n_moe_total_ > n_main_moe_ && model_.ckpt().has("mtp_layers.0.experts.0.w1.weight")) {
    jobs.push_back({n_main_moe_, 0, true});
  }

  for (const auto& j : jobs) {
    const std::string pfx = j.is_mtp ? "mtp_layers.0.experts." : ("layers." + std::to_string(j.sub) + ".experts.");
    for (int e = 0; e < E_; ++e) (void)model_.ckpt().get(pfx + std::to_string(e) + ".w1.weight");
  }
  std::atomic<int> next{0};
  const int nw = std::min(std::max(1, threads), (int)jobs.size());
  std::vector<std::thread> th;
  for (int t = 0; t < nw; ++t) {
    th.emplace_back([&] {
      while (true) {
        const int idx = next.fetch_add(1, std::memory_order_relaxed);
        if (idx >= (int)jobs.size()) break;
        load_layer_from_ckpt(jobs[idx].moe_li, jobs[idx].sub, jobs[idx].is_mtp);
      }
    });
  }
  for (auto& x : th) x.join();
  loaded_ = true;

  if (cudaHostRegister(host_arena_, host_bytes_, cudaHostRegisterDefault) == cudaSuccess) {
    host_pinned_ = true;
    host_registered_ = true;
  } else {
    cudaGetLastError();  // clear non-fatal registration error
    host_pinned_ = false;
  }

  if (n_slots_ >= (int)total_keys && slots_dev_) {
    CUDA_CHECK(cudaMemcpy(slots_dev_, host_arena_, total_keys * lay_.total, cudaMemcpyHostToDevice));
    for (size_t k = 0; k < total_keys; ++k) {
      key_to_slot_[k] = (int)k;
      slot_to_key_[k] = (int)k;
      slot_stamp_[k] = ++clock_;
    }
    n_resident_ = (int)total_keys;
    next_free_slot_ = (int)total_keys;
    all_resident_ = true;
    if (mx_direct_) prealloc_prefill_scratch(4096);
  } else if (n_slots_ > 0 && !all_resident_) {
    build_numa_halves(std::max(16, threads));
  }
  fprintf(stderr,
          "[ml5] loaded %zu MXFP4 experts (%.2f GiB, numa_interleave=%d, pinned=%d, all_resident=%d, mx_direct=%d) in %.1f ms\n",
          total_keys, (double)host_bytes_ / (1024.0 * 1024.0 * 1024.0),
          (int)host_numa_interleaved_, (int)host_pinned_, (int)all_resident_,
          (int)(mx_direct_ && all_resident_), hive::mono_ms() - t0);
}

void Ml5Experts::prealloc_prefill_scratch(int max_M) {
  if (max_M <= 32 || E_ > 1024) return;
  static const bool prefill_moe_v2 = [] {
    const char* v = getenv("HIVE_ML5_PREFILL_MOE_V2");
    return !(v && *v && atoi(v) == 0);
  }();
  const size_t tot_p = (size_t)max_M * (size_t)top_k_;
  const int max_descs = E_ + (int)(tot_p / 128);
  ensure_dev(pre_exp_cnt_d_, (size_t)E_ * sizeof(int32_t));
  ensure_dev(pre_exp_off_d_, (size_t)E_ * sizeof(int32_t));
  ensure_dev(pre_exp_cur_d_, (size_t)E_ * sizeof(int32_t));
  ensure_dev(gather_rows_d_, tot_p * sizeof(int32_t));
  ensure_dev(scatter_w_d_, tot_p * sizeof(float));
  if (prefill_moe_v2) {
    ensure_dev(pair_pos_d_, tot_p * sizeof(int32_t));
    const void* prev_q = x_act_q_.p;
    const void* prev_s = x_act_s_.p;
    const void* prev_ptrs = x_q_ptrs_d_.p;
    ensure_dev(x_act_q_, (size_t)max_M * lay_.H);
    ensure_dev(x_act_s_, (size_t)max_M * (lay_.H / 32));
    ensure_dev(x_q_ptrs_d_, 2 * sizeof(const uint8_t*));
    if (x_act_q_.p != prev_q || x_act_s_.p != prev_s || x_q_ptrs_d_.p != prev_ptrs) {
      const uint8_t* ptrs_h[2] = {static_cast<const uint8_t*>(x_act_q_.p),
                                  static_cast<const uint8_t*>(x_act_s_.p)};
      CUDA_CHECK(cudaMemcpy(x_q_ptrs_d_.p, ptrs_h, sizeof(ptrs_h), cudaMemcpyHostToDevice));
    }
  } else {
    ensure_dev(gather_x_d_, tot_p * lay_.H * sizeof(bf16));
    ensure_dev(x_act_q_, tot_p * lay_.H);
    ensure_dev(x_act_s_, tot_p * (lay_.H / 32));
  }
  ensure_dev(pre_mid_bf16_, tot_p * lay_.I * sizeof(bf16));
  ensure_dev(mid_q_, tot_p * lay_.I);
  ensure_dev(mid_s_, tot_p * (lay_.I / 32));
  ensure_dev(out_bf16_, tot_p * lay_.H * sizeof(bf16));
  ensure_dev(gdesc_w1_d_, (size_t)max_descs * sizeof(k::GroupDesc));
  ensure_dev(gdesc_w2_d_, (size_t)max_descs * sizeof(k::GroupDesc));
}

int Ml5Experts::alloc_cache(size_t bytes) {
  if (copy_stream_) cudaStreamSynchronize(copy_stream_);
  if (slots_dev_) {
    cudaFree(slots_dev_);
    slots_dev_ = nullptr;
  }
  if (stage_dev_) {
    cudaFree(stage_dev_);
    stage_dev_ = nullptr;
  }
  const int total_keys = n_moe_total_ * E_;
  int slots = (int)std::min<size_t>((size_t)total_keys, bytes / lay_.total);
  if (slots <= 0) {
    n_slots_ = n_resident_ = 0;
    all_resident_ = false;
    return 0;
  }
  if (!copy_stream_) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&comp_ev_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&prom_ev_, cudaEventDisableTiming));
    stage_ready_ev_.resize(staging_slots_, nullptr);
    stage_done_ev_.resize(staging_slots_, nullptr);
    for (int i = 0; i < staging_slots_; ++i) {
      CUDA_CHECK(cudaEventCreateWithFlags(&stage_ready_ev_[i], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&stage_done_ev_[i], cudaEventDisableTiming));
    }
  }
  const size_t stage_bytes = (size_t)staging_slots_ * lay_.total;
  const size_t slot_bytes = (size_t)slots * lay_.total;
  CUDA_CHECK(cudaMalloc(&slots_dev_, slot_bytes));
  if (slots < total_keys) {
    CUDA_CHECK(cudaMalloc(&stage_dev_, stage_bytes));
  }
  constexpr size_t kDirectMaxPairs = 640;
  ensure_dev(grp_ptrs_d_, kDirectMaxPairs * sizeof(const uint8_t*));
  ensure_dev(grp_off_d_, kDirectMaxPairs * sizeof(int32_t));
  ensure_dev(grp_cnt_d_, kDirectMaxPairs * sizeof(int32_t));
  ensure_dev(pair_row_d_, kDirectMaxPairs * sizeof(int32_t));
  ensure_dev(pair_w_d_, kDirectMaxPairs * sizeof(float));
  ensure_dev(n_groups_d_, sizeof(int32_t));
  ensure_dev(mid_bf16_, kDirectMaxPairs * lay_.I * sizeof(bf16));

  n_slots_ = slots;
  n_resident_ = 0;
  next_free_slot_ = 0;
  asleep_ = false;
  has_in_flight_ = false;
  std::fill(key_to_slot_.begin(), key_to_slot_.end(), -1);
  slot_to_key_.assign(slots, -1);
  slot_stamp_.assign(slots, 0);
  slot_in_flight_.assign(slots, 0);

  if (loaded_ && slots >= total_keys) {
    CUDA_CHECK(cudaMemcpy(slots_dev_, host_arena_, (size_t)total_keys * lay_.total, cudaMemcpyHostToDevice));
    for (int k = 0; k < total_keys; ++k) {
      key_to_slot_[k] = k;
      slot_to_key_[k] = k;
      slot_stamp_[k] = ++clock_;
    }
    n_resident_ = total_keys;
    next_free_slot_ = total_keys;
    all_resident_ = true;
    if (mx_direct_) prealloc_prefill_scratch(4096);
  } else {
    all_resident_ = false;
    if (loaded_ && slots < total_keys && !half_arena_[0]) {
      build_numa_halves(std::max(16, cpu_threads_));
    }
  }
  fprintf(stderr, "[ml5] expert cache: %d / %d slots (%.2f GiB, all_resident=%d, mx_direct=%d)\n",
          n_slots_, total_keys, (double)slot_bytes / (1024.0 * 1024.0 * 1024.0),
          (int)all_resident_, (int)(mx_direct_ && all_resident_));
  return n_slots_;
}

size_t Ml5Experts::sleep_release() {
  if (asleep_) return 0;
  if (copy_stream_) cudaStreamSynchronize(copy_stream_);
  slots_before_sleep_ = n_slots_;
  const size_t freed = (size_t)n_slots_ * lay_.total + (stage_dev_ ? (size_t)staging_slots_ * lay_.total : 0);
  if (slots_dev_) { cudaFree(slots_dev_); slots_dev_ = nullptr; }
  if (stage_dev_) { cudaFree(stage_dev_); stage_dev_ = nullptr; }
  n_slots_ = n_resident_ = 0;
  all_resident_ = false;
  asleep_ = true;
  has_in_flight_ = false;
  std::fill(key_to_slot_.begin(), key_to_slot_.end(), -1);
  slot_to_key_.clear();
  slot_stamp_.clear();
  slot_in_flight_.clear();
  return freed;
}

int Ml5Experts::wake_alloc(int slots, size_t reserve) {
  size_t free_b = 0, tot_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
  const size_t stage_need = (size_t)staging_slots_ * lay_.total;
  if (slots < 0) {
    if (free_b <= reserve + stage_need) return -1;
    slots = (int)((free_b - reserve - stage_need) / lay_.total);
  }
  if (slots <= 0) return -1;
  return alloc_cache((size_t)slots * lay_.total);
}

std::vector<int32_t> Ml5Experts::resident_keys_by_score() const {
  std::vector<std::pair<float, int32_t>> items;
  items.reserve(n_resident_);
  for (int s = 0; s < n_slots_; ++s) {
    if (slot_to_key_[s] >= 0) {
      items.push_back({key_score_[slot_to_key_[s]], slot_to_key_[s]});
    }
  }
  std::sort(items.begin(), items.end(), [](auto& a, auto& b) { return a.first > b.first; });
  std::vector<int32_t> out;
  out.reserve(items.size());
  for (auto& it : items) out.push_back(it.second);
  return out;
}

int Ml5Experts::warm_from_keys(const std::vector<int32_t>& keys) {
  if (!loaded_ || !slots_dev_ || asleep_) return 0;
  int warmed = 0;
  for (int32_t k : keys) {
    if (k < 0 || k >= (int)key_to_slot_.size()) continue;
    if (key_to_slot_[k] >= 0) continue;
    if (next_free_slot_ >= n_slots_) break;
    const int s = next_free_slot_++;
    CUDA_CHECK(cudaMemcpy(gpu_slot(s), host_rec(k), lay_.total, cudaMemcpyHostToDevice));
    key_to_slot_[k] = s;
    slot_to_key_[s] = k;
    slot_stamp_[s] = ++clock_;
    ++n_resident_;
    ++warmed;
  }
  return warmed;
}

int Ml5Experts::promote_one(int key, cudaStream_t st) {
  if (!slots_dev_ || n_slots_ <= 0) return -1;
  if (key_to_slot_[key] >= 0) return key_to_slot_[key];
  int slot = -1;
  if (next_free_slot_ < n_slots_) {
    slot = next_free_slot_++;
    ++n_resident_;
  } else {
    // Exponentially-decayed recency-weighted LFU-LRU (half-life ~70 steps): requires >=2 separate steps to admit and 1.5x margin to evict.
    const float cand = key_score_[key];
    if (cand < (float)(decay_scale_ * 2.0)) return -1;
    float best_sc = 1e38f;
    uint64_t best_st = UINT64_MAX;
    for (int s = 0; s < n_slots_; ++s) {
      if (slot_in_flight_[s]) continue;
      const int ok = slot_to_key_[s];
      const float sc = (ok >= 0) ? key_score_[ok] : 0.0f;
      const uint64_t ts = slot_stamp_[s];
      if (sc < best_sc || (sc == best_sc && ts < best_st)) {
        best_sc = sc;
        best_st = ts;
        slot = s;
      }
    }
    if (slot < 0) return -1;
    if (cand < best_sc * 1.5f) return -1;
    const int old_key = slot_to_key_[slot];
    if (old_key >= 0) key_to_slot_[old_key] = -1;
    ++stats_.evicted;
  }
  CUDA_CHECK(cudaMemcpyAsync(gpu_slot(slot), host_rec(key), lay_.total, cudaMemcpyHostToDevice, st));
  key_to_slot_[key] = slot;
  slot_to_key_[slot] = key;
  slot_stamp_[slot] = ++clock_;
  ++stats_.promoted;
  return slot;
}

Ml5Experts::ShortcutPending Ml5Experts::begin_shortcut_layer(int moe_li, int M, const int32_t* ids_dev,
                                                             const float* w_dev, const bf16* x_dev,
                                                             cudaStream_t st) {
  ShortcutPending pend;
  if (M <= 0 || M > 32 || all_resident_ || workers_.empty()) return pend;

  pend.active = true;
  pend.moe_li = moe_li;
  pend.M = M;
  pend.t0 = hive::mono_ms();

  if (M > pin_rows_cap_) {
    if (ids_pin_) cudaFreeHost(ids_pin_);
    if (w_pin_) cudaFreeHost(w_pin_);
    if (x_pin_) cudaFreeHost(x_pin_);
    if (cpu_out_pin_) cudaFreeHost(cpu_out_pin_);
    pin_rows_cap_ = std::max(M, 64);
    CUDA_CHECK(cudaMallocHost(&ids_pin_, (size_t)pin_rows_cap_ * top_k_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&w_pin_, (size_t)pin_rows_cap_ * top_k_ * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&x_pin_, (size_t)pin_rows_cap_ * lay_.H * sizeof(bf16)));
    CUDA_CHECK(cudaMallocHost(&cpu_out_pin_, (size_t)pin_rows_cap_ * lay_.H * sizeof(float)));
  }

  CUDA_CHECK(cudaMemcpyAsync(ids_pin_, ids_dev, (size_t)M * top_k_ * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemcpyAsync(w_pin_, w_dev, (size_t)M * top_k_ * sizeof(float), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemcpyAsync(x_pin_, x_dev, (size_t)M * lay_.H * sizeof(bf16), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  active_exps_.clear();
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < top_k_; ++k) {
      const int e = ids_pin_[m * top_k_ + k];
      if (e < 0 || e >= E_) continue;
      if (by_exp_[e].empty()) active_exps_.push_back(e);
      by_exp_[e].push_back({m, w_pin_[m * top_k_ + k]});
      ++stats_.routed;
    }
  }
  std::sort(active_exps_.begin(), active_exps_.end());

  gpu_exps_.clear();
  stream_exps_.clear();
  cpu_tasks_buf_.clear();
  if ((++layer_ticks_ % (uint64_t)std::max(1, n_main_moe_)) == 0) {
    decay_scale_ *= 1.01;
    if (decay_scale_ > 1e6) {
      const float inv = (float)(1.0 / decay_scale_);
      for (float& sc : key_score_) sc *= inv;
      decay_scale_ = 1.0;
    }
  }
  const bool is_mtp_layer = (n_moe_total_ > n_main_moe_) && (moe_li >= n_main_moe_);
  const float layer_mult = is_mtp_layer ? 4.0f : 1.0f;
  // Simultaneous CPU (R<=4) + PCIe DMA (R>=5) parallelism when M>8 maximizes combined DDR4 + PCIe bandwidth.
  const int cpu_row_cap = (M <= 8) ? kMaxCpuRows : 4;
  for (int e : active_exps_) {
    const int key = key_of(moe_li, e);
    const float inc = (by_exp_[e].size() >= 2 ? 1.5f : 1.0f) * layer_mult;
    key_score_[key] += (float)(decay_scale_ * inc);
    const int slot = key_to_slot_[key];
    if (slot >= 0) {
      slot_stamp_[slot] = ++clock_;
      gpu_exps_.push_back(e);
      stats_.hit += by_exp_[e].size();
    } else if ((int)by_exp_[e].size() <= cpu_row_cap) {
      CpuTask tk;
      tk.key = key;
      tk.n_rows = 0;
      for (const auto& p : by_exp_[e]) {
        tk.rows[tk.n_rows] = p.row;
        tk.weights[tk.n_rows] = p.w;
        ++tk.n_rows;
      }
      cpu_tasks_buf_.push_back(tk);
      stats_.cpu += by_exp_[e].size();
    } else {
      stream_exps_.push_back(e);
      stats_.streamed += by_exp_[e].size();
    }
  }

  if (!cpu_tasks_buf_.empty()) {
    pend.has_cpu = true;
    x_f32_buf_.resize((size_t)M * lay_.H);
    bf16_to_f32_avx2(x_pin_, x_f32_buf_.data(), x_f32_buf_.size());
    const int nw = (int)workers_.size();
    const int nt = (int)cpu_tasks_buf_.size();
    int max_r = 1;
    for (const auto& tk : cpu_tasks_buf_) if (tk.n_rows > max_r) max_r = tk.n_rows;
    const size_t need_mid = (size_t)nt * max_r * lay_.I;
    if (wmid_buf_.size() < need_mid) wmid_buf_.resize(need_mid);

    wtasks_ = &cpu_tasks_buf_;
    wx_f32_ = x_f32_buf_.data();
    wout_pin_ = cpu_out_pin_;
    wM_ = M;
    wrow_stride_ = max_r;
    wphase1_done_.store(0, std::memory_order_relaxed);
    wactive_atomic_.store(nw, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(wmu_);
      wactive_ = nw;
      ++wgen_;
      wgen_atomic_.store(wgen_, std::memory_order_release);
    }
    wcv_.notify_all();
  }
  return pend;
}

void Ml5Experts::finish_shortcut_layer(ShortcutPending& pend, const bf16* x_dev, float* out_f32_dev, cudaStream_t st) {
  HIVE_CHECK(pend.active, "Ml5Experts::finish_shortcut_layer called without active pending");
  pend.active = false;
  const int moe_li = pend.moe_li;
  const int M = pend.M;

  CUDA_CHECK(cudaMemsetAsync(out_f32_dev, 0, (size_t)M * lay_.H * sizeof(float), st));

  // Non-blocking poll clears finished async promotions without ever stalling the GPU compute stream.
  if (copy_stream_ && has_in_flight_) {
    if (cudaEventQuery(prom_ev_) == cudaSuccess) {
      std::fill(slot_in_flight_.begin(), slot_in_flight_.end(), 0);
      has_in_flight_ = false;
    } else if (!gpu_exps_.empty()) {
      bool need_wait = false;
      for (int e : gpu_exps_) {
        const int slot = key_to_slot_[key_of(moe_li, e)];
        if (slot >= 0 && slot < (int)slot_in_flight_.size() && slot_in_flight_[slot]) {
          need_wait = true;
          break;
        }
      }
      if (need_wait) {
        CUDA_CHECK(cudaStreamWaitEvent(st, prom_ev_, 0));
        std::fill(slot_in_flight_.begin(), slot_in_flight_.end(), 0);
        has_in_flight_ = false;
      }
    }
  }

  int ng_used = 0, np_used = 0;
  if (!gpu_exps_.empty()) {
    int ng = 0, np = 0, max_cnt = 1;
    for (int e : gpu_exps_) {
      const int slot = key_to_slot_[key_of(moe_li, e)];
      grp_ptrs_pin_[ng] = gpu_slot(slot);
      grp_off_pin_[ng] = np;
      const int c = (int)by_exp_[e].size();
      grp_cnt_pin_[ng] = c;
      if (c > max_cnt) max_cnt = c;
      for (const auto& p : by_exp_[e]) {
        pair_row_pin_[np] = p.row;
        pair_w_pin_[np] = p.w;
        ++np;
      }
      ++ng;
    }
    ensure_dev(grp_ptrs_d_, (size_t)ng * sizeof(const uint8_t*));
    ensure_dev(grp_off_d_, (size_t)ng * sizeof(int32_t));
    ensure_dev(grp_cnt_d_, (size_t)ng * sizeof(int32_t));
    ensure_dev(pair_row_d_, (size_t)np * sizeof(int32_t));
    ensure_dev(pair_w_d_, (size_t)np * sizeof(float));
    ensure_dev(mid_bf16_, (size_t)np * lay_.I * sizeof(bf16));

    CUDA_CHECK(cudaMemcpyAsync(grp_ptrs_d_.p, grp_ptrs_pin_, (size_t)ng * sizeof(const uint8_t*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(grp_off_d_.p, grp_off_pin_, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(grp_cnt_d_.p, grp_cnt_pin_, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pair_row_d_.p, pair_row_pin_, (size_t)np * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pair_w_d_.p, pair_w_pin_, (size_t)np * sizeof(float), cudaMemcpyHostToDevice, st));

    ml5_moe_mxfp4_decode_grouped(
        static_cast<const uint8_t* const*>(grp_ptrs_d_.p),
        static_cast<const int32_t*>(grp_off_d_.p),
        static_cast<const int32_t*>(grp_cnt_d_.p),
        ng, nullptr, max_cnt, lay_,
        static_cast<const int32_t*>(pair_row_d_.p),
        static_cast<const float*>(pair_w_d_.p),
        x_dev, clamp_scale_,
        static_cast<bf16*>(mid_bf16_.p), out_f32_dev, st);
    ng_used = ng;
    np_used = np;
  }

  // Rare high-fanout missed expert (R > 16 at M = 17..32): stream into staging slot using disjoint pinned slice.
  if (!stream_exps_.empty()) {
    const int n_st = (int)stream_exps_.size();
    for (int off = 0; off < n_st; off += staging_slots_) {
      const int cnt = std::min(staging_slots_, n_st - off);
      int ng = 0, np = 0, max_cnt = 1;
      for (int i = 0; i < cnt; ++i) {
        const int e = stream_exps_[off + i];
        uint8_t* dst = stage_dev_ + (size_t)i * lay_.total;
        CUDA_CHECK(cudaMemcpyAsync(dst, host_rec(key_of(moe_li, e)), lay_.total, cudaMemcpyHostToDevice, st));
        grp_ptrs_pin_[ng_used + ng] = dst;
        grp_off_pin_[ng_used + ng] = np;
        const int c = (int)by_exp_[e].size();
        grp_cnt_pin_[ng_used + ng] = c;
        if (c > max_cnt) max_cnt = c;
        for (const auto& p : by_exp_[e]) {
          pair_row_pin_[np_used + np] = p.row;
          pair_w_pin_[np_used + np] = p.w;
          ++np;
        }
        ++ng;
      }
      ensure_dev(grp_ptrs_d_, (size_t)ng * sizeof(const uint8_t*));
      ensure_dev(grp_off_d_, (size_t)ng * sizeof(int32_t));
      ensure_dev(grp_cnt_d_, (size_t)ng * sizeof(int32_t));
      ensure_dev(pair_row_d_, (size_t)np * sizeof(int32_t));
      ensure_dev(pair_w_d_, (size_t)np * sizeof(float));
      ensure_dev(mid_bf16_, (size_t)np * lay_.I * sizeof(bf16));
      CUDA_CHECK(cudaMemcpyAsync(grp_ptrs_d_.p, grp_ptrs_pin_ + ng_used, (size_t)ng * sizeof(const uint8_t*), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(grp_off_d_.p, grp_off_pin_ + ng_used, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(grp_cnt_d_.p, grp_cnt_pin_ + ng_used, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(pair_row_d_.p, pair_row_pin_ + np_used, (size_t)np * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(pair_w_d_.p, pair_w_pin_ + np_used, (size_t)np * sizeof(float), cudaMemcpyHostToDevice, st));
      ml5_moe_mxfp4_decode_grouped(
          static_cast<const uint8_t* const*>(grp_ptrs_d_.p),
          static_cast<const int32_t*>(grp_off_d_.p),
          static_cast<const int32_t*>(grp_cnt_d_.p),
          ng, nullptr, max_cnt, lay_,
          static_cast<const int32_t*>(pair_row_d_.p),
          static_cast<const float*>(pair_w_d_.p),
          x_dev, clamp_scale_,
          static_cast<bf16*>(mid_bf16_.p), out_f32_dev, st);
      ng_used += ng;
      np_used += np;
    }
  }

  if (pend.has_cpu) {
    const double tc0 = hive::mono_ms();
    while (wactive_atomic_.load(std::memory_order_acquire) > 0) _mm_pause();
    const size_t n_el = (size_t)M * lay_.H;
    ensure_dev(cpu_out_d_, n_el * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(cpu_out_d_.p, cpu_out_pin_, n_el * sizeof(float), cudaMemcpyHostToDevice, st));
    ml5_add_f32_inplace(out_f32_dev, static_cast<const float*>(cpu_out_d_.p), (int64_t)n_el, st);

    if (n_slots_ > 0 && !all_resident_ && (promote_per_layer_ > 0 || next_free_slot_ < n_slots_)) {
      cudaStream_t pstream = copy_stream_ ? copy_stream_ : st;
      bool gated = false;
      pending_cpu_keys_.clear();
      for (const auto& tk : cpu_tasks_buf_) if (key_to_slot_[tk.key] < 0) pending_cpu_keys_.push_back(tk.key);
      for (int e : stream_exps_) { const int k = key_of(moe_li, e); if (key_to_slot_[k] < 0) pending_cpu_keys_.push_back(k); }
      std::sort(pending_cpu_keys_.begin(), pending_cpu_keys_.end(),
                [&](int a, int b) { return key_score_[a] > key_score_[b]; });
      const int max_prom = (next_free_slot_ < n_slots_) ? (int)pending_cpu_keys_.size() : promote_per_layer_;
      int n_prom = 0;
      for (int k : pending_cpu_keys_) {
        if (copy_stream_ && !gated) {
          CUDA_CHECK(cudaEventRecord(comp_ev_, st));
          CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, comp_ev_, 0));
          gated = true;
        }
        const int slot = promote_one(k, pstream);
        if (slot >= 0) {
          if (copy_stream_ && slot < (int)slot_in_flight_.size()) {
            slot_in_flight_[slot] = 1;
            has_in_flight_ = true;
          }
          if (++n_prom >= max_prom) break;
        }
      }
      if (copy_stream_ && gated && n_prom > 0) {
        CUDA_CHECK(cudaEventRecord(prom_ev_, copy_stream_));
      }
    }
    stats_.ms_cpu += hive::mono_ms() - tc0;
  } else if (!stream_exps_.empty() && n_slots_ > 0 && !all_resident_ && (promote_per_layer_ > 0 || next_free_slot_ < n_slots_)) {
    cudaStream_t pstream = copy_stream_ ? copy_stream_ : st;
    bool gated = false;
    pending_cpu_keys_.clear();
    for (int e : stream_exps_) { const int k = key_of(moe_li, e); if (key_to_slot_[k] < 0) pending_cpu_keys_.push_back(k); }
    std::sort(pending_cpu_keys_.begin(), pending_cpu_keys_.end(),
              [&](int a, int b) { return key_score_[a] > key_score_[b]; });
    const int max_prom = (next_free_slot_ < n_slots_) ? (int)pending_cpu_keys_.size() : promote_per_layer_;
    int n_prom = 0;
    for (int k : pending_cpu_keys_) {
      if (copy_stream_ && !gated) {
        CUDA_CHECK(cudaEventRecord(comp_ev_, st));
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, comp_ev_, 0));
        gated = true;
      }
      const int slot = promote_one(k, pstream);
      if (slot >= 0) {
        if (copy_stream_ && slot < (int)slot_in_flight_.size()) {
          slot_in_flight_[slot] = 1;
          has_in_flight_ = true;
        }
        if (++n_prom >= max_prom) break;
      }
    }
    if (copy_stream_ && gated && n_prom > 0) {
      CUDA_CHECK(cudaEventRecord(prom_ev_, copy_stream_));
    }
  }

  for (int e : active_exps_) by_exp_[e].clear();
  stats_.ms_layer += hive::mono_ms() - pend.t0;
}

void Ml5Experts::run_layer(int moe_li, int M, const int32_t* ids_dev, const float* w_dev,
                           const bf16* x_dev, float* out_f32_dev, cudaStream_t st) {
  if (M <= 0) return;

  // Fast Zero-Sync GPU-Direct path for 100%-resident decode, verify, & short prefills (M <= 64, CUDA-Graph safe!).
  if (mx_direct_ && all_resident_ && M <= 64 && M * top_k_ <= 640) {
    CUDA_CHECK(cudaMemsetAsync(out_f32_dev, 0, (size_t)M * lay_.H * sizeof(float), st));
    const uint8_t* layer_base = slots_dev_ + (size_t)moe_li * E_ * lay_.total;
    ml5_mx_direct_group(ids_dev, w_dev, layer_base, lay_, M, top_k_, E_,
                        static_cast<const uint8_t**>(grp_ptrs_d_.p),
                        static_cast<int32_t*>(grp_off_d_.p),
                        static_cast<int32_t*>(grp_cnt_d_.p),
                        static_cast<int32_t*>(pair_row_d_.p),
                        static_cast<float*>(pair_w_d_.p),
                        static_cast<int32_t*>(n_groups_d_.p), st);
    ml5_moe_mxfp4_decode_grouped(
        static_cast<const uint8_t* const*>(grp_ptrs_d_.p),
        static_cast<const int32_t*>(grp_off_d_.p),
        static_cast<const int32_t*>(grp_cnt_d_.p),
        M * top_k_, static_cast<const int32_t*>(n_groups_d_.p), M,
        lay_,
        static_cast<const int32_t*>(pair_row_d_.p),
        static_cast<const float*>(pair_w_d_.p),
        x_dev, clamp_scale_,
        static_cast<bf16*>(mid_bf16_.p), out_f32_dev, st);
    stats_.routed += (uint64_t)M * top_k_;
    stats_.hit += (uint64_t)M * top_k_;
    return;
  }

  // Zero-Sync GPU-Direct 1-shot prefill MoE for 100%-resident models (eliminates 28 host syncs + CPU sorts/chunk).
  static const bool mx_prefill_direct = [] {
    const char* v = getenv("HIVE_ML5_MX_PREFILL_DIRECT");
    return !(v && *v && atoi(v) == 0);
  }();
  static const bool prefill_moe_v2 = [] {
    const char* v = getenv("HIVE_ML5_PREFILL_MOE_V2");
    return !(v && *v && atoi(v) == 0);
  }();
  static const int moe_tile_cfg = [] {
    const char* v = getenv("HIVE_ML5_MOE_TILE");
    return (v && *v) ? atoi(v) : 0;  // 0 = auto (M<=512 -> 32, M>512 -> 64); or explicit 32/64/128
  }();
  static const bool moe_fuse_w1 = [] {
    const char* v = getenv("HIVE_ML5_MOE_FUSE_W1");
    return !(v && *v && atoi(v) == 0);
  }();
  if (mx_prefill_direct && mx_direct_ && all_resident_ && M > 64 && M <= 4096 && E_ <= 1024) {
    const size_t tot_p = (size_t)M * (size_t)top_k_;
    int tile_m = 64;
    if (moe_tile_cfg == 32 || moe_tile_cfg == 64 || moe_tile_cfg == 128) {
      tile_m = moe_tile_cfg;
    } else {
      tile_m = (M <= 512) ? 32 : 64;
    }
    const int max_descs = E_ + (int)(tot_p / tile_m);
    ensure_dev(pre_exp_cnt_d_, (size_t)E_ * sizeof(int32_t));
    ensure_dev(pre_exp_off_d_, (size_t)E_ * sizeof(int32_t));
    ensure_dev(pre_exp_cur_d_, (size_t)E_ * sizeof(int32_t));
    ensure_dev(gather_rows_d_, tot_p * sizeof(int32_t));
    ensure_dev(scatter_w_d_, tot_p * sizeof(float));
    if (!moe_fuse_w1 || !prefill_moe_v2) {
      ensure_dev(pre_mid_bf16_, tot_p * lay_.I * sizeof(bf16));
    }
    ensure_dev(mid_q_, tot_p * lay_.I);
    ensure_dev(mid_s_, tot_p * (lay_.I / 32));
    ensure_dev(out_bf16_, tot_p * lay_.H * sizeof(bf16));
    ensure_dev(gdesc_w1_d_, (size_t)max_descs * sizeof(k::GroupDesc));
    ensure_dev(gdesc_w2_d_, (size_t)max_descs * sizeof(k::GroupDesc));

    const uint8_t* layer_base = slots_dev_ + (size_t)moe_li * E_ * lay_.total;
    const auto* g1 = static_cast<const k::GroupDesc*>(gdesc_w1_d_.p);
    const auto* g2 = static_cast<const k::GroupDesc*>(gdesc_w2_d_.p);
    const int32_t* r_ptr = static_cast<const int32_t*>(gather_rows_d_.p);
    const float* w_ptr = static_cast<const float*>(scatter_w_d_.p);

    if (prefill_moe_v2) {
      ensure_dev(pair_pos_d_, tot_p * sizeof(int32_t));
      const void* prev_q = x_act_q_.p;
      const void* prev_s = x_act_s_.p;
      const void* prev_ptrs = x_q_ptrs_d_.p;
      ensure_dev(x_act_q_, (size_t)M * lay_.H);
      ensure_dev(x_act_s_, (size_t)M * (lay_.H / 32));
      ensure_dev(x_q_ptrs_d_, 2 * sizeof(const uint8_t*));
      if (x_act_q_.p != prev_q || x_act_s_.p != prev_s || x_q_ptrs_d_.p != prev_ptrs) {
        const uint8_t* ptrs_h[2] = {static_cast<const uint8_t*>(x_act_q_.p),
                                    static_cast<const uint8_t*>(x_act_s_.p)};
        CUDA_CHECK(cudaMemcpyAsync(x_q_ptrs_d_.p, ptrs_h, sizeof(ptrs_h), cudaMemcpyHostToDevice, st));
      }
      ml5_mx_prefill_group(ids_dev, w_dev, layer_base, lay_, M, top_k_, E_, max_descs,
                           static_cast<int32_t*>(pre_exp_cnt_d_.p),
                           static_cast<int32_t*>(pre_exp_off_d_.p),
                           static_cast<int32_t*>(pre_exp_cur_d_.p),
                           static_cast<int32_t*>(gather_rows_d_.p),
                           static_cast<float*>(scatter_w_d_.p),
                           gdesc_w1_d_.p, gdesc_w2_d_.p, st,
                           static_cast<int32_t*>(pair_pos_d_.p), tile_m);
      // Quantize x_dev [M, H] ONCE (10x less quant work + 100% L2-resident direct rref loads in W1 GEMM).
      k::act_quant_fp8(x_dev, M, lay_.H,
                       static_cast<uint8_t*>(x_act_q_.p), static_cast<uint8_t*>(x_act_s_.p), st);
      const auto* a_base_d = static_cast<const uint8_t* const*>(x_q_ptrs_d_.p);
      const auto* s_base_d = a_base_d + 1;
      if (moe_fuse_w1) {
        // Register-fused W1 + clamped_relu2 + MXFP8 quant: skips 17.4 GB pre_mid_bf16 DRAM traffic & separate quant kernel!
        k::gemm_bs_mx_tiled_grouped_ex(g1, max_descs, 1, tile_m, a_base_d, s_base_d, r_ptr,
                                       nullptr, nullptr, lay_.I, lay_.H,
                                       nullptr, nullptr,
                                       static_cast<uint8_t*>(mid_q_.p), static_cast<uint8_t*>(mid_s_.p),
                                       clamp_scale_, st);
      } else {
        k::gemm_bs_mx_tiled_grouped_ex(g1, max_descs, 1, tile_m, a_base_d, s_base_d, r_ptr,
                                       nullptr, nullptr, lay_.I, lay_.H,
                                       static_cast<bf16*>(pre_mid_bf16_.p), nullptr,
                                       nullptr, nullptr, 0.f, st);
        ml5_clamped_relu2_quant_fp8(static_cast<const bf16*>(pre_mid_bf16_.p),
                                    static_cast<uint8_t*>(mid_q_.p), static_cast<uint8_t*>(mid_s_.p),
                                    (int)tot_p, lay_.I, clamp_scale_, st);
      }
      k::gemm_bs_mx_tiled_grouped_ex(g2, max_descs, 1, tile_m, nullptr, nullptr, nullptr,
                                     static_cast<const uint8_t*>(mid_q_.p), static_cast<const uint8_t*>(mid_s_.p),
                                     lay_.H, lay_.I, static_cast<bf16*>(out_bf16_.p), nullptr,
                                     nullptr, nullptr, 0.f, st);
      ml5_gather_sum_weighted_bf16(static_cast<const bf16*>(out_bf16_.p),
                                   static_cast<const int32_t*>(pair_pos_d_.p), w_dev,
                                   M, top_k_, lay_.H, out_f32_dev, st);
    } else {
      CUDA_CHECK(cudaMemsetAsync(out_f32_dev, 0, (size_t)M * lay_.H * sizeof(float), st));
      ensure_dev(gather_x_d_, tot_p * lay_.H * sizeof(bf16));
      ensure_dev(x_act_q_, tot_p * lay_.H);
      ensure_dev(x_act_s_, tot_p * (lay_.H / 32));
      ml5_mx_prefill_group(ids_dev, w_dev, layer_base, lay_, M, top_k_, E_, max_descs,
                           static_cast<int32_t*>(pre_exp_cnt_d_.p),
                           static_cast<int32_t*>(pre_exp_off_d_.p),
                           static_cast<int32_t*>(pre_exp_cur_d_.p),
                           static_cast<int32_t*>(gather_rows_d_.p),
                           static_cast<float*>(scatter_w_d_.p),
                           gdesc_w1_d_.p, gdesc_w2_d_.p, st,
                           nullptr, tile_m);
      ml5_gather_rows_bf16(x_dev, r_ptr, (int)tot_p, lay_.H, static_cast<bf16*>(gather_x_d_.p), st);
      k::act_quant_fp8(static_cast<const bf16*>(gather_x_d_.p), (int)tot_p, lay_.H,
                       static_cast<uint8_t*>(x_act_q_.p), static_cast<uint8_t*>(x_act_s_.p), st);
      k::gemm_bs_mx_tiled_grouped_ex(g1, max_descs, 1, tile_m, nullptr, nullptr, nullptr,
                                     static_cast<const uint8_t*>(x_act_q_.p), static_cast<const uint8_t*>(x_act_s_.p),
                                     lay_.I, lay_.H, static_cast<bf16*>(pre_mid_bf16_.p), nullptr,
                                     nullptr, nullptr, 0.f, st);
      ml5_clamped_relu2_quant_fp8(static_cast<const bf16*>(pre_mid_bf16_.p),
                                  static_cast<uint8_t*>(mid_q_.p), static_cast<uint8_t*>(mid_s_.p),
                                  (int)tot_p, lay_.I, clamp_scale_, st);
      k::gemm_bs_mx_tiled_grouped_ex(g2, max_descs, 1, tile_m, nullptr, nullptr, nullptr,
                                     static_cast<const uint8_t*>(mid_q_.p), static_cast<const uint8_t*>(mid_s_.p),
                                     lay_.H, lay_.I, static_cast<bf16*>(out_bf16_.p), nullptr,
                                     nullptr, nullptr, 0.f, st);
      ml5_scatter_add_weighted_bf16(static_cast<const bf16*>(out_bf16_.p),
                                    r_ptr, w_ptr, (int)tot_p, lay_.H, out_f32_dev, st);
    }
    stats_.routed += (uint64_t)tot_p;
    stats_.hit += (uint64_t)tot_p;
    return;
  }

  CUDA_CHECK(cudaMemsetAsync(out_f32_dev, 0, (size_t)M * lay_.H * sizeof(float), st));

  const double t0 = hive::mono_ms();
  if (M > pin_rows_cap_) {
    if (ids_pin_) cudaFreeHost(ids_pin_);
    if (w_pin_) cudaFreeHost(w_pin_);
    if (x_pin_) cudaFreeHost(x_pin_);
    if (cpu_out_pin_) cudaFreeHost(cpu_out_pin_);
    pin_rows_cap_ = std::max(M, 64);
    CUDA_CHECK(cudaMallocHost(&ids_pin_, (size_t)pin_rows_cap_ * top_k_ * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&w_pin_, (size_t)pin_rows_cap_ * top_k_ * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&x_pin_, (size_t)pin_rows_cap_ * lay_.H * sizeof(bf16)));
    CUDA_CHECK(cudaMallocHost(&cpu_out_pin_, (size_t)pin_rows_cap_ * lay_.H * sizeof(float)));
  }

  const bool may_cpu = (!all_resident_ && !workers_.empty() && M <= 64);
  CUDA_CHECK(cudaMemcpyAsync(ids_pin_, ids_dev, (size_t)M * top_k_ * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemcpyAsync(w_pin_, w_dev, (size_t)M * top_k_ * sizeof(float), cudaMemcpyDeviceToHost, st));
  if (may_cpu) {
    CUDA_CHECK(cudaMemcpyAsync(x_pin_, x_dev, (size_t)M * lay_.H * sizeof(bf16), cudaMemcpyDeviceToHost, st));
  }
  CUDA_CHECK(cudaStreamSynchronize(st));

  active_exps_.clear();
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < top_k_; ++k) {
      const int e = ids_pin_[m * top_k_ + k];
      if (e < 0 || e >= E_) continue;
      if (by_exp_[e].empty()) active_exps_.push_back(e);
      by_exp_[e].push_back({m, w_pin_[m * top_k_ + k]});
      ++stats_.routed;
    }
  }
  std::sort(active_exps_.begin(), active_exps_.end());

  gpu_exps_.clear();
  stream_exps_.clear();
  cpu_tasks_buf_.clear();

  const bool is_decode_step = (M <= 32);
  if (is_decode_step && (++layer_ticks_ % (uint64_t)std::max(1, n_main_moe_)) == 0) {
    decay_scale_ *= 1.01;
    if (decay_scale_ > 1e6) {
      const float inv = (float)(1.0 / decay_scale_);
      for (float& sc : key_score_) sc *= inv;
      decay_scale_ = 1.0;
    }
  }
  const bool is_mtp_layer = (n_moe_total_ > n_main_moe_) && (moe_li >= n_main_moe_);
  const float layer_mult = is_mtp_layer ? 4.0f : 1.0f;
  // Hybrid routing: decode (M<=8 -> R<=16 CPU, M=9..32 -> R<=4 CPU + R>=5 PCIe DMA); small prefill (M<=64 -> R<=2 CPU).
  const int cpu_row_cap = (M <= 8) ? kMaxCpuRows : ((M <= 32) ? 4 : 2);
  int gpu_pairs = 0;
  for (int e : active_exps_) {
    const int key = key_of(moe_li, e);
    if (is_decode_step) {
      const float inc = (by_exp_[e].size() >= 2 ? 1.5f : 1.0f) * layer_mult;
      key_score_[key] += (float)(decay_scale_ * inc);
    } else {
      // Gentle prefill credit avoids locking out decode experts after large Vision/long-context prefills.
      const float pf_w = (next_free_slot_ < n_slots_) ? 0.25f : 0.15f;
      key_score_[key] += (float)(decay_scale_ * pf_w);
    }
    const int slot = key_to_slot_[key];
    if (slot >= 0) {
      slot_stamp_[slot] = ++clock_;
      gpu_exps_.push_back(e);
      gpu_pairs += (int)by_exp_[e].size();
      stats_.hit += by_exp_[e].size();
    } else if (may_cpu && (int)by_exp_[e].size() <= cpu_row_cap) {
      CpuTask tk;
      tk.key = key;
      tk.n_rows = 0;
      for (const auto& p : by_exp_[e]) {
        tk.rows[tk.n_rows] = p.row;
        tk.weights[tk.n_rows] = p.w;
        ++tk.n_rows;
      }
      cpu_tasks_buf_.push_back(tk);
      stats_.cpu += by_exp_[e].size();
    } else {
      stream_exps_.push_back(e);
      stats_.streamed += by_exp_[e].size();
    }
  }

  // Launch 2-NUMA CPU workers asynchronously BEFORE GPU kernels so CPU and GPU overlap!
  if (!cpu_tasks_buf_.empty()) {
    x_f32_buf_.resize((size_t)M * lay_.H);
    bf16_to_f32_avx2(x_pin_, x_f32_buf_.data(), x_f32_buf_.size());
    const int nw = (int)workers_.size();
    const int nt = (int)cpu_tasks_buf_.size();
    int max_r = 1;
    for (const auto& tk : cpu_tasks_buf_) if (tk.n_rows > max_r) max_r = tk.n_rows;
    const size_t need_mid = (size_t)nt * max_r * lay_.I;
    if (wmid_buf_.size() < need_mid) wmid_buf_.resize(need_mid);

    wtasks_ = &cpu_tasks_buf_;
    wx_f32_ = x_f32_buf_.data();
    wout_pin_ = cpu_out_pin_;
    wM_ = M;
    wrow_stride_ = max_r;
    wphase1_done_.store(0, std::memory_order_relaxed);
    wactive_atomic_.store(nw, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(wmu_);
      wactive_ = nw;
      ++wgen_;
      wgen_atomic_.store(wgen_, std::memory_order_release);
    }
    wcv_.notify_all();
  }

  // Non-blocking poll clears finished async promotions without stalling compute.
  if (copy_stream_ && has_in_flight_) {
    if (cudaEventQuery(prom_ev_) == cudaSuccess) {
      std::fill(slot_in_flight_.begin(), slot_in_flight_.end(), 0);
      has_in_flight_ = false;
    } else if (!gpu_exps_.empty()) {
      bool need_wait = false;
      for (int e : gpu_exps_) {
        const int slot = key_to_slot_[key_of(moe_li, e)];
        if (slot >= 0 && slot < (int)slot_in_flight_.size() && slot_in_flight_[slot]) {
          need_wait = true;
          break;
        }
      }
      if (need_wait) {
        CUDA_CHECK(cudaStreamWaitEvent(st, prom_ev_, 0));
        std::fill(slot_in_flight_.begin(), slot_in_flight_.end(), 0);
        has_in_flight_ = false;
      }
    }
  }

  const bool fast_decode_gpu = (M <= 32 && gpu_pairs <= grp_pin_cap_ && stream_exps_.empty());
  if (fast_decode_gpu && !gpu_exps_.empty()) {
    int ng = 0, np = 0, max_cnt = 1;
    for (int e : gpu_exps_) {
      const int slot = key_to_slot_[key_of(moe_li, e)];
      grp_ptrs_pin_[ng] = gpu_slot(slot);
      grp_off_pin_[ng] = np;
      const int c = (int)by_exp_[e].size();
      grp_cnt_pin_[ng] = c;
      if (c > max_cnt) max_cnt = c;
      for (const auto& p : by_exp_[e]) {
        pair_row_pin_[np] = p.row;
        pair_w_pin_[np] = p.w;
        ++np;
      }
      ++ng;
    }
    ensure_dev(grp_ptrs_d_, (size_t)ng * sizeof(const uint8_t*));
    ensure_dev(grp_off_d_, (size_t)ng * sizeof(int32_t));
    ensure_dev(grp_cnt_d_, (size_t)ng * sizeof(int32_t));
    ensure_dev(pair_row_d_, (size_t)np * sizeof(int32_t));
    ensure_dev(pair_w_d_, (size_t)np * sizeof(float));
    ensure_dev(mid_bf16_, (size_t)np * lay_.I * sizeof(bf16));

    CUDA_CHECK(cudaMemcpyAsync(grp_ptrs_d_.p, grp_ptrs_pin_, (size_t)ng * sizeof(const uint8_t*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(grp_off_d_.p, grp_off_pin_, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(grp_cnt_d_.p, grp_cnt_pin_, (size_t)ng * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pair_row_d_.p, pair_row_pin_, (size_t)np * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pair_w_d_.p, pair_w_pin_, (size_t)np * sizeof(float), cudaMemcpyHostToDevice, st));

    ml5_moe_mxfp4_decode_grouped(
        static_cast<const uint8_t* const*>(grp_ptrs_d_.p),
        static_cast<const int32_t*>(grp_off_d_.p),
        static_cast<const int32_t*>(grp_cnt_d_.p),
        ng, nullptr, max_cnt, lay_,
        static_cast<const int32_t*>(pair_row_d_.p),
        static_cast<const float*>(pair_w_d_.p),
        x_dev, clamp_scale_,
        static_cast<bf16*>(mid_bf16_.p), out_f32_dev, st);
  } else if (!gpu_exps_.empty() || !stream_exps_.empty()) {
    // Prefill MoE 100% SM120 Hardware MXFP4 Tensor Core grouped path with persistent pinned metadata.
    // Compute total pairs/descriptors across gpu_exps_ + stream_exps_ once so all sub-batches use disjoint pinned slices.
    size_t grand_pairs = 0, grand_descs = 0;
    for (int e : gpu_exps_) {
      const size_t R = by_exp_[e].size();
      grand_pairs += R;
      grand_descs += (R <= 8) ? 1 : ((R + 127) / 128);
    }
    for (int e : stream_exps_) {
      const size_t R = by_exp_[e].size();
      grand_pairs += R;
      grand_descs += (R <= 8) ? 1 : ((R + 127) / 128);
    }
    if (grand_pairs > pre_pair_cap_) {
      if (pre_rows_pin_) cudaFreeHost(pre_rows_pin_);
      if (pre_w_pin_) cudaFreeHost(pre_w_pin_);
      pre_pair_cap_ = std::max(grand_pairs, (size_t)16384);
      CUDA_CHECK(cudaMallocHost(&pre_rows_pin_, pre_pair_cap_ * sizeof(int32_t)));
      CUDA_CHECK(cudaMallocHost(&pre_w_pin_, pre_pair_cap_ * sizeof(float)));
    }
    if (grand_descs > pre_desc_cap_) {
      if (pre_g1_pin_) cudaFreeHost(pre_g1_pin_);
      if (pre_g2_pin_) cudaFreeHost(pre_g2_pin_);
      pre_desc_cap_ = std::max(grand_descs, (size_t)4096);
      CUDA_CHECK(cudaMallocHost(&pre_g1_pin_, pre_desc_cap_ * sizeof(k::GroupDesc)));
      CUDA_CHECK(cudaMallocHost(&pre_g2_pin_, pre_desc_cap_ * sizeof(k::GroupDesc)));
    }
    auto* g1_pin_base = static_cast<k::GroupDesc*>(pre_g1_pin_);
    auto* g2_pin_base = static_cast<k::GroupDesc*>(pre_g2_pin_);
    size_t pair_off = 0, desc_off = 0;

    auto run_tc_pinned = [&](const std::vector<const uint8_t*>& rec_ptrs,
                             const std::vector<int>& exp_ids) {
      if (exp_ids.empty()) return;
      constexpr size_t kMaxBatchPairs = 8192;
      // Pre-size prefill scratch once across all sub-batches before launching kernels so
      // mid-loop reallocation cannot stall the stream or touch decode-graphed mid_bf16_.
      size_t max_tot_p = 0, max_n_tot = 0;
      for (size_t scan = 0; scan < exp_ids.size();) {
        size_t end_s = scan, tot_p_s = 0, n_tot_s = 0;
        while (end_s < exp_ids.size()) {
          const size_t sz = by_exp_[exp_ids[end_s]].size();
          if (tot_p_s > 0 && tot_p_s + sz > kMaxBatchPairs) break;
          tot_p_s += sz;
          n_tot_s += (sz <= 8) ? 1 : ((sz + 127) / 128);
          ++end_s;
        }
        if (tot_p_s > max_tot_p) max_tot_p = tot_p_s;
        if (n_tot_s > max_n_tot) max_n_tot = n_tot_s;
        scan = end_s;
      }
      ensure_dev(gather_rows_d_, max_tot_p * sizeof(int32_t));
      ensure_dev(scatter_w_d_, max_tot_p * sizeof(float));
      ensure_dev(gather_x_d_, max_tot_p * lay_.H * sizeof(bf16));
      ensure_dev(x_act_q_, max_tot_p * lay_.H);
      ensure_dev(x_act_s_, max_tot_p * (lay_.H / 32));
      ensure_dev(pre_mid_bf16_, max_tot_p * lay_.I * sizeof(bf16));
      ensure_dev(mid_q_, max_tot_p * lay_.I);
      ensure_dev(mid_s_, max_tot_p * (lay_.I / 32));
      ensure_dev(out_bf16_, max_tot_p * lay_.H * sizeof(bf16));
      ensure_dev(gdesc_w1_d_, max_n_tot * sizeof(k::GroupDesc));
      ensure_dev(gdesc_w2_d_, max_n_tot * sizeof(k::GroupDesc));

      size_t cursor = 0;
      while (cursor < exp_ids.size()) {
        size_t end_c = cursor;
        size_t tot_p = 0;
        while (end_c < exp_ids.size()) {
          const size_t sz = by_exp_[exp_ids[end_c]].size();
          if (tot_p > 0 && tot_p + sz > kMaxBatchPairs) break;
          tot_p += sz;
          ++end_c;
        }
        int32_t* rows_dst = pre_rows_pin_ + pair_off;
        float* w_dst = pre_w_pin_ + pair_off;
        int n_sm = 0, n_lg = 0;
        for (size_t idx = cursor; idx < end_c; ++idx) {
          const size_t R = by_exp_[exp_ids[idx]].size();
          if (R <= 8) ++n_sm;
          else n_lg += (int)((R + 127) / 128);
        }
        const int n_tot = n_sm + n_lg;
        k::GroupDesc* g1_dst = g1_pin_base + desc_off;
        k::GroupDesc* g2_dst = g2_pin_base + desc_off;
        int rp = 0, sm_i = 0, lg_i = n_sm;

        for (size_t idx = cursor; idx < end_c; ++idx) {
          const int e = exp_ids[idx];
          const auto& pairs = by_exp_[e];
          const int R = (int)pairs.size();
          const int row0 = rp;
          for (const auto& p : pairs) {
            rows_dst[rp] = p.row;
            w_dst[rp] = p.w;
            ++rp;
          }
          const uint8_t* rec = rec_ptrs[idx];
          if (R <= 8) {
            k::GroupDesc d1{};
            d1.w2 = rec + lay_.off_w1;
            d1.s2 = rec + lay_.off_s1;
            d1.row0 = row0;
            d1.n = R;
            g1_dst[sm_i] = d1;
            k::GroupDesc d2{};
            d2.w2 = rec + lay_.off_w2;
            d2.s2 = rec + lay_.off_s2;
            d2.row0 = row0;
            d2.n = R;
            g2_dst[sm_i] = d2;
            ++sm_i;
          } else {
            for (int off = 0; off < R; off += 128) {
              const int n = std::min(128, R - off);
              k::GroupDesc d1{};
              d1.w2 = rec + lay_.off_w1;
              d1.s2 = rec + lay_.off_s1;
              d1.row0 = row0 + off;
              d1.n = n;
              g1_dst[lg_i] = d1;
              k::GroupDesc d2{};
              d2.w2 = rec + lay_.off_w2;
              d2.s2 = rec + lay_.off_s2;
              d2.row0 = row0 + off;
              d2.n = n;
              g2_dst[lg_i] = d2;
              ++lg_i;
            }
          }
        }

        CUDA_CHECK(cudaMemcpyAsync(gather_rows_d_.p, rows_dst, tot_p * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(scatter_w_d_.p, w_dst, tot_p * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(gdesc_w1_d_.p, g1_dst, (size_t)n_tot * sizeof(k::GroupDesc), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(gdesc_w2_d_.p, g2_dst, (size_t)n_tot * sizeof(k::GroupDesc), cudaMemcpyHostToDevice, st));

        const auto* g1 = static_cast<const k::GroupDesc*>(gdesc_w1_d_.p);
        const auto* g2 = static_cast<const k::GroupDesc*>(gdesc_w2_d_.p);
        const int32_t* r_ptr = static_cast<const int32_t*>(gather_rows_d_.p);
        const float* w_ptr = static_cast<const float*>(scatter_w_d_.p);

        ml5_gather_rows_bf16(x_dev, r_ptr, (int)tot_p, lay_.H, static_cast<bf16*>(gather_x_d_.p), st);
        k::act_quant_fp8(static_cast<const bf16*>(gather_x_d_.p), (int)tot_p, lay_.H,
                         static_cast<uint8_t*>(x_act_q_.p), static_cast<uint8_t*>(x_act_s_.p), st);

        if (n_sm > 0) {
          k::mx_grouped_w2(g1, n_sm, static_cast<const uint8_t*>(x_act_q_.p), static_cast<const uint8_t*>(x_act_s_.p),
                           lay_.I, lay_.H, static_cast<bf16*>(pre_mid_bf16_.p), st);
        }
        if (n_lg > 0) {
          k::gemm_bs_mx_tiled_grouped(g1 + n_sm, n_lg, 1, nullptr, nullptr, nullptr,
                                      static_cast<const uint8_t*>(x_act_q_.p), static_cast<const uint8_t*>(x_act_s_.p),
                                      lay_.I, lay_.H, static_cast<bf16*>(pre_mid_bf16_.p), nullptr, st);
        }

        ml5_clamped_relu2_quant_fp8(static_cast<const bf16*>(pre_mid_bf16_.p),
                                    static_cast<uint8_t*>(mid_q_.p), static_cast<uint8_t*>(mid_s_.p),
                                    (int)tot_p, lay_.I, clamp_scale_, st);

        if (n_sm > 0) {
          k::mx_grouped_w2(g2, n_sm, static_cast<const uint8_t*>(mid_q_.p), static_cast<const uint8_t*>(mid_s_.p),
                           lay_.H, lay_.I, static_cast<bf16*>(out_bf16_.p), st);
        }
        if (n_lg > 0) {
          k::gemm_bs_mx_tiled_grouped(g2 + n_sm, n_lg, 1, nullptr, nullptr, nullptr,
                                      static_cast<const uint8_t*>(mid_q_.p), static_cast<const uint8_t*>(mid_s_.p),
                                      lay_.H, lay_.I, static_cast<bf16*>(out_bf16_.p), nullptr, st);
        }

        ml5_scatter_add_weighted_bf16(static_cast<const bf16*>(out_bf16_.p),
                                      r_ptr, w_ptr, (int)tot_p, lay_.H, out_f32_dev, st);
        pair_off += tot_p;
        desc_off += (size_t)n_tot;
        cursor = end_c;
      }
    };

    const int n_stream = (int)stream_exps_.size();
    const int wave = std::max(1, staging_slots_ / 2);
    const bool async_stage = (n_stream > 0 && copy_stream_ && stage_ready_ev_.size() >= 2);
    auto issue_wave = [&](int w_idx, int half) {
      const int start = w_idx * wave;
      const int end = std::min(start + wave, n_stream);
      if (start >= end) return;
      const int slot_base = half * wave;
      for (int i = start; i < end; ++i) {
        uint8_t* dst = stage_dev_ + (size_t)(slot_base + (i - start)) * lay_.total;
        CUDA_CHECK(cudaMemcpyAsync(dst, host_rec(key_of(moe_li, stream_exps_[i])), lay_.total,
                                   cudaMemcpyHostToDevice, copy_stream_));
      }
      CUDA_CHECK(cudaEventRecord(stage_ready_ev_[half], copy_stream_));
    };

    // Prefetch first wave of streamed Flash experts BEFORE running resident gpu_exps_!
    if (async_stage) {
      CUDA_CHECK(cudaEventRecord(comp_ev_, st));
      CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, comp_ev_, 0));
      issue_wave(0, 0);
    }

    if (!gpu_exps_.empty()) {
      std::vector<const uint8_t*> gpu_ptrs;
      gpu_ptrs.reserve(gpu_exps_.size());
      for (int e : gpu_exps_) gpu_ptrs.push_back(gpu_slot(key_to_slot_[key_of(moe_li, e)]));
      run_tc_pinned(gpu_ptrs, gpu_exps_);
    }

    if (n_stream > 0) {
      const int n_waves = (n_stream + wave - 1) / wave;
      for (int w = 0; w < n_waves; ++w) {
        const int half = w & 1;
        const int start = w * wave;
        const int end = std::min(start + wave, n_stream);
        const int slot_base = half * wave;
        std::vector<const uint8_t*> w_ptrs;
        std::vector<int> w_exps;
        w_ptrs.reserve(end - start);
        w_exps.reserve(end - start);
        for (int i = start; i < end; ++i) {
          uint8_t* dst = stage_dev_ + (size_t)(slot_base + (i - start)) * lay_.total;
          if (!async_stage) {
            CUDA_CHECK(cudaMemcpyAsync(dst, host_rec(key_of(moe_li, stream_exps_[i])), lay_.total,
                                       cudaMemcpyHostToDevice, st));
          }
          w_ptrs.push_back(dst);
          w_exps.push_back(stream_exps_[i]);
        }
        if (async_stage) {
          if (w + 1 < n_waves) {
            const int next_half = (w + 1) & 1;
            if (w + 1 >= 2) CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, stage_done_ev_[next_half], 0));
            issue_wave(w + 1, next_half);
          }
          CUDA_CHECK(cudaStreamWaitEvent(st, stage_ready_ev_[half], 0));
        }
        run_tc_pinned(w_ptrs, w_exps);
        if (async_stage) {
          CUDA_CHECK(cudaEventRecord(stage_done_ev_[half], st));
        }
      }
      // Fast cold-fill during prefill: promote highest-count streamed experts into empty VRAM slots!
      if (n_slots_ > 0 && !all_resident_ && next_free_slot_ < n_slots_) {
        std::vector<int> hot = stream_exps_;
        std::sort(hot.begin(), hot.end(), [&](int a, int b) { return by_exp_[a].size() > by_exp_[b].size(); });
        cudaStream_t pstream = copy_stream_ ? copy_stream_ : st;
        const int budget = std::min<int>((int)hot.size(), std::min(32, n_slots_ - next_free_slot_));
        if (copy_stream_ && budget > 0) {
          CUDA_CHECK(cudaEventRecord(comp_ev_, st));
          CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, comp_ev_, 0));
        }
        int n_prom = 0;
        for (int i = 0; i < budget; ++i) {
          const int slot = promote_one(key_of(moe_li, hot[i]), pstream);
          if (slot >= 0) {
            if (copy_stream_ && slot < (int)slot_in_flight_.size()) {
              slot_in_flight_[slot] = 1;
              has_in_flight_ = true;
            }
            ++n_prom;
          }
        }
        if (copy_stream_ && n_prom > 0) {
          CUDA_CHECK(cudaEventRecord(prom_ev_, copy_stream_));
        }
      }
    }
  }

  // Wait for 2-NUMA CPU workers and add their FP32 result directly into out_f32_dev (zero host reduction!).
  if (!cpu_tasks_buf_.empty()) {
    const double tc0 = hive::mono_ms();
    while (wactive_atomic_.load(std::memory_order_acquire) > 0) _mm_pause();
    const size_t n_el = (size_t)M * lay_.H;
    ensure_dev(cpu_out_d_, n_el * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(cpu_out_d_.p, cpu_out_pin_, n_el * sizeof(float), cudaMemcpyHostToDevice, st));
    ml5_add_f32_inplace(out_f32_dev, static_cast<const float*>(cpu_out_d_.p), (int64_t)n_el, st);

    if (n_slots_ > 0 && !all_resident_ && (promote_per_layer_ > 0 || next_free_slot_ < n_slots_)) {
      cudaStream_t pstream = copy_stream_ ? copy_stream_ : st;
      bool gated = false;
      pending_cpu_keys_.clear();
      for (const auto& tk : cpu_tasks_buf_) if (key_to_slot_[tk.key] < 0) pending_cpu_keys_.push_back(tk.key);
      std::sort(pending_cpu_keys_.begin(), pending_cpu_keys_.end(),
                [&](int a, int b) { return key_score_[a] > key_score_[b]; });
      const int max_prom = (next_free_slot_ < n_slots_) ? (int)pending_cpu_keys_.size() : promote_per_layer_;
      int n_prom = 0;
      for (int k : pending_cpu_keys_) {
        if (copy_stream_ && !gated) {
          CUDA_CHECK(cudaEventRecord(comp_ev_, st));
          CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, comp_ev_, 0));
          gated = true;
        }
        const int slot = promote_one(k, pstream);
        if (slot >= 0) {
          if (copy_stream_ && slot < (int)slot_in_flight_.size()) {
            slot_in_flight_[slot] = 1;
            has_in_flight_ = true;
          }
          if (++n_prom >= max_prom) break;
        }
      }
      if (copy_stream_ && gated && n_prom > 0) {
        CUDA_CHECK(cudaEventRecord(prom_ev_, copy_stream_));
      }
    }
    stats_.ms_cpu += hive::mono_ms() - tc0;
  }

  for (int e : active_exps_) by_exp_[e].clear();
  stats_.ms_layer += hive::mono_ms() - t0;
}

}  // namespace hive::ml5
