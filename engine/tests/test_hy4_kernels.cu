// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// GPU parity tests: RoPE, MLA flash attention, tiled indexer, grouped BF16
// experts, MXFP4 conversion/execution/cache, deterministic scatter, cache
// lifecycle, router, and logit masking.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>
#include <unistd.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/hy4/hy4_attn.h"
#include "hive/hy4/hy4_engine.h"
#ifdef __CUDACC__
#include "hive/hy4/hy4_kv.cuh"
#endif
#include "hive/hy4/hy4_experts.h"
#include "hive/hy4/hy4_kernels.h"
#include "hive/hy4/hy4_mxfp4.h"
#include "hive/kernels.h"

using namespace hive;
using namespace hive::hy4;

namespace hive::hy4 {
void hy4_int4_direct_group_zero(const int32_t* ids_d, const float* w_d,
                                const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                                int M, int K, int E,
                                Hy4Int4Group* groups_out, int32_t* pair_row_out, float* pair_w_out,
                                int32_t* counts_out, float* zero_out_d, int zero_elems, cudaStream_t st);
// A synthetic expert store exercises the real cache/executor without loading
// a checkpoint. Production construction delegates to the same config ctor.
struct Hy4ExpertsTestAccess {
  static std::unique_ptr<Hy4Experts> make(int H, int I, int E, int K, int slots,
                                         const std::vector<uint8_t>& records, int staging = 16) {
    Hy4Config c;
    c.moe_hidden = H; c.moe_inter = I; c.n_routed = E; c.n_act = K;
    c.n_layers = 1; c.is_moe = {1};
    const bool mx = getenv("HIVE_HY4_EXPERTS_MXFP4") && strcmp(getenv("HIVE_HY4_EXPERTS_MXFP4"), "1") == 0;
    const auto L = mx ? Hy4ExpertLayout::make_mxfp4(H, I) : Hy4ExpertLayout::make(H, I);
    auto ex = std::unique_ptr<Hy4Experts>(new Hy4Experts(c, L.total * slots, 1, staging));
    HIVE_CHECK(records.size() == ex->host_bytes_, "synthetic records size");
    CUDA_CHECK(cudaMallocHost(&ex->host_, ex->host_bytes_));
    std::memcpy(ex->host_, records.data(), records.size());
    if (mx) { ex->mx_loaded_ = true; ex->prewarm_mxfp4(); }
    return ex;
  }
  static bool has_host(const Hy4Experts& ex) { return ex.host_ != nullptr; }
  static bool resident_bytes(const Hy4Experts& ex, const std::vector<uint8_t>& records) {
    if (!ex.all_resident_) return false;
    std::vector<uint8_t> got(records.size());
    CUDA_CHECK(cudaMemcpy(got.data(), ex.slots_, got.size(), cudaMemcpyDeviceToHost));
    return got == records;
  }
  static bool valid(const Hy4Experts& ex) {
    for (int key = 0; key < (int)ex.slot_of_.size(); ++key) {
      const int s = ex.slot_of_[key];
      if (s >= 0 && (s >= ex.active_slots_ || ex.key_of_slot_[s] != key)) return false;
    }
    for (int s = 0; s < ex.n_slots_; ++s) {
      const int key = ex.key_of_slot_[s];
      if (s >= ex.active_slots_ && (key >= 0 || ex.pending_[s])) return false;
      if (key >= 0 && ex.slot_of_[key] != s) return false;
    }
    return true;
  }
  static void promote_to_tail(Hy4Experts& ex, cudaStream_t st) {
    for (int k = 0; k < 3; ++k) ex.score_[k] = 100.f;
    ex.score_[3] = 0.f;
    ex.score_[4] = 1000.f;
    ex.step_used_ = {4};
    ex.after_step(1, st);
  }
  static void promote_while_lent(Hy4Experts& ex, cudaStream_t st) {
    ex.score_[6] = ex.score_[7] = 10000.f;
    ex.step_used_ = {6, 7};
    ex.after_step(1, st);
  }
};
}  // namespace hive::hy4

namespace {

struct ScopedEnv {
  std::string key, old;
  bool existed;
  ScopedEnv(const char* k, const char* value) : key(k), existed(getenv(k) != nullptr) {
    if (existed) old = getenv(k);
    setenv(k, value, 1);
  }
  ~ScopedEnv() { if (existed) setenv(key.c_str(), old.c_str(), 1); else unsetenv(key.c_str()); }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

std::vector<bf16> to_bf16(const std::vector<float>& v) {
  std::vector<bf16> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = f2bf(v[i]);
  return out;
}

std::vector<float> from_bf16(const std::vector<bf16>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = bf2f(v[i]);
  return out;
}

bool test_mrope(cudaStream_t st) {
  const int M = 4, H = 4, D = 64;
  const float theta = 10000000.0f;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> q_h(M * H * D), k_h(M * D);
  for (auto& v : q_h) v = bf2f(f2bf(dist(rng)));
  for (auto& v : k_h) v = bf2f(f2bf(dist(rng)));
  std::vector<int32_t> pos3d = {0, 0, 0, 10, 11, 12, 10, 12, 15, 250000, 250000, 250000};

  // CPU FP64 reference
  std::vector<float> q_ref = q_h, k_ref = k_h;
  for (int m = 0; m < M; ++m) {
    for (int p = 0; p < 32; ++p) {
      int axis = 0;
      if (p % 3 == 1 && p < 30) axis = 1;
      else if (p % 3 == 2 && p < 30) axis = 2;
      const double freq = 1.0 / std::pow((double)theta, (2.0 * p) / 64.0);
      const double ang = (double)pos3d[m * 3 + axis] * freq;
      const float c = (float)std::cos(ang), s = (float)std::sin(ang);
      for (int h = 0; h < H; ++h) {
        const int idx = (m * H + h) * D + 2 * p;
        const float x0 = q_ref[idx], x1 = q_ref[idx + 1];
        q_ref[idx] = bf2f(f2bf(x0 * c - x1 * s));
        q_ref[idx + 1] = bf2f(f2bf(x1 * c + x0 * s));
      }
      const int kidx = m * D + 2 * p;
      const float kx0 = k_ref[kidx], kx1 = k_ref[kidx + 1];
      k_ref[kidx] = bf2f(f2bf(kx0 * c - kx1 * s));
      k_ref[kidx + 1] = bf2f(f2bf(kx1 * c + kx0 * s));
    }
  }

  DevBuf q_d(q_h.size() * 2), k_d(k_h.size() * 2), p_d(pos3d.size() * 4);
  auto qb = to_bf16(q_h), kb = to_bf16(k_h);
  CUDA_CHECK(cudaMemcpy(q_d.p, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(k_d.p, kb.data(), kb.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(p_d.p, pos3d.data(), pos3d.size() * 4, cudaMemcpyHostToDevice));

  hy4_mrope_inplace(q_d.as<bf16>(), H, D, 0, k_d.as<bf16>(), D, 0, p_d.as<int32_t>(), M, theta, 12, 10, 10, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  CUDA_CHECK(cudaMemcpy(qb.data(), q_d.p, qb.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kb.data(), k_d.p, kb.size() * 2, cudaMemcpyDeviceToHost));
  const float qd = max_abs_diff(from_bf16(qb), q_ref);
  const float kd = max_abs_diff(from_bf16(kb), k_ref);
  printf("test_mrope: q_diff=%.6f k_diff=%.6f\n", qd, kd);
  return qd < 0.02f && kd < 0.02f;
}

bool test_mla_sinks_swa(cudaStream_t st) {
  const int M = 3, pos0 = 520, ring_cap = 528, window = 512, n_heads = 4;
  const int kv_lora = 512, qk_rope = 64;
  const float scale = 1.0f / 16.0f;
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

  std::vector<float> q_abs_h(M * n_heads * kv_lora), q_pe_h(M * n_heads * qk_rope);
  std::vector<float> kv_c_h(ring_cap * kv_lora), k_pe_h(ring_cap * qk_rope);
  std::vector<float> sinks_h = {-1.5f, 0.0f, 1.2f, 2.5f};
  for (auto& v : q_abs_h) v = bf2f(f2bf(dist(rng)));
  for (auto& v : q_pe_h) v = bf2f(f2bf(dist(rng)));
  for (auto& v : kv_c_h) v = bf2f(f2bf(dist(rng)));
  for (auto& v : k_pe_h) v = bf2f(f2bf(dist(rng)));

  // CPU FP64 reference with learnable sinks
  std::vector<float> ref(M * n_heads * kv_lora, 0.f);
  for (int m = 0; m < M; ++m) {
    const int cur = pos0 + m;
    const int lo = std::max(0, cur - window + 1);
    for (int h = 0; h < n_heads; ++h) {
      std::vector<double> logits;
      std::vector<int> slots;
      double mx = (double)sinks_h[h];
      for (int s = lo; s <= cur; ++s) {
        const int r = s % ring_cap;
        double dot = 0.0;
        for (int d = 0; d < kv_lora; ++d) dot += q_abs_h[(m * n_heads + h) * kv_lora + d] * kv_c_h[r * kv_lora + d];
        for (int d = 0; d < qk_rope; ++d) dot += q_pe_h[(m * n_heads + h) * qk_rope + d] * k_pe_h[r * qk_rope + d];
        dot *= scale;
        mx = std::max(mx, dot);
        logits.push_back(dot);
        slots.push_back(r);
      }
      double z = std::exp((double)sinks_h[h] - mx);
      for (double l : logits) z += std::exp(l - mx);
      for (size_t j = 0; j < logits.size(); ++j) {
        const double p = std::exp(logits[j] - mx) / z;
        const int r = slots[j];
        for (int d = 0; d < kv_lora; ++d) {
          ref[(m * n_heads + h) * kv_lora + d] += (float)(p * kv_c_h[r * kv_lora + d]);
        }
      }
    }
  }

  auto qab = to_bf16(q_abs_h), qpb = to_bf16(q_pe_h), kvb = to_bf16(kv_c_h), kpb = to_bf16(k_pe_h);
  DevBuf qa_d(qab.size() * 2), qp_d(qpb.size() * 2), kv_d(kvb.size() * 2), kp_d(kpb.size() * 2);
  DevBuf sk_d(sinks_h.size() * 4), out_d(M * n_heads * kv_lora * 2);
  CUDA_CHECK(cudaMemcpy(qa_d.p, qab.data(), qa_d.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(qp_d.p, qpb.data(), qp_d.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(kv_d.p, kvb.data(), kv_d.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(kp_d.p, kpb.data(), kp_d.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(sk_d.p, sinks_h.data(), sk_d.n, cudaMemcpyHostToDevice));

  hy4_mla_swa_attn(qa_d.as<bf16>(), qp_d.as<bf16>(), kv_d.as<bf16>(), kp_d.as<bf16>(),
                   sk_d.as<float>(), M, pos0, ring_cap, window, n_heads, scale, out_d.as<bf16>(), st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<bf16> out_b(M * n_heads * kv_lora);
  CUDA_CHECK(cudaMemcpy(out_b.data(), out_d.p, out_d.n, cudaMemcpyDeviceToHost));
  const float diff = max_abs_diff(from_bf16(out_b), ref);
  printf("test_mla_sinks_swa: max_diff=%.6f\n", diff);
  return diff < 0.01f;
}

bool test_router(cudaStream_t st) {
  const int M = 2, E = 512, K = 16;
  const float scaling = 3.998f;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> logits(M * E), bias(E);
  for (auto& v : logits) v = dist(rng);
  for (auto& v : bias) v = dist(rng) * 0.2f;

  DevBuf l_d(logits.size() * 4), b_d(bias.size() * 4), id_d(M * K * 4), w_d(M * K * 4);
  CUDA_CHECK(cudaMemcpy(l_d.p, logits.data(), l_d.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(b_d.p, bias.data(), b_d.n, cudaMemcpyHostToDevice));
  hy4_router_topk(l_d.as<float>(), b_d.as<float>(), M, E, K, scaling, id_d.as<int32_t>(), w_d.as<float>(), st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<int32_t> ids(M * K);
  std::vector<float> ws(M * K);
  CUDA_CHECK(cudaMemcpy(ids.data(), id_d.p, id_d.n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ws.data(), w_d.p, w_d.n, cudaMemcpyDeviceToHost));

  for (int m = 0; m < M; ++m) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += ws[m * K + k];
    if (std::fabs(sum - scaling) > 1e-3f) {
      printf("test_router FAIL: weight sum=%.6f expected %.6f\n", sum, scaling);
      return false;
    }
  }
  printf("test_router: PASS (sum=%.4f)\n", scaling);
  return true;
}

// Byte comparison is required for coefficient hoisting, including mixed image
// coordinates, trailing-64 indexer rotations, K-only calls and text boundaries.
bool test_mrope_cached(cudaStream_t st) {
  std::mt19937 rng(944);
  std::uniform_real_distribution<float> dist(-4.f, 4.f);
  const int M = 35, H = 16, D = 128;
  std::vector<int32_t> pos(M * 3);
  const int boundaries[] = {0, 1, 511, 512, 527, 528, 2047, 2048, 2049, 8191, 8192, 262143};
  for (int m = 0; m < M; ++m) for (int a = 0; a < 3; ++a)
    pos[3 * m + a] = boundaries[m % 12] + (m % 3 == 0 ? a * 17 : 0);
  std::vector<bf16> input((size_t)M * H * D), keys((size_t)M * 64);
  for (auto& v : input) v = f2bf(dist(rng));
  for (auto& v : keys) v = f2bf(dist(rng));
  DevBuf p(pos.size() * 4), coef((size_t)M * 32 * sizeof(float2));
  DevBuf q0(input.size() * 2), q1(q0.n), k0(keys.size() * 2), k1(k0.n);
  CUDA_CHECK(cudaMemcpy(p.p, pos.data(), p.n, cudaMemcpyHostToDevice));
  for (float theta : {10000.f, 10000000.f}) for (int mode = 0; mode < 3; ++mode) {
    CUDA_CHECK(cudaMemcpy(q0.p, input.data(), q0.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(q1.p, input.data(), q1.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(k0.p, keys.data(), k0.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(k1.p, keys.data(), k1.n, cudaMemcpyHostToDevice));
    hy4_mrope_coefficients(p.as<int32_t>(), M, 3, theta, 12, 10, 10, coef.as<float2>(), st);
    hy4_mrope_inplace(mode == 2 ? nullptr : q0.as<bf16>(), H, D, 64, mode == 1 ? nullptr : k0.as<bf16>(), 64, 0,
                       p.as<int32_t>(), M, theta, 12, 10, 10, st);
    hy4_mrope_inplace(mode == 2 ? nullptr : q1.as<bf16>(), H, D, 64, mode == 1 ? nullptr : k1.as<bf16>(), 64, 0,
                       p.as<int32_t>(), M, theta, 12, 10, 10, st, coef.as<float2>());
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<bf16> a(input.size()), b(input.size()), ka(keys.size()), kb(keys.size());
    CUDA_CHECK(cudaMemcpy(a.data(), q0.p, q0.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), q1.p, q1.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ka.data(), k0.p, k0.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(kb.data(), k1.p, k1.n, cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), q0.n) || std::memcmp(ka.data(), kb.data(), k0.n)) return false;
  }
  printf("test_mrope_cached: bitwise PASS\n");
  return true;
}

bool test_pool_rope_cached(cudaStream_t st) {
  constexpr int G0 = 127, G1 = 133, T = G1 * 4;
  std::mt19937 rng(201);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  std::vector<bf16> tokens(T * 128);
  std::vector<int32_t> pos(T * 3);
  for (auto& v : tokens) v = f2bf(dist(rng));
  for (int t = 0; t < T; ++t) {
    pos[3 * t] = t;
    pos[3 * t + 1] = t + 17;
    pos[3 * t + 2] = t + 39;
  }
  Hy4IndexerWeights w;
  auto fill = [&](DevBuf& b, int n, bool norm) {
    std::vector<float> v(n);
    for (auto& f : v) f = norm ? 1.f : dist(rng);
    b.alloc((size_t)n * 4);
    CUDA_CHECK(cudaMemcpy(b.p, v.data(), b.n, cudaMemcpyHostToDevice));
  };
  fill(w.kv_proj, 128 * 128, false); fill(w.kg_proj, 128 * 128, false);
  fill(w.ape, 4 * 128, false); fill(w.key_norm, 128, true);
  DevBuf tok(tokens.size() * 2), p(pos.size() * 4), a((size_t)G1 * 128 * 2), b(a.n);
  DevBuf coef((G1 - G0) * 32 * sizeof(float2));
  CUDA_CHECK(cudaMemcpy(tok.p, tokens.data(), tok.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(p.p, pos.data(), p.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemsetAsync(a.p, 0, a.n, st));
  CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n, st));
  // A chunk starting at 511 needs the group's image position at 508.
  hy4_mrope_coefficients(p.as<int32_t>() + G0 * 12, G1 - G0, 12, 10000000.f, 12, 10, 10, coef.as<float2>(), st);
  hy4_indexer_pool_groups(tok.as<bf16>(), w, p.as<int32_t>(), G0, G1, 1e-6f, 10000000.f, 12, 10, 10, a.as<bf16>(), st);
  hy4_indexer_pool_groups(tok.as<bf16>(), w, p.as<int32_t>(), G0, G1, 1e-6f, 10000000.f, 12, 10, 10, b.as<bf16>(), st, coef.as<float2>(), G0);
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<bf16> ah(G1 * 128), bh(ah.size());
  CUDA_CHECK(cudaMemcpy(ah.data(), a.p, a.n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bh.data(), b.p, b.n, cudaMemcpyDeviceToHost));
  const bool ok = std::memcmp(ah.data(), bh.data(), a.n) == 0;
  printf("test_pool_rope_cached: %s\n", ok ? "bitwise PASS" : "FAIL");
  return ok;
}

bool test_swa_prefill_tc(cudaStream_t st) {
  const int sizes[] = {1, 2, 4, 6, 8, 9, 16, 24, 25, 32, 513, 529, 17};
  const int positions[] = {0, 511, 512, 527, 528, 2047, 2048, 2049, 8191, 8192, 0, 527, 528};
  std::mt19937 rng(321);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  bool ok = true;
  for (int test = 0; test < 13; ++test) {
    const int M = sizes[test], pos0 = positions[test], H = test == 12 ? 64 : 4;
    auto random_bf = [&](DevBuf& b, size_t n) {
      std::vector<bf16> v(n);
      for (auto& f : v) f = f2bf(dist(rng));
      b.alloc(n * 2);
      CUDA_CHECK(cudaMemcpy(b.p, v.data(), b.n, cudaMemcpyHostToDevice));
    };
    DevBuf qa, qp, kc, kp, cc, cp, sink(H * 4), a((size_t)M * H * 512 * 2), b(a.n);
    random_bf(qa, (size_t)M * H * 512); random_bf(qp, (size_t)M * H * 64);
    random_bf(kc, 528 * 512); random_bf(kp, 528 * 64);
    random_bf(cc, (size_t)M * 512); random_bf(cp, (size_t)M * 64);
    std::vector<float> sinks(H);
    for (int h = 0; h < H; ++h) sinks[h] = (h % 4 == 0 ? 20.f : h % 4 == 1 ? -20.f : (float)h / H);
    CUDA_CHECK(cudaMemcpy(sink.p, sinks.data(), sink.n, cudaMemcpyHostToDevice));
    hy4_mla_swa_attn_reference(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sink.as<float>(), M, pos0,
                      528, 512, H, 1.f / 16.f, a.as<bf16>(), st, cc.as<bf16>(), cp.as<bf16>());
    hy4_mla_swa_prefill_tc(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sink.as<float>(), M, pos0,
                           528, H, 1.f / 16.f, b.as<bf16>(), st, cc.as<bf16>(), cp.as<bf16>());
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<bf16> ah(a.n / 2), bh(b.n / 2);
    CUDA_CHECK(cudaMemcpy(ah.data(), a.p, a.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bh.data(), b.p, b.n, cudaMemcpyDeviceToHost));
    double se = 0.; float worst = 0.f;
    for (size_t i = 0; i < ah.size(); ++i) {
      const float av = bf2f(ah[i]), bv = bf2f(bh[i]);
      if (!std::isfinite(av) || !std::isfinite(bv)) return false;
      const float err = std::fabs(av - bv);
      worst = std::max(worst, err); se += (double)err * err;
    }
    const double rms = std::sqrt(se / ah.size());
    // Fixed gates: one BF16 ULP at magnitude 1, plus a tighter aggregate gate.
    const bool pass = worst <= 0.0078125f && rms <= 0.0005;
    printf("test_swa_prefill_tc M=%d pos=%d H=%d max=%.7g rms=%.7g %s\n", M, pos0, H, worst, rms, pass ? "PASS" : "FAIL");
    ok &= pass;
  }
  return ok;
}

bool test_prefill_expert_fused(cudaStream_t st) {
  Blas blas(st);
  std::mt19937 rng(909);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  bool ok = true;
  for (int test = 0; test < 6; ++test) {
    const int counts[] = {9, 16, 25, 33, 9, 17};
    const int R = counts[test];
    const int H = test >= 4 ? 1536 : test == 3 ? 144 : 256;
    const int I = test >= 4 ? 1536 : test == 3 ? 272 : 384;
    const auto L = Hy4ExpertLayout::make(H, I);
    std::vector<uint8_t> rec(L.total, 0);
    auto matrix = [&](size_t wo, size_t so, int n, int k) {
      for (int row = 0; row < n; ++row) for (int col = 0; col < k; ++col) {
        const uint8_t v = test == 0 ? (row % k == col ? 0x38 : 0) : (uint8_t)((rng() & 0x80) | (0x30 + rng() % 32));
        rec[wo + (size_t)row * k + col] = v;
      }
      for (int row = 0; row < (n + 127) / 128; ++row) for (int col = 0; col < (k + 127) / 128; ++col) {
        const float v = test == 0 ? 1.f : 0.031f * (1 + (row * 3 + col) % 5);
        std::memcpy(rec.data() + so + ((size_t)row * ((k + 127) / 128) + col) * 4, &v, 4);
      }
    };
    matrix(L.off_gw, L.off_gs, I, H); matrix(L.off_uw, L.off_us, I, H); matrix(L.off_dw, L.off_ds, H, I);
    std::vector<int32_t> rows(R);
    std::vector<float> weights(R), zero((size_t)(R + 3) * H, 0.25f);
    std::vector<bf16> x((size_t)(R + 3) * H);
    for (int r = 0; r < R; ++r) { rows[r] = R + 2 - r; weights[r] = 0.125f * (1 + r % 5); }
    for (auto& v : x) v = f2bf(dist(rng));
    DevBuf record(rec.size()), ri(R * 4), rw(R * 4), xd(x.size() * 2), a(zero.size() * 4), b(a.n);
    DevBuf gw((size_t)I * H * 2), uw(gw.n), dw(gw.n), gathered((size_t)R * H * 2);
    DevBuf g((size_t)R * I * 2), u(g.n), mid(g.n), y((size_t)R * H * 2);
    CUDA_CHECK(cudaMemcpy(record.p, rec.data(), record.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ri.p, rows.data(), ri.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rw.p, weights.data(), rw.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(xd.p, x.data(), xd.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(a.p, zero.data(), a.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.p, zero.data(), b.n, cudaMemcpyHostToDevice));
    // This is the original R>8 run_expert_compute sequence, including every rounding boundary.
    hy4_moe_fp8_dequant_rec(record.as<uint8_t>(), L, gw.as<bf16>(), uw.as<bf16>(), dw.as<bf16>(), st);
    hy4_moe_gather_rows(xd.as<bf16>(), ri.as<int32_t>(), R, H, gathered.as<bf16>(), st);
    blas.gemm_bf16(gathered.as<bf16>(), gw.as<bf16>(), g.as<bf16>(), R, I, H);
    blas.gemm_bf16(gathered.as<bf16>(), uw.as<bf16>(), u.as<bf16>(), R, I, H);
    hy4_moe_swiglu_clamped(g.as<bf16>(), u.as<bf16>(), g.as<bf16>(), R, I, 10.f, st);
    blas.gemm_bf16(g.as<bf16>(), dw.as<bf16>(), y.as<bf16>(), R, H, I);
    hy4_moe_scatter_add(y.as<bf16>(), ri.as<int32_t>(), rw.as<float>(), R, H, a.as<float>(), st);
    hy4_moe_fp8_prefill_fused(record.as<uint8_t>(), L, ri.as<int32_t>(), rw.as<float>(), R, xd.as<bf16>(), 10.f, mid.as<bf16>(), b.as<float>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> ah(zero.size()), bh(zero.size());
    std::vector<bf16> gm(g.n / 2), fm(mid.n / 2);
    CUDA_CHECK(cudaMemcpy(ah.data(), a.p, a.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bh.data(), b.p, b.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gm.data(), g.p, g.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fm.data(), mid.p, mid.n, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0, mse = 0, msr = 0; float worst = 0, magnitude = 0;
    for (size_t i = 0; i < ah.size(); ++i) {
      if (!std::isfinite(ah[i]) || !std::isfinite(bh[i])) return false;
      const float d = ah[i] - bh[i]; se += (double)d * d; sr += (double)ah[i] * ah[i];
      worst = std::max(worst, std::fabs(d)); magnitude = std::max(magnitude, std::fabs(ah[i]));
    }
    for (size_t i = 0; i < gm.size(); ++i) {
      const float a0 = bf2f(gm[i]), b0 = bf2f(fm[i]), d = a0 - b0;
      if (!std::isfinite(a0) || !std::isfinite(b0)) return false;
      mse += (double)d * d; msr += (double)a0 * a0;
    }
    const double rel = std::sqrt(se / std::max(1e-30, sr)), mid_rel = std::sqrt(mse / std::max(1e-30, msr));
    bool pass = rel <= 0.003 && mid_rel <= 0.003 && worst <= 0.02f * magnitude + 0.002f;
    if (test == 0) pass &= std::memcmp(ah.data(), bh.data(), a.n) == 0 && std::memcmp(gm.data(), fm.data(), g.n) == 0;
    printf("test_prefill_expert_fused R=%d H=%d I=%d max=%.7g rel=%.7g mid_rel=%.7g %s\n", R, H, I, worst, rel, mid_rel, pass ? "PASS" : "FAIL");
    ok &= pass;
  }
  return ok;
}

std::vector<uint8_t> expert_records(const Hy4ExpertLayout& L, int B, bool diagonal) {
  std::mt19937 rng(819);
  std::vector<uint8_t> records((size_t)B * L.total, 0);
  for (int e = 0; e < B; ++e) {
    auto matrix = [&](size_t wo, size_t so, int N, int K) {
      auto* rec = records.data() + (size_t)e * L.total;
      for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k)
        rec[wo + (size_t)n * K + k] = diagonal ? (n % K == k ? 0x38 : 0) : (uint8_t)((rng() & 0x80) | (rng() % 65));
      for (int n = 0; n < (N + 127) / 128; ++n) for (int k = 0; k < (K + 127) / 128; ++k) {
        const float scale = diagonal ? 0.25f : 0.03125f * (1 + (n + 3 * k + e) % 3);
        std::memcpy(rec + so + ((size_t)n * ((K + 127) / 128) + k) * sizeof(float), &scale, sizeof(float));
      }
    };
    matrix(L.off_gw, L.off_gs, L.I, L.H); matrix(L.off_uw, L.off_us, L.I, L.H); matrix(L.off_dw, L.off_ds, L.H, L.I);
  }
  return records;
}

bool test_moe_batch_kernels(cudaStream_t st) {
  constexpr int B = 6, H = 144, I = 272, T = 263;
  const int counts[B] = {1, 3, 8, 17, 64, 257};
  const int R = 350;
  const auto L = Hy4ExpertLayout::make(H, I);
  const auto records = expert_records(L, B, false);
  DevBuf rec(records.size()), rec_ptrs(B * sizeof(void*));
  CUDA_CHECK(cudaMemcpy(rec.p, records.data(), rec.n, cudaMemcpyHostToDevice));
  std::vector<const uint8_t*> recs(B);
  for (int e = 0; e < B; ++e) recs[e] = rec.as<uint8_t>() + (size_t)e * L.total;
  CUDA_CHECK(cudaMemcpy(rec_ptrs.p, recs.data(), rec_ptrs.n, cudaMemcpyHostToDevice));
  DevBuf gw((size_t)B * H * I * 2), uw(gw.n), dw(gw.n), gr(gw.n), ur(gw.n), dr(gw.n);
  hy4_moe_fp8_dequant_batch(rec_ptrs.as<const uint8_t*>(), B, L, gw.as<bf16>(), uw.as<bf16>(), dw.as<bf16>(), st);
  for (int e = 0; e < B; ++e) hy4_moe_fp8_dequant_rec(recs[e], L, gr.as<bf16>() + (size_t)e * H * I,
      ur.as<bf16>() + (size_t)e * H * I, dr.as<bf16>() + (size_t)e * H * I, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<bf16> a(gw.n / 2), b(a.size());
  for (auto pair : {std::pair{&gw, &gr}, std::pair{&uw, &ur}, std::pair{&dw, &dr}}) {
    CUDA_CHECK(cudaMemcpy(a.data(), pair.first->p, gw.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), pair.second->p, gw.n, cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), gw.n)) return false;
  }
  std::mt19937 rng(317);
  std::uniform_real_distribution<float> random(-2.f, 2.f);
  std::vector<bf16> input(T * H);
  for (auto& v : input) v = f2bf(random(rng));
  std::vector<int32_t> rows(R), order(R);
  std::vector<float> weights(R), ordered_weights(R), initial(T * H, 0.25f);
  int off = 0;
  for (int e = 0; e < B; ++e) for (int r = 0; r < counts[e]; ++r, ++off) {
    rows[off] = (r * 17 + e) % T;
    weights[off] = 0.123456f * (1 + e % 3);
    order[off] = off;
  }
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return rows[x] < rows[y]; });
  std::vector<Hy4MoeDest> dests;
  for (int j = 0; j < R;) {
    const int first = j, row = rows[order[j]];
    do { ordered_weights[j] = weights[order[j]]; ++j; } while (j < R && rows[order[j]] == row);
    dests.push_back({row, first, j - first});
  }
  auto upload = [](DevBuf& buf, const auto& v) {
    buf.alloc(v.size() * sizeof(v[0]));
    CUDA_CHECK(cudaMemcpy(buf.p, v.data(), buf.n, cudaMemcpyHostToDevice));
  };
  DevBuf xd, rd, wd, destd, idxd, owd;
  upload(xd, input); upload(rd, rows); upload(wd, weights); upload(destd, dests); upload(idxd, order); upload(owd, ordered_weights);
  DevBuf x((size_t)R * H * 2), g((size_t)R * I * 2), u(g.n), y(x.n);
  DevBuf out(initial.size() * 4), ref(out.n), scatter_ref(out.n);
  std::vector<const void*> ap(3 * B), bp(3 * B);
  std::vector<void*> cp(3 * B);
  int gu_counts[2 * B];
  off = 0;
  for (int e = 0; e < B; ++e) {
    gu_counts[e] = gu_counts[B + e] = counts[e];
    ap[e] = ap[B + e] = x.as<bf16>() + (size_t)off * H;
    bp[e] = gw.as<bf16>() + (size_t)e * H * I; bp[B + e] = uw.as<bf16>() + (size_t)e * H * I;
    cp[e] = g.as<bf16>() + (size_t)off * I; cp[B + e] = u.as<bf16>() + (size_t)off * I;
    ap[2 * B + e] = cp[e]; bp[2 * B + e] = dw.as<bf16>() + (size_t)e * H * I;
    cp[2 * B + e] = y.as<bf16>() + (size_t)off * H;
    off += counts[e];
  }
  DevBuf ad, bd, cd;
  upload(ad, ap); upload(bd, bp); upload(cd, cp);
  Blas blas(st);
  // Empty workloads must neither dereference pointer tables nor launch.
  blas.gemm_bf16_grouped(nullptr, nullptr, nullptr, nullptr, I, H, 0);
  hy4_moe_fp8_dequant_batch(nullptr, 0, L, nullptr, nullptr, nullptr, st);
  hy4_moe_scatter_add_ordered(nullptr, nullptr, 0, nullptr, nullptr, H, nullptr, st);
  std::vector<float> first(initial.size()), again(first.size()), reference(first.size());
  for (int run = 0; run < 2; ++run) {
    CUDA_CHECK(cudaMemcpyAsync(out.p, initial.data(), out.n, cudaMemcpyHostToDevice, st));
    hy4_moe_gather_rows(xd.as<bf16>(), rd.as<int32_t>(), R, H, x.as<bf16>(), st);
    blas.gemm_bf16_grouped(ad.as<const void*>(), bd.as<const void*>(), cd.as<void*>(), gu_counts, I, H, 2 * B);
    hy4_moe_swiglu_clamped(g.as<bf16>(), u.as<bf16>(), g.as<bf16>(), R, I, 10.f, st);
    blas.gemm_bf16_grouped(ad.as<const void*>() + 2 * B, bd.as<const void*>() + 2 * B, cd.as<void*>() + 2 * B, counts, H, I, B);
    hy4_moe_scatter_add_ordered(y.as<bf16>(), destd.as<Hy4MoeDest>(), (int)dests.size(), idxd.as<int32_t>(), owd.as<float>(), H, out.as<float>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy((run ? again : first).data(), out.p, out.n, cudaMemcpyDeviceToHost));
  }
  if (std::memcmp(first.data(), again.data(), out.n)) return false;
  // Isolate scatter rounding/order from any cuBLAS algorithm differences.
  CUDA_CHECK(cudaMemcpyAsync(scatter_ref.p, initial.data(), out.n, cudaMemcpyHostToDevice, st));
  off = 0;
  for (int e = 0; e < B; ++e) {
    hy4_moe_scatter_add(y.as<bf16>() + (size_t)off * H, rd.as<int32_t>() + off, wd.as<float>() + off, counts[e], H, scatter_ref.as<float>(), st);
    off += counts[e];
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(reference.data(), scatter_ref.p, out.n, cudaMemcpyDeviceToHost));
  if (std::memcmp(first.data(), reference.data(), out.n)) return false;
  CUDA_CHECK(cudaMemcpyAsync(ref.p, initial.data(), ref.n, cudaMemcpyHostToDevice, st));
  off = 0;
  for (int e = 0; e < B; ++e) {
    const int n = counts[e];
    hy4_moe_gather_rows(xd.as<bf16>(), rd.as<int32_t>() + off, n, H, x.as<bf16>(), st);
    blas.gemm_bf16(x.as<bf16>(), gr.as<bf16>() + (size_t)e * H * I, g.as<bf16>(), n, I, H);
    blas.gemm_bf16(x.as<bf16>(), ur.as<bf16>() + (size_t)e * H * I, u.as<bf16>(), n, I, H);
    hy4_moe_swiglu_clamped(g.as<bf16>(), u.as<bf16>(), g.as<bf16>(), n, I, 10.f, st);
    blas.gemm_bf16(g.as<bf16>(), dr.as<bf16>() + (size_t)e * H * I, y.as<bf16>(), n, H, I);
    hy4_moe_scatter_add(y.as<bf16>(), rd.as<int32_t>() + off, wd.as<float>() + off, n, H, ref.as<float>(), st);
    off += n;
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(reference.data(), ref.p, ref.n, cudaMemcpyDeviceToHost));
  const float diff = max_abs_diff(first, reference);
  printf("test_moe_batch_kernels: dequant/scatter/repeat bitwise, pipeline max=%.7g\n", diff);
  return diff < 0.02f;
}

bool test_moe_batch_executor(cudaStream_t st) {
  ScopedEnv batch("HIVE_HY4_BATCH_PREFILL", "1"), cpu("HIVE_HY4_PREFILL_CPU", "0"),
      vmm("HIVE_HY4_SLOTS_VMM", "0"), staging("HIVE_STAGING", "2");
  constexpr int H = 16, I = 32, E = 40, K = 2, T = 32769;
  const auto L = Hy4ExpertLayout::make(H, I);
  const auto records = expert_records(L, E, true);
  std::vector<int32_t> ids((size_t)T * K), rows(T);
  std::vector<float> weights(ids.size()), w0(T, 0.25f), w1(T, 0.5f);
  std::vector<bf16> input((size_t)T * H);
  for (int r = 0; r < T; ++r) {
    rows[r] = r; ids[r * K] = 0; ids[r * K + 1] = 1 + r % (E - 1);
    weights[r * K] = w0[r]; weights[r * K + 1] = w1[r];
    for (int h = 0; h < H; ++h) input[(size_t)r * H + h] = f2bf((float)((r + h) % 17 - 8) * 0.25f);
  }
  DevBuf x(input.size() * 2), out((size_t)T * H * 4), ref(out.n);
  DevBuf record(L.total), gw((size_t)H * I * 2), uw(gw.n), dw(gw.n);
  DevBuf g((size_t)T * I * 2), u(g.n), y((size_t)T * H * 2), rd(T * 4), wa(T * 4), wb(T * 4);
  CUDA_CHECK(cudaMemcpy(x.p, input.data(), x.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(record.p, records.data(), record.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rd.p, rows.data(), rd.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(wa.p, w0.data(), wa.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(wb.p, w1.data(), wb.n, cudaMemcpyHostToDevice));
  Blas blas(st);
  // All synthetic experts have identical diagonal weights, so this independent
  // whole-panel reference has exactly two ordered contributions per row.
  hy4_moe_fp8_dequant_rec(record.as<uint8_t>(), L, gw.as<bf16>(), uw.as<bf16>(), dw.as<bf16>(), st);
  blas.gemm_bf16(x.as<bf16>(), gw.as<bf16>(), g.as<bf16>(), T, I, H);
  blas.gemm_bf16(x.as<bf16>(), uw.as<bf16>(), u.as<bf16>(), T, I, H);
  hy4_moe_swiglu_clamped(g.as<bf16>(), u.as<bf16>(), g.as<bf16>(), T, I, 10.f, st);
  blas.gemm_bf16(g.as<bf16>(), dw.as<bf16>(), y.as<bf16>(), T, H, I);
  CUDA_CHECK(cudaMemsetAsync(ref.p, 0, ref.n, st));
  hy4_moe_scatter_add(y.as<bf16>(), rd.as<int32_t>(), wa.as<float>(), T, H, ref.as<float>(), st);
  hy4_moe_scatter_add(y.as<bf16>(), rd.as<int32_t>(), wb.as<float>(), T, H, ref.as<float>(), st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<float> expected((size_t)T * H), actual(expected.size());
  CUDA_CHECK(cudaMemcpy(expected.data(), ref.p, ref.n, cudaMemcpyDeviceToHost));
  for (const char* B : {"1", "16", "32"}) {
    ScopedEnv size("HIVE_HY4_BATCH_EXPERTS", B);
    auto ex = Hy4ExpertsTestAccess::make(H, I, E, K, 2, records);
    for (int run = 0; run < 2; ++run) {
      CUDA_CHECK(cudaMemsetAsync(out.p, 0, out.n, st));
      ex->prefill_layer(0, 0, nullptr, nullptr, nullptr, nullptr, blas, st);
      ex->prefill_layer(0, T, ids.data(), weights.data(), x.as<bf16>(), out.as<float>(), blas, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(actual.data(), out.p, out.n, cudaMemcpyDeviceToHost));
      if (std::memcmp(expected.data(), actual.data(), out.n) || !Hy4ExpertsTestAccess::valid(*ex)) return false;
      if (ex->n_resident() != 2 || ex->stats().streamed != (uint64_t)(E + run * (E - 2))) return false;
    }
  }
  printf("test_moe_batch_executor: B=1/16/32, R>4096, bounded 32K panel, direct DMA and staging wrap PASS\n");
  return true;
}

bool test_tail_slots(cudaStream_t st) {
  ScopedEnv batch("HIVE_HY4_BATCH_PREFILL", "1"), cpu("HIVE_HY4_PREFILL_CPU", "0"), vmm("HIVE_HY4_SLOTS_VMM", "0");
  const auto L = Hy4ExpertLayout::make(16, 32);
  auto ex = Hy4ExpertsTestAccess::make(16, 32, 8, 2, 4, expert_records(L, 8, true));
  if (ex->warm_from_keys({0, 1, 2, 3}) != 4) return false;
  Hy4ExpertsTestAccess::promote_to_tail(*ex, st);
  uint8_t* tail = ex->lend_tail_slots(2);  // drains and then evicts the pending tail promotion
  bool ok = ex->n_slots() == 4 && ex->active_slots() == 2 && ex->n_resident() == 2 &&
      ex->n_pending() == 0 && Hy4ExpertsTestAccess::valid(*ex) && (reinterpret_cast<uintptr_t>(tail) & 255) == 0;
  CUDA_CHECK(cudaMemsetAsync(tail, 0xa5, 2 * L.total, st));
  ok &= ex->warm_from_keys({2, 3, 4, 5}) == 0;
  ok &= ex->shrink_cache(L.total) == 0 && ex->regrow_cache(0) == 0;
  Hy4ExpertsTestAccess::promote_while_lent(*ex, st);
  // warm_from_keys drains the side stream even when no candidates are supplied.
  ex->warm_from_keys({});
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<uint8_t> sentinel(2 * L.total);
  CUDA_CHECK(cudaMemcpy(sentinel.data(), tail, sentinel.size(), cudaMemcpyDeviceToHost));
  ok &= std::all_of(sentinel.begin(), sentinel.end(), [](uint8_t v) { return v == 0xa5; });
  ok &= Hy4ExpertsTestAccess::valid(*ex);
  ex->return_tail_slots();
  ok &= ex->active_slots() == 4 && ex->n_resident() == 2 && Hy4ExpertsTestAccess::valid(*ex);
  ok &= ex->warm_from_keys({2, 3}) == 2 && ex->n_resident() == 4 && Hy4ExpertsTestAccess::valid(*ex);
  printf("test_tail_slots: promotion drain, eviction, protected tail, restore %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool attention_close(const DevBuf& ref, const DevBuf& actual, const char* name, int M, int pos, int topk) {
  std::vector<bf16> a(ref.n / 2), b(a.size());
  CUDA_CHECK(cudaMemcpy(a.data(), ref.p, ref.n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), actual.p, actual.n, cudaMemcpyDeviceToHost));
  double dot = 0, aa = 0, bb = 0;
  float worst = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float x = bf2f(a[i]), y = bf2f(b[i]);
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    worst = std::max(worst, std::fabs(x - y));
    dot += (double)x * y; aa += (double)x * x; bb += (double)y * y;
  }
  const double cosine = aa == 0 && bb == 0 ? 1.0 : dot / std::sqrt(aa * bb);
  printf("%s M=%d pos=%d topk=%d max=%.7g cosine=%.9f\n", name, M, pos, topk, worst, cosine);
  return worst < 0.02f && cosine > 0.9999;
}

void random_bf16(DevBuf& buf, size_t count, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<bf16> values(count);
  for (auto& v : values) v = f2bf(dist(rng));
  buf.alloc(count * sizeof(bf16));
  CUDA_CHECK(cudaMemcpy(buf.p, values.data(), buf.n, cudaMemcpyHostToDevice));
}

#ifdef __CUDACC__
// Track 3: independent host format oracle plus guarded device allocations.
struct KvGuard {
  static constexpr size_t pad = 256;
  DevBuf buf;
  size_t n;
  explicit KvGuard(size_t bytes) : buf(bytes + 2 * pad), n(bytes) {
    CUDA_CHECK(cudaMemset(buf.p, 0xa5, buf.n));
  }
  uint8_t* data() const { return buf.as<uint8_t>() + pad; }
  template <class T> T* as() const { return reinterpret_cast<T*>(data()); }
  bool intact() const {
    std::array<uint8_t, pad> a, b;
    CUDA_CHECK(cudaMemcpy(a.data(), buf.p, pad, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), data() + n, pad, cudaMemcpyDeviceToHost));
    return std::all_of(a.begin(), a.end(), [](uint8_t v) { return v == 0xa5; }) && a == b;
  }
};

template <class T> std::vector<T> kv_download(const void* p, size_t count) {
  std::vector<T> v(count);
  if (count) CUDA_CHECK(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
template <class T> void kv_upload(void* dst, const std::vector<T>& v) {
  CUDA_CHECK(cudaMemcpy(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
bool kv_same(const void* a, const void* b, size_t n) {
  return kv_download<uint8_t>(a, n) == kv_download<uint8_t>(b, n);
}

float kv_e4(uint8_t code) {
  if ((code & 127) == 127) return NAN;
  const int exp = (code >> 3) & 15, mant = code & 7;
  const float a = exp ? std::ldexp(1.f + mant / 8.f, exp - 7) : std::ldexp((float)mant, -9);
  return code & 128 ? -a : a;
}
constexpr float kv_fp4_grid[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
uint8_t kv_nearest(double x, bool fp8, double scale = 1.) {
  const int end = fp8 ? 126 : 7;
  const double mag = std::fabs(x);
  double best_error = mag;
  int best = 0;
  for (int q = 1; q <= end; ++q) {
    const double value = (fp8 ? kv_e4(q) : kv_fp4_grid[q]) * scale;
    if (value > (double)0x1.fep127f) continue;
    const double error = std::fabs(mag - value);
    if (error < best_error || (error == best_error && !(q & 1))) { best = q; best_error = error; }
  }
  return (uint8_t)(best | ((fp8 ? std::signbit(x) : x < 0) ? (fp8 ? 128 : 8) : 0));
}
float kv_oracle_value(Hy4KvFmt fmt, bool index, const uint8_t* row, int d) {
  if (fmt == Hy4KvFmt::BF16) { bf16 v; std::memcpy(&v, row + d * 2, 2); return bf2f(v); }
  if (fmt == Hy4KvFmt::FP8) return std::ldexp(kv_e4(row[16 + d]), (int)row[d / 32] - 127);
  const uint8_t nib = (row[(index ? 16 : 32) + d / 2] >> (4 * (d & 1))) & 15;
  const float v = (nib & 8 ? -1.f : 1.f) * kv_fp4_grid[nib & 7];
  return index ? std::ldexp(v, (int)row[d / 32] - 127) : v * kv_e4(row[d / 16]);
}
std::vector<uint8_t> kv_oracle_pack(const std::vector<bf16>& src, bool index, Hy4KvFmt fmt) {
  const int D = index ? 128 : 512, rows = (int)(src.size() / D);
  const size_t stride = index ? hy4_idx_grp_row_bytes(fmt) : hy4_kv_c_row_bytes(fmt);
  std::vector<uint8_t> dst((size_t)rows * stride, 0);
  if (fmt == Hy4KvFmt::BF16) { std::memcpy(dst.data(), src.data(), dst.size()); return dst; }
  const bool e4scale = fmt == Hy4KvFmt::FP4 && !index;
  const int block = e4scale ? 16 : 32, header = e4scale ? 32 : 16;
  for (int r = 0; r < rows; ++r) for (int b = 0; b < D / block; ++b) {
    float v[32], amax = 0;
    for (int j = 0; j < block; ++j) {
      const float x = bf2f(src[(size_t)r * D + b * block + j]);
      v[j] = std::isnan(x) ? 0.f : std::clamp(x, -0x1.fep127f, 0x1.fep127f);
      amax = std::max(amax, std::fabs(v[j]));
    }
    int code = 0;
    if (amax) {
      if (e4scale) code = kv_nearest(std::min(std::max(amax, 6.f * 0x1p-9f) * (1.f / 6.f), 448.f), true);
      else code = std::clamp((int)std::ceil(std::log2((double)amax / (fmt == Hy4KvFmt::FP8 ? 448. : 6.))) + 127,
                             fmt == Hy4KvFmt::FP8 ? 0 : 1, 254);
    }
    uint8_t* out = dst.data() + (size_t)r * stride;
    out[b] = (uint8_t)code;
    const double scale = e4scale ? kv_e4(code) : std::ldexp(1., code - 127);
    for (int j = 0; j < block; ++j) {
      const int d = b * block + j;
      uint8_t q = 0;
      if (amax != 0 && scale != 0) {
        if (e4scale) q = kv_nearest(std::clamp((float)(v[j] / (float)scale), -6.f, 6.f), false, 1.0);
        else q = kv_nearest(v[j], fmt == Hy4KvFmt::FP8, scale);
      }
      // E2M1's sign comparison occurs after FP32 normalization; a tiny
      // negative value underflowing to -0 therefore encodes as +0.
      if (fmt == Hy4KvFmt::FP4 && scale > 0 && (float)((double)v[j] / scale) == 0.f) q = 0;
      if (fmt == Hy4KvFmt::FP8) out[header + d] = q;
      else out[header + d / 2] |= q << (4 * (d & 1));
    }
  }
  return dst;
}
std::vector<bf16> kv_oracle_unpack(const void* packed, int rows, bool index, Hy4KvFmt fmt) {
  const int D = index ? 128 : 512;
  const size_t stride = index ? hy4_idx_grp_row_bytes(fmt) : hy4_kv_c_row_bytes(fmt);
  auto bytes = kv_download<uint8_t>(packed, rows * stride);
  std::vector<bf16> v((size_t)rows * D);
  for (int r = 0; r < rows; ++r) for (int d = 0; d < D; ++d)
    v[(size_t)r * D + d] = f2bf(kv_oracle_value(fmt, index, bytes.data() + r * stride, d));
  return v;
}

template <Hy4KvFmt FMT> __global__ void kv_test_pack_index(const bf16* src, uint8_t* dst) {
  const int d = threadIdx.x;
  store_kv_dim<FMT, true>(dst + (size_t)blockIdx.x * hy4_idx_grp_row_bytes(FMT), d,
                           bf2f(src[(size_t)blockIdx.x * 128 + d]));
}
template <Hy4KvFmt FMT, bool INDEX> __global__ void kv_test_unpack(const uint8_t* src, bf16* dst) {
  if constexpr (INDEX) {
    reinterpret_cast<uint2*>(dst + (size_t)blockIdx.x * 128)[threadIdx.x] = load_idx_u2<FMT>(src, blockIdx.x, threadIdx.x);
  } else {
    reinterpret_cast<uint4*>(dst + (size_t)blockIdx.x * 512)[threadIdx.x] = load_kv_c_u4<FMT>(src, blockIdx.x, threadIdx.x);
  }
}

bool test_kv_codecs(cudaStream_t st) {
  static_assert(hy4_kv_c_row_bytes(Hy4KvFmt::FP8) == 528 && hy4_idx_grp_row_bytes(Hy4KvFmt::FP8) == 144);
  static_assert(hy4_kv_c_row_bytes(Hy4KvFmt::FP4) == kvp::COMP_ROW && hy4_idx_grp_row_bytes(Hy4KvFmt::FP4) == kvp::IDX_ROW);
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) for (bool index : {false, true}) {
    const int D = index ? 128 : 512, R = 13;
    const size_t stride = index ? hy4_idx_grp_row_bytes(fmt) : hy4_kv_c_row_bytes(fmt);
    std::vector<bf16> v((size_t)R * D);
    for (int r = 0; r < R; ++r) for (int d = 0; d < D; ++d) {
      float x = ((d % 31) - 15) * .25f;
      if (r == 0) x = 0.f;
      if (r == 1) x = -0.f;
      if (r == 2) x *= 0x1p-130f;
      if (r == 3) x *= 0x1p-125f;
      if (r == 4) x *= 0x1p-10f;
      if (r == 5 && d % 16 == 0) x = 1000.f;
      if (r == 6) x *= 1e30f;
      if (r == 7) x = d & 1 ? -0x1.fep127f : 0x1.fep127f;
      if (r == 8) x = kv_fp4_grid[d % 8] * (d & 8 ? -1.f : 1.f);
      if (r == 9) x = d % 32 == 0 ? 448.f : (float)(d % 32);
      if (r == 10) x = d % 32 == 0 ? 6.f : .25f * (d % 24);
      if (r == 11 && fmt != Hy4KvFmt::BF16) x = d % 3 == 0 ? NAN : d % 3 == 1 ? INFINITY : -INFINITY;
      if (r == 12) x = d % 32 == 0 ? 0x1.fep127f : (d & 1 ? -0x1p-133f : 0x1p-133f);
      v[(size_t)r * D + d] = f2bf(x);
    }
    DevBuf input(v.size() * 2), pe((size_t)R * 64 * 2);
    KvGuard packed(R * stride), unpacked(v.size() * 2), pe_out(pe.n);
    kv_upload(input.p, v);
    CUDA_CHECK(cudaMemsetAsync(pe.p, 0, pe.n, st));
    hy4_dispatch_kv_fmt(fmt, [&](auto tag) {
      constexpr auto FMT = decltype(tag)::value;
      if (index) {
        kv_test_pack_index<FMT><<<R, 128, 0, st>>>(input.as<bf16>(), packed.data());
        kv_test_unpack<FMT, true><<<R, 32, 0, st>>>(packed.data(), unpacked.as<bf16>());
      } else {
        hy4_kv_write_linear(input.as<bf16>(), pe.as<bf16>(), packed.data(), pe_out.as<bf16>(), R, 0, st, fmt);
        kv_test_unpack<FMT, false><<<R, 64, 0, st>>>(packed.data(), unpacked.as<bf16>());
      }
    });
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto expected = kv_oracle_pack(v, index, fmt);
    const auto got = kv_download<uint8_t>(packed.data(), packed.n);
    const auto decoded = kv_download<bf16>(unpacked.data(), v.size());
    const auto oracle = kv_oracle_unpack(packed.data(), R, index, fmt);
    const bool bytes = expected == got && !std::memcmp(decoded.data(), oracle.data(), unpacked.n);
    bool finite = true;
    for (auto x : decoded) finite &= std::isfinite(bf2f(x));
    // Finite normalized rows should also satisfy an absolute error bound.
    for (int d = 0; d < D; ++d) {
      const float error = std::fabs(bf2f(decoded[8 * D + d]) - bf2f(v[8 * D + d]));
      finite &= error <= (fmt == Hy4KvFmt::FP4 ? 1.f : .25f);
    }
    ok &= bytes && finite && packed.intact() && unpacked.intact() && pe_out.intact();
    if (!index) ok &= kv_same(pe.p, pe_out.data(), pe.n);
    printf("test_kv_codecs %s %s: bytes=%d finite=%d\n", hy4_kv_fmt_name(fmt), index ? "index" : "latent", bytes, finite);
  }
  return ok;
}

Hy4IndexerWeights kv_pool_weights(std::mt19937& rng) {
  Hy4IndexerWeights w;
  std::uniform_real_distribution<float> dist(-.15f, .15f);
  auto fill = [&](DevBuf& b, int n, bool norm) {
    std::vector<float> v(n);
    for (auto& x : v) x = norm ? 1.f : dist(rng);
    b.alloc(v.size() * 4); kv_upload(b.p, v);
  };
  fill(w.kv_proj, 128 * 128, false); fill(w.kg_proj, 128 * 128, false);
  fill(w.ape, 4 * 128, false); fill(w.key_norm, 128, true);
  return w;
}

bool test_kv_index_ring(cudaStream_t st) {
  constexpr int T = 512, G = T / 4, RING = Hy4Seq::kIdxTokRing;
  std::mt19937 rng(31);
  auto w = kv_pool_weights(rng);
  DevBuf linear((size_t)T * 128 * 2), pos((size_t)T * 3 * 4), norm(128 * 2);
  KvGuard ring(RING * 128 * 2), ref(G * 256), out(G * 256);
  std::vector<int32_t> positions(T * 3);
  for (int i = 0; i < T * 3; ++i) positions[i] = i * 3 + i % 7;
  kv_upload(pos.p, positions); kv_upload(norm.p, std::vector<bf16>(128, f2bf(1.f)));
  int p = 0;
  auto step = [&](int M) {
    DevBuf cur, normalized((size_t)M * 128 * 2);
    random_bf16(cur, (size_t)M * 128, rng);
    hy4_rmsnorm(cur.as<bf16>(), norm.as<bf16>(), normalized.as<bf16>(), M, 128, 1e-5f, st);
    hy4_rmsnorm(cur.as<bf16>(), norm.as<bf16>(), cur.as<bf16>(), M, 128, 1e-5f, st);
    CUDA_CHECK(cudaMemcpyAsync(linear.as<bf16>() + (size_t)p * 128, normalized.p, normalized.n, cudaMemcpyDeviceToDevice, st));
    hy4_indexer_pool_groups(linear.as<bf16>(), w, pos.as<int32_t>(), p / 4, (p + M) / 4,
                             1e-5f, 1e7f, 12, 10, 10, ref.data(), st);
    hy4_indexer_pool_groups(ring.as<bf16>(), w, pos.as<int32_t>(), p / 4, (p + M) / 4,
                             1e-5f, 1e7f, 12, 10, 10, out.data(), st, nullptr, 0, cur.as<bf16>(), p, M, RING);
    hy4_indexer_write_ring(cur.as<bf16>(), ring.as<bf16>(), M, p, RING, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    p += M;
    if (!kv_same(cur.p, normalized.p, cur.n) || !kv_same(ref.data(), out.data(), (size_t)(p / 4) * 256)) return false;
    // Every retained row, including an unpooled rollback tail, must match.
    auto rh = kv_download<bf16>(ring.data(), RING * 128);
    auto lh = kv_download<bf16>(linear.p, (size_t)p * 128);
    for (int t = std::max(0, p - RING); t < p; ++t)
      if (std::memcmp(rh.data() + (t % RING) * 128, lh.data() + (size_t)t * 128, 256)) return false;
    return ring.intact() && ref.intact() && out.intact();
  };
  for (int M : {3, 5, 17, 100}) if (!step(M)) return false;
  // All four initial group alignments, every verify length and accepted prefix.
  for (int residue = 0; residue < 4; ++residue) for (int verify = 1; verify <= 8; ++verify)
    for (int keep = 1; keep <= verify; ++keep) {
      p = 0;
      if (!step(64 + residue)) return false;
      const int before = p;
      if (!step(verify)) return false;
      p = before + keep;  // identical to engine rollback: no ring copies
      // Check the retained, unpooled tail immediately after rollback.
      auto tail = kv_download<bf16>(ring.data(), RING * 128);
      auto expected = kv_download<bf16>(linear.p, (size_t)p * 128);
      for (int t = p / 4 * 4; t < p; ++t)
        if (std::memcmp(tail.data() + (t % RING) * 128, expected.data() + (size_t)t * 128, 256)) return false;
      // Next chunk has different keys, replacing every rejected draft token.
      // Older ring slots overwritten by verify are irrelevant to this step;
      // step's full 32-row comparison is valid again after a long continuation.
      if (!step(100)) return false;
    }
  printf("test_kv_index_ring: in-place norm, chunks 3/5/17/100, all verify/rollback tails bitwise PASS\n");
  return true;
}
#endif  // __CUDACC__

#ifdef __CUDACC__
bool kv_accuracy(const void* expected, const void* actual, size_t count, Hy4KvFmt fmt, const char* name) {
  const auto a = kv_download<bf16>(expected, count), b = kv_download<bf16>(actual, count);
  double error = 0, signal = 0;
  float worst = 0;
  for (size_t i = 0; i < count; ++i) {
    const float x = bf2f(a[i]), y = bf2f(b[i]);
    if (!std::isfinite(x) || !std::isfinite(y)) return false;
    error += (double)(x - y) * (x - y); signal += (double)x * x;
    worst = std::max(worst, std::fabs(x - y));
  }
  const double nrms = std::sqrt(error / std::max(signal, 1e-20));
  printf("%s %s: nrms=%.6g max=%.6g\n", name, hy4_kv_fmt_name(fmt), nrms, worst);
  return nrms <= (fmt == Hy4KvFmt::FP4 ? .35 : fmt == Hy4KvFmt::FP8 ? .08 : .015) &&
         worst <= (fmt == Hy4KvFmt::FP4 ? .5 : fmt == Hy4KvFmt::FP8 ? .12 : .02);
}

bool test_kv_indexer(cudaStream_t st) {
  constexpr int G = 65, T = G * 4 + 3, M = 37, K = 36;
  std::mt19937 rng(932);
  auto w = kv_pool_weights(rng);
  DevBuf tokens, q, hw, pos(T * 3 * 4), slots(M * 4), ref(G * 256);
  random_bf16(tokens, T * 128, rng); random_bf16(q, M * 16 * 128, rng); random_bf16(hw, M * 16, rng);
  CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, 4 * 128 * 2, st));  // zero pooled block
  std::vector<int32_t> positions(T * 3), query_slots(M);
  for (int i = 0; i < T * 3; ++i) positions[i] = i * 11;
  for (int m = 0; m < M; ++m) query_slots[m] = m < 4 ? m - 1 : (m * 29) % T;
  kv_upload(pos.p, positions); kv_upload(slots.p, query_slots);
  hy4_indexer_pool_groups(tokens.as<bf16>(), w, pos.as<int32_t>(), 0, G, 1e-5f, 1e7f, 12, 10, 10, ref.p, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const auto pooled = kv_download<bf16>(ref.p, G * 128);
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) {
    KvGuard packed(G * hy4_idx_grp_row_bytes(fmt)), score(M * G * 4), tiled(score.n), oracle_score(score.n);
    KvGuard top(M * K * 4), count(M * 4), sliced(top.n), sliced_count(count.n), scratch(7 * G * 4);
    DevBuf expanded(G * 256), bfscore(score.n), oracle_top(top.n), oracle_count(count.n);
    hy4_indexer_pool_groups(nullptr, w, pos.as<int32_t>(), 0, G, 1e-5f, 1e7f, 12, 10, 10,
                             packed.data(), st, nullptr, 0, tokens.as<bf16>(), 0, T, Hy4Seq::kIdxTokRing, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= kv_download<uint8_t>(packed.data(), packed.n) == kv_oracle_pack(pooled, true, fmt);
    kv_upload(expanded.p, kv_oracle_unpack(packed.data(), G, true, fmt));
    hy4_indexer_scores(q.as<bf16>(), hw.as<bf16>(), packed.data(), slots.as<int32_t>(), M, G, score.as<float>(), false, st, fmt);
    hy4_indexer_scores(q.as<bf16>(), hw.as<bf16>(), packed.data(), slots.as<int32_t>(), M, G, tiled.as<float>(), true, st, fmt);
    hy4_indexer_scores(q.as<bf16>(), hw.as<bf16>(), expanded.p, slots.as<int32_t>(), M, G, oracle_score.as<float>(), false, st);
    hy4_indexer_scores(q.as<bf16>(), hw.as<bf16>(), ref.p, slots.as<int32_t>(), M, G, bfscore.as<float>(), false, st);
    hy4_indexer_score_select(q.as<bf16>(), hw.as<bf16>(), packed.data(), slots.as<int32_t>(), M, G, K / 4, K,
                              score.as<float>(), top.as<int32_t>(), count.as<int32_t>(), st, fmt);
    hy4_indexer_score_select(q.as<bf16>(), hw.as<bf16>(), expanded.p, slots.as<int32_t>(), M, G, K / 4, K,
                              oracle_score.as<float>(), oracle_top.as<int32_t>(), oracle_count.as<int32_t>(), st);
    // Forced small slices test offsets and the tiled/scalar boundary without
    // allocating an 8 GiB unsliced matrix. Production budget math is below.
    for (int m0 = 0; m0 < M; m0 += 7)
      hy4_indexer_score_select(q.as<bf16>() + (size_t)m0 * 16 * 128, hw.as<bf16>() + m0 * 16,
                                packed.data(), slots.as<int32_t>() + m0, std::min(7, M - m0), G, K / 4, K,
                                scratch.as<float>(), sliced.as<int32_t>() + m0 * K, sliced_count.as<int32_t>() + m0, st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= kv_same(score.data(), tiled.data(), score.n) && kv_same(score.data(), oracle_score.data(), score.n);
    ok &= kv_same(top.data(), oracle_top.p, top.n) && kv_same(count.data(), oracle_count.p, count.n);
    ok &= kv_same(top.data(), sliced.data(), top.n) && kv_same(count.data(), sliced_count.data(), count.n);
    auto a = kv_download<float>(bfscore.p, M * G), b = kv_download<float>(score.data(), M * G);
    double error = 0, signal = 0;
    for (int i = 0; i < M * G; ++i) {
      if (a[i] == -INFINITY) { ok &= b[i] == -INFINITY; continue; }
      ok &= std::isfinite(b[i]); error += (double)(a[i] - b[i]) * (a[i] - b[i]); signal += (double)a[i] * a[i];
    }
    const double nrms = std::sqrt(error / std::max(signal, 1e-20));
    ok &= nrms <= (fmt == Hy4KvFmt::FP4 ? .3 : fmt == Hy4KvFmt::FP8 ? .06 : 0.);
    auto ids = kv_download<int32_t>(top.data(), M * K), counts = kv_download<int32_t>(count.data(), M);
    for (int m = 0; m < M; ++m) {
      ok &= counts[m] >= 0 && counts[m] <= K;
      for (int k = 0; k < K; ++k) {
        const int token = ids[m * K + k];
        ok &= k < counts[m] ? token >= 0 && token <= query_slots[m] : token == -1;
        if (k > 0 && k < counts[m]) ok &= token > ids[m * K + k - 1];
      }
    }
    ok &= packed.intact() && score.intact() && tiled.intact() && oracle_score.intact() &&
          top.intact() && count.intact() && sliced.intact() && sliced_count.intact() && scratch.intact();
    printf("test_kv_indexer %s: score_nrms=%.6g sliced/tiled/selection %s\n", hy4_kv_fmt_name(fmt), nrms, ok ? "PASS" : "FAIL");
  }
  ok &= hy4_idx_score_slice_rows(8192, 8192) == 8192 && hy4_idx_score_slice_rows(8192, 262144) == 256;
  for (int groups : {1, 8192, 8193, 65535, 262143, 262144}) for (int rows : {1, 8, 8192}) {
    const int slice = hy4_idx_score_slice_rows(rows, groups);
    ok &= slice >= 1 && slice <= rows && (size_t)slice * groups * 4 <= 256ull * 1024 * 1024;
  }
  return ok;
}

bool test_kv_batch_writes(cudaStream_t st) {
  constexpr int M = 8, CAP = 17;
  std::mt19937 rng(245);
  DevBuf kc, pe, ptrs(M * sizeof(void*)), pptrs(M * sizeof(bf16*)), pos(M * 4);
  random_bf16(kc, M * 512, rng); random_bf16(pe, M * 64, rng);
  const std::vector<int32_t> slots{16, 2, 11, 1, 9, 6, 4, 0};
  kv_upload(pos.p, slots);
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) for (bool ring : {false, true}) {
    const auto stored_fmt = ring ? Hy4KvFmt::BF16 : fmt;
    KvGuard packed(CAP * hy4_kv_c_row_bytes(stored_fmt)), outpe(CAP * 128), ref(packed.n), refpe(outpe.n);
    kv_upload(ptrs.p, std::vector<void*>(M, packed.data()));
    kv_upload(pptrs.p, std::vector<bf16*>(M, outpe.as<bf16>()));
    hy4_kv_write_batch(kc.as<bf16>(), pe.as<bf16>(), ptrs.as<void*>(), pptrs.as<bf16*>(), pos.as<int32_t>(), M,
                        ring ? CAP : 0, st, fmt);
    for (int m = 0; m < M; ++m)
      hy4_kv_write_linear(kc.as<bf16>() + m * 512, pe.as<bf16>() + m * 64, ref.data(), refpe.as<bf16>(), 1, slots[m], st, stored_fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= kv_same(packed.data(), ref.data(), packed.n) && kv_same(outpe.data(), refpe.data(), outpe.n) &&
          packed.intact() && outpe.intact() && ref.intact() && refpe.intact();
  }
  printf("test_kv_batch_writes: sparse formats and forced BF16 rings %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool test_kv_attention(cudaStream_t st) {
  constexpr int T = 331, M = 19, H = 32, K = 257, POS = T - M;
  std::mt19937 rng(318);
  DevBuf qa, qp, kc, pe, sinks(H * 4), ix(M * K * 4), positions(M * 4), used(M), kptr(M * sizeof(void*)), pptr(M * sizeof(bf16*));
  random_bf16(qa, M * H * 512, rng); random_bf16(qp, M * H * 64, rng);
  random_bf16(kc, T * 512, rng); random_bf16(pe, T * 64, rng);
  kv_upload(sinks.p, std::vector<float>(H, -.25f));
  std::vector<int32_t> indices(M * K, -1), slots(M);
  for (int m = 0; m < M; ++m) {
    slots[m] = POS + m;
    for (int j = 0; j < K; ++j) if (m != 1 && j % 17 != 0) indices[m * K + j] = (j * 7 + m) % T;
  }
  kv_upload(ix.p, indices); kv_upload(positions.p, slots);
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) {
    KvGuard packed(T * hy4_kv_c_row_bytes(fmt)), packed_pe(pe.n), out(M * H * 512 * 2), batch(out.n);
    DevBuf expanded(kc.n), ref(out.n), baseline(out.n), scalar(out.n);
    hy4_kv_write_linear(kc.as<bf16>(), pe.as<bf16>(), packed.data(), packed_pe.as<bf16>(), T, 0, st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    kv_upload(expanded.p, kv_oracle_unpack(packed.data(), T, false, fmt));
    kv_upload(kptr.p, std::vector<const void*>(M, packed.data()));
    kv_upload(pptr.p, std::vector<const bf16*>(M, packed_pe.as<bf16>()));
    for (bool indexed : {false, true}) {
      kv_upload(used.p, std::vector<uint8_t>(M, indexed));
      const int32_t* indices_d = indexed ? ix.as<int32_t>() : nullptr;
      const float* sinks_d = indexed ? sinks.as<float>() : nullptr;
      hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), kc.p, pe.as<bf16>(), sinks_d, indices_d, K,
                                     M, POS, H, 1.f / 16, baseline.as<bf16>(), st);
      hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), expanded.p, pe.as<bf16>(), sinks_d, indices_d, K,
                                     M, POS, H, 1.f / 16, ref.as<bf16>(), st);
      hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), packed.data(), packed_pe.as<bf16>(), sinks_d, indices_d, K,
                                     M, POS, H, 1.f / 16, scalar.as<bf16>(), st, fmt);
      hy4_mla_sparse_flash(qa.as<bf16>(), qp.as<bf16>(), packed.data(), packed_pe.as<bf16>(), sinks_d, indices_d, K,
                            M, POS, H, 1.f / 16, out.as<bf16>(), st, fmt);
      hy4_mla_sparse_decode_batch(qa.as<bf16>(), qp.as<bf16>(), kptr.as<const void*>(), pptr.as<const bf16*>(),
                                   positions.as<int32_t>(), used.as<uint8_t>(), ix.as<int32_t>(), K, sinks_d,
                                   M, H, 1.f / 16, batch.as<bf16>(), st, fmt);
      CUDA_CHECK(cudaStreamSynchronize(st));
      ok &= kv_same(ref.p, scalar.p, ref.n) && kv_same(ref.p, batch.data(), ref.n);
      ok &= kv_accuracy(ref.p, out.data(), ref.n / 2, Hy4KvFmt::BF16, "test_kv_flash_vs_unpacked");
      ok &= kv_accuracy(baseline.p, scalar.p, ref.n / 2, fmt, "test_kv_sparse_vs_bf16");
      // Explicit decode/verify split-K paths (M <= 8) and public auto dispatch.
      for (int rows : {1, 6}) {
        hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), expanded.p, pe.as<bf16>(), sinks_d, indices_d, K,
                                       rows, POS, H, 1.f / 16, ref.as<bf16>(), st);
        hy4_mla_sparse_attn(qa.as<bf16>(), qp.as<bf16>(), packed.data(), packed_pe.as<bf16>(), sinks_d, indices_d, K,
                             rows, POS, H, 1.f / 16, out.as<bf16>(), st, fmt);
        hy4_mla_sparse_decode_batch(qa.as<bf16>(), qp.as<bf16>(), kptr.as<const void*>(), pptr.as<const bf16*>(),
                                     positions.as<int32_t>(), used.as<uint8_t>(), ix.as<int32_t>(), K, sinks_d,
                                     rows, H, 1.f / 16, batch.as<bf16>(), st, fmt);
        CUDA_CHECK(cudaStreamSynchronize(st));
        ok &= kv_same(ref.p, out.data(), (size_t)rows * H * 512 * 2);
        ok &= kv_accuracy(ref.p, batch.data(), (size_t)rows * H * 512, Hy4KvFmt::BF16, "test_kv_decode_batch");
      }
      ok &= packed.intact() && packed_pe.intact() && out.intact() && batch.intact();
    }
  }
  return ok;
}
#endif  // __CUDACC__

#ifdef __CUDACC__
bool test_kv_dfly(cudaStream_t st) {
  constexpr int T = 151, S = 2, Q = 6, H = 32, HN = 129;
  std::mt19937 rng(782);
  DevBuf qa, qp, kc, pe, dc, dp, sinks(H * 4), ix(S * HN * 4);
  random_bf16(qa, S * Q * H * 512, rng); random_bf16(qp, S * Q * H * 64, rng);
  random_bf16(kc, S * T * 512, rng); random_bf16(pe, S * T * 64, rng);
  random_bf16(dc, S * Q * 512, rng); random_bf16(dp, S * Q * 64, rng);
  kv_upload(sinks.p, std::vector<float>(H, .5f));
  std::vector<int32_t> ids(S * HN, -1);
  for (int i = 0; i < S * HN; ++i) if (i % 13) ids[i] = (i * 7) % T;
  kv_upload(ix.p, ids);
  DevBuf kptr(S * sizeof(void*)), pptr(S * sizeof(bf16*)), iptr(S * sizeof(int32_t*)), hn(S * 4), dense(S);
  kv_upload(iptr.p, std::vector<const int32_t*>{ix.as<int32_t>(), ix.as<int32_t>() + HN});
  kv_upload(hn.p, std::vector<int32_t>{HN, HN - 7});
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) {
    const size_t stride = hy4_kv_c_row_bytes(fmt);
    KvGuard packed(S * T * stride), packed_pe(pe.n), single(S * Q * H * 512 * 2), batch(single.n);
    DevBuf expanded(kc.n), ref(single.n), baseline(single.n), concat((T + Q) * 512 * 2), concat_pe((T + Q) * 64 * 2), catidx(Q * (HN + Q) * 4);
    hy4_kv_write_linear(kc.as<bf16>(), pe.as<bf16>(), packed.data(), packed_pe.as<bf16>(), S * T, 0, st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    kv_upload(expanded.p, kv_oracle_unpack(packed.data(), S * T, false, fmt));
    kv_upload(kptr.p, std::vector<const void*>{packed.data(), packed.data() + T * stride});
    kv_upload(pptr.p, std::vector<const bf16*>{packed_pe.as<bf16>(), packed_pe.as<bf16>() + T * 64});
    for (int mode = 0; mode < 2; ++mode) {
      const std::vector<uint8_t> is_dense{(uint8_t)mode, (uint8_t)(1 - mode)};
      kv_upload(dense.p, is_dense);
      for (int s = 0; s < S; ++s) {
        const int hist_n = HN - s * 7;
        const size_t row = (size_t)s * Q;
        const auto* q = qa.as<bf16>() + row * H * 512;
        const auto* p = qp.as<bf16>() + row * H * 64;
        hy4_dfly_mla_attn(q, p, packed.data() + s * T * stride, packed_pe.as<bf16>() + s * T * 64,
                           ix.as<int32_t>() + s * HN, hist_n, is_dense[s], dc.as<bf16>() + row * 512, dp.as<bf16>() + row * 64,
                           sinks.as<float>(), Q, H, 1.f / 16, single.as<bf16>() + row * H * 512, st, fmt);
        hy4_dfly_mla_attn(q, p, kc.as<bf16>() + s * T * 512, pe.as<bf16>() + s * T * 64,
                           ix.as<int32_t>() + s * HN, hist_n, is_dense[s], dc.as<bf16>() + row * 512, dp.as<bf16>() + row * 64,
                           sinks.as<float>(), Q, H, 1.f / 16, baseline.as<bf16>() + row * H * 512, st);
        // Independent attention assembly: target rows are unpacked once on
        // the host, and the causal draft rows are copied as original BF16.
        CUDA_CHECK(cudaMemcpyAsync(concat.p, expanded.as<bf16>() + s * T * 512, T * 512 * 2, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(concat.as<bf16>() + T * 512, dc.as<bf16>() + row * 512, Q * 512 * 2, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(concat_pe.p, pe.as<bf16>() + s * T * 64, T * 64 * 2, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(concat_pe.as<bf16>() + T * 64, dp.as<bf16>() + row * 64, Q * 64 * 2, cudaMemcpyDeviceToDevice, st));
        std::vector<int32_t> ci(Q * (hist_n + Q), -1);
        for (int r = 0; r < Q; ++r) {
          for (int i = 0; i < hist_n; ++i) ci[r * (hist_n + Q) + i] = is_dense[s] ? i : ids[s * HN + i];
          for (int i = 0; i <= r; ++i) ci[r * (hist_n + Q) + hist_n + i] = T + i;
        }
        kv_upload(catidx.p, ci);
        hy4_mla_sparse_attn_reference(q, p, concat.p, concat_pe.as<bf16>(), sinks.as<float>(), catidx.as<int32_t>(), hist_n + Q,
                                       Q, T, H, 1.f / 16, ref.as<bf16>() + row * H * 512, st);
        CUDA_CHECK(cudaStreamSynchronize(st));  // concat and catidx are reused
      }
      hy4_dfly_mla_attn_batch(qa.as<bf16>(), qp.as<bf16>(), kptr.as<const void*>(), pptr.as<const bf16*>(),
                               iptr.as<const int32_t*>(), hn.as<int32_t>(), dense.as<uint8_t>(), HN,
                               dc.as<bf16>(), dp.as<bf16>(), sinks.as<float>(), S, Q, H, 1.f / 16, batch.as<bf16>(), st, fmt);
      CUDA_CHECK(cudaStreamSynchronize(st));
      ok &= kv_accuracy(ref.p, single.data(), ref.n / 2, Hy4KvFmt::BF16, "test_kv_dfly_assembled");
      ok &= kv_accuracy(ref.p, batch.data(), ref.n / 2, Hy4KvFmt::BF16, "test_kv_dfly_batch");
      ok &= kv_accuracy(baseline.p, single.data(), ref.n / 2, fmt, "test_kv_dfly_vs_bf16");
      ok &= packed.intact() && packed_pe.intact() && single.intact() && batch.intact();
    }
  }
  return ok;
}

bool test_kv_1m(cudaStream_t st) {
  constexpr int CAP = 1048576, TAIL = 32, M = 1, H = 32, K = 17;
  std::mt19937 rng(1048576);
  DevBuf kc, pe, qa, qp, ix(K * 4), small_ix(K * 4), ref(H * 512 * 2), out(ref.n);
  random_bf16(kc, TAIL * 512, rng); random_bf16(pe, TAIL * 64, rng);
  random_bf16(qa, H * 512, rng); random_bf16(qp, H * 64, rng);
  std::vector<int32_t> hi(K), lo(K);
  for (int i = 0; i < K; ++i) { lo[i] = i * 31 / (K - 1); hi[i] = CAP - TAIL + lo[i]; }
  kv_upload(ix.p, hi); kv_upload(small_ix.p, lo);
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) {
    const size_t stride = hy4_kv_c_row_bytes(fmt);
    // Real 1M-sized allocations exercise the final row without dense scans.
    // Only the final 32 keys are initialized, and every selected key is in it.
    DevBuf packed((size_t)CAP * stride), pk((size_t)CAP * 128), expanded(TAIL * 512 * 2);
    hy4_kv_write_linear(kc.as<bf16>(), pe.as<bf16>(), packed.p, pk.as<bf16>(), TAIL, CAP - TAIL, st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    kv_upload(expanded.p, kv_oracle_unpack(packed.as<uint8_t>() + (size_t)(CAP - TAIL) * stride, TAIL, false, fmt));
    hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), expanded.p, pe.as<bf16>(), nullptr,
                                   small_ix.as<int32_t>(), K, M, TAIL - 1, H, 1.f / 16, ref.as<bf16>(), st);
    hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), packed.p, pk.as<bf16>(), nullptr,
                                   ix.as<int32_t>(), K, M, CAP - 1, H, 1.f / 16, out.as<bf16>(), st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= kv_same(ref.p, out.p, ref.n);
    hy4_mla_sparse_flash(qa.as<bf16>(), qp.as<bf16>(), packed.p, pk.as<bf16>(), nullptr,
                          ix.as<int32_t>(), K, M, CAP - 1, H, 1.f / 16, out.as<bf16>(), st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= kv_accuracy(ref.p, out.p, ref.n / 2, Hy4KvFmt::BF16, "test_kv_1m_flash");
    // Maximum group count: deterministic all-tied selection must retain
    // the first 511 complete groups and the query's own final group.
    constexpr int G = CAP / 4, TOP = 2048;
    DevBuf groups((size_t)G * hy4_idx_grp_row_bytes(fmt)), iq(16 * 128 * 2), hw(16 * 2), slot(4);
    KvGuard scores((size_t)G * 4), top(TOP * 4), count(4);
    CUDA_CHECK(cudaMemsetAsync(groups.p, 0, groups.n, st));
    CUDA_CHECK(cudaMemsetAsync(iq.p, 0, iq.n, st));
    CUDA_CHECK(cudaMemsetAsync(hw.p, 0, hw.n, st));
    kv_upload(slot.p, std::vector<int32_t>{CAP - 1});
    hy4_indexer_score_select(iq.as<bf16>(), hw.as<bf16>(), groups.p, slot.as<int32_t>(), 1, G, TOP / 4, TOP,
                              scores.as<float>(), top.as<int32_t>(), count.as<int32_t>(), st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto selected = kv_download<int32_t>(top.data(), TOP);
    ok &= kv_download<int32_t>(count.data(), 1)[0] == TOP;
    for (int i = 0; i < TOP; ++i) ok &= selected[i] == (i < TOP - 4 ? i : CAP - TOP + i);
    ok &= scores.intact() && top.intact() && count.intact();
    const size_t total = 12ull * (CAP * (stride + 128) + (CAP / 4) * hy4_idx_grp_row_bytes(fmt) + Hy4Seq::kIdxTokRing * 256) +
                         30ull * Hy4Seq::kSwaRing * (512 + 64) * 2 + CAP * 3ull * 4;
    if (fmt == Hy4KvFmt::FP4) ok &= total <= (size_t)(5.15 * (1ull << 30));
    printf("test_kv_1m %s: %.6f GiB including rings and positions, last-row %s\n",
           hy4_kv_fmt_name(fmt), total / (double)(1ull << 30), ok ? "PASS" : "FAIL");
  }
  return ok;
}

bool test_kv(cudaStream_t st) {
  bool ok = true;
  ok &= test_kv_codecs(st);
  ok &= test_kv_index_ring(st);
  ok &= test_kv_batch_writes(st);
  ok &= test_kv_indexer(st);
  ok &= test_kv_attention(st);
  ok &= test_kv_dfly(st);
  ok &= test_kv_1m(st);
  printf("test_hy4_kv: %s\n", ok ? "PASS" : "FAILED");
  return ok;
}
#endif  // __CUDACC__

bool test_mla_flash(cudaStream_t st) {
  std::mt19937 rng(6541);
  bool ok = true;
  for (int pos : {0, 700}) for (int M : {1, 15, 37, 128, 529}) {
    constexpr int H = 64;
    DevBuf qa, qp, kc, kp, cc, cp, sinks(H * 4), ref((size_t)M * H * 512 * 2), out(ref.n);
    random_bf16(qa, (size_t)M * H * 512, rng); random_bf16(qp, (size_t)M * H * 64, rng);
    random_bf16(kc, 528 * 512, rng); random_bf16(kp, 528 * 64, rng);
    random_bf16(cc, (size_t)M * 512, rng); random_bf16(cp, (size_t)M * 64, rng);
    std::vector<float> sh(H);
    for (int h = 0; h < H; ++h) sh[h] = h % 4 == 0 ? 20.f : h % 4 == 1 ? -20.f : 0.125f * h;
    CUDA_CHECK(cudaMemcpy(sinks.p, sh.data(), sinks.n, cudaMemcpyHostToDevice));
    hy4_mla_swa_attn_reference(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sinks.as<float>(),
        M, pos, 528, 512, H, 1.f / std::sqrt(256.f), ref.as<bf16>(), st, cc.as<bf16>(), cp.as<bf16>());
    if (M < 16) {
      hy4_mla_swa_attn(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sinks.as<float>(),
          M, pos, 528, 512, H, 1.f / std::sqrt(256.f), out.as<bf16>(), st, cc.as<bf16>(), cp.as<bf16>());
    } else {
      hy4_mla_swa_flash(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sinks.as<float>(),
          M, pos, 528, 512, H, 1.f / std::sqrt(256.f), out.as<bf16>(), st, cc.as<bf16>(), cp.as<bf16>());
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= attention_close(ref, out, "test_swa_flash", M, pos, 512);
  }
  constexpr int M = 37, H = 32;
  for (int pos : {0, 700, 2300}) for (int topk : {0, 17, 257, 2048}) {
    DevBuf qa, qp, kc, kp, sinks(H * 4), ref((size_t)M * H * 512 * 2), out(ref.n);
    random_bf16(qa, (size_t)M * H * 512, rng); random_bf16(qp, (size_t)M * H * 64, rng);
    random_bf16(kc, (size_t)(pos + M) * 512, rng); random_bf16(kp, (size_t)(pos + M) * 64, rng);
    std::vector<float> sh(H);
    for (int h = 0; h < H; ++h) sh[h] = 0.25f * h - 4.f;
    CUDA_CHECK(cudaMemcpy(sinks.p, sh.data(), sinks.n, cudaMemcpyHostToDevice));
    DevBuf indices((size_t)M * topk * 4);
    if (topk) {
      std::vector<int32_t> ix((size_t)M * topk, -1);
      for (int m = 0; m < M; ++m) for (int k = 0; k < topk; ++k)
        if (m != 1 && k % 17 != 0) ix[(size_t)m * topk + k] = (k * 13 + m * 7) % (pos + M);
      CUDA_CHECK(cudaMemcpy(indices.p, ix.data(), indices.n, cudaMemcpyHostToDevice));
    }
    // Includes dense causal, non-tile-aligned topk, future entries, -1 holes,
    // an entirely masked row, and a null-sink case.
    const float* sink = topk == 17 ? nullptr : sinks.as<float>();
    hy4_mla_sparse_attn_reference(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sink,
        indices.as<int32_t>(), topk, M, pos, H, 1.f / std::sqrt(256.f), ref.as<bf16>(), st);
    hy4_mla_sparse_flash(qa.as<bf16>(), qp.as<bf16>(), kc.as<bf16>(), kp.as<bf16>(), sink,
        indices.as<int32_t>(), topk, M, pos, H, 1.f / std::sqrt(256.f), out.as<bf16>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    ok &= attention_close(ref, out, "test_sparse_flash", M, pos, topk);
  }
  return ok;
}

bool test_indexer_tiled(cudaStream_t st) {
  std::mt19937 rng(441);
  for (int M : {1, 7, 8, 37}) for (int G : {1, 31, 33, 257, 2049}) {
    DevBuf q, w, k, slots((size_t)M * 4), ref((size_t)M * G * 4), out(ref.n);
    random_bf16(q, (size_t)M * 16 * 128, rng); random_bf16(w, (size_t)M * 16, rng); random_bf16(k, (size_t)G * 128, rng);
    std::vector<int32_t> positions(M);
    for (int m = 0; m < M; ++m) positions[m] = m % 4 == 0 ? 0 : m % 4 == 1 ? 4 * G + 3 : (m * 131) % (4 * G);
    CUDA_CHECK(cudaMemcpy(slots.p, positions.data(), slots.n, cudaMemcpyHostToDevice));
    hy4_indexer_scores(q.as<bf16>(), w.as<bf16>(), k.as<bf16>(), slots.as<int32_t>(), M, G, ref.as<float>(), false, st);
    hy4_indexer_scores(q.as<bf16>(), w.as<bf16>(), k.as<bf16>(), slots.as<int32_t>(), M, G, out.as<float>(), true, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> a((size_t)M * G), b(a.size());
    CUDA_CHECK(cudaMemcpy(a.data(), ref.p, ref.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), out.p, out.n, cudaMemcpyDeviceToHost));
    if (std::memcmp(a.data(), b.data(), ref.n)) {
      printf("test_indexer_tiled: M=%d G=%d FAIL\n", M, G);
      return false;
    }
  }
  printf("test_indexer_tiled: all score bits and causal masks identical\n");
  return true;
}

#ifdef __CUDACC__
// Tensor-core indexer scores against the reference kernel: identical causal masks, scores equal to FP32 rounding, and the
// selection built from them. `bench` times both score kernels at a long-context shape (prints only).
bool test_indexer_tc(cudaStream_t st, bool bench) {
  std::mt19937 rng(20261203);
  bool ok = true;
  for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP8, Hy4KvFmt::FP4}) {
    double worst_rel = 0;
    for (int M : {1, 2, 4, 7, 8, 9, 37, 64}) for (int G : {1, 7, 127, 128, 129, 300, 2049}) {
      DevBuf q, w, raw, keys((size_t)G * hy4_idx_grp_row_bytes(fmt)), slots((size_t)M * 4), ref((size_t)M * G * 4), out(ref.n);
      random_bf16(q, (size_t)M * 16 * 128, rng); random_bf16(w, (size_t)M * 16, rng); random_bf16(raw, (size_t)G * 128, rng);
      kv_upload(keys.p, kv_oracle_pack(kv_download<bf16>(raw.p, (size_t)G * 128), true, fmt));
      std::vector<int32_t> positions(M);
      for (int m = 0; m < M; ++m) positions[m] = m % 5 == 0 ? -1 : m % 5 == 1 ? 4 * G + 3 : m % 5 == 2 ? 0 : (m * 131) % (4 * G);
      kv_upload(slots.p, positions);
      CUDA_CHECK(cudaMemset(out.p, 0x5a, out.n));
      hy4_indexer_scores(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, ref.as<float>(), false, st, fmt);
      hy4_indexer_scores_tc(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, out.as<float>(), st, fmt);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const auto a = kv_download<float>(ref.p, (size_t)M * G), b = kv_download<float>(out.p, (size_t)M * G);
      double signal = 0; size_t finite = 0;
      for (float x : a) if (x != -INFINITY) { signal += (double)x * x; ++finite; }
      const double rms = finite ? std::sqrt(signal / finite) : 1.;
      for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == -INFINITY || b[i] == -INFINITY) { if (a[i] != b[i]) { printf("test_indexer_tc %s: M=%d G=%d mask differs at %zu\n", hy4_kv_fmt_name(fmt), M, G, i); return false; } continue; }
        if (!std::isfinite(b[i])) { printf("test_indexer_tc %s: M=%d G=%d non-finite score\n", hy4_kv_fmt_name(fmt), M, G); return false; }
        worst_rel = std::max(worst_rel, std::fabs((double)a[i] - b[i]) / std::max(rms, 1e-20));
      }
    }
    // Selection: 4,096 groups, 127-group budget. Rows must be valid and sorted; nearly all picks must match the reference.
    constexpr int M = 96, G = 4096, K = 512;
    DevBuf q, w, raw, keys((size_t)G * hy4_idx_grp_row_bytes(fmt)), slots(M * 4), sa((size_t)M * G * 4), sb(sa.n);
    DevBuf ta((size_t)M * K * 4), tb(ta.n), ca(M * 4), cb(ca.n);
    random_bf16(q, (size_t)M * 16 * 128, rng); random_bf16(w, (size_t)M * 16, rng); random_bf16(raw, (size_t)G * 128, rng);
    kv_upload(keys.p, kv_oracle_pack(kv_download<bf16>(raw.p, (size_t)G * 128), true, fmt));
    std::vector<int32_t> positions(M);
    for (int m = 0; m < M; ++m) positions[m] = 4 * G - 1 - m * 61;
    kv_upload(slots.p, positions);
    hy4_indexer_scores(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, sa.as<float>(), false, st, fmt);
    hy4_indexer_scores_tc(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, sb.as<float>(), st, fmt);
    CUDA_CHECK(cudaStreamSynchronize(st));
    auto select = [&](DevBuf& scores, DevBuf& top, DevBuf& cnt) {
      hy4_indexer_select_only(scores.as<float>(), slots.as<int32_t>(), M, G, K / 4, K, top.as<int32_t>(), cnt.as<int32_t>(), st);
    };
    select(sa, ta, ca); select(sb, tb, cb);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto ia = kv_download<int32_t>(ta.p, (size_t)M * K), ib = kv_download<int32_t>(tb.p, (size_t)M * K);
    const auto na = kv_download<int32_t>(ca.p, M), nb = kv_download<int32_t>(cb.p, M);
    size_t same = 0, total = 0;
    for (int m = 0; m < M; ++m) {
      ok &= na[m] == nb[m] && nb[m] > 0 && nb[m] <= K;
      std::vector<int32_t> ra(ia.begin() + (size_t)m * K, ia.begin() + (size_t)m * K + na[m]);
      std::vector<int32_t> rb(ib.begin() + (size_t)m * K, ib.begin() + (size_t)m * K + nb[m]);
      for (size_t k = 1; k < rb.size(); ++k) ok &= rb[k] > rb[k - 1];
      for (int32_t t : rb) ok &= t >= 0 && t <= positions[m];
      std::vector<int32_t> both;
      std::set_intersection(ra.begin(), ra.end(), rb.begin(), rb.end(), std::back_inserter(both));
      same += both.size(); total += ra.size();
    }
    const double overlap = total ? (double)same / total : 0.;
    ok &= worst_rel <= 1e-4 && overlap >= 0.999;
    printf("test_indexer_tc %s: worst |diff| / rms = %.3g · selection overlap %.5f%% (%zu / %zu) %s\n", hy4_kv_fmt_name(fmt),
           worst_rel, overlap * 100., same, total, ok ? "PASS" : "FAIL");
  }
  // Exact radix-select & compaction stress at 180K context (45,003 groups, non-multiple of 4, ~85% ReLU zeros + ties).
  {
    constexpr int M_s = 3, G_s = 45003, K_s = 2048, BG_s = K_s / 4;
    std::vector<float> h_scores((size_t)M_s * G_s, 0.0f);
    std::vector<int32_t> h_slots = {4 * G_s - 2, 4 * G_s - 7, 8195};
    std::uniform_real_distribution<float> sdist(0.001f, 8.0f);
    for (int m = 0; m < M_s; ++m) {
      for (int g = 0; g < G_s; ++g) {
        if ((g * 17 + m * 31) % 7 == 0) h_scores[(size_t)m * G_s + g] = (g % 29 == 0) ? 1.25f : sdist(rng);
        else if ((g * 13 + m) % 97 == 0) h_scores[(size_t)m * G_s + g] = -0.0f;
      }
    }
    DevBuf d_scores(h_scores.size() * 4), d_slots(M_s * 4), d_top((size_t)M_s * K_s * 4), d_cnt(M_s * 4);
    kv_upload(d_scores.p, h_scores);
    kv_upload(d_slots.p, h_slots);
    hy4_indexer_select_only(d_scores.as<float>(), d_slots.as<int32_t>(), M_s, G_s, BG_s, K_s,
                            d_top.as<int32_t>(), d_cnt.as<int32_t>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto g_top = kv_download<int32_t>(d_top.p, (size_t)M_s * K_s);
    const auto g_cnt = kv_download<int32_t>(d_cnt.p, M_s);
    for (int m = 0; m < M_s; ++m) {
      const int qg = h_slots[m] / 4;
      const int n_avail = std::min(qg, G_s);
      const int budget = BG_s - 1;
      std::vector<int> idx(n_avail);
      for (int g = 0; g < n_avail; ++g) idx[g] = g;
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        float va = h_scores[(size_t)m * G_s + a];
        float vb = h_scores[(size_t)m * G_s + b];
        if (va == 0.0f) va = 0.0f;
        if (vb == 0.0f) vb = 0.0f;
        return va > vb;
      });
      idx.resize(std::min(n_avail, budget));
      std::sort(idx.begin(), idx.end());
      std::vector<int32_t> exp_toks;
      for (int g : idx) for (int j = 0; j < 4; ++j) exp_toks.push_back(g * 4 + j);
      const int n_tail = h_slots[m] - qg * 4 + 1;
      for (int j = 0; j < n_tail && (int)exp_toks.size() < K_s; ++j) exp_toks.push_back(qg * 4 + j);
      ok &= (g_cnt[m] == (int)exp_toks.size());
      for (int k = 0; k < K_s; ++k) {
        const int32_t want = (k < (int)exp_toks.size()) ? exp_toks[k] : -1;
        if (g_top[(size_t)m * K_s + k] != want) {
          printf("test_indexer_tc select_180k mismatch at m=%d k=%d: got %d want %d\n", m, k, g_top[(size_t)m * K_s + k], want);
          return false;
        }
      }
    }
    printf("test_indexer_tc select_180k (G=%d, ~85%% zeros + ties): bit-exact PASS\n", G_s);
  }
  if (bench) {
    for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP4}) for (int M : {1, 7}) for (int G : {8192, 44385}) {
      DevBuf q, w, raw, keys((size_t)G * hy4_idx_grp_row_bytes(fmt)), slots((size_t)M * 4), sa((size_t)M * G * 4), sb(sa.n);
      DevBuf top((size_t)M * 2048 * 4), cnt((size_t)M * 4);
      random_bf16(q, (size_t)M * 16 * 128, rng); random_bf16(w, (size_t)M * 16, rng); random_bf16(raw, (size_t)G * 128, rng);
      kv_upload(keys.p, kv_oracle_pack(kv_download<bf16>(raw.p, (size_t)G * 128), true, fmt));
      kv_upload(slots.p, std::vector<int32_t>(M, 4 * G - 1));
      auto timed = [&](auto&& f) {
        f(); CUDA_CHECK(cudaStreamSynchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) f();
        CUDA_CHECK(cudaStreamSynchronize(st));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.;
      };
      const double t_ref = timed([&] { hy4_indexer_scores(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, sa.as<float>(), false, st, fmt); });
      const double t_tc = timed([&] { hy4_indexer_scores_tc(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, sb.as<float>(), st, fmt); });
      const double t_sel = timed([&] { hy4_indexer_select_only(sb.as<float>(), slots.as<int32_t>(), M, G, 512, 2048, top.as<int32_t>(), cnt.as<int32_t>(), st); });
      printf("bench_indexer_decode %s: M=%d G=%d (context %dK) · ref %.3f ms · tc %.3f ms (x%.1f) · select %.3f ms · 12-layer step %.2f -> %.2f ms\n",
             hy4_kv_fmt_name(fmt), M, G, G * 4 / 1024, t_ref, t_tc, t_ref / t_tc, t_sel, 12. * (t_ref + t_sel), 12. * (t_tc + t_sel));
    }
    for (auto fmt : {Hy4KvFmt::BF16, Hy4KvFmt::FP4}) for (int G : {8192, 32768, 131072}) {
      const int M = (int)std::min<size_t>(2048, (64ull << 20) / G);
      DevBuf q, w, raw, keys((size_t)G * hy4_idx_grp_row_bytes(fmt)), slots((size_t)M * 4), sa((size_t)M * G * 4), sb(sa.n);
      DevBuf top((size_t)M * 2048 * 4), cnt((size_t)M * 4);
      random_bf16(q, (size_t)M * 16 * 128, rng); random_bf16(w, (size_t)M * 16, rng); random_bf16(raw, (size_t)G * 128, rng);
      kv_upload(keys.p, kv_oracle_pack(kv_download<bf16>(raw.p, (size_t)G * 128), true, fmt));
      kv_upload(slots.p, std::vector<int32_t>(M, 4 * G - 1));
      auto timed = [&](auto&& f) {
        f(); CUDA_CHECK(cudaStreamSynchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 3; ++i) f();
        CUDA_CHECK(cudaStreamSynchronize(st));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3.;
      };
      const double t_ref = timed([&] { hy4_indexer_scores(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, sa.as<float>(), false, st, fmt); });
      const double t_tc = timed([&] { hy4_indexer_scores_tc(q.as<bf16>(), w.as<bf16>(), keys.p, slots.as<int32_t>(), M, G, sb.as<float>(), st, fmt); });
      const double t_sel = timed([&] { hy4_indexer_select_only(sb.as<float>(), slots.as<int32_t>(), M, G, 512, 2048, top.as<int32_t>(), cnt.as<int32_t>(), st); });
      printf("bench_indexer %s: M=%d G=%d (context %dK) · reference %.2f ms · tensor-core %.2f ms (x%.1f) · select %.2f ms\n",
             hy4_kv_fmt_name(fmt), M, G, G * 4 / 1024, t_ref, t_tc, t_ref / t_tc, t_sel);
    }
  }
  return ok;
}
#endif  // __CUDACC__

#ifdef __CUDACC__
// The pipelined iHC pre-combine must write the bytes of the one-iteration-at-a-time kernel (post gates and combined row).
bool test_ihc_pre_pipelined(cudaStream_t st, bool bench) {
  std::mt19937 rng(771);
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  bool ok = true;
  for (int H : {256, 1028, 3072}) for (int M : {1, 3, 8, 37}) {
    Hy4HcWeights hc;
    std::vector<float> fn((size_t)8 * 4 * H), base(8), scale(2);
    for (auto& v : fn) v = dist(rng);
    for (auto& v : base) v = dist(rng) * 20.f;
    scale[0] = 0.7f; scale[1] = 1.3f;
    hc.fn.alloc(fn.size() * 4); hc.base.alloc(32); hc.scale.alloc(8);
    kv_upload(hc.fn.p, fn); kv_upload(hc.base.p, base); kv_upload(hc.scale.p, scale);
    DevBuf streams, post_a((size_t)M * 16), post_b(post_a.n), out_a((size_t)M * H * 2), out_b(out_a.n);
    random_bf16(streams, (size_t)M * 4 * H, rng);
    CUDA_CHECK(cudaMemset(post_b.p, 0x5a, post_b.n)); CUDA_CHECK(cudaMemset(out_b.p, 0x5a, out_b.n));
    hy4_ihc_pre_fused(streams.as<bf16>(), hc, M, H, 1e-6f, 1e-2f, 2.f, post_a.as<float>(), out_a.as<bf16>(), false, st);
    hy4_ihc_pre_fused(streams.as<bf16>(), hc, M, H, 1e-6f, 1e-2f, 2.f, post_b.as<float>(), out_b.as<bf16>(), true, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (!kv_same(post_a.p, post_b.p, post_a.n) || !kv_same(out_a.p, out_b.p, out_a.n)) {
      printf("test_ihc_pre_pipelined: H=%d M=%d FAIL\n", H, M);
      ok = false;
    }
    if (bench && H == 3072 && M == 1) {
      for (bool pipe : {false, true}) {
        for (int i = 0; i < 50; ++i) hy4_ihc_pre_fused(streams.as<bf16>(), hc, M, H, 1e-6f, 1e-2f, 2.f, post_a.as<float>(), out_a.as<bf16>(), pipe, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) hy4_ihc_pre_fused(streams.as<bf16>(), hc, M, H, 1e-6f, 1e-2f, 2.f, post_a.as<float>(), out_a.as<bf16>(), pipe, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        printf("bench_ihc_pre %s: %.2f us per call (one row, back-to-back launches)\n", pipe ? "pipelined" : "reference",
               std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000.);
      }
    }
  }
  printf("test_ihc_pre_pipelined: %s\n", ok ? "identical bytes PASS" : "FAIL");
  return ok;
}
#endif  // __CUDACC__

bool test_answer_mask(cudaStream_t st) {
  constexpr int R = 3, V = 8;
  std::vector<float> input(R * V), output(input.size());
  for (int i = 0; i < R * V; ++i) input[i] = (float)i;
  const int32_t ids[] = {2, 7};
  const float penalties[] = {0.f, 3.f, INFINITY};
  DevBuf lg(input.size() * 4), id(sizeof(ids)), pen(sizeof(penalties));
  CUDA_CHECK(cudaMemcpy(lg.p, input.data(), lg.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(id.p, ids, id.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pen.p, penalties, pen.n, cudaMemcpyHostToDevice));
  hy4_mask_logits(lg.as<float>(), R, V, pen.as<float>(), id.as<int32_t>(), 2, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(output.data(), lg.p, lg.n, cudaMemcpyDeviceToHost));
  for (int r = 0; r < R; ++r) for (int t = 0; t < V; ++t) {
    float expected = input[r * V + t];
    if (r > 0 && (t == 2 || t == 7)) expected = r == 2 ? -INFINITY : expected - 3.f;
    if (output[r * V + t] != expected) return false;
  }
  const bool ok = std::memcmp(output.data(), input.data(), V * sizeof(float)) == 0;

  // Verify fused 5-list `hy4_mask_logits_packed` matches 5 sequential `hy4_mask_logits` launches bit-for-bit
  // across overlapping/disjoint token lists, inactive slot masks, finite deltas, and INFINITY.
  constexpr int R2 = 4, V2 = 16;
  std::vector<float> in2(R2 * V2), ref2(R2 * V2), got2(R2 * V2);
  for (int i = 0; i < R2 * V2; ++i) in2[i] = 0.25f * (float)(i - 17);
  const int32_t l0[] = {1, 5, 11};
  const int32_t l1[] = {3, 5};
  const int32_t l2[] = {7};
  const int32_t l3[] = {11, 14};
  const int32_t l4[] = {2, 14, 15};
  const int32_t* lists[5] = {l0, l1, l2, l3, l4};
  const int lens[5] = {3, 2, 1, 2, 3};
  // Slot 2 is intentionally inactive (all 0.f -> omitted from active_mask) to test active_mask filtering.
  const float pen5[5 * R2] = {
      0.f, 5.f, 2.5f, INFINITY,  // slot 0
      1.5f, 0.f, 3.0f, 4.0f,     // slot 1
      0.f, 0.f, 0.f, 0.f,        // slot 2 (inactive)
      0.f, 1.25f, 0.f, 2.0f,     // slot 3
      0.5f, 0.f, INFINITY, 1.0f  // slot 4
  };
  const uint32_t active_mask = (1u << 0) | (1u << 1) | (1u << 3) | (1u << 4);
  std::vector<uint8_t> bits(V2, 0);
  for (int s = 0; s < 5; ++s) for (int j = 0; j < lens[s]; ++j) bits[lists[s][j]] |= static_cast<uint8_t>(1u << s);
  std::vector<uint32_t> packed;
  for (int id_i = 0; id_i < V2; ++id_i) if (bits[id_i]) packed.push_back((static_cast<uint32_t>(bits[id_i]) << 24) | static_cast<uint32_t>(id_i));

  DevBuf lg_ref(in2.size() * 4), lg_got(in2.size() * 4), pen5_d(sizeof(pen5)), pk_d(packed.size() * sizeof(uint32_t));
  CUDA_CHECK(cudaMemcpy(lg_ref.p, in2.data(), lg_ref.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(lg_got.p, in2.data(), lg_got.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pen5_d.p, pen5, pen5_d.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pk_d.p, packed.data(), pk_d.n, cudaMemcpyHostToDevice));
  for (int s = 0; s < 5; ++s) {
    if (!(active_mask & (1u << s))) continue;
    DevBuf ids_s(lens[s] * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(ids_s.p, lists[s], ids_s.n, cudaMemcpyHostToDevice));
    hy4_mask_logits(lg_ref.as<float>(), R2, V2, pen5_d.as<float>() + s * R2, ids_s.as<int32_t>(), lens[s], st);
  }
  hy4_mask_logits_packed(lg_got.as<float>(), R2, V2, pen5_d.as<float>(), pk_d.as<uint32_t>(), (int)packed.size(), active_mask, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(ref2.data(), lg_ref.p, lg_ref.n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got2.data(), lg_got.p, lg_got.n, cudaMemcpyDeviceToHost));
  const bool ok_packed = (std::memcmp(ref2.data(), got2.data(), ref2.size() * sizeof(float)) == 0);
  const bool all_ok = ok && ok_packed;
  printf("test_answer_mask: off row bitwise, finite/infinite & 5-list packed parity %s\n", all_ok ? "PASS" : "FAIL");
  return all_ok;
}

// Independent format oracle: neither the encoder nor the shared dequantizer
// supplies this table or nibble extraction to the reference.
float mx_weight(const uint8_t* w, const uint8_t* s, int row, int col, int K) {
  constexpr float grid[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const uint8_t byte = w[(size_t)row * (K / 2) + col / 2];
  const uint8_t nibble = (byte >> (4 * (col & 1))) & 15;
  return std::ldexp((nibble & 8) ? -grid[nibble & 7] : grid[nibble & 7],
                    (int)s[(size_t)row * (K / 32) + col / 32] - 127);
}

uint8_t mx_nearest(float value, int exponent) {
  constexpr double grid[] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
  const double v = std::fabs((double)value), scale = std::ldexp(1., exponent - 127);
  int best = 0;
  double err = v;
  for (int c = 1; c < 8; ++c) {
    const double d = std::fabs(v - grid[c] * scale);
    if (d < err || (d == err && !(c & 1))) { err = d; best = c; }
  }
  return (uint8_t)(best | (value < 0 ? 8 : 0));
}

bool test_hy4_mxfp4_quant(cudaStream_t st) {
  constexpr int N = 1536, K = 1536;
  const auto L = Hy4ExpertLayout::make_mxfp4(K, N);
  if (!L.mxfp4 || L.w_gu_bytes != 1179648 || L.w_dn_bytes != 1179648 || L.s_gu_bytes != 73728 ||
      L.s_dn_bytes != 73728 || L.total != 3760128 || L.total * 20992ull != 78932606976ull) return false;
  for (size_t off : {L.off_gw, L.off_uw, L.off_dw, L.off_gs, L.off_us, L.off_ds, L.total}) if (off % 256) return false;
  std::mt19937 rng(120);
  std::normal_distribution<float> normal(0.f, 1.5f);
  std::vector<uint8_t> fp8((size_t)N * K), q0(fp8.size() / 2), q1(q0.size()), s0(fp8.size() / 32), s1(s0.size());
  std::vector<float> scale((N / 128) * (K / 128));
  size_t improved = 0;
  for (int distribution = 0; distribution < 2; ++distribution) {
    for (size_t i = 0; i < fp8.size(); ++i) {
      const float v = distribution ? normal(rng) : (float)((int)(i % 57) - 28) * .25f;
      fp8[i] = f32_to_e4m3_host(v);
    }
    for (size_t i = 0; i < scale.size(); ++i) scale[i] = .0078125f * (1 + i % 5);
    // Zero, every sign/nibble, midpoint ties and a mild outlier where e0-1 wins.
    std::fill_n(fp8.data(), 32, 0);
    for (int j = 32; j < 64; ++j) fp8[j] = f32_to_e4m3_host(j == 32 ? 6.5f : .5f);
    constexpr float ties[] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f, 6.f};
    for (int j = 64; j < 96; ++j) fp8[j] = f32_to_e4m3_host(ties[j % 8] * (j & 8 ? -1.f : 1.f));
    mxfp4::quantize(fp8.data(), scale.data(), N, K, q0.data(), s0.data(), false);
    mxfp4::quantize(fp8.data(), scale.data(), N, K, q1.data(), s1.data(), true);
    double total0 = 0, total1 = 0;
    for (int n = 0; n < N; ++n) for (int b = 0; b < K / 32; ++b) {
      float w[32], amax = 0;
      for (int j = 0; j < 32; ++j) {
        w[j] = e4m3_to_f32(fp8[(size_t)n * K + b * 32 + j]) * scale[(n / 128) * (K / 128) + b / 4];
        amax = std::max(amax, std::fabs(w[j]));
      }
      const int e0 = amax == 0 ? 0 : std::clamp((int)std::ceil(std::log2((double)amax / 6.)) + 127, 1, 254);
      const size_t sb = (size_t)n * (K / 32) + b;
      if (s0[sb] != e0 || (s1[sb] != e0 && s1[sb] != std::max(1, e0 - 1))) return false;
      double err[2]{};
      for (int j = 0; j < 32; ++j) for (int mode = 0; mode < 2; ++mode) {
        const auto& q = mode ? q1 : q0; const auto& s = mode ? s1 : s0;
        const int col = b * 32 + j;
        const uint8_t nib = (q[(size_t)n * (K / 2) + col / 2] >> (4 * (col & 1))) & 15;
        if (nib != mx_nearest(w[j], s[sb])) return false;
        const double d = (double)w[j] - mx_weight(q.data(), s.data(), n, col, K);
        err[mode] += d * d;
      }
      if (err[1] > err[0]) return false;
      if (e0 > 1) {
        uint8_t candidate[16]{};
        const uint8_t sc = (uint8_t)(e0 - 1);
        for (int j = 0; j < 32; ++j) candidate[j / 2] |= (uint8_t)(mx_nearest(w[j], sc) << (4 * (j & 1)));
        double other = 0;
        for (int j = 0; j < 32; ++j) {
          const double d = (double)w[j] - mx_weight(candidate, &sc, 0, j, 32);
          other += d * d;
        }
        if (s1[sb] != (other < err[0] ? e0 - 1 : e0)) return false;
      }
      improved += err[1] < err[0]; total0 += err[0]; total1 += err[1];
    }
    printf("test_hy4_mxfp4_quant distribution=%d RTN=%.9g MSE=%.9g\n", distribution, total0, total1);
#ifndef HIVE_FAKE_CUDA
    // Basis rows expose exact nibble order and per-row/block UE8M0 addressing
    // through real SM120 e4m3 x e2m1 instructions (including zero scale codes).
    constexpr int M = 8;
    const int columns[M] = {0, 1, 31, 32, 63, 64, 127, 1535};
    std::vector<bf16> input((size_t)M * K, f2bf(0));
    for (int r = 0; r < M; ++r) input[(size_t)r * K + columns[r]] = f2bf(1);
    DevBuf xd(input.size() * 2), xq(input.size()), xs(input.size() / 32), qd(q0.size()), sd(s0.size()), out((size_t)M * N * 4);
    CUDA_CHECK(cudaMemcpy(xd.p, input.data(), xd.n, cudaMemcpyHostToDevice));
    k::act_quant_fp8(xd.as<bf16>(), M, K, xq.as<uint8_t>(), xs.as<uint8_t>(), st);
    for (int mode = 0; mode < 2; ++mode) {
      const auto& q = mode ? q1 : q0; const auto& s = mode ? s1 : s0;
      CUDA_CHECK(cudaMemcpyAsync(qd.p, q.data(), qd.n, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(sd.p, s.data(), sd.n, cudaMemcpyHostToDevice, st));
      k::gemm_bs_mx_tiled(xq.as<uint8_t>(), xs.as<uint8_t>(), qd.as<uint8_t>(), sd.as<uint8_t>(), true,
                          M, N, K, nullptr, out.as<float>(), st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> got((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(got.data(), out.p, out.n, cudaMemcpyDeviceToHost));
      for (int r = 0; r < M; ++r) for (int n = 0; n < N; ++n)
        if (got[(size_t)r * N + n] != mx_weight(q.data(), s.data(), n, columns[r], K)) return false;
    }
#endif
  }
  // Tiny nonzero blocks clamp the exponent to 1; truly zero blocks use 0.
  std::array<uint8_t, 64> tiny{};
  tiny.fill(0x38);
  const float tiny_scale = std::ldexp(1.f, -140);
  uint8_t tq[32], ts[2];
  mxfp4::quantize(tiny.data(), &tiny_scale, 1, 64, tq, ts, true);
  if (ts[0] != 1 || ts[1] != 1 || std::any_of(std::begin(tq), std::end(tq), [](uint8_t c) { return c != 0; })) return false;
  tiny[0] = 0x7f;
  bool rejected = false;
  try { mxfp4::quantize(tiny.data(), &tiny_scale, 1, 64, tq, ts, true); }
  catch (const std::runtime_error&) { rejected = true; }
  printf("test_hy4_mxfp4_quant: improved_blocks=%zu, layout and non-finite rejection %s\n", improved, rejected ? "PASS" : "FAIL");
  return improved > 0 && rejected;
}

bool test_hy4_mxfp4_cache_file() {
  // Keep every test artifact under the invocation directory, and remove only
  // this test's unique directory on all exits.
  std::string pattern = ".hy4-mxfp4-test-XXXXXX";
  if (!mkdtemp(pattern.data())) return false;
  struct Cleanup { std::string path; ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path, ec); } } cleanup{pattern};
  const auto dir = std::filesystem::path(pattern);
  for (const char* name : {"config.json", "model.safetensors.index.json", "weights.safetensors"})
    std::ofstream(dir / name, std::ios::binary) << "fixture";
  const auto fp = mxfp4::fingerprint(pattern);
  if (fp.shards != 1 || fp.safetensors_bytes != 7) return false;
  std::ofstream(dir / "config.json", std::ios::binary) << "changed config";
  if (mxfp4::fingerprint(pattern).hash == fp.hash) return false;
  const auto L = Hy4ExpertLayout::make_mxfp4(1536, 1536);
  const mxfp4::CacheKey key{1, 3, 1536, 1536, L.total, fp, true};
  std::vector<uint8_t> expected(3 * L.total), got(expected.size());
  for (size_t i = 0; i < expected.size(); ++i) expected[i] = (uint8_t)((i * 37 + (i >> 13)) & 255);
  const std::string path = (dir / "experts.bin").string();
  ScopedEnv cache("HIVE_HY4_MXFP4_CACHE", path.c_str());
  int builds = 0;
  auto build = [&] { ++builds; std::copy(expected.begin(), expected.end(), got.begin()); };
  auto run = [&] { return mxfp4::load_or_build(getenv("HIVE_HY4_MXFP4_CACHE"), key, got.data(), got.size(), 32, build); };
  if (run() || builds != 1 || got != expected) return false;
  std::fill(got.begin(), got.end(), 0);
  if (!run() || builds != 1 || got != expected) return false;
  // Each geometry/fingerprint/policy field and reserved header bytes must be
  // checked. Every corrupt file is replaced and immediately reloads bytewise.
  for (int offset : {0, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80}) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    char c = 0; f.seekg(offset); f.read(&c, 1); c ^= 0x40;
    f.seekp(offset); f.write(&c, 1); f.close();
    const int before = builds;
    if (run() || builds != before + 1 || !run() || got != expected) return false;
  }
  std::filesystem::resize_file(path, 128 + got.size() - 1);
  if (run() || !run() || got != expected) return false;
  // Switching MSE must never silently reuse the other quantizer's records.
  auto rtn = key; rtn.mse = false;
  if (mxfp4::load_or_build(path, rtn, got.data(), got.size(), 2, build)) return false;
  if (run() || !run()) return false;
  // With no path, only build runs and no file is required.
  if (mxfp4::load_or_build("", key, got.data(), got.size(), 2, build) || got != expected) return false;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    if (e.path().filename().string().find(".tmp") != std::string::npos) return false;
  printf("test_hy4_mxfp4_cache_file: parallel reload, header rejection, regeneration and atomic cleanup PASS\n");
  return true;
}

std::vector<uint8_t> mx_records(int H, int I, int E) {
  const auto L = Hy4ExpertLayout::make_mxfp4(H, I);
  std::vector<uint8_t> records((size_t)E * L.total, 0), fp8((size_t)H * I);
  std::vector<float> scale((size_t)((H + 127) / 128) * ((I + 127) / 128));
  std::mt19937 rng(213);
  std::normal_distribution<float> normal(0.f, 1.f);
  for (int e = 0; e < E; ++e) {
    auto matrix = [&](size_t wo, size_t so, int N, int K) {
      for (auto& q : fp8) q = f32_to_e4m3_host(normal(rng));
      for (size_t b = 0; b < scale.size(); ++b) scale[b] = (1.f + .125f * ((b + e) % 5)) / std::sqrt((float)K);
      mxfp4::quantize(fp8.data(), scale.data(), N, K, records.data() + (size_t)e * L.total + wo,
                      records.data() + (size_t)e * L.total + so, true);
    };
    matrix(L.off_gw, L.off_gs, I, H); matrix(L.off_uw, L.off_us, I, H); matrix(L.off_dw, L.off_ds, H, I);
  }
  return records;
}

std::vector<float> mx_act_reference(const std::vector<bf16>& input, int K) {
  std::vector<float> out(input.size());
  for (size_t b = 0; b < input.size(); b += 32) {
    float amax = 1e-4f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(bf2f(input[b + j])));
    const float divided = amax * (1.f / 448.f);
    const float sc = std::exp2((float)std::ceil(std::log2((double)divided)));
    for (int j = 0; j < 32; ++j)
      out[b + j] = e4m3_to_f32(f32_to_e4m3_host(std::clamp(bf2f(input[b + j]) / sc, -448.f, 448.f))) * sc;
  }
  HIVE_CHECK(K % 32 == 0 && input.size() % K == 0, "MXFP4 activation oracle shape");
  return out;
}

// Exact FP32-dequantized weights and FP32 cuBLAS (no TF32 or MX kernels).
// Reproduce the documented BF16 boundaries, clamped SwiGLU * routing weight,
// and FP8 activation quantization independently on the host between GEMMs.
std::vector<float> mx_reference(const Hy4ExpertLayout& L, int E, int K, const std::vector<uint8_t>& records,
                                const std::vector<bf16>& input, const std::vector<int32_t>& ids,
                                const std::vector<float>& weights, const std::vector<float>& initial, cudaStream_t st) {
  const int M = (int)(input.size() / L.H);
  const auto x = mx_act_reference(input, L.H);
  std::vector<float> result = initial;
  Blas blas(st);
  for (int e = 0; e < E; ++e) {
    std::vector<int> rows, choices;
    for (int m = 0; m < M; ++m) for (int j = 0; j < K; ++j) if (ids[(size_t)m * K + j] == e) {
      rows.push_back(m); choices.push_back(m * K + j);
    }
    const int R = (int)rows.size();
    if (!R) continue;
    std::vector<float> gathered((size_t)R * L.H), matrix((size_t)L.H * L.I), gate((size_t)R * L.I), up(gate.size());
    for (int r = 0; r < R; ++r) std::copy_n(x.data() + (size_t)rows[r] * L.H, L.H, gathered.data() + (size_t)r * L.H);
    DevBuf xd(gathered.size() * 4), wd(matrix.size() * 4), gd(gate.size() * 4), ud(up.size() * 4), yd((size_t)R * L.H * 4);
    CUDA_CHECK(cudaMemcpyAsync(xd.p, gathered.data(), xd.n, cudaMemcpyHostToDevice, st));
    const uint8_t* rec = records.data() + (size_t)e * L.total;
    auto multiply = [&](size_t wo, size_t so, int N, int C, const DevBuf& a, DevBuf& out) {
      for (int n = 0; n < N; ++n) for (int c = 0; c < C; ++c) matrix[(size_t)n * C + c] = mx_weight(rec + wo, rec + so, n, c, C);
      CUDA_CHECK(cudaMemcpyAsync(wd.p, matrix.data(), wd.n, cudaMemcpyHostToDevice, st));
      blas.gemm_f32(a.as<float>(), wd.as<float>(), out.as<float>(), R, N, C);
      CUDA_CHECK(cudaStreamSynchronize(st));  // matrix host storage is reused by the next call
    };
    multiply(L.off_gw, L.off_gs, L.I, L.H, xd, gd);
    multiply(L.off_uw, L.off_us, L.I, L.H, xd, ud);
    CUDA_CHECK(cudaMemcpy(gate.data(), gd.p, gd.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(up.data(), ud.p, ud.n, cudaMemcpyDeviceToHost));
    std::vector<bf16> mid(gate.size());
    for (int r = 0; r < R; ++r) for (int i = 0; i < L.I; ++i) {
      const size_t at = (size_t)r * L.I + i;
      const float g = std::min(bf2f(f2bf(gate[at])), 10.f), u = std::clamp(bf2f(f2bf(up[at])), -10.f, 10.f);
      mid[at] = f2bf(g / (1.f + std::exp(-g)) * u * weights[choices[r]]);
    }
    const auto yq = mx_act_reference(mid, L.I);
    CUDA_CHECK(cudaMemcpyAsync(gd.p, yq.data(), gd.n, cudaMemcpyHostToDevice, st));
    multiply(L.off_dw, L.off_ds, L.H, L.I, gd, yd);
    std::vector<float> output((size_t)R * L.H);
    CUDA_CHECK(cudaMemcpy(output.data(), yd.p, yd.n, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) for (int h = 0; h < L.H; ++h)
      result[(size_t)rows[r] * L.H + h] += bf2f(f2bf(output[(size_t)r * L.H + h]));
  }
  return result;
}

bool mx_compare(const std::vector<float>& got, const std::vector<float>& expected, const std::vector<float>& initial,
                 const char* name, int M, int slots) {
  double dot = 0, aa = 0, bb = 0;
  float worst = 0, peak = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    // Remove the nonzero initial accumulator so it cannot inflate cosine.
    const float a = got[i] - initial[i], b = expected[i] - initial[i];
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    dot += (double)a * b; aa += (double)a * a; bb += (double)b * b;
    worst = std::max(worst, std::fabs(a - b)); peak = std::max(peak, std::fabs(b));
  }
  const double cos = aa == 0 && bb == 0 ? 1. : dot / std::sqrt(aa * bb);
  const bool pass = cos > .999 && worst < .02f * peak + .002f;
  printf("%s M=%d slots=%d cosine=%.9f max_abs=%.7g bound=%.7g %s\n", name, M, slots, cos, worst, .02f * peak + .002f, pass ? "PASS" : "FAIL");
  return pass;
}

bool mx_executor_cases(cudaStream_t st, bool decode, int H, int I, int E, int K, const std::vector<int>& sizes) {
  ScopedEnv mode("HIVE_HY4_EXPERTS_MXFP4", "1"), vmm("HIVE_HY4_SLOTS_VMM", "0"),
      staging("HIVE_STAGING", "2"), free_host("HIVE_HY4_MXFP4_FREE_HOST", "0");
  const auto L = Hy4ExpertLayout::make_mxfp4(H, I);
  const auto records = mx_records(H, I, E);
  Blas blas(st);
  for (int M : sizes) {
    std::mt19937 rng(1234 + M);
    std::normal_distribution<float> normal(0.f, .75f);
    std::vector<bf16> input((size_t)M * H);
    for (size_t i = 0; i < input.size(); ++i) input[i] = f2bf(normal(rng) * (i / H % 11 == 0 ? 8.f : 1.f));
    std::vector<int32_t> ids((size_t)M * K);
    std::vector<float> weights(ids.size()), initial(input.size(), .03125f);
    for (int m = 0; m < M; ++m) for (int j = 0; j < K; ++j) {
      // E=129 exercises >128 unique groups at M=8. Other cases share a hot
      // expert to cover n>8 and n>max_rows, with unsorted, distinct route IDs.
      ids[(size_t)m * K + j] = E == 129 ? (m * K + j) % E : (j == 0 ? 0 : 1 + (m * 7 + K - j) % (E - 1));
      weights[(size_t)m * K + j] = (3.998f / K) * (.75f + .125f * ((m + j) % 5));
    }
    if (M > 32) { ids[K + 1] = -1; weights[K + 2] = 0.f; }
    const auto expected = mx_reference(L, E, K, records, input, ids, weights, initial, st);
    DevBuf xd(input.size() * 2), out(initial.size() * 4);
    CUDA_CHECK(cudaMemcpyAsync(xd.p, input.data(), xd.n, cudaMemcpyHostToDevice, st));
    std::vector<float> full(initial.size()), first(initial.size()), got(initial.size());
    for (int slots : {E, 2, 0}) {
      auto ex = Hy4ExpertsTestAccess::make(H, I, E, K, slots, records, 2);
      ex->prepare_mxfp4(M, st);
      if (slots == 2) ex->warm_from_keys({1, E - 1});  // hits interleaved with misses in expert order
      if (ex->all_resident() != (slots == E) || !Hy4ExpertsTestAccess::valid(*ex)) return false;
      for (int repeat = 0; repeat < 2; ++repeat) {
        CUDA_CHECK(cudaMemcpyAsync(out.p, initial.data(), out.n, cudaMemcpyHostToDevice, st));
        if (decode) ex->decode_layer(0, M, ids.data(), weights.data(), xd.as<bf16>(), out.as<float>(), st);
        else {
          ex->prefill_layer(0, 0, nullptr, nullptr, nullptr, nullptr, blas, st);
          ex->prefill_layer(0, M, ids.data(), weights.data(), xd.as<bf16>(), out.as<float>(), blas, st);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(got.data(), out.p, out.n, cudaMemcpyDeviceToHost));
        if (repeat == 0) {
          first = got;
          if (!mx_compare(got, expected, initial, decode ? "test_hy4_mxfp4_decode" : "test_hy4_mxfp4_prefill", M, slots)) return false;
        } else if (std::memcmp(first.data(), got.data(), out.n)) return false;
      }
      if (slots == E) full = got;
      else if (std::memcmp(full.data(), got.data(), out.n)) return false;
      if (!Hy4ExpertsTestAccess::valid(*ex) || ex->stats().cpu || (slots == E && ex->stats().streamed) ||
          (slots < E && !ex->stats().streamed)) return false;
      // An empty routing set must preserve the accumulator without launching
      // a zero-group fused kernel or reading an uninitialized descriptor.
      std::vector<int32_t> empty(ids.size(), -1);
      if (decode) ex->decode_layer(0, M, empty.data(), weights.data(), xd.as<bf16>(), out.as<float>(), st);
      else ex->prefill_layer(0, M, empty.data(), weights.data(), xd.as<bf16>(), out.as<float>(), blas, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(first.data(), out.p, out.n, cudaMemcpyDeviceToHost));
      if (std::memcmp(first.data(), got.data(), out.n)) return false;
    }
  }
  return true;
}

bool test_hy4_mxfp4_decode(cudaStream_t st) {
  return mx_executor_cases(st, true, 1536, 1536, 20, 16, {1, 4, 8, 12, 24, 32}) &&
         mx_executor_cases(st, true, 128, 256, 129, 17, {8});
}

bool test_hy4_mxfp4_prefill(cudaStream_t st) {
  return mx_executor_cases(st, false, 1536, 1536, 20, 16, {32, 256, 2048}) &&
         mx_executor_cases(st, false, 128, 256, 4, 2, {16385});
}

bool test_hy4_mxfp4_residency(cudaStream_t st) {
  ScopedEnv mode("HIVE_HY4_EXPERTS_MXFP4", "1"), vmm("HIVE_HY4_SLOTS_VMM", "0"), staging("HIVE_STAGING", "2");
  const auto L = Hy4ExpertLayout::make_mxfp4(128, 256);
  const auto records = mx_records(128, 256, 8);
  for (const char* release : {"0", "1"}) {
    ScopedEnv free_host("HIVE_HY4_MXFP4_FREE_HOST", release);
    auto ex = Hy4ExpertsTestAccess::make(128, 256, 8, 2, 0, records, 2);
    ex->prepare_mxfp4(32, st);
    // Deferred cache allocation must prewarm, and must cap even SIZE_MAX.
    if (ex->alloc_cache(SIZE_MAX) != 8 || !ex->all_resident() || !Hy4ExpertsTestAccess::resident_bytes(*ex, records)) return false;
    if (Hy4ExpertsTestAccess::has_host(*ex) != (release[0] == '0')) return false;
    if (ex->host_bytes() != (release[0] == '0' ? records.size() : 0)) return false;
    ex->after_step(1, st);
    if (ex->n_pending() || ex->stats().evicted) return false;
    if (ex->sleep_release() != 10 * L.total || !ex->asleep() || ex->all_resident() || !Hy4ExpertsTestAccess::has_host(*ex)) return false;
    if (ex->wake_alloc(8, 0) != 8 || !ex->all_resident() || !Hy4ExpertsTestAccess::resident_bytes(*ex, records)) return false;
    ex->sleep_release();
    if (ex->wake_alloc(2, 0) != 2 || ex->all_resident() || !Hy4ExpertsTestAccess::has_host(*ex)) return false;
    if (ex->warm_from_keys({1, 7}) != 2 || !Hy4ExpertsTestAccess::valid(*ex)) return false;
  }
  // VMM tail reclamation must restore a released host arena before unmapping,
  // then bulk prewarm again if regrowth recovers enough slots for all experts.
  if (grow_backend()) {
    ScopedEnv elastic("HIVE_HY4_SLOTS_VMM", "1");
    const auto elastic_records = mx_records(512, 512, 8);
    for (const char* release : {"0", "1"}) {
      ScopedEnv free_host("HIVE_HY4_MXFP4_FREE_HOST", release);
      auto ex = Hy4ExpertsTestAccess::make(512, 512, 8, 2, 8, elastic_records, 2);
      if (!ex->all_resident() || !ex->shrink_cache(1) || ex->all_resident() || ex->n_slots() >= 8 ||
          !Hy4ExpertsTestAccess::has_host(*ex) || !Hy4ExpertsTestAccess::valid(*ex)) return false;
      if (ex->regrow_cache(0) <= 0 || ex->n_slots() != 8 || !ex->all_resident() ||
          !Hy4ExpertsTestAccess::resident_bytes(*ex, elastic_records)) return false;
      if (ex->host_bytes() != (release[0] == '0' ? elastic_records.size() : 0)) return false;
    }
  } else {
    printf("test_hy4_mxfp4_residency: VMM shrink/regrow skipped (driver unavailable)\n");
  }
  printf("test_hy4_mxfp4_residency: slot cap, prewarm, host release, sleep/wake, shrink/regrow PASS\n");
  return true;
}

bool test_hy4_mxfp4_direct_graph(cudaStream_t st) {
  ScopedEnv mode("HIVE_HY4_EXPERTS_MXFP4", "1"), vmm("HIVE_HY4_SLOTS_VMM", "0"), staging("HIVE_STAGING", "2");
  auto run_cfg = [&](int H, int I, int E, int K) -> bool {
    const auto records = mx_records(H, I, E);
    auto ex = Hy4ExpertsTestAccess::make(H, I, E, K, E, records, 2);
    ex->prepare_mxfp4(32, st);
    if (!ex->all_resident() || !ex->can_direct_gpu_decode(1) || !ex->can_direct_gpu_decode(8) || ex->can_direct_gpu_decode(9)) {
      fprintf(stderr, "test_hy4_mxfp4_direct_graph: can_direct_gpu_decode check failed\n");
      return false;
    }
    DevBuf x_d, ids_d, w_d, out_ref_d, out_dir_d;
    x_d.alloc((size_t)8 * H * sizeof(bf16));
    ids_d.alloc((size_t)8 * K * sizeof(int32_t));
    w_d.alloc((size_t)8 * K * sizeof(float));
    out_ref_d.alloc((size_t)8 * H * sizeof(float));
    out_dir_d.alloc((size_t)8 * H * sizeof(float));

    auto fill_inputs = [&](int M, uint32_t seed, std::vector<bf16>& x_h, std::vector<int32_t>& ids_h, std::vector<float>& w_h) {
      std::mt19937 rng(seed);
      std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
      std::uniform_real_distribution<float> wdist(0.05f, 0.95f);
      x_h.resize((size_t)M * H);
      for (auto& v : x_h) v = f2bf(xdist(rng));
      ids_h.resize((size_t)M * K);
      w_h.resize((size_t)M * K);
      for (int m = 0; m < M; ++m) {
        std::vector<int32_t> pool(E);
        std::iota(pool.begin(), pool.end(), 0);
        // Bias some experts near the top and bottom of [0..E-1] to hit multi-pass boundaries and cross-row reuse.
        std::shuffle(pool.begin(), pool.end(), rng);
        if (E >= 512 && K >= 4) {
          pool[0] = E - 1;
          pool[1] = 256;
          pool[2] = 255;
          pool[3] = 0;
          std::vector<int32_t> uniq;
          uniq.reserve(K);
          for (int v : pool) {
            if (std::find(uniq.begin(), uniq.end(), v) == uniq.end()) {
              uniq.push_back(v);
              if ((int)uniq.size() == K) break;
            }
          }
          for (int k = 0; k < K; ++k) ids_h[(size_t)m * K + k] = uniq[k];
        } else {
          for (int k = 0; k < K; ++k) ids_h[(size_t)m * K + k] = pool[k];
        }
        for (int k = 0; k < K; ++k) w_h[(size_t)m * K + k] = wdist(rng);
      }
    };

    for (int M : {1, 2, 4, 6, 8}) {
      std::vector<bf16> x_h;
      std::vector<int32_t> ids_h;
      std::vector<float> w_h;
      fill_inputs(M, 7700u + (uint32_t)M * 31u + (uint32_t)E, x_h, ids_h, w_h);
      CUDA_CHECK(cudaMemcpyAsync(x_d.p, x_h.data(), x_h.size() * sizeof(bf16), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(ids_d.p, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(w_d.p, w_h.data(), w_h.size() * sizeof(float), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemsetAsync(out_ref_d.p, 0, (size_t)M * H * sizeof(float), st));
      CUDA_CHECK(cudaMemsetAsync(out_dir_d.p, 0, (size_t)M * H * sizeof(float), st));

      ex->decode_layer(0, M, ids_h.data(), w_h.data(), x_d.as<bf16>(), out_ref_d.as<float>(), st);
      ex->decode_layer_gpu_direct(0, M, ids_d.as<int32_t>(), w_d.as<float>(), x_d.as<bf16>(), out_dir_d.as<float>(), st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<float> ref((size_t)M * H), dir((size_t)M * H);
      CUDA_CHECK(cudaMemcpy(ref.data(), out_ref_d.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(dir.data(), out_dir_d.p, dir.size() * sizeof(float), cudaMemcpyDeviceToHost));
      if (std::memcmp(ref.data(), dir.data(), ref.size() * sizeof(float)) != 0) {
        float mad = 0.f;
        for (size_t i = 0; i < ref.size(); ++i) mad = std::max(mad, std::fabs(ref[i] - dir[i]));
        fprintf(stderr, "test_hy4_mxfp4_direct_graph M=%d E=%d mismatch max_abs=%g\n", M, E, mad);
        return false;
      }

      // Capture decode_layer_gpu_direct with Hy4DirectZeroScope (no cudaMemsetAsync!) into a CUDA Graph and replay twice.
      cudaGraph_t g = nullptr;
      cudaGraphExec_t exec = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      {
        Hy4DirectZeroScope zero_scope;
        ex->decode_layer_gpu_direct(0, M, ids_d.as<int32_t>(), w_d.as<float>(), x_d.as<bf16>(), out_dir_d.as<float>(), st, false);
      }
      CUDA_CHECK(cudaStreamEndCapture(st, &g));
      CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
      CUDA_CHECK(cudaGraphDestroy(g));

      for (int rep = 0; rep < 2; ++rep) {
        fill_inputs(M, 9100u + (uint32_t)M * 17u + (uint32_t)rep * 101u, x_h, ids_h, w_h);
        std::vector<float> dirty((size_t)M * H, 777.25f);
        CUDA_CHECK(cudaMemcpyAsync(x_d.p, x_h.data(), x_h.size() * sizeof(bf16), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(ids_d.p, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(w_d.p, w_h.data(), w_h.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(out_dir_d.p, dirty.data(), dirty.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemsetAsync(out_ref_d.p, 0, (size_t)M * H * sizeof(float), st));
        ex->decode_layer(0, M, ids_h.data(), w_h.data(), x_d.as<bf16>(), out_ref_d.as<float>(), st);
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(ref.data(), out_ref_d.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dir.data(), out_dir_d.p, dir.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), dir.data(), ref.size() * sizeof(float)) != 0) {
          fprintf(stderr, "test_hy4_mxfp4_direct_graph replay=%d M=%d E=%d mismatch\n", rep, M, E);
          CUDA_CHECK(cudaGraphExecDestroy(exec));
          return false;
        }
      }
      CUDA_CHECK(cudaGraphExecDestroy(exec));
    }
    return true;
  };
  if (!run_cfg(1536, 1536, 20, 16) || !run_cfg(256, 256, 512, 16)) return false;
  printf("test_hy4_mxfp4_direct_graph: bitwise direct GPU grouping + CUDA graph replay (E=20/512, M=1..8) PASS\n");
  return true;
}

bool test_hy4_int4_kernels(cudaStream_t st) {
  std::mt19937 rng(4104);
  std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
  std::uniform_int_distribution<int> ndist(0, 15);
  std::uniform_real_distribution<float> wdist(0.05f, 0.5f);

  // 1. Test INT4 LatentMoE direct decode & single_small & dequant_batch vs exact FP32 reference
  constexpr int H = 1536, I = 1536, E = 24, K = 4;
  constexpr float kLimit = 10.0f;
  const Hy4ExpertLayout L = Hy4ExpertLayout::make_int4(H, I);
  std::vector<uint8_t> recs((size_t)E * L.total, 0);

  auto fill_int4_mat = [&](uint8_t* w_dst, bf16* s_dst, int N, int Kin) {
    const int k_words = Kin / 8;
    const int k_grp = Kin / 128;
    auto* w32 = reinterpret_cast<uint32_t*>(w_dst);
    for (int n = 0; n < N; ++n) {
      for (int kw = 0; kw < k_words; ++kw) {
        uint32_t word = 0;
        for (int j = 0; j < 8; ++j) word |= (static_cast<uint32_t>(ndist(rng)) << (j * 4));
        w32[(size_t)n * k_words + kw] = word;
      }
      for (int g = 0; g < k_grp; ++g) s_dst[(size_t)n * k_grp + g] = f2bf(sdist(rng));
    }
  };
  for (int e = 0; e < E; ++e) {
    uint8_t* rec = recs.data() + (size_t)e * L.total;
    fill_int4_mat(rec + L.off_gw, reinterpret_cast<bf16*>(rec + L.off_gs), I, H);
    fill_int4_mat(rec + L.off_uw, reinterpret_cast<bf16*>(rec + L.off_us), I, H);
    fill_int4_mat(rec + L.off_dw, reinterpret_cast<bf16*>(rec + L.off_ds), H, I);
  }
  DevBuf slots_d(recs.size());
  CUDA_CHECK(cudaMemcpy(slots_d.p, recs.data(), recs.size(), cudaMemcpyHostToDevice));

  auto ref_matvec_int4 = [&](const uint8_t* rec, size_t off_w, size_t off_s, int N, int Kin, const bf16* x_row, float* out) {
    const auto* w32 = reinterpret_cast<const uint32_t*>(rec + off_w);
    const auto* sc = reinterpret_cast<const bf16*>(rec + off_s);
    const int k_words = Kin / 8;
    const int k_grp = Kin / 128;
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < Kin; ++k) {
        const uint32_t word = w32[(size_t)n * k_words + (k >> 3)];
        const int nib = (word >> ((k & 7) * 4)) & 0xF;
        const float w = (static_cast<float>(nib) - 8.0f) * bf2f(sc[(size_t)n * k_grp + (k >> 7)]);
        acc += static_cast<double>(bf2f(x_row[k])) * static_cast<double>(w);
      }
      out[n] = static_cast<float>(acc);
    }
  };

  for (int M : {1, 2, 4, 6, 8, 16, 24}) {
    std::vector<bf16> x_h((size_t)M * H);
    for (auto& v : x_h) v = f2bf(xdist(rng));
    std::vector<int32_t> ids_h((size_t)M * K);
    std::vector<float> rw_h((size_t)M * K);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        // Exercise cnt==1, cnt==2, and cnt>2 expert sharing patterns across M.
        ids_h[(size_t)m * K + k] = (k == 0 && M >= 2 && m < 2) ? 0 : ((m * 3 + k * 5) % E);
        rw_h[(size_t)m * K + k] = wdist(rng);
      }
    }
    std::vector<float> ref_out((size_t)M * H, 0.f);
    std::vector<float> gv(I), uv(I), dv(H);
    std::vector<bf16> mid(I);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        const uint8_t* rec = recs.data() + (size_t)ids_h[(size_t)m * K + k] * L.total;
        const float rw = rw_h[(size_t)m * K + k];
        ref_matvec_int4(rec, L.off_gw, L.off_gs, I, H, x_h.data() + (size_t)m * H, gv.data());
        ref_matvec_int4(rec, L.off_uw, L.off_us, I, H, x_h.data() + (size_t)m * H, uv.data());
        for (int i = 0; i < I; ++i) {
          float g = std::min(gv[i], kLimit);
          float u = std::clamp(uv[i], -kLimit, kLimit);
          float s = g / (1.0f + std::exp(-g));
          mid[i] = f2bf(s * u);
        }
        ref_matvec_int4(rec, L.off_dw, L.off_ds, H, I, mid.data(), dv.data());
        for (int h = 0; h < H; ++h) ref_out[(size_t)m * H + h] += rw * dv[h];
      }
    }

    DevBuf x_d(x_h.size() * 2), ids_d(ids_h.size() * 4), rw_d(rw_h.size() * 4);
    DevBuf grp_d((size_t)E * sizeof(Hy4Int4Group)), pr_d((size_t)M * K * 4), pw_d((size_t)M * K * 4), cnt_d(8);
    DevBuf mid_d((size_t)M * K * I * 2), out_d((size_t)M * H * 4), out_z_d((size_t)M * H * 4);
    std::vector<float> dirty((size_t)M * H, -999.5f);
    CUDA_CHECK(cudaMemcpy(x_d.p, x_h.data(), x_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ids_d.p, ids_h.data(), ids_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rw_d.p, rw_h.data(), rw_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(out_z_d.p, dirty.data(), out_z_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemsetAsync(out_d.p, 0, out_d.n, st));
    hy4_int4_direct_group(ids_d.as<int32_t>(), rw_d.as<float>(), slots_d.as<uint8_t>(), L, M, K, E,
                          grp_d.as<Hy4Int4Group>(), pr_d.as<int32_t>(), pw_d.as<float>(), cnt_d.as<int32_t>(), st);
    hy4_moe_int4_decode_direct(grp_d.as<Hy4Int4Group>(), cnt_d.as<int32_t>(), std::min(E, M * K), M, L,
                               pr_d.as<int32_t>(), pw_d.as<float>(), x_d.as<bf16>(), kLimit,
                               mid_d.as<bf16>(), out_d.as<float>(), st);
    // Fused zeroing via hy4_int4_direct_group_zero (no cudaMemsetAsync!) must be bit-identical.
    hy4_int4_direct_group_zero(ids_d.as<int32_t>(), rw_d.as<float>(), slots_d.as<uint8_t>(), L, M, K, E,
                               grp_d.as<Hy4Int4Group>(), pr_d.as<int32_t>(), pw_d.as<float>(), cnt_d.as<int32_t>(),
                               out_z_d.as<float>(), M * H, st);
    hy4_moe_int4_decode_direct(grp_d.as<Hy4Int4Group>(), cnt_d.as<int32_t>(), std::min(E, M * K), M, L,
                               pr_d.as<int32_t>(), pw_d.as<float>(), x_d.as<bf16>(), kLimit,
                               mid_d.as<bf16>(), out_z_d.as<float>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> got((size_t)M * H), got_z((size_t)M * H);
    CUDA_CHECK(cudaMemcpy(got.data(), out_d.p, out_d.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_z.data(), out_z_d.p, out_z_d.n, cudaMemcpyDeviceToHost));
    const bool zero_eq = (std::memcmp(got.data(), got_z.data(), out_d.n) == 0);
    const float mad = max_abs_diff(got, ref_out);
    printf("test_hy4_int4_moe_direct M=%d: max_abs=%.6f fused_zero_bitwise=%d\n", M, mad, (int)zero_eq);
    if (!zero_eq || mad > 0.05f) return false;
  }

  // 1b. Test hy4_moe_int4_single_small across M={1, 2, 4, 8} (including new <2> specialization)
  for (int R : {1, 2, 4, 8}) {
    constexpr int T = 10;
    std::vector<bf16> x_h((size_t)T * H);
    for (auto& v : x_h) v = f2bf(xdist(rng));
    std::vector<int32_t> rows_h(R);
    std::vector<float> rw_h(R), ref_out((size_t)T * H, 0.125f);
    for (int r = 0; r < R; ++r) {
      rows_h[r] = (r * 3 + 1) % T;
      rw_h[r] = wdist(rng);
    }
    std::vector<float> gv(I), uv(I), dv(H);
    std::vector<bf16> mid(I);
    const uint8_t* rec0 = recs.data();
    for (int r = 0; r < R; ++r) {
      const int row = rows_h[r];
      ref_matvec_int4(rec0, L.off_gw, L.off_gs, I, H, x_h.data() + (size_t)row * H, gv.data());
      ref_matvec_int4(rec0, L.off_uw, L.off_us, I, H, x_h.data() + (size_t)row * H, uv.data());
      for (int i = 0; i < I; ++i) {
        const float g = std::min(gv[i], kLimit);
        const float u = std::clamp(uv[i], -kLimit, kLimit);
        mid[i] = f2bf((g / (1.0f + std::exp(-g))) * u);
      }
      ref_matvec_int4(rec0, L.off_dw, L.off_ds, H, I, mid.data(), dv.data());
      for (int h = 0; h < H; ++h) ref_out[(size_t)row * H + h] += rw_h[r] * dv[h];
    }
    DevBuf x_d(x_h.size() * 2), rows_d(R * 4), rw_d(R * 4), mid_d((size_t)R * I * 2), out_d(ref_out.size() * 4);
    CUDA_CHECK(cudaMemcpy(x_d.p, x_h.data(), x_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rows_d.p, rows_h.data(), rows_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rw_d.p, rw_h.data(), rw_d.n, cudaMemcpyHostToDevice));
    std::vector<float> init_out((size_t)T * H, 0.125f);
    CUDA_CHECK(cudaMemcpy(out_d.p, init_out.data(), out_d.n, cudaMemcpyHostToDevice));
    hy4_moe_int4_single_small(slots_d.as<uint8_t>(), L, rows_d.as<int32_t>(), rw_d.as<float>(), R,
                              x_d.as<bf16>(), kLimit, mid_d.as<bf16>(), out_d.as<float>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> got(ref_out.size());
    CUDA_CHECK(cudaMemcpy(got.data(), out_d.p, out_d.n, cudaMemcpyDeviceToHost));
    const float mad = max_abs_diff(got, ref_out);
    printf("test_hy4_int4_single_small R=%d: max_abs=%.6f\n", R, mad);
    if (mad > 0.05f) return false;
  }

  // 2. Test hy4_int4_out_proj_add (DFly2.1 K=128) & hy4_int4_gu_silu_gemv & hy4_int4_gemv_scaled
  {
    constexpr int M = 2, V = 1024, R = 128;
    std::vector<uint8_t> w_h((size_t)V * (R / 2));
    std::vector<bf16> s_h((size_t)V * (R / 128));
    fill_int4_mat(w_h.data(), s_h.data(), V, R);
    std::vector<bf16> x_h((size_t)M * R);
    for (auto& v : x_h) v = f2bf(xdist(rng));
    std::vector<float> base_l((size_t)M * V);
    for (auto& v : base_l) v = xdist(rng);

    std::vector<float> ref = base_l;
    for (int m = 0; m < M; ++m) {
      std::vector<float> add(V);
      std::vector<uint8_t> fake_rec(w_h.size() + s_h.size() * 2);
      std::memcpy(fake_rec.data(), w_h.data(), w_h.size());
      std::memcpy(fake_rec.data() + w_h.size(), s_h.data(), s_h.size() * 2);
      ref_matvec_int4(fake_rec.data(), 0, w_h.size(), V, R, x_h.data() + (size_t)m * R, add.data());
      for (int v = 0; v < V; ++v) ref[(size_t)m * V + v] += add[v];
    }

    Hy4Int4Linear lin;
    lin.N = V; lin.K = R;
    lin.q_buf.alloc(w_h.size());
    lin.s_buf.alloc(s_h.size() * 2);
    CUDA_CHECK(cudaMemcpy(lin.q_buf.p, w_h.data(), w_h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lin.s_buf.p, s_h.data(), s_h.size() * 2, cudaMemcpyHostToDevice));
    DevBuf x_d(x_h.size() * 2), lg_d(base_l.size() * 4);
    CUDA_CHECK(cudaMemcpy(x_d.p, x_h.data(), x_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lg_d.p, base_l.data(), lg_d.n, cudaMemcpyHostToDevice));
    hy4_int4_out_proj_add(x_d.as<bf16>(), lin, M, lg_d.as<float>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> got((size_t)M * V);
    CUDA_CHECK(cudaMemcpy(got.data(), lg_d.p, lg_d.n, cudaMemcpyDeviceToHost));
    const float mad = max_abs_diff(got, ref);
    printf("test_hy4_int4_out_proj_add: max_abs=%.6f\n", mad);
    if (mad > 1e-4f) return false;
  }

  // 3. Test GPU UVA Engram gather+norm vs CPU compute_engram_row_indices + hy4_engram_per_head_norm (bitwise!)
  {
    constexpr int M = 8, V = 256, HD = 96, HDS = 16;
    Hy4EngramLayerWeights ew;
    ew.hash.layer_id = 1;
    ew.hash.pad_id = 2;
    ew.hash.image_token_id = 3;
    ew.hash.video_token_id = 4;
    ew.hash.head_dim = HD;
    ew.hash.multipliers = {1009, 2017, 3037};
    ew.hash.token_map.resize(V);
    for (int i = 0; i < V; ++i) ew.hash.token_map[i] = i * 3 + 1;
    const int64_t primes[16] = {37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103};
    int64_t total_rows = 0;
    for (int h = 0; h < HDS; ++h) {
      ew.hash.primes[h] = primes[h];
      ew.hash.offsets[h] = total_rows;
      total_rows += primes[h];
    }
    ew.total_rows = total_rows;
    const size_t tbytes = (size_t)total_rows * HD * sizeof(bf16);
    CUDA_CHECK(cudaHostAlloc(&ew.host_table, tbytes, cudaHostAllocMapped));
    void* dev_ptr = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, ew.host_table, 0));
    ew.host_table_dev = static_cast<const bf16*>(dev_ptr);
    ew.host_pinned = false;  // allocated via cudaHostAlloc, manually freed below
    for (size_t i = 0; i < (size_t)total_rows * HD; ++i) ew.host_table[i] = f2bf(xdist(rng));

    std::vector<bf16> phn(HDS * HD);
    for (auto& v : phn) v = f2bf(1.0f + 0.1f * xdist(rng));
    ew.per_head_norms.alloc(phn.size() * 2);
    CUDA_CHECK(cudaMemcpy(ew.per_head_norms.p, phn.data(), ew.per_head_norms.n, cudaMemcpyHostToDevice));
    ew.token_map_d.alloc(V * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(ew.token_map_d.p, ew.hash.token_map.data(), ew.token_map_d.n, cudaMemcpyHostToDevice));
    ew.primes_d.alloc(16 * sizeof(int64_t));
    CUDA_CHECK(cudaMemcpy(ew.primes_d.p, ew.hash.primes.data(), ew.primes_d.n, cudaMemcpyHostToDevice));
    ew.offsets_d.alloc(16 * sizeof(int64_t));
    CUDA_CHECK(cudaMemcpy(ew.offsets_d.p, ew.hash.offsets.data(), ew.offsets_d.n, cudaMemcpyHostToDevice));
    ew.mults_d.alloc(3 * sizeof(int64_t));
    CUDA_CHECK(cudaMemcpy(ew.mults_d.p, ew.hash.multipliers.data(), ew.mults_d.n, cudaMemcpyHostToDevice));

    std::vector<int32_t> t0 = {5, 7, 13, 2, 100, 14, 255, 19};
    std::vector<int32_t> t1 = {2, 5, 11, 2, 99, 13, 254, 7};
    std::vector<int32_t> t2 = {2, 2, 9, 2, 98, 12, 253, 2};
    std::vector<bf16> ref_g((size_t)M * HDS * HD, f2bf(0.f));
    std::vector<uint8_t> ref_m(M, 0);
    for (int m = 0; m < M; ++m) {
      int64_t idx[16];
      const bool ok = compute_engram_row_indices(ew.hash, t0[m], t1[m], t2[m], idx);
      ref_m[m] = ok ? 1 : 0;
      if (ok) {
        for (int h = 0; h < HDS; ++h)
          std::memcpy(ref_g.data() + ((size_t)m * HDS + h) * HD, ew.host_table + (size_t)idx[h] * HD, HD * 2);
      }
    }

    DevBuf g_d(ref_g.size() * 2), n_ref_d(ref_g.size() * 2), n_uva_d(ref_g.size() * 2), m_uva_d(M);
    DevBuf t0_d(M * 4), t1_d(M * 4), t2_d(M * 4);
    CUDA_CHECK(cudaMemcpy(g_d.p, ref_g.data(), g_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(t0_d.p, t0.data(), t0_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(t1_d.p, t1.data(), t1_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(t2_d.p, t2.data(), t2_d.n, cudaMemcpyHostToDevice));

    hy4_engram_per_head_norm(g_d.as<bf16>(), ew.per_head_norms.as<bf16>(), n_ref_d.as<bf16>(), M, st);
    hy4_engram_uva_gather_norm(ew, t0_d.as<int32_t>(), t1_d.as<int32_t>(), t2_d.as<int32_t>(),
                               M, V, n_uva_d.as<bf16>(), m_uva_d.as<uint8_t>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<bf16> got_ref(ref_g.size()), got_uva(ref_g.size());
    std::vector<uint8_t> got_m(M);
    CUDA_CHECK(cudaMemcpy(got_ref.data(), n_ref_d.p, n_ref_d.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_uva.data(), n_uva_d.p, n_uva_d.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_m.data(), m_uva_d.p, m_uva_d.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFreeHost(ew.host_table));
    ew.host_table = nullptr;
    ew.host_table_dev = nullptr;

    const bool mask_eq = (got_m == ref_m);
    const bool norm_eq = (std::memcmp(got_ref.data(), got_uva.data(), got_ref.size() * 2) == 0);
    printf("test_hy4_engram_uva: mask_eq=%d norm_bitwise_eq=%d\n", (int)mask_eq, (int)norm_eq);
    if (!mask_eq || !norm_eq) return false;
  }

  // 4. R1 Tensor-Core FP8 GEMM (`M=16`, `M=96`, BF16 & F32 outputs vs dequant + cuBLAS)
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
  {
    Blas blas(st);
    const int N = 256, K = 256;
    Hy4Linear W;
    W.is_fp8 = true; W.N = N; W.K = K;
    std::vector<uint8_t> hw((size_t)N * K);
    std::vector<float> hs((size_t)(N / 128) * (K / 128));
    for (auto& b : hw) {
      int code = static_cast<int>(rng() % 254);
      if ((code & 0x7F) == 0x7F) code = 0;
      b = static_cast<uint8_t>(code);
    }
    for (auto& s : hs) s = 0.01f + 0.02f * std::fabs(ud(rng));
    W.w_buf.alloc(hw.size()); W.s_buf.alloc(hs.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(W.w_buf.p, hw.data(), W.w_buf.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.s_buf.p, hs.data(), W.s_buf.n, cudaMemcpyHostToDevice));
    DevBuf dq((size_t)N * K * sizeof(bf16));
    hy4_fp8_dequant(W.fp8_mat(), dq.as<bf16>(), st);
    for (int M : {16, 96, 256}) {
      std::vector<bf16> hx((size_t)M * K);
      for (auto& v : hx) v = f2bf(ud(rng));
      DevBuf x_d(hx.size() * 2), y_tc((size_t)M * N * 2), y_ref((size_t)M * N * 2);
      DevBuf yf_tc((size_t)M * N * 4), yf_ref((size_t)M * N * 4);
      CUDA_CHECK(cudaMemcpy(x_d.p, hx.data(), x_d.n, cudaMemcpyHostToDevice));
      DevBuf tmp(16);
      hy4_linear(W, x_d.as<bf16>(), M, y_tc.as<bf16>(), blas, tmp, st);
      blas.gemm_bf16(x_d.as<bf16>(), dq.as<bf16>(), y_ref.as<bf16>(), M, N, K);
      hy4_linear_f32out(W, x_d.as<bf16>(), M, yf_tc.as<float>(), blas, tmp, st);
      blas.gemm_bf16_f32out(x_d.as<bf16>(), dq.as<bf16>(), yf_ref.as<float>(), M, N, K);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<bf16> gb((size_t)M * N), rb((size_t)M * N);
      std::vector<float> gf((size_t)M * N), rf((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(gb.data(), y_tc.p, y_tc.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rb.data(), y_ref.p, y_ref.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(gf.data(), yf_tc.p, yf_tc.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rf.data(), yf_ref.p, yf_ref.n, cudaMemcpyDeviceToHost));
      float mb = 0.f, mf = 0.f;
      double dot_f = 0.0, na_f = 0.0, nb_f = 0.0;
      for (size_t i = 0; i < gb.size(); ++i) {
        mb = std::max(mb, std::fabs(bf2f(gb[i]) - bf2f(rb[i])));
        mf = std::max(mf, std::fabs(gf[i] - rf[i]));
        dot_f += (double)gf[i] * rf[i];
        na_f += (double)gf[i] * gf[i];
        nb_f += (double)rf[i] * rf[i];
      }
      const double cos_f = dot_f / (std::sqrt(na_f * nb_f) + 1e-30);
      printf("test_hy4_fp8_tc_gemm M=%d: bf16_max_abs=%.6f f32_max_abs=%.6f cos=%.7f\n", M, mb, mf, cos_f);
      if (M <= 128) {
        if (mb > 0.05f || mf > 0.01f) return false;
      } else {
        if (cos_f < 0.999) return false;
      }
    }
  }

  // 5. R1 Fused MLA q_abs_gemv & o_v_gated_gemv parity (M=1, M=8)
  {
    Blas blas(st);
    const int nh = 4;
    for (int M : {1, 8}) {
      DevBuf qb, wuk, wuv, olat, gate;
      random_bf16(qb, (size_t)M * nh * 256, rng);
      random_bf16(wuk, (size_t)nh * 192 * 512, rng);
      random_bf16(wuv, (size_t)nh * 256 * 512, rng);
      random_bf16(olat, (size_t)M * nh * 512, rng);
      random_bf16(gate, (size_t)M * nh * 256, rng);

      DevBuf qpe_f((size_t)M * nh * 64 * 2), qabs_f((size_t)M * nh * 512 * 2);
      DevBuf qnope((size_t)nh * M * 192 * 2), qpe_r((size_t)M * nh * 64 * 2), qabs_hm((size_t)nh * M * 512 * 2), qabs_r((size_t)M * nh * 512 * 2);
      hy4_q_abs_gemv(qb.as<bf16>(), wuk.as<bf16>(), M, nh, qpe_f.as<bf16>(), qabs_f.as<bf16>(), st);
      hy4_split_q_b(qb.as<bf16>(), M, nh, qnope.as<bf16>(), qpe_r.as<bf16>(), st);
      blas.gemm_bf16_nn_batched(qnope.as<bf16>(), (long)M * 192, wuk.as<bf16>(), (long)192 * 512,
                                qabs_hm.as<bf16>(), (long)M * 512, M, 512, 192, nh);
      hy4_transpose_hm_to_mh(qabs_hm.as<bf16>(), qabs_r.as<bf16>(), nh, M, 512, st);

      DevBuf aout_f((size_t)M * nh * 256 * 2), olat_hm((size_t)nh * M * 512 * 2), aout_hm((size_t)nh * M * 256 * 2), aout_r((size_t)M * nh * 256 * 2);
      hy4_o_v_gated_gemv(olat.as<bf16>(), wuv.as<bf16>(), gate.as<bf16>(), M, nh, aout_f.as<bf16>(), st);
      hy4_transpose_mh_to_hm(olat.as<bf16>(), olat_hm.as<bf16>(), M, nh, 512, st);
      blas.gemm_bf16_batched(olat_hm.as<bf16>(), (long)M * 512, wuv.as<bf16>(), (long)256 * 512,
                             aout_hm.as<bf16>(), (long)M * 256, M, 256, 512, nh);
      hy4_transpose_hm_to_mh(aout_hm.as<bf16>(), aout_r.as<bf16>(), nh, M, 256, st);
      hy4_sigmoid_gate_mul(aout_r.as<bf16>(), gate.as<bf16>(), M, nh * 256, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      auto qpe_eq = kv_same(qpe_f.p, qpe_r.p, qpe_f.n);
      auto check_bf = [&](const DevBuf& a, const DevBuf& b) {
        std::vector<bf16> va(a.n / 2), vb(b.n / 2);
        CUDA_CHECK(cudaMemcpy(va.data(), a.p, a.n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vb.data(), b.p, b.n, cudaMemcpyDeviceToHost));
        float mx = 0.f;
        for (size_t i = 0; i < va.size(); ++i) mx = std::max(mx, std::fabs(bf2f(va[i]) - bf2f(vb[i])));
        return mx;
      };
      const float mq = check_bf(qabs_f, qabs_r);
      const float mo = check_bf(aout_f, aout_r);
      printf("test_hy4_mla_fused_gemv M=%d: qpe_eq=%d qabs_max=%.6f ov_max=%.6f\n", M, (int)qpe_eq, mq, mo);
      if (!qpe_eq || mq > 0.25f || mo > 0.25f) return false;
    }
  }

  // 6. R1 Fused iHC pre+RMSNorm & RMSNorm+iHC post-add (M=1, 8, 32)
  {
    Blas blas(st);
    const int H = 3072;
    Hy4HcWeights hc;
    std::vector<float> hfn(8 * 4 * H), hbase(8), hsc(2);
    for (auto& v : hfn) v = 0.05f * ud(rng);
    for (auto& v : hbase) v = 0.1f * ud(rng);
    hsc[0] = 0.5f; hsc[1] = 0.5f;
    hc.fn.alloc(hfn.size() * 4); hc.base.alloc(hbase.size() * 4); hc.scale.alloc(hsc.size() * 4);
    CUDA_CHECK(cudaMemcpy(hc.fn.p, hfn.data(), hc.fn.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(hc.base.p, hbase.data(), hc.base.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(hc.scale.p, hsc.data(), hc.scale.n, cudaMemcpyHostToDevice));
    DevBuf nw;
    random_bf16(nw, H, rng);

    for (int M : {1, 8, 32}) {
      DevBuf streams, sub, flat((size_t)M * 4 * H * 4), mixes((size_t)M * 8 * 4);
      random_bf16(streams, (size_t)M * 4 * H, rng);
      random_bf16(sub, (size_t)M * H, rng);
      DevBuf post_f((size_t)M * 4 * 4), post_r((size_t)M * 4 * 4);
      DevBuf out_f((size_t)M * H * 2), out_r((size_t)M * H * 2), tmp((size_t)M * H * 2);

      hy4_ihc_pre_rmsnorm(streams.as<bf16>(), hc, nw.as<bf16>(), M, H, 1e-5f, 1e-4f, 2.0f,
                          flat.as<float>(), mixes.as<float>(), post_f.as<float>(), out_f.as<bf16>(), blas, st);
      hy4_ihc_pre(streams.as<bf16>(), hc, M, H, 1e-5f, 1e-4f, 2.0f,
                  flat.as<float>(), mixes.as<float>(), post_r.as<float>(), tmp.as<bf16>(), blas, st);
      hy4_rmsnorm(tmp.as<bf16>(), nw.as<bf16>(), out_r.as<bf16>(), M, H, 1e-5f, st);

      DevBuf st_f(streams.n), st_r(streams.n), sub_r(sub.n);
      CUDA_CHECK(cudaMemcpyAsync(st_f.p, streams.p, streams.n, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(st_r.p, streams.p, streams.n, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(sub_r.p, sub.p, sub.n, cudaMemcpyDeviceToDevice, st));
      hy4_rmsnorm_ihc_post_add(st_f.as<bf16>(), post_r.as<float>(), sub.as<bf16>(), nw.as<bf16>(), M, H, 1e-5f, st);
      hy4_rmsnorm(sub_r.as<bf16>(), nw.as<bf16>(), sub_r.as<bf16>(), M, H, 1e-5f, st);
      hy4_ihc_post_add(st_r.as<bf16>(), post_r.as<float>(), sub_r.as<bf16>(), M, H, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<bf16> of(M * H), or_(M * H), sf(M * 4 * H), sr(M * 4 * H);
      CUDA_CHECK(cudaMemcpy(of.data(), out_f.p, out_f.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(or_.data(), out_r.p, out_r.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sf.data(), st_f.p, st_f.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sr.data(), st_r.p, st_r.n, cudaMemcpyDeviceToHost));
      float mpre = 0.f, mpost = 0.f;
      for (size_t i = 0; i < of.size(); ++i) mpre = std::max(mpre, std::fabs(bf2f(of[i]) - bf2f(or_[i])));
      for (size_t i = 0; i < sf.size(); ++i) mpost = std::max(mpost, std::fabs(bf2f(sf[i]) - bf2f(sr[i])));
      printf("test_hy4_ihc_fused_rmsnorm M=%d: pre_max=%.6f post_max=%.6f\n", M, mpre, mpost);
      if (mpre > 0.02f || mpost > 0.02f) return false;
    }
  }

  // 7. R1 SM120 Tensor-Core Direct INT4 MoE Prefill vs Direct Decode Oracle (T=80, E=4, K=2)
  {
    const int H = 256, I = 256, E = 4, K = 2, T = 80;
    const auto L = Hy4ExpertLayout::make_int4(H, I);
    std::vector<uint8_t> slots((size_t)E * L.total, 0);
    for (int e = 0; e < E; ++e) {
      uint8_t* rec = slots.data() + (size_t)e * L.total;
      auto fill_q = [&](size_t off, size_t n) {
        for (size_t i = 0; i < n; ++i) rec[off + i] = static_cast<uint8_t>(rng() & 0xFF);
      };
      auto fill_s = [&](size_t off, size_t n) {
        bf16* p = reinterpret_cast<bf16*>(rec + off);
        for (size_t i = 0; i < n; ++i) p[i] = f2bf(0.02f + 0.03f * std::fabs(ud(rng)));
      };
      fill_q(L.off_gw, L.w_gu_bytes); fill_q(L.off_uw, L.w_gu_bytes); fill_q(L.off_dw, L.w_dn_bytes);
      fill_s(L.off_gs, (size_t)I * L.sb_h); fill_s(L.off_us, (size_t)I * L.sb_h); fill_s(L.off_ds, (size_t)H * L.sb_i);
    }
    DevBuf slots_d(slots.size());
    CUDA_CHECK(cudaMemcpy(slots_d.p, slots.data(), slots.size(), cudaMemcpyHostToDevice));
    DevBuf x_d;
    random_bf16(x_d, (size_t)T * H, rng);
    std::vector<std::vector<std::pair<int32_t, float>>> per(E);
    std::vector<int32_t> ids(T * K);
    std::vector<float> wts(T * K);
    for (int t = 0; t < T; ++t) {
      const int e0 = t % E, e1 = (t + 1) % E;
      ids[t * K + 0] = e0; ids[t * K + 1] = e1;
      wts[t * K + 0] = 0.6f; wts[t * K + 1] = 0.4f;
      per[e0].push_back({t, 0.6f}); per[e1].push_back({t, 0.4f});
    }
    std::vector<Hy4Int4Tile> tiles;
    std::vector<int32_t> prows;
    std::vector<float> pwts;
    for (int e = 0; e < E; ++e) {
      const uint8_t* rec = slots_d.as<uint8_t>() + (size_t)e * L.total;
      for (size_t first = 0; first < per[e].size(); first += 64) {
        const int cnt = static_cast<int>(std::min<size_t>(64, per[e].size() - first));
        tiles.push_back({rec, (int)prows.size(), cnt});
        for (int r = 0; r < cnt; ++r) {
          prows.push_back(per[e][first + r].first);
          pwts.push_back(per[e][first + r].second);
        }
      }
    }
    DevBuf tiles_d(tiles.size() * sizeof(Hy4Int4Tile)), pr_d(prows.size() * 4), pw_d(pwts.size() * 4);
    DevBuf mid_d(prows.size() * I * 2), out_tc((size_t)T * H * 4), out_ref((size_t)T * H * 4);
    CUDA_CHECK(cudaMemcpy(tiles_d.p, tiles.data(), tiles_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pr_d.p, prows.data(), pr_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pw_d.p, pwts.data(), pw_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemsetAsync(out_tc.p, 0, out_tc.n, st));
    CUDA_CHECK(cudaMemsetAsync(out_ref.p, 0, out_ref.n, st));
    hy4_moe_int4_tc_prefill(tiles_d.as<Hy4Int4Tile>(), (int)tiles.size(), L, pr_d.as<int32_t>(), pw_d.as<float>(),
                            x_d.as<bf16>(), 10.f, mid_d.as<bf16>(), out_tc.as<float>(), st);
    // Compare against batched dequant + cuBLAS reference
    Blas blas(st);
    DevBuf gw_d((size_t)E * I * H * 2), uw_d((size_t)E * I * H * 2), dw_d((size_t)E * H * I * 2);
    std::vector<const uint8_t*> rec_ptrs(E);
    for (int e = 0; e < E; ++e) rec_ptrs[e] = slots_d.as<uint8_t>() + (size_t)e * L.total;
    DevBuf rp_d(E * sizeof(const uint8_t*));
    CUDA_CHECK(cudaMemcpy(rp_d.p, rec_ptrs.data(), rp_d.n, cudaMemcpyHostToDevice));
    hy4_moe_int4_dequant_batch(rp_d.as<const uint8_t*>(), E, L, gw_d.as<bf16>(), uw_d.as<bf16>(), dw_d.as<bf16>(), st);
    int off = 0;
    DevBuf px_d((size_t)T * H * 2), pg_d((size_t)T * I * 2), pu_d((size_t)T * I * 2), py_d((size_t)T * H * 2);
    for (int e = 0; e < E; ++e) {
      const int n = (int)per[e].size();
      hy4_moe_gather_rows(x_d.as<bf16>(), pr_d.as<int32_t>() + off, n, H, px_d.as<bf16>(), st);
      blas.gemm_bf16(px_d.as<bf16>(), gw_d.as<bf16>() + (size_t)e * I * H, pg_d.as<bf16>(), n, I, H);
      blas.gemm_bf16(px_d.as<bf16>(), uw_d.as<bf16>() + (size_t)e * I * H, pu_d.as<bf16>(), n, I, H);
      hy4_moe_swiglu_clamped(pg_d.as<bf16>(), pu_d.as<bf16>(), pg_d.as<bf16>(), n, I, 10.f, st);
      blas.gemm_bf16(pg_d.as<bf16>(), dw_d.as<bf16>() + (size_t)e * H * I, py_d.as<bf16>(), n, H, I);
      hy4_moe_scatter_add(py_d.as<bf16>(), pr_d.as<int32_t>() + off, pw_d.as<float>() + off, n, H, out_ref.as<float>(), st);
      off += n;
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> got(T * H), ref(T * H);
    CUDA_CHECK(cudaMemcpy(got.data(), out_tc.p, out_tc.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref.data(), out_ref.p, out_ref.n, cudaMemcpyDeviceToHost));
    float mad = 0.f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      mad = std::max(mad, std::fabs(got[i] - ref[i]));
      dot += (double)got[i] * ref[i];
      na += (double)got[i] * got[i];
      nb += (double)ref[i] * ref[i];
    }
    const double cos_m = dot / (std::sqrt(na * nb) + 1e-30);
    const bool w4a16 = getenv("HIVE_HY4_SM120_MOE") && std::strcmp(getenv("HIVE_HY4_SM120_MOE"), "0") == 0;
    printf("test_hy4_moe_int4_tc_prefill T=%d: max_abs=%.6f cos=%.7f\n", T, mad, cos_m);
    if (w4a16 ? (mad > 0.01f) : (cos_m < 0.9985)) return false;
  }

  // 8. R1 Fused DFly2.1 out_proj_add_argmax (M=1, M=8)
  {
    const int N = 4096, K = 128;
    Hy4Int4Linear W;
    W.N = N; W.K = K;
    std::vector<uint32_t> hq((size_t)N * (K / 8));
    std::vector<bf16> hs((size_t)N);
    for (auto& q : hq) q = rng();
    for (auto& s : hs) s = f2bf(0.05f + 0.05f * std::fabs(ud(rng)));
    W.q_buf.alloc(hq.size() * 4); W.s_buf.alloc(hs.size() * 2);
    CUDA_CHECK(cudaMemcpy(W.q_buf.p, hq.data(), W.q_buf.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.s_buf.p, hs.data(), W.s_buf.n, cudaMemcpyHostToDevice));
    const int n_blks = (N + 255) / 256;
    DevBuf bv(8 * n_blks * 4), bi(8 * n_blks * 4), am(8 * 4);
    for (int M : {1, 8}) {
      DevBuf x_d;
      random_bf16(x_d, (size_t)M * K, rng);
      std::vector<float> base((size_t)M * N);
      for (auto& v : base) v = ud(rng);
      DevBuf lg_ref(base.size() * 4), lg_base(base.size() * 4);
      CUDA_CHECK(cudaMemcpy(lg_ref.p, base.data(), lg_ref.n, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(lg_base.p, base.data(), lg_base.n, cudaMemcpyHostToDevice));
      hy4_int4_out_proj_add(x_d.as<bf16>(), W, M, lg_ref.as<float>(), st);
      hy4_int4_out_proj_add_argmax(x_d.as<bf16>(), W, M, lg_base.as<float>(), am.as<int32_t>(),
                                   bv.as<float>(), bi.as<int32_t>(), st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> got_lg((size_t)M * N);
      std::vector<int32_t> got_am(M);
      CUDA_CHECK(cudaMemcpy(got_lg.data(), lg_ref.p, lg_ref.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(got_am.data(), am.p, M * 4, cudaMemcpyDeviceToHost));
      bool eq = true;
      for (int m = 0; m < M; ++m) {
        int best = 0;
        for (int n = 1; n < N; ++n) if (got_lg[m * N + n] > got_lg[m * N + best]) best = n;
        if (got_am[m] != best) eq = false;
      }
      printf("test_hy4_int4_out_proj_add_argmax M=%d: eq=%d\n", M, (int)eq);
      if (!eq) return false;
    }
  }

  printf("test_hy4_int4_kernels: ALL PASS\n");
  return true;
}

bool test_router_w32_and_gemv(cudaStream_t st) {
  std::mt19937 rng(202612);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  constexpr int E = 512, K = 16, H = 3072;
  constexpr float scaling = 3.998f;

  // 1. Exact parity of router_topk_w32_k (with ties, bias, and cache_prior) vs host FP32 reference.
  for (int M : {1, 8, 24}) {
    for (int use_prior : {0, 1}) {
      std::vector<float> logits((size_t)M * E), bias(E, 0.f);
      std::vector<uint8_t> rmask(E, 0);
      for (int e = 0; e < E; ++e) {
        bias[e] = 0.15f * dist(rng);
        rmask[e] = static_cast<uint8_t>((e % 3) != 0);
      }
      for (int m = 0; m < M; ++m) {
        for (int e = 0; e < E; ++e) logits[(size_t)m * E + e] = dist(rng);
        // Inject exact cross-lane ties so lowest expert index tie-break is exercised.
        const int a = 7, b = 32 + 7, c = 256 + 19;
        logits[(size_t)m * E + a] = 3.25f;
        logits[(size_t)m * E + b] = 3.25f + bias[a] - bias[b];
        logits[(size_t)m * E + c] = 3.25f + bias[a] - bias[c];
        // Undo float drift so v + bias is bit-exact across a, b when bias=0 on tied slots:
        bias[a] = bias[b] = bias[c] = 0.125f;
        logits[(size_t)m * E + a] = logits[(size_t)m * E + b] = logits[(size_t)m * E + c] = 3.25f;
      }
      const float cp = use_prior ? 0.08f : 0.f;

      std::vector<int32_t> ref_ids((size_t)M * K);
      std::vector<float> ref_w((size_t)M * K);
      for (int m = 0; m < M; ++m) {
        std::vector<float> sv(E), cv(E);
        float rmx = -INFINITY, rmn = INFINITY;
        for (int e = 0; e < E; ++e) {
          const float v = 1.0f / (1.0f + std::exp(-logits[(size_t)m * E + e]));
          const float c = v + bias[e];
          sv[e] = v;
          cv[e] = c;
          rmx = std::max(rmx, c);
          rmn = std::min(rmn, c);
        }
        const float bonus = use_prior ? (cp * std::max(0.0f, rmx - rmn)) : 0.0f;
        float sum = 0.0f;
        for (int j = 0; j < K; ++j) {
          if (use_prior && j == 2) {
            for (int e = 0; e < E; ++e) {
              if (rmask[e] != 0 && cv[e] > -INFINITY) cv[e] += bonus;
            }
          }
          float bv = -INFINITY;
          int bi = 0x7fffffff;
          for (int e = 0; e < E; ++e) {
            if (cv[e] > bv || (cv[e] == bv && e < bi)) {
              bv = cv[e];
              bi = e;
            }
          }
          ref_ids[(size_t)m * K + j] = bi;
          ref_w[(size_t)m * K + j] = sv[bi];
          sum += sv[bi];
          cv[bi] = -INFINITY;
        }
        const float inv = 1.0f / (sum + 1e-20f);
        for (int j = 0; j < K; ++j) ref_w[(size_t)m * K + j] = ref_w[(size_t)m * K + j] * inv * scaling;
      }

      DevBuf l_d(logits.size() * 4), b_d(bias.size() * 4), rm_d(E), id_d(ref_ids.size() * 4), w_d(ref_w.size() * 4);
      CUDA_CHECK(cudaMemcpy(l_d.p, logits.data(), l_d.n, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(b_d.p, bias.data(), b_d.n, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(rm_d.p, rmask.data(), rm_d.n, cudaMemcpyHostToDevice));
      hy4_router_topk(l_d.as<float>(), b_d.as<float>(), M, E, K, scaling,
                      id_d.as<int32_t>(), w_d.as<float>(), st, use_prior ? rm_d.as<uint8_t>() : nullptr, cp);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<int32_t> got_ids(ref_ids.size());
      std::vector<float> got_w(ref_w.size());
      CUDA_CHECK(cudaMemcpy(got_ids.data(), id_d.p, id_d.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(got_w.data(), w_d.p, w_d.n, cudaMemcpyDeviceToHost));
      if (got_ids != ref_ids || max_abs_diff(got_w, ref_w) > 1e-6f) {
        fprintf(stderr, "test_router_w32 FAIL M=%d prior=%d mad=%g\n", M, use_prior, max_abs_diff(got_w, ref_w));
        return false;
      }
    }
  }

  // 2. hy4_router_gemv (2 warps/CTA, single launch up to M <= 32) vs hy4_bf16_to_f32 + cuBLAS gemm_f32.
  Blas blas(st);
  std::vector<float> rw((size_t)E * H);
  for (auto& v : rw) v = 0.05f * dist(rng);
  DevBuf rw_d(rw.size() * 4);
  CUDA_CHECK(cudaMemcpy(rw_d.p, rw.data(), rw_d.n, cudaMemcpyHostToDevice));
  for (int M : {1, 2, 6, 8, 16, 24, 32}) {
    DevBuf x_bf16, x_f32((size_t)M * H * 4), out_gemv((size_t)M * E * 4), out_ref((size_t)M * E * 4);
    random_bf16(x_bf16, (size_t)M * H, rng);
    hy4_router_gemv(x_bf16.as<bf16>(), rw_d.as<float>(), out_gemv.as<float>(), M, E, H, st);
    hy4_bf16_to_f32(x_bf16.as<bf16>(), x_f32.as<float>(), M * H, st);
    blas.gemm_f32(x_f32.as<float>(), rw_d.as<float>(), out_ref.as<float>(), M, E, H);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> g((size_t)M * E), r((size_t)M * E);
    CUDA_CHECK(cudaMemcpy(g.data(), out_gemv.p, out_gemv.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.data(), out_ref.p, out_ref.n, cudaMemcpyDeviceToHost));
    const float mad = max_abs_diff(g, r);
    if (mad > 2e-4f) {
      fprintf(stderr, "test_router_gemv FAIL M=%d mad=%g\n", M, mad);
      return false;
    }
  }
  printf("test_router_w32_and_gemv: exact tie/prior topk + M=1..32 single-launch router GEMV PASS\n");
  return true;
}

bool test_fused_projections_and_engram(cudaStream_t st) {
  Blas blas(st);
  std::mt19937 rng(9917);
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

  auto make_fp8_lin = [&](int N, int K) {
    Hy4Linear W;
    W.is_fp8 = true;
    W.N = N;
    W.K = K;
    std::vector<uint8_t> hw((size_t)N * K);
    std::vector<float> hs((size_t)((N + 127) / 128) * ((K + 127) / 128));
    for (auto& b : hw) {
      int code = static_cast<int>(rng() % 254);
      if ((code & 0x7F) == 0x7F) code = 0;
      b = static_cast<uint8_t>(code);
    }
    for (auto& s : hs) s = 0.01f + 0.02f * std::fabs(ud(rng));
    W.w_buf.alloc(hw.size());
    W.s_buf.alloc(hs.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(W.w_buf.p, hw.data(), W.w_buf.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.s_buf.p, hs.data(), W.s_buf.n, cudaMemcpyHostToDevice));
    return W;
  };

  auto check_bf16_diff = [&](const DevBuf& a, const DevBuf& b, bool require_bitwise, float tol, const char* tag, int M) {
    std::vector<bf16> va(a.n / 2), vb(b.n / 2);
    CUDA_CHECK(cudaMemcpy(va.data(), a.p, a.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(vb.data(), b.p, b.n, cudaMemcpyDeviceToHost));
    if (require_bitwise && std::memcmp(va.data(), vb.data(), a.n) != 0) {
      fprintf(stderr, "%s M=%d bitwise mismatch\n", tag, M);
      return false;
    }
    float mx = 0.f;
    for (size_t i = 0; i < va.size(); ++i) {
      const float fa = bf2f(va[i]), fb = bf2f(vb[i]);
      const float d = std::fabs(fa - fb);
      const float lim = tol + 0.008f * std::fabs(fb);  // 1 BF16 ULP = 2^-7 = 0.0078125
      if (d > lim) mx = std::max(mx, d);
    }
    if (mx > 0.f) {
      fprintf(stderr, "%s M=%d max_abs_over_ulp=%g > %g\n", tag, M, mx, tol);
      return false;
    }
    return true;
  };

  DevBuf deq_tmp(32ull << 20);

  // 1. hy4_linear_triple: M=1,2,6,8 (hy4_fp8_triple_gemv_k -> bitwise!) and M=16,24 (hy4_fp8_tc_triple_gemm_m16_k).
  {
    const int K = 1024, N1 = 8192, N2 = 1536, N3 = 576;  // (128+24+9)*2 = 322 >= 188 CTAs at M=17..24
    Hy4Linear W1 = make_fp8_lin(N1, K), W2 = make_fp8_lin(N2, K), W3 = make_fp8_lin(N3, K);
    for (int M : {1, 2, 6, 8, 16, 24}) {
      DevBuf x;
      random_bf16(x, (size_t)M * K, rng);
      DevBuf y1((size_t)M * N1 * 2), y2((size_t)M * N2 * 2), y3((size_t)M * N3 * 2);
      DevBuf r1(y1.n), r2(y2.n), r3(y3.n);
      hy4_linear_triple(W1, W2, W3, x.as<bf16>(), M, y1.as<bf16>(), y2.as<bf16>(), y3.as<bf16>(), blas, deq_tmp, st);
      hy4_linear(W1, x.as<bf16>(), M, r1.as<bf16>(), blas, deq_tmp, st);
      hy4_linear(W2, x.as<bf16>(), M, r2.as<bf16>(), blas, deq_tmp, st);
      hy4_linear(W3, x.as<bf16>(), M, r3.as<bf16>(), blas, deq_tmp, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const bool bw = (M <= 8);
      if (!check_bf16_diff(y1, r1, bw, 0.03f, "hy4_linear_triple[y1]", M) ||
          !check_bf16_diff(y2, r2, bw, 0.03f, "hy4_linear_triple[y2]", M) ||
          !check_bf16_diff(y3, r3, bw, 0.03f, "hy4_linear_triple[y3]", M)) {
        return false;
      }
    }
  }

  // 2. hy4_fp8_routed_down_and_shared_gu: M=1,2,6,8 (bitwise!) and M=16,24 (hy4_fp8_tc_rd_sh_gu_m16_k).
  {
    const int K = 1024, N_rd = 1536, N_sh = 1536;  // (48+48)*1 = 96 CTAs at M=16, 192 CTAs at M=24
    Hy4Linear W_rd = make_fp8_lin(N_rd, K), W_sg = make_fp8_lin(N_sh, K), W_su = make_fp8_lin(N_sh, K);
    for (int M : {1, 2, 6, 8, 16, 24}) {
      DevBuf x;
      random_bf16(x, (size_t)M * K, rng);
      DevBuf y_rd((size_t)M * N_rd * 2), y_mid((size_t)M * N_sh * 2);
      DevBuf r_rd(y_rd.n), r_mid(y_mid.n), tg(y_mid.n), tu(y_mid.n);
      hy4_fp8_routed_down_and_shared_gu(W_rd, W_sg, W_su, x.as<bf16>(), M,
                                        y_rd.as<bf16>(), y_mid.as<bf16>(), tg.as<bf16>(), tu.as<bf16>(), blas, deq_tmp, st);
      hy4_linear(W_rd, x.as<bf16>(), M, r_rd.as<bf16>(), blas, deq_tmp, st);
      hy4_fp8_gu_silu_gemv(x.as<bf16>(), W_sg, W_su, r_mid.as<bf16>(), tg.as<bf16>(), tu.as<bf16>(), M, blas, deq_tmp, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const bool bw = (M <= 8);
      if (!check_bf16_diff(y_rd, r_rd, bw, 0.03f, "hy4_fp8_rd_sh_gu[rd]", M) ||
          !check_bf16_diff(y_mid, r_mid, bw, 0.05f, "hy4_fp8_rd_sh_gu[mid]", M)) {
        return false;
      }
    }
  }

  // 3. hy4_linear_f32in_acc (M=1,4,6,8,16,24) vs hy4_f32_to_bf16 + hy4_linear_acc (both FP8 and BF16 weights).
  {
    const int N = 1536, K = 1536;
    Hy4Linear W_fp8 = make_fp8_lin(N, K);
    Hy4Linear W_bf;
    W_bf.is_fp8 = false;
    W_bf.N = N;
    W_bf.K = K;
    random_bf16(W_bf.w_buf, (size_t)N * K, rng);
    for (int M : {1, 4, 6, 8, 16, 24}) {
      std::vector<float> xf_h((size_t)M * K);
      for (auto& v : xf_h) v = ud(rng);
      DevBuf xf_d(xf_h.size() * 4), xbf_d(xf_h.size() * 2), base_y;
      CUDA_CHECK(cudaMemcpy(xf_d.p, xf_h.data(), xf_d.n, cudaMemcpyHostToDevice));
      random_bf16(base_y, (size_t)M * N, rng);
      for (int is_fp8 : {1, 0}) {
        const Hy4Linear& W = is_fp8 ? W_fp8 : W_bf;
        DevBuf y_got(base_y.n), y_ref(base_y.n), tmp_bf(xbf_d.n);
        CUDA_CHECK(cudaMemcpyAsync(y_got.p, base_y.p, base_y.n, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(y_ref.p, base_y.p, base_y.n, cudaMemcpyDeviceToDevice, st));
        hy4_linear_f32in_acc(W, xf_d.as<float>(), M, y_got.as<bf16>(), tmp_bf.as<bf16>(), blas, deq_tmp, st);
        hy4_f32_to_bf16(xf_d.as<float>(), xbf_d.as<bf16>(), M * K, st);
        hy4_linear_acc(W, xbf_d.as<bf16>(), M, y_ref.as<bf16>(), blas, deq_tmp, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        const bool bw = (!is_fp8 && M <= 8) || (is_fp8 && M <= 4);
        if (!check_bf16_diff(y_got, y_ref, bw, 0.03f, is_fp8 ? "hy4_linear_f32in_acc[fp8]" : "hy4_linear_f32in_acc[bf16]", M)) {
          return false;
        }
      }
    }
  }

  // 4. hy4_engram_kv_proj (5-way BF16 GEMV fusion, M=1,4,8 -> bitwise!) + register-cached hy4_engram_gate_add (H=3072).
  {
    constexpr int H = 3072, E_dim = 1536;
    Hy4EngramLayerWeights ew;
    random_bf16(ew.value_proj_w, (size_t)H * E_dim, rng);
    random_bf16(ew.value_proj_b, H, rng);
    random_bf16(ew.key_proj_w, (size_t)4 * H * E_dim, rng);
    random_bf16(ew.key_proj_b, 4 * H, rng);
    random_bf16(ew.norm_key, 4 * H, rng);
    random_bf16(ew.norm_query, 4 * H, rng);
    random_bf16(ew.pre_gamma, H, rng);
    random_bf16(ew.hc_scales, 4 * H, rng);

    for (int M : {1, 4, 8}) {
      DevBuf normed, val_f((size_t)M * H * 2), keys_f((size_t)4 * M * H * 2);
      DevBuf val_r(val_f.n), keys_r(keys_f.n);
      random_bf16(normed, (size_t)M * E_dim, rng);
      hy4_engram_kv_proj(normed.as<bf16>(), ew, val_f.as<bf16>(), keys_f.as<bf16>(), M, H, E_dim, blas, st);
      hy4_bf16_gemv(normed.as<bf16>(), ew.value_proj_w.as<bf16>(), val_r.as<bf16>(), M, H, E_dim, blas, st, ew.value_proj_b.as<bf16>());
      for (int s = 0; s < 4; ++s) {
        hy4_bf16_gemv(normed.as<bf16>(), ew.key_proj_w.as<bf16>() + (size_t)s * H * E_dim,
                      keys_r.as<bf16>() + (size_t)s * M * H, M, H, E_dim, blas, st,
                      ew.key_proj_b.as<bf16>() + (size_t)s * H);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      if (!check_bf16_diff(val_f, val_r, true, 0.f, "hy4_engram_kv_proj[val]", M) ||
          !check_bf16_diff(keys_f, keys_r, true, 0.f, "hy4_engram_kv_proj[keys]", M)) {
        return false;
      }

      // Verify engram_gate_add masked row preservation & finite output against CPU FP32 reference.
      DevBuf streams;
      random_bf16(streams, (size_t)M * 4 * H, rng);
      std::vector<bf16> st_h((size_t)M * 4 * H), k_h((size_t)4 * M * H), v_h((size_t)M * H);
      std::vector<bf16> nk_h(4 * H), nq_h(4 * H), pg_h(H), sc_h(4 * H);
      CUDA_CHECK(cudaMemcpy(st_h.data(), streams.p, streams.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(k_h.data(), keys_f.p, keys_f.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(v_h.data(), val_f.p, val_f.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(nk_h.data(), ew.norm_key.p, ew.norm_key.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(nq_h.data(), ew.norm_query.p, ew.norm_query.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(pg_h.data(), ew.pre_gamma.p, ew.pre_gamma.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sc_h.data(), ew.hc_scales.p, ew.hc_scales.n, cudaMemcpyDeviceToHost));
      std::vector<uint8_t> mask_h(M);
      for (int m = 0; m < M; ++m) mask_h[m] = static_cast<uint8_t>(m != 1);
      DevBuf mask_d(M);
      CUDA_CHECK(cudaMemcpy(mask_d.p, mask_h.data(), M, cudaMemcpyHostToDevice));
      hy4_engram_gate_add(streams.as<bf16>(), keys_f.as<bf16>(), val_f.as<bf16>(), ew, mask_d.as<uint8_t>(), M, H, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<bf16> got_st((size_t)M * 4 * H);
      CUDA_CHECK(cudaMemcpy(got_st.data(), streams.p, streams.n, cudaMemcpyDeviceToHost));
      for (int m = 0; m < M; ++m) {
        for (int c = 0; c < 4; ++c) {
          const bf16* q0 = st_h.data() + ((size_t)m * 4 + c) * H;
          const bf16* qg = got_st.data() + ((size_t)m * 4 + c) * H;
          if (!mask_h[m]) {
            if (std::memcmp(q0, qg, H * sizeof(bf16)) != 0) return false;
            continue;
          }
          const bf16* kr = k_h.data() + ((size_t)c * M + m) * H;
          const bf16* vr = v_h.data() + (size_t)m * H;
          double ksq = 0, qsq = 0, vsq = 0;
          for (int d = 0; d < H; ++d) {
            const double kv = bf2f(kr[d]), qv = bf2f(q0[d]), vv = bf2f(vr[d]);
            ksq += kv * kv; qsq += qv * qv; vsq += vv * vv;
          }
          const float k_inv = 1.0f / std::sqrt((float)(ksq / H) + FLT_EPSILON);
          const float q_inv = 1.0f / std::sqrt((float)(qsq / H) + FLT_EPSILON);
          const float v_inv = 1.0f / std::sqrt((float)(vsq / H) + FLT_EPSILON);
          double dot = 0;
          for (int d = 0; d < H; ++d) {
            dot += (double)(bf2f(kr[d]) * k_inv * bf2f(nk_h[c * H + d])) *
                   (double)(bf2f(q0[d]) * q_inv * bf2f(nq_h[c * H + d]));
          }
          const float scaled = (float)dot / std::sqrt((float)H);
          const float sgn = scaled > 0.f ? 1.f : (scaled < 0.f ? -1.f : 0.f);
          const float gate = 1.f / (1.f + std::exp(-sgn * std::sqrt(std::max(std::fabs(scaled), 1e-6f))));
          for (int d = 0; d < H; ++d) {
            const float upd = (gate + bf2f(sc_h[c * H + d])) * (bf2f(pg_h[d]) * (bf2f(vr[d]) * v_inv));
            const float ref_v = bf2f(f2bf(bf2f(q0[d]) + upd));
            if (std::fabs(bf2f(qg[d]) - ref_v) > 0.02f) return false;
          }
        }
      }
    }
  }

  // 5. Multi-CTA hy4_mask_logits_packed (n_packed=1100 > 4*256, inactive zero row + INFINITY skip) bitwise vs hy4_mask_logits.
  {
    constexpr int R = 5, V = 4096;
    std::vector<float> init((size_t)R * V);
    for (size_t i = 0; i < init.size(); ++i) init[i] = 0.01f * (float)((int)(i % 199) - 99);
    std::vector<int32_t> lists[5];
    for (int id = 3; id < 3400; id += 3) {
      const int mask = 1 + (id % 31);
      for (int s = 0; s < 5; ++s) if (mask & (1 << s)) lists[s].push_back(id);
    }
    std::vector<uint8_t> bits(V, 0);
    for (int s = 0; s < 5; ++s) for (int32_t id : lists[s]) bits[id] |= static_cast<uint8_t>(1u << s);
    std::vector<uint32_t> packed;
    for (int id = 0; id < V; ++id) if (bits[id]) packed.push_back((static_cast<uint32_t>(bits[id]) << 24) | static_cast<uint32_t>(id));

    // Row 0 has all 0.f penalties across all 5 slots -> exercises CTA s_nz_mask == 0 early exit!
    const float pen[5 * R] = {
        0.f, 1.5f, 0.f, INFINITY, 0.75f,
        0.f, 0.f, 2.25f, 1.0f, 0.f,
        0.f, 0.f, 0.f, 0.f, 0.f,
        0.f, 0.5f, INFINITY, 0.f, 3.0f,
        0.f, 0.f, 1.25f, 0.25f, INFINITY,
    };
    const uint32_t active_mask = (1u << 0) | (1u << 1) | (1u << 3) | (1u << 4);
    DevBuf lg_ref(init.size() * 4), lg_got(init.size() * 4), pen_d(sizeof(pen)), pk_d(packed.size() * 4);
    CUDA_CHECK(cudaMemcpy(lg_ref.p, init.data(), lg_ref.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lg_got.p, init.data(), lg_got.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pen_d.p, pen, pen_d.n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pk_d.p, packed.data(), pk_d.n, cudaMemcpyHostToDevice));
    for (int s = 0; s < 5; ++s) {
      if (!(active_mask & (1u << s))) continue;
      DevBuf ids_d(lists[s].size() * 4);
      CUDA_CHECK(cudaMemcpy(ids_d.p, lists[s].data(), ids_d.n, cudaMemcpyHostToDevice));
      hy4_mask_logits(lg_ref.as<float>(), R, V, pen_d.as<float>() + s * R, ids_d.as<int32_t>(), (int)lists[s].size(), st);
    }
    hy4_mask_logits_packed(lg_got.as<float>(), R, V, pen_d.as<float>(), pk_d.as<uint32_t>(), (int)packed.size(), active_mask, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> ref(init.size()), got(init.size());
    CUDA_CHECK(cudaMemcpy(ref.data(), lg_ref.p, lg_ref.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got.data(), lg_got.p, lg_got.n, cudaMemcpyDeviceToHost));
    if (std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0 ||
        std::memcmp(got.data(), init.data(), V * 4) != 0) {
      fprintf(stderr, "test_fused_projections_and_engram: multi-CTA packed mask FAIL\n");
      return false;
    }
  }

  printf("test_fused_projections_and_engram: triple/rd_sh_gu/f32in_acc/engram_kv/packed_mask PASS\n");
  return true;
}

}  // namespace

#ifdef HIVE_HY4_MXFP4_HOST_TEST
int main() {
  const bool quant = test_hy4_mxfp4_quant(nullptr);
  const bool cache = test_hy4_mxfp4_cache_file();
  printf("test_hy4_mxfp4_host: %s\n", quant && cache ? "PASS" : "FAILED");
  return quant && cache ? 0 : 1;
}
#else
int main(int argc, char** argv) {
  const bool mx_only = argc == 2 && std::strcmp(argv[1], "--mxfp4") == 0;
  const bool int4_only = argc == 2 && std::strcmp(argv[1], "--int4") == 0;
  const bool kv_only = argc == 2 && std::strcmp(argv[1], "--kv") == 0;
  const bool idx_only = argc == 2 && (std::strcmp(argv[1], "--indexer") == 0 || std::strcmp(argv[1], "--bench-indexer") == 0);
  if (argc > 1 && !mx_only && !int4_only && !kv_only && !idx_only) { fprintf(stderr, "Usage: test_hy4_kernels [--mxfp4|--int4|--kv|--indexer|--bench-indexer]\n"); return 1; }
#ifndef HIVE_FAKE_CUDA
  if (int4_only) {
    cudaStream_t ist = nullptr;
    CUDA_CHECK(cudaStreamCreate(&ist));
    const bool iok = test_hy4_int4_kernels(ist);
    CUDA_CHECK(cudaStreamDestroy(ist));
    return iok ? 0 : 1;
  }
  if (idx_only) {
    cudaStream_t ist = nullptr;
    CUDA_CHECK(cudaStreamCreate(&ist));
    const bool bench = std::strcmp(argv[1], "--bench-indexer") == 0;
    const bool iok = test_indexer_tiled(ist) && test_indexer_tc(ist, bench) && test_ihc_pre_pipelined(ist, bench);
    CUDA_CHECK(cudaStreamDestroy(ist));
    printf("test_hy4_kernels --indexer: %s\n", iok ? "ALL PASS" : "FAILED");
    return iok ? 0 : 1;
  }
#else
  if (idx_only) { fprintf(stderr, "--indexer requires a CUDA build and a GPU\n"); return 1; }
#endif
#ifdef HIVE_FAKE_CUDA
  if (kv_only) { fprintf(stderr, "--kv requires a CUDA build and a GPU\n"); return 1; }
#endif
  ScopedEnv fp8_default("HIVE_HY4_EXPERTS_MXFP4", "0");
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  bool ok = true;
#ifdef HIVE_FAKE_CUDA
  // The same cache contract can run with the repository's asynchronous CPU
  // CUDA shim. Numerical kernels below always require a real CUDA build.
  ok &= test_tail_slots(st);
#else
  if (!mx_only) ok &= test_kv(st);
  if (!mx_only && !kv_only) {
  ok &= test_mrope(st);
  ok &= test_mrope_cached(st);
  ok &= test_pool_rope_cached(st);
  ok &= test_mla_sinks_swa(st);
  ok &= test_router(st);
  ok &= test_swa_prefill_tc(st);
  ok &= test_prefill_expert_fused(st);
  ok &= test_moe_batch_kernels(st);
  ok &= test_moe_batch_executor(st);
  ok &= test_tail_slots(st);
  ok &= test_mla_flash(st);
  ok &= test_indexer_tiled(st);
  ok &= test_indexer_tc(st, false);
  ok &= test_ihc_pre_pipelined(st, false);
  ok &= test_answer_mask(st);
  ok &= test_router_w32_and_gemv(st);
  ok &= test_fused_projections_and_engram(st);
  }
  if (!kv_only) {
  ok &= test_hy4_mxfp4_quant(st);
  ok &= test_hy4_mxfp4_decode(st);
  ok &= test_hy4_mxfp4_prefill(st);
  ok &= test_hy4_mxfp4_cache_file();
  ok &= test_hy4_mxfp4_residency(st);
  ok &= test_hy4_mxfp4_direct_graph(st);
  }
#endif
  CUDA_CHECK(cudaStreamDestroy(st));
#ifdef HIVE_FAKE_CUDA
  printf("test_hy4_cache_cpu: %s\n", ok ? "PASS" : "FAILED");
#else
  printf("test_hy4_kernels: %s\n", ok ? "ALL PASS" : "FAILED");
#endif
  return ok ? 0 : 1;
}
#endif
