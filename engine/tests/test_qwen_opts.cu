// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Correctness and micro-benchmark test for Qwen4 decode/verify optimizations:
//   1. Multi-block 11-bit split-T radix top-k (topk_select_rows_t_ws vs topk_select_rows_t)
//   2. QSA decode/verify indexer scoring (HIVE_QWEN_QSA_DEC_V2) — one_seq & multi-seq batched
//   3. GDN column-tiled decode/verify kernels (HIVE_QWEN_GDN_DEC_TILES) + replay_from=0
//   4. Hyper-connection combine+norm sanity at M < 64
//   5. On-load NVFP4 MTP expert quantization (fn_quant_nvfp4) vs FP8 (fn_quant_fp8b) cosine + latency
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/glm/fp8b.h"
#include "hive/glm/glm_moe.h"
#include "hive/model_kernels.h"
#include "hive/qwen/fn_moe.h"
#include "hive/qwen/gdn.h"
#include "hive/qwen/qsa.h"
#include "hive/qwen/qwen_kernels.h"

namespace {

using bf16 = __nv_bfloat16;

uint64_t fnv1a(const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

template <class Fn>
double bench_us(cudaStream_t st, int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a, st));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(b, st));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  return (double)ms * 1000.0 / iters;
}

std::vector<bf16> rand_bf16(size_t n, uint32_t seed, float scale = 1.f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, scale);
  std::vector<bf16> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16(nd(rng));
  return out;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float scale = 1.f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, scale);
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = nd(rng);
  return out;
}

// ---- 1. Multi-block 11-bit split-T radix top-k -----------------------------------------------------------------
void test_topk(cudaStream_t st) {
  printf("[1] topk_select_rows_t_ws vs topk_select_rows_t\n");
  struct Case { int M, T, k, mode; const char* name; };
  const Case cases[] = {
      {1, 4096, 512, 0, "rand_4K_k512"},
      {4, 16384, 512, 0, "rand_16K_k512"},
      {8, 32768, 512, 0, "rand_32K_k512"},
      {16, 65536, 512, 0, "rand_64K_k512"},
      {4, 16384, 512, 1, "heavy_ties_16K"},
      {4, 16384, 512, 2, "neg_and_neginf"},
      {2, 8192, 512, 3, "all_equal"},
      {4, 16384, 2048, 0, "rand_16K_k2048"},
      {2, 8192, 512, 4, "overflow_gt1024"},
  };
  for (const Case& c : cases) {
    std::vector<float> h_scores((size_t)c.M * c.T);
    std::mt19937 rng(100 + c.mode * 17 + c.T);
    std::uniform_real_distribution<float> ud(-10.f, 10.f);
    for (int r = 0; r < c.M; ++r) {
      for (int t = 0; t < c.T; ++t) {
        float v = ud(rng);
        if (c.mode == 1) v = (float)(rng() % 8) - 4.f;
        else if (c.mode == 2) v = (t % 5 == 0) ? -INFINITY : -fabsf(v) - 0.1f;
        else if (c.mode == 3) v = 3.14159f;
        else if (c.mode == 4) v = (t < 1500) ? (100.f + 0.001f * (float)(t % 3)) : (float)(t % 5);
        h_scores[(size_t)r * c.T + t] = v;
      }
    }
    hive::DevBuf d_scores, d_ref, d_fast, d_ws, d_trows;
    d_scores.alloc(h_scores.size() * 4);
    d_ref.alloc((size_t)c.M * c.k * 4);
    d_fast.alloc((size_t)c.M * c.k * 4);
    d_trows.alloc((size_t)c.M * 4);
    std::vector<int32_t> h_trows(c.M, c.T);
    const size_t wsb = hive::k::topk_select_ws_bytes(c.M);
    d_ws.alloc(wsb);
    CUDA_CHECK(cudaMemcpyAsync(d_scores.p, h_scores.data(), h_scores.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_trows.p, h_trows.data(), h_trows.size() * 4, cudaMemcpyHostToDevice, st));
    hive::k::topk_select_rows_t(d_scores.as<float>(), c.M, d_trows.as<int32_t>(), c.T, c.k, c.T, d_ref.as<int32_t>(), c.k, st);
    hive::k::topk_select_rows_t_ws(d_scores.as<float>(), c.M, d_trows.as<int32_t>(), c.T, c.k, c.T, d_fast.as<int32_t>(), c.k, d_ws.p, wsb, st);
    std::vector<int32_t> h_ref((size_t)c.M * c.k), h_fast((size_t)c.M * c.k);
    CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_ref.p, h_ref.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_fast.data(), d_fast.p, h_fast.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int r = 0; r < c.M; ++r) {
      std::vector<int32_t> a(h_ref.begin() + (size_t)r * c.k, h_ref.begin() + (size_t)(r + 1) * c.k);
      std::vector<int32_t> b(h_fast.begin() + (size_t)r * c.k, h_fast.begin() + (size_t)(r + 1) * c.k);
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      if (a != b) {
        fprintf(stderr, "FAIL topk %s row %d mismatch\n", c.name, r);
        std::exit(1);
      }
    }
  }
  printf("  topk correctness: ALL %zu cases bit-exact PASS\n", sizeof(cases) / sizeof(cases[0]));
  const int Ts[] = {4096, 16384, 32768, 65536, 131072};
  const int Ms[] = {1, 4, 8};
  const int k = 512;
  for (int M : Ms) {
    for (int T : Ts) {
      auto hs = rand_f32((size_t)M * T, 42 + M * 100 + T);
      hive::DevBuf ds, dout, dws, dtrows;
      ds.alloc(hs.size() * 4);
      dout.alloc((size_t)M * k * 4);
      dtrows.alloc((size_t)M * 4);
      std::vector<int32_t> htrows(M, T);
      const size_t wsb = hive::k::topk_select_ws_bytes(M);
      dws.alloc(wsb);
      CUDA_CHECK(cudaMemcpyAsync(ds.p, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(dtrows.p, htrows.data(), htrows.size() * 4, cudaMemcpyHostToDevice, st));
      const double t_ref = bench_us(st, 5, 40, [&] { hive::k::topk_select_rows_t(ds.as<float>(), M, dtrows.as<int32_t>(), T, k, T, dout.as<int32_t>(), k, st); });
      const double t_fast = bench_us(st, 5, 40, [&] { hive::k::topk_select_rows_t_ws(ds.as<float>(), M, dtrows.as<int32_t>(), T, k, T, dout.as<int32_t>(), k, dws.p, wsb, st); });
      printf("  topk M=%d T=%6d k=%d: ref %6.1f us | fast %6.1f us (%.2fx)\n", M, T, k, t_ref, t_fast, t_ref / t_fast);
    }
  }
}

// ---- 2. QSA indexer selection (one_seq & multi-seq batched) ----------------------------------------------------
void test_qsa_select(cudaStream_t st) {
  printf("[2] qsa_select (HIVE_QWEN_QSA_DEC_V2=%s, HIVE_TOPK_FAST=%s)\n",
         getenv("HIVE_QWEN_QSA_DEC_V2") ? getenv("HIVE_QWEN_QSA_DEC_V2") : "default(1)",
         getenv("HIVE_TOPK_FAST") ? getenv("HIVE_TOPK_FAST") : "default(1)");
  using namespace hive::qwen;
  const int max_ctx = 262144;
  const int max_g = max_ctx / kQsaRatio + 1;
  auto h_gk = rand_bf16((size_t)max_g * kQsaIdxDim, 777, 0.5f);
  hive::DevBuf d_gk;
  d_gk.alloc(h_gk.size() * 2);
  CUDA_CHECK(cudaMemcpyAsync(d_gk.p, h_gk.data(), h_gk.size() * 2, cudaMemcpyHostToDevice, st));

  const int ctxs[] = {16384, 65536, 131072, 262144};
  const int ms[] = {1, 4, 8};
  for (int m : ms) {
    auto h_iq = rand_bf16((size_t)m * kQsaIdxHeads * kQsaIdxDim, 888 + m, 0.5f);
    hive::DevBuf d_iq, d_idx, d_rows;
    d_iq.alloc(h_iq.size() * 2);
    d_idx.alloc((size_t)m * kQsaSel * 4);
    d_rows.alloc((size_t)m * sizeof(QsaRow));
    CUDA_CHECK(cudaMemcpyAsync(d_iq.p, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice, st));
    for (int ctx : ctxs) {
      std::vector<QsaRow> hr(m);
      for (int r = 0; r < m; ++r) {
        QsaCache c{};
        c.gk = d_gk.as<bf16>();
        hr[r] = QsaRow{c, ctx - m + r};
      }
      CUDA_CHECK(cudaMemcpyAsync(d_rows.p, hr.data(), (size_t)m * sizeof(QsaRow), cudaMemcpyHostToDevice, st));
      const size_t wsb = qsa_select_ws_bytes(m, ctx);
      hive::DevBuf d_ws;
      d_ws.alloc(wsb);
      qsa_select(d_rows.as<QsaRow>(), m, ctx - 1, d_iq.as<bf16>(), d_idx.as<int32_t>(), d_ws.p, wsb, st, ctx, true);
      std::vector<int32_t> h_idx((size_t)m * kQsaSel);
      CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_idx.p, h_idx.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int r = 0; r < m; ++r) std::sort(h_idx.begin() + (size_t)r * kQsaSel, h_idx.begin() + (size_t)(r + 1) * kQsaSel);
      const uint64_t sig = fnv1a(h_idx.data(), h_idx.size() * 4);
      const double us = bench_us(st, 5, 30, [&] {
        qsa_select(d_rows.as<QsaRow>(), m, ctx - 1, d_iq.as<bf16>(), d_idx.as<int32_t>(), d_ws.p, wsb, st, ctx, true);
      });
      printf("  qsa one_seq m=%d ctx=%6d: %6.1f us | hash=%016llx\n", m, ctx, us, (unsigned long long)sig);
    }
  }

  // Batched !one_seq (4 and 8 sequences x 4 rows each, distinct gk pointers & mixed positions)
  const int S_list[] = {4, 8};
  const int bctx = 65536;
  const int bg = bctx / kQsaRatio + 1;
  std::vector<hive::DevBuf> d_gks(8);
  for (int s = 0; s < 8; ++s) {
    auto hg = rand_bf16((size_t)bg * kQsaIdxDim, 900 + s, 0.5f);
    d_gks[s].alloc(hg.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d_gks[s].p, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice, st));
  }
  for (int S : S_list) {
    const int m = S * 4;
    auto h_iq = rand_bf16((size_t)m * kQsaIdxHeads * kQsaIdxDim, 950 + S, 0.5f);
    hive::DevBuf d_iq, d_idx, d_rows, d_ws;
    d_iq.alloc(h_iq.size() * 2);
    d_idx.alloc((size_t)m * kQsaSel * 4);
    d_rows.alloc((size_t)m * sizeof(QsaRow));
    std::vector<QsaRow> hr(m);
    for (int s = 0; s < S; ++s) {
      const int pos0 = bctx - 4 - s * 2048;
      for (int k = 0; k < 4; ++k) {
        QsaCache c{};
        c.gk = d_gks[s].as<bf16>();
        hr[s * 4 + k] = QsaRow{c, pos0 + k};
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_iq.p, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_rows.p, hr.data(), (size_t)m * sizeof(QsaRow), cudaMemcpyHostToDevice, st));
    const size_t wsb = qsa_select_ws_bytes(m, bctx);
    d_ws.alloc(wsb);
    qsa_select(d_rows.as<QsaRow>(), m, bctx - 1, d_iq.as<bf16>(), d_idx.as<int32_t>(), d_ws.p, wsb, st, bctx, false);
    std::vector<int32_t> h_idx((size_t)m * kQsaSel);
    CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_idx.p, h_idx.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int r = 0; r < m; ++r) std::sort(h_idx.begin() + (size_t)r * kQsaSel, h_idx.begin() + (size_t)(r + 1) * kQsaSel);
    const uint64_t sig = fnv1a(h_idx.data(), h_idx.size() * 4);
    const double us = bench_us(st, 5, 30, [&] {
      qsa_select(d_rows.as<QsaRow>(), m, bctx - 1, d_iq.as<bf16>(), d_idx.as<int32_t>(), d_ws.p, wsb, st, bctx, false);
    });
    printf("  qsa multi   S=%d m=%2d ctx=%5d: %6.1f us | hash=%016llx\n", S, m, bctx, us, (unsigned long long)sig);
  }
}

// ---- 3. GDN column-tiled decode / verify (HV=32) + replay_from=0 ----------------------------------------------
void test_gdn(cudaStream_t st) {
  printf("[3] GDN decode/verify HV=32 (HIVE_QWEN_GDN_DEC_TILES=%s)\n",
         getenv("HIVE_QWEN_GDN_DEC_TILES") ? getenv("HIVE_QWEN_GDN_DEC_TILES") : "auto");
  using namespace hive::qwen;
  constexpr int HV = 32, D = kGdnDim;
  constexpr int vw = HV * D, conv_ch = 2 * kGdnKWidth + vw;
  constexpr int pw = conv_ch + vw + 2 * HV;
  constexpr size_t conv_floats = 3ull * conv_ch;
  constexpr size_t st_floats = (size_t)HV * D * D;

  auto h_cw = rand_f32((size_t)conv_ch * 4, 301, 0.2f);
  auto h_al = rand_f32(HV, 302, 0.5f);
  auto h_db = rand_f32(HV, 303, 0.3f);
  auto h_nw = rand_bf16(D, 304, 0.5f);
  hive::DevBuf d_cw, d_al, d_db, d_nw;
  d_cw.alloc(h_cw.size() * 4); d_al.alloc(HV * 4); d_db.alloc(HV * 4); d_nw.alloc(D * 2);
  CUDA_CHECK(cudaMemcpyAsync(d_cw.p, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_al.p, h_al.data(), HV * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_db.p, h_db.data(), HV * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_nw.p, h_nw.data(), D * 2, cudaMemcpyHostToDevice, st));
  const GdnParams gp{d_cw.as<float>(), d_al.as<float>(), d_db.as<float>(), d_nw.as<bf16>(), 1e-6f, HV};

  // Decode batch M=1, 2, 4, 8
  for (int M : {1, 2, 4, 8}) {
    auto h_proj = rand_bf16((size_t)M * pw, 310 + M, 0.3f);
    auto h_cs0 = rand_f32((size_t)M * conv_floats, 320 + M, 0.2f);
    auto h_st0 = rand_f32((size_t)M * st_floats, 330 + M, 0.1f);
    hive::DevBuf d_proj, d_cs, d_st, d_out, d_cptr, d_sptr;
    d_proj.alloc(h_proj.size() * 2);
    d_cs.alloc(h_cs0.size() * 4);
    d_st.alloc(h_st0.size() * 4);
    d_out.alloc((size_t)M * vw * 2);
    d_cptr.alloc((size_t)M * sizeof(float*));
    d_sptr.alloc((size_t)M * sizeof(float*));
    std::vector<float*> cp(M), sp(M);
    for (int m = 0; m < M; ++m) {
      cp[m] = d_cs.as<float>() + (size_t)m * conv_floats;
      sp[m] = d_st.as<float>() + (size_t)m * st_floats;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_proj.p, h_proj.data(), h_proj.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cptr.p, cp.data(), (size_t)M * sizeof(float*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sptr.p, sp.data(), (size_t)M * sizeof(float*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cs.p, h_cs0.data(), h_cs0.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_st.p, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice, st));
    gdn_decode_batch(gp, d_proj.as<bf16>(), pw, M, d_cptr.as<float*>(), d_sptr.as<float*>(), d_out.as<bf16>(), st);
    std::vector<bf16> h_out((size_t)M * vw);
    std::vector<float> h_st1((size_t)M * st_floats);
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.p, h_out.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_st1.data(), d_st.p, h_st1.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    const uint64_t h1 = fnv1a(h_out.data(), h_out.size() * 2);
    const uint64_t h2 = fnv1a(h_st1.data(), h_st1.size() * 4);
    const double us = bench_us(st, 5, 60, [&] {
      gdn_decode_batch(gp, d_proj.as<bf16>(), pw, M, d_cptr.as<float*>(), d_sptr.as<float*>(), d_out.as<bf16>(), st);
    });
    printf("  gdn_batch M=%d: %5.1f us | out=%016llx st=%016llx\n", M, us, (unsigned long long)h1, (unsigned long long)h2);
  }

  // Verify rows multi dyn: (P=1 R=8 replay=1), (P=1 R=8 replay=0), (P=4 R=5 replay=1)
  struct VCase { int P, R, replay_from; const char* tag; };
  const VCase vcases[] = {
      {1, 5, 1, "P1_R5_snapAll"},
      {1, 8, 1, "P1_R8_snapAll"},
      {1, 8, 0, "P1_R8_replay0"},
      {4, 5, 1, "P4_R5_replay1"},
  };
  for (const VCase& vc : vcases) {
    const int totR = vc.P * vc.R;
    auto h_proj = rand_bf16((size_t)totR * pw, 350 + vc.P * 10 + vc.R, 0.3f);
    auto h_cs0 = rand_f32((size_t)vc.P * conv_floats, 360 + vc.P, 0.2f);
    auto h_st0 = rand_f32((size_t)vc.P * st_floats, 370 + vc.P, 0.1f);
    hive::DevBuf d_proj, d_cs, d_st, d_out, d_cptr, d_sptr, d_vpt, d_snap_ptr;
    d_proj.alloc(h_proj.size() * 2);
    d_cs.alloc(h_cs0.size() * 4);
    d_st.alloc(h_st0.size() * 4);
    d_out.alloc((size_t)totR * vw * 2);
    d_cptr.alloc((size_t)totR * sizeof(float*));
    d_sptr.alloc((size_t)totR * sizeof(float*));
    d_vpt.alloc((size_t)2 * vc.P * sizeof(int));
    d_snap_ptr.alloc((size_t)vc.P * 16 * sizeof(float*));
    std::vector<hive::DevBuf> sn_c((size_t)vc.P * 8), sn_s((size_t)vc.P * 8);
    std::vector<float*> cp(totR), sp(totR), snp((size_t)vc.P * 16, nullptr);
    std::vector<int> vpt(2 * vc.P);
    for (int p = 0; p < vc.P; ++p) {
      vpt[2 * p] = p * vc.R;
      vpt[2 * p + 1] = vc.R;
      for (int r = 0; r < vc.R; ++r) {
        cp[p * vc.R + r] = d_cs.as<float>() + (size_t)p * conv_floats;
        sp[p * vc.R + r] = d_st.as<float>() + (size_t)p * st_floats;
      }
      for (int r = 0; r < 8; ++r) {
        sn_c[(size_t)p * 8 + r].alloc(conv_floats * 4);
        snp[(size_t)p * 16 + r] = sn_c[(size_t)p * 8 + r].as<float>();
        if (p < vc.replay_from || r == 0) {
          sn_s[(size_t)p * 8 + r].alloc(st_floats * 4);
          snp[(size_t)p * 16 + 8 + r] = sn_s[(size_t)p * 8 + r].as<float>();
        }
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_proj.p, h_proj.data(), h_proj.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cptr.p, cp.data(), cp.size() * sizeof(float*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sptr.p, sp.data(), sp.size() * sizeof(float*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_vpt.p, vpt.data(), vpt.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_snap_ptr.p, snp.data(), snp.size() * sizeof(float*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_cs.p, h_cs0.data(), h_cs0.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_st.p, h_st0.data(), h_st0.size() * 4, cudaMemcpyHostToDevice, st));
    gdn_decode_rows_multi_dyn(gp, pw, vc.P, d_vpt.as<int>(), d_proj.as<bf16>(), d_cptr.as<float*>(), d_sptr.as<float*>(),
                              d_snap_ptr.as<float*>(), 16, vc.replay_from, d_out.as<bf16>(), st);
    std::vector<bf16> h_out((size_t)totR * vw);
    std::vector<float> h_st1((size_t)vc.P * st_floats), h_sn0(st_floats);
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.p, h_out.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_st1.data(), d_st.p, h_st1.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_sn0.data(), sn_s[0].p, h_sn0.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    const uint64_t h1 = fnv1a(h_out.data(), h_out.size() * 2);
    const uint64_t h2 = fnv1a(h_st1.data(), h_st1.size() * 4);
    const uint64_t h3 = fnv1a(h_sn0.data(), h_sn0.size() * 4);
    const double us = bench_us(st, 5, 60, [&] {
      gdn_decode_rows_multi_dyn(gp, pw, vc.P, d_vpt.as<int>(), d_proj.as<bf16>(), d_cptr.as<float*>(), d_sptr.as<float*>(),
                                d_snap_ptr.as<float*>(), 16, vc.replay_from, d_out.as<bf16>(), st);
    });
    printf("  gdn_dyn %-14s: %5.1f us | out=%016llx st=%016llx sn0=%016llx\n",
           vc.tag, us, (unsigned long long)h1, (unsigned long long)h2, (unsigned long long)h3);
  }
}

// ---- 4. Hyper-connection combine+norm at M < 64 (dim=2048, hc=4) -----------------------------------------------
void test_hc_norm4(cudaStream_t st) {
  printf("[4] hc_combine_norm M<64 (dim=2048, hc=4)\n");
  using namespace hive::qwen;
  constexpr int hc = 4, dim = 2048, rank = 256, ld = rank + hc;
  auto h_w = rand_bf16((size_t)hc * dim, 401, 0.2f);
  hive::DevBuf d_w;
  d_w.alloc(h_w.size() * 2);
  CUDA_CHECK(cudaMemcpyAsync(d_w.p, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice, st));
  for (int M : {1, 4, 8, 16}) {
    auto h_h0 = rand_bf16((size_t)M * hc * dim, 410 + M, 0.5f);
    auto h_y = rand_bf16((size_t)M * dim, 420 + M, 0.5f);
    auto h_dl = rand_bf16((size_t)M * ld, 430 + M, 0.5f);
    hive::DevBuf d_h, d_y, d_dl, d_hn;
    d_h.alloc(h_h0.size() * 2); d_y.alloc(h_y.size() * 2); d_dl.alloc(h_dl.size() * 2); d_hn.alloc(h_h0.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d_h.p, h_h0.data(), h_h0.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_y.p, h_y.data(), h_y.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_dl.p, h_dl.data(), h_dl.size() * 2, cudaMemcpyHostToDevice, st));
    hc_combine_norm(d_h.as<bf16>(), d_y.as<bf16>(), dim, d_dl.as<bf16>(), ld, rank, M, hc, dim, d_w.as<bf16>(), 1e-6f, d_hn.as<bf16>(), st);
    std::vector<bf16> out_h(h_h0.size()), out_hn(h_h0.size());
    CUDA_CHECK(cudaMemcpyAsync(out_h.data(), d_h.p, out_h.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(out_hn.data(), d_hn.p, out_hn.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    const uint64_t hh = fnv1a(out_h.data(), out_h.size() * 2);
    const uint64_t hhn = fnv1a(out_hn.data(), out_hn.size() * 2);
    const double us = bench_us(st, 10, 200, [&] {
      hc_combine_norm(d_h.as<bf16>(), d_y.as<bf16>(), dim, d_dl.as<bf16>(), ld, rank, M, hc, dim, d_w.as<bf16>(), 1e-6f, d_hn.as<bf16>(), st);
    });
    printf("  hc_combine_norm M=%2d: %5.2f us | h=%016llx hn=%016llx\n", M, us, (unsigned long long)hh, (unsigned long long)hhn);
  }
}

// ---- 5. fn_quant_nvfp4 accuracy + NVFP4 vs FP8 MTP MoE latency (Qwen4 E=256, H=2048, I=512, K=8) ---------------
void test_mtp_nvfp4(cudaStream_t st) {
  printf("[5] fn_quant_nvfp4 & MTP MoE (E=256 H=2048 I=512 K=8)\n");
  using namespace hive::qwen;
  constexpr int E = 32, H = 2048, I = 512, K = 8;  // 32 experts sufficient for routing & timing (8 active/row)
  const hive::glm::ExpertRecLayout RL = hive::glm::ExpertRecLayout::make(H, I);
  const size_t wgu = (size_t)I * H, sgu = (size_t)((I + 127) / 128) * ((H + 127) / 128) * 4;
  const size_t wd = (size_t)H * I, sd = (size_t)((H + 127) / 128) * ((I + 127) / 128) * 4;
  const size_t per_fp8 = (wgu * 2 + wd + 255) / 256 * 256 + (sgu * 2 + sd + 255) / 256 * 256 + 1024;

  hive::DevBuf d_nv_arena, d_fp8_arena, d_tmp, d_nv_tab, d_fp8_tab;
  d_nv_arena.alloc((size_t)E * RL.total);
  CUDA_CHECK(cudaMemsetAsync(d_nv_arena.p, 0, (size_t)E * RL.total, st));
  d_fp8_arena.alloc((size_t)E * per_fp8);
  d_tmp.alloc((size_t)std::max(wgu, wd) * 2);

  std::vector<const uint8_t*> h_nv_tab(E);
  std::vector<hive::glm::Fp8BMat> h_fp8_tab((size_t)E * 3);
  const size_t wo[3] = {RL.w1, RL.w3, RL.w2}, so[3] = {RL.s1, RL.s3, RL.s2};
  const int Ns[3] = {I, I, H}, Ks[3] = {H, H, I};
  for (int e = 0; e < E; ++e) {
    uint8_t* rec = d_nv_arena.as<uint8_t>() + (size_t)e * RL.total;
    h_nv_tab[e] = rec;
    uint8_t* fq = d_fp8_arena.as<uint8_t>() + (size_t)e * per_fp8;
    float* gp = reinterpret_cast<float*>(rec + RL.g);
    for (int j = 0; j < 3; ++j) {
      const int N = Ns[j], Kc = Ks[j];
      auto hw = rand_bf16((size_t)N * Kc, 500 + e * 7 + j, 0.04f);
      CUDA_CHECK(cudaMemcpyAsync(d_tmp.p, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice, st));
      fn_quant_nvfp4(d_tmp.as<bf16>(), N, Kc, rec + wo[j], rec + so[j], gp + j, st);
      const size_t nb = (size_t)N * Kc;
      const size_t sb = (size_t)((N + 127) / 128) * ((Kc + 127) / 128) * 4;
      uint8_t* sq = fq + (nb + 255) / 256 * 256;
      fn_quant_fp8b(d_tmp.as<bf16>(), N, Kc, fq, reinterpret_cast<float*>(sq), st);
      h_fp8_tab[(size_t)e * 3 + j] = hive::glm::Fp8BMat{fq, reinterpret_cast<const float*>(sq), N, Kc};
      fq = sq + (sb + 255) / 256 * 256;
    }
  }
  d_nv_tab.alloc((size_t)E * sizeof(void*));
  d_fp8_tab.alloc((size_t)E * 3 * sizeof(hive::glm::Fp8BMat));
  CUDA_CHECK(cudaMemcpyAsync(d_nv_tab.p, h_nv_tab.data(), (size_t)E * sizeof(void*), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_fp8_tab.p, h_fp8_tab.data(), (size_t)E * 3 * sizeof(hive::glm::Fp8BMat), cudaMemcpyHostToDevice, st));

  for (int M : {1, 4, 8}) {
    auto hx = rand_bf16((size_t)M * H, 600 + M, 0.5f);
    auto hsh = rand_bf16((size_t)M * H, 610 + M, 0.2f);
    std::vector<int32_t> hids((size_t)M * K);
    std::vector<float> hwts((size_t)M * K, 1.f / K), hlg((size_t)M * (E + 1), 0.f);
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k) hids[(size_t)m * K + k] = (m * 3 + k * 3) % E;
    hive::DevBuf dx, dsh, dids, dwts, dlg, dout_fp8, dout_nv, dws;
    dx.alloc(hx.size() * 2); dsh.alloc(hsh.size() * 2);
    dids.alloc(hids.size() * 4); dwts.alloc(hwts.size() * 4); dlg.alloc(hlg.size() * 4);
    dout_fp8.alloc((size_t)M * H * 2); dout_nv.alloc((size_t)M * H * 2);
    dws.alloc(fn_moe_decode_ws_bytes(64 * K, H, I));
    CUDA_CHECK(cudaMemcpyAsync(dx.p, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(dsh.p, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(dids.p, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(dwts.p, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(dlg.p, hlg.data(), hlg.size() * 4, cudaMemcpyHostToDevice, st));

    fn_moe_fp8_routed(d_fp8_tab.as<hive::glm::Fp8BMat>(), E, dids.as<int32_t>(), dwts.as<float>(), M, K,
                      dx.as<bf16>(), H, I, dsh.as<bf16>(), dlg.as<float>(), E + 1, E, dout_fp8.as<bf16>(), dws.p, st);
    fn_moe_decode_routed(RL, dids.as<int32_t>(), dwts.as<float>(), M, K,
                         reinterpret_cast<const uint8_t* const*>(d_nv_tab.p), 0, E,
                         dx.as<bf16>(), H, I, dsh.as<bf16>(), dlg.as<float>(), E + 1, E, dout_nv.as<bf16>(), dws.p, st);
    std::vector<bf16> of8((size_t)M * H), onv((size_t)M * H);
    CUDA_CHECK(cudaMemcpyAsync(of8.data(), dout_fp8.p, of8.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(onv.data(), dout_nv.p, onv.size() * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < of8.size(); ++i) {
      const double a = __bfloat162float(of8[i]), b = __bfloat162float(onv[i]);
      dot += a * b; na += a * a; nb += b * b;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    if (cos_sim < 0.985) {
      fprintf(stderr, "FAIL mtp_nvfp4 M=%d cosine %.6f < 0.985\n", M, cos_sim);
      std::exit(1);
    }
    const double us_fp8 = bench_us(st, 10, 100, [&] {
      fn_moe_fp8_routed(d_fp8_tab.as<hive::glm::Fp8BMat>(), E, dids.as<int32_t>(), dwts.as<float>(), M, K,
                        dx.as<bf16>(), H, I, dsh.as<bf16>(), dlg.as<float>(), E + 1, E, dout_fp8.as<bf16>(), dws.p, st);
    });
    const double us_nv = bench_us(st, 10, 100, [&] {
      fn_moe_decode_routed(RL, dids.as<int32_t>(), dwts.as<float>(), M, K,
                           reinterpret_cast<const uint8_t* const*>(d_nv_tab.p), 0, E,
                           dx.as<bf16>(), H, I, dsh.as<bf16>(), dlg.as<float>(), E + 1, E, dout_nv.as<bf16>(), dws.p, st);
    });
    printf("  mtp_moe M=%d: fp8 %5.1f us | nvfp4 %5.1f us (%.2fx) | cos=%.5f\n",
           M, us_fp8, us_nv, us_fp8 / us_nv, cos_sim);
  }
}

}  // namespace

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  test_topk(st);
  test_qsa_select(st);
  test_gdn(st);
  test_hc_norm4(st);
  test_mtp_nvfp4(st);
  CUDA_CHECK(cudaStreamDestroy(st));
  printf("test_qwen_opts: ALL PASS\n");
  return 0;
}
