// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Standalone numerical & throughput sanity test for GlimmerEngine (prefill, decode, DFlash-2 draft/verify).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/glimmer/glimmer_engine.h"
#include "hive/glimmer/glimmer_kernels.h"
#include "hive/q27/q27_lowp.h"

static int run_kernel_unit() {
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  hive::Blas blas(st);
  const int N = 4096, K = 6656, M = 16;
  std::vector<uint8_t> hw((size_t)N * (K / 2)), hs((size_t)N * (K / 16));
  std::vector<__nv_bfloat16> hx((size_t)M * K);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = (uint8_t)((i * 37 + 13) & 0xFF);
  for (size_t i = 0; i < hs.size(); ++i) hs[i] = (uint8_t)(0x38 + (i % 16));  // ~1.0..2.0 in E4M3
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16_rn(((int)(i % 19) - 9) * 0.05f);
  hive::DevBuf dw(hw.size()), ds(hs.size()), dx(hx.size() * 2), ddeq((size_t)N * K * 2);
  hive::DevBuf y_ref((size_t)M * N * 2), y_mma((size_t)M * N * 2), y_g1((size_t)N * 2), y_f16((size_t)M * N * 2);
  hive::DevBuf dxf16((size_t)M * K * 2);
  CUDA_CHECK(cudaMemcpy(dw.p, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds.p, hs.data(), hs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dx.p, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

  hive::glimmer::k::Nvfp4Mat mat{dw.as<uint8_t>(), ds.as<uint8_t>(), nullptr, N, K, 0.01f, 0.f, 1};
  hive::glimmer::k::nvfp4_w4a16_dequant(mat, ddeq.as<__nv_bfloat16>(), st);
  blas.gemm_bf16(dx.as<__nv_bfloat16>(), ddeq.as<__nv_bfloat16>(), y_ref.as<__nv_bfloat16>(), M, N, K);
  hive::glimmer::k::nvfp4_w4a16_gemv(mat, dx.as<__nv_bfloat16>(), K, M, y_mma.as<__nv_bfloat16>(), nullptr, N, st);
  hive::glimmer::k::nvfp4_w4a16_gemv(mat, dx.as<__nv_bfloat16>(), K, M, y_f16.as<__nv_bfloat16>(), nullptr, N, st, 1.f, 0.f, dxf16.p);
  hive::glimmer::k::nvfp4_w4a16_gemv(mat, dx.as<__nv_bfloat16>(), K, 1, y_g1.as<__nv_bfloat16>(), nullptr, N, st, 1.f, 0.f, dxf16.p);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<__nv_bfloat16> href((size_t)M * N), hmma((size_t)M * N), hf16((size_t)M * N), hg1(N);
  CUDA_CHECK(cudaMemcpy(href.data(), y_ref.p, href.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hmma.data(), y_mma.p, hmma.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hf16.data(), y_f16.p, hf16.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hg1.data(), y_g1.p, hg1.size() * 2, cudaMemcpyDeviceToHost));

  float diff_g1 = 0.f, diff_mma = 0.f, diff_f16 = 0.f, max_ref = 0.f;
  for (int n = 0; n < N; ++n) {
    float r = __bfloat162float(href[n]);
    max_ref = std::max(max_ref, fabsf(r));
    diff_g1 = std::max(diff_g1, fabsf(r - __bfloat162float(hg1[n])));
  }
  for (size_t i = 0; i < href.size(); ++i) {
    diff_mma = std::max(diff_mma, fabsf(__bfloat162float(href[i]) - __bfloat162float(hmma[i])));
    diff_f16 = std::max(diff_f16, fabsf(__bfloat162float(href[i]) - __bfloat162float(hf16[i])));
  }
  printf("UNIT max_ref=%.4f diff(ref,f16_m1)=%.5f diff(ref,bf16_m16)=%.5f diff(ref,f16_m16)=%.5f\n",
         max_ref, diff_g1, diff_mma, diff_f16);

  // Verify W4A4 custom kernel vs q27::lowp::nvfp4_gemm_rows exact parity
  {
    hive::DevBuf dxq_u((size_t)M * (K / 2)), dxs_u((size_t)M * (K / 16));
    hive::DevBuf y_q27((size_t)M * N * 2), y_gl4((size_t)M * N * 2);
    hive::q27::lowp::quant_nvfp4_rm(dx.as<__nv_bfloat16>(), K, M, K, 10.f, dxq_u.as<uint8_t>(), dxs_u.as<uint8_t>(), st);
    hive::q27::lowp::nvfp4_gemm_rows(dxq_u.as<uint8_t>(), dxs_u.as<uint8_t>(), M, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_q27.as<__nv_bfloat16>(), nullptr, N, st);
    hive::glimmer::k::nvfp4_w4a4_mma16(dxq_u.as<uint8_t>(), dxs_u.as<uint8_t>(), M, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_gl4.as<__nv_bfloat16>(), nullptr, N, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> hq27((size_t)M * N), hgl4((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(hq27.data(), y_q27.p, hq27.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hgl4.data(), y_gl4.p, hgl4.size() * 2, cudaMemcpyDeviceToHost));
    float d4 = 0.f;
    for (size_t i = 0; i < hq27.size(); ++i) d4 = std::max(d4, fabsf(__bfloat162float(hq27[i]) - __bfloat162float(hgl4[i])));
    printf("UNIT w4a4 parity: max_diff(q27, gl_w4a4_mma16)=%.6f\n", d4);
  }

  // Microbenchmark realistic shapes
  auto bench = [&](const char* name, size_t bytes, auto fn) {
    for (int i = 0; i < 5; ++i) fn();
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a, st));
    const int iters = 30;
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(b, st));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    ms /= iters;
    printf("  BENCH %-30s: %.3f ms (%.1f GB/s)\n", name, ms, (bytes / 1e9) / (ms / 1e3));
    cudaEventDestroy(a); cudaEventDestroy(b);
  };

  // Large matrix N=202048, K=6656 (lm_head) & N=39936, K=6656 (merged MLP gate+up)
  const int NL = 202048, NGU = 39936;
  hive::DevBuf dlw((size_t)NL * (K / 2)), dls((size_t)NL * (K / 16)), dly((size_t)M * NL * 4);
  hive::DevBuf dlswz(hive::q27::lowp::swz_bytes(NGU, K));
  hive::DevBuf dxq((size_t)M * (K / 2)), dxs((size_t)M * (K / 16)), dxswz(hive::q27::lowp::swz_bytes(M, K)), dmy((size_t)M * NGU * 2);
  hive::q27::lowp::Lt lt(st);
  hive::glimmer::k::Nvfp4Mat lm{dlw.as<uint8_t>(), dls.as<uint8_t>(), nullptr, NL, K, 0.01f, 0.f, 1};
  bench("lm_head BF16-TC M=16", (size_t)NL * K * 9 / 16, [&]() {
    hive::glimmer::k::nvfp4_w4a16_gemv(lm, dx.as<__nv_bfloat16>(), K, 16, nullptr, dly.as<float>(), NL, st, 0.196f, 20.f, nullptr);
  });
  bench("lm_head FP16-TC M=16", (size_t)NL * K * 9 / 16, [&]() {
    hive::glimmer::k::nvfp4_w4a16_gemv(lm, dx.as<__nv_bfloat16>(), K, 16, nullptr, dly.as<float>(), NL, st, 0.196f, 20.f, dxf16.p);
  });
  bench("lm_head FP16-TC M=1", (size_t)NL * K * 9 / 16, [&]() {
    hive::glimmer::k::nvfp4_w4a16_gemv(lm, dx.as<__nv_bfloat16>(), K, 1, nullptr, dly.as<float>(), NL, st, 0.196f, 20.f, dxf16.p);
  });
  bench("w4a4 q27 HBM(202048) M=16", (size_t)NL * K * 9 / 16, [&]() {
    hive::q27::lowp::nvfp4_gemm_rows(dxq.as<uint8_t>(), dxs.as<uint8_t>(), 16, dlw.as<uint8_t>(), dls.as<uint8_t>(), NL, K, 0.01f, nullptr, dly.as<float>(), NL, st);
  });
  bench("w4a4 gl128 HBM(202048) M=16", (size_t)NL * K * 9 / 16, [&]() {
    hive::glimmer::k::nvfp4_w4a4_mma16(dxq.as<uint8_t>(), dxs.as<uint8_t>(), 16, dlw.as<uint8_t>(), dls.as<uint8_t>(), NL, K, 0.01f, nullptr, dly.as<float>(), NL, st);
  });
  bench("mlp_gu(39936) q27 M=16", (size_t)NGU * K * 9 / 16, [&]() {
    hive::q27::lowp::nvfp4_gemm_rows(dxq.as<uint8_t>(), dxs.as<uint8_t>(), 16, dlw.as<uint8_t>(), dls.as<uint8_t>(), NGU, K, 0.01f, dmy.as<__nv_bfloat16>(), nullptr, NGU, st);
  });
  bench("mlp_gu(39936) gl128 M=16", (size_t)NGU * K * 9 / 16, [&]() {
    hive::glimmer::k::nvfp4_w4a4_mma16(dxq.as<uint8_t>(), dxs.as<uint8_t>(), 16, dlw.as<uint8_t>(), dls.as<uint8_t>(), NGU, K, 0.01f, dmy.as<__nv_bfloat16>(), nullptr, NGU, st);
  });
  bench("mlp_gu(39936) cuBLASLt M=16", (size_t)NGU * K * 9 / 16, [&]() {
    lt.nvfp4_bf16(dxq.as<uint8_t>(), dxswz.as<uint8_t>(), dlw.as<uint8_t>(), dlswz.as<uint8_t>(), 16, NGU, K, 0.01f, dmy.as<__nv_bfloat16>(), NGU);
  });

  // Verify attn_verify_tc_splitk_k vs attn_decode_gqa16_splitk_k parity + 100K verify latency
  {
    using namespace hive::glimmer::k;
    const KvLayout lay{1, 2, 128};
    const int n_tok = 4096;  // test 4K parity first
    const int n_pg = (n_tok + kPage - 1) / kPage;
    std::vector<hive::DevBuf> pgs(n_pg);
    std::vector<const bf16*> h_ptrs(n_pg);
    std::vector<bf16> kv_h(lay.page_bytes() / 2);
    for (int p = 0; p < n_pg; ++p) {
      for (size_t i = 0; i < kv_h.size(); ++i) kv_h[i] = __float2bfloat16_rn(((int)((p * 131 + i * 17) % 23) - 11) * 0.08f);
      pgs[p].alloc(lay.page_bytes());
      CUDA_CHECK(cudaMemcpy(pgs[p].p, kv_h.data(), lay.page_bytes(), cudaMemcpyHostToDevice));
      h_ptrs[p] = pgs[p].as<bf16>();
    }
    hive::DevBuf tab_d(n_pg * sizeof(bf16*));
    CUDA_CHECK(cudaMemcpy(tab_d.p, h_ptrs.data(), n_pg * sizeof(bf16*), cudaMemcpyHostToDevice));
    const int QN = 16;
    std::vector<bf16> q_h(QN * 32 * 128);
    for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = __float2bfloat16_rn(((int)((i * 29 + 7) % 19) - 9) * 0.08f);
    hive::DevBuf q_d(q_h.size() * 2), o_tc(q_h.size() * 2), o_ref(q_h.size() * 2);
    hive::DevBuf sp_d(attn_split_bytes(QN, 32, 128, 32));
    CUDA_CHECK(cudaMemcpy(q_d.p, q_h.data(), q_h.size() * 2, cudaMemcpyHostToDevice));
    AttnSeq sq_all{tab_d.as<const bf16*>(), 0, QN, n_tok - QN};
    hive::DevBuf sq_d(sizeof(AttnSeq));
    CUDA_CHECK(cudaMemcpy(sq_d.p, &sq_all, sizeof(AttnSeq), cudaMemcpyHostToDevice));
    const float sc = 3.87f / sqrtf(128.f);

    // Reference: 16 separate M=1 calls using attn_decode_gqa16_splitk_k (each writing its own row qi!)
    for (int qi = 0; qi < QN; ++qi) {
      AttnSeq sq1{tab_d.as<const bf16*>(), 0, 1, n_tok - QN + qi};
      CUDA_CHECK(cudaMemcpy(sq_d.p, &sq1, sizeof(AttnSeq), cudaMemcpyHostToDevice));
      attn_paged_bf16(q_d.as<bf16>() + (size_t)qi * 32 * 128, o_ref.as<bf16>() + (size_t)qi * 32 * 128,
                      1, 32, lay, 0, sq_d.as<AttnSeq>(), 1, 1, n_tok, sc, 0, sp_d.as<float>(), st, 4);
    }
    CUDA_CHECK(cudaMemcpy(sq_d.p, &sq_all, sizeof(AttnSeq), cudaMemcpyHostToDevice));
    for (int nsp : {1, 4, 16}) {
      attn_paged_bf16(q_d.as<bf16>(), o_tc.as<bf16>(), QN, 32, lay, 0, sq_d.as<AttnSeq>(), 1, QN, n_tok, sc, 0, sp_d.as<float>(), st, nsp);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<bf16> h_ref(q_h.size()), h_tc(q_h.size());
      CUDA_CHECK(cudaMemcpy(h_ref.data(), o_ref.p, q_h.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_tc.data(), o_tc.p, q_h.size() * 2, cudaMemcpyDeviceToHost));
      float mx = 0.f;
      int bad_q = -1;
      for (size_t i = 0; i < h_ref.size(); ++i) {
        float d = fabsf(__bfloat162float(h_ref[i]) - __bfloat162float(h_tc[i]));
        if (d > mx) { mx = d; bad_q = (int)(i / (32 * 128)); }
      }
      printf("UNIT attn_verify_tc(4K, nsp=%2d): max_diff=%.5f (at q=%d)\n", nsp, mx, bad_q);
    }

    // 100K latency test (reuse pages modulo n_pg)
    const int K100 = 100000;
    const int n_pg100 = (K100 + kPage - 1) / kPage;
    std::vector<const bf16*> h_p100(n_pg100);
    for (int p = 0; p < n_pg100; ++p) h_p100[p] = h_ptrs[p % n_pg];
    hive::DevBuf tab100(n_pg100 * sizeof(bf16*));
    CUDA_CHECK(cudaMemcpy(tab100.p, h_p100.data(), n_pg100 * sizeof(bf16*), cudaMemcpyHostToDevice));
    AttnSeq sq100{tab100.as<const bf16*>(), 0, QN, K100 - QN};
    CUDA_CHECK(cudaMemcpy(sq_d.p, &sq100, sizeof(AttnSeq), cudaMemcpyHostToDevice));
    bench("attn_verify_tc 100K 1L (nsp=32)", (size_t)K100 * 2 * 2 * 128 * 2, [&]() {
      attn_paged_bf16(q_d.as<bf16>(), o_tc.as<bf16>(), QN, 32, lay, 0, sq_d.as<AttnSeq>(), 1, QN, K100, sc, 0, sp_d.as<float>(), st, 32);
    });
  }

  // R5 unit checks: nostall32 (M=27, 32), fused add_postnorm_quant_nvfp4 (rm & swz), fused add_postnorm_quant_mxfp8
  {
    using namespace hive::glimmer::k;
    const int M32 = 32;
    std::vector<bf16> hx32((size_t)M32 * K);
    for (size_t i = 0; i < hx32.size(); ++i) hx32[i] = __float2bfloat16_rn(((int)((i * 13 + 5) % 23) - 11) * 0.06f);
    hive::DevBuf dx32(hx32.size() * 2), xq32((size_t)M32 * (K / 2)), xs32((size_t)M32 * (K / 16));
    CUDA_CHECK(cudaMemcpy(dx32.p, hx32.data(), hx32.size() * 2, cudaMemcpyHostToDevice));
    for (int m_test : {27, 32}) {
      hive::q27::lowp::quant_nvfp4_rm(dx32.as<bf16>(), K, m_test, K, 10.f, xq32.as<uint8_t>(), xs32.as<uint8_t>(), st);
      hive::DevBuf y_ns((size_t)m_test * N * 2), y_r0((size_t)m_test * N * 2);
      nvfp4_w4a4_nostall(xq32.as<uint8_t>(), xs32.as<uint8_t>(), m_test, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_ns.as<bf16>(), N, st);
      // Compare top 16 rows + bottom (m_test-16) rows against nostall16 (M<=16)
      nvfp4_w4a4_nostall(xq32.as<uint8_t>(), xs32.as<uint8_t>(), 16, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_r0.as<bf16>(), N, st);
      nvfp4_w4a4_nostall(xq32.as<uint8_t>() + (size_t)16 * (K / 2), xs32.as<uint8_t>() + (size_t)16 * (K / 16),
                         m_test - 16, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_r0.as<bf16>() + (size_t)16 * N, N, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<uint16_t> h_ns((size_t)m_test * N), h_r0((size_t)m_test * N);
      CUDA_CHECK(cudaMemcpy(h_ns.data(), y_ns.p, h_ns.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_r0.data(), y_r0.p, h_r0.size() * 2, cudaMemcpyDeviceToHost));
      size_t mismatches = 0;
      for (size_t i = 0; i < h_ns.size(); ++i) if (h_ns[i] != h_r0[i]) ++mismatches;
      printf("UNIT nostall32<2,4>(M=%d, N=%d) vs 2x nostall16: bit_mismatches=%zu\n", m_test, N, mismatches);
      if (mismatches != 0) return 1;
      // Also verify <4,2> (N >= 16384) bitwise parity
      const int N16K = 16384;
      hive::DevBuf y_ns2((size_t)m_test * N16K * 2), y_r02((size_t)m_test * N16K * 2);
      nvfp4_w4a4_nostall(xq32.as<uint8_t>(), xs32.as<uint8_t>(), m_test, dlw.as<uint8_t>(), dls.as<uint8_t>(), N16K, K, 0.01f, y_ns2.as<bf16>(), N16K, st);
      nvfp4_w4a4_nostall(xq32.as<uint8_t>(), xs32.as<uint8_t>(), 16, dlw.as<uint8_t>(), dls.as<uint8_t>(), N16K, K, 0.01f, y_r02.as<bf16>(), N16K, st);
      nvfp4_w4a4_nostall(xq32.as<uint8_t>() + (size_t)16 * (K / 2), xs32.as<uint8_t>() + (size_t)16 * (K / 16),
                         m_test - 16, dlw.as<uint8_t>(), dls.as<uint8_t>(), N16K, K, 0.01f, y_r02.as<bf16>() + (size_t)16 * N16K, N16K, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<uint16_t> h_ns2((size_t)m_test * N16K), h_r02((size_t)m_test * N16K);
      CUDA_CHECK(cudaMemcpy(h_ns2.data(), y_ns2.p, h_ns2.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_r02.data(), y_r02.p, h_r02.size() * 2, cudaMemcpyDeviceToHost));
      size_t mis2 = 0;
      for (size_t i = 0; i < h_ns2.size(); ++i) if (h_ns2[i] != h_r02[i]) ++mis2;
      printf("UNIT nostall32<4,2>(M=%d, N=%d) vs 2x nostall16: bit_mismatches=%zu\n", m_test, N16K, mis2);
      if (mis2 != 0) return 1;
    }

    // Fused add_postnorm_quant_nvfp4 (rm & swz) bitwise parity
    const int MP = 29, MP_PAD = 64;
    std::vector<bf16> hh((size_t)MP * K), hy((size_t)MP * K), hpw(K), hnw(K);
    for (size_t i = 0; i < hh.size(); ++i) {
      hh[i] = __float2bfloat16_rn(((int)((i * 7 + 3) % 19) - 9) * 0.09f);
      hy[i] = __float2bfloat16_rn(((int)((i * 11 + 1) % 17) - 8) * 0.07f);
    }
    for (int i = 0; i < K; ++i) {
      hpw[i] = __float2bfloat16_rn(0.8f + (i % 13) * 0.03f);
      hnw[i] = __float2bfloat16_rn(0.9f + (i % 11) * 0.02f);
    }
    hive::DevBuf dh1(hh.size() * 2), dh2(hh.size() * 2), dy(hy.size() * 2), dpw(K * 2), dnw(K * 2), dhn(hh.size() * 2);
    CUDA_CHECK(cudaMemcpy(dh1.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh2.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy.p, hy.data(), hy.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpw.p, hpw.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnw.p, hnw.data(), K * 2, cudaMemcpyHostToDevice));

    hive::DevBuf q_ref((size_t)MP_PAD * (K / 2)), s_ref(hive::q27::lowp::swz_bytes(MP_PAD, K));
    hive::DevBuf q_fus((size_t)MP_PAD * (K / 2)), s_fus(hive::q27::lowp::swz_bytes(MP_PAD, K));
    // RM parity
    add_postnorm(dh1.as<bf16>(), dy.as<bf16>(), K, dpw.as<bf16>(), MP, K, 1e-6f, st, dnw.as<bf16>(), 1e-6f, dhn.as<bf16>(), K);
    hive::q27::lowp::quant_nvfp4_rm(dhn.as<bf16>(), K, MP, K, 12.5f, q_ref.as<uint8_t>(), s_ref.as<uint8_t>(), st);
    add_postnorm_quant_nvfp4(dh2.as<bf16>(), dy.as<bf16>(), K, dpw.as<bf16>(), MP, MP, K, 1e-6f, dnw.as<bf16>(), 1e-6f, 12.5f,
                             q_fus.as<uint8_t>(), s_fus.as<uint8_t>(), false, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<uint8_t> hq1((size_t)MP * (K / 2)), hq2((size_t)MP * (K / 2)), hs1((size_t)MP * (K / 16)), hs2((size_t)MP * (K / 16));
    CUDA_CHECK(cudaMemcpy(hq1.data(), q_ref.p, hq1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq2.data(), q_fus.p, hq2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), s_ref.p, hs1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs2.data(), s_fus.p, hs2.size(), cudaMemcpyDeviceToHost));
    if (hq1 != hq2 || hs1 != hs2) { printf("FAIL add_postnorm_quant_nvfp4 RM mismatch!\n"); return 1; }
    printf("UNIT add_postnorm_quant_nvfp4(RM, M=%d): 100%% BIT-IDENTICAL\n", MP);

    // SWZ parity
    CUDA_CHECK(cudaMemcpy(dh1.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh2.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemsetAsync(s_ref.p, 0, s_ref.n, st));
    CUDA_CHECK(cudaMemsetAsync(s_fus.p, 0, s_fus.n, st));
    add_postnorm(dh1.as<bf16>(), dy.as<bf16>(), K, dpw.as<bf16>(), MP, K, 1e-6f, st, dnw.as<bf16>(), 1e-6f, dhn.as<bf16>(), K);
    quant_nvfp4_swz_fast(dhn.as<bf16>(), K, MP, MP_PAD, K, 12.5f, q_ref.as<uint8_t>(), s_ref.as<uint8_t>(), st);
    add_postnorm_quant_nvfp4(dh2.as<bf16>(), dy.as<bf16>(), K, dpw.as<bf16>(), MP, MP_PAD, K, 1e-6f, dnw.as<bf16>(), 1e-6f, 12.5f,
                             q_fus.as<uint8_t>(), s_fus.as<uint8_t>(), true, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    hq1.resize(q_ref.n); hq2.resize(q_fus.n); hs1.resize(s_ref.n); hs2.resize(s_fus.n);
    CUDA_CHECK(cudaMemcpy(hq1.data(), q_ref.p, q_ref.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq2.data(), q_fus.p, q_fus.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), s_ref.p, s_ref.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs2.data(), s_fus.p, s_fus.n, cudaMemcpyDeviceToHost));
    if (hq1 != hq2 || hs1 != hs2) { printf("FAIL add_postnorm_quant_nvfp4 SWZ mismatch!\n"); return 1; }
    printf("UNIT add_postnorm_quant_nvfp4(SWZ, M=%d->%d): 100%% BIT-IDENTICAL\n", MP, MP_PAD);

    // MXFP8 parity (M=131, M_pad=144)
    const int MMX = 131, MMX_PAD = 144;
    std::vector<bf16> hh_m((size_t)MMX * K), hy_m((size_t)MMX * K);
    for (size_t i = 0; i < hh_m.size(); ++i) {
      hh_m[i] = __float2bfloat16_rn(((int)((i * 5 + 2) % 21) - 10) * 0.08f);
      hy_m[i] = __float2bfloat16_rn(((int)((i * 9 + 4) % 15) - 7) * 0.05f);
    }
    hive::DevBuf dhm1(hh_m.size() * 2), dhm2(hh_m.size() * 2), dym(hy_m.size() * 2), dhnm(hh_m.size() * 2);
    CUDA_CHECK(cudaMemcpy(dhm1.p, hh_m.data(), hh_m.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dhm2.p, hh_m.data(), hh_m.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dym.p, hy_m.data(), hy_m.size() * 2, cudaMemcpyHostToDevice));
    hive::DevBuf mxq1((size_t)MMX_PAD * K), mxs1(mxfp8_swz_bytes(MMX_PAD, K));
    hive::DevBuf mxq2((size_t)MMX_PAD * K), mxs2(mxfp8_swz_bytes(MMX_PAD, K));
    add_postnorm(dhm1.as<bf16>(), dym.as<bf16>(), K, dpw.as<bf16>(), MMX, K, 1e-6f, st, dnw.as<bf16>(), 1e-6f, dhnm.as<bf16>(), K);
    act_quant_mxfp8_swz(dhnm.as<bf16>(), MMX, MMX_PAD, K, mxq1.as<uint8_t>(), mxs1.as<uint8_t>(), st);
    add_postnorm_quant_mxfp8(dhm2.as<bf16>(), dym.as<bf16>(), K, dpw.as<bf16>(), MMX, MMX_PAD, K, 1e-6f, dnw.as<bf16>(), 1e-6f,
                             mxq2.as<uint8_t>(), mxs2.as<uint8_t>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    hq1.resize(mxq1.n); hq2.resize(mxq2.n); hs1.resize(mxs1.n); hs2.resize(mxs2.n);
    CUDA_CHECK(cudaMemcpy(hq1.data(), mxq1.p, mxq1.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq2.data(), mxq2.p, mxq2.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), mxs1.p, mxs1.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs2.data(), mxs2.p, mxs2.n, cudaMemcpyDeviceToHost));
    if (hq1 != hq2 || hs1 != hs2) { printf("FAIL add_postnorm_quant_mxfp8 mismatch!\n"); return 1; }
    printf("UNIT add_postnorm_quant_mxfp8(M=%d->%d): 100%% BIT-IDENTICAL\n", MMX, MMX_PAD);

    // Benchmark R5 M=32 shapes: nostall32 vs cuBLASLt M_pad=64/32 + lm_head(262144) M=32
    const int V262 = 262144, KI = 19968;
    hive::DevBuf dw262((size_t)V262 * (K / 2)), ds262((size_t)V262 * (K / 16)), dy262((size_t)32 * V262 * 4);
    hive::DevBuf dxf32((size_t)32 * K * 2);
    hive::DevBuf dxq64((size_t)64 * (KI / 2)), dxs64(hive::q27::lowp::swz_bytes(64, KI)), dmy64((size_t)64 * NGU * 2);
    hive::DevBuf dw_dn((size_t)K * (KI / 2)), ds_dn((size_t)K * (KI / 16)), dswz_dn(hive::q27::lowp::swz_bytes(K, KI)), dy_dn((size_t)32 * K * 2);
    Nvfp4Mat lm262{dw262.as<uint8_t>(), ds262.as<uint8_t>(), nullptr, V262, K, 0.01f, 0.f, 1};
    bench("R5 mlp_gu(39936) nostall32 M=32", (size_t)NGU * K * 9 / 16, [&]() {
      nvfp4_w4a4_nostall(dxq64.as<uint8_t>(), dxs64.as<uint8_t>(), 32, dlw.as<uint8_t>(), dls.as<uint8_t>(), NGU, K, 0.01f, dmy64.as<bf16>(), NGU, st);
    });
    bench("R4 mlp_gu(39936) cuBLASLt M=64", (size_t)NGU * K * 9 / 16, [&]() {
      lt.nvfp4_bf16(dxq64.as<uint8_t>(), dxs64.as<uint8_t>(), dlw.as<uint8_t>(), dlswz.as<uint8_t>(), 64, NGU, K, 0.01f, dmy64.as<bf16>(), NGU);
    });
    bench("R5 mlp_down(6656x19968) nostall32 M=32", (size_t)K * KI * 9 / 16, [&]() {
      nvfp4_w4a4_nostall(dxq64.as<uint8_t>(), dxs64.as<uint8_t>(), 32, dw_dn.as<uint8_t>(), ds_dn.as<uint8_t>(), K, KI, 0.01f, dy_dn.as<bf16>(), K, st);
    });
    bench("R4 mlp_down(6656x19968) cuBLASLt M=32", (size_t)K * KI * 9 / 16, [&]() {
      lt.nvfp4_bf16(dxq64.as<uint8_t>(), dxs64.as<uint8_t>(), dw_dn.as<uint8_t>(), dswz_dn.as<uint8_t>(), 32, K, KI, 0.01f, dy_dn.as<bf16>(), K);
    });
    hive::DevBuf dy_dn64((size_t)64 * K * 2);
    bench("R6 mlp_down(6656x19968) cuBLASLt M=48", (size_t)K * KI * 9 / 16, [&]() {
      lt.nvfp4_bf16(dxq64.as<uint8_t>(), dxs64.as<uint8_t>(), dw_dn.as<uint8_t>(), dswz_dn.as<uint8_t>(), 48, K, KI, 0.01f, dy_dn64.as<bf16>(), K);
    });
    bench("R6 mlp_down(6656x19968) cuBLASLt M=64", (size_t)K * KI * 9 / 16, [&]() {
      lt.nvfp4_bf16(dxq64.as<uint8_t>(), dxs64.as<uint8_t>(), dw_dn.as<uint8_t>(), dswz_dn.as<uint8_t>(), 64, K, KI, 0.01f, dy_dn64.as<bf16>(), K);
    });
    bench("R5 lm_head(262144) cpasync<2,4,2> M=32", (size_t)V262 * K * 9 / 16, [&]() {
      nvfp4_w4a16_gemv(lm262, dx32.as<bf16>(), K, 32, nullptr, dy262.as<float>(), V262, st, 1.f, 0.f, dxf32.p);
    });

    // Cold-L2 8-layer cycling benchmark (>260 MB > 96 MB L2) for qkvg (8704x6656) & o_proj (6656x4096) at M=24, 32, 48
    {
      constexpr int NL = 8;
      const int NQ = 8704, NO = 6656, KO = 4096;
      const size_t q_wb = (size_t)NQ * (K / 2), q_sb = (size_t)NQ * (K / 16);
      const size_t o_wb = (size_t)NO * (KO / 2), o_sb = (size_t)NO * (KO / 16);
      hive::DevBuf dqw(NL * q_wb), dqs(NL * q_sb), dow(NL * o_wb), dos(NL * o_sb);
      CUDA_CHECK(cudaMemsetAsync(dqw.p, 0x35, dqw.n, st));
      CUDA_CHECK(cudaMemsetAsync(dqs.p, 0x38, dqs.n, st));
      CUDA_CHECK(cudaMemsetAsync(dow.p, 0x27, dow.n, st));
      CUDA_CHECK(cudaMemsetAsync(dos.p, 0x38, dos.n, st));
      hive::DevBuf dx64((size_t)64 * K * 2), dxf64((size_t)64 * K * 2), dyq((size_t)64 * NQ * 2), dyo((size_t)64 * NO * 2);
      CUDA_CHECK(cudaMemsetAsync(dx64.p, 0x3C, dx64.n, st));
      CUDA_CHECK(cudaMemsetAsync(dxf64.p, 0x3C, dxf64.n, st));
      // Parity check M=27 and M=41 vs reference mode
      Nvfp4Mat qm0{dqw.as<uint8_t>(), dqs.as<uint8_t>(), nullptr, NQ, K, 0.01f, 0.f, 1};
      nvfp4_w4a16_gemv(qm0, dx64.as<bf16>(), K, 27, dyq.as<bf16>(), nullptr, NQ, st, 1.f, 0.f, nullptr);
      std::vector<bf16> href(27 * NQ), hgot(27 * NQ);
      CUDA_CHECK(cudaMemcpy(href.data(), dyq.p, href.size() * 2, cudaMemcpyDeviceToHost));
      nvfp4_w4a16_gemv(qm0, dx64.as<bf16>(), K, 27, dyq.as<bf16>(), nullptr, NQ, st, 1.f, 0.f, dxf64.p, false);
      CUDA_CHECK(cudaMemcpy(hgot.data(), dyq.p, hgot.size() * 2, cudaMemcpyDeviceToHost));
      float mdiff = 0.f;
      for (size_t i = 0; i < href.size(); ++i) mdiff = std::max(mdiff, std::fabs(__bfloat162float(href[i]) - __bfloat162float(hgot[i])));
      printf("UNIT qkvg(8704x6656) M=27 parity max_diff=%.6f\n", mdiff);
      if (mdiff > 1e-2f) return 1;

      int idx_q = 0, idx_o = 0;
      for (int m_test : {24, 32, 48}) {
        char lbl_q[96], lbl_o[96];
        std::snprintf(lbl_q, sizeof(lbl_q), "COLD-L2 qkvg(8704x6656) M=%d (x_f16_ready)", m_test);
        std::snprintf(lbl_o, sizeof(lbl_o), "COLD-L2 o_proj(6656x4096) M=%d (x_f16_ready)", m_test);
        bench(lbl_q, (size_t)NQ * K * 9 / 16, [&]() {
          const int l = (idx_q++) & (NL - 1);
          Nvfp4Mat qm{dqw.as<uint8_t>() + l * q_wb, dqs.as<uint8_t>() + l * q_sb, nullptr, NQ, K, 0.01f, 0.f, 1};
          nvfp4_w4a16_gemv(qm, dx64.as<bf16>(), K, m_test, dyq.as<bf16>(), nullptr, NQ, st, 1.f, 0.f, dxf64.p, true);
        });
        bench(lbl_o, (size_t)NO * KO * 9 / 16, [&]() {
          const int l = (idx_o++) & (NL - 1);
          Nvfp4Mat om{dow.as<uint8_t>() + l * o_wb, dos.as<uint8_t>() + l * o_sb, nullptr, NO, KO, 0.01f, 0.f, 1};
          nvfp4_w4a16_gemv(om, dx64.as<bf16>(), KO, m_test, dyo.as<bf16>(), nullptr, NO, st, 1.f, 0.f, dxf64.p, true);
        });
      }
    }
    // Verify W4A4 nostall16 (4-shuffle butterfly transpose) vs q27::lowp::nvfp4_gemm_rows exact parity
    {
      hive::DevBuf dxq_u((size_t)M * (K / 2)), dxs_u((size_t)M * (K / 16));
      hive::DevBuf y_q27((size_t)M * N * 2), y_ns16((size_t)M * N * 2);
      hive::q27::lowp::quant_nvfp4_rm(dx.as<__nv_bfloat16>(), K, M, K, 10.f, dxq_u.as<uint8_t>(), dxs_u.as<uint8_t>(), st);
      hive::q27::lowp::nvfp4_gemm_rows(dxq_u.as<uint8_t>(), dxs_u.as<uint8_t>(), M, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_q27.as<__nv_bfloat16>(), nullptr, N, st);
      nvfp4_w4a4_nostall(dxq_u.as<uint8_t>(), dxs_u.as<uint8_t>(), M, dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, 0.01f, y_ns16.as<__nv_bfloat16>(), N, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<__nv_bfloat16> hq27((size_t)M * N), hns16((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(hq27.data(), y_q27.p, hq27.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hns16.data(), y_ns16.p, hns16.size() * 2, cudaMemcpyDeviceToHost));
      float dns = 0.f;
      for (size_t i = 0; i < hq27.size(); ++i) dns = std::max(dns, fabsf(__bfloat162float(hq27[i]) - __bfloat162float(hns16[i])));
      printf("UNIT w4a4 butterfly nostall16 parity: max_diff(q27, nostall16)=%.6f\n", dns);
      if (dns > 2e-2f) return 1;
    }

    // Verify packed 5-list logit masking (multi-row & uniform zero-H2D) vs 5x mask_logits_f32
    {
      const int VM = 202048, RM = 16;
      std::vector<float> h_base((size_t)RM * VM);
      for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = ((int)(i % 31) - 15) * 0.25f;
      std::vector<int32_t> lists[5];
      for (int id = 0; id < 4096; id += 3) lists[0].push_back(id * 37 % VM);
      for (int id = 0; id < 2048; id += 2) lists[1].push_back((id * 37 + 1) % VM);
      for (int id = 0; id < 1500; ++id) lists[2].push_back((id * 37) % VM);  // overlaps with slot 0!
      for (int id = 0; id < 512; ++id) lists[3].push_back((id * 111 + 7) % VM);
      for (int id = 0; id < 256; ++id) lists[4].push_back((id * 37) % VM);  // overlaps with slots 0 & 2!
      // Deduplicate each individual list and build packed deduplicated (5-bit mask << 24 | id)
      std::vector<std::pair<int32_t, uint32_t>> raw;
      for (int s = 0; s < 5; ++s) {
        std::sort(lists[s].begin(), lists[s].end());
        lists[s].erase(std::unique(lists[s].begin(), lists[s].end()), lists[s].end());
        for (int32_t id : lists[s]) raw.push_back({id, 1u << s});
      }
      std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      std::vector<uint32_t> packed;
      for (const auto& [id, bit] : raw) {
        if (!packed.empty() && (int32_t)(packed.back() & 0x00FFFFFFu) == id) packed.back() |= (bit << 24);
        else packed.push_back((bit << 24) | (uint32_t)id);
      }
      hive::DevBuf lg_ref(h_base.size() * 4), lg_pk(h_base.size() * 4), lg_uni(h_base.size() * 4);
      hive::DevBuf pk_d(packed.size() * 4), pen_d((size_t)RM * 5 * 4);
      CUDA_CHECK(cudaMemcpy(pk_d.p, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice));
      hive::DevBuf list_d[5];
      for (int s = 0; s < 5; ++s) {
        list_d[s].alloc(lists[s].size() * 4);
        CUDA_CHECK(cudaMemcpy(list_d[s].p, lists[s].data(), lists[s].size() * 4, cudaMemcpyHostToDevice));
      }
      // Case A: non-uniform rows (penalties layout [5, RM], including all-zero rows for CTA early-exit)
      std::vector<float> pens((size_t)5 * RM, 0.f);
      for (int r = 0; r < RM; ++r) {
        if (r == 3 || r == 11) continue;  // all-zero early-exit rows
        for (int s = 0; s < 5; ++s) pens[(size_t)s * RM + r] = ((r + s) % 3 == 0) ? 0.f : (-0.5f * (float)(s + 1) - 0.1f * (float)r);
      }
      CUDA_CHECK(cudaMemcpy(lg_ref.p, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(lg_pk.p, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(pen_d.p, pens.data(), pens.size() * 4, cudaMemcpyHostToDevice));
      for (int s = 0; s < 5; ++s) {
        mask_logits_f32(lg_ref.as<float>(), RM, VM, pen_d.as<float>() + (size_t)s * RM,
                        list_d[s].as<int32_t>(), (int)lists[s].size(), st);
      }
      mask_logits_packed_f32(lg_pk.as<float>(), RM, VM, pen_d.as<float>(), pk_d.as<uint32_t>(), (int)packed.size(), 0x1Fu, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> o_ref(h_base.size()), o_pk(h_base.size()), o_uni(h_base.size());
      CUDA_CHECK(cudaMemcpy(o_ref.data(), lg_ref.p, h_base.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(o_pk.data(), lg_pk.p, h_base.size() * 4, cudaMemcpyDeviceToHost));
      float d_pk = 0.f;
      for (size_t i = 0; i < o_ref.size(); ++i) d_pk = std::max(d_pk, fabsf(o_ref[i] - o_pk[i]));
      printf("UNIT mask_logits_packed_f32(RM=%d, packed=%zu): max_diff=%.7f\n", RM, packed.size(), d_pk);
      if (d_pk > 1e-5f) return 1;

      // Case B: uniform rows (zero-H2D mask_logits_packed_uniform_f32 must be 0-ULP bit-identical to packed)
      const float up[5] = {-1.25f, 0.f, -2.5f, -0.75f, -3.0f};
      for (int s = 0; s < 5; ++s) for (int r = 0; r < RM; ++r) pens[(size_t)s * RM + r] = up[s];
      CUDA_CHECK(cudaMemcpy(lg_pk.p, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(lg_uni.p, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(pen_d.p, pens.data(), pens.size() * 4, cudaMemcpyHostToDevice));
      const uint32_t uni_mask = (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4);
      mask_logits_packed_f32(lg_pk.as<float>(), RM, VM, pen_d.as<float>(), pk_d.as<uint32_t>(), (int)packed.size(), uni_mask, st);
      mask_logits_packed_uniform_f32(lg_uni.as<float>(), RM, VM, up[0], up[1], up[2], up[3], up[4],
                                     pk_d.as<uint32_t>(), (int)packed.size(), uni_mask, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(o_pk.data(), lg_pk.p, h_base.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(o_uni.data(), lg_uni.p, h_base.size() * 4, cudaMemcpyDeviceToHost));
      if (o_pk != o_uni) { printf("FAIL mask_logits_packed_uniform_f32 mismatch!\n"); return 1; }
      printf("UNIT mask_logits_packed_uniform_f32: 100%% BIT-IDENTICAL\n");

      // Batched sequence penalties parity (0-ULP bit-identical vs per-span apply_seq_penalties_f32)
      const int RB = 8;
      std::vector<int32_t> h_tids = {5, 19, 1024, 50000, 17, 77, 128, 88888, 199999, 42};
      std::vector<float> h_deltas = {-0.75f, -1.0f, -1.5f, -0.5f, -0.6f, -0.4f, -0.8f, -1.2f, -0.3f, -0.9f};
      std::vector<SeqPenSpan> h_sp = {
          {0, 3, 0, 4},
          {3, 5, 4, 0},
          {5, 8, 4, 6},
      };
      hive::DevBuf b_ref((size_t)RB * VM * 4), b_bat((size_t)RB * VM * 4);
      hive::DevBuf d_tids(h_tids.size() * 4), d_deltas(h_deltas.size() * 4), d_sp(h_sp.size() * sizeof(SeqPenSpan));
      CUDA_CHECK(cudaMemcpy(b_ref.p, h_base.data(), (size_t)RB * VM * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(b_bat.p, h_base.data(), (size_t)RB * VM * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_tids.p, h_tids.data(), h_tids.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_deltas.p, h_deltas.data(), h_deltas.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_sp.p, h_sp.data(), h_sp.size() * sizeof(SeqPenSpan), cudaMemcpyHostToDevice));
      for (const auto& sp : h_sp) {
        if (sp.count > 0) {
          apply_seq_penalties_f32(b_ref.as<float>(), VM, sp.row_begin, sp.row_end,
                                  d_tids.as<int32_t>() + sp.off, d_deltas.as<float>() + sp.off, sp.count, st);
        }
      }
      apply_seq_penalties_batch_f32(b_bat.as<float>(), VM, d_sp.as<SeqPenSpan>(), (int)h_sp.size(),
                                    6, 3, d_tids.as<int32_t>(), d_deltas.as<float>(), st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> hr((size_t)RB * VM), hb((size_t)RB * VM);
      CUDA_CHECK(cudaMemcpy(hr.data(), b_ref.p, hr.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hb.data(), b_bat.p, hb.size() * 4, cudaMemcpyDeviceToHost));
      if (hr != hb) { printf("FAIL apply_seq_penalties_batch_f32 mismatch!\n"); return 1; }
      printf("UNIT apply_seq_penalties_batch_f32: 100%% BIT-IDENTICAL\n");
    }

    // Verify single-pass rmsnorm_reg16 & embed_nvfp4_reg16 (normalized & unnormalized) vs CPU reference
    {
      std::vector<bf16> h_out_rn((size_t)M * K);
      hive::DevBuf d_rn((size_t)M * K * 2);
      rmsnorm(dx.as<bf16>(), K, dpw.as<bf16>(), M, K, 1e-6f, d_rn.as<bf16>(), K, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaMemcpy(h_out_rn.data(), d_rn.p, h_out_rn.size() * 2, cudaMemcpyDeviceToHost));
      float max_rn = 0.f;
      for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int c = 0; c < K; ++c) {
          const float v = __bfloat162float(hx[(size_t)m * K + c]);
          sq += (double)v * v;
        }
        const float rs = 1.f / sqrtf((float)(sq / (double)K) + 1e-6f);
        for (int c = 0; c < K; ++c) {
          const float ref = __bfloat162float(__float2bfloat16_rn(__bfloat162float(hx[(size_t)m * K + c]) * rs * __bfloat162float(hpw[c])));
          max_rn = std::max(max_rn, fabsf(ref - __bfloat162float(h_out_rn[(size_t)m * K + c])));
        }
      }
      printf("UNIT rmsnorm_reg16(M=%d, K=%d): max_diff=%.5f\n", M, K, max_rn);
      if (max_rn > 2e-2f) return 1;

      // embed_nvfp4_reg16 vs dequant + CPU rmsnorm
      std::vector<int32_t> eids(M);
      for (int m = 0; m < M; ++m) eids[m] = (m * 73 + 5) % N;
      hive::DevBuf d_eids(M * 4), d_emb((size_t)M * K * 2);
      CUDA_CHECK(cudaMemcpy(d_eids.p, eids.data(), M * 4, cudaMemcpyHostToDevice));
      std::vector<bf16> h_deq((size_t)N * K), h_emb((size_t)M * K);
      CUDA_CHECK(cudaMemcpy(h_deq.data(), ddeq.p, h_deq.size() * 2, cudaMemcpyDeviceToHost));
      for (bool norm_e : {false, true}) {
        embed_nvfp4(mat, d_eids.as<int32_t>(), M, norm_e, 1e-6f, d_emb.as<bf16>(), K, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(h_emb.data(), d_emb.p, h_emb.size() * 2, cudaMemcpyDeviceToHost));
        float max_e = 0.f;
        for (int m = 0; m < M; ++m) {
          const int id = eids[m];
          float rs = 1.f;
          if (norm_e) {
            double sq = 0.0;
            for (int c = 0; c < K; ++c) {
              const float v = __bfloat162float(h_deq[(size_t)id * K + c]);
              sq += (double)v * v;
            }
            rs = 1.f / sqrtf((float)(sq / (double)K) + 1e-6f);
          }
          for (int c = 0; c < K; ++c) {
            const float ref = __bfloat162float(__float2bfloat16_rn(__bfloat162float(h_deq[(size_t)id * K + c]) * rs));
            max_e = std::max(max_e, fabsf(ref - __bfloat162float(h_emb[(size_t)m * K + c])));
          }
        }
        printf("UNIT embed_nvfp4_reg16(norm=%d): max_diff=%.5f\n", (int)norm_e, max_e);
        if (max_e > 2e-2f) return 1;
      }
    }

    // Verify M=1 GQA-16 double-buffered decode + fused n_splits==1 gate + smem-weight Split-K reduce
    {
      const KvLayout lay{1, 2, 128};
      const int n_tok = 513;  // tests full K_TILE=16 loops + partial tail
      const int n_pg = (n_tok + kPage - 1) / kPage;
      std::vector<hive::DevBuf> pgs(n_pg);
      std::vector<const bf16*> h_ptrs(n_pg);
      std::vector<bf16> kv_h(lay.page_bytes() / 2);
      for (int p = 0; p < n_pg; ++p) {
        for (size_t i = 0; i < kv_h.size(); ++i) kv_h[i] = __float2bfloat16_rn(((int)((p * 97 + i * 13) % 21) - 10) * 0.07f);
        pgs[p].alloc(lay.page_bytes());
        CUDA_CHECK(cudaMemcpy(pgs[p].p, kv_h.data(), lay.page_bytes(), cudaMemcpyHostToDevice));
        h_ptrs[p] = pgs[p].as<bf16>();
      }
      hive::DevBuf tab_d(n_pg * sizeof(bf16*));
      CUDA_CHECK(cudaMemcpy(tab_d.p, h_ptrs.data(), n_pg * sizeof(bf16*), cudaMemcpyHostToDevice));
      std::vector<bf16> q1_h(32 * 128), g1_h(32 * 128);
      for (size_t i = 0; i < q1_h.size(); ++i) {
        q1_h[i] = __float2bfloat16_rn(((int)((i * 19 + 3) % 17) - 8) * 0.09f);
        g1_h[i] = __float2bfloat16_rn(((int)((i * 23 + 5) % 19) - 9) * 0.12f);
      }
      hive::DevBuf q1_d(q1_h.size() * 2), g1_d(g1_h.size() * 2), o_ref(q1_h.size() * 2), o_f1(q1_h.size() * 2), o_sp(q1_h.size() * 2);
      hive::DevBuf sp_d(attn_split_bytes(1, 32, 128, 32));
      CUDA_CHECK(cudaMemcpy(q1_d.p, q1_h.data(), q1_h.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(g1_d.p, g1_h.data(), g1_h.size() * 2, cudaMemcpyHostToDevice));
      AttnSeq sq1{tab_d.as<const bf16*>(), 0, 1, n_tok - 1};
      hive::DevBuf sq_d(sizeof(AttnSeq));
      CUDA_CHECK(cudaMemcpy(sq_d.p, &sq1, sizeof(AttnSeq), cudaMemcpyHostToDevice));
      const float sc = 3.87f / sqrtf(128.f);

      // Reference: n_splits=1 unfused + mul_sigmoid_gate_strided
      attn_paged_bf16(q1_d.as<bf16>(), o_ref.as<bf16>(), 1, 32, lay, 0, sq_d.as<AttnSeq>(), 1, 1, n_tok, sc, 0, sp_d.as<float>(), st, 1);
      mul_sigmoid_gate_strided(o_ref.as<bf16>(), g1_d.as<bf16>(), 1, 4096, 4096, st);

      // Fused n_splits=1 gate
      bool gf1 = false;
      attn_paged_bf16(q1_d.as<bf16>(), o_f1.as<bf16>(), 1, 32, lay, 0, sq_d.as<AttnSeq>(), 1, 1, n_tok, sc, 0, sp_d.as<float>(), st, 1,
                      0, g1_d.as<bf16>(), 4096, nullptr, 0, &gf1);
      // Fused n_splits=23 smem reduce + gate
      bool gf23 = false;
      attn_paged_bf16(q1_d.as<bf16>(), o_sp.as<bf16>(), 1, 32, lay, 0, sq_d.as<AttnSeq>(), 1, 1, n_tok, sc, 0, sp_d.as<float>(), st, 23,
                      0, g1_d.as<bf16>(), 4096, nullptr, 0, &gf23);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<bf16> hr(q1_h.size()), h1(q1_h.size()), h23(q1_h.size());
      CUDA_CHECK(cudaMemcpy(hr.data(), o_ref.p, hr.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h1.data(), o_f1.p, h1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h23.data(), o_sp.p, h23.size() * 2, cudaMemcpyDeviceToHost));
      float d1 = 0.f, d23 = 0.f;
      for (size_t i = 0; i < hr.size(); ++i) {
        d1 = std::max(d1, fabsf(__bfloat162float(hr[i]) - __bfloat162float(h1[i])));
        d23 = std::max(d23, fabsf(__bfloat162float(hr[i]) - __bfloat162float(h23[i])));
      }
      printf("UNIT gqa16_decode(513, gate): fused_sp1(%d)=%.5f fused_sp23(%d)=%.5f\n", (int)gf1, d1, (int)gf23, d23);
      if (!gf1 || !gf23 || d1 > 1e-2f || d23 > 2e-2f) return 1;
    }
  }
  cudaStreamDestroy(st);
  return 0;
}

static double sec_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--unit") == 0) return run_kernel_unit();
  if (argc <= 1) {
    fprintf(stderr, "usage: glimmer_check --unit | <ckpt_dir> [assistant_dir] [n_gen]\n");
    return 2;
  }
  std::string ckpt = argv[1];
  std::string asst = argc > 2 ? argv[2] : "";
  int n_gen = argc > 3 ? std::atoi(argv[3]) : 32;

  auto t0 = std::chrono::steady_clock::now();
  hive::glimmer::GlimmerEngine eng(ckpt, asst, 8192, 4, 1024);
  printf("loaded in %.2fs (weights %.1f MiB, dflash2=%s k=%d)\n",
         sec_since(t0), eng.weight_bytes() / 1048576.0,
         eng.mtp_on() ? "on" : "off", eng.mtp_k());

  hive::glimmer::GlimmerSeq seq;
  eng.init_seq(seq, 8192);
  const int V = eng.cfg().vocab;
  std::vector<float> logits(V);

  // BOS + <|start|>user<|message|>2+2=?<|eot|><|start|>assistant
  // Simple smoke token IDs (real prompt test passes exact tokenizer IDs via env or args)
  std::vector<int32_t> prompt = {200000, 200022, 882, 200023, 17, 10, 17, 28, 30, 200008, 200022, 78191};
  if (const char* pids = getenv("GLIMMER_CHECK_IDS"); pids && *pids) {
    prompt.clear();
    const char* p = pids;
    while (*p) {
      char* end = nullptr;
      long v = std::strtol(p, &end, 10);
      if (end == p) break;
      prompt.push_back((int32_t)v);
      p = end;
      while (*p == ',' || *p == ' ') ++p;
    }
  }

  auto tp0 = std::chrono::steady_clock::now();
  eng.set_host_logits(true);
  eng.prefill(seq, prompt.data(), (int)prompt.size(), logits.data());
  double pf_ms = sec_since(tp0) * 1000.0;

  // Warm 2nd prefill timing (same shape, after cuBLASLt algo cache warm-up)
  eng.reset_seq(seq);
  auto tp1 = std::chrono::steady_clock::now();
  eng.prefill(seq, prompt.data(), (int)prompt.size(), logits.data());
  double pf_warm_ms = sec_since(tp1) * 1000.0;

  auto top5 = [&](const float* lg, const char* tag) {
    std::vector<std::pair<float, int>> top;
    top.reserve(V);
    for (int i = 0; i < V; ++i) top.push_back({lg[i], i});
    std::partial_sort(top.begin(), top.begin() + 5, top.end(), [](auto& a, auto& b) { return a.first > b.first; });
    printf("%s top5:", tag);
    for (int i = 0; i < 5; ++i) printf(" %d(%.4f)", top[i].second, top[i].first);
    printf("\n");
    return top[0].second;
  };

  int32_t tok = top5(logits.data(), "prefill");
  printf("prefill %zu tok: cold=%.2f ms, warm=%.2f ms (%.0f tok/s)\n",
         prompt.size(), pf_ms, pf_warm_ms, (double)prompt.size() * 1000.0 / pf_warm_ms);

  // Baseline greedy decode
  std::vector<int32_t> base_out = {tok};
  auto td0 = std::chrono::steady_clock::now();
  hive::glimmer::GlimmerSeq* sp[1] = {&seq};
  for (int i = 1; i < n_gen; ++i) {
    eng.decode(sp, &tok, 1, logits.data());
    int best = 0;
    for (int j = 1; j < V; ++j) if (logits[j] > logits[best]) best = j;
    tok = best;
    base_out.push_back(tok);
  }
  double dec_s = sec_since(td0);
  printf("greedy decode %d tok in %.3fs (%.1f tok/s):", n_gen - 1, dec_s, (n_gen - 1) / dec_s);
  for (int32_t id : base_out) printf(" %d", id);
  printf("\n");

  // If DFlash-2 enabled, verify greedy parity + acceptance rate!
  if (eng.mtp_on()) {
    eng.reset_seq(seq);
    eng.prefill(seq, prompt.data(), (int)prompt.size(), logits.data());
    int32_t cur = 0;
    for (int j = 1; j < V; ++j) if (logits[j] > logits[cur]) cur = j;
    std::vector<int32_t> sd_out = {cur};
    int tot_drafted = 0, tot_acc = 0, steps = 0;
    const int k = std::min(15, eng.mtp_k());
    std::vector<float> vlogits((size_t)(k + 1) * V);
    auto ts0 = std::chrono::steady_clock::now();
    double t_draft = 0.0, t_verify = 0.0, t_cpu = 0.0;
    while ((int)sd_out.size() < n_gen) {
      std::vector<int32_t> drafts;
      std::vector<float> conf;
      auto td_a = std::chrono::steady_clock::now();
      eng.mtp_draft(seq, cur, k, drafts, conf);
      t_draft += sec_since(td_a);
      std::vector<int32_t> vids;
      vids.push_back(cur);
      for (int32_t d : drafts) vids.push_back(d);
      const int M = (int)vids.size();
      auto tv_a = std::chrono::steady_clock::now();
      eng.verify_batch(sp, &M, 1, vids.data(), vlogits.data());
      t_verify += sec_since(tv_a);
      auto tc_a = std::chrono::steady_clock::now();
      int acc = 0;
      int32_t next_tok = 0;
      for (int r = 0; r < M; ++r) {
        const float* lg = vlogits.data() + (size_t)r * V;
        int best = 0;
        for (int j = 1; j < V; ++j) if (lg[j] > lg[best]) best = j;
        if (r < (int)drafts.size() && best == drafts[r]) {
          ++acc;
          if ((int)sd_out.size() < n_gen) sd_out.push_back(best);
        } else {
          next_tok = best;
          if ((int)sd_out.size() < n_gen) sd_out.push_back(best);
          break;
        }
        if (r == (int)drafts.size()) {
          next_tok = best;
          if ((int)sd_out.size() < n_gen) sd_out.push_back(best);
        }
      }
      const int keep = acc + 1;
      eng.rollback_batch(&keep, 1);
      t_cpu += sec_since(tc_a);
      cur = next_tok;
      tot_drafted += (int)drafts.size();
      tot_acc += acc;
      ++steps;
    }
    double sd_s = sec_since(ts0);
    bool exact = (sd_out == base_out);
    printf("DFlash-2 decode %d tok in %.3fs (%.1f tok/s, steps=%d, avg_acc=%.2f/%d, exact_match=%s) "
           "[draft=%.1fms/st verify=%.1fms/st cpu=%.1fms/st]\n",
           (int)sd_out.size() - 1, sd_s, ((int)sd_out.size() - 1) / sd_s, steps,
           steps > 0 ? (double)tot_acc / steps : 0.0, k, exact ? "PASS" : "DIFF",
           steps > 0 ? t_draft * 1000.0 / steps : 0.0,
           steps > 0 ? t_verify * 1000.0 / steps : 0.0,
           steps > 0 ? t_cpu * 1000.0 / steps : 0.0);
    if (!exact) {
      printf("DFlash-2 out:");
      for (int32_t id : sd_out) printf(" %d", id);
      printf("\n");
      return 2;
    }
  }
  return 0;
}
