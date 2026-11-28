// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// GPU correctness + microbenchmark test for HIVE_DECODE_MXTC (SM120 MXFP8 tensor-core decode GEMV) and fused markov_add_bias_argmax / dec_attn3 quant_out.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "hive/attn_decode_fused.h"
#include "hive/decode_attn2.h"
#include "hive/decode_attn3.h"
#include "hive/decode_mxtc.h"
#include "hive/devbuf.h"
#include "hive/kernels.h"
#include "hive/model_kernels.h"

using namespace hive;

static float max_abs_diff_bf16(const std::vector<bf16>& a, const std::vector<bf16>& b, float* rel_l2 = nullptr) {
  float mx = 0.f;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    float fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
    float d = fabsf(fa - fb);
    if (d > mx) mx = d;
    num += (double)d * d;
    den += (double)fa * fa;
  }
  if (rel_l2) *rel_l2 = den > 0 ? (float)sqrt(num / den) : 0.f;
  return mx;
}

static float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b, float* rel_l2 = nullptr) {
  float mx = 0.f;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    float d = fabsf(a[i] - b[i]);
    if (d > mx) mx = d;
    num += (double)d * d;
    den += (double)a[i] * a[i];
  }
  if (rel_l2) *rel_l2 = den > 0 ? (float)sqrt(num / den) : 0.f;
  return mx;
}

static double bench_us(cudaStream_t st, int warmup, int iters, const std::function<void()>& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(e1, st));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return (double)ms * 1000.0 / iters;
}

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  k::decode_mxtc_force(1);

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 0.5f);
  auto rand_bf16 = [&](size_t n) {
    std::vector<bf16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(nd(rng));
    return v;
  };
  auto rand_fp8_w = [&](int N, int K, std::vector<uint8_t>& w, std::vector<uint8_t>& s) {
    w.resize((size_t)N * K);
    s.resize((size_t)N * (K / 32));
    std::uniform_int_distribution<int> ud(0, 255);
    std::uniform_int_distribution<int> sd(118, 127);
    for (auto& x : w) {
      uint8_t b = (uint8_t)ud(rng);
      if ((b & 0x7Fu) == 0x7Fu) b = 0;  // avoid NaN
      x = b;
    }
    for (auto& x : s) x = (uint8_t)sd(rng);
  };

  // 1. Test wo_b (K=8192, N=5120), q_b (K=1280, N=32768 + RoPE), shared (K=5120, I=2304), E.wkv (K=3072, N=25600), M0.main_proj (K=15360, N=5120)
  for (int M : {1, 2, 4, 8, 16}) {
    // wo_b: K=8192, N=5120
    const int K = 8192, N = 5120;
    auto Ah = rand_bf16((size_t)M * K);
    std::vector<uint8_t> Bh, sbh;
    rand_fp8_w(N, K, Bh, sbh);
    DevBuf Ad, Bd, sbd, aq, as, Cref, Cnew;
    Ad.alloc(Ah.size() * 2); Bd.alloc(Bh.size()); sbd.alloc(sbh.size());
    aq.alloc((size_t)M * K); as.alloc((size_t)M * (K / 32));
    Cref.alloc((size_t)M * N * 2); Cnew.alloc((size_t)M * N * 2);
    CUDA_CHECK(cudaMemcpy(Ad.p, Ah.data(), Ah.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(Bd.p, Bh.data(), Bh.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sbd.p, sbh.data(), sbh.size(), cudaMemcpyHostToDevice));

    k::act_quant_fp8(Ad.as<bf16>(), M, K, aq.as<uint8_t>(), as.as<uint8_t>(), st);
    k::gemm_bs(aq.as<uint8_t>(), as.as<uint8_t>(), Bd.as<uint8_t>(), sbd.as<uint8_t>(), false, M, N, K, Cref.as<bf16>(), nullptr, st);
    bool ok = k::mxtc_gemv_quantin(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, Cnew.as<bf16>(), aq.as<uint8_t>(), as.as<uint8_t>(), st);
    if (!ok) { fprintf(stderr, "FAIL mxtc_gemv_quantin declined M=%d\n", M); return 1; }
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<bf16> rh((size_t)M * N), nh((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(rh.data(), Cref.p, rh.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nh.data(), Cnew.p, nh.size() * 2, cudaMemcpyDeviceToHost));
    float rel = 0.f;
    float mx = max_abs_diff_bf16(rh, nh, &rel);
    double t_old = (M <= 8) ? bench_us(st, 10, 80, [&] { k::attn2_gemv_quantin(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, Cref.as<bf16>(), st); })
                            : bench_us(st, 10, 80, [&] { k::act_quant_fp8(Ad.as<bf16>(), M, K, aq.as<uint8_t>(), as.as<uint8_t>(), st); k::gemm_bs(aq.as<uint8_t>(), as.as<uint8_t>(), Bd.as<uint8_t>(), sbd.as<uint8_t>(), false, M, N, K, Cref.as<bf16>(), nullptr, st); });
    double t_new = bench_us(st, 10, 80, [&] { k::mxtc_gemv_quantin(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, Cnew.as<bf16>(), aq.as<uint8_t>(), as.as<uint8_t>(), st); });
    printf("wo_b  M=%2d: max_diff=%.5f rel_l2=%.6f | old=%.1f us -> mxtc=%.1f us (%.2fx)\n", M, mx, rel, t_old, t_new, t_old / t_new);
    if (rel > 5e-3f) { fprintf(stderr, "FAIL wo_b rel_l2=%.6f M=%d\n", rel, M); return 1; }
  }

  // 2. Test q_b + RoPE (K=1280, N=32768, D=512, rd=128)
  for (int M : {1, 4, 8}) {
    const int K = 1280, N = 32768, D = 512, rd = 128;
    auto Ah = rand_bf16((size_t)M * K);
    std::vector<uint8_t> Bh, sbh;
    rand_fp8_w(N, K, Bh, sbh);
    std::vector<float2> freqh(64 * (rd / 2));
    for (size_t i = 0; i < freqh.size(); ++i) { float th = 0.01f * (float)i; freqh[i] = {cosf(th), sinf(th)}; }
    std::vector<int32_t> posh(M);
    for (int m = 0; m < M; ++m) posh[m] = m * 3 + 5;
    DevBuf Ad, Bd, sbd, fd, pd, Qref, Qnew, sq1, ss1, sq2, ss2;
    Ad.alloc(Ah.size() * 2); Bd.alloc(Bh.size()); sbd.alloc(sbh.size());
    fd.alloc(freqh.size() * 8); pd.alloc(posh.size() * 4);
    Qref.alloc((size_t)M * N * 2); Qnew.alloc((size_t)M * N * 2);
    sq1.alloc((size_t)M * K); ss1.alloc((size_t)M * (K / 32));
    sq2.alloc((size_t)M * K); ss2.alloc((size_t)M * (K / 32));
    CUDA_CHECK(cudaMemcpy(Ad.p, Ah.data(), Ah.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(Bd.p, Bh.data(), Bh.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sbd.p, sbh.data(), sbh.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(fd.p, freqh.data(), freqh.size() * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pd.p, posh.data(), posh.size() * 4, cudaMemcpyHostToDevice));
    k::attn2_qb(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, D, rd, fd.as<float2>(), pd.as<int32_t>(), 1, Qref.as<bf16>(), sq1.as<uint8_t>(), ss1.as<uint8_t>(), st);
    bool ok = k::mxtc_qb(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, D, rd, fd.as<float2>(), pd.as<int32_t>(), 1, Qnew.as<bf16>(), sq2.as<uint8_t>(), ss2.as<uint8_t>(), st);
    if (!ok) { fprintf(stderr, "FAIL mxtc_qb declined M=%d\n", M); return 1; }
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<bf16> rh((size_t)M * N), nh((size_t)M * N);
    std::vector<uint8_t> q1h((size_t)M * K), q2h((size_t)M * K);
    CUDA_CHECK(cudaMemcpy(rh.data(), Qref.p, rh.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nh.data(), Qnew.p, nh.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q1h.data(), sq1.p, q1h.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q2h.data(), sq2.p, q2h.size(), cudaMemcpyDeviceToHost));
    if (q1h != q2h) { fprintf(stderr, "FAIL q_b side_q bit mismatch M=%d\n", M); return 1; }
    float rel = 0.f;
    float mx = max_abs_diff_bf16(rh, nh, &rel);
    double t_old = bench_us(st, 10, 80, [&] { k::attn2_qb(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, D, rd, fd.as<float2>(), pd.as<int32_t>(), 1, Qref.as<bf16>(), sq1.as<uint8_t>(), ss1.as<uint8_t>(), st); });
    double t_new = bench_us(st, 10, 80, [&] { k::mxtc_qb(Ad.as<bf16>(), K, Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, D, rd, fd.as<float2>(), pd.as<int32_t>(), 1, Qnew.as<bf16>(), sq2.as<uint8_t>(), ss2.as<uint8_t>(), st); });
    printf("q_b   M=%2d: max_diff=%.5f rel_l2=%.6f | attn2=%.1f us -> mxtc=%.1f us (%.2fx)\n", M, mx, rel, t_old, t_new, t_old / t_new);
    if (rel > 5e-3f) { fprintf(stderr, "FAIL q_b rel_l2=%.6f M=%d\n", rel, M); return 1; }
  }

  // 3. Test shared_experts (K=5120, I=2304)
  for (int M : {1, 4, 8}) {
    const int K = 5120, I = 2304;
    auto Ah = rand_bf16((size_t)M * K);
    std::vector<uint8_t> w1h, s1h, w3h, s3h, w2h, s2h;
    rand_fp8_w(I, K, w1h, s1h); rand_fp8_w(I, K, w3h, s3h); rand_fp8_w(K, I, w2h, s2h);
    DevBuf Ad, w1d, s1d, w3d, s3d, w2d, s2d, y1, y2, xq1, xs1, xq2, xs2, yq, ys, acc1, acc2;
    Ad.alloc(Ah.size() * 2); w1d.alloc(w1h.size()); s1d.alloc(s1h.size());
    w3d.alloc(w3h.size()); s3d.alloc(s3h.size()); w2d.alloc(w2h.size()); s2d.alloc(s2h.size());
    y1.alloc((size_t)M * I * 2); y2.alloc((size_t)M * I * 2);
    xq1.alloc((size_t)M * K); xs1.alloc((size_t)M * (K / 32));
    xq2.alloc((size_t)M * K); xs2.alloc((size_t)M * (K / 32));
    yq.alloc((size_t)M * I); ys.alloc((size_t)M * (I / 32));
    acc1.alloc((size_t)M * K * 4); acc2.alloc((size_t)M * K * 4);
    CUDA_CHECK(cudaMemcpy(Ad.p, Ah.data(), Ah.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w1d.p, w1h.data(), w1h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s1d.p, s1h.data(), s1h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w3d.p, w3h.data(), w3h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s3d.p, s3h.data(), s3h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w2d.p, w2h.data(), w2h.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s2d.p, s2h.data(), s2h.size(), cudaMemcpyHostToDevice));
    k::attn2_shared_experts(Ad.as<bf16>(), K, w1d.as<uint8_t>(), s1d.as<uint8_t>(), w3d.as<uint8_t>(), s3d.as<uint8_t>(), w2d.as<uint8_t>(), s2d.as<uint8_t>(), M, I, 7.f, y1.as<bf16>(), xq1.as<uint8_t>(), xs1.as<uint8_t>(), acc1.as<float>(), st);
    bool ok = k::mxtc_shared_experts(Ad.as<bf16>(), K, w1d.as<uint8_t>(), s1d.as<uint8_t>(), w3d.as<uint8_t>(), s3d.as<uint8_t>(), w2d.as<uint8_t>(), s2d.as<uint8_t>(), M, I, 7.f, y2.as<bf16>(), xq2.as<uint8_t>(), xs2.as<uint8_t>(), yq.as<uint8_t>(), ys.as<uint8_t>(), acc2.as<float>(), st);
    if (!ok) { fprintf(stderr, "FAIL mxtc_shared_experts declined M=%d\n", M); return 1; }
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> r1((size_t)M * K), r2((size_t)M * K);
    CUDA_CHECK(cudaMemcpy(r1.data(), acc1.p, r1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r2.data(), acc2.p, r2.size() * 4, cudaMemcpyDeviceToHost));
    float rel = 0.f;
    float mx = max_abs_diff_f32(r1, r2, &rel);
    double t_old = bench_us(st, 10, 80, [&] { k::attn2_shared_experts(Ad.as<bf16>(), K, w1d.as<uint8_t>(), s1d.as<uint8_t>(), w3d.as<uint8_t>(), s3d.as<uint8_t>(), w2d.as<uint8_t>(), s2d.as<uint8_t>(), M, I, 7.f, y1.as<bf16>(), xq1.as<uint8_t>(), xs1.as<uint8_t>(), acc1.as<float>(), st); });
    double t_new = bench_us(st, 10, 80, [&] { k::mxtc_shared_experts(Ad.as<bf16>(), K, w1d.as<uint8_t>(), s1d.as<uint8_t>(), w3d.as<uint8_t>(), s3d.as<uint8_t>(), w2d.as<uint8_t>(), s2d.as<uint8_t>(), M, I, 7.f, y2.as<bf16>(), xq2.as<uint8_t>(), xs2.as<uint8_t>(), yq.as<uint8_t>(), ys.as<uint8_t>(), acc2.as<float>(), st); });
    printf("sh_ex M=%2d: max_diff=%.5f rel_l2=%.6f | attn2=%.1f us -> mxtc=%.1f us (%.2fx)\n", M, mx, rel, t_old, t_new, t_old / t_new);
    if (rel > 5e-3f) { fprintf(stderr, "FAIL shared rel_l2=%.6f M=%d\n", rel, M); return 1; }
  }

  // 4. Test E.wkv (K=3072, N=25600) & M0.main_proj (K=15360, N=5120) vs v1 gemm_bs
  for (auto [name, K, N] : std::vector<std::tuple<const char*, int, int>>{{"E.wkv", 3072, 25600}, {"main_p", 15360, 5120}}) {
    for (int M : {1, 8}) {
      auto Ah = rand_bf16((size_t)M * K);
      std::vector<uint8_t> Bh, sbh;
      rand_fp8_w(N, K, Bh, sbh);
      DevBuf Ad, Bd, sbd, aq, as, Cref, Cnew;
      Ad.alloc(Ah.size() * 2); Bd.alloc(Bh.size()); sbd.alloc(sbh.size());
      aq.alloc((size_t)M * K); as.alloc((size_t)M * (K / 32));
      Cref.alloc((size_t)M * N * 2); Cnew.alloc((size_t)M * N * 2);
      CUDA_CHECK(cudaMemcpy(Ad.p, Ah.data(), Ah.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(Bd.p, Bh.data(), Bh.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(sbd.p, sbh.data(), sbh.size(), cudaMemcpyHostToDevice));
      k::act_quant_fp8(Ad.as<bf16>(), M, K, aq.as<uint8_t>(), as.as<uint8_t>(), st);
      k::gemm_bs(aq.as<uint8_t>(), as.as<uint8_t>(), Bd.as<uint8_t>(), sbd.as<uint8_t>(), false, M, N, K, Cref.as<bf16>(), nullptr, st);
      bool ok = k::mxtc_gemv(aq.as<uint8_t>(), as.as<uint8_t>(), Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, K, Cnew.as<bf16>(), st);
      if (!ok) { fprintf(stderr, "FAIL %s declined\n", name); return 1; }
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<bf16> rh((size_t)M * N), nh((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(rh.data(), Cref.p, rh.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(nh.data(), Cnew.p, nh.size() * 2, cudaMemcpyDeviceToHost));
      float rel = 0.f;
      float mx = max_abs_diff_bf16(rh, nh, &rel);
      double t_old = bench_us(st, 10, 80, [&] { k::gemm_bs(aq.as<uint8_t>(), as.as<uint8_t>(), Bd.as<uint8_t>(), sbd.as<uint8_t>(), false, M, N, K, Cref.as<bf16>(), nullptr, st); });
      double t_new = bench_us(st, 10, 80, [&] { k::mxtc_gemv(aq.as<uint8_t>(), as.as<uint8_t>(), Bd.as<uint8_t>(), sbd.as<uint8_t>(), M, N, K, Cnew.as<bf16>(), st); });
      printf("%-6s M=%2d: max_diff=%.5f rel_l2=%.6f | v1_bs=%.1f us -> mxtc=%.1f us (%.2fx)\n", name, M, mx, rel, t_old, t_new, t_old / t_new);
      if (rel > 5e-3f) { fprintf(stderr, "FAIL %s rel_l2=%.6f\n", name, rel); return 1; }
    }
  }

  // 5. Test markov_add_bias_argmax bit-identical vs markov_add_bias + argmax_rows
  {
    const int V = 129280, rank = 128;
    std::vector<float> lh(V);
    for (int i = 0; i < V; ++i) lh[i] = nd(rng);
    auto hh = rand_bf16((size_t)V * rank);
    auto eh = rand_bf16(rank);
    DevBuf l1, l2, hd, ed, out1, out2;
    l1.alloc(V * 4); l2.alloc(V * 4); hd.alloc(hh.size() * 2); ed.alloc(eh.size() * 2);
    out1.alloc(4); out2.alloc(4);
    CUDA_CHECK(cudaMemcpy(l1.p, lh.data(), V * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(l2.p, lh.data(), V * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(hd.p, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ed.p, eh.data(), eh.size() * 2, cudaMemcpyHostToDevice));
    k::markov_add_bias(l1.as<float>(), hd.as<bf16>(), ed.as<bf16>(), V, rank, st);
    k::argmax_rows(l1.as<float>(), 1, V, out1.as<int32_t>(), st);
    k::markov_add_bias_argmax(l2.as<float>(), hd.as<bf16>(), ed.as<bf16>(), V, rank, out2.as<int32_t>(), st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    int32_t i1 = -1, i2 = -1;
    CUDA_CHECK(cudaMemcpy(&i1, out1.p, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&i2, out2.p, 4, cudaMemcpyDeviceToHost));
    double t_old = bench_us(st, 10, 100, [&] { k::markov_add_bias(l1.as<float>(), hd.as<bf16>(), ed.as<bf16>(), V, rank, st); k::argmax_rows(l1.as<float>(), 1, V, out1.as<int32_t>(), st); });
    double t_new = bench_us(st, 10, 100, [&] { k::markov_add_bias_argmax(l2.as<float>(), hd.as<bf16>(), ed.as<bf16>(), V, rank, out2.as<int32_t>(), st); });
    printf("markov: idx ref=%d new=%d | old=%.1f us -> fused=%.1f us (%.2fx)\n", i1, i2, t_old, t_new, t_old / t_new);
    if (i1 != i2) { fprintf(stderr, "FAIL markov_add_bias_argmax mismatch %d vs %d\n", i1, i2); return 1; }
  }

  printf("ALL OK\n");
  CUDA_CHECK(cudaStreamDestroy(st));
  return 0;
}
