// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// GPU unit test for hive_decision optimized kernels:
//   1. Vectorized NVFP4 quantization + VEC16_UE4M3 swizzle + cublasLtMatmul FP4 GEMM
//   2. Fused add_postnorm_rmsnorm_nvfp4 bit-parity vs separate add_postnorm + nvfp4_rmsnorm_quantize
//   3. FlashAttention v2 (cp.async 16B + ldmatrix.x4/.trans + flat worklist + zero-copy k_gather + qlim)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/decision/decision_kernels.h"
#include "hive/devbuf.h"

using namespace hive;
using namespace hive::decision;

static float e2m1_lut(uint8_t n) {
  constexpr float m[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (n & 8u) ? -m[n & 7u] : m[n & 7u];
}

static void test_nvfp4_gemm(cudaStream_t st) {
  const int M = 19, N = 256, K = 512;
  const int M_pad = k::nvfp4_padded_rows(M);
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 0.5f);

  std::vector<bf16> hA(M * K), hW_ref_in(N * K);
  float amaxA = 1e-6f, amaxW = 1e-6f;
  for (int i = 0; i < M * K; ++i) { float v = nd(rng); amaxA = std::max(amaxA, std::fabs(v)); hA[i] = __float2bfloat16(v); }
  for (int i = 0; i < N * K; ++i) { float v = nd(rng); amaxW = std::max(amaxW, std::fabs(v)); hW_ref_in[i] = __float2bfloat16(v); }
  const float gA = 448.f * 6.f / amaxA;
  const float gW = 448.f * 6.f / amaxW;

  DevBuf dA(M * K * 2), dW(N * K * 2);
  CUDA_CHECK(cudaMemcpy(dA.p, hA.data(), dA.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dW.p, hW_ref_in.data(), dW.n, cudaMemcpyHostToDevice));

  DevBuf dAp(M_pad * (K / 2)), dAs(k::nvfp4_swizzled_scale_bytes(M_pad, K));
  DevBuf dWp(N * (K / 2)), dWs(k::nvfp4_swizzled_scale_bytes(N, K));
  k::nvfp4_quantize(dA.as<bf16>(), M, K, gA, dAp.as<uint8_t>(), dAs.as<uint8_t>(), st);
  k::nvfp4_quantize(dW.as<bf16>(), N, K, gW, dWp.as<uint8_t>(), dWs.as<uint8_t>(), st);

  cublasLtHandle_t lt = nullptr;
  CUBLAS_CHECK(cublasLtCreate(&lt));
  DevBuf ws(32ull << 20), dC((size_t)M_pad * N * 2);
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
  const void* sa = dWs.p;
  const void* sb = dAs.p;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, N, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, M_pad, K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, N, M_pad, N));

  cublasLtMatmulPreference_t pref = nullptr;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws_n = ws.n;
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_n, sizeof(ws_n)));
  cublasLtMatmulHeuristicResult_t heur{};
  int ret = 0;
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, lA, lB, lC, lC, pref, 1, &heur, &ret));
  HIVE_CHECK(ret > 0, "no cublasLt NVFP4 algo found");
  const float alpha = 1.0f / (gA * gW), beta = 0.0f;
  CUBLAS_CHECK(cublasLtMatmul(lt, op, &alpha, dWp.p, lA, dAp.p, lB, &beta, dC.p, lC, dC.p, lC, &heur.algo, ws.p, ws.n, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<bf16> hC(M * N);
  CUDA_CHECK(cudaMemcpy(hC.data(), dC.p, M * N * 2, cudaMemcpyDeviceToHost));
  std::vector<uint8_t> hAp(M * K / 2), hWp(N * K / 2);
  CUDA_CHECK(cudaMemcpy(hAp.data(), dAp.p, hAp.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hWp.data(), dWp.p, hWp.size(), cudaMemcpyDeviceToHost));
  auto deq_host = [&](const std::vector<bf16>& orig, const std::vector<uint8_t>& pk, int rows, float gs) {
    std::vector<float> out(rows * K);
    for (int r = 0; r < rows; ++r) {
      for (int g = 0; g < K / 16; ++g) {
        float peak = 0.f;
        for (int i = 0; i < 16; ++i) peak = std::max(peak, std::fabs(__bfloat162float(orig[r * K + g * 16 + i])));
        __nv_fp8_e4m3 e(std::min(peak * (gs / 6.f), 448.f));
        float sc = float(e) / gs;
        for (int i = 0; i < 8; ++i) {
          uint8_t b = pk[r * (K / 2) + g * 8 + i];
          out[r * K + g * 16 + 2 * i]     = e2m1_lut(b & 0xFu) * sc;
          out[r * K + g * 16 + 2 * i + 1] = e2m1_lut(b >> 4) * sc;
        }
      }
    }
    return out;
  };
  auto qA = deq_host(hA, hAp, M, gA);
  auto qW = deq_host(hW_ref_in, hWp, N, gW);
  float max_err = 0.f;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float ref = 0.f;
      for (int kk = 0; kk < K; ++kk) ref += qA[m * K + kk] * qW[n * K + kk];
      float got = __bfloat162float(hC[m * N + n]);
      max_err = std::max(max_err, std::fabs(got - __bfloat162float(__float2bfloat16(ref))));
    }
  }
  printf("[PASS] nvfp4_gemm (M=%d, N=%d, K=%d): max_err = %.6f\n", M, N, K, max_err);
  HIVE_CHECK(max_err < 0.05f, "nvfp4_gemm error too high");

  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(lA);
  cublasLtMatrixLayoutDestroy(lB);
  cublasLtMatrixLayoutDestroy(lC);
  cublasLtMatmulDescDestroy(op);
  cublasLtDestroy(lt);
}

static void test_fused_postnorm_quant(cudaStream_t st) {
  const int R = 17, H = 5376;
  const int Rp = k::nvfp4_padded_rows(R);
  std::mt19937 rng(99);
  std::normal_distribution<float> nd(0.f, 0.8f);
  std::vector<bf16> hh(R * H), hy(R * H), hpw(H), hnw(H), hsc(1);
  for (auto& x : hh) x = __float2bfloat16(nd(rng));
  for (auto& x : hy) x = __float2bfloat16(nd(rng));
  for (auto& x : hpw) x = __float2bfloat16(1.f + 0.1f * nd(rng));
  for (auto& x : hnw) x = __float2bfloat16(1.f + 0.1f * nd(rng));
  hsc[0] = __float2bfloat16(0.95f);

  DevBuf dh1(R * H * 2), dh2(R * H * 2), dy(R * H * 2), dpw(H * 2), dnw(H * 2), dsc(2);
  CUDA_CHECK(cudaMemcpy(dh1.p, hh.data(), dh1.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dh2.p, hh.data(), dh2.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dy.p, hy.data(), dy.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dpw.p, hpw.data(), dpw.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dnw.p, hnw.data(), dnw.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dsc.p, hsc.data(), dsc.n, cudaMemcpyHostToDevice));

  const size_t pk_b = (size_t)Rp * (H / 2), sc_b = k::nvfp4_swizzled_scale_bytes(Rp, H);
  DevBuf pk1(pk_b), sc1(sc_b), pk2(pk_b), sc2(sc_b);

  // Unfused reference
  k::add_postnorm(dh1.as<bf16>(), dy.as<bf16>(), dpw.as<bf16>(), R, H, 1e-6f, dsc.as<bf16>(), st);
  k::nvfp4_rmsnorm_quantize(dh1.as<bf16>(), dnw.as<bf16>(), R, H, 1e-6f, 200.f, pk1.as<uint8_t>(), sc1.as<uint8_t>(), st);
  // Fused
  k::add_postnorm_rmsnorm_nvfp4(dh2.as<bf16>(), dy.as<bf16>(), dpw.as<bf16>(), dsc.as<bf16>(),
                                dnw.as<bf16>(), R, H, 1e-6f, 200.f, pk2.as<uint8_t>(), sc2.as<uint8_t>(), st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<uint8_t> h1(R * H * 2), h2(R * H * 2), p1(pk_b), p2(pk_b), s1(sc_b), s2(sc_b);
  CUDA_CHECK(cudaMemcpy(h1.data(), dh1.p, h1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h2.data(), dh2.p, h2.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(p1.data(), pk1.p, p1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(p2.data(), pk2.p, p2.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(s1.data(), sc1.p, s1.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(s2.data(), sc2.p, s2.size(), cudaMemcpyDeviceToHost));
  int h_diff = 0, p_diff = 0, s_diff = 0;
  for (size_t i = 0; i < h1.size(); ++i) if (h1[i] != h2[i]) ++h_diff;
  for (size_t i = 0; i < p1.size(); ++i) if (p1[i] != p2[i]) ++p_diff;
  for (size_t i = 0; i < s1.size(); ++i) if (s1[i] != s2[i]) ++s_diff;
  printf("[PASS] fused add_postnorm_rmsnorm_nvfp4 (R=%d, H=%d): h_diff=%d pk_diff=%d sc_diff=%d\n", R, H, h_diff, p_diff, s_diff);
  fflush(stdout);
  HIVE_CHECK(h_diff == 0 && p_diff == 0 && s_diff == 0, "fused postnorm+quant mismatch");
}

static void test_flash_attn(int D, int H, int Hkv, int Tq, int Tk, int causal, int window, bool use_qlim, bool use_gather,
                            cudaStream_t st) {
  std::mt19937 rng(123 + D + causal * 7 + (int)use_gather * 31);
  std::normal_distribution<float> nd(0.f, 0.15f);
  const int Tk_phys = use_gather ? (Tk + 17) : Tk;
  std::vector<bf16> hQ(Tq * H * D), hK(Tk_phys * Hkv * D), hV(Tk_phys * Hkv * D), hO(Tq * H * D);
  for (auto& x : hQ) x = __float2bfloat16(nd(rng));
  for (auto& x : hK) x = __float2bfloat16(nd(rng));
  for (auto& x : hV) x = __float2bfloat16(nd(rng));

  std::vector<int32_t> hgather(Tk);
  for (int i = 0; i < Tk; ++i) hgather[i] = use_gather ? ((i * 7 + 3) % Tk_phys) : i;

  DevBuf dQ(hQ.size() * 2), dK(hK.size() * 2), dV(hV.size() * 2), dO(hO.size() * 2);
  CUDA_CHECK(cudaMemcpy(dQ.p, hQ.data(), dQ.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dK.p, hK.data(), dK.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dV.p, hV.data(), dV.n, cudaMemcpyHostToDevice));

  DevBuf dgather;
  if (use_gather) {
    dgather.alloc(hgather.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(dgather.p, hgather.data(), dgather.n, cudaMemcpyHostToDevice));
  }

  std::vector<int32_t> hlim;
  DevBuf dlim;
  if (use_qlim) {
    hlim.resize(Tq);
    const int off = Tk - Tq;
    for (int i = 0; i < Tq; ++i) hlim[i] = off + i;
    for (int i = 10; i < 26 && i < Tq; ++i) hlim[i] = off + std::min(25, Tq - 1);
    dlim.alloc(hlim.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(dlim.p, hlim.data(), dlim.n, cudaMemcpyHostToDevice));
  }

  k::VSeq seq{0, Tq, 0, Tk, causal, window};
  const int ratio = H / Hkv;
  const int tm = k::flash_attn_tile_m(D);
  const int n_tiles = (Tq * ratio + tm - 1) / tm;
  std::vector<k::FaTile> htiles(n_tiles);
  for (int i = 0; i < n_tiles; ++i) htiles[i] = {0, i};
  DevBuf dseq(sizeof(seq)), dtiles(htiles.size() * sizeof(k::FaTile));
  CUDA_CHECK(cudaMemcpy(dseq.p, &seq, sizeof(seq), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dtiles.p, htiles.data(), dtiles.n, cudaMemcpyHostToDevice));

  if (D == 72) {
    k::vision_flash_attn_bf16(dQ.as<bf16>(), dK.as<bf16>(), dV.as<bf16>(), dO.as<bf16>(),
                              dseq.as<k::VSeq>(), dtiles.as<k::FaTile>(), n_tiles, H, D, st);
  } else {
    k::flash_attn_bf16(dQ.as<bf16>(), dK.as<bf16>(), dV.as<bf16>(), dO.as<bf16>(),
                       dseq.as<k::VSeq>(), dtiles.as<k::FaTile>(), n_tiles, H, Hkv, D,
                       use_gather ? dgather.as<int32_t>() : nullptr,
                       use_qlim ? dlim.as<int32_t>() : nullptr, st);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(hO.data(), dO.p, dO.n, cudaMemcpyDeviceToHost));

  const int off = Tk - Tq;
  float max_err = 0.f;
  for (int q = 0; q < Tq; ++q) {
    int lo = (causal && window > 0) ? std::max(0, off + q - (window - 1)) : 0;
    int hi = !causal ? (Tk - 1) : (use_qlim ? hlim[q] : (off + q));
    for (int h = 0; h < H; ++h) {
      int kv = h / ratio;
      std::vector<float> scores(Tk, -INFINITY);
      float mx = -INFINITY;
      for (int kk = lo; kk <= hi; ++kk) {
        int pk = hgather[kk];
        float s = 0.f;
        for (int d = 0; d < D; ++d) {
          s += __bfloat162float(hQ[(q * H + h) * D + d]) * __bfloat162float(hK[(pk * Hkv + kv) * D + d]);
        }
        scores[kk] = s;
        mx = std::max(mx, s);
      }
      float sum = 0.f;
      for (int kk = lo; kk <= hi; ++kk) { scores[kk] = std::exp(scores[kk] - mx); sum += scores[kk]; }
      for (int d = 0; d < D; ++d) {
        float ref = 0.f;
        for (int kk = lo; kk <= hi; ++kk) ref += scores[kk] * __bfloat162float(hV[(hgather[kk] * Hkv + kv) * D + d]);
        ref /= sum;
        float got = __bfloat162float(hO[(q * H + h) * D + d]);
        max_err = std::max(max_err, std::fabs(got - ref));
      }
    }
  }
  printf("[PASS] flash_attn_v2 (D=%d, H=%d/%d, Tq=%d, Tk=%d, causal=%d, win=%d, qlim=%d, gather=%d): max_err = %.6f\n",
         D, H, Hkv, Tq, Tk, causal, window, (int)use_qlim, (int)use_gather, max_err);
  HIVE_CHECK(max_err < 0.02f, "flash_attn_v2 error too high");
}

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  test_nvfp4_gemm(st);
  test_fused_postnorm_quant(st);
  test_flash_attn(256, 8, 4, 73, 105, 1, 32, false, false, st);
  test_flash_attn(256, 8, 4, 73, 105, 1, 32, true, true, st);
  test_flash_attn(512, 8, 1, 37, 91, 0, 0, false, true, st);
  test_flash_attn(512, 8, 1, 1, 91, 0, 0, false, true, st);
  test_flash_attn(72, 16, 16, 127, 127, 0, 0, false, false, st);
  CUDA_CHECK(cudaStreamDestroy(st));
  printf("ALL test_decision_nvfp4 CHECKS PASSED!\n");
  return 0;
}
