// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// W8A16 MXFP8: native SM120 / vector GEMV / temporary BF16 + cuBLAS, strides, draft rows, graphs and extreme blocks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#include "hive/ckpt_quant.h"
#include "hive/cublas_ops.h"
#include "hive/decode_mxtc.h"
#include "hive/devbuf.h"
#include "hive/glm/mxfp8.h"

using namespace hive;
static void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
static double error(const std::vector<float>& a, const std::vector<float>& b, int M, int N, int ld) {
  double num = 0, den = 0;
  for (int m = 0; m < M; ++m) for (int n = 0; n < ld; ++n) {
    const size_t i = size_t(m) * ld + n;
    require(std::isfinite(a[i]), "non-finite output");
    if (n >= N) { require(a[i] == -123.f, "output stride guard overwritten"); continue; }
    const double d = double(a[i]) - b[i]; num += d*d; den += double(b[i])*b[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}
static void run(int M, int N, int K, bool subset, bool extreme, bool graph, bool aligned = false) {
  const int fullN = subset ? 2*N + 8 : N, lda = K + (aligned ? 8 : 3), ldc = N + 11;
  std::mt19937 rng(20261201 + M); std::normal_distribution<float> normal(0.f, .3f);
  std::vector<uint8_t> w(size_t(fullN) * K), s(size_t(fullN) * K / 32);
  for (auto& q : w) { q = uint8_t(rng()); if ((q & 127) == 127) q ^= 1; }
  for (auto& q : s) q = uint8_t(116 + rng() % 8);
  std::vector<bf16> x(size_t(M) * lda, f2bf(0.f));
  for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) x[size_t(m)*lda+k] = f2bf(normal(rng));
  if (extreme) {
    // Alternating ordinary and wide-range blocks exercises both native and exact BF16 fallback MMA in the same warp.
    for (int m = 0; m < M; ++m) for (int k = 0; k < K; k += 64) {
      x[size_t(m)*lda+k] = f2bf(0x1.02p30f);
      x[size_t(m)*lda+k+1] = f2bf(0x1.02p-40f);
    }
    // Extreme scales also take the BF16 fallback, including subnormal weight expansion.
    const size_t first = size_t(subset ? 3 : 0) * (K / 32);
    s[first] = 1; s[first + 1] = 9;
  }
  std::vector<int32_t> ids(N);
  for (int n = 0; n < N; ++n) ids[n] = subset ? 2*n + 3 : n;
  DevBuf dw(w.size()), ds(s.size()), dx(x.size()*2), dr(ids.size()*4), dq(size_t(N)*K*2);
  DevBuf scratch(k::mxtc_w8a16_workspace_bytes(M, K));
  DevBuf dy(size_t(M)*ldc*4), dyb(size_t(M)*ldc*2), ref(size_t(M)*ldc*4);
  CUDA_CHECK(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds.p, s.data(), s.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dx.p, x.data(), x.size()*2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dr.p, ids.data(), ids.size()*4, cudaMemcpyHostToDevice));
  // Independent host dequantization and selection, then cuBLAS with FP32 output as the arithmetic reference.
  std::vector<uint16_t> expanded(size_t(N)*K);
  for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) {
    const int r = ids[n];
    expanded[size_t(n)*K+k] = ckq::f32_bf16(ckq::e4m3_f32(w[size_t(r)*K+k]) * ckq::ue8m0_f32(s[size_t(r)*(K/32)+k/32]));
  }
  CUDA_CHECK(cudaMemcpy(dq.p, expanded.data(), expanded.size()*2, cudaMemcpyHostToDevice));
  std::vector<float> initial(size_t(M)*ldc, -123.f), reference(initial.size()), actual(initial.size());
  CUDA_CHECK(cudaMemcpy(ref.p, initial.data(), ref.n, cudaMemcpyHostToDevice));
  Blas blas(nullptr);
  blas.gemm_bf16_f32out_ld(dx.as<bf16>(), lda, dq.as<bf16>(), K, ref.as<float>(), ldc, M, N, K);
  CUDA_CHECK(cudaMemcpy(reference.data(), ref.p, ref.n, cudaMemcpyDeviceToHost));
  if (!subset) {
    glm::mxfp8_dequant(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, dq.as<bf16>(), nullptr);
    std::vector<uint16_t> got(expanded.size());
    CUDA_CHECK(cudaMemcpy(got.data(), dq.p, dq.n, cudaMemcpyDeviceToHost));
    require(got == expanded, "GPU dequant differs from ckq expansion");
  }
  CUDA_CHECK(cudaMemcpy(dy.p, initial.data(), dy.n, cudaMemcpyHostToDevice));
  const int32_t* selected = subset ? dr.as<int32_t>() : nullptr;
  auto native = [&] {
    require(k::mxtc_gemv_bf16in(dx.as<bf16>(), lda, dw.as<uint8_t>(), ds.as<uint8_t>(), M, N, K, nullptr, dy.as<float>(), ldc, scratch.p, scratch.n, nullptr, selected),
            "native rejected a supported shape");
  };
  const bool supported = N % 8 == 0 && K % 128 == 0;
  double rel = 0;
  if (supported) {
    native();
    CUDA_CHECK(cudaMemcpy(actual.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    rel = error(actual, reference, M, N, ldc);
    require(rel < 2e-5, "native FP32 mismatch against BF16 cuBLAS");
  }
  glm::mxfp8_gemv(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, dx.as<bf16>(), lda, M, nullptr, dy.as<float>(), ldc, nullptr, selected);
  CUDA_CHECK(cudaMemcpy(actual.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
  require(error(actual, reference, M, N, ldc) < 2e-5, "vector FP32 mismatch");
  std::vector<bf16> guard(size_t(M)*ldc, f2bf(-123.f));
  CUDA_CHECK(cudaMemcpy(dyb.p, guard.data(), dyb.n, cudaMemcpyHostToDevice));
  glm::mxfp8_gemv(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, dx.as<bf16>(), lda, M, dyb.as<bf16>(), nullptr, ldc, nullptr, selected);
  CUDA_CHECK(cudaMemcpy(guard.data(), dyb.p, dyb.n, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < guard.size(); ++i) actual[i] = bf2f(guard[i]);
  require(error(actual, reference, M, N, ldc) < .004, "vector BF16 mismatch");
  if (supported) {
    std::fill(guard.begin(), guard.end(), f2bf(-123.f));
    CUDA_CHECK(cudaMemcpy(dyb.p, guard.data(), dyb.n, cudaMemcpyHostToDevice));
    require(k::mxtc_gemv_bf16in(dx.as<bf16>(), lda, dw.as<uint8_t>(), ds.as<uint8_t>(), M, N, K, dyb.as<bf16>(), nullptr, ldc, scratch.p, scratch.n, nullptr, selected), "BF16 dispatch");
    CUDA_CHECK(cudaMemcpy(guard.data(), dyb.p, dyb.n, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < guard.size(); ++i) actual[i] = bf2f(guard[i]);
    require(error(actual, reference, M, N, ldc) < .004, "native BF16 mismatch");
  }
  if (graph && supported) {
    cudaStream_t st; CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    native(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(actual.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    cudaGraph_t g; cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    require(k::mxtc_gemv_bf16in(dx.as<bf16>(), lda, dw.as<uint8_t>(), ds.as<uint8_t>(), M, N, K, nullptr, dy.as<float>(), ldc, scratch.p, scratch.n, st, selected), "graph dispatch");
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st)); CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> replay(actual.size()); CUDA_CHECK(cudaMemcpy(replay.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    require(std::memcmp(replay.data(), actual.data(), dy.n) == 0, "graph replay differs");
    CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(g));
    glm::mxfp8_gemv(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, dx.as<bf16>(), lda, M, nullptr, dy.as<float>(), ldc, st, selected);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(actual.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    glm::mxfp8_gemv(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, dx.as<bf16>(), lda, M, nullptr, dy.as<float>(), ldc, st, selected);
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st)); CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(replay.data(), dy.p, dy.n, cudaMemcpyDeviceToHost));
    require(std::memcmp(replay.data(), actual.data(), dy.n) == 0, "vector graph replay differs");
    CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(g)); CUDA_CHECK(cudaStreamDestroy(st));
  }
  printf("MXFP8 M=%d N=%d K=%d subset=%d extreme=%d: relative FP32 error %.3g\n", M, N, K, subset, extreme, rel);
}
static void check_qkv() {
  constexpr int W = 64, K = 128, N = 3*W;
  std::vector<uint8_t> w(N*K), s(N*K/32);
  for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t((i * 17 + i / K) % 127);
  for (size_t i = 0; i < s.size(); ++i) s[i] = uint8_t(116 + i % 8);
  DevBuf dw(w.size()), ds(s.size()), dq(w.size()*2);
  CUDA_CHECK(cudaMemcpy(dw.p, w.data(), dw.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds.p, s.data(), ds.n, cudaMemcpyHostToDevice));
  glm::mxfp8_dequant(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, dq.as<bf16>(), nullptr);
  Blas blas(nullptr);
  for (int M : {1, 2, 3, 4, 8, 33}) {
    std::vector<bf16> x(size_t(M)*K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(std::sin(float(i)*.3f));
    DevBuf dx(x.size()*2), full(size_t(M)*N*4), split(full.n), scratch(k::mxtc_w8a16_workspace_bytes(M, K));
    CUDA_CHECK(cudaMemcpy(dx.p, x.data(), dx.n, cudaMemcpyHostToDevice));
    for (int path = 0; path < (M <= 16 ? 2 : 1); ++path) {
      auto project = [&](int first, int count, float* out) {
        const uint8_t* q = dw.as<uint8_t>() + size_t(first)*K;
        const uint8_t* sc = ds.as<uint8_t>() + size_t(first)*(K/32);
        if (M > 16) blas.gemm_bf16_f32out_ld(dx.as<bf16>(), K, dq.as<bf16>() + size_t(first)*K, K, out, N, M, count, K);
        else if (path == 0) glm::mxfp8_gemv(q, sc, count, K, dx.as<bf16>(), K, M, nullptr, out, N, nullptr);
        else require(k::mxtc_gemv_bf16in(dx.as<bf16>(), K, q, sc, M, count, K, nullptr, out, N, scratch.p, scratch.n, nullptr), "QKV native dispatch");
      };
      project(0, N, full.as<float>());
      for (int j = 0; j < 3; ++j) project(j*W, W, split.as<float>() + j*W);
      std::vector<float> a(size_t(M)*N), b(a.size());
      CUDA_CHECK(cudaMemcpy(a.data(), full.p, full.n, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b.data(), split.p, split.n, cudaMemcpyDeviceToHost));
      require(error(a, b, M, N, N) < 2e-5, "QKV fused/strided projections differ");
      if (M <= 16) require(std::memcmp(a.data(), b.data(), full.n) == 0, "QKV decode fusion changes accumulation");
    }
  }
  puts("MXFP8 QKV: fused/strided decode and prefill PASS");
}

static void check_expansion() {
  constexpr int N = 256, K = 256;
  std::vector<uint8_t> w(N*K), s(N*K/32);
  for (int r = 0; r < N; ++r) {
    for (int k = 0; k < K; ++k) w[r*K+k] = uint8_t(k);
    std::fill_n(s.data() + r*(K/32), K/32, uint8_t(r));
  }
  DevBuf dw(w.size()), ds(s.size()), out(w.size()*2);
  CUDA_CHECK(cudaMemcpy(dw.p, w.data(), dw.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds.p, s.data(), ds.n, cudaMemcpyHostToDevice));
  glm::mxfp8_dequant(dw.as<uint8_t>(), ds.as<uint8_t>(), N, K, out.as<bf16>(), nullptr);
  std::vector<uint16_t> got(w.size());
  CUDA_CHECK(cudaMemcpy(got.data(), out.p, out.n, cudaMemcpyDeviceToHost));
  for (int r = 0; r < N; ++r) for (int k = 0; k < K; ++k) {
    const float v = ckq::e4m3_f32(uint8_t(k)) * ckq::ue8m0_f32(uint8_t(r));
    const uint16_t want = ckq::f32_bf16(v), actual = got[r*K+k];
    const bool nan = (actual & 0x7f80) == 0x7f80 && (actual & 0x7f) != 0;
    require(std::isnan(v) ? nan : actual == want, "exhaustive E4M3/UE8M0 BF16 expansion");
  }
  puts("MXFP8 expansion: all 256 codes x 256 scales PASS");
}

// Nonzero deterministic data prevents zero-page/compression artifacts in bandwidth measurements.
__global__ void bench_weights(uint8_t* w, uint8_t* s, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
    uint32_t v = uint32_t(i) ^ 0x9e3779b9u;
    v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
    uint8_t q = uint8_t(v);
    if ((q & 127) == 127) q ^= 1;
    w[i] = q;
    if (i < count / 32) s[i] = uint8_t(116 + ((v >> 8) % 8));
  }
}

template <class F>
static double bench_time(F&& launch, int copies, bool graph, cudaStream_t st) {
  const int reps = ((64 + copies - 1) / copies) * copies;
  for (int i = 0; i < copies; ++i) launch(i);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaGraph_t g = nullptr; cudaGraphExec_t exec = nullptr;
  if (graph) {
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < reps; ++i) launch(i % copies);
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
  cudaEvent_t start, end;
  CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(start, st));
  if (graph) CUDA_CHECK(cudaGraphLaunch(exec, st));
  else for (int i = 0; i < reps; ++i) launch(i % copies);
  CUDA_CHECK(cudaEventRecord(end, st)); CUDA_CHECK(cudaEventSynchronize(end));
  float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
  CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(end));
  if (exec) CUDA_CHECK(cudaGraphExecDestroy(exec));
  if (g) CUDA_CHECK(cudaGraphDestroy(g));
  return double(ms) * 1000 / reps;
}

static void bench() {
  int dev = 0; CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  printf("MXFP8 benchmark: %s, SM %d.%d, L2 %.1f MiB\n", prop.name, prop.major, prop.minor, prop.l2CacheSize / 1048576.0);
  puts("Effective GB/s counts selected weight bytes + scales once, input and output; it is not a hardware DRAM counter.");
  puts("MXTC timings include BF16 packing. Weights rotate over >=4x L2; graph/eager both include all kernel launches.");
  cudaStream_t st; CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  struct Shape { const char* name; int N, K; bool gather, f32; };
  const Shape shapes[] = {{"qkv",24576,4096,false,false}, {"o_proj",4096,8192,false,false},
                           {"lm_head",154880,4096,false,true}, {"draft_dense",65536,4096,false,true},
                           {"draft_gather",65536,4096,true,true}};
  for (const Shape& sh : shapes) {
    const int fullN = sh.gather ? 154880 : sh.N;
    const size_t qbytes = size_t(fullN) * sh.K, per = qbytes + qbytes / 32;
    const size_t working = std::max<size_t>(size_t(prop.l2CacheSize) * 4, size_t(256) << 20);
    const int copies = int(std::max<size_t>(2, (working + per - 1) / per));
    std::vector<DevBuf> qw, sw;
    for (int i = 0; i < copies; ++i) {
      qw.emplace_back(qbytes); sw.emplace_back(qbytes/32);
      bench_weights<<<4096,256,0,st>>>(qw.back().as<uint8_t>(), sw.back().as<uint8_t>(), qbytes);
      CUDA_CHECK(cudaGetLastError());
    }
    std::vector<bf16> x(size_t(8)*sh.K);
    std::mt19937 rng(20261202); std::normal_distribution<float> normal(0.f, .3f);
    for (auto& v : x) v = f2bf(normal(rng));
    std::vector<int32_t> ids(sh.N);
    for (int i = 0; i < sh.N; ++i) ids[i] = int(int64_t(i) * fullN / sh.N);
    DevBuf dx(x.size()*2), dr(ids.size()*4), y(size_t(8)*sh.N*4), native_y(y.n);
    DevBuf scratch(k::mxtc_w8a16_workspace_bytes(8, sh.K));
    CUDA_CHECK(cudaMemcpyAsync(dx.p, x.data(), dx.n, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(dr.p, ids.data(), dr.n, cudaMemcpyHostToDevice, st));
    const int32_t* selected = sh.gather ? dr.as<int32_t>() : nullptr;
    printf("%s N=%d K=%d output=%s copies=%d weights=%.1f MiB\n", sh.name, sh.N, sh.K, sh.f32 ? "FP32" : "BF16", copies, per*copies/1048576.0);
    for (int M : {1, 2, 3, 4, 8}) {
      auto vector = [&](int i) {
        glm::mxfp8_gemv(qw[i].as<uint8_t>(), sw[i].as<uint8_t>(), sh.N, sh.K, dx.as<bf16>(), sh.K, M,
                        sh.f32 ? nullptr : y.as<bf16>(), sh.f32 ? y.as<float>() : nullptr, sh.N, st, selected);
      };
      auto native = [&](int i) {
        require(k::mxtc_gemv_bf16in(dx.as<bf16>(), sh.K, qw[i].as<uint8_t>(), sw[i].as<uint8_t>(), M, sh.N, sh.K,
                                   sh.f32 ? nullptr : native_y.as<bf16>(), sh.f32 ? native_y.as<float>() : nullptr, sh.N,
                                   scratch.p, scratch.n, st, selected), "benchmark MXTC dispatch");
      };
      vector(0); native(0); CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> a(size_t(M)*sh.N), b(a.size());
      if (sh.f32) {
        CUDA_CHECK(cudaMemcpy(a.data(), y.p, a.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), native_y.p, b.size()*4, cudaMemcpyDeviceToHost));
      } else {
        std::vector<bf16> ah(a.size()), bh(b.size());
        CUDA_CHECK(cudaMemcpy(ah.data(), y.p, ah.size()*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bh.data(), native_y.p, bh.size()*2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) { a[i] = bf2f(ah[i]); b[i] = bf2f(bh[i]); }
      }
      const double rel = error(a, b, M, sh.N, sh.N);
      require(rel < (sh.f32 ? 2e-5 : .004), "benchmark vector/MXTC parity");
      const double payload = double(size_t(sh.N)*sh.K) * (33.0/32) + size_t(M)*sh.K*2 +
                             size_t(M)*sh.N*(sh.f32 ? 4 : 2) + (sh.gather ? size_t(sh.N)*4 : 0);
      for (bool graph : {false, true}) {
        const double v = bench_time(vector, copies, graph, st), tc = bench_time(native, copies, graph, st);
        printf("  M=%d %-5s vector %9.2f us %8.1f GB/s | MXTC %9.2f us %8.1f GB/s | ratio %.3f | rel %.3g\n",
               M, graph ? "graph" : "eager", v, payload/(v*1000), tc, payload/(tc*1000), tc/v, rel);
      }
    }
  }
  CUDA_CHECK(cudaStreamDestroy(st));
}

int main(int argc, char** argv) {
  try {
    bool full = false, timing = false;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--full") == 0) full = true;
      else if (std::strcmp(argv[i], "--bench") == 0) timing = true;
      else throw std::runtime_error("usage: test_glm_mxfp8 [--full] [--bench]");
    }
    check_expansion();
    check_qkv();
    for (int M = 1; M <= 16; ++M) {
      run(M, 64, 256, false, false, M == 1 || M == 16);
      run(M, 64, 256, true, true, M == 9);
      run(M, 64, 256, false, false, M == 3, true);
      run(M, 7, 32, true, false, false, true);
    }
    // Use --full on the GPU test host for every production projection class and the 64K draft vocabulary.
    if (full) {
      for (auto [N, K] : std::vector<std::pair<int,int>>{{24576,4096}, {8192,4096}, {4096,8192}, {12288,4096}, {4096,12288}, {16384,1536}, {32768,512}, {154880,4096}})
        for (int M : {1, 2, 3, 4, 8, 9, 16}) run(M, N, K, false, false, false);
      run(1, 65536, 4096, true, false, true);
    }
    require(!k::mxtc_gemv_bf16in(nullptr, 128, nullptr, nullptr, 17, 8, 128, nullptr, nullptr, 8, nullptr, 0, nullptr), "shape rejection");
    if (timing) bench();
    puts("test_glm_mxfp8: PASS"); return 0;
  } catch (const std::exception& e) { fprintf(stderr, "test_glm_mxfp8: FAIL: %s\n", e.what()); return 1; }
}
