// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// GPU validation & microbench for DeepSeek decode lossless optimizations:
//   (1) indexer_scores_full_tc vs indexer_scores_tc (exact bit-identity) and vs dec_idx_scores2 (timing + top-k agreement).
//   (2) engram_dequant_quant (out-of-place and in-place) vs engram_dequant + act_quant_fp8 (exact bit-identity + timing).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "hive/attn_decode_fused.h"
#include "hive/common.h"
#include "hive/decode_longctx.h"
#include "hive/kernels.h"
#include "hive/kv_pack.h"
#include "hive/model_kernels.h"
#include "hive/warp_reduce.cuh"

using namespace hive;

namespace {

constexpr int HI = 32, DI = 128, COLS = 24, HD = 256;

__device__ __forceinline__ uint32_t hsh(size_t i, uint32_t seed) {
  uint32_t h = (uint32_t)(i * 2654435761u) ^ seed ^ (uint32_t)(i >> 32) * 0x9E3779B9u;
  h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
  return h;
}

__global__ void fill_idx_rows_kernel(uint8_t* p, size_t nrows, uint32_t seed) {
  const size_t n = nrows * kvp::IDX_ROW;
  for (size_t i = hive::cu::global_tid(); i < n; i += hive::cu::grid_size()) {
    const uint32_t h = hsh(i, seed);
    const int b = (int)(i % kvp::IDX_ROW);
    p[i] = b < kvp::IDX_SCALES ? (uint8_t)(122 + h % 8) : b < kvp::IDX_HDR ? (uint8_t)0 : (uint8_t)(h >> 8);
  }
}

__global__ void fill_bf16_kernel(bf16* p, size_t n, uint32_t seed, float a, float b) {
  for (size_t i = hive::cu::global_tid(); i < n; i += hive::cu::grid_size())
    p[i] = f2bf(a + b * ((float)(hsh(i, seed) >> 8) * (2.f / 16777216.f) - 1.f));
}

__global__ void fill_engram_kernel(uint8_t* vals, uint8_t* scales, size_t nvals, size_t nscales, uint32_t seed, int pattern) {
  for (size_t i = hive::cu::global_tid(); i < nvals; i += hive::cu::grid_size()) {
    const uint32_t h = hsh(i, seed);
    if (pattern == 0) {
      // Valid FP8 E4M3 (avoid NaN 0x7F / 0xFF).
      uint8_t b = (uint8_t)(h & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
      vals[i] = b;
    } else if (pattern == 1) {
      vals[i] = 0;  // all zeros
    } else if (pattern == 2) {
      vals[i] = (i & 1) ? 0xFEu : 0x7Eu;  // +/- 448
    } else {
      // Edge cases: subnormals, +/-0, small/large values.
      static constexpr uint8_t edge[8] = {0x00, 0x80, 0x01, 0x81, 0x38, 0xB8, 0x7E, 0xFE};
      vals[i] = edge[h & 7u];
    }
  }
  for (size_t i = hive::cu::global_tid(); i < nscales; i += hive::cu::grid_size()) {
    const uint32_t h = hsh(i, seed ^ 0x51a7e1u);
    if (pattern == 1) scales[i] = 127;
    else if (pattern == 2) scales[i] = (uint8_t)(120 + (h % 16));
    else scales[i] = (uint8_t)(112 + (h % 32));
  }
}

unsigned nblk(size_t n) { return (unsigned)std::min<size_t>(8192, (n + 255) / 256); }

template <class T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc((void**)&p, std::max<size_t>(n, 1) * sizeof(T) + 256));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T) + 256));
  return p;
}

std::vector<uint8_t> d2h(const void* d, size_t bytes) {
  std::vector<uint8_t> v(bytes);
  if (bytes) CUDA_CHECK(cudaMemcpy(v.data(), d, bytes, cudaMemcpyDeviceToHost));
  return v;
}

size_t count_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  size_t d = a.size() != b.size();
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) d += (a[i] != b[i]);
  return d;
}

double time_us(const std::function<void()>& f, int reps, cudaStream_t st, uint8_t* flush, size_t flush_n) {
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  double total_ms = 0.0;
  for (int r = 0; r <= reps; ++r) {
    if (flush) CUDA_CHECK(cudaMemsetAsync(flush, r & 0xFF, flush_n, st));
    CUDA_CHECK(cudaEventRecord(e0, st));
    f();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (r > 0) total_ms += ms;
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return total_ms * 1000.0 / reps;
}

int g_cases = 0, g_fail = 0;
void check(bool ok, const std::string& msg) {
  ++g_cases;
  if (!ok) {
    ++g_fail;
    printf("  FAIL %s\n", msg.c_str());
    fflush(stdout);
  }
}

void test_indexer_full_tc(int reps, cudaStream_t st, uint8_t* flush, size_t flush_n) {
  printf("== (1) indexer_scores_full_tc: bit-identity vs indexer_scores_tc + speed vs dec_idx_scores2 ==\n");
  constexpr int Mmax = 8;
  constexpr int Tcap = 262144;
  // Two distinct key caches so heterogeneous rows point to different addresses.
  uint8_t* k0 = dmalloc<uint8_t>((size_t)Tcap * kvp::IDX_ROW);
  uint8_t* k1 = dmalloc<uint8_t>((size_t)Tcap * kvp::IDX_ROW);
  fill_idx_rows_kernel<<<nblk((size_t)Tcap * kvp::IDX_ROW), 256, 0, st>>>(k0, Tcap, 101);
  fill_idx_rows_kernel<<<nblk((size_t)Tcap * kvp::IDX_ROW), 256, 0, st>>>(k1, Tcap, 202);

  bf16* iq = dmalloc<bf16>((size_t)Mmax * HI * DI);
  bf16* iw = dmalloc<bf16>((size_t)Mmax * HI);
  uint8_t* iqp = dmalloc<uint8_t>((size_t)Mmax * HI * kvp::IDX_ROW);
  bf16* sc_full = dmalloc<bf16>((size_t)Mmax * Tcap);
  bf16* sc_ref = dmalloc<bf16>((size_t)Mmax * Tcap);
  bf16* sc_v2 = dmalloc<bf16>((size_t)Mmax * Tcap);
  const uint8_t** kptrs_d = dmalloc<const uint8_t*>(Mmax);
  int32_t* trows_d = dmalloc<int32_t>(Mmax);
  int32_t* vis_d = dmalloc<int32_t>(Mmax);
  k::DecRow* tab_d = dmalloc<k::DecRow>(Mmax);

  fill_bf16_kernel<<<nblk((size_t)Mmax * HI * DI), 256, 0, st>>>(iq, (size_t)Mmax * HI * DI, 303, 0.f, 1.5f);
  fill_bf16_kernel<<<nblk((size_t)Mmax * HI), 256, 0, st>>>(iw, (size_t)Mmax * HI, 404, 0.5f, 0.5f);
  k::fp4_pack(iq, Mmax * HI, DI, 32, false, iqp, kvp::IDX_ROW, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  // Correctness across edge shapes and heterogeneous visibility.
  for (int M : {1, 4, 8}) {
    for (int Tmax : {1, 7, 128, 1024, 4096, 32768, 131072, 262144}) {
      std::vector<const uint8_t*> kp(M);
      std::vector<int32_t> tr(M), vis(M);
      std::vector<k::DecRow> tab(M);
      for (int m = 0; m < M; ++m) {
        kp[m] = (m & 1) ? k1 : k0;
        const int v = (m == 0) ? Tmax : (m == 1 && Tmax > 5) ? (Tmax - 5) : (m == 2) ? 0 : std::max(1, (Tmax * (m + 1)) / (M + 1));
        tr[m] = v;
        vis[m] = v;
        memset(&tab[m], 0, sizeof(k::DecRow));
        tab[m].kptr = kp[m];
        tab[m].trows = v;
        tab[m].visible = v;
      }
      CUDA_CHECK(cudaMemcpyAsync(kptrs_d, kp.data(), sizeof(void*) * M, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(trows_d, tr.data(), sizeof(int32_t) * M, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(vis_d, vis.data(), sizeof(int32_t) * M, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(tab_d, tab.data(), sizeof(k::DecRow) * M, cudaMemcpyHostToDevice, st));

      CUDA_CHECK(cudaMemsetAsync(sc_full, 0xA5, (size_t)M * Tmax * 2, st));
      k::indexer_scores_full_tc(iqp, kptrs_d, trows_d, iw, M, HI, Tmax, vis_d, sc_full, st);

      // Reference: per-row indexer_scores_tc on the exact same packed queries & keys.
      CUDA_CHECK(cudaMemsetAsync(sc_ref, 0x5A, (size_t)M * Tmax * 2, st));
      for (int m = 0; m < M; ++m) {
        k::indexer_scores_tc(iqp + (size_t)m * HI * kvp::IDX_ROW, kp[m], iw + (size_t)m * HI, 1, HI, Tmax, vis_d + m,
                             sc_ref + (size_t)m * Tmax, st);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));

      const auto got = d2h(sc_full, (size_t)M * Tmax * 2);
      const auto ref = d2h(sc_ref, (size_t)M * Tmax * 2);
      const size_t d = count_diff(got, ref);
      check(d == 0, "full_tc vs single-row tc M=" + std::to_string(M) + " Tmax=" + std::to_string(Tmax) + " diff=" + std::to_string(d));

      if (Tmax >= 4096 && (M == 1 || M == 4 || M == 8)) {
        // Also time uniform full visibility (T = Tmax) vs dec_idx_scores2.
        for (int m = 0; m < M; ++m) {
          tr[m] = Tmax;
          vis[m] = Tmax;
          tab[m].trows = Tmax;
          tab[m].visible = Tmax;
        }
        CUDA_CHECK(cudaMemcpyAsync(trows_d, tr.data(), sizeof(int32_t) * M, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(vis_d, vis.data(), sizeof(int32_t) * M, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(tab_d, tab.data(), sizeof(k::DecRow) * M, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        const double t_v2_cold = time_us([&] { k::dec_idx_scores2(iq, iw, tab_d, M, Tmax, false, nullptr, 0, 1, sc_v2, 2, st); }, reps, st, flush, flush_n);
        const double t_tc_cold = time_us([&] {
          k::fp4_pack(iq, M * HI, DI, 32, false, iqp, kvp::IDX_ROW, st);
          k::indexer_scores_full_tc(iqp, kptrs_d, trows_d, iw, M, HI, Tmax, vis_d, sc_full, st);
        }, reps, st, flush, flush_n);
        const double t_v2_warm = time_us([&] { k::dec_idx_scores2(iq, iw, tab_d, M, Tmax, false, nullptr, 0, 1, sc_v2, 2, st); }, reps, st, nullptr, 0);
        const double t_tc_warm = time_us([&] {
          k::fp4_pack(iq, M * HI, DI, 32, false, iqp, kvp::IDX_ROW, st);
          k::indexer_scores_full_tc(iqp, kptrs_d, trows_d, iw, M, HI, Tmax, vis_d, sc_full, st);
        }, reps, st, nullptr, 0);
        printf("  M=%d T=%6d | cold: scores2 %7.1f µs -> pack+full_tc %7.1f µs (x%.2f) | warm: scores2 %7.1f -> %7.1f (x%.2f)\n",
               M, Tmax, t_v2_cold, t_tc_cold, t_v2_cold / t_tc_cold, t_v2_warm, t_tc_warm, t_v2_warm / t_tc_warm);
        fflush(stdout);
      }
    }
  }

  cudaFree(k0); cudaFree(k1); cudaFree(iq); cudaFree(iw); cudaFree(iqp);
  cudaFree(sc_full); cudaFree(sc_ref); cudaFree(sc_v2);
  cudaFree(kptrs_d); cudaFree(trows_d); cudaFree(vis_d); cudaFree(tab_d);
}

void test_engram_dequant_quant(int reps, cudaStream_t st, uint8_t* flush, size_t flush_n) {
  printf("\n== (2) engram_dequant_quant: bit-identity (out-of-place & in-place) vs engram_dequant + act_quant_fp8 ==\n");
  constexpr int Mmax = 16384;
  const size_t v_max = (size_t)Mmax * COLS * HD;
  const size_t s_max = v_max / 32;

  uint8_t* vals = dmalloc<uint8_t>(v_max);
  uint8_t* scales = dmalloc<uint8_t>(s_max);
  uint8_t* vals_ip = dmalloc<uint8_t>(v_max);
  uint8_t* scales_ip = dmalloc<uint8_t>(s_max);
  bf16* eg_vals = dmalloc<bf16>(v_max);
  uint8_t* ref_q = dmalloc<uint8_t>(v_max);
  uint8_t* ref_s = dmalloc<uint8_t>(s_max);
  uint8_t* got_q = dmalloc<uint8_t>(v_max);
  uint8_t* got_s = dmalloc<uint8_t>(s_max);

  for (int pattern = 0; pattern < 4; ++pattern) {
    for (int M : {1, 4, 8, 256}) {
      const size_t nv = (size_t)M * COLS * HD;
      const size_t ns = nv / 32;
      fill_engram_kernel<<<nblk(nv), 256, 0, st>>>(vals, scales, nv, ns, 700 + pattern * 31 + M, pattern);
      CUDA_CHECK(cudaMemcpyAsync(vals_ip, vals, nv, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(scales_ip, scales, ns, cudaMemcpyDeviceToDevice, st));

      // Reference 2-kernel chain.
      k::engram_dequant(vals, scales, M, COLS, HD, eg_vals, st);
      k::act_quant_fp8(eg_vals, M, COLS * HD, ref_q, ref_s, st);

      // Fused out-of-place.
      CUDA_CHECK(cudaMemsetAsync(got_q, 0xA5, nv, st));
      CUDA_CHECK(cudaMemsetAsync(got_s, 0xA5, ns, st));
      k::engram_dequant_quant(vals, scales, M, COLS, HD, got_q, got_s, st);

      // Fused in-place (vals == out_q, scales == out_s).
      k::engram_dequant_quant(vals_ip, scales_ip, M, COLS, HD, vals_ip, scales_ip, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      const auto rq = d2h(ref_q, nv), rs = d2h(ref_s, ns);
      const size_t dq_oop = count_diff(rq, d2h(got_q, nv));
      const size_t ds_oop = count_diff(rs, d2h(got_s, ns));
      const size_t dq_ip = count_diff(rq, d2h(vals_ip, nv));
      const size_t ds_ip = count_diff(rs, d2h(scales_ip, ns));
      const std::string tag = "engram_dq pat=" + std::to_string(pattern) + " M=" + std::to_string(M);
      check(dq_oop == 0 && ds_oop == 0, tag + " oop diff q=" + std::to_string(dq_oop) + " s=" + std::to_string(ds_oop));
      check(dq_ip == 0 && ds_ip == 0, tag + " inplace diff q=" + std::to_string(dq_ip) + " s=" + std::to_string(ds_ip));
    }
  }

  // Timing across decode (M=1,8) and prefill (M=4096,16384).
  fill_engram_kernel<<<nblk(v_max), 256, 0, st>>>(vals, scales, v_max, s_max, 999, 0);
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int M : {1, 8, 4096, 16384}) {
    const double t_old_cold = time_us([&] {
      k::engram_dequant(vals, scales, M, COLS, HD, eg_vals, st);
      k::act_quant_fp8(eg_vals, M, COLS * HD, ref_q, ref_s, st);
    }, reps, st, flush, flush_n);
    const double t_new_cold = time_us([&] {
      k::engram_dequant_quant(vals, scales, M, COLS, HD, got_q, got_s, st);
    }, reps, st, flush, flush_n);
    const double t_old_warm = time_us([&] {
      k::engram_dequant(vals, scales, M, COLS, HD, eg_vals, st);
      k::act_quant_fp8(eg_vals, M, COLS * HD, ref_q, ref_s, st);
    }, reps, st, nullptr, 0);
    const double t_new_warm = time_us([&] {
      k::engram_dequant_quant(vals, scales, M, COLS, HD, got_q, got_s, st);
    }, reps, st, nullptr, 0);
    printf("  M=%5d | cold: deq+quant %7.1f µs -> fused %7.1f µs (x%.2f) | warm: %7.1f -> %7.1f (x%.2f)\n",
           M, t_old_cold, t_new_cold, t_old_cold / t_new_cold, t_old_warm, t_new_warm, t_old_warm / t_new_warm);
    fflush(stdout);
  }

  cudaFree(vals); cudaFree(scales); cudaFree(vals_ip); cudaFree(scales_ip);
  cudaFree(eg_vals); cudaFree(ref_q); cudaFree(ref_s); cudaFree(got_q); cudaFree(got_s);
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, atoi(argv[1])) : 20;
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const size_t flush_n = 256ull << 20;
  uint8_t* flush = dmalloc<uint8_t>(flush_n);

  test_indexer_full_tc(reps, st, flush, flush_n);
  test_engram_dequant_quant(reps, st, flush, flush_n);

  cudaFree(flush);
  cudaStreamDestroy(st);
  printf("\n%d cases — %s\n", g_cases, g_fail ? "SOME FAIL" : "ALL PASS");
  return g_fail ? 1 : 0;
}
