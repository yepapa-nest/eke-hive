// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Run on a CUDA SM120 host: test_glm_dsa_fp8_kv [long_context=262147]. No model files needed.
// Optional full-runtime snapshot test (loads the checkpoint and experts):
//   HIVE_GLM_KV_FP8=0|1 HIVE_SLEEP_VMM=1 test_glm_dsa_fp8_kv --runtime <checkpoint>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "hive/devbuf.h"
#include "hive/glm/dsa.h"
#include "hive/glm/hived_family.h"
#include "hive/grow_buf.h"
#include "hive/host_image.h"

using namespace hive;
using namespace hive::glm;

namespace {
struct MiniShapeAr {
  std::string s;
  template <class T> void i64(const T&) { s += "i64;"; }
  template <class T> void u32(const T&) { s += "u32;"; }
  template <class T> void flag(const T&) { s += "flag;"; }
  template <class T> void vi32(const T&) { s += "vi32;"; }
  template <class T> void vi64(const T&) { s += "vi64;"; }
  template <class T> void bufs(const T& v) { s += "bufs=" + std::to_string(v.size()) + ";"; }
};

int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) { ++failures; fprintf(stderr, "FAIL: %s\n", what); }
}
template <class T> std::vector<T> download(const T* p, size_t n) {
  std::vector<T> out(n);
  if (n) CUDA_CHECK(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}
std::vector<uint8_t> bytes(const void* p, size_t n) { return download(static_cast<const uint8_t*>(p), n); }

// Stateless Gaussian inputs; RMS-normalized latents include occasional 12-sigma outliers.
__device__ uint32_t mix(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
__device__ float normal(size_t i, uint32_t seed) {
  const float u = ((mix((uint32_t)i ^ seed) >> 8) + 0.5f) * (1.f / 16777216.f);
  const float v = ((mix((uint32_t)i ^ seed ^ 0x9e3779b9u) >> 8) + 0.5f) * (1.f / 16777216.f);
  return sqrtf(-2.f * logf(u)) * cosf(6.28318530718f * v);
}
__global__ void normal_kernel(bf16* p, size_t n, uint32_t seed, float sigma) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = f2bf(normal(i, seed) * sigma);
}
__global__ void latent_kernel(bf16* p, int rows, uint32_t seed) {
  __shared__ float sums[8];
  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31;
  if (r >= rows) return;
  float x[2], ss = 0.f;
  for (int j = 0; j < 2; ++j) {
    const size_t i = (size_t)r * kDsaLat + t + j * 256;
    x[j] = normal(i, seed);
    if (mix((uint32_t)i ^ 17u) % 1024 == 0) x[j] = copysignf(12.f, x[j]);
    ss += x[j] * x[j];
  }
  for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  if (!lane) sums[t >> 5] = ss;
  __syncthreads();
  ss = 0.f;
  for (int j = 0; j < 8; ++j) ss += sums[j];
  const float inv = rsqrtf(ss / kDsaLat + 1e-6f);
  for (int j = 0; j < 2; ++j) p[(size_t)r * kDsaLat + t + j * 256] = f2bf(x[j] * inv);
}
void fill(DevBuf& b, size_t n, uint32_t seed, float sigma = 1.f) {
  b.alloc(n * sizeof(bf16));
  normal_kernel<<<256, 256>>>(b.as<bf16>(), n, seed, sigma);
  CUDA_CHECK(cudaGetLastError());
}

struct Cache {
  GrowBuf c;
  DevBuf ki, gs, pool;
  DsaSeqCache view{};
  Cache(int cap, bool fp8) {
    c.reserve((size_t)cap * dsa_latent_row_bytes(fp8));
    HIVE_CHECK(c.ensure((size_t)cap * dsa_latent_row_bytes(fp8)), "test cache allocation");
    ki.alloc((size_t)cap * kDsaIdxDim * 2); gs.alloc(ki.n);
    pool.alloc((size_t)(cap / kDsaPool + 1) * kDsaIdxDim * 2);
    view = {fp8 ? nullptr : c.as<bf16>(), ki.as<bf16>(), gs.as<bf16>(), pool.as<bf16>(), cap, fp8 ? c.as<uint8_t>() : nullptr};
    CUDA_CHECK(cudaMemset(c.p, 0xa5, (size_t)cap * dsa_latent_row_bytes(fp8)));
  }
  DsaDecodeRow row(int pos) const { return {view.c, view.kI, view.gs, view.pooled, pos, view.c_fp8}; }
};

void quality(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
  double aa = 0, bb = 0, ab = 0, err = 0;
  HIVE_CHECK(a.size() == b.size(), "quality shapes");
  for (size_t i = 0; i < a.size(); ++i) {
    aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; ab += (double)a[i] * b[i];
    const double d = (double)a[i] - b[i]; err += d * d;
  }
  const double cosine = ab / std::sqrt(std::max(aa * bb, 1e-60)), rel = std::sqrt(err / std::max(aa, 1e-60));
  printf("  %s: cosine %.8f, relative L2 %.6f\n", label, cosine, rel);
  expect(std::isfinite(cosine) && cosine > 0.9995, "cosine > 0.9995");
  expect(std::isfinite(rel) && rel < 0.032, "relative L2 < 0.032");
}
void outputs(const DevBuf& a, const DevBuf& b, int rows, const char* label) {
  const size_t width = (size_t)kDsaHeads * kDsaVDim, n = (size_t)rows * width;
  const auto ah = download(a.as<bf16>(), n), bh = download(b.as<bf16>(), n);
  std::vector<float> af(n), bf(n);
  for (size_t i = 0; i < n; ++i) { af[i] = bf2f(ah[i]); bf[i] = bf2f(bh[i]); }
  quality(af, bf, label);
}

// Independent host decoding also checks group scales and the quantized bytes against the host RNE implementation.
void roundtrip(const Cache& c, const bf16* input, int pos, int rows, bool measure = true) {
  const auto raw = bytes(c.view.c_fp8 + (size_t)pos * kDsaFp8RowBytes, (size_t)rows * kDsaFp8RowBytes);
  const auto ref = download(input, (size_t)rows * kDsaLat);
  std::vector<float> original(ref.size()), restored(ref.size());
  bool scales_ok = true, codes_ok = true, max_ok = true;
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row = raw.data() + (size_t)r * kDsaFp8RowBytes;
    for (int g = 0; g < kDsaFp8Groups; ++g) {
      float scale, amax = 0;
      std::memcpy(&scale, row + kDsaLat + g * sizeof(float), sizeof(float));
      for (int j = 0; j < kDsaFp8Group; ++j) amax = std::max(amax, std::fabs(bf2f(ref[(size_t)r * kDsaLat + g * kDsaFp8Group + j])));
      const float want = amax > 0 ? std::max(amax / 448.f, 1e-30f) : 1.f;
      scales_ok &= std::isfinite(scale) && scale > 0 && std::fabs(scale - want) <= want * 2e-7f;
      for (int j = 0; j < kDsaFp8Group; ++j) {
        const int col = g * kDsaFp8Group + j;
        const size_t i = (size_t)r * kDsaLat + col;
        original[i] = bf2f(ref[i]); restored[i] = e4m3_to_f32(row[col]) * scale;
        codes_ok &= row[col] == f32_to_e4m3_host(original[i] / scale);
        if (std::fabs(original[i]) == amax) max_ok &= std::fabs(original[i] - restored[i]) <= std::max(amax * 2e-7f, 1e-30f);
      }
    }
  }
  expect(scales_ok, "FP32 group scales match host maxima");
  expect(codes_ok, "E4M3 codes match independent host RNE conversion");
  expect(max_ok, "group outliers preserved without range clipping");
  if (measure) quality(original, restored, "latent round trip");
}

void edge_roundtrip(const DsaLayerW& w) {
  Cache c(9, true);
  std::vector<bf16> h(9 * kDsaLat, f2bf(0));
  for (int r = 1; r < 9; ++r)
    for (int g = 0; g < kDsaFp8Groups; ++g)
      for (int j = 0; j < kDsaFp8Group; ++j) {
        const float magnitude = std::pow(10.f, (float)(g * 5 - 25));
        h[(size_t)r * kDsaLat + g * kDsaFp8Group + j] = f2bf((j == r ? -448.f : (float)(j - 31)) * magnitude);
      }
  DevBuf input(h.size() * 2), ki(9 * kDsaIdxDim * 2), gs(ki.n);
  CUDA_CHECK(cudaMemcpy(input.p, h.data(), input.n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(ki.p, 0, ki.n)); CUDA_CHECK(cudaMemset(gs.p, 0, gs.n));
  dsa_append(w, c.view, 0, 9, input.as<bf16>(), ki.as<bf16>(), gs.as<bf16>(), nullptr);
  roundtrip(c, input.as<bf16>(), 0, 9, false);
}

void run_case(const DsaLayerW& w, int ctx, int nq) {
  printf("context %d, prefill queries %d\n", ctx, nq);
  constexpr int M = 8;
  const int cap = ctx + M;
  Cache bf(cap, false), fp(cap, true);
  DevBuf c((size_t)cap * kDsaLat * 2), ki, gs, q, qi;
  latent_kernel<<<cap, 256>>>(c.as<bf16>(), cap, 123u + ctx);
  CUDA_CHECK(cudaGetLastError());
  fill(ki, (size_t)cap * kDsaIdxDim, 19); fill(gs, (size_t)cap * kDsaIdxDim, 27, 0.5f);
  const int queries = std::max(nq, M);
  fill(q, (size_t)queries * kDsaHeads * kDsaQkDim, 29);
  fill(qi, (size_t)queries * kDsaIdxHeads * kDsaIdxDim, 31);
  std::vector<float> hw((size_t)queries * kDsaIdxHeads);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.25f + 0.1f * std::sin((float)i);
  DevBuf wi(hw.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpy(wi.p, hw.data(), wi.n, cudaMemcpyHostToDevice));
  DevBuf idx0((size_t)queries * kDsaIdxWidth * 4), idx1(idx0.n);
  DevBuf out0((size_t)queries * kDsaHeads * kDsaVDim * 2), out1(out0.n);
  const size_t ws_n = std::max({dsa_select_ws_bytes(nq, cap), dsa_attention_ws_bytes(nq),
                               dsa_select_decode_ws_bytes(M, cap), dsa_attention_decode_ws_bytes(M)});
  DevBuf ws(ws_n);
  // Complete a pool across two appends, and leave an incomplete tail at long contexts.
  for (Cache* cache : {&bf, &fp}) {
    dsa_append(w, cache->view, 0, 3, c.as<bf16>(), ki.as<bf16>(), gs.as<bf16>(), nullptr);
    dsa_append(w, cache->view, 3, ctx - 3, c.as<bf16>() + 3 * kDsaLat, ki.as<bf16>() + 3 * kDsaIdxDim,
               gs.as<bf16>() + 3 * kDsaIdxDim, nullptr);
  }
  expect(bytes(bf.c.p, (size_t)ctx * kDsaLat * 2) == bytes(c.p, (size_t)ctx * kDsaLat * 2), "BF16 append is a byte-exact copy");
  roundtrip(fp, c.as<bf16>() + (size_t)(ctx - std::min(ctx, 64)) * kDsaLat, ctx - std::min(ctx, 64), std::min(ctx, 64));
  expect(bytes(bf.ki.p, (size_t)ctx * kDsaIdxDim * 2) == bytes(fp.ki.p, (size_t)ctx * kDsaIdxDim * 2), "indexer keys unchanged");
  expect(bytes(bf.gs.p, (size_t)ctx * kDsaIdxDim * 2) == bytes(fp.gs.p, (size_t)ctx * kDsaIdxDim * 2), "pool gates unchanged");
  expect(bytes(bf.pool.p, (size_t)(ctx / 4) * kDsaIdxDim * 2) == bytes(fp.pool.p, (size_t)(ctx / 4) * kDsaIdxDim * 2), "pooled keys unchanged");
  dsa_select(bf.view, ctx - nq, nq, qi.as<bf16>(), wi.as<float>(), idx0.as<int32_t>(), ws.p, ws.n, nullptr);
  dsa_select(fp.view, ctx - nq, nq, qi.as<bf16>(), wi.as<float>(), idx1.as<int32_t>(), ws.p, ws.n, nullptr);
  expect(bytes(idx0.p, (size_t)nq * kDsaIdxWidth * 4) == bytes(idx1.p, (size_t)nq * kDsaIdxWidth * 4), "prefill selection byte equality");
  dsa_attention(w, bf.view, ctx - nq, nq, q.as<bf16>(), idx0.as<int32_t>(), out0.as<bf16>(), ws.p, ws.n, nullptr);
  dsa_attention(w, fp.view, ctx - nq, nq, q.as<bf16>(), idx1.as<int32_t>(), out1.as<bf16>(), ws.p, ws.n, nullptr);
  outputs(out0, out1, nq, "prefill attention");
  if (nq >= 32) {
    const size_t out_bytes = size_t(nq) * kDsaHeads * kDsaVDim * 2;
    const auto packed_result = bytes(out1.p, out_bytes);
    DevBuf unpacked(size_t(ctx) * kDsaLat * 2);
    dsa_attention(w, fp.view, ctx - nq, nq, q.as<bf16>(), idx1.as<int32_t>(), out1.as<bf16>(), ws.p, ws.n, nullptr, unpacked.p, unpacked.n);
    expect(bytes(out1.p, out_bytes) == packed_result, "staged FP16 latents preserve packed FP8 attention bit for bit");
    // Insufficient scratch must take the packed fallback without touching the allocation.
    CUDA_CHECK(cudaMemset(unpacked.p, 0xa5, unpacked.n));
    dsa_attention(w, fp.view, ctx - nq, nq, q.as<bf16>(), idx1.as<int32_t>(), out1.as<bf16>(), ws.p, ws.n, nullptr, unpacked.p, unpacked.n - 1);
    expect(bytes(out1.p, out_bytes) == packed_result, "small latent scratch preserves packed fallback");
    const auto untouched = bytes(unpacked.p, unpacked.n);
    expect(std::all_of(untouched.begin(), untouched.end(), [](uint8_t b) { return b == 0xa5; }), "small latent scratch untouched");
  }
  // Force workspace chunking (q0 > 0), with one split, using the same selected rows.
  if (nq > 8) {
    const size_t small = 4ull * kDsaHeads * kDsaLat * 2;
    dsa_attention(w, fp.view, ctx - nq, nq, q.as<bf16>(), idx1.as<int32_t>(), out1.as<bf16>(), ws.p, small, nullptr);
    outputs(out0, out1, nq, "prefill with one-query workspace");
    const size_t out_bytes = size_t(nq) * kDsaHeads * kDsaVDim * 2;
    const auto chunked = bytes(out1.p, out_bytes);
    DevBuf unpacked(size_t(ctx) * kDsaLat * 2);
    dsa_attention(w, fp.view, ctx - nq, nq, q.as<bf16>(), idx1.as<int32_t>(), out1.as<bf16>(), ws.p, small, nullptr, unpacked.p, unpacked.n);
    expect(bytes(out1.p, out_bytes) == chunked, "staged latents preserve attention workspace chunking");
  }
  // Single-stream decode and multi-row verify use device descriptors; verify rows share their sequence's cache.
  DevBuf table0(M * sizeof(DsaDecodeRow)), table1(table0.n);
  for (int rows : {1, M}) {
    std::vector<DsaDecodeRow> r0, r1;
    for (int r = 0; r < rows; ++r) { r0.push_back(bf.row(ctx + r)); r1.push_back(fp.row(ctx + r)); }
    CUDA_CHECK(cudaMemcpy(table0.p, r0.data(), rows * sizeof(DsaDecodeRow), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(table1.p, r1.data(), rows * sizeof(DsaDecodeRow), cudaMemcpyHostToDevice));
    for (DevBuf* tab : {&table0, &table1})
      dsa_append_decode(w, tab->as<DsaDecodeRow>(), rows, c.as<bf16>() + (size_t)ctx * kDsaLat,
                        ki.as<bf16>() + (size_t)ctx * kDsaIdxDim, gs.as<bf16>() + (size_t)ctx * kDsaIdxDim, nullptr);
    dsa_select_decode(table0.as<DsaDecodeRow>(), rows, ctx + rows, qi.as<bf16>(), wi.as<float>(), idx0.as<int32_t>(), ws.p, ws.n, nullptr);
    dsa_select_decode(table1.as<DsaDecodeRow>(), rows, ctx + rows, qi.as<bf16>(), wi.as<float>(), idx1.as<int32_t>(), ws.p, ws.n, nullptr);
    expect(bytes(idx0.p, (size_t)rows * kDsaIdxWidth * 4) == bytes(idx1.p, (size_t)rows * kDsaIdxWidth * 4), "decode selection byte equality");
    dsa_attention_decode(w, table0.as<DsaDecodeRow>(), rows, q.as<bf16>(), idx0.as<int32_t>(), out0.as<bf16>(), ws.p, ws.n, nullptr);
    dsa_attention_decode(w, table1.as<DsaDecodeRow>(), rows, q.as<bf16>(), idx1.as<int32_t>(), out1.as<bf16>(), ws.p, ws.n, nullptr);
    outputs(out0, out1, rows, rows == 1 ? "decode attention" : "verify attention");
    // Same FP8 rows read through the single-sequence API (also the MTP draft attention path).
    dsa_attention(w, fp.view, ctx, rows, q.as<bf16>(), idx1.as<int32_t>(), out0.as<bf16>(), ws.p, ws.n, nullptr);
    expect(bytes(out0.p, (size_t)rows * kDsaHeads * kDsaVDim * 2) == bytes(out1.p, (size_t)rows * kDsaHeads * kDsaVDim * 2),
           "prefill/decode descriptor parity");
    roundtrip(fp, c.as<bf16>() + (size_t)ctx * kDsaLat, ctx, rows);
  }
  // Different positions and cache formats in one launch. Each result must equal its independent API call.
  std::vector<DsaDecodeRow> mixed;
  for (int r = 0; r < M; ++r) mixed.push_back((r & 1) ? fp.row(ctx - r) : bf.row(ctx - r));
  std::vector<std::vector<uint8_t>> expected_rows;
  for (int r = 0; r < M; ++r) {
    const size_t stride = dsa_latent_row_bytes((r & 1) != 0);
    const Cache& source = (r & 1) ? fp : bf;
    expected_rows.push_back(bytes(source.c.as<uint8_t>() + (size_t)(ctx + r) * stride, stride));
  }
  CUDA_CHECK(cudaMemcpy(table0.p, mixed.data(), table0.n, cudaMemcpyHostToDevice));
  dsa_append_decode(w, table0.as<DsaDecodeRow>(), M, c.as<bf16>() + (size_t)ctx * kDsaLat,
                    ki.as<bf16>() + (size_t)ctx * kDsaIdxDim, gs.as<bf16>() + (size_t)ctx * kDsaIdxDim, nullptr);
  for (int r = 0; r < M; ++r) {
    const size_t stride = dsa_latent_row_bytes((r & 1) != 0);
    const Cache& target = (r & 1) ? fp : bf;
    expect(bytes(target.c.as<uint8_t>() + (size_t)(ctx - r) * stride, stride) == expected_rows[r], "mixed-format append byte equality");
  }
  dsa_select_decode(table0.as<DsaDecodeRow>(), M, cap, qi.as<bf16>(), wi.as<float>(), idx0.as<int32_t>(), ws.p, ws.n, nullptr);
  dsa_attention_decode(w, table0.as<DsaDecodeRow>(), M, q.as<bf16>(), idx0.as<int32_t>(), out0.as<bf16>(), ws.p, ws.n, nullptr);
  for (int r = 0; r < M; ++r)
    dsa_attention(w, (r & 1) ? fp.view : bf.view, ctx - r, 1, q.as<bf16>() + (size_t)r * kDsaHeads * kDsaQkDim,
                  idx0.as<int32_t>() + (size_t)r * kDsaIdxWidth, out1.as<bf16>() + (size_t)r * kDsaHeads * kDsaVDim, ws.p, ws.n, nullptr);
  // Different split counts may change the last BF16 bit.
  outputs(out0, out1, M, "mixed batch vs independent sequences");
  // Restore the actual packed values and scales, then require identical attention results.
  const auto saved = bytes(fp.c.p, (size_t)cap * kDsaFp8RowBytes);
  CUDA_CHECK(cudaMemset(fp.c.p, 0, saved.size()));
  CUDA_CHECK(cudaMemcpy(fp.c.p, saved.data(), saved.size(), cudaMemcpyHostToDevice));
  expect(bytes(fp.c.p, saved.size()) == saved, "packed latent snapshot/restore byte equality");
  dsa_attention_decode(w, table0.as<DsaDecodeRow>(), M, q.as<bf16>(), idx0.as<int32_t>(), out1.as<bf16>(), ws.p, ws.n, nullptr);
  expect(bytes(out0.p, (size_t)M * kDsaHeads * kDsaVDim * 2) == bytes(out1.p, (size_t)M * kDsaHeads * kDsaVDim * 2),
         "attention unchanged by packed snapshot/restore");
}

void snapshot_growth() {
  constexpr int cap = 16391, prefix_rows = 4097;
  const size_t stride = dsa_latent_row_bytes(true), prefix = prefix_rows * stride, total = cap * stride;
  GrowBuf b;
  b.reserve(total);
  HIVE_CHECK(b.ensure(prefix), "snapshot prefix allocation");
  void* const address = b.p;
  std::vector<uint8_t> pattern(total);
  for (size_t i = 0; i < total; ++i) pattern[i] = (uint8_t)((i * 37 + i / stride) & 255);
  CUDA_CHECK(cudaMemcpy(b.p, pattern.data(), prefix, cudaMemcpyHostToDevice));
  auto alloc = [](size_t n) { return std::shared_ptr<uint8_t>(new uint8_t[n], std::default_delete<uint8_t[]>()); };
  HostImageBuffer base, delta;
  base.extend(nullptr, prefix, alloc);
  CUDA_CHECK(cudaMemcpy(base.segments[0].data.get(), b.p, prefix, cudaMemcpyDeviceToHost));
  const size_t before = b.mapped, cost = b.grow_cost(total);
  HIVE_CHECK(b.ensure(total), "snapshot growth");
  expect(b.p == address && b.mapped - before == cost, "packed growth cost and stable address");
  CUDA_CHECK(cudaMemcpy(b.as<uint8_t>() + prefix, pattern.data() + prefix, total - prefix, cudaMemcpyHostToDevice));
  const size_t shared = delta.extend(&base, total, alloc);
  expect(shared == prefix && delta.segments[0].data == base.segments[0].data, "delta shares the exact prefix including scales");
  expect(bytes(b.p, shared) == std::vector<uint8_t>(pattern.begin(), pattern.begin() + shared), "delta verification byte equality");
  CUDA_CHECK(cudaMemcpy(delta.segments.back().data.get(), b.as<uint8_t>() + shared, total - shared, cudaMemcpyDeviceToHost));
  if (b.vmm()) expect(b.trim(prefix) > 0, "trim releases packed tail mappings");
  HIVE_CHECK(b.ensure(total), "snapshot regrowth");
  CUDA_CHECK(cudaMemset(b.p, 0, total));
  size_t off = 0;
  for (const auto& seg : delta.segments) { CUDA_CHECK(cudaMemcpy(b.as<uint8_t>() + off, seg.data.get(), seg.n, cudaMemcpyHostToDevice)); off += seg.n; }
  expect(b.p == address && bytes(b.p, total) == pattern, "delta restore after trim/regrow is byte exact");
  b.free(); b.reserve(total); HIVE_CHECK(b.ensure(total), "snapshot reallocation");
  off = 0;
  for (const auto& seg : delta.segments) { CUDA_CHECK(cudaMemcpy(b.as<uint8_t>() + off, seg.data.get(), seg.n, cudaMemcpyHostToDevice)); off += seg.n; }
  expect(bytes(b.p, total) == pattern, "snapshot restore after session eviction/recreation is byte exact");
}

std::vector<uint8_t> flatten(const HostImageBuffer& b) {
  std::vector<uint8_t> out;
  for (const auto& s : b.segments) out.insert(out.end(), s.data.get(), s.data.get() + s.n);
  return out;
}
void runtime_images(const char* ckpt) {
  namespace fam = hive::glm::fam;
  setenv("HIVE_CKPT_DELTA", "1", 1); setenv("HIVE_CKPT_VERIFY", "1", 1);
  setenv("HIVE_GLM_KV_BASE", "4096", 1); setenv("HIVE_GLM_KV_STEP", "4096", 1);
  fam::RuntimeOptions opt;
  opt.max_ctx = 16384; opt.max_chunk = 64; opt.max_batch = 1;
  fam::Model model(ckpt, -1, opt.max_ctx);
  fam::ExpertStore store(model.cfg(), model.n_loaded_layers(), 0, 1, 0, true);
  fam::Runtime rt(model, store, nullptr, opt);
  auto seq = rt.new_seq();
  HIVE_CHECK(!seq->cpu, "runtime snapshot test requires all layers on the GPU");
  const size_t row = dsa_latent_row_bytes(seq->kv_fp8);
  auto fill_seq = [&](int pos, int start) {
    auto part = [&](GrowBuf& b, size_t a, size_t z, int value) {
      if (!b.p) return;
      HIVE_CHECK(b.ensure(z), "runtime test maps cache rows");
      CUDA_CHECK(cudaMemset(b.as<uint8_t>() + a, value, z - a));
    };
    auto cache = [&](GrowBuf& c, GrowBuf& ki, GrowBuf& gs, GrowBuf& pool, int from) {
      part(c, from * row, pos * row, 0x21 + from % 17);
      part(ki, (size_t)from * 256, (size_t)pos * 256, 0x32); part(gs, (size_t)from * 256, (size_t)pos * 256, 0x43);
      part(pool, (size_t)(from / 4) * 256, (size_t)(pos / 4) * 256, 0x54);
    };
    for (size_t i = 0; i < seq->c.size(); ++i) cache(seq->c[i], seq->kI[i], seq->gs[i], seq->pooled[i], start);
    if (seq->h_last.p) {
      cache(seq->mtp_c, seq->mtp_kI, seq->mtp_gs, seq->mtp_pooled, std::min<int>(start, seq->mtp_written));
      CUDA_CHECK(cudaMemset(seq->h_last.p, 0x65, seq->h_last.n));
    }
    seq->pos = pos; seq->kv_tokens = pos; seq->tokens.resize(pos, 1); seq->mtp_written = pos - 2;
    seq->h_last_valid = seq->h_last.p != nullptr;
  };
  fam::SeqImage base, delta, restored, empty;
  rt.save_image(*seq, empty);
  fill_seq(4097, 0); rt.save_image(*seq, base);
  fill_seq(8195, 4097); rt.save_image(*seq, delta, &base);
  const size_t ci = seq->conv.size() * 2;
  expect(delta.bufs[ci].size() == 8195 * row, "runtime snapshot uses the packed latent stride");
  expect(delta.bufs[ci].segments.front().data == base.bufs[ci].segments.front().data, "runtime delta shares main latent prefix");
  if (seq->h_last.p) {
    const size_t mi = ci + seq->c.size() * 4;
    expect(delta.bufs[mi].segments.front().n == (size_t)base.mtp_written * row, "MTP delta shares only committed latent rows");
  }
  rt.trim_seq(*seq);
  rt.load_image(*seq, delta); rt.save_image(*seq, restored);
  expect(restored.bufs.size() == delta.bufs.size(), "runtime restored buffer count");
  for (size_t i = 0; i < delta.bufs.size(); ++i) expect(flatten(delta.bufs[i]) == flatten(restored.bufs[i]), "runtime trim/restore byte equality");
  // Mirror hived's level-2 session offload, followed by level-3 VMM release and wake at the same addresses.
  seq.reset();
  if (devmem::on()) {
    CUDA_CHECK(cudaDeviceSynchronize());
    HIVE_CHECK(devmem::release_all().ok, "runtime VMM sleep");
    HIVE_CHECK(devmem::restore_all().ok, "runtime VMM wake");
  }
  seq = rt.new_seq(); rt.load_image(*seq, delta); rt.save_image(*seq, restored);
  for (size_t i = 0; i < delta.bufs.size(); ++i) expect(flatten(delta.bufs[i]) == flatten(restored.bufs[i]), "runtime sleep/wake byte equality");
  // The FP8 tag changes even an empty image's persisted shape, while BF16 keeps the pre-existing count.
  const size_t old_count = seq->conv.size() * 2 + seq->c.size() * 4 + (seq->h_last.p ? 5 : 0);
  expect(empty.bufs.size() == old_count + (seq->kv_fp8 ? 1 : 0), "snapshot format discriminator");
  if (seq->kv_fp8) {
    auto wrong = delta; wrong.bufs.pop_back();
    bool rejected = false;
    try { rt.load_image(*seq, wrong); } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "reject BF16 image in an FP8 sequence before copying");
    MiniShapeAr fp_shape, bf_shape;
    empty.fields(fp_shape); empty.bufs.pop_back(); empty.fields(bf_shape);
    expect(fp_shape.s != bf_shape.s, "session store keys distinguish FP8 from BF16");
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--runtime") == 0) {
    runtime_images(argv[2]);
  } else {
    const int long_ctx = argc > 1 ? std::atoi(argv[1]) : 262147;
    HIVE_CHECK(long_ctx >= 8195 && long_ctx <= 1048580, "long context must be between 8195 and 1048580");
    DevBuf kvb, ape;
    // BF16 projection weights with transformer-scale variance; latent RMS=1, query std=1, logit std about 0.45.
    fill(kvb, (size_t)kDsaHeads * (kDsaQkDim + kDsaVDim) * kDsaLat, 7, 0.02f);
    fill(ape, kDsaPool * kDsaIdxDim, 11, 0.2f);
    const DsaLayerW w{kvb.as<bf16>(), ape.as<bf16>()};
    edge_roundtrip(w);
    run_case(w, 17, 17); run_case(w, 257, 129);
    run_case(w, 2051, 4); run_case(w, 2052, 4);
    run_case(w, 8195, 129); run_case(w, long_ctx, 33);
    snapshot_growth();
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("%s test_glm_dsa_fp8_kv (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
