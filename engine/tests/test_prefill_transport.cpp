// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/prefill_transport.h"
#include "hive/clock.h"
#include "hive/safetensors.h"

#include <array>
#include <cstring>
#include <memory>

using namespace hive;

int main(int argc, char** argv) {
  if (argc > 3) { fprintf(stderr, "usage: test_prefill_transport [checkpoint|-] [repetitions]\n"); return 2; }
  const int reps = argc > 2 ? std::max(1, atoi(argv[2])) : 64;
  const auto l = ExpertLayout::make(5120, 2304);
  const auto h = HalfLayout::make(5120, 2304);
  const size_t weight = h.s1 - h.w1, scale = h.w3 - h.s1;
  constexpr int corpus = 4, count = corpus + 2;
  std::array<uint8_t*, 2> nodes{};
  for (auto& ptr : nodes) CUDA_CHECK(cudaMallocHost(&ptr, count * h.total));
  std::unique_ptr<Checkpoint> ck;
  if (argc > 1 && strcmp(argv[1], "-") != 0) ck = std::make_unique<Checkpoint>(argv[1]);
  for (int e = 0; e < count; ++e) {
    const int layer = 13 * (e % corpus), exp = (13 + 97 * e) % 384;
    const std::string key = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(exp) + ".";
    for (int n = 0; n < 2; ++n) {
      auto* half = nodes[n] + e * h.total;
      std::memset(half, 0, h.total);
      for (int part = 0; part < 3; ++part) {
        const size_t wi[] = {h.w1, h.w3, h.w2}, si[] = {h.s1, h.s3, h.s2};
        if (ck && e < corpus) {
          const char* names[] = {"w1.", "w3.", "w2."};
          const auto& w = ck->get(key + names[part] + "weight");
          const auto& s = ck->get(key + names[part] + "scale");
          HIVE_CHECK(w.nbytes == 2 * weight && s.nbytes == 2 * scale, "unexpected checkpoint shape");
          std::memcpy(half + wi[part], w.data + n * weight, weight);
          std::memcpy(half + si[part], s.data + n * scale, scale);
        } else {
          for (size_t j = 0; j < weight; ++j) half[wi[part] + j] = (uint8_t)(j * 31 + n + e * 17 + part * 29);
          for (size_t j = 0; j < scale; ++j) {
            const int width = e == count - 1 ? 8 : e == corpus ? (int)(j / 256 % 9) : 1 + (e & 1);
            const unsigned max = (1u << width) - 1;
            half[si[part] + j] = (uint8_t)((255u - max) / 2 + ((j * 31 + e + n + part) & max));
          }
        }
      }
    }
  }
  ck.reset();
  DevBuf slots[2];
  cudaStream_t streams[2];
  for (int i = 0; i < 2; ++i) {
    slots[i].alloc(l.total);
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemsetAsync(slots[i].p, 0, l.total, streams[i]));
    CUDA_CHECK(cudaStreamSynchronize(streams[i]));
  }
  std::vector<uint8_t> expected(l.total), got(l.total);
  size_t errors = 0;
  for (int mode = 0; mode < 4; ++mode) {
    PrefillTransport tx(l, h, 1, mode & 1, mode & 2);
    tx.prepare(0, count, nodes[0], nodes[1]);
    auto copy = [&](int e, int i, bool reference = false) {
      auto* dst = reference ? expected.data() : slots[i].as<uint8_t>();
      const auto st = streams[i];
      if (!reference && tx.copy(dst, 0, e, nodes[0] + e * h.total, nodes[1] + e * h.total, st)) return;
      const size_t src_offsets[] = {h.w1, h.s1, h.w3, h.s3, h.w2, h.s2};
      const size_t dst_offsets[] = {l.w1, l.s1, l.w3, l.s3, l.w2, l.s2};
      for (int n = 0; n < 2; ++n) for (int piece = 0; piece < 6; ++piece) {
        const size_t bytes = piece & 1 ? scale : weight;
        const auto* source = nodes[n] + e * h.total + src_offsets[piece];
        auto* target = dst + dst_offsets[piece] + n * bytes;
        if (reference) std::memcpy(target, source, bytes);
        else CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, cudaMemcpyHostToDevice, st));
      }
    };
    for (int e = 0; e < count; e += 2) {
      // Different input streams exercise compressed scratch reuse; different
      // output slots let both copies be in flight during this check.
      copy(e, 0);
      copy(e + 1, 1);
      for (int i = 0; i < 2; ++i) {
        copy(e + i, i, true);
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        CUDA_CHECK(cudaMemcpy(got.data(), slots[i].p, got.size(), cudaMemcpyDeviceToHost));
        errors += std::memcmp(got.data(), expected.data(), expected.size()) != 0;
      }
    }
    if (mode & 2) {
      errors += tx.packet_bytes(0, corpus) == 0;       // mixed widths 0..8
      errors += tx.packet_bytes(0, count - 1) != 0;    // incompressible data uses the original
    }
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin, streams[0]));
    const auto t0 = SteadyClock::now();
    for (int it = 0; it < reps; ++it) copy(it % corpus, 0);
    const double submit = ms_since(t0);
    CUDA_CHECK(cudaEventRecord(end, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    size_t bytes = 0;
    for (int it = 0; it < reps; ++it) {
      const size_t packet = tx.packet_bytes(0, it % corpus);
      bytes += 6 * weight + (packet ? packet : 6 * scale);
    }
    printf("batch=%d pack=%d records=%d host_submit_ms=%.3f stream_ms=%.3f H2D_bytes=%zu errors=%zu\n",
           mode & 1, (mode >> 1) & 1, reps, submit, ms, bytes, errors);
    CUDA_CHECK(cudaEventDestroy(begin)); CUDA_CHECK(cudaEventDestroy(end));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
  for (auto ptr : nodes) CUDA_CHECK(cudaFreeHost(ptr));
  return errors ? 1 : 0;
}
