// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Reusable 16 MiB (2 x 8 MiB) double-buffered pinned H2D/D2H staging helper for session checkpoint I/O.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/host_image.h"

namespace hive {

class PinnedDoubleBuf {
 public:
  static constexpr size_t kChunk = 8u << 20;  // 8 MiB per slot (16 MiB total)

  PinnedDoubleBuf() = default;
  ~PinnedDoubleBuf() { release(); }
  PinnedDoubleBuf(const PinnedDoubleBuf&) = delete;
  PinnedDoubleBuf& operator=(const PinnedDoubleBuf&) = delete;

  void init() {
    if (buf_[0]) return;
    for (int i = 0; i < 2; ++i) {
      CUDA_CHECK(cudaHostAlloc(&buf_[i], kChunk, cudaHostAllocDefault));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_[i], cudaEventDisableTiming));
    }
  }

  void release() {
    for (int i = 0; i < 2; ++i) {
      if (ev_[i]) { cudaEventDestroy(ev_[i]); ev_[i] = nullptr; }
      if (buf_[i]) { cudaFreeHost(buf_[i]); buf_[i] = nullptr; }
    }
  }

  // Stream a batch of HostImageBuffer pieces directly into GPU buffers via double-buffered pinned staging.
  struct H2dWriter {
    PinnedDoubleBuf& pool;
    cudaStream_t st;
    int slot = 0;
    size_t used = 0;
    bool armed[2] = {false, false};

    void push_bytes(void* dev_dst, const uint8_t* src, size_t n) {
      uint8_t* dst = static_cast<uint8_t*>(dev_dst);
      size_t off = 0;
      while (off < n) {
        const size_t c = std::min(n - off, kChunk);
        if (used + c > kChunk) {
          CUDA_CHECK(cudaEventRecord(pool.ev_[slot], st));
          armed[slot] = true;
          slot ^= 1;
          used = 0;
          if (armed[slot]) {
            CUDA_CHECK(cudaEventSynchronize(pool.ev_[slot]));
            armed[slot] = false;
          }
        }
        std::memcpy(pool.buf_[slot] + used, src + off, c);
        CUDA_CHECK(cudaMemcpyAsync(dst + off, pool.buf_[slot] + used, c, cudaMemcpyHostToDevice, st));
        used += c;
        off += c;
      }
    }

    void push_buf(void* dev_dst, const HostImageBuffer& hbuf) {
      uint8_t* dst = static_cast<uint8_t*>(dev_dst);
      size_t off = 0;
      for (const auto& seg : hbuf.segments) {
        push_bytes(dst + off, seg.data.get(), seg.n);
        off += seg.n;
      }
    }

    void finish() { CUDA_CHECK(cudaStreamSynchronize(st)); }
  };

  // Stream GPU -> pinned double-buffer -> pageable host memory with overlapped CPU/GPU copies.
  struct D2hReader {
    PinnedDoubleBuf& pool;
    cudaStream_t st;
    struct Pending { uint8_t* dst; size_t off; size_t n; };
    std::vector<Pending> pend[2];
    size_t used[2] = {0, 0};
    int cur = 0;

    void flush_slot(int sl) {
      if (pend[sl].empty()) return;
      CUDA_CHECK(cudaEventSynchronize(pool.ev_[sl]));
      for (const auto& p : pend[sl]) std::memcpy(p.dst, pool.buf_[sl] + p.off, p.n);
      pend[sl].clear();
      used[sl] = 0;
    }

    void commit_and_flip() {
      if (pend[cur].empty()) return;
      CUDA_CHECK(cudaEventRecord(pool.ev_[cur], st));
      const int prev = cur ^ 1;
      flush_slot(prev);
      cur = prev;
    }

    void pull(uint8_t* host_dst, const void* dev_src, size_t n) {
      const uint8_t* src = static_cast<const uint8_t*>(dev_src);
      size_t done = 0;
      while (done < n) {
        const size_t c = std::min(n - done, kChunk);
        if (used[cur] + c > kChunk) commit_and_flip();
        CUDA_CHECK(cudaMemcpyAsync(pool.buf_[cur] + used[cur], src + done, c, cudaMemcpyDeviceToHost, st));
        pend[cur].push_back({host_dst + done, used[cur], c});
        used[cur] += c;
        done += c;
      }
    }

    void finish() {
      if (!pend[cur].empty()) CUDA_CHECK(cudaEventRecord(pool.ev_[cur], st));
      flush_slot(cur ^ 1);
      flush_slot(cur);
    }
  };

  H2dWriter h2d(cudaStream_t st) { init(); return {*this, st}; }
  D2hReader d2h(cudaStream_t st) { init(); return {*this, st}; }

 private:
  uint8_t* buf_[2] = {nullptr, nullptr};
  cudaEvent_t ev_[2] = {nullptr, nullptr};
};

}  // namespace hive
