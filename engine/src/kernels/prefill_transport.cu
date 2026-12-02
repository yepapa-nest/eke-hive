// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/prefill_transport.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <system_error>

namespace hive {
namespace {
constexpr int block_scales = 256;

// Header per 256 unchanged UE8M0 bytes: minimum (8 bits), bit width (4),
// payload offset in 32-byte units (20). Blocks use exactly width * 32 bytes.
std::vector<uint8_t> pack_record(const HalfLayout& h, size_t half_scales,
                                 const uint8_t* node0, const uint8_t* node1) {
  const size_t scales = 6 * half_scales, headers = scales / block_scales * sizeof(uint32_t);
  std::vector<uint8_t> bytes(headers);
  bytes.reserve(headers + scales / 4);
  size_t block = 0;
  for (size_t offset : {h.s1, h.s3, h.s2}) {
    for (auto* node : {node0, node1}) {
      for (size_t i = 0; i < half_scales; i += block_scales, ++block) {
        const uint8_t* src = node + offset + i;
        uint8_t lo = 255, hi = 0;
        for (int j = 0; j < block_scales; ++j) { lo = std::min(lo, src[j]); hi = std::max(hi, src[j]); }
        const unsigned range = hi - lo;
        const unsigned width = range ? 32u - __builtin_clz(range) : 0u;
        const size_t start = bytes.size();
        const uint32_t header = (uint32_t)((start - headers) / 32) << 12 | width << 8 | lo;
        std::memcpy(bytes.data() + sizeof(header) * block, &header, sizeof(header));
        bytes.resize(start + width * 32);
        if (!width) continue;
        for (int lane = 0; lane < 32; ++lane) {
          uint64_t word = 0;
          for (int j = 0; j < 8; ++j) word |= (uint64_t)(src[8 * lane + j] - lo) << (width * j);
          std::memcpy(bytes.data() + start + lane * width, &word, width);
        }
      }
    }
  }
  if (bytes.size() >= scales) bytes.clear();  // transmit the original record when packing did not save bytes
  return bytes;
}

void pack_experts(std::vector<std::vector<uint8_t>>& records, const HalfLayout& half, size_t scale_half,
                  const uint8_t* node0, const uint8_t* node1) {
  const int count = (int)records.size();
  std::atomic<int> next{0};
  std::vector<std::future<void>> workers;
  for (int t = 0; t < std::min(12, count); ++t) {
    workers.emplace_back(std::async(std::launch::async, [&] {
      for (int e = next.fetch_add(1); e < count; e = next.fetch_add(1)) {
        const size_t off = (size_t)e * half.total;
        records[e] = pack_record(half, scale_half, node0 + off, node1 + off);
      }
    }));
  }
  for (auto& worker : workers) worker.get();
}

__global__ void unpack_scales(const uint32_t* packet, int blocks_per_matrix,
                              uint8_t* s1, uint8_t* s3, uint8_t* s2) {
  const int lane = threadIdx.x & 31;
  const int block = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int n = 3 * blocks_per_matrix;
  if (block >= n) return;
  const uint32_t h = packet[block];
  const unsigned width = (h >> 8) & 15, mask = (1u << width) - 1;
  const auto* src = reinterpret_cast<const uint8_t*>(packet + n) + (h >> 12) * 32u + lane * width;
  uint64_t word = 0, result = 0;
  for (unsigned j = 0; j < width; ++j) word |= (uint64_t)src[j] << (8 * j);
  for (int j = 0; j < 8; ++j) {
    result |= ((h & 255u) + (word & mask)) << (8 * j);
    word >>= width;
  }
  auto* dst = block < blocks_per_matrix ? s1 : block < 2 * blocks_per_matrix ? s3 : s2;
  reinterpret_cast<uint64_t*>(dst)[(block % blocks_per_matrix) * 32 + lane] = result;
}

struct Copies {
  void* dst[12];
  const void* src[12];
  size_t bytes[12], n = 0;
  void add(void* d, const void* s, size_t b) { dst[n] = d; src[n] = s; bytes[n++] = b; }

  void submit(bool& batch, cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    if (batch) {
      cudaMemcpyAttributes attr{};
      attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      size_t first = 0;
      const auto err = cudaMemcpyBatchAsync(dst, src, bytes, n, &attr, &first, 1, stream);
      if (err == cudaSuccess) return;
      if (err != cudaErrorNotSupported && err != cudaErrorCallRequiresNewerDriver) CUDA_CHECK(err);
      (void)cudaGetLastError();
      batch = false;
      fprintf(stderr, "[store] prefill batch copy unavailable on this driver; using individual copies\n");
    }
#endif
    for (size_t i = 0; i < n; ++i) CUDA_CHECK(cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, stream));
  }
};
}  // namespace

PrefillTransport::PrefillTransport(const ExpertLayout& layout, const HalfLayout& half, int layers, bool batch, bool pack)
    : layout_(layout), half_(half), batch_(batch), pack_(pack), scale_half_(half.w3 - half.s1), layers_(layers) {
#if CUDART_VERSION < 13000
  if (batch_) fprintf(stderr, "[store] prefill batch copy requires CUDA 13.0; using individual copies\n");
  batch_ = false;
#endif
  // Scale pieces for all three expert matrices have the same length. Unusual
  // shapes and incompressible records retain the ordinary byte transfer.
  pack_ = pack_ && scale_half_ && scale_half_ % block_scales == 0 && 6 * scale_half_ < (32u << 20);
}

PrefillTransport::~PrefillTransport() {
  quiesce();
  if (uploaded_) cudaEventDestroy(uploaded_);
  if (unpacked_) cudaEventDestroy(unpacked_);
  if (unpack_stream_) cudaStreamDestroy(unpack_stream_);
  for (auto& layer : layers_) if (layer.data) cudaFreeHost(layer.data);
}

void PrefillTransport::quiesce() const {
  // A rejected packet may have gone through the caller's ordinary copy path.
  CUDA_CHECK(cudaDeviceSynchronize());
}

bool PrefillTransport::init_unpack() {
  if (unpack_stream_) return true;
  // VMM exposes allocation refusal as a null pointer. Surface earlier GPU
  // execution faults before trying that allocator at model load.
  if (devmem::on()) CUDA_CHECK(cudaDeviceSynchronize());
  try {
    scratch_.alloc(6 * scale_half_);
  } catch (const DeviceOutOfMemory& error) {
    if (error.cause != cudaErrorMemoryAllocation) throw;
    return false;
  }
  cudaStream_t stream = nullptr;
  cudaEvent_t uploaded = nullptr, unpacked = nullptr;
  cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  const bool have_stream = err == cudaSuccess;
  if (have_stream) err = cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming);
  const bool have_uploaded = err == cudaSuccess;
  if (have_uploaded) err = cudaEventCreateWithFlags(&unpacked, cudaEventDisableTiming);
  if (err != cudaSuccess) {
    if (err != cudaErrorMemoryAllocation) CUDA_CHECK(err);
    (void)cudaGetLastError();
    if (have_uploaded) CUDA_CHECK(cudaEventDestroy(uploaded));
    if (have_stream) CUDA_CHECK(cudaStreamDestroy(stream));
    scratch_.free();
    return false;
  }
  unpack_stream_ = stream;
  uploaded_ = uploaded;
  unpacked_ = unpacked;
  return true;
}

void PrefillTransport::prepare(int layer, int experts, const uint8_t* node0, const uint8_t* node1) {
  if (layer < 0 || layer >= (int)layers_.size()) return;
  auto& dest = layers_[layer];
  if (dest.data) {
    quiesce();
    host_bytes_ -= dest.offsets.back();
    CUDA_CHECK(cudaFreeHost(dest.data)); dest.data = nullptr;
  }
  if (!pack_) return;
  std::vector<std::vector<uint8_t>> records;
  try {
    records.resize(experts);
    pack_experts(records, half_, scale_half_, node0, node1);
    dest.offsets.assign(experts + 1, 0);
  } catch (const std::bad_alloc&) {
    fprintf(stderr, "[store] prefill pack host memory unavailable at layer %d; using original scales\n", layer);
    return;
  } catch (const std::system_error& error) {
    if (error.code() != std::errc::resource_unavailable_try_again && error.code() != std::errc::not_enough_memory) throw;
    fprintf(stderr, "[store] prefill pack workers unavailable at layer %d; using original scales\n", layer);
    return;
  }
  for (int e = 0; e < experts; ++e) dest.offsets[e + 1] = dest.offsets[e] + records[e].size();
  const size_t total = dest.offsets.back();
  if (!total) {
    fprintf(stderr, "[store] prefill packed scales layer %d: 0 bytes for %d experts (packed 0, raw %d)\n", layer, experts, experts);
    return;
  }
  if (!init_unpack()) {
    pack_ = false;
    fprintf(stderr, "[store] prefill unpack resources unavailable; using original scales\n");
    return;
  }
  uint8_t* pinned = nullptr;
  const auto err = cudaMallocHost(&pinned, total);
  if (err != cudaSuccess) {
    if (err != cudaErrorMemoryAllocation) CUDA_CHECK(err);
    (void)cudaGetLastError();
    fprintf(stderr, "[store] prefill packed scale allocation unavailable at layer %d; using original scales\n", layer);
    return;
  }
  int packed_experts = 0;
  for (int e = 0; e < experts; ++e) if (!records[e].empty()) {
    std::memcpy(pinned + dest.offsets[e], records[e].data(), records[e].size());
    ++packed_experts;
  }
  dest.data = pinned;
  host_bytes_ += total;
  fprintf(stderr, "[store] prefill packed scales layer %d: %zu bytes for %d experts (packed %d, raw %d)\n", layer, total, experts,
          packed_experts, experts - packed_experts);
}

size_t PrefillTransport::packet_bytes(int layer, int expert) const {
  if (layer < 0 || layer >= (int)layers_.size()) return 0;
  const auto& dest = layers_[layer];
  if (!dest.data || expert < 0 || (size_t)expert + 1 >= dest.offsets.size()) return 0;
  return dest.offsets[expert + 1] - dest.offsets[expert];
}

bool PrefillTransport::copy(uint8_t* dst, int layer, int expert, const uint8_t* h0, const uint8_t* h1, cudaStream_t stream) {
  const size_t packed = packet_bytes(layer, expert);
  if (!batch_ && !packed) return false;
  if (packed) {
    // A different caller stream may have used the reusable packet. Its last
    // reader must finish before this H2D. Slot reuse is fenced by the caller.
    if (pending_) CUDA_CHECK(cudaStreamWaitEvent(stream, unpacked_, 0));
    const auto& source = layers_[layer];
    CUDA_CHECK(cudaMemcpyAsync(scratch_.p, source.data + source.offsets[expert], packed, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(uploaded_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(unpack_stream_, uploaded_, 0));
    const int blocks = (int)(2 * scale_half_ / block_scales);
    unpack_scales<<<(3 * blocks + 7) / 8, 256, 0, unpack_stream_>>>(
        scratch_.as<uint32_t>(), blocks, dst + layout_.s1, dst + layout_.s3, dst + layout_.s2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(unpacked_, unpack_stream_));
    pending_ = true;
  }
  Copies copies;
  const size_t weight = half_.s1 - half_.w1;
  for (int n = 0; n < 2; ++n) {
    const uint8_t* h = n ? h1 : h0;
    copies.add(dst + layout_.w1 + n * weight, h + half_.w1, weight);
    copies.add(dst + layout_.w3 + n * weight, h + half_.w3, weight);
    copies.add(dst + layout_.w2 + n * weight, h + half_.w2, weight);
    if (!packed) {
      copies.add(dst + layout_.s1 + n * scale_half_, h + half_.s1, scale_half_);
      copies.add(dst + layout_.s3 + n * scale_half_, h + half_.s3, scale_half_);
      copies.add(dst + layout_.s2 + n * scale_half_, h + half_.s2, scale_half_);
    }
  }
  copies.submit(batch_, stream);
  // Consumers record stage_copied/staging_ready after this join. The scale
  // kernel can run during the six larger weight copies.
  if (packed) CUDA_CHECK(cudaStreamWaitEvent(stream, unpacked_, 0));
  if (!reported_) {
    fprintf(stderr, "[store] prefill stage active: batch=%d, weight/scale copies=%zu, packed scale bytes=%zu\n", (int)batch_, copies.n, packed);
    reported_ = true;
  }
  return true;
}
}  // namespace hive
