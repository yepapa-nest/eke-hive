// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#pragma once
#include "hive/expert_store.h"

namespace hive {

// The engine thread submits prefill copies. The caller fences staging-slot reuse.
// Packed host data is immutable from model load until all copies have completed.
class PrefillTransport {
 public:
  PrefillTransport(const ExpertLayout& layout, const HalfLayout& half, int layers, bool batch, bool pack);
  ~PrefillTransport();
  PrefillTransport(const PrefillTransport&) = delete;
  PrefillTransport& operator=(const PrefillTransport&) = delete;

  void prepare(int layer, int experts, const uint8_t* node0, const uint8_t* node1);
  // Model replacement and destruction only. Caller streams can differ, and
  // their final weight copies can outlive the last scale-unpack event.
  void quiesce() const;
  bool copy(uint8_t* dst, int layer, int expert, const uint8_t* h0, const uint8_t* h1, cudaStream_t stream);
  size_t packet_bytes(int layer, int expert) const;
  size_t device_bytes() const { return scratch_.n; }
  size_t host_bytes() const { return host_bytes_; }

 private:
  struct Layer {
    uint8_t* data = nullptr;
    std::vector<size_t> offsets;
  };
  bool init_unpack();
  ExpertLayout layout_;
  HalfLayout half_;
  bool batch_, pack_;
  size_t scale_half_, host_bytes_ = 0;
  std::vector<Layer> layers_;
  DevBuf scratch_;
  cudaStream_t unpack_stream_ = nullptr;
  cudaEvent_t uploaded_ = nullptr, unpacked_ = nullptr;
  bool pending_ = false, reported_ = false;
};
}  // namespace hive
