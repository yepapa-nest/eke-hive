// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Resident VRAM store for block-128 FP8 routed MoE experts (e.g. Qwen4-35B-A3B-FP8: 40 layers × 256 experts ≈ 30.0 GiB).
// Keeps a host copy of the packed records so hived sleep/wake can release and restore the VRAM arena after Checkpoint::release_all().
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/grow_buf.h"
#include "hive/glm/fp8b.h"
#include "hive/glm/glm_experts.h"
#include "hive/safetensors.h"

namespace hive::qwen {

struct QwenFp8Experts {
  struct Layout {
    int H = 0, I = 0, sb_h = 0, sb_i = 0;
    size_t off_gw = 0, off_gs = 0, off_uw = 0, off_us = 0, off_dw = 0, off_ds = 0, total = 0;
    static Layout make(int H, int I);
  };

  QwenFp8Experts(Checkpoint& ckpt, int n_layers, int n_experts, int H, int I,
                 const std::string& prefix = "model.language_model.layers.");
  ~QwenFp8Experts();
  QwenFp8Experts(const QwenFp8Experts&) = delete;
  QwenFp8Experts& operator=(const QwenFp8Experts&) = delete;

  void load_all(int threads);
  int upload_vram(int max_slots = -1);
  int resize_vram(int target_slots, cudaStream_t st = nullptr);
  size_t shrink_cache(size_t bytes, cudaStream_t st = nullptr);
  size_t sleep_release();
  bool wake_restore(int max_slots = -1, std::string* why = nullptr);

  void note_used(int layer, const int32_t* ids, int count);
  int promote_pending(cudaStream_t st, int max_promotes = 16);

  const glm::Fp8BMat* layer_table(int l) const { return table_dev_.as<glm::Fp8BMat>() + (size_t)l * E_ * 3; }
  int n_layers() const { return n_layers_; }
  int n_experts() const { return E_; }
  int n_keys() const { return n_layers_ * E_; }
  int n_resident() const { return asleep_ || !ready_ ? 0 : n_resident_; }
  bool ready() const { return !asleep_ && ready_; }
  bool is_partial() const { return !asleep_ && ready_ && n_resident_ < n_keys(); }
  bool vmm_enabled() const { return vmm_; }
  size_t vram_bytes() const { return (asleep_ || !ready_) ? 0 : (arena_.mapped + table_dev_.n); }
  size_t record_bytes() const { return L_.total; }
  size_t total_bytes() const { return (size_t)n_layers_ * E_ * L_.total; }
  size_t host_bytes() const { return host_pinned_ ? total_bytes() : host_.size(); }
  bool asleep() const { return asleep_; }
  bool loaded() const { return loaded_; }

  glm::GlmCacheStats& stats() { return stats_; }
  const glm::GlmCacheStats& stats() const { return stats_; }

 private:
  void ensure_host_pinned();
  void set_tab_entry(int k, const uint8_t* rec);
  void build_device_table();
  const uint8_t* host_ptr() const { return host_pinned_ ? host_pinned_ : host_.data(); }

  Checkpoint& ckpt_;
  std::string prefix_;
  int n_layers_ = 0, E_ = 0;
  Layout L_;
  bool loaded_ = false;
  bool asleep_ = false;
  bool ready_ = false;
  bool vmm_ = false;
  size_t slot_step_ = 0;
  int n_resident_ = 0;
  int slots_before_sleep_ = -1;
  std::vector<uint8_t> host_;
  uint8_t* host_pinned_ = nullptr;
  uint8_t* host_dev_ = nullptr;
  GrowBuf arena_;
  DevBuf table_dev_;
  std::vector<glm::Fp8BMat> htab_;
  std::vector<int> key_to_slot_;
  std::vector<int> slot_to_key_;
  std::vector<uint64_t> last_use_;
  std::vector<uint32_t> miss_cnt_;
  std::vector<int> pending_;
  std::vector<uint8_t> pending_mark_;
  uint64_t tick_ = 0;
  int clock_hand_ = 0;
  glm::GlmCacheStats stats_;
};

}  // namespace hive::qwen
