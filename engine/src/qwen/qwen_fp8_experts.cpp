// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/qwen/qwen_fp8_experts.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "hive/clock.h"

namespace hive::qwen {

namespace {
size_t align256(size_t b) { return (b + 255) / 256 * 256; }
}  // namespace

QwenFp8Experts::Layout QwenFp8Experts::Layout::make(int H, int I) {
  Layout L;
  L.H = H; L.I = I;
  L.sb_h = (H + 127) / 128;
  L.sb_i = (I + 127) / 128;
  size_t off = 0;
  auto take = [&](size_t b) { const size_t o = off; off = align256(off + b); return o; };
  L.off_gw = take((size_t)I * H);
  L.off_gs = take((size_t)L.sb_i * L.sb_h * 4);
  L.off_uw = take((size_t)I * H);
  L.off_us = take((size_t)L.sb_i * L.sb_h * 4);
  L.off_dw = take((size_t)H * I);
  L.off_ds = take((size_t)L.sb_h * L.sb_i * 4);
  L.total = off;
  return L;
}

QwenFp8Experts::QwenFp8Experts(Checkpoint& ckpt, int n_layers, int n_experts, int H, int I, const std::string& prefix)
    : ckpt_(ckpt), prefix_(prefix), n_layers_(n_layers), E_(n_experts), L_(Layout::make(H, I)) {}

QwenFp8Experts::~QwenFp8Experts() {
  if (host_pinned_) {
    cudaFreeHost(host_pinned_);
    host_pinned_ = nullptr;
    host_dev_ = nullptr;
  }
}

void QwenFp8Experts::load_all(int threads) {
  if (loaded_) return;
  const double t0 = hive::mono_ms();
  const int keys = n_keys();
  host_.resize((size_t)keys * L_.total);
  const char* names[3] = {"gate_proj", "up_proj", "down_proj"};
  const size_t w_off[3] = {L_.off_gw, L_.off_uw, L_.off_dw};
  const size_t s_off[3] = {L_.off_gs, L_.off_us, L_.off_ds};
  const int nt = std::max(1, std::min(threads, 32));
  std::atomic<int> next{0};
  std::vector<std::string> errs(nt);
  std::vector<std::thread> pool;
  for (int ti = 0; ti < nt; ++ti) {
    pool.emplace_back([&, ti] {
      try {
        for (int k; (k = next.fetch_add(1)) < keys;) {
          const int l = k / E_, e = k % E_;
          uint8_t* dst = host_.data() + (size_t)k * L_.total;
          const std::string ep = prefix_ + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
          for (int j = 0; j < 3; ++j) {
            const std::string wn = ep + names[j] + ".weight";
            const TensorInfo& tw = ckpt_.get(wn);
            const TensorInfo& ts = ckpt_.get(wn + "_scale_inv");
            const int N = j < 2 ? L_.I : L_.H, K = j < 2 ? L_.H : L_.I;
            HIVE_CHECK(tw.dtype == "F8_E4M3" && tw.shape.size() == 2 && tw.shape[0] == N && tw.shape[1] == K,
                       "qwen fp8 expert weight shape/dtype: " + wn);
            HIVE_CHECK((ts.dtype == "BF16" || ts.dtype == "F32") && ts.shape.size() == 2 &&
                           ts.shape[0] == (N + 127) / 128 && ts.shape[1] == (K + 127) / 128,
                       "qwen fp8 expert scale shape/dtype: " + wn);
            std::memcpy(dst + w_off[j], tw.data, tw.nbytes);
            float* sd = reinterpret_cast<float*>(dst + s_off[j]);
            const size_t ns = (size_t)ts.numel();
            if (ts.dtype == "F32") {
              std::memcpy(sd, ts.data, ts.nbytes);
            } else {
              const bf16* src = reinterpret_cast<const bf16*>(ts.data);
              for (size_t i = 0; i < ns; ++i) sd[i] = bf2f(src[i]);
            }
          }
        }
      } catch (const std::exception& ex) {
        errs[ti] = ex.what();
      }
    });
  }
  for (auto& t : pool) t.join();
  for (const auto& e : errs) if (!e.empty()) throw std::runtime_error(e);
  loaded_ = true;
  fprintf(stderr, "[qwen] FP8 routed experts loaded to host: %d × %d = %d experts · %.2f GiB in %.1f s (%d threads)\n",
          n_layers_, E_, keys, total_bytes() / 1073741824.0, (hive::mono_ms() - t0) / 1000.0, nt);
}

void QwenFp8Experts::ensure_host_pinned() {
  if (host_pinned_) return;
  const double t0 = hive::mono_ms();
  const size_t nb = total_bytes();
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_pinned_), nb, cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_dev_), host_pinned_, 0));
  std::memcpy(host_pinned_, host_.data(), nb);
  std::vector<uint8_t>().swap(host_);
  fprintf(stderr, "[qwen] FP8 experts pinned+mapped for PCIe offload: %.2f GiB in %.2f s\n",
          nb / 1073741824.0, (hive::mono_ms() - t0) / 1000.0);
}

void QwenFp8Experts::set_tab_entry(int k, const uint8_t* r) {
  htab_[(size_t)k * 3 + 0] = glm::Fp8BMat{r + L_.off_gw, reinterpret_cast<const float*>(r + L_.off_gs), L_.I, L_.H};
  htab_[(size_t)k * 3 + 1] = glm::Fp8BMat{r + L_.off_uw, reinterpret_cast<const float*>(r + L_.off_us), L_.I, L_.H};
  htab_[(size_t)k * 3 + 2] = glm::Fp8BMat{r + L_.off_dw, reinterpret_cast<const float*>(r + L_.off_ds), L_.H, L_.I};
}

void QwenFp8Experts::build_device_table() {
  const int keys = n_keys();
  htab_.resize((size_t)keys * 3);
  const uint8_t* abase = arena_.as<uint8_t>();
  for (int k = 0; k < keys; ++k) {
    const int s = k < (int)key_to_slot_.size() ? key_to_slot_[k] : -1;
    const uint8_t* r = (s >= 0 && abase) ? (abase + (size_t)s * L_.total) : (host_dev_ + (size_t)k * L_.total);
    set_tab_entry(k, r);
  }
  table_dev_.alloc(htab_.size() * sizeof(glm::Fp8BMat));
  CUDA_CHECK(cudaMemcpy(table_dev_.p, htab_.data(), htab_.size() * sizeof(glm::Fp8BMat), cudaMemcpyHostToDevice));
}

int QwenFp8Experts::upload_vram(int max_slots) {
  HIVE_CHECK(loaded_, "qwen fp8 experts: upload before load_all");
  if (ready_ && !asleep_) return n_resident_;
  const double t0 = hive::mono_ms();
  const int keys = n_keys();
  const size_t tab_bytes = (size_t)keys * 3 * sizeof(glm::Fp8BMat);
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const int fit_slots = fr > tab_bytes ? (int)((fr - tab_bytes) / L_.total) : 0;
  int want = (max_slots < 0 || max_slots > keys) ? keys : max_slots;
  if (want > fit_slots) want = fit_slots;
  if (want < 0) want = 0;

  key_to_slot_.assign(keys, -1);
  slot_to_key_.assign(want, -1);
  last_use_.assign(want, 0);
  miss_cnt_.assign(keys, 0);
  pending_.clear();
  pending_mark_.assign(keys, 0);
  tick_ = 0;
  clock_hand_ = 0;

  if (want >= keys) {
    arena_.alloc(total_bytes());
    CUDA_CHECK(cudaMemcpy(arena_.p, host_ptr(), total_bytes(), cudaMemcpyHostToDevice));
    for (int k = 0; k < keys; ++k) {
      key_to_slot_[k] = k;
      slot_to_key_[k] = k;
    }
    n_resident_ = keys;
    build_device_table();
    ready_ = true;
    asleep_ = false;
    fprintf(stderr, "[qwen] FP8 routed experts resident in VRAM: %d / %d (100.0 %%) · %.2f GiB in %.2f s\n",
            keys, keys, total_bytes() / 1073741824.0, (hive::mono_ms() - t0) / 1000.0);
    return n_resident_;
  }

  ensure_host_pinned();
  if (want > 0) {
    arena_.alloc((size_t)want * L_.total);
    uint8_t* abase = arena_.as<uint8_t>();
    // Fill slots evenly across all MoE layers for balanced initial residency.
    for (int s = 0; s < want; ++s) {
      const int l = s % n_layers_;
      const int e = s / n_layers_;
      const int k = l * E_ + e;
      CUDA_CHECK(cudaMemcpy(abase + (size_t)s * L_.total, host_pinned_ + (size_t)k * L_.total, L_.total, cudaMemcpyHostToDevice));
      key_to_slot_[k] = s;
      slot_to_key_[s] = k;
      last_use_[s] = 1;
    }
  }
  n_resident_ = want;
  build_device_table();
  ready_ = true;
  asleep_ = false;
  fprintf(stderr, "[qwen] FP8 routed experts partial VRAM cache: %d / %d (%.1f %%) · %.2f GiB VRAM + pinned PCIe offload in %.2f s\n",
          want, keys, 100.0 * want / std::max(1, keys), ((size_t)want * L_.total) / 1073741824.0, (hive::mono_ms() - t0) / 1000.0);
  return n_resident_;
}

void QwenFp8Experts::note_used(int layer, const int32_t* ids, int count) {
  if (!is_partial() || layer < 0 || layer >= n_layers_) return;
  const int base_k = layer * E_;
  for (int i = 0; i < count; ++i) {
    const int e = ids[i];
    if (e < 0 || e >= E_) continue;
    const int k = base_k + e;
    ++stats_.routed;
    const int s = key_to_slot_[k];
    if (s >= 0) {
      ++stats_.hit;
      last_use_[s] = ++tick_;
    } else {
      ++stats_.streamed;
      ++miss_cnt_[k];
      if (n_resident_ > 0 && !pending_mark_[k]) {
        pending_mark_[k] = 1;
        pending_.push_back(k);
      }
    }
  }
}

int QwenFp8Experts::promote_pending(cudaStream_t st, int max_promotes) {
  if (!is_partial() || n_resident_ <= 0 || pending_.empty() || max_promotes <= 0) {
    for (int k : pending_) pending_mark_[k] = 0;
    pending_.clear();
    return 0;
  }
  // Pick hottest missed experts first.
  std::sort(pending_.begin(), pending_.end(), [&](int a, int b) { return miss_cnt_[a] > miss_cnt_[b]; });
  int promoted = 0;
  uint8_t* abase = arena_.as<uint8_t>();
  glm::Fp8BMat* dtab = table_dev_.as<glm::Fp8BMat>();
  const int S = n_resident_;
  const int sample_n = std::min(S, 16);
  for (int k : pending_) {
    pending_mark_[k] = 0;
    if (promoted >= max_promotes || key_to_slot_[k] >= 0) continue;
    if (miss_cnt_[k] < 2) continue;  // promote on 2nd miss to avoid thrashing one-off experts
    // 16-sample LRU victim selection.
    int victim = clock_hand_;
    uint64_t best_t = last_use_[victim];
    for (int j = 1; j < sample_n; ++j) {
      const int idx = (clock_hand_ + j) % S;
      if (last_use_[idx] < best_t) {
        best_t = last_use_[idx];
        victim = idx;
      }
    }
    clock_hand_ = (clock_hand_ + sample_n) % S;
    const int old_k = slot_to_key_[victim];
    if (old_k >= 0) {
      key_to_slot_[old_k] = -1;
      set_tab_entry(old_k, host_dev_ + (size_t)old_k * L_.total);
      CUDA_CHECK(cudaMemcpyAsync(dtab + (size_t)old_k * 3, htab_.data() + (size_t)old_k * 3,
                                 3 * sizeof(glm::Fp8BMat), cudaMemcpyHostToDevice, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(abase + (size_t)victim * L_.total, host_pinned_ + (size_t)k * L_.total,
                               L_.total, cudaMemcpyHostToDevice, st));
    key_to_slot_[k] = victim;
    slot_to_key_[victim] = k;
    last_use_[victim] = ++tick_;
    miss_cnt_[k] = 0;
    set_tab_entry(k, abase + (size_t)victim * L_.total);
    CUDA_CHECK(cudaMemcpyAsync(dtab + (size_t)k * 3, htab_.data() + (size_t)k * 3,
                               3 * sizeof(glm::Fp8BMat), cudaMemcpyHostToDevice, st));
    ++promoted;
  }
  pending_.clear();
  return promoted;
}

size_t QwenFp8Experts::sleep_release() {
  if (asleep_ || !ready_) return 0;
  slots_before_sleep_ = n_resident_;
  const size_t freed = arena_.n + table_dev_.n;
  table_dev_.free();
  arena_.free();
  ready_ = false;
  n_resident_ = 0;
  asleep_ = true;
  return freed;
}

bool QwenFp8Experts::wake_restore(int max_slots, std::string* why) {
  if (!asleep_ && ready_) return true;
  const int want = max_slots >= 0 ? max_slots : slots_before_sleep_;
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const size_t tab_bytes = (size_t)n_keys() * 3 * sizeof(glm::Fp8BMat);
  if (fr < tab_bytes) {
    if (why) *why = "not enough free VRAM for FP8 expert table";
    return false;
  }
  upload_vram(want);
  return true;
}

}  // namespace hive::qwen
