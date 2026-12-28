// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Family-agnostic content-addressed LRU Vision Embedding Cache (HIVE_VISION_CACHE, default on, 256 MiB host RAM).
// Stores encoded post-projector BF16 vision tokens in host memory (zero permanent VRAM footprint) keyed by
// 128-bit content digest + (n_vit_h, n_vit_w, n_bytes), eliminating repeated ViT passes across turns and sessions.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace hive {

struct VisionCacheKey {
  uint64_t h0 = 0;
  uint64_t h1 = 0;
  int32_t gh = 0;
  int32_t gw = 0;
  size_t out_bytes = 0;

  bool operator==(const VisionCacheKey& o) const {
    return h0 == o.h0 && h1 == o.h1 && gh == o.gh && gw == o.gw && out_bytes == o.out_bytes;
  }
};

struct VisionCacheKeyHash {
  size_t operator()(const VisionCacheKey& k) const noexcept {
    uint64_t x = k.h0 ^ (k.h1 * 0x9e3779b97f4a7c15ULL);
    x ^= (static_cast<uint64_t>(static_cast<uint32_t>(k.gh)) << 32) | static_cast<uint32_t>(k.gw);
    x ^= k.out_bytes * 0xbf58476d1ce4e5b9ULL;
    return static_cast<size_t>(x);
  }
};

class VisionEmbedCache {
 public:
  VisionEmbedCache() {
    const char* en = std::getenv("HIVE_VISION_CACHE");
    enabled_ = !(en && std::strcmp(en, "0") == 0);
    size_t mb = 256;
    if (const char* v = std::getenv("HIVE_VISION_CACHE_MB"); v && *v) {
      const int parsed = std::atoi(v);
      mb = parsed > 0 ? static_cast<size_t>(parsed) : 0;
    }
    max_bytes_ = mb << 20;
    if (max_bytes_ == 0) enabled_ = false;
  }

  bool enabled() const { return enabled_; }
  uint64_t hits() const { std::lock_guard<std::mutex> lk(mu_); return hits_; }
  uint64_t misses() const { std::lock_guard<std::mutex> lk(mu_); return misses_; }
  size_t bytes_used() const { std::lock_guard<std::mutex> lk(mu_); return used_bytes_; }

  bool lookup(const VisionCacheKey& key, std::vector<uint8_t>& out) const {
    if (!enabled_ || key.out_bytes == 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) {
      ++misses_;
      return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->data;
    ++hits_;
    return true;
  }

  void insert(const VisionCacheKey& key, std::vector<uint8_t>&& data) {
    if (!enabled_ || data.empty() || data.size() != key.out_bytes || data.size() > max_bytes_) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it != map_.end()) {
      used_bytes_ -= it->second->data.size();
      it->second->data = std::move(data);
      used_bytes_ += it->second->data.size();
      lru_.splice(lru_.begin(), lru_, it->second);
    } else {
      while (used_bytes_ + data.size() > max_bytes_ && !lru_.empty()) {
        used_bytes_ -= lru_.back().data.size();
        map_.erase(lru_.back().key);
        lru_.pop_back();
      }
      lru_.push_front(Entry{key, std::move(data)});
      map_[key] = lru_.begin();
      used_bytes_ += lru_.front().data.size();
    }
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    map_.clear();
    lru_.clear();
    used_bytes_ = 0;
  }

 private:
  struct Entry {
    VisionCacheKey key;
    std::vector<uint8_t> data;
  };
  bool enabled_ = true;
  size_t max_bytes_ = 256ull << 20;
  mutable std::mutex mu_;
  mutable std::list<Entry> lru_;
  mutable std::unordered_map<VisionCacheKey, typename std::list<Entry>::iterator, VisionCacheKeyHash> map_;
  mutable size_t used_bytes_ = 0;
  mutable uint64_t hits_ = 0;
  mutable uint64_t misses_ = 0;
};

}  // namespace hive
