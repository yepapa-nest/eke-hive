// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// VRAM-driven session admission and tiered victim selection for hived.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hive::session_evict {

// Eviction priority tiers (lowest tier is evicted first):
//   0: ephemeral 1-shot short sessions (<= 4K tokens, <= 1 turn)
//   1: short 1-shot sessions (<= 16K tokens, <= 1 turn)
//   2: small multi-turn sessions (<= 16K tokens)
//   3: long conversations (> 16K tokens) — protected until smaller sessions are reclaimed
inline int victim_tier(size_t tokens, uint32_t turns, bool smart) {
  if (!smart) return 0;
  if (turns <= 1 && tokens <= 4096) return 0;
  if (turns <= 1 && tokens <= 16384) return 1;
  if (tokens <= 16384) return 2;
  return 3;
}

// True when candidate (tier_a, last_used_a) should be evicted before (tier_b, last_used_b).
inline bool better_victim(int tier_a, double last_used_a, int tier_b, double last_used_b) {
  if (tier_a != tier_b) return tier_a < tier_b;
  return last_used_a < last_used_b;
}

// Decide whether admitting a new session must evict an existing idle VRAM session.
// Fixed mode (!vram_driven): evict once live_sessions >= max_sessions.
// VRAM-driven mode: never evict while live_sessions < hard_cap and either a pooled sequence is
// available or free VRAM stays at or above headroom_bytes + per_seq_bytes.
inline bool need_admission_evict(bool vram_driven, int live_sessions, int max_sessions, int hard_cap,
                                 bool pool_has_seq, size_t free_vram_bytes, size_t headroom_bytes,
                                 size_t per_seq_bytes) {
  if (!vram_driven) return live_sessions >= max_sessions;
  if (live_sessions >= hard_cap) return true;
  if (pool_has_seq) return false;
  const size_t floor_bytes = headroom_bytes + per_seq_bytes;
  return free_vram_bytes < floor_bytes;
}

}  // namespace hive::session_evict
