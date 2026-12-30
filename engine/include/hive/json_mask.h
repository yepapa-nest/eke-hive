// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Per-request JSON / JSON-Schema constrained decoding (OpenAI "response_format": json_object / json_schema).
//   Pure C++20 RFC 8259 streaming pushdown automaton with optional top-level JSON Schema enforcement
//   (required keys, allowed properties when additionalProperties=false, and per-property JSON value types).
//   Activates only outside thinking blocks (in_think == false): reasoning inside <think>...</think> stays
//   100% unconstrained, and once </think> is emitted the answer is guaranteed to be valid JSON terminated by EOS.
//   Host side only — no CUDA (tools/test_json_mask_cpu.py).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hive/sampler.h"

namespace hive::jsonmask {

constexpr uint8_t kTokSpecial = 1 << 0;
constexpr uint8_t kTokWsOnly  = 1 << 1;
constexpr uint8_t kTokSafeStr = 1 << 2;  // non-empty, no '"', '\\', or byte < 0x20
constexpr uint8_t kTokDigits  = 1 << 3;  // non-empty, all '0'..'9'

struct Vocab {
  int32_t size = 0;
  std::vector<uint32_t> off;    // size + 1
  std::vector<uint8_t> bytes;
  std::vector<uint8_t> flags;   // size
  std::vector<int32_t> eos_ids;

  std::string_view tok(int32_t id) const {
    if (id < 0 || id >= size) return {};
    return {reinterpret_cast<const char*>(bytes.data() + off[id]), off[id + 1] - off[id]};
  }

  void classify() {
    flags.resize((size_t)size, 0);
    for (int32_t id = 0; id < size; ++id) {
      const uint8_t f0 = flags[id] & kTokSpecial;
      std::string_view s = tok(id);
      if (f0 || s.empty()) { flags[id] = f0; continue; }
      bool ws = true, safe = true, dig = true;
      for (unsigned char c : s) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') ws = false;
        if (c < 0x20 || c == '"' || c == '\\') safe = false;
        if (c < '0' || c > '9') dig = false;
      }
      uint8_t f = 0;
      if (ws) f |= kTokWsOnly;
      if (safe) f |= kTokSafeStr;
      if (dig) f |= kTokDigits;
      flags[id] = f;
    }
  }

  // Binary format written by server/hive_server.py:
  //   magic[4] = "HVOC", uint32_t version (=1), uint32_t vocab_size,
  //   uint8_t special[vocab_size], uint32_t off[vocab_size + 1], uint8_t data[off[vocab_size]]
  static std::shared_ptr<const Vocab> load_file(const std::string& path, int32_t expect_vocab = 0) {
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<const Vocab>> cache;
    {
      std::lock_guard<std::mutex> lk(mu);
      auto it = cache.find(path);
      if (it != cache.end()) return it->second;
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return nullptr;
    struct FClose { FILE* fp; ~FClose() { if (fp) std::fclose(fp); } } fc{f};
    char magic[4] = {};
    uint32_t ver = 0, n = 0;
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "HVOC", 4) != 0) return nullptr;
    if (std::fread(&ver, 4, 1, f) != 1 || ver != 1) return nullptr;
    if (std::fread(&n, 4, 1, f) != 1 || n == 0 || n > 2000000u) return nullptr;
    if (expect_vocab > 0 && (int32_t)n > expect_vocab) return nullptr;
    auto v = std::make_shared<Vocab>();
    v->size = (int32_t)n;
    v->flags.resize(n);
    v->off.resize(n + 1);
    if (std::fread(v->flags.data(), 1, n, f) != n) return nullptr;
    if (std::fread(v->off.data(), 4, n + 1, f) != n + 1) return nullptr;
    const uint32_t total = v->off[n];
    if (total > (1u << 28)) return nullptr;  // 256 MiB sanity limit
    for (uint32_t i = 0; i < n; ++i) if (v->off[i] > v->off[i + 1]) return nullptr;
    v->bytes.resize(total);
    if (total > 0 && std::fread(v->bytes.data(), 1, total, f) != total) return nullptr;
    for (uint32_t i = 0; i < n; ++i) v->flags[i] = v->flags[i] ? kTokSpecial : 0;
    v->classify();
    std::lock_guard<std::mutex> lk(mu);
    cache[path] = v;
    return v;
  }
};

// Allowed JSON value type bitmask (0x3F = any valid JSON value)
enum ValMask : uint8_t {
  kValObj  = 1 << 0,
  kValArr  = 1 << 1,
  kValStr  = 1 << 2,
  kValNum  = 1 << 3,
  kValInt  = 1 << 4,  // integer only (no '.', 'e', 'E')
  kValBool = 1 << 5,
  kValNull = 1 << 6,
  kValAny  = 0x7F,
};

struct Schema {
  uint8_t root_mask = kValObj;        // default: json_object
  bool strict_props = false;          // true when additionalProperties == false and properties is non-empty
  std::vector<std::string> required;  // top-level required property names
  std::unordered_map<std::string, uint8_t> prop_types;  // property name -> ValMask
};

enum class Phase : uint8_t {
  kExpectValue,
  kObjKeyOrEnd,
  kObjKey,
  kObjKeyStr,
  kObjKeyEsc,
  kObjKeyU0, kObjKeyU1, kObjKeyU2, kObjKeyU3,
  kObjColon,
  kObjCommaOrEnd,
  kArrValOrEnd,
  kArrCommaOrEnd,
  kString,
  kStrEsc,
  kStrU0, kStrU1, kStrU2, kStrU3,
  kNumNeg,
  kNumZero,
  kNumInt,
  kNumDot,
  kNumFrac,
  kNumExpSign,
  kNumExpFirst,
  kNumExp,
  kLit,
  kDone,
};

struct Parser {
  static constexpr int kMaxDepth = 32;
  static constexpr uint8_t kMaxStructuralWs = 24;  // prevents degenerate whitespace loops between JSON tokens while preserving pretty-printing
  Phase phase = Phase::kExpectValue;
  uint8_t stack[kMaxDepth] = {};   // 0 = array, 1 = object
  int depth = 0;
  uint8_t expect_mask = kValObj;
  bool num_int_only = false;
  uint8_t lit_kind = 0;            // 0 = true, 1 = false, 2 = null
  uint8_t lit_pos = 0;
  uint8_t trailing_ws = 0;
  uint8_t ws_run = 0;              // consecutive structural whitespace bytes in the current phase
  // Top-level object schema tracking (active when depth == 1 && stack[0] == 1)
  std::string cur_key;
  uint64_t seen_props_mask = 0;    // bit i = schema prop i already emitted (for <= 64 properties)
  std::vector<std::string> seen_extra;  // fallback if > 64 properties

  static bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
  static bool is_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
  }

  void reset(const Schema& sc) {
    phase = Phase::kExpectValue;
    depth = 0;
    expect_mask = sc.root_mask ? sc.root_mask : kValObj;
    num_int_only = false;
    lit_kind = 0; lit_pos = 0;
    trailing_ws = 0;
    ws_run = 0;
    cur_key.clear();
    seen_props_mask = 0;
    seen_extra.clear();
  }
};

struct CompiledSchema {
  Schema raw;
  std::vector<std::string> prop_names;      // indexed 0..N-1 for bitmask tracking
  std::vector<uint8_t> prop_masks;
  std::vector<int> req_indices;             // indices into prop_names (or -1 if not in prop_names)
  std::vector<std::string> req_extra;       // required keys not listed in prop_names

  void compile(const Schema& s) {
    raw = s;
    prop_names.clear(); prop_masks.clear(); req_indices.clear(); req_extra.clear();
    for (const auto& kv : s.prop_types) {
      prop_names.push_back(kv.first);
      prop_masks.push_back(kv.second ? kv.second : kValAny);
    }
    for (const auto& rk : s.required) {
      int idx = -1;
      for (size_t i = 0; i < prop_names.size(); ++i) if (prop_names[i] == rk) { idx = (int)i; break; }
      if (idx >= 0) req_indices.push_back(idx);
      else req_extra.push_back(rk);
    }
  }

  int prop_index(std::string_view k) const {
    for (size_t i = 0; i < prop_names.size(); ++i) if (prop_names[i] == k) return (int)i;
    return -1;
  }

  bool is_seen(const Parser& p, int idx, std::string_view k) const {
    if (idx >= 0 && idx < 64) return (p.seen_props_mask & (1ULL << idx)) != 0;
    for (const auto& x : p.seen_extra) if (x == k) return true;
    return false;
  }

  void mark_seen(Parser& p, int idx, const std::string& k) const {
    if (idx >= 0 && idx < 64) p.seen_props_mask |= (1ULL << idx);
    else p.seen_extra.push_back(k);
  }

  bool all_required_seen(const Parser& p) const {
    for (int idx : req_indices) {
      if (idx < 64) { if ((p.seen_props_mask & (1ULL << idx)) == 0) return false; }
      else { if (!is_seen(p, idx, prop_names[idx])) return false; }
    }
    for (const auto& rk : req_extra) {
      bool found = false;
      for (const auto& x : p.seen_extra) if (x == rk) { found = true; break; }
      if (!found) return false;
    }
    return true;
  }

  // Can we still emit at least one more property on the root object?
  bool has_remaining_prop(const Parser& p) const {
    if (!raw.strict_props) return true;
    for (size_t i = 0; i < prop_names.size(); ++i)
      if (!is_seen(p, (int)i, prop_names[i])) return true;
    return false;
  }

  // Does any unseen allowed property start with prefix?
  bool has_prop_prefix(const Parser& p, std::string_view prefix) const {
    if (!raw.strict_props) return true;
    for (size_t i = 0; i < prop_names.size(); ++i) {
      if (is_seen(p, (int)i, prop_names[i])) continue;
      if (prop_names[i].size() >= prefix.size() && prop_names[i].compare(0, prefix.size(), prefix) == 0) return true;
    }
    return false;
  }
};

inline bool after_value(Parser& p) {
  p.ws_run = 0;
  if (p.depth == 0) { p.phase = Phase::kDone; return true; }
  p.phase = p.stack[p.depth - 1] ? Phase::kObjCommaOrEnd : Phase::kArrCommaOrEnd;
  return true;
}

inline bool start_value(Parser& p, unsigned char c) {
  const uint8_t m = p.expect_mask;
  if (c == '{') {
    if (!(m & kValObj) || p.depth >= Parser::kMaxDepth) return false;
    p.stack[p.depth++] = 1;
    p.phase = Phase::kObjKeyOrEnd;
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  if (c == '[') {
    if (!(m & kValArr) || p.depth >= Parser::kMaxDepth) return false;
    p.stack[p.depth++] = 0;
    p.phase = Phase::kArrValOrEnd;
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  if (c == '"') {
    if (!(m & kValStr)) return false;
    p.phase = Phase::kString;
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  if (c == 't') {
    if (!(m & kValBool)) return false;
    p.phase = Phase::kLit; p.lit_kind = 0; p.lit_pos = 1;
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  if (c == 'f') {
    if (!(m & kValBool)) return false;
    p.phase = Phase::kLit; p.lit_kind = 1; p.lit_pos = 1;
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  if (c == 'n') {
    if (!(m & kValNull)) return false;
    p.phase = Phase::kLit; p.lit_kind = 2; p.lit_pos = 1;
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  if (c == '-' || (c >= '0' && c <= '9')) {
    if (!(m & (kValNum | kValInt))) return false;
    p.num_int_only = (m & kValInt) != 0 && (m & kValNum) == 0;
    p.phase = (c == '-') ? Phase::kNumNeg : (c == '0' ? Phase::kNumZero : Phase::kNumInt);
    p.expect_mask = kValAny;
    p.ws_run = 0;
    return true;
  }
  return false;
}

inline bool step_byte(Parser& p, const CompiledSchema& sc, unsigned char c) {
  const bool root_obj = (p.depth == 1 && p.stack[0] == 1);
  for (int rep = 0; rep < 2; ++rep) {
    switch (p.phase) {
      case Phase::kExpectValue:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        return start_value(p, c);

      case Phase::kObjKeyOrEnd:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        if (c == '}') {
          if (root_obj && !sc.all_required_seen(p)) return false;
          --p.depth;
          return after_value(p);
        }
        if (c == '"') {
          if (root_obj && !sc.has_remaining_prop(p)) return false;
          p.cur_key.clear();
          p.ws_run = 0;
          p.phase = Phase::kObjKeyStr;
          return true;
        }
        return false;

      case Phase::kObjKey:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        if (c == '"') {
          if (root_obj && !sc.has_remaining_prop(p)) return false;
          p.cur_key.clear();
          p.ws_run = 0;
          p.phase = Phase::kObjKeyStr;
          return true;
        }
        return false;

      case Phase::kObjKeyStr:
        if (c == '"') {
          if (root_obj) {
            const int idx = sc.prop_index(p.cur_key);
            if (sc.raw.strict_props && idx < 0) return false;
            if (sc.raw.strict_props && sc.is_seen(p, idx, p.cur_key)) return false;
            if (idx >= 0 || !sc.req_extra.empty()) sc.mark_seen(p, idx, p.cur_key);
          }
          p.ws_run = 0;
          p.phase = Phase::kObjColon;
          return true;
        }
        if (c == '\\') {
          if (root_obj && sc.raw.strict_props) return false;  // strict ASCII property names
          p.phase = Phase::kObjKeyEsc;
          return true;
        }
        if (c < 0x20) return false;
        if (root_obj) {
          if (p.cur_key.size() < 256) p.cur_key.push_back((char)c);
          if (sc.raw.strict_props && !sc.has_prop_prefix(p, p.cur_key)) return false;
        }
        return true;

      case Phase::kObjKeyEsc:
        if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
          p.phase = Phase::kObjKeyStr; return true;
        }
        if (c == 'u') { p.phase = Phase::kObjKeyU0; return true; }
        return false;

      case Phase::kObjKeyU0: case Phase::kObjKeyU1: case Phase::kObjKeyU2: case Phase::kObjKeyU3:
        if (!Parser::is_hex(c)) return false;
        p.phase = (p.phase == Phase::kObjKeyU3) ? Phase::kObjKeyStr : static_cast<Phase>((uint8_t)p.phase + 1);
        return true;

      case Phase::kObjColon:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        if (c == ':') {
          p.ws_run = 0;
          p.phase = Phase::kExpectValue;
          p.expect_mask = kValAny;
          if (root_obj) {
            const int idx = sc.prop_index(p.cur_key);
            if (idx >= 0) p.expect_mask = sc.prop_masks[idx];
          }
          return true;
        }
        return false;

      case Phase::kObjCommaOrEnd:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        if (c == ',') {
          if (root_obj && !sc.has_remaining_prop(p)) return false;
          p.ws_run = 0;
          p.phase = Phase::kObjKey;
          return true;
        }
        if (c == '}') {
          if (root_obj && !sc.all_required_seen(p)) return false;
          --p.depth;
          return after_value(p);
        }
        return false;

      case Phase::kArrValOrEnd:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        if (c == ']') { --p.depth; return after_value(p); }
        p.expect_mask = kValAny;
        return start_value(p, c);

      case Phase::kArrCommaOrEnd:
        if (Parser::is_ws(c)) { if (p.ws_run < Parser::kMaxStructuralWs) { ++p.ws_run; return true; } return false; }
        if (c == ',') { p.ws_run = 0; p.phase = Phase::kExpectValue; p.expect_mask = kValAny; return true; }
        if (c == ']') { --p.depth; return after_value(p); }
        return false;

      case Phase::kString:
        if (c == '"') return after_value(p);
        if (c == '\\') { p.phase = Phase::kStrEsc; return true; }
        return c >= 0x20;

      case Phase::kStrEsc:
        if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
          p.phase = Phase::kString; return true;
        }
        if (c == 'u') { p.phase = Phase::kStrU0; return true; }
        return false;

      case Phase::kStrU0: case Phase::kStrU1: case Phase::kStrU2: case Phase::kStrU3:
        if (!Parser::is_hex(c)) return false;
        p.phase = (p.phase == Phase::kStrU3) ? Phase::kString : static_cast<Phase>((uint8_t)p.phase + 1);
        return true;

      case Phase::kNumNeg:
        if (c == '0') { p.phase = Phase::kNumZero; return true; }
        if (c >= '1' && c <= '9') { p.phase = Phase::kNumInt; return true; }
        return false;

      case Phase::kNumZero:
        if (c == '.' && !p.num_int_only) { p.phase = Phase::kNumDot; return true; }
        if ((c == 'e' || c == 'E') && !p.num_int_only) { p.phase = Phase::kNumExpSign; return true; }
        if (Parser::is_ws(c) || c == ',' || c == '}' || c == ']') {
          after_value(p); continue;  // reprocess delimiter in kObjCommaOrEnd / kArrCommaOrEnd / kDone
        }
        return false;

      case Phase::kNumInt:
        if (c >= '0' && c <= '9') return true;
        if (c == '.' && !p.num_int_only) { p.phase = Phase::kNumDot; return true; }
        if ((c == 'e' || c == 'E') && !p.num_int_only) { p.phase = Phase::kNumExpSign; return true; }
        if (Parser::is_ws(c) || c == ',' || c == '}' || c == ']') {
          after_value(p); continue;
        }
        return false;

      case Phase::kNumDot:
        if (c >= '0' && c <= '9') { p.phase = Phase::kNumFrac; return true; }
        return false;

      case Phase::kNumFrac:
        if (c >= '0' && c <= '9') return true;
        if (c == 'e' || c == 'E') { p.phase = Phase::kNumExpSign; return true; }
        if (Parser::is_ws(c) || c == ',' || c == '}' || c == ']') {
          after_value(p); continue;
        }
        return false;

      case Phase::kNumExpSign:
        if (c == '+' || c == '-') { p.phase = Phase::kNumExpFirst; return true; }
        if (c >= '0' && c <= '9') { p.phase = Phase::kNumExp; return true; }
        return false;

      case Phase::kNumExpFirst:
        if (c >= '0' && c <= '9') { p.phase = Phase::kNumExp; return true; }
        return false;

      case Phase::kNumExp:
        if (c >= '0' && c <= '9') return true;
        if (Parser::is_ws(c) || c == ',' || c == '}' || c == ']') {
          after_value(p); continue;
        }
        return false;

      case Phase::kLit: {
        static const char* const lits[3] = {"true", "false", "null"};
        const char* s = lits[p.lit_kind];
        if ((char)c != s[p.lit_pos]) return false;
        ++p.lit_pos;
        if (s[p.lit_pos] == '\0') return after_value(p);
        return true;
      }

      case Phase::kDone:
        if (Parser::is_ws(c) && p.trailing_ws < 4) { ++p.trailing_ws; return true; }
        return false;
    }
  }
  return false;
}

inline bool is_eos_token(int32_t t, const std::vector<int32_t>& eos_ids) {
  for (int32_t e : eos_ids) if (e == t) return true;
  return false;
}

// Fast check whether emitting token `tid` keeps the JSON parser valid.
inline bool accepts_token(const Parser& p, const CompiledSchema& sc, const Vocab& v,
                          const std::vector<int32_t>& eos_ids, int32_t tid) {
  if (tid < 0 || tid >= v.size) return false;
  if (p.phase == Phase::kDone) return is_eos_token(tid, eos_ids);
  const uint8_t f = v.flags[tid];
  if (f & kTokSpecial) {
    // Allow EOS if a root-level number just finished cleanly (unlikely for json_object, handled for scalar root).
    if (p.depth == 0 && (p.phase == Phase::kNumZero || p.phase == Phase::kNumInt || p.phase == Phase::kNumFrac || p.phase == Phase::kNumExp))
      return is_eos_token(tid, eos_ids);
    return false;
  }
  // O(1) fast paths covering >90% of vocabulary tokens in hot states:
  if (p.phase == Phase::kString && (f & kTokSafeStr)) return true;
  if (p.phase == Phase::kObjKeyStr && (f & kTokSafeStr) && !(p.depth == 1 && p.stack[0] == 1)) return true;
  if ((p.phase == Phase::kNumInt || p.phase == Phase::kNumFrac || p.phase == Phase::kNumExp) && (f & kTokDigits)) return true;
  if (f & kTokWsOnly) {
    if (p.phase == Phase::kString) return true;
    if (p.phase == Phase::kExpectValue || p.phase == Phase::kObjKeyOrEnd || p.phase == Phase::kObjKey ||
        p.phase == Phase::kObjColon || p.phase == Phase::kObjCommaOrEnd || p.phase == Phase::kArrValOrEnd ||
        p.phase == Phase::kArrCommaOrEnd) {
      return (size_t)p.ws_run + v.tok(tid).size() <= Parser::kMaxStructuralWs;
    }
  }
  std::string_view s = v.tok(tid);
  if (s.empty()) return false;
  // O(1) first-byte pre-rejection BEFORE copying Parser (avoids up to 262K std::string/std::vector copies on fallback scans):
  const unsigned char c0 = (unsigned char)s[0];
  switch (p.phase) {
    case Phase::kExpectValue:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else {
        const uint8_t m = p.expect_mask;
        if (c0 == '{') { if (!(m & kValObj) || p.depth >= Parser::kMaxDepth) return false; }
        else if (c0 == '[') { if (!(m & kValArr) || p.depth >= Parser::kMaxDepth) return false; }
        else if (c0 == '"') { if (!(m & kValStr)) return false; }
        else if (c0 == 't' || c0 == 'f') { if (!(m & kValBool)) return false; }
        else if (c0 == 'n') { if (!(m & kValNull)) return false; }
        else if (c0 == '-' || (c0 >= '0' && c0 <= '9')) { if (!(m & (kValNum | kValInt))) return false; }
        else return false;
      }
      break;
    case Phase::kObjKeyOrEnd:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else if (c0 != '}' && c0 != '"') return false;
      break;
    case Phase::kObjKey:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else if (c0 != '"') return false;
      break;
    case Phase::kObjColon:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else if (c0 != ':') return false;
      break;
    case Phase::kObjCommaOrEnd:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else if (c0 != ',' && c0 != '}') return false;
      break;
    case Phase::kArrValOrEnd:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else if (c0 != ']' && c0 != '{' && c0 != '[' && c0 != '"' &&
          c0 != 't' && c0 != 'f' && c0 != 'n' && c0 != '-' && !(c0 >= '0' && c0 <= '9'))
        return false;
      break;
    case Phase::kArrCommaOrEnd:
      if (Parser::is_ws(c0)) { if (p.ws_run >= Parser::kMaxStructuralWs) return false; }
      else if (c0 != ',' && c0 != ']') return false;
      break;
    case Phase::kNumNeg:
    case Phase::kNumDot:
    case Phase::kNumExpFirst:
      if (!(c0 >= '0' && c0 <= '9')) return false;
      break;
    case Phase::kLit: {
      static const char* const lits[3] = {"true", "false", "null"};
      if ((char)c0 != lits[p.lit_kind][p.lit_pos]) return false;
      break;
    }
    default:
      break;
  }
  Parser tmp = p;
  for (unsigned char c : s) if (!step_byte(tmp, sc, c)) return false;
  return true;
}

struct State {
  bool on = false;
  std::shared_ptr<const Vocab> vocab;
  CompiledSchema schema;
  std::vector<int32_t> eos_ids;
  int32_t think_start = -1, think_end = -1;
  bool in_think = false;
  Parser parser;
  long rows = 0;

  void init(std::shared_ptr<const Vocab> v, const Schema& sc, std::vector<int32_t> eos,
            int32_t t_start, int32_t t_end, bool start_in_think) {
    vocab = std::move(v);
    schema.compile(sc);
    eos_ids = std::move(eos);
    think_start = t_start;
    think_end = t_end;
    in_think = start_in_think;
    parser.reset(sc);
    rows = 0;
    on = vocab && vocab->size > 0 && !eos_ids.empty();
  }

  bool active() const { return on && !in_think; }

  void feed(int32_t t) {
    if (!on) return;
    if (in_think) {
      if (think_end >= 0 && t == think_end) in_think = false;
      return;
    }
    if (think_start >= 0 && t == think_start && parser.depth == 0 && parser.phase == Phase::kExpectValue) {
      in_think = true;
      return;
    }
    if (is_eos_token(t, eos_ids)) { parser.phase = Phase::kDone; return; }
    std::string_view s = vocab->tok(t);
    for (unsigned char c : s) {
      if (!step_byte(parser, schema, c)) break;
    }
  }

  // Sample from row[0..V-1] conditioned on valid next JSON tokens.
  int32_t sample(const float* row, int V, float temperature, float top_p, int top_k, float min_p, std::mt19937_64& rng) {
    ++rows;
    const int n = std::min(V, vocab->size);
    // Once JSON is complete, force the highest-logit EOS token immediately.
    if (parser.phase == Phase::kDone) {
      int32_t best = eos_ids.front();
      float bv = -INFINITY;
      for (int32_t e : eos_ids) {
        if (e >= 0 && e < n && row[e] > bv) { bv = row[e]; best = e; }
      }
      return best;
    }

    // Greedy fast path: O(V) float compare with only ~O(log V) accepts_token calls!
    if (temperature <= 0.f) {
      int32_t best = -1;
      float bv = -INFINITY;
      for (int32_t id = 0; id < n; ++id) {
        const float lv = row[id];
        if (!(lv > bv)) continue;
        if (accepts_token(parser, schema, *vocab, eos_ids, id)) { bv = lv; best = id; }
      }
      return best >= 0 ? best : eos_ids.front();
    }

    // Sampled fast path: gather top-M raw logits first; if valid tokens dominate (>20*T above threshold), sample directly.
    constexpr int kFastM = 256;
    const int M = std::min(n, std::max(kFastM, top_k > 0 ? top_k * 2 : kFastM));
    static thread_local std::vector<std::pair<float, int32_t>> top;
    top.clear();
    top.reserve((size_t)M + 1);
    float thresh = -INFINITY;
    auto push_top = [&](float lv, int32_t id) {
      if ((int)top.size() < M) {
        top.emplace_back(lv, id);
        if ((int)top.size() == M) {
          std::make_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
          thresh = top.front().first;
        }
      } else if (lv > thresh) {
        std::pop_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        top.back() = {lv, id};
        std::push_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        thresh = top.front().first;
      }
    };
    for (int32_t id = 0; id < n; ++id) {
      const float lv = row[id];
      if ((int)top.size() < M || lv > thresh) push_top(lv, id);
    }

    static thread_local std::vector<int32_t> cand_ids;
    static thread_local std::vector<float> cand_lg;
    cand_ids.clear(); cand_lg.clear();
    float max_valid = -INFINITY;
    for (const auto& kv : top) {
      if (accepts_token(parser, schema, *vocab, eos_ids, kv.second)) {
        cand_ids.push_back(kv.second);
        cand_lg.push_back(kv.first);
        if (kv.first > max_valid) max_valid = kv.first;
      }
    }
    const bool fast_ok = !cand_ids.empty() && ((int)top.size() < M || (max_valid - thresh) > 20.f * temperature);
    if (fast_ok) {
      return cand_ids[sampling::sample(cand_lg, temperature, top_p, top_k, min_p, rng)];
    }

    // Full fallback when top-M had no dominant valid token (e.g., forcing '{' right after </think>):
    // sample directly over the compact valid subset instead of scanning 262K -INFINITY entries.
    cand_ids.clear();
    cand_lg.clear();
    for (int32_t id = 0; id < n; ++id) {
      if (accepts_token(parser, schema, *vocab, eos_ids, id)) {
        cand_ids.push_back(id);
        cand_lg.push_back(row[id]);
      }
    }
    if (cand_ids.empty()) return eos_ids.front();
    return cand_ids[sampling::sample(cand_lg, temperature, top_p, top_k, min_p, rng)];
  }
};

}  // namespace hive::jsonmask
