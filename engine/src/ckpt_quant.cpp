// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Checkpoint weight formats — see hive/ckpt_quant.h.
#include "hive/ckpt_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace hive::ckq {

float e4m3_f32(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  const float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.f + m / 8.f, e - 7);
  return s ? -v : v;
}
float e2m1_f32(uint8_t n) {
  static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (n & 8) ? -t[n & 7] : t[n & 7];
}
float ue8m0_f32(uint8_t b) { return b == 255 ? NAN : std::ldexp(1.f, (int)b - 127); }
uint16_t f32_bf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}

bool csf_decode(const uint8_t* fixed, int64_t fixed_rows, int64_t fixed_cols, const uint32_t* exc, size_t n_exc, int R, int C, uint8_t* out,
                std::string* err) {
  auto fail = [&](const std::string& m) { if (err) *err = m; return false; };
  if (R <= 0 || C <= 0 || R % 16) return fail("CSF: rows not a multiple of 16");
  if (fixed_rows != R / 16 || fixed_cols != 16 + 8 * (int64_t)C)
    return fail("CSF: fixed shape [" + std::to_string(fixed_rows) + ", " + std::to_string(fixed_cols) + "] for scales [" + std::to_string(R) + ", " +
                std::to_string(C) + "]");
  const int64_t RC = (int64_t)R * C;
  if (RC > (int64_t)1 << 24) return fail("CSF: more scales than a 24-bit index addresses");
  for (int g = 0; g < R / 16; ++g) {
    const uint8_t* f = fixed + (size_t)g * fixed_cols;
    const uint8_t* body = f + 16;
    for (int r = 0; r < 16; ++r) {
      const int base = f[r];
      uint8_t* o = out + (size_t)(g * 16 + r) * C;
      const size_t n0 = (size_t)r * C;   // nibble position of (r, 0) inside the group
      for (int c = 0; c < C; ++c) {
        const size_t n = n0 + c;
        const int d = (body[n >> 1] >> ((n & 1) * 4)) & 15;
        o[c] = (uint8_t)(base + d);   // checked below (after the exceptions)
        if (base + d > 0x7E) o[c] = 0xFF;   // marked: invalid unless an exception replaces it
      }
    }
  }
  for (size_t i = 0; i < n_exc; ++i) {
    const uint32_t w = exc[i];
    const int64_t idx = w & 0xFFFFFF;
    const uint8_t v = (uint8_t)(w >> 24);
    if (idx >= RC) return fail("CSF: exception index " + std::to_string(idx) + " outside " + std::to_string(RC));
    const int r = (int)(idx / C), c = (int)(idx % C), g = r / 16;
    const size_t n = (size_t)(r % 16) * C + c;
    const int d = (fixed[(size_t)g * fixed_cols + 16 + (n >> 1)] >> ((n & 1) * 4)) & 15;
    if (d != 0) return fail("CSF: non-zero delta at exception index " + std::to_string(idx));
    if (v > 0x7E) return fail("CSF: exception value " + std::to_string(v) + " is not a finite non-negative E4M3 scale");
    out[idx] = v;
  }
  for (int64_t i = 0; i < RC; ++i)
    if (out[i] > 0x7E) return fail("CSF: scale " + std::to_string(i) + " (base + delta) is not a finite non-negative E4M3 value");
  return true;
}

namespace {
uint16_t read_u16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t read_u32(const uint8_t* p) { return uint32_t(read_u16(p)) | (uint32_t(read_u16(p + 2)) << 16); }
}

bool csf32_decode(const TensorInfo& bases, const TensorInfo& codes, const TensorInfo& page_bases, const TensorInfo& offsets,
                  const TensorInfo& exceptions, int R, int C, uint8_t* out, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  auto valid = [](const TensorInfo& t, const char* dtype, size_t bytes) {
    return t.dtype == dtype && t.numel() >= 0 && size_t(t.numel()) == t.nbytes / bytes && t.nbytes % bytes == 0 &&
           (t.nbytes == 0 || t.data != nullptr);
  };
  if (R <= 0 || R % 32 || C <= 0 || !out || !valid(bases, "U8", 1) || !valid(codes, "U8", 1) ||
      !valid(page_bases, "U32", 4) || !valid(offsets, "U16", 2) || !valid(exceptions, "U16", 2) ||
      bases.nbytes != size_t(R) || codes.nbytes != size_t(R) * C / 2)
    return fail("CSF32: invalid streams or shape");
  const size_t tile_cols = (size_t(C) + 3) / 4;
  const size_t tiles = ((size_t(R) + 127) / 128) * tile_cols;
  const size_t pages = (tiles + 31) / 32;
  const size_t blocks = size_t(R / 32) * ((size_t(C) + 1) / 2);
  if (page_bases.nbytes / 4 != pages || offsets.nbytes / 2 != blocks + pages)
    return fail("CSF32: invalid index sizes");
  for (int r = 0; r < R; ++r) if (bases.data[r] > 240) return fail("CSF32: row base outside 0..240");
  size_t b = 0, nibble = 0, start = 0, prev_page = size_t(-1);
  for (size_t tile = 0; tile < tiles; ++tile) {
    const size_t page = tile / 32, tr = tile / tile_cols, tc = tile % tile_cols;
    const size_t origin = read_u32(page_bases.data + 4 * page);
    for (int pair = 0; pair < 2; ++pair) {
      const size_t c0 = 4 * tc + 2 * pair;
      if (c0 >= size_t(C)) continue;
      const size_t width = std::min<size_t>(2, size_t(C) - c0);
      for (int block = 0; block < 4; ++block) {
        const size_t r0 = 128 * tr + 32 * block;
        if (r0 >= size_t(R)) continue;
        if (page != prev_page) {
          if (read_u16(offsets.data + 2 * (b + page)) != 0 || origin != 2 * start)
            return fail("CSF32: invalid page origin");
          prev_page = page;
        }
        const size_t end = origin / 2 + read_u16(offsets.data + 2 * (b + page + 1));
        if (end < start || end - start > 32 * width || end > exceptions.nbytes / 2)
          return fail("CSF32: invalid exception index");
        for (size_t r = 0; r < 32; ++r)
          for (size_t c = 0; c < width; ++c, ++nibble) {
            const unsigned code = (codes.data[nibble / 2] >> (4 * (nibble % 2))) & 15;
            out[(r0 + r) * C + c0 + c] = uint8_t(bases.data[r0 + r] + code);
          }
        int last = -1;
        for (size_t i = start; i < end; ++i) {
          const uint16_t word = read_u16(exceptions.data + 2 * i);
          const int pos = word & 255;
          if (pos >= 64 || size_t(pos % 2) >= width || pos <= last)
            return fail("CSF32: exception positions must increase and be in range");
          out[(r0 + pos / 2) * C + c0 + pos % 2] = uint8_t(word >> 8);
          last = pos;
        }
        start = end; ++b;
      }
    }
  }
  if (start != exceptions.nbytes / 2) return fail("CSF32: unused exception words");
  return true;
}

bool has_csf32(Checkpoint& ck, const std::string& base) {
  for (const char* n : {"bases", "codes", "page_bases", "offsets", "exceptions"})
    if (!ck.has(base + "weight_scale.csf32_" + n)) return false;
  return true;
}

bool has_csf(Checkpoint& ck, const std::string& base) {
  return !ck.has(base + "weight_scale") && (has_csf32(ck, base) ||
      (ck.has(base + "weight_scale.nvfp4_csf_fixed") && ck.has(base + "weight_scale.nvfp4_csf_exceptions")));
}

void nvfp4_scales(Checkpoint& ck, const std::string& base, int R, int C, uint8_t* out) {
  if (ck.has(base + "weight_scale")) {
    const TensorInfo& t = ck.get(base + "weight_scale");
    if (t.dtype != "F8_E4M3" || t.numel() != (int64_t)R * C) throw std::runtime_error("NVFP4 scale shape / dtype: " + base);
    std::memcpy(out, t.data, t.nbytes);
    return;
  }
  if (has_csf32(ck, base)) {
    const std::string p = base + "weight_scale.csf32_";
    std::string err;
    if (!csf32_decode(ck.get(p + "bases"), ck.get(p + "codes"), ck.get(p + "page_bases"), ck.get(p + "offsets"),
                       ck.get(p + "exceptions"), R, C, out, &err)) throw std::runtime_error(err + " (" + base + ")");
    return;
  }
  const TensorInfo& f = ck.get(base + "weight_scale.nvfp4_csf_fixed");
  const TensorInfo& e = ck.get(base + "weight_scale.nvfp4_csf_exceptions");
  if (f.dtype != "U8" || f.shape.size() != 2 || e.dtype != "U32" || e.shape.size() != 1) throw std::runtime_error("CSF dtype / rank: " + base);
  // the U32 words are little-endian in the file and unaligned in the mmap (8-byte header + JSON): copy them out
  std::vector<uint32_t> ex((size_t)e.numel());
  std::memcpy(ex.data(), e.data, e.nbytes);
  std::string err;
  if (!csf_decode(f.data, f.shape[0], f.shape[1], ex.data(), ex.size(), R, C, out, &err)) throw std::runtime_error(err + " (" + base + ")");
}

Dense dense_format(Checkpoint& ck, const std::string& base) {
  const TensorInfo& w = ck.get(base + "weight");
  if (w.dtype == "BF16") return Dense::BF16;
  if (w.dtype == "F8_E4M3" && ck.has(base + "weight_scale") && ck.get(base + "weight_scale").dtype == "U8") return Dense::MXFP8;
  if (w.dtype == "U8" && ck.has(base + "weight_scale_2") &&
      (has_csf(ck, base) || (ck.has(base + "weight_scale") && ck.get(base + "weight_scale").dtype == "F8_E4M3")))
    return Dense::NVFP4;
  if (w.dtype == "F8_E4M3" &&
      ((ck.has(base + "weight_scale") && ck.get(base + "weight_scale").dtype == "F32") ||
       (ck.has(base + "weight_scale_inv") && ck.get(base + "weight_scale_inv").dtype == "F32"))) return Dense::FP8Block;
  return Dense::Other;
}

const TensorInfo& fp8_block_scales(Checkpoint& ck, const std::string& base) {
  const TensorInfo& w = ck.get(base + "weight");
  const TensorInfo& s = ck.get(base + (ck.has(base + "weight_scale") ? "weight_scale" : "weight_scale_inv"));
  const int64_t sn = (w.shape[0] + 127) / 128, sk = (w.shape[1] + 127) / 128;
  const bool shape_ok = (s.shape.size() == 2 && s.shape[0] == sn && s.shape[1] == sk) ||
                        (s.shape.size() == 4 && s.shape[0] == sn && s.shape[1] == 1 && s.shape[2] == sk && s.shape[3] == 1);
  if (w.dtype != "F8_E4M3" || w.shape.size() != 2 || s.dtype != "F32" || !shape_ok)
    throw std::runtime_error("FP8 block scale shape / dtype: " + base);
  return s;
}

void dense_shape(Checkpoint& ck, const std::string& base, int64_t& N, int64_t& K) {
  const TensorInfo& w = ck.get(base + "weight");
  if (w.shape.size() != 2) throw std::runtime_error("dense weight must be 2-D: " + base);
  N = w.shape[0];
  K = dense_format(ck, base) == Dense::NVFP4 ? w.shape[1] * 2 : w.shape[1];
}

void mxfp8_parts(Checkpoint& ck, const std::string& base, const uint8_t*& q, const uint8_t*& s, int64_t& N, int64_t& K) {
  const TensorInfo& w = ck.get(base + "weight");
  const TensorInfo& sc = ck.get(base + "weight_scale");
  if (w.dtype != "F8_E4M3" || sc.dtype != "U8" || w.shape.size() != 2 || sc.shape.size() != 2 || w.shape[1] % 32 ||
      sc.shape[0] != w.shape[0] || sc.shape[1] != w.shape[1] / 32)
    throw std::runtime_error("MXFP8: expected F8_E4M3 [N, K] + U8 [N, K/32]: " + base);
  q = w.data; s = sc.data; N = w.shape[0]; K = w.shape[1];
}

std::vector<uint16_t> expand_bf16(Checkpoint& ck, const std::string& base, int threads) {
  const Dense f = dense_format(ck, base);
  const TensorInfo& w = ck.get(base + "weight");
  int64_t N = 0, K = 0;
  dense_shape(ck, base, N, K);
  std::vector<uint16_t> out((size_t)N * K);
  if (f == Dense::BF16) { std::memcpy(out.data(), w.data, w.nbytes); return out; }
  if (f == Dense::Other) throw std::runtime_error("unsupported weight format " + w.dtype + ": " + base);
  float lut8[256];
  for (int b = 0; b < 256; ++b) lut8[b] = e4m3_f32((uint8_t)b);
  std::vector<uint8_t> nv_scales;
  if (f == Dense::NVFP4) {
    nv_scales.resize(size_t(N) * (K / 16));
    nvfp4_scales(ck, base, int(N), int(K / 16), nv_scales.data());
  }
  const TensorInfo* bs = f == Dense::FP8Block ? &fp8_block_scales(ck, base) : nullptr;
  const TensorInfo* mx = nullptr;
  float gs = 1.f;
  if (f == Dense::MXFP8) {
    const uint8_t *q, *sc; int64_t n, k;
    mxfp8_parts(ck, base, q, sc, n, k);
    mx = &ck.get(base + "weight_scale");
  } else if (f == Dense::NVFP4) {
    const auto& g = ck.get(base + "weight_scale_2");
    if (K % 16 || g.dtype != "F32" || g.numel() != 1) throw std::runtime_error("NVFP4 scale shape: " + base);
    std::memcpy(&gs, g.data, 4);
  }
  auto run = [&](int64_t r0, int64_t r1) {
    if (f == Dense::MXFP8) {
      const TensorInfo& s = *mx;
      for (int64_t r = r0; r < r1; ++r)
        for (int64_t k = 0; k < K; ++k)
          out[(size_t)r * K + k] = f32_bf16(lut8[w.data[(size_t)r * K + k]] * ue8m0_f32(s.data[(size_t)r * (K / 32) + k / 32]));
    } else if (f == Dense::FP8Block) {
      for (int64_t r = r0; r < r1; ++r)
        for (int64_t k = 0; k < K; ++k) {
          float scale;
          std::memcpy(&scale, bs->data + 4 * ((r / 128) * bs->shape[1] + k / 128), 4);
          out[size_t(r) * K + k] = f32_bf16(lut8[w.data[size_t(r) * K + k]] * scale);
        }
    } else {
      for (int64_t r = r0; r < r1; ++r)
        for (int64_t k = 0; k < K; ++k) {
          const uint8_t byte = w.data[(size_t)r * (K / 2) + k / 2];
          const float v = e2m1_f32((k & 1) ? byte >> 4 : byte & 15);
          out[(size_t)r * K + k] = f32_bf16(v * (lut8[nv_scales[(size_t)r * (K / 16) + k / 16]] * gs));
        }
    }
  };
  const int nt = (int)std::max<int64_t>(1, std::min<int64_t>(threads, N / 64));
  if (nt == 1) { run(0, N); return out; }
  std::vector<std::thread> th;
  std::vector<std::string> errs(nt);
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&, t] { try { run(N * t / nt, N * (t + 1) / nt); } catch (const std::exception& e) { errs[t] = e.what(); } });
  for (auto& x : th) x.join();
  for (auto& e : errs) if (!e.empty()) throw std::runtime_error(e);
  return out;
}

std::vector<float> vec_f32(Checkpoint& ck, const std::string& name) {
  const TensorInfo& t = ck.get(name);
  std::vector<float> v((size_t)t.numel());
  if (t.dtype == "F32") std::memcpy(v.data(), t.data, t.nbytes);
  else if (t.dtype == "BF16") {
    for (size_t i = 0; i < v.size(); ++i) {
      uint16_t h;
      std::memcpy(&h, t.data + 2 * i, 2);
      const uint32_t u = (uint32_t)h << 16;
      std::memcpy(&v[i], &u, 4);
    }
  } else throw std::runtime_error("vector must be F32 or BF16: " + name + " (" + t.dtype + ")");
  return v;
}

}  // namespace hive::ckq
