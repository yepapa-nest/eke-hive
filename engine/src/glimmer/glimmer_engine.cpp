// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Native Muse Glimmer 1.5 engine implementation (NVFP4 W4A4/W4A16, paged BF16 KV, ViT-G/14 vision, DFlash-2).
#include "hive/glimmer/glimmer_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "hive/cache_reserve.h"
#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/glimmer/glimmer_vision.h"
#include "hive/q27/q27_lowp.h"
#include "hive/safetensors.h"
#include "hive/vision_cache.h"

namespace hive::glimmer {
namespace {

bool env_on(const char* name, bool def) {
  const char* v = getenv(name);
  if (!v || !*v) return def;
  return std::atoi(v) != 0;
}

int env_int(const char* name, int def) {
  const char* v = getenv(name);
  return (v && *v) ? std::atoi(v) : def;
}

struct OwnedNvfp4 {
  DevBuf packed;
  DevBuf scales;
  DevBuf scales_swz;  // populated only for W4A4 prefill layers
  DevBuf mxfp8_q;     // optional pre-converted MXFP8 weight cache for M > 64 prefill (HIVE_GLIMMER_PREFILL_MXFP8_CACHE)
  DevBuf mxfp8_s;     // optional pre-swizzled VEC32_UE8M0 scales for mxfp8_q
  int N = 0, K = 0;
  float scale2 = 1.f;
  float input_scale = 0.f;
  int n_segs = 1;
  int seg_end[k::Nvfp4Mat::kMaxSegs] = {};
  float seg_s2[k::Nvfp4Mat::kMaxSegs] = {1.f};

  k::Nvfp4Mat view() const {
    k::Nvfp4Mat m{packed.as<uint8_t>(), scales.as<uint8_t>(), scales_swz.as<uint8_t>(), N, K, scale2, input_scale, n_segs};
    for (int i = 0; i < k::Nvfp4Mat::kMaxSegs; ++i) {
      m.seg_end[i] = seg_end[i];
      m.seg_s2[i] = seg_s2[i];
    }
    return m;
  }
};

struct LayerW {
  DevBuf in_ln, post_attn_ln, pre_ff_ln, post_ff_ln;  // +1.0 offset pre-folded on load
  OwnedNvfp4 qkvg, o;  // qkvg packs [q, k, v] or [q, k, v, gate] with per-segment weight_scale_2
  OwnedNvfp4 mlp_gu;   // merged [gate, up] when input_scale and scale2 match (all 52 Glimmer 1.5 layers)
  OwnedNvfp4 mlp_gate, mlp_up, mlp_down;
  bool mlp_gu_merged = false;
};

float read_scalar_f32(const TensorInfo* t, const std::string& name) {
  HIVE_CHECK(t && t->dtype == "F32" && t->numel() == 1, "glimmer: missing F32 scalar " + name);
  float v = 1.f;
  memcpy(&v, t->data, 4);
  return v;
}

// Upload BF16 norm weight, optionally folding Gemma-style +1.0 offset on host before H2D.
DevBuf upload_norm(const TensorInfo* t, const std::string& name, bool add_one, size_t& total, cudaStream_t st) {
  HIVE_CHECK(t && t->dtype == "BF16", "glimmer: missing or non-BF16 norm " + name);
  const size_t n = (size_t)t->numel();
  DevBuf b(t->nbytes);
  if (!add_one) {
    CUDA_CHECK(cudaMemcpyAsync(b.p, t->data, t->nbytes, cudaMemcpyHostToDevice, st));
  } else {
    std::vector<bf16> tmp(n);
    const bf16* src = reinterpret_cast<const bf16*>(t->data);
    for (size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16_rn(__bfloat162float(src[i]) + 1.0f);
    CUDA_CHECK(cudaMemcpy(b.p, tmp.data(), t->nbytes, cudaMemcpyHostToDevice));
  }
  total += t->nbytes;
  return b;
}

const TensorInfo* ckpt_find(Checkpoint& ckpt, const std::string& name) {
  return ckpt.has(name) ? &ckpt.get(name) : nullptr;
}

OwnedNvfp4 load_nvfp4(Checkpoint& ckpt, const std::string& pfx, bool want_w4a4, size_t& total, cudaStream_t st) {
  const TensorInfo* tw = ckpt_find(ckpt, pfx + ".weight");
  const TensorInfo* ts = ckpt_find(ckpt, pfx + ".weight_scale");
  const TensorInfo* ts2 = ckpt_find(ckpt, pfx + ".weight_scale_2");
  HIVE_CHECK(tw && ts && ts2, "glimmer: missing NVFP4 tensors for " + pfx);
  OwnedNvfp4 m;
  m.N = (int)tw->shape[0];
  m.K = (int)tw->shape[1] * 2;
  m.packed.alloc(tw->nbytes);
  m.scales.alloc(ts->nbytes);
  CUDA_CHECK(cudaMemcpyAsync(m.packed.p, tw->data, tw->nbytes, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(m.scales.p, ts->data, ts->nbytes, cudaMemcpyHostToDevice, st));
  m.scale2 = read_scalar_f32(ts2, pfx + ".weight_scale_2");
  total += tw->nbytes + ts->nbytes;

  if (const TensorInfo* tis = ckpt_find(ckpt, pfx + ".input_scale")) {
    m.input_scale = read_scalar_f32(tis, pfx + ".input_scale");
  }
  if (want_w4a4 && m.input_scale > 0.f) {
    const size_t sb = hive::q27::lowp::swz_bytes(m.N, m.K);
    m.scales_swz.alloc(sb);
    hive::q27::lowp::swizzle_scales(m.scales.as<uint8_t>(), m.N, m.K, m.scales_swz.as<uint8_t>(), st);
    total += sb;
  }
  return m;
}

OwnedNvfp4 load_nvfp4_concat(Checkpoint& ckpt, const std::vector<std::string>& pfxs, size_t& total, cudaStream_t st) {
  HIVE_CHECK(!pfxs.empty() && pfxs.size() <= 4, "glimmer: concat expects 1..4 matrices");
  OwnedNvfp4 m;
  m.n_segs = (int)pfxs.size();
  size_t tot_w = 0, tot_s = 0;
  std::vector<const TensorInfo*> tws, tss;
  for (size_t i = 0; i < pfxs.size(); ++i) {
    const TensorInfo* tw = ckpt_find(ckpt, pfxs[i] + ".weight");
    const TensorInfo* ts = ckpt_find(ckpt, pfxs[i] + ".weight_scale");
    const TensorInfo* ts2 = ckpt_find(ckpt, pfxs[i] + ".weight_scale_2");
    HIVE_CHECK(tw && ts && ts2, "glimmer: missing NVFP4 tensors for " + pfxs[i]);
    const int n = (int)tw->shape[0];
    const int k = (int)tw->shape[1] * 2;
    if (i == 0) m.K = k;
    else HIVE_CHECK(k == m.K, "glimmer: concat K mismatch");
    m.N += n;
    m.seg_end[i] = m.N;
    m.seg_s2[i] = read_scalar_f32(ts2, pfxs[i] + ".weight_scale_2");
    tot_w += tw->nbytes;
    tot_s += ts->nbytes;
    tws.push_back(tw);
    tss.push_back(ts);
  }
  m.scale2 = m.seg_s2[0];
  m.packed.alloc(tot_w);
  m.scales.alloc(tot_s);
  size_t off_w = 0, off_s = 0;
  for (size_t i = 0; i < pfxs.size(); ++i) {
    CUDA_CHECK(cudaMemcpyAsync(m.packed.as<uint8_t>() + off_w, tws[i]->data, tws[i]->nbytes, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(m.scales.as<uint8_t>() + off_s, tss[i]->data, tss[i]->nbytes, cudaMemcpyHostToDevice, st));
    off_w += tws[i]->nbytes;
    off_s += tss[i]->nbytes;
  }
  total += tot_w + tot_s;
  return m;
}

OwnedNvfp4 load_nvfp4_gu_merged(Checkpoint& ckpt, const std::string& g_pfx, const std::string& u_pfx,
                                bool want_w4a4, size_t& total, cudaStream_t st, bool& merged_ok) {
  merged_ok = false;
  const TensorInfo* g_is = ckpt_find(ckpt, g_pfx + ".input_scale");
  const TensorInfo* u_is = ckpt_find(ckpt, u_pfx + ".input_scale");
  const TensorInfo* g_s2 = ckpt_find(ckpt, g_pfx + ".weight_scale_2");
  const TensorInfo* u_s2 = ckpt_find(ckpt, u_pfx + ".weight_scale_2");
  if (!g_s2 || !u_s2) return {};
  const float gs2 = read_scalar_f32(g_s2, g_pfx + ".weight_scale_2");
  const float us2 = read_scalar_f32(u_s2, u_pfx + ".weight_scale_2");
  const float gis = g_is ? read_scalar_f32(g_is, g_pfx + ".input_scale") : 0.f;
  const float uis = u_is ? read_scalar_f32(u_is, u_pfx + ".input_scale") : 0.f;
  if (gs2 != us2 || gis != uis) return {};

  OwnedNvfp4 m = load_nvfp4_concat(ckpt, {g_pfx, u_pfx}, total, st);
  m.n_segs = 1;
  m.scale2 = gs2;
  m.input_scale = gis;
  if (want_w4a4 && m.input_scale > 0.f) {
    const size_t sb = hive::q27::lowp::swz_bytes(m.N, m.K);
    m.scales_swz.alloc(sb);
    hive::q27::lowp::swizzle_scales(m.scales.as<uint8_t>(), m.N, m.K, m.scales_swz.as<uint8_t>(), st);
    total += sb;
  }
  merged_ok = true;
  return m;
}

// Slab-backed page pool for BF16 KV pages (allocates 16-page = 1,024-token slabs to eliminate per-page cudaMalloc stalls
// on cold 16K-100K prefill, falls back to 1-page alloc near VRAM ceiling, and cudaFrees idle slabs back to the shared pool).
struct PagePool {
  static constexpr int kSlabPages = 16;
  struct Slab {
    bf16* base = nullptr;
    int count = 0;
  };
  size_t page_bytes = 0;
  size_t vram_reserve = 0;
  std::vector<bf16*> free_list;
  std::vector<Slab> slabs;
  std::function<bool()>* reclaim = nullptr;

  ~PagePool() {
    for (const Slab& s : slabs) {
      if (s.base) cudaFree(s.base);
    }
  }
  bf16* alloc() {
    if (!free_list.empty()) {
      bf16* p = free_list.back();
      free_list.pop_back();
      return p;
    }
    int n_alloc = kSlabPages;
    if (vram_reserve > 0 && reclaim && *reclaim) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        while (free_b < vram_reserve + page_bytes * (size_t)n_alloc) {
          if (!(*reclaim)()) break;
          if (!free_list.empty()) {
            bf16* q = free_list.back();
            free_list.pop_back();
            return q;
          }
          if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) break;
        }
        if (free_b < vram_reserve + page_bytes * (size_t)n_alloc) {
          n_alloc = 1;
        }
      }
    }
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, page_bytes * (size_t)n_alloc);
    if (e != cudaSuccess) {
      cudaGetLastError();
      n_alloc = 1;
      e = cudaMalloc(&p, page_bytes);
    }
    while (e != cudaSuccess && reclaim && *reclaim && (*reclaim)()) {
      cudaGetLastError();
      if (!free_list.empty()) {
        bf16* q = free_list.back();
        free_list.pop_back();
        return q;
      }
      e = cudaMalloc(&p, page_bytes);
    }
    if (e != cudaSuccess) {
      throw std::runtime_error("glimmer: CUDA OOM allocating KV page (" + std::to_string(page_bytes >> 10) + " KiB)");
    }
    bf16* base = static_cast<bf16*>(p);
    auto ins = std::lower_bound(slabs.begin(), slabs.end(), base,
                                [](const Slab& s, const bf16* val) { return s.base < val; });
    slabs.insert(ins, {base, n_alloc});
    const size_t step = page_bytes / sizeof(bf16);
    for (int i = n_alloc - 1; i >= 1; --i) {
      free_list.push_back(base + (size_t)i * step);
    }
    return base;
  }
  const void* slab_of(const void* ptr) const {
    if (!ptr || slabs.empty() || page_bytes == 0) return nullptr;
    const bf16* p = static_cast<const bf16*>(ptr);
    const size_t step = page_bytes / sizeof(bf16);
    auto it = std::upper_bound(slabs.begin(), slabs.end(), p,
                               [](const bf16* val, const Slab& s) { return val < s.base; });
    if (it == slabs.begin()) return nullptr;
    --it;
    if (p >= it->base && p < it->base + (size_t)it->count * step) return it->base;
    return nullptr;
  }
  void release(bf16* p) {
    if (p) free_list.push_back(p);
  }
  size_t trim_free(size_t keep_bytes, cudaStream_t st, bool& synced) {
    const size_t keep_pages = (page_bytes > 0) ? (keep_bytes / page_bytes) : 0;
    if (free_list.size() <= keep_pages || slabs.empty()) return 0;
    const size_t step = page_bytes / sizeof(bf16);
    std::vector<int> free_cnt(slabs.size(), 0);
    for (bf16* fp : free_list) {
      for (size_t si = 0; si < slabs.size(); ++si) {
        bf16* b = slabs[si].base;
        if (fp >= b && fp < b + (size_t)slabs[si].count * step) {
          ++free_cnt[si];
          break;
        }
      }
    }
    size_t cur_free = free_list.size();
    std::vector<uint8_t> drop_slab(slabs.size(), 0);
    bool any_drop = false;
    for (size_t si = slabs.size(); si-- > 0;) {
      if (cur_free <= keep_pages) break;
      const size_t sc = (size_t)slabs[si].count;
      if (free_cnt[si] == slabs[si].count && cur_free >= sc) {
        if (keep_pages == 0 || cur_free - sc >= keep_pages) {
          drop_slab[si] = 1;
          cur_free -= sc;
          any_drop = true;
        }
      }
    }
    if (!any_drop) return 0;
    if (st && !synced) {
      CUDA_CHECK(cudaStreamSynchronize(st));
      synced = true;
    }
    size_t w = 0;
    for (size_t r = 0; r < free_list.size(); ++r) {
      bf16* fp = free_list[r];
      bool dropped = false;
      for (size_t si = 0; si < slabs.size(); ++si) {
        if (!drop_slab[si]) continue;
        bf16* b = slabs[si].base;
        if (fp >= b && fp < b + (size_t)slabs[si].count * step) {
          dropped = true;
          break;
        }
      }
      if (!dropped) free_list[w++] = fp;
    }
    free_list.resize(w);
    size_t freed = 0, sw = 0;
    for (size_t si = 0; si < slabs.size(); ++si) {
      if (drop_slab[si]) {
        if (cudaFree(slabs[si].base) == cudaSuccess) freed += page_bytes * (size_t)slabs[si].count;
        else (void)cudaGetLastError();
      } else {
        slabs[sw++] = slabs[si];
      }
    }
    slabs.resize(sw);
    return freed;
  }
};

}  // namespace

GlimmerSeq::~GlimmerSeq() {
  if (owner && !owner_alive.expired()) {
    owner->unregister_seq(*this);
    if (!pages_s.empty() || !pages_f.empty()) {
      owner->release_kv(*this);
    }
  }
}

GlimmerSeq::GlimmerSeq(GlimmerSeq&& o) noexcept
    : pos(o.pos),
      tokens(std::move(o.tokens)),
      swa_lo(o.swa_lo),
      pages_s(std::move(o.pages_s)),
      pages_f(std::move(o.pages_f)),
      tab_s(std::move(o.tab_s)),
      tab_f(std::move(o.tab_f)),
      max_ctx(o.max_ctx),
      tb_s(o.tb_s),
      tb_f(o.tb_f),
      df2(std::move(o.df2)),
      broken(o.broken),
      owner(o.owner),
      owner_alive(std::move(o.owner_alive)) {
  if (owner && !owner_alive.expired()) {
    owner->unregister_seq(o);
    owner->register_seq(*this);
  }
  o.pos = 0;
  o.swa_lo = 0;
  o.owner = nullptr;
}

GlimmerSeq& GlimmerSeq::operator=(GlimmerSeq&& o) noexcept {
  if (this != &o) {
    if (owner && !owner_alive.expired()) {
      owner->unregister_seq(*this);
      if (!pages_s.empty() || !pages_f.empty()) {
        owner->release_kv(*this);
      }
    }
    pos = o.pos;
    tokens = std::move(o.tokens);
    swa_lo = o.swa_lo;
    pages_s = std::move(o.pages_s);
    pages_f = std::move(o.pages_f);
    tab_s = std::move(o.tab_s);
    tab_f = std::move(o.tab_f);
    max_ctx = o.max_ctx;
    tb_s = o.tb_s;
    tb_f = o.tb_f;
    df2 = std::move(o.df2);
    broken = o.broken;
    owner = o.owner;
    owner_alive = std::move(o.owner_alive);
    if (owner && !owner_alive.expired()) {
      owner->unregister_seq(o);
      owner->register_seq(*this);
    }
    o.pos = 0;
    o.swa_lo = 0;
    o.owner = nullptr;
  }
  return *this;
}

void GlimmerSeq::save_plan(std::vector<Piece>& out, std::vector<std::vector<uint8_t>>& hold) const {
  out.clear();
  hold.clear();
  // Save full pages (0..n_f-1), then live sliding pages (swa_lo/kPage..n_s-1), then metadata header
  const int64_t n_f = (pos + k::kPage - 1) / k::kPage;
  for (int64_t p = 0; p < n_f; ++p) {
    const int64_t rows = std::min<int64_t>(k::kPage, pos - p * k::kPage);
    if (p < (int64_t)pages_f.size() && pages_f[p]) {
      out.push_back({nullptr, pages_f[p], (size_t)rows * tb_f, true});
    }
  }
  const int64_t win = owner ? owner->cfg().window : 2048;
  const int64_t save_swa_lo =
      std::max(swa_lo, (std::max<int64_t>(0, pos - win - 8 * k::kPage) / k::kPage) * k::kPage);
  const int64_t p_lo = save_swa_lo / k::kPage;
  const int64_t n_s = (pos + k::kPage - 1) / k::kPage;
  for (int64_t p = p_lo; p < n_s; ++p) {
    const int64_t rows = std::min<int64_t>(k::kPage, pos - p * k::kPage);
    if (p < (int64_t)pages_s.size() && pages_s[p]) {
      out.push_back({nullptr, pages_s[p], (size_t)rows * tb_s, false});
    }
  }
  // Small metadata piece: [pos, save_swa_lo, df2.length] (24 B for BF16 KV; 32 B with format tag 1 when HIVE_GLIMMER_KV_FP8=1)
  const bool fp8_kv = (owner != nullptr && owner->kv_fp8());
  const size_t meta_b = fp8_kv ? 32u : 24u;
  hold.emplace_back(meta_b);
  int64_t meta[4] = {pos, save_swa_lo, df2.length, 1};
  memcpy(hold.back().data(), meta, meta_b);
  out.push_back({hold.back().data(), nullptr, meta_b, false});
  // If DFlash-2 ring KV is active, save only populated ring rows [0..df2.length) when the ring has not wrapped yet.
  if (df2.capacity > 0 && df2.length > 0) {
    const size_t row_b = (size_t)df2.kv_dim * sizeof(bf16);
    const size_t used_b = (df2.length < df2.capacity)
                              ? std::min(df2.key[0].n, (size_t)df2.length * row_b)
                              : df2.key[0].n;
    for (int l = 0; l < GlimmerDFlash2State::kLayers; ++l) {
      out.push_back({nullptr, df2.key[l].p, std::min(used_b, df2.key[l].n), false});
      out.push_back({nullptr, df2.value[l].p, std::min(used_b, df2.value[l].n), false});
    }
  }
}

struct GlimmerEngine::Impl {
  std::string ckpt_dir;
  GlimmerConfig c;
  cudaStream_t st = nullptr;
  std::unique_ptr<Blas> blas;
  std::unique_ptr<hive::q27::lowp::Lt> lt;
  std::unique_ptr<Checkpoint> ckpt_keep;  // kept only if vision is lazy
  std::unique_ptr<GlimmerVision> vision;
  hive::VisionEmbedCache vis_cache;
  DevBuf vis_hash_d;
  uint64_t* h_vis_hash_pin = nullptr;
  std::unique_ptr<GlimmerDFlash2> df2;

  bool mlp_w4a16 = false;
  bool kv_fp8 = false;
  bool prefill_mxfp8 = true;
  bool prefill_mxfp8_cache = false;
  bool lmhead_mxfp8 = true;
  bool fast_w4a4 = true;
  bool vision_on = true;
  bool host_logits = true;
  bool graph_on = true;
  int w4a4_mode = 2;  // 0=glimmer_w4a4_mma16, 1=q27::nvfp4_gemm_rows, 2=cuBLASLt(M_pad=16, zero-memset fast path)
  int nostall_max_m = 16;  // nostall16 wins for M <= 16; cuBLASLt wins for M >= 17 (0.132 ms vs 0.187 ms at M=32)
  bool r14_sk = true;      // CTA Split-K on narrow-N shapes (qkvg/o_proj/mlp_down) + fused reg16 postnorm reduction
  int mpad_gu32 = 64;      // cuBLASLt merged gate+up padding for 17 <= M <= 48 (64 default; 32 testable)
  int max_batch = 8;
  int max_chunk = 1024;
  int split_cap_entries = 0;
  int swa_keep_pages = 64;        // minimum sliding pages kept behind window for live rewind (4,096 tokens)
  int swa_keep_max_pages = 0;     // optional extended sliding-window rewind horizon when VRAM free >= swa_keep_free_bytes
  size_t swa_keep_free_bytes = 6144ull << 20;  // free VRAM floor required before holding extended SWA pages
  std::vector<GlimmerSeq*> live_seqs;          // tracked live sequences for pressure-triggered SWA reclaim
  int mtp_k_cap = 15;
  size_t pool_keep_bytes = 256ull << 20;  // warm free-page cache cap before cudaFree trim
  size_t vram_reserve_bytes = 0;          // optional HIVE_CACHE_RESERVE_MB headroom kept free for sibling co-resident engines
  size_t w_bytes = 0;
  long n_graph_captures = 0;
  std::shared_ptr<bool> alive_tok = std::make_shared<bool>(true);

  struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };
  static constexpr uint64_t kYieldKeyBit = 1ULL << 62;
  static inline uint64_t pack_row_graph_key(int S, int tot_rows, int gmq, int sp_s, int sp_f,
                                            bool comp_l, bool last_o, bool df2_b, int ring_cap, bool in_y) {
    uint64_t k = (1ULL << 63) | (in_y ? kYieldKeyBit : 0ULL);
    k |= (uint64_t)(S & 0x7F) << 55;
    k |= (uint64_t)(tot_rows & 0x7F) << 48;
    k |= (uint64_t)(gmq & 0x3) << 46;
    k |= (uint64_t)(sp_s & 0xFF) << 38;
    k |= (uint64_t)(sp_f & 0xFF) << 30;
    k |= (uint64_t)(comp_l ? 1 : 0) << 29;
    k |= (uint64_t)(last_o ? 1 : 0) << 28;
    k |= (uint64_t)(df2_b ? 1 : 0) << 27;
    k |= (uint64_t)(ring_cap & 0x7FFFFFF);
    return k;
  }
  static inline uint64_t pack_tree_graph_key(int B, int sp_s, int sp_f, bool comp_l,
                                             bool do_df2, int ring_cap, bool in_y) {
    uint64_t k = (1ULL << 63) | (in_y ? kYieldKeyBit : 0ULL);
    k |= (uint64_t)(B & 0x7F) << 55;
    k |= (uint64_t)(sp_s & 0xFF) << 47;
    k |= (uint64_t)(sp_f & 0xFF) << 39;
    k |= (uint64_t)(comp_l ? 1 : 0) << 38;
    k |= (uint64_t)(do_df2 ? 1 : 0) << 37;
    k |= (uint64_t)(ring_cap & 0x7FFFFFF);
    return k;
  }
  struct FlatGraphCache {
    static constexpr size_t kCap = 512;
    static constexpr size_t kMask = kCap - 1;
    struct Slot {
      uint64_t key = 0;
      GraphEntry val{};
    };
    std::array<Slot, kCap> slots{};
    size_t count = 0;
    uint64_t mru_key = 0;
    cudaGraphExec_t mru_exec = nullptr;

    static inline size_t hash_key(uint64_t k) {
      k ^= k >> 33;
      k *= 0xff51afd7ed558ccdULL;
      k ^= k >> 33;
      return (size_t)k & kMask;
    }
    cudaGraphExec_t find(uint64_t key) {
      if (key == mru_key && mru_exec) return mru_exec;
      size_t idx = hash_key(key);
      for (size_t probe = 0; probe < kCap; ++probe) {
        const uint64_t sk = slots[idx].key;
        if (sk == key) {
          mru_key = key;
          mru_exec = slots[idx].val.exec;
          return mru_exec;
        }
        if (sk == 0) return nullptr;
        idx = (idx + 1) & kMask;
      }
      return nullptr;
    }
    void insert(uint64_t key, GraphEntry ge) {
      size_t idx = hash_key(key);
      for (size_t probe = 0; probe < kCap; ++probe) {
        if (slots[idx].key == 0 || slots[idx].key == key) {
          if (slots[idx].key == 0) ++count;
          slots[idx] = {key, ge};
          mru_key = key;
          mru_exec = ge.exec;
          return;
        }
        idx = (idx + 1) & kMask;
      }
    }
    void destroy_matching(uint64_t mask, uint64_t val_bits) {
      std::vector<Slot> keep;
      keep.reserve(count);
      for (auto& s : slots) {
        if (s.key == 0) continue;
        if ((s.key & mask) == val_bits) {
          if (s.val.exec) cudaGraphExecDestroy(s.val.exec);
          if (s.val.graph) cudaGraphDestroy(s.val.graph);
        } else {
          keep.push_back(s);
        }
        s = {};
      }
      count = 0;
      mru_key = 0;
      mru_exec = nullptr;
      for (const auto& s : keep) insert(s.key, s.val);
    }
    void clear() {
      for (auto& s : slots) {
        if (s.key != 0) {
          if (s.val.exec) cudaGraphExecDestroy(s.val.exec);
          if (s.val.graph) cudaGraphDestroy(s.val.graph);
          s = {};
        }
      }
      count = 0;
      mru_key = 0;
      mru_exec = nullptr;
    }
  };
  FlatGraphCache row_graphs;
  FlatGraphCache tree_graphs;

  k::KvLayout lay_s, lay_f;
  PagePool pool_s, pool_f;
  std::function<bool()> kv_reclaim_cb;

  // Weights
  OwnedNvfp4 embed, lm_head;
  DevBuf final_norm;
  std::vector<LayerW> L;
  DevBuf inv_freq_d;

  // Reusable work buffers (zero per-step cudaMalloc)
  DevBuf w_deq;  // max(qkvg_dim*H, o_dim*q_dim, inter*H when mlp_w4a16)
  DevBuf x_f16;  // FP16 activation staging for M<=16 W4A16 TensorCore GEMV
  DevBuf ids_d, seq_of_d, pos_d, kv_pos_d, seqs_s_d, seqs_f_d;
  DevBuf anc_mask_d, depth_d, acc_nodes_d;
  DevBuf h_buf, hn_buf, qkvg_buf, q_buf, attn_out_buf, y_buf;
  DevBuf mlp_gu_buf, mlp_act_buf;
  DevBuf act_q_rm, act_s_rm, act_q_swz, act_s_swz, act_s_swz_small;
  DevBuf attn_split_buf;
  DevBuf df2_cap_buf;  // [max_work_rows, 5 * H] bf16
  DevBuf df2_cap_acc;  // [64, 5 * H] bf16 compact buffer for accepted tree nodes
  DevBuf logits_d;     // [max_logits_rows, vocab] f32
  float* logits_h = nullptr;
  int max_logits_rows = 128;

  // Pinned host staging for run_rows / run_tree metadata (zero pageable cudaMemcpyAsync stalls)
  struct alignas(64) RowMetaPack {
    int32_t ids[64];
    int32_t seq_of[64];
    int32_t pos[64];
    k::AttnSeq seqs_s[64];
    k::AttnSeq seqs_f[64];
  };
  DevBuf row_meta_d;
  RowMetaPack* h_row_meta_pin = nullptr;

  // Alternate device buffer bank swapped in during prefill layer-yield (zero D2D copy, full CUDA Graph replay).
  struct YieldBufs {
    int cap = 0;
    DevBuf h_buf, hn_buf, df2_cap_buf, x_f16;
    DevBuf ids_d, seq_of_d, pos_d, seqs_s_d, seqs_f_d, row_meta_d;
  };
  YieldBufs yield_b;
  bool in_yield = false;
  uint64_t yield_epoch = 0;

  struct alignas(64) TreeMetaPack {
    int32_t ids[64];
    int32_t seq_of[64];
    int32_t pos[64];
    int32_t kv_pos[64];
    uint64_t anc_mask[64];
    int16_t depth[64];
    int16_t pad_depth[64];
    k::AttnSeq seqs_s;
    k::AttnSeq seqs_f;
  };
  DevBuf tree_meta_d;
  TreeMetaPack* h_tree_meta_pin = nullptr;
  int32_t* h_ids_pin = nullptr;
  int32_t* h_seq_of_pin = nullptr;
  int32_t* h_pos_pin = nullptr;
  int32_t* h_kv_pos_pin = nullptr;
  uint64_t* h_anc_mask_pin = nullptr;
  int16_t* h_depth_pin = nullptr;
  int16_t* h_acc_nodes_pin = nullptr;
  k::AttnSeq* h_seqs_s_pin = nullptr;
  k::AttnSeq* h_seqs_f_pin = nullptr;
  int64_t last_tree_pos0 = 0;

  // Last verify state for rollback_batch
  std::vector<GlimmerSeq*> last_v_seqs;
  std::vector<int64_t> last_v_pos0;

  ~Impl() {
    alive_tok.reset();
    row_graphs.clear();
    tree_graphs.clear();
    if (h_vis_hash_pin) cudaFreeHost(h_vis_hash_pin);
    if (h_row_meta_pin) cudaFreeHost(h_row_meta_pin);
    if (h_tree_meta_pin) cudaFreeHost(h_tree_meta_pin);
    if (h_seqs_f_pin) cudaFreeHost(h_seqs_f_pin);
    if (h_seqs_s_pin) cudaFreeHost(h_seqs_s_pin);
    if (h_acc_nodes_pin) cudaFreeHost(h_acc_nodes_pin);
    if (h_depth_pin) cudaFreeHost(h_depth_pin);
    if (h_anc_mask_pin) cudaFreeHost(h_anc_mask_pin);
    if (h_kv_pos_pin) cudaFreeHost(h_kv_pos_pin);
    if (h_pos_pin) cudaFreeHost(h_pos_pin);
    if (h_seq_of_pin) cudaFreeHost(h_seq_of_pin);
    if (h_ids_pin) cudaFreeHost(h_ids_pin);
    if (logits_h) cudaFreeHost(logits_h);
    df2.reset();
    vision.reset();
    lt.reset();
    blas.reset();
    if (st) cudaStreamDestroy(st);
  }

  void ensure_pages(GlimmerSeq& s, int64_t new_pos) {
    const int64_t need = (new_pos + k::kPage - 1) / k::kPage;
    HIVE_CHECK(new_pos <= s.max_ctx, "glimmer: sequence exceeds max_ctx");
    bool dirty_s = false, dirty_f = false;
    while ((int64_t)s.pages_f.size() < need) {
      s.pages_f.push_back(pool_f.alloc());
      dirty_f = true;
    }
    const int64_t lo_pg = s.swa_lo / k::kPage;
    while ((int64_t)s.pages_s.size() < need) {
      const int64_t p = (int64_t)s.pages_s.size();
      s.pages_s.push_back((p >= lo_pg) ? pool_s.alloc() : nullptr);
      dirty_s = true;
    }
    // Reallocate any previously released sliding pages if needed (after reset/rewind)
    for (int64_t p = lo_pg; p < need; ++p) {
      if (!s.pages_s[p]) {
        s.pages_s[p] = pool_s.alloc();
        dirty_s = true;
      }
    }
    if (dirty_f) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_f.p, s.pages_f.data(), s.pages_f.size() * sizeof(bf16*), cudaMemcpyHostToDevice, st));
    }
    if (dirty_s) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_s.p, s.pages_s.data(), s.pages_s.size() * sizeof(bf16*), cudaMemcpyHostToDevice, st));
    }
  }

  void trim_pools() {
    size_t keep_total = pool_keep_bytes;
    if (vram_reserve_bytes > 0) {
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < vram_reserve_bytes) {
        keep_total = 0;
      }
    }
    const size_t keep_s = keep_total / 4;
    const size_t keep_f = keep_total - keep_s;
    bool synced = false;
    pool_s.trim_free(keep_s, st, synced);
    pool_f.trim_free(keep_f, st, synced);
  }

  int effective_swa_keep_pages(bool force_min) const {
    if (force_min || swa_keep_max_pages <= swa_keep_pages) return swa_keep_pages;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return swa_keep_pages;
    return (free_b >= vram_reserve_bytes + swa_keep_free_bytes) ? swa_keep_max_pages : swa_keep_pages;
  }

  bool trim_old_swa(GlimmerSeq& s, bool force_min = false) {
    const int keep_pg = effective_swa_keep_pages(force_min);
    const int64_t keep_from = std::max<int64_t>(0, s.pos - c.window - (int64_t)keep_pg * k::kPage);
    const int64_t new_lo = (keep_from / k::kPage) * k::kPage;
    if (new_lo <= s.swa_lo) return false;
    const int64_t p0 = s.swa_lo / k::kPage;
    const int64_t p1 = std::min<int64_t>(new_lo / k::kPage, (int64_t)s.pages_s.size());
    bool changed = false;
    for (int64_t p = p0; p < p1; ++p) {
      if (s.pages_s[p]) {
        pool_s.release(s.pages_s[p]);
        s.pages_s[p] = nullptr;
        changed = true;
      }
    }
    s.swa_lo = new_lo;
    if (changed && !s.pages_s.empty() && s.tab_s.p) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_s.p, s.pages_s.data(), s.pages_s.size() * sizeof(bf16*), cudaMemcpyHostToDevice, st));
    }
    return changed;
  }

  bool mxfp8_ws_ptrs(const OwnedNvfp4& W, int M, int& M_pad, uint8_t*& wq, uint8_t*& ws, uint8_t*& xq, uint8_t*& xs) const {
    if (!prefill_mxfp8 || M <= 64 || (W.K % 128) != 0 || (W.N % 16) != 0) return false;
    M_pad = ((M + 15) / 16) * 16;
    auto a256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    const size_t xq_b = a256((size_t)M_pad * W.K);
    const size_t xs_b = a256(k::mxfp8_swz_bytes(M_pad, W.K));
    uint8_t* base = const_cast<uint8_t*>(w_deq.as<uint8_t>());
    if (W.mxfp8_q.p != nullptr && W.mxfp8_s.p != nullptr) {
      if (xq_b + xs_b > w_deq.n) return false;
      wq = const_cast<uint8_t*>(W.mxfp8_q.as<uint8_t>());
      ws = const_cast<uint8_t*>(W.mxfp8_s.as<uint8_t>());
      xq = base;
      xs = xq + xq_b;
      return true;
    }
    const size_t wq_b = a256((size_t)W.N * W.K);
    const size_t ws_b = a256(k::mxfp8_swz_bytes(W.N, W.K));
    if (wq_b + ws_b + xq_b + xs_b > w_deq.n) return false;
    wq = base;
    ws = wq + wq_b;
    xq = ws + ws_b;
    xs = xq + xq_b;
    return true;
  }

  void w4a16_linear(const OwnedNvfp4& W, const bf16* x, int M, bf16* y, bool allow_pad = true,
                    bool x_prequant = false, bool x_f16_ready = false,
                    float* sk_partial_f32 = nullptr, int sk_splits = 1, bool reduce_sk_to_yb = true) {
    // Direct SM120 NVFP4 W4A16 GEMV/GEMM reads 0.56 B/param with SMEM activation staging (wins through M <= 64,
    // covering decode, tree verify B <= 64, and c2/c4/c8 batched speculative verification without BF16 dequant).
    if (M <= 64) {
      k::nvfp4_w4a16_gemv(W.view(), x, W.K, M, y, nullptr, W.N, st, 1.f, 0.f, x_f16.p, x_f16_ready,
                          sk_partial_f32, sk_splits, reduce_sk_to_yb);
      return;
    }
    int M_pad = ((M + 15) / 16) * 16;
    uint8_t *wq = nullptr, *ws = nullptr, *xq = nullptr, *xs = nullptr;
    if ((allow_pad || M == M_pad) && mxfp8_ws_ptrs(W, M, M_pad, wq, ws, xq, xs)) {
      if (W.mxfp8_q.p == nullptr) {
        k::nvfp4_to_mxfp8_swz(W.view(), wq, ws, st);
      }
      if (!x_prequant) {
        k::act_quant_mxfp8_swz(x, M, M_pad, W.K, xq, xs, st);
      }
      if (blas->gemm_mxfp8(xq, xs, wq, ws, y, nullptr, M_pad, W.N, W.K)) return;
    }
    if (x_prequant) {
      // Materialize BF16 fallback only if gemm_mxfp8 declined (never triggered on SM120 aligned shapes)
      HIVE_CHECK(x != nullptr, "glimmer: w4a16_linear prequant fallback missing bf16 source");
    }
    k::nvfp4_w4a16_dequant(W.view(), w_deq.as<bf16>(), st);
    blas->gemm_bf16(x, w_deq.as<bf16>(), y, M, W.N, W.K);
  }

  bool can_w4a4_mlp(const LayerW& ly) const {
    const float in_scale_g = ly.mlp_gu_merged ? ly.mlp_gu.input_scale : ly.mlp_gate.input_scale;
    return !mlp_w4a16 && in_scale_g > 0.f && ly.mlp_down.input_scale > 0.f;
  }

  void fused_postattn_norm_for_mlp(const LayerW& ly, int M, const float* y_partial_f32 = nullptr, int sk_splits = 1) {
    if (!can_w4a4_mlp(ly)) {
      k::add_postnorm(h_buf.as<bf16>(), y_buf.as<bf16>(), c.hidden, ly.post_attn_ln.as<bf16>(),
                      M, c.hidden, c.post_eps, st,
                      ly.pre_ff_ln.as<bf16>(), c.eps, hn_buf.as<bf16>(), c.hidden,
                      nullptr, 0, y_partial_f32, sk_splits);
      return;
    }
    const float in_scale_g = ly.mlp_gu_merged ? ly.mlp_gu.input_scale : ly.mlp_gate.input_scale;
    const float ga_in = 1.0f / in_scale_g;
    const bool use_nostall = (w4a4_mode == 2) && fast_w4a4 && (M <= nostall_max_m) && ((c.hidden % 128) == 0) && ((c.inter % 128) == 0);
    const bool use_lt = !use_nostall && ((M > 16) || (w4a4_mode == 2));
    if (!use_lt) {
      k::add_postnorm_quant_nvfp4(h_buf.as<bf16>(), y_buf.as<bf16>(), c.hidden, ly.post_attn_ln.as<bf16>(),
                                  M, M, c.hidden, c.post_eps, ly.pre_ff_ln.as<bf16>(), c.eps,
                                  ga_in, act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), false, st,
                                  y_partial_f32, sk_splits);
    } else {
      const int M_pad = ((M + 15) / 16) * 16;
      const int M_pad_gu = (fast_w4a4 && ly.mlp_gu_merged && M <= 48) ? std::max(M_pad, mpad_gu32) : M_pad;
      const bool small_swz = (std::max(M_pad, M_pad_gu) <= 128);
      const bool need_memset = !small_swz && ((M != M_pad) || ((M_pad & 127) != 0));
      uint8_t* s_swz = small_swz ? act_s_swz_small.as<uint8_t>() : act_s_swz.as<uint8_t>();
      if (need_memset) {
        CUDA_CHECK(cudaMemsetAsync(s_swz, 0, hive::q27::lowp::swz_bytes(M_pad, c.hidden), st));
      }
      k::add_postnorm_quant_nvfp4(h_buf.as<bf16>(), y_buf.as<bf16>(), c.hidden, ly.post_attn_ln.as<bf16>(),
                                  M, M_pad_gu, c.hidden, c.post_eps, ly.pre_ff_ln.as<bf16>(), c.eps,
                                  ga_in, act_q_swz.as<uint8_t>(), s_swz, true, st,
                                  y_partial_f32, sk_splits);
    }
  }

  // Returns sk_splits (>1) if mlp_down wrote [sk_splits, M, c.hidden] fp32 partials into down_sk_partial_f32
  // (caller fuses reduction directly inside add_postnorm); returns 1 if output was written directly to `out`.
  int w4a4_mlp_layer(const LayerW& ly, const bf16* x, int M, bf16* out, bool x_prequant = false,
                     float* down_sk_partial_f32 = nullptr, size_t down_sk_cap_bytes = 0) {
    bf16* g_buf = mlp_gu_buf.as<bf16>();
    bf16* u_buf = g_buf + (size_t)M * c.inter;

    const float in_scale_g = ly.mlp_gu_merged ? ly.mlp_gu.input_scale : ly.mlp_gate.input_scale;
    if (!can_w4a4_mlp(ly)) {
      if (ly.mlp_gu_merged) {
        w4a16_linear(ly.mlp_gu, x, M, g_buf);
        k::silu_mul_gu(g_buf, M, c.inter, mlp_act_buf.as<bf16>(), st);
      } else {
        w4a16_linear(ly.mlp_gate, x, M, g_buf, false);
        w4a16_linear(ly.mlp_up, x, M, u_buf);
        k::silu_mul(g_buf, c.inter, u_buf, c.inter, M, c.inter, mlp_act_buf.as<bf16>(), c.inter, st);
      }
      w4a16_linear(ly.mlp_down, mlp_act_buf.as<bf16>(), M, out);
      return 1;
    }

    const float ga_in = 1.0f / in_scale_g;
    const float alpha_g = ly.mlp_gu_merged ? (ly.mlp_gu.input_scale * ly.mlp_gu.scale2)
                                           : (ly.mlp_gate.input_scale * ly.mlp_gate.scale2);
    const float alpha_u = ly.mlp_gu_merged ? alpha_g : (ly.mlp_up.input_scale * ly.mlp_up.scale2);
    const float ga_dn = 1.0f / ly.mlp_down.input_scale;
    const float alpha_d = ly.mlp_down.input_scale * ly.mlp_down.scale2;

    const bool use_nostall = (w4a4_mode == 2) && fast_w4a4 && (M <= nostall_max_m) && ((c.hidden % 128) == 0) && ((c.inter % 128) == 0);
    const bool use_lt = !use_nostall && ((M > 16) || (w4a4_mode == 2));
    if (!use_lt) {
      if (!x_prequant) {
        hive::q27::lowp::quant_nvfp4_rm(x, c.hidden, M, c.hidden, ga_in, act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), st);
      }
      auto run_gemm = [&](const OwnedNvfp4& W, float alpha, bf16* dst) {
        if (use_nostall) {
          k::nvfp4_w4a4_nostall(act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), M,
                                W.packed.as<uint8_t>(), W.scales.as<uint8_t>(), W.N, W.K, alpha, dst, W.N, st);
        } else if (w4a4_mode == 0) {
          k::nvfp4_w4a4_mma16(act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), M,
                              W.packed.as<uint8_t>(), W.scales.as<uint8_t>(), W.N, W.K, alpha, dst, nullptr, W.N, st);
        } else {
          hive::q27::lowp::nvfp4_gemm_rows(act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), M,
                                           W.packed.as<uint8_t>(), W.scales.as<uint8_t>(), W.N, W.K, alpha, dst, nullptr, W.N, st);
        }
      };
      if (ly.mlp_gu_merged) {
        run_gemm(ly.mlp_gu, alpha_g, g_buf);
        k::silu_mul_gu_quant_nvfp4_rm(g_buf, M, c.inter, ga_dn, act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), st);
      } else {
        run_gemm(ly.mlp_gate, alpha_g, g_buf);
        run_gemm(ly.mlp_up, alpha_u, u_buf);
        k::silu_mul_quant_nvfp4_rm(g_buf, u_buf, M, c.inter, ga_dn, act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), st);
      }
      // CTA Split-K (SK=4) on narrow-N wide-K mlp_down (N=6656, K=19968) for M <= 16: saturates 188 SMs (+25% BW).
      if (use_nostall && r14_sk && down_sk_partial_f32 != nullptr && M <= 16 &&
          ly.mlp_down.N <= 8192 && ly.mlp_down.K >= 8192 &&
          (c.hidden & 15) == 0 && (c.hidden >> 4) <= 448 &&
          (size_t)4 * M * ly.mlp_down.N * sizeof(float) <= down_sk_cap_bytes) {
        k::nvfp4_w4a4_nostall16_sk(act_q_rm.as<uint8_t>(), act_s_rm.as<uint8_t>(), M,
                                   ly.mlp_down.packed.as<uint8_t>(), ly.mlp_down.scales.as<uint8_t>(),
                                   ly.mlp_down.N, ly.mlp_down.K, alpha_d, down_sk_partial_f32, 4, nullptr, ly.mlp_down.N, st);
        return 4;
      }
      run_gemm(ly.mlp_down, alpha_d, out);
      return 1;
    } else {
      const int M_pad = ((M + 15) / 16) * 16;
      const int M_pad_gu = (fast_w4a4 && ly.mlp_gu_merged && M <= 48) ? std::max(M_pad, mpad_gu32) : M_pad;
      const bool small_swz = (std::max(M_pad, M_pad_gu) <= 128);
      const bool need_memset = !small_swz && ((M != M_pad) || ((M_pad & 127) != 0));
      uint8_t* s_swz = small_swz ? act_s_swz_small.as<uint8_t>() : act_s_swz.as<uint8_t>();
      if (!x_prequant) {
        if (need_memset) {
          CUDA_CHECK(cudaMemsetAsync(s_swz, 0, hive::q27::lowp::swz_bytes(M_pad, c.hidden), st));
        }
        k::quant_nvfp4_swz_fast(x, c.hidden, M, M_pad_gu, c.hidden, ga_in, act_q_swz.as<uint8_t>(), s_swz, st);
      }
      if (ly.mlp_gu_merged) {
        const bool ok_gu = lt->nvfp4_bf16(act_q_swz.as<uint8_t>(), s_swz,
                                          ly.mlp_gu.packed.as<uint8_t>(), ly.mlp_gu.scales_swz.as<uint8_t>(),
                                          M_pad_gu, 2 * c.inter, c.hidden, alpha_g, g_buf, 2 * c.inter);
        HIVE_CHECK(ok_gu, "glimmer: cuBLASLt NVFP4 merged gate+up GEMM failed");
        if (need_memset) {
          CUDA_CHECK(cudaMemsetAsync(s_swz, 0, hive::q27::lowp::swz_bytes(M_pad, c.inter), st));
        }
        k::silu_mul_gu_quant_nvfp4_swz(g_buf, M, c.inter, ga_dn, act_q_swz.as<uint8_t>(), s_swz, st, M_pad);
      } else {
        const bool ok_g = lt->nvfp4_bf16(act_q_swz.as<uint8_t>(), s_swz,
                                         ly.mlp_gate.packed.as<uint8_t>(), ly.mlp_gate.scales_swz.as<uint8_t>(),
                                         M_pad, c.inter, c.hidden, alpha_g, g_buf, c.inter);
        const bool ok_u = lt->nvfp4_bf16(act_q_swz.as<uint8_t>(), s_swz,
                                         ly.mlp_up.packed.as<uint8_t>(), ly.mlp_up.scales_swz.as<uint8_t>(),
                                         M_pad, c.inter, c.hidden, alpha_u, u_buf, c.inter);
        HIVE_CHECK(ok_g && ok_u, "glimmer: cuBLASLt NVFP4 gate/up GEMM failed");
        if (need_memset) {
          CUDA_CHECK(cudaMemsetAsync(s_swz, 0, hive::q27::lowp::swz_bytes(M_pad, c.inter), st));
        }
        k::silu_mul_quant_nvfp4_swz(g_buf, u_buf, M, c.inter, ga_dn, act_q_swz.as<uint8_t>(), s_swz, st);
      }
      const bool ok_d = lt->nvfp4_bf16(act_q_swz.as<uint8_t>(), s_swz,
                                       ly.mlp_down.packed.as<uint8_t>(), ly.mlp_down.scales_swz.as<uint8_t>(),
                                       M_pad, c.hidden, c.inter, alpha_d, out, c.hidden);
      HIVE_CHECK(ok_d, "glimmer: cuBLASLt NVFP4 down GEMM failed");
      return 1;
    }
  }

  void run_lm_head(const bf16* h_in, int n_out, bool f16_ready) {
    HIVE_CHECK(n_out > 0 && n_out <= max_logits_rows, "glimmer: logits rows exceed buffer");
    if (n_out > 64 && prefill_mxfp8 && lmhead_mxfp8 &&
        lm_head.mxfp8_q.p != nullptr && lm_head.mxfp8_s.p != nullptr &&
        (c.hidden % 128) == 0 && (c.vocab % 16) == 0) {
      const int m_pad = ((n_out + 15) / 16) * 16;
      auto a256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
      const size_t xq_b = a256((size_t)m_pad * c.hidden);
      const size_t xs_b = a256(k::mxfp8_swz_bytes(m_pad, c.hidden));
      if (m_pad <= max_logits_rows && xq_b + xs_b <= w_deq.n) {
        uint8_t* xq = w_deq.as<uint8_t>();
        uint8_t* xs = xq + xq_b;
        k::act_quant_mxfp8_swz(h_in, n_out, m_pad, c.hidden, xq, xs, st);
        if (blas->gemm_mxfp8(xq, xs, lm_head.mxfp8_q.as<uint8_t>(), lm_head.mxfp8_s.as<uint8_t>(),
                             nullptr, logits_d.as<float>(), m_pad, c.vocab, c.hidden)) {
          if (c.output_multiplier != 1.f || c.softcap > 0.f) {
            k::scale_softcap_f32(logits_d.as<float>(), (size_t)n_out * c.vocab, c.output_multiplier, c.softcap, st);
          }
          return;
        }
      }
    }
    k::nvfp4_w4a16_gemv(lm_head.view(), h_in, c.hidden, n_out, nullptr, logits_d.as<float>(), c.vocab, st,
                        c.output_multiplier, c.softcap, x_f16.p, f16_ready);
  }

  void run_body_gpu(int S, int tot_rows, int max_q, int max_k, int n_splits_swa, int n_splits_full,
                    const std::vector<GlimmerImage>* images, bool compute_logits, bool last_only,
                    bool do_df2_cap, bool do_df2_batch_append, int df2_ring_cap,
                    const std::function<void(int)>* layer_cb, bool keep_final_norm = false,
                    bool use_packed_meta = false) {
    const RowMetaPack* rm_d = use_packed_meta ? row_meta_d.as<RowMetaPack>() : nullptr;
    const int32_t* ids_p = rm_d ? rm_d->ids : ids_d.as<int32_t>();
    const int32_t* seq_of_p = rm_d ? rm_d->seq_of : seq_of_d.as<int32_t>();
    const int32_t* pos_p = rm_d ? rm_d->pos : pos_d.as<int32_t>();
    const k::AttnSeq* seqs_s_p = rm_d ? rm_d->seqs_s : seqs_s_d.as<k::AttnSeq>();
    const k::AttnSeq* seqs_f_p = rm_d ? rm_d->seqs_f : seqs_f_d.as<k::AttnSeq>();

    // 1. Token embeddings + optional weightless embed_norm
    k::embed_nvfp4(embed.view(), ids_p, tot_rows, c.normalize_tok_embeddings, c.eps,
                   h_buf.as<bf16>(), c.hidden, st);

    // 2. Vision injection (replaces placeholder rows with perception_emb_norm'ed ViT features;
    //    content-addressed host-RAM VisionEmbedCache eliminates 100% of 50-layer ViT-G/14 re-encodes across sessions).
    if (images && !images->empty()) {
      HIVE_CHECK(vision_on && c.has_vision, "glimmer: image input supplied with vision disabled");
      for (const auto& im : *images) {
        const int soft = (im.gh / 2) * (im.gw / 2);
        HIVE_CHECK(im.row >= 0 && im.row + soft <= tot_rows, "glimmer: image token span out of chunk");
        bf16* dst = h_buf.as<bf16>() + (size_t)im.row * c.hidden;
        const size_t patch_bytes = (size_t)im.gh * im.gw * c.v_patch_dim() * sizeof(bf16);
        const size_t emb_bytes = (size_t)soft * c.hidden * sizeof(bf16);
        hive::VisionCacheKey vkey{};
        if (vis_cache.enabled() && patch_bytes > 0) {
          k::hash128_dev(im.patches, patch_bytes, vis_hash_d.as<uint64_t>(), st);
          CUDA_CHECK(cudaMemcpyAsync(h_vis_hash_pin, vis_hash_d.p, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          vkey = {h_vis_hash_pin[0], h_vis_hash_pin[1], im.gh, im.gw, emb_bytes};
          std::vector<uint8_t> hit_buf;
          if (vis_cache.lookup(vkey, hit_buf)) {
            CUDA_CHECK(cudaMemcpyAsync(dst, hit_buf.data(), emb_bytes, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            continue;
          }
        }
        if (!vision) {
          HIVE_CHECK(ckpt_keep != nullptr, "glimmer: checkpoint released before vision init");
          vision = std::make_unique<GlimmerVision>(c, *ckpt_keep, *blas, st, &kv_reclaim_cb);
        }
        vision->encode(im.patches, im.gh, im.gw, dst);
        if (vis_cache.enabled() && patch_bytes > 0) {
          std::vector<uint8_t> save_buf(emb_bytes);
          CUDA_CHECK(cudaMemcpyAsync(save_buf.data(), dst, emb_bytes, cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          vis_cache.insert(vkey, std::move(save_buf));
        }
      }
    }

    // 3. Initial layer 0 input_layernorm (writes padded FP16 directly when 3 <= tot_rows <= 64, skipping bf16_to_f16_pad_k)
    const bool can_f16_qkvg = (tot_rows >= 3 && tot_rows <= 64 && (c.hidden % 256) == 0);
    const bool can_f16_o = (tot_rows >= 3 && tot_rows <= 64 && (c.q_dim() % 256) == 0 && c.use_attn_output_gate);
    const int f16_mpad = k::w4a16_f16_mpad(tot_rows);
    k::rmsnorm(h_buf.as<bf16>(), c.hidden, L[0].in_ln.as<bf16>(), tot_rows, c.hidden, c.eps,
               can_f16_qkvg ? nullptr : hn_buf.as<bf16>(), c.hidden, st,
               can_f16_qkvg ? x_f16.p : nullptr, can_f16_qkvg ? f16_mpad : 0);

    const float attn_scale = c.attn_scale();
    bool next_qkvg_prequant = false;
    bool next_qkvg_f16 = can_f16_qkvg;
    bool final_f16_ready = false;
    const int tap_ld = 5 * c.hidden;
    const int tap_skip = (do_df2_cap && !do_df2_batch_append && df2 && !hive::tree::hidraft_enabled())
                             ? std::max(0, tot_rows - df2->cfg().window)
                             : 0;
    for (int l = 0; l < c.n_layers; ++l) {
      const LayerW& ly = L[l];
      const bool is_swa = c.sliding[l];
      const bool use_rope = c.use_rope[l];
      const int tl = c.type_index[l];

      const int qkvg_dim = ly.qkvg.N;
      // At qkvg_dim >= 8192 (e.g. Glimmer 8704 -> 544 CTAs = 2.9 SM120 waves), 1-kernel SK=1 (21.6 us) beats
      // 2-kernel SK=2 (23.7 us), saving 52 kernel launches and ~109 us per decode/verify step.
      const bool qkvg_sk = r14_sk && (tot_rows >= 3 && tot_rows <= 16) && (qkvg_dim < 8192) &&
                           ((c.hidden % 256) == 0) && ((qkvg_dim & 3) == 0) &&
                           ((size_t)2 * tot_rows * qkvg_dim * sizeof(float) <= mlp_gu_buf.n);
      w4a16_linear(ly.qkvg, hn_buf.as<bf16>(), tot_rows, qkvg_buf.as<bf16>(), true, next_qkvg_prequant, next_qkvg_f16,
                   qkvg_sk ? mlp_gu_buf.as<float>() : nullptr, qkvg_sk ? 2 : 1, true);
      next_qkvg_prequant = false;
      next_qkvg_f16 = false;

      const k::AttnSeq* sq_d = is_swa ? seqs_s_p : seqs_f_p;
      const k::KvLayout& kv_lay = is_swa ? lay_s : lay_f;
      const bf16* q_in = qkvg_buf.as<bf16>();
      const bf16* k_in = q_in + c.q_dim();
      const bf16* v_in = k_in + c.kv_dim();
      k::qk_norm_rope_kv_write(q_in, qkvg_dim, q_buf.as<bf16>(),
                               k_in, qkvg_dim, v_in, qkvg_dim,
                               tot_rows, c.heads, c.kv_heads, c.head_dim, c.eps,
                               use_rope, inv_freq_d.as<float>(),
                               seq_of_p, pos_p, sq_d, kv_lay, tl, st);

      const bf16* g_in = c.use_attn_output_gate ? (v_in + c.kv_dim()) : nullptr;
      bool gate_fused = false;
      k::attn_paged_bf16(q_buf.as<bf16>(), attn_out_buf.as<bf16>(), tot_rows, c.heads, kv_lay, tl,
                         sq_d, S, max_q, max_k, attn_scale, is_swa ? c.window : 0,
                         attn_split_buf.as<float>(), st, is_swa ? n_splits_swa : n_splits_full,
                         split_cap_entries, g_in, qkvg_dim,
                         can_f16_o ? x_f16.p : nullptr, can_f16_o ? f16_mpad : 0, &gate_fused);

      if (c.use_attn_output_gate && !gate_fused) {
        k::mul_sigmoid_gate_strided(attn_out_buf.as<bf16>(), g_in, tot_rows, c.q_dim(), qkvg_dim, st,
                                    can_f16_o ? x_f16.p : nullptr, can_f16_o ? f16_mpad : 0, !can_f16_o);
      }

      const int o_sk = (r14_sk && (tot_rows >= 3 && tot_rows <= 32) && ((c.q_dim() % 256) == 0) &&
                        ((c.hidden & 15) == 0) && ((c.hidden >> 4) <= 448) &&
                        ((size_t)((tot_rows <= 16) ? 4 : 2) * tot_rows * c.hidden * sizeof(float) <= mlp_gu_buf.n))
                           ? ((tot_rows <= 16) ? 4 : 2) : 1;
      w4a16_linear(ly.o, attn_out_buf.as<bf16>(), tot_rows, y_buf.as<bf16>(), true, false, can_f16_o,
                   (o_sk > 1) ? mlp_gu_buf.as<float>() : nullptr, o_sk, false);

      fused_postattn_norm_for_mlp(ly, tot_rows, (o_sk > 1) ? mlp_gu_buf.as<float>() : nullptr, o_sk);
      const int dn_sk = w4a4_mlp_layer(ly, hn_buf.as<bf16>(), tot_rows, y_buf.as<bf16>(), can_w4a4_mlp(ly),
                                       mlp_gu_buf.as<float>(), mlp_gu_buf.n);

      const bool has_next = (l + 1 < c.n_layers);
      const bf16* next_w = has_next ? L[l + 1].in_ln.as<bf16>() : final_norm.as<bf16>();
      const int tap_slot = do_df2_cap ? df2->capture_slot(l) : -1;
      bf16* tap_ptr = (tap_slot >= 0) ? (df2_cap_buf.as<bf16>() + (size_t)tap_slot * c.hidden) : nullptr;
      int m_pad_nxt = 0;
      uint8_t *wq_n = nullptr, *ws_n = nullptr, *xq_n = nullptr, *xs_n = nullptr;
      if (dn_sk == 1 && has_next && mxfp8_ws_ptrs(L[l + 1].qkvg, tot_rows, m_pad_nxt, wq_n, ws_n, xq_n, xs_n)) {
        k::add_postnorm_quant_mxfp8(h_buf.as<bf16>(), y_buf.as<bf16>(), c.hidden, ly.post_ff_ln.as<bf16>(),
                                    tot_rows, m_pad_nxt, c.hidden, c.post_eps,
                                    next_w, c.eps, xq_n, xs_n, st,
                                    tap_ptr, tap_ld, tap_skip);
        next_qkvg_prequant = true;
      } else {
        const bool emit_f16 = can_f16_qkvg && (has_next || (compute_logits && !last_only && (c.vocab > 0)));
        const bool emit_bf16 = !emit_f16 && (has_next || compute_logits || keep_final_norm);
        k::add_postnorm(h_buf.as<bf16>(), y_buf.as<bf16>(), c.hidden, ly.post_ff_ln.as<bf16>(),
                        tot_rows, c.hidden, c.post_eps, st,
                        next_w, c.eps, emit_bf16 ? hn_buf.as<bf16>() : nullptr, c.hidden,
                        emit_f16 ? x_f16.p : nullptr, emit_f16 ? f16_mpad : 0,
                        (dn_sk > 1) ? mlp_gu_buf.as<float>() : nullptr, dn_sk,
                        tap_ptr, tap_ld, tap_skip);
        if (has_next) next_qkvg_f16 = emit_f16;
        else final_f16_ready = emit_f16;
      }

      if (layer_cb && *layer_cb) {
        const uint64_t y_before = yield_epoch;
        (*layer_cb)(l);
        if (yield_epoch != y_before && has_next && next_qkvg_prequant) {
          // Inner yielded work reused shared w_deq scratch; re-materialize hn_buf from preserved h_buf.
          k::rmsnorm(h_buf.as<bf16>(), c.hidden, next_w, tot_rows, c.hidden, c.eps,
                     hn_buf.as<bf16>(), c.hidden, st);
          next_qkvg_prequant = false;
        }
      }
    }

    if (do_df2_batch_append) {
      df2->append_batch_gpu(df2_cap_buf.as<bf16>(), tot_rows, S, df2_ring_cap);
    }

    if (compute_logits) {
      const int n_out = last_only ? 1 : tot_rows;
      const bf16* h_in = last_only ? (hn_buf.as<bf16>() + (size_t)(tot_rows - 1) * c.hidden) : hn_buf.as<bf16>();
      run_lm_head(h_in, n_out, !last_only && final_f16_ready);
    }
  }

  // Core forward pass over `tot_rows` across `S` sequences (decode, verify_batch, or one prefill chunk).
  // If `last_only` is true (prefill), computes logits only for the final row (tot_rows - 1).
  void run_rows(GlimmerSeq* const* seqs, const int* n_q_arr, int S, const int32_t* ids_host,
                const std::vector<GlimmerImage>* images, bool compute_logits, bool last_only,
                float* logits_out, const std::function<void(int)>* layer_cb,
                bool skip_df2_append = false, bool do_trim_swa = false, bool keep_final_norm = false) {
    int tot_rows = 0, max_q = 0, max_k = 0;
    for (int s = 0; s < S; ++s) {
      tot_rows += n_q_arr[s];
      max_q = std::max(max_q, n_q_arr[s]);
      ensure_pages(*seqs[s], seqs[s]->pos + n_q_arr[s]);
      max_k = std::max(max_k, (int)(seqs[s]->pos + n_q_arr[s]));
    }
    if (tot_rows == 0) return;
    HIVE_CHECK(!in_yield || tot_rows <= yield_b.cap, "glimmer: yield rows exceed yield buffer cap");

    const bool use_packed_meta = (tot_rows <= 64 && S <= 64);
    if (use_packed_meta) {
      memcpy(h_row_meta_pin->ids, ids_host, (size_t)tot_rows * sizeof(int32_t));
      int r = 0;
      for (int s = 0; s < S; ++s) {
        h_row_meta_pin->seqs_s[s] = {seqs[s]->tab_s.as<const bf16*>(), r, n_q_arr[s], (int)seqs[s]->pos};
        h_row_meta_pin->seqs_f[s] = {seqs[s]->tab_f.as<const bf16*>(), r, n_q_arr[s], (int)seqs[s]->pos};
        for (int q = 0; q < n_q_arr[s]; ++q) {
          h_row_meta_pin->seq_of[r] = s;
          h_row_meta_pin->pos[r] = (int)(seqs[s]->pos + q);
          ++r;
        }
      }
      // Single packed H2D DMA replaces 5 separate per-step cudaMemcpyAsync driver submissions.
      CUDA_CHECK(cudaMemcpyAsync(row_meta_d.p, h_row_meta_pin,
                                 offsetof(RowMetaPack, seqs_f) + (size_t)S * sizeof(k::AttnSeq),
                                 cudaMemcpyHostToDevice, st));
    } else {
      memcpy(h_ids_pin, ids_host, (size_t)tot_rows * sizeof(int32_t));
      int r = 0;
      for (int s = 0; s < S; ++s) {
        h_seqs_s_pin[s] = {seqs[s]->tab_s.as<const bf16*>(), r, n_q_arr[s], (int)seqs[s]->pos};
        h_seqs_f_pin[s] = {seqs[s]->tab_f.as<const bf16*>(), r, n_q_arr[s], (int)seqs[s]->pos};
        for (int q = 0; q < n_q_arr[s]; ++q) {
          h_seq_of_pin[r] = s;
          h_pos_pin[r] = (int)(seqs[s]->pos + q);
          ++r;
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(ids_d.p, h_ids_pin, (size_t)tot_rows * 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(seq_of_d.p, h_seq_of_pin, (size_t)tot_rows * 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(pos_d.p, h_pos_pin, (size_t)tot_rows * 4, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(seqs_s_d.p, h_seqs_s_pin, (size_t)S * sizeof(k::AttnSeq), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(seqs_f_d.p, h_seqs_f_pin, (size_t)S * sizeof(k::AttnSeq), cudaMemcpyHostToDevice, st));
    }

    const bool do_df2 = (df2 != nullptr) && !skip_df2_append;
    // When layer_cb is active, defer DFlash-2 append until after the 52-layer loop so inner yielded steps
    // can safely use df2's staging buffers without clobbering outer prefill append metadata.
    const bool use_df2_batch = do_df2 && (tot_rows <= 1024) && (S <= 64) && !(layer_cb && *layer_cb);
    GlimmerDFlash2State* df_states[64] = {};
    int64_t df_starts[64] = {};
    int df_ring_cap = 0;
    if (use_df2_batch) {
      for (int s = 0; s < S; ++s) {
        df_states[s] = &seqs[s]->df2;
        df_starts[s] = seqs[s]->pos;
      }
      df_ring_cap = df_states[0]->capacity;
      df2->prepare_append_batch(df_states, df_starts, n_q_arr, S);
    }

    const int n_splits_swa = k::attn_choose_splits(max_q, max_k, c.window, true, S, tot_rows, split_cap_entries);
    const int n_splits_full = k::attn_choose_splits(max_q, max_k, 0, true, S, tot_rows, split_cap_entries);
    // Keep CUDA Graphs for latency-sensitive small batches (tot_rows <= 64); larger TensorCore verify steps
    // vary in tot_rows every step and eager-launch with negligible overhead (<0.2 ms) without cold capture stalls.
    const bool can_graph = graph_on && !last_only && !keep_final_norm && use_packed_meta && (max_q <= 16) && (!images || images->empty()) && !layer_cb;

    if (can_graph) {
      // attn_paged_bf16 only branches on max_q == 1 vs 2 <= max_q <= 16 when split counts are fixed; canonicalizing
      // max_q avoids capturing duplicate graphs for distinct per-sequence draft partitions of the same (S, tot_rows).
      const int graph_max_q = (max_q <= 1) ? 1 : 2;
      const uint64_t gkey = pack_row_graph_key(S, tot_rows, graph_max_q, n_splits_swa, n_splits_full,
                                               compute_logits, last_only, use_df2_batch, df_ring_cap, in_yield);
      cudaGraphExec_t exec = row_graphs.find(gkey);
      if (exec) {
        CUDA_CHECK(cudaGraphLaunch(exec, st));
      } else if (row_graphs.count < 256) {
        // Warmup & execute THIS step eagerly (populates cuBLAS/cuBLASLt caches + produces outputs)
        run_body_gpu(S, tot_rows, graph_max_q, max_k, n_splits_swa, n_splits_full,
                     nullptr, compute_logits, last_only, do_df2, use_df2_batch, df_ring_cap, nullptr, keep_final_norm, true);
        CUDA_CHECK(cudaStreamSynchronize(st));
        GraphEntry ge;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        run_body_gpu(S, tot_rows, graph_max_q, max_k, n_splits_swa, n_splits_full,
                     nullptr, compute_logits, last_only, do_df2, use_df2_batch, df_ring_cap, nullptr, keep_final_norm, true);
        CUDA_CHECK(cudaStreamEndCapture(st, &ge.graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
        row_graphs.insert(gkey, ge);
        ++n_graph_captures;
      } else {
        run_body_gpu(S, tot_rows, max_q, max_k, n_splits_swa, n_splits_full,
                     images, compute_logits, last_only, do_df2, use_df2_batch, df_ring_cap, layer_cb, keep_final_norm, use_packed_meta);
      }
    } else {
      run_body_gpu(S, tot_rows, max_q, max_k, n_splits_swa, n_splits_full,
                   images, compute_logits, last_only, do_df2, use_df2_batch, df_ring_cap, layer_cb, keep_final_norm, use_packed_meta);
    }

    // Commit DFlash-2 state length (or run large prefill append if tot_rows > 128)
    if (use_df2_batch) {
      df2->advance_append_batch(df_states, df_starts, n_q_arr, S);
    } else if (do_df2) {
      int off = 0;
      for (int s = 0; s < S; ++s) {
        df2->append(seqs[s]->df2, seqs[s]->pos, df2_cap_buf.as<bf16>() + (size_t)off * (5 * c.hidden), n_q_arr[s]);
        off += n_q_arr[s];
      }
    } else if (df2 != nullptr && skip_df2_append) {
      // Out-of-window early prefill chunk: advance ring length without projecting discarded KV
      for (int s = 0; s < S; ++s) seqs[s]->df2.length = seqs[s]->pos + n_q_arr[s];
    }

    for (int s = 0; s < S; ++s) {
      seqs[s]->pos += n_q_arr[s];
      if (do_trim_swa) trim_old_swa(*seqs[s]);
    }

    if (compute_logits && logits_out && host_logits) {
      const int n_out = last_only ? 1 : tot_rows;
      CUDA_CHECK(cudaMemcpyAsync(logits_out, logits_d.p, (size_t)n_out * c.vocab * sizeof(float),
                                 cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }

  void run_tree_body_gpu(int B, int max_k, int n_splits_swa, int n_splits_full,
                         bool compute_logits, bool do_df2, int df_ring_cap) {
    const TreeMetaPack* tm_d = tree_meta_d.as<TreeMetaPack>();
    const bool can_f16_qkvg = (B >= 3 && B <= 64 && (c.hidden % 256) == 0);
    const bool can_f16_o = (B >= 3 && B <= 64 && (c.q_dim() % 256) == 0 && c.use_attn_output_gate);
    const int f16_mpad = k::w4a16_f16_mpad(B);
    k::embed_nvfp4(embed.view(), tm_d->ids, B, c.normalize_tok_embeddings, c.eps,
                   h_buf.as<bf16>(), c.hidden, st);
    k::rmsnorm(h_buf.as<bf16>(), c.hidden, L[0].in_ln.as<bf16>(), B, c.hidden, c.eps,
               can_f16_qkvg ? nullptr : hn_buf.as<bf16>(), c.hidden, st,
               can_f16_qkvg ? x_f16.p : nullptr, can_f16_qkvg ? f16_mpad : 0);

    const float attn_scale = c.attn_scale();
    bool next_qkvg_f16 = can_f16_qkvg;
    bool final_f16_ready = false;
    const int tap_ld = 5 * c.hidden;
    for (int l = 0; l < c.n_layers; ++l) {
      const LayerW& ly = L[l];
      const bool is_swa = c.sliding[l];
      const bool use_rope = c.use_rope[l];
      const int tl = c.type_index[l];

      const int qkvg_dim = ly.qkvg.N;
      const bool qkvg_sk = r14_sk && (B >= 3 && B <= 16) && (qkvg_dim < 8192) &&
                           ((c.hidden % 256) == 0) && ((qkvg_dim & 3) == 0) &&
                           ((size_t)2 * B * qkvg_dim * sizeof(float) <= mlp_gu_buf.n);
      w4a16_linear(ly.qkvg, hn_buf.as<bf16>(), B, qkvg_buf.as<bf16>(), true, false, next_qkvg_f16,
                   qkvg_sk ? mlp_gu_buf.as<float>() : nullptr, qkvg_sk ? 2 : 1, true);
      next_qkvg_f16 = false;

      const k::AttnSeq* sq_d = is_swa ? &tm_d->seqs_s : &tm_d->seqs_f;
      const k::KvLayout& kv_lay = is_swa ? lay_s : lay_f;
      const bf16* q_in = qkvg_buf.as<bf16>();
      const bf16* k_in = q_in + c.q_dim();
      const bf16* v_in = k_in + c.kv_dim();
      k::qk_norm_rope_kv_write(q_in, qkvg_dim, q_buf.as<bf16>(),
                               k_in, qkvg_dim, v_in, qkvg_dim,
                               B, c.heads, c.kv_heads, c.head_dim, c.eps,
                               use_rope, inv_freq_d.as<float>(),
                               tm_d->seq_of, tm_d->pos, sq_d, kv_lay, tl, st,
                               tm_d->kv_pos);

      const bf16* g_in = c.use_attn_output_gate ? (v_in + c.kv_dim()) : nullptr;
      bool gate_fused = false;
      k::attn_verify_tree_paged_bf16(q_buf.as<bf16>(), attn_out_buf.as<bf16>(), B, c.heads, kv_lay, tl,
                                     sq_d, max_k, tm_d->anc_mask, tm_d->depth,
                                     attn_scale, is_swa ? c.window : 0,
                                     attn_split_buf.as<float>(), st, is_swa ? n_splits_swa : n_splits_full,
                                     g_in, qkvg_dim, can_f16_o ? x_f16.p : nullptr, can_f16_o ? f16_mpad : 0, &gate_fused);

      if (c.use_attn_output_gate && !gate_fused) {
        k::mul_sigmoid_gate_strided(attn_out_buf.as<bf16>(), g_in, B, c.q_dim(), qkvg_dim, st,
                                    can_f16_o ? x_f16.p : nullptr, can_f16_o ? f16_mpad : 0, !can_f16_o);
      }

      const int o_sk = (r14_sk && (B >= 3 && B <= 32) && ((c.q_dim() % 256) == 0) &&
                        ((c.hidden & 15) == 0) && ((c.hidden >> 4) <= 448) &&
                        ((size_t)((B <= 16) ? 4 : 2) * B * c.hidden * sizeof(float) <= mlp_gu_buf.n))
                           ? ((B <= 16) ? 4 : 2) : 1;
      w4a16_linear(ly.o, attn_out_buf.as<bf16>(), B, y_buf.as<bf16>(), true, false, can_f16_o,
                   (o_sk > 1) ? mlp_gu_buf.as<float>() : nullptr, o_sk, false);

      fused_postattn_norm_for_mlp(ly, B, (o_sk > 1) ? mlp_gu_buf.as<float>() : nullptr, o_sk);
      const int dn_sk = w4a4_mlp_layer(ly, hn_buf.as<bf16>(), B, y_buf.as<bf16>(), can_w4a4_mlp(ly),
                                       mlp_gu_buf.as<float>(), mlp_gu_buf.n);

      const bool has_next = (l + 1 < c.n_layers);
      const bf16* next_w = has_next ? L[l + 1].in_ln.as<bf16>() : final_norm.as<bf16>();
      const bool emit_f16 = can_f16_qkvg && (has_next || compute_logits);
      const bool emit_bf16 = !emit_f16 && (has_next || compute_logits);
      const int tap_slot = do_df2 ? df2->capture_slot(l) : -1;
      bf16* tap_ptr = (tap_slot >= 0) ? (df2_cap_buf.as<bf16>() + (size_t)tap_slot * c.hidden) : nullptr;
      k::add_postnorm(h_buf.as<bf16>(), y_buf.as<bf16>(), c.hidden, ly.post_ff_ln.as<bf16>(),
                      B, c.hidden, c.post_eps, st,
                      next_w, c.eps, emit_bf16 ? hn_buf.as<bf16>() : nullptr, c.hidden,
                      emit_f16 ? x_f16.p : nullptr, emit_f16 ? f16_mpad : 0,
                      (dn_sk > 1) ? mlp_gu_buf.as<float>() : nullptr, dn_sk,
                      tap_ptr, tap_ld, 0);
      if (has_next) next_qkvg_f16 = emit_f16;
      else final_f16_ready = emit_f16;
    }

    (void)df_ring_cap;
    if (compute_logits) {
      HIVE_CHECK(B <= max_logits_rows, "glimmer: tree logits rows exceed buffer");
      k::nvfp4_w4a16_gemv(lm_head.view(), hn_buf.as<bf16>(), c.hidden, B, nullptr, logits_d.as<float>(), c.vocab, st,
                          c.output_multiplier, c.softcap, x_f16.p, final_f16_ready);
    }
  }

  void run_tree(GlimmerSeq& seq, const hive::tree::DraftTree& tree, float* logits_out) {
    const int B = tree.size();
    HIVE_CHECK(B >= 1 && B <= hive::tree::kMaxTreeNodes, "glimmer: invalid tree size");
    HIVE_CHECK(!in_yield || B <= yield_b.cap, "glimmer: yield tree exceeds yield buffer cap");
    const int64_t pos0 = seq.pos;
    last_tree_pos0 = pos0;
    ensure_pages(seq, pos0 + B);

    for (int i = 0; i < B; ++i) {
      h_tree_meta_pin->ids[i] = tree.tok[i];
      h_tree_meta_pin->pos[i] = (int)(pos0 + tree.depth[i]);
      h_tree_meta_pin->kv_pos[i] = (int)(pos0 + i);
      h_tree_meta_pin->anc_mask[i] = tree.anc_mask[i];
      h_tree_meta_pin->depth[i] = tree.depth[i];
    }
    h_tree_meta_pin->seqs_s = {seq.tab_s.as<const bf16*>(), 0, B, (int)pos0};
    h_tree_meta_pin->seqs_f = {seq.tab_f.as<const bf16*>(), 0, B, (int)pos0};
    // Single packed 1.8 KiB H2D DMA transfer replaces 8 separate per-step cudaMemcpyAsync driver submissions!
    CUDA_CHECK(cudaMemcpyAsync(tree_meta_d.p, h_tree_meta_pin, sizeof(TreeMetaPack), cudaMemcpyHostToDevice, st));

    const bool do_df2 = (df2 != nullptr);
    const int df_ring_cap = do_df2 ? seq.df2.capacity : 0;

    const int max_k = (int)(pos0 + B);
    const int q_tiles = (B + 15) / 16;
    const int n_splits_swa = k::attn_choose_splits(16, max_k, c.window, true, 1, B, split_cap_entries);
    const int n_splits_full = k::attn_choose_splits(16, max_k, 0, true, (max_k > 32768) ? q_tiles : 1, B, split_cap_entries);
    if (graph_on) {
      const uint64_t gkey = pack_tree_graph_key(B, n_splits_swa, n_splits_full, true, do_df2, df_ring_cap, in_yield);
      cudaGraphExec_t exec = tree_graphs.find(gkey);
      if (exec) {
        CUDA_CHECK(cudaGraphLaunch(exec, st));
      } else if (tree_graphs.count < 256) {
        run_tree_body_gpu(B, max_k, n_splits_swa, n_splits_full, true, do_df2, df_ring_cap);
        CUDA_CHECK(cudaStreamSynchronize(st));
        GraphEntry ge;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        run_tree_body_gpu(B, max_k, n_splits_swa, n_splits_full, true, do_df2, df_ring_cap);
        CUDA_CHECK(cudaStreamEndCapture(st, &ge.graph));
        CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
        tree_graphs.insert(gkey, ge);
        ++n_graph_captures;
      } else {
        run_tree_body_gpu(B, max_k, n_splits_swa, n_splits_full, true, do_df2, df_ring_cap);
      }
    } else {
      run_tree_body_gpu(B, max_k, n_splits_swa, n_splits_full, true, do_df2, df_ring_cap);
    }

    if (logits_out && host_logits) {
      CUDA_CHECK(cudaMemcpyAsync(logits_out, logits_d.p, (size_t)B * c.vocab * sizeof(float),
                                 cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
  }
};

GlimmerEngine::GlimmerEngine(const std::string& ckpt_dir, const std::string& assistant_dir,
                             int64_t max_ctx, int max_batch, int max_chunk)
    : p_(std::make_unique<Impl>()) {
  Impl& I = *p_;
  I.ckpt_dir = ckpt_dir;
  I.c = GlimmerConfig::load(ckpt_dir);
  I.max_batch = std::max(1, max_batch);
  I.max_chunk = std::clamp(max_chunk, 64, 4096);
  I.mlp_w4a16 = env_on("HIVE_GLIMMER_MLP_W4A16", false);
  I.kv_fp8 = env_on("HIVE_GLIMMER_KV_FP8", false);
  I.prefill_mxfp8 = env_on("HIVE_GLIMMER_PREFILL_MXFP8", true);
  I.lmhead_mxfp8 = env_on("HIVE_GLIMMER_LMHEAD_MXFP8", true);
  I.fast_w4a4 = env_on("HIVE_GLIMMER_FAST_W4A4", true);
  I.vision_on = env_on("HIVE_VISION", true) && env_on("HIVE_GLIMMER_VISION", true);
  I.graph_on = env_on("HIVE_GLIMMER_GRAPH", true);
  I.w4a4_mode = std::clamp(env_int("HIVE_GLIMMER_W4A4_MODE", 2), 0, 2);
  I.nostall_max_m = std::clamp(env_int("HIVE_GLIMMER_NOSTALL_MAX_M", 16), 0, 32);
  I.r14_sk = env_on("HIVE_GLIMMER_R14_SK", true);
  I.mpad_gu32 = std::clamp(env_int("HIVE_GLIMMER_MPAD_GU32", 64), 16, 64);
  I.swa_keep_pages = std::max(0, env_int("HIVE_GLIMMER_SWA_KEEP", 64));
  I.swa_keep_max_pages = std::max(0, env_int("HIVE_GLIMMER_SWA_KEEP_MAX", 0));
  I.swa_keep_free_bytes = (size_t)std::max(0, env_int("HIVE_GLIMMER_SWA_KEEP_FREE_MB", 6144)) << 20;
  I.pool_keep_bytes = (size_t)std::max(0, env_int("HIVE_GLIMMER_POOL_KEEP_MB", 256)) << 20;
  I.vram_reserve_bytes = hive::cache_reserve_bytes();
  I.mtp_k_cap = dflash2_max_drafts();

  CUDA_CHECK(cudaStreamCreateWithFlags(&I.st, cudaStreamNonBlocking));
  I.blas = std::make_unique<Blas>(I.st);
  I.lt = std::make_unique<hive::q27::lowp::Lt>(I.st);

  I.lay_s = {I.c.n_sliding, I.c.kv_heads, I.c.head_dim, false};
  I.lay_f = {I.c.n_full, I.c.kv_heads, I.c.head_dim, I.kv_fp8};
  I.pool_s.page_bytes = I.lay_s.page_bytes();
  I.pool_f.page_bytes = I.lay_f.page_bytes();
  I.pool_s.vram_reserve = I.vram_reserve_bytes;
  I.pool_f.vram_reserve = I.vram_reserve_bytes;
  I.pool_s.reclaim = &I.kv_reclaim_cb;
  I.pool_f.reclaim = &I.kv_reclaim_cb;

  auto ckpt = std::make_unique<Checkpoint>(ckpt_dir);

  // Load text weights
  I.embed = load_nvfp4(*ckpt, "model.language_model.embed_tokens", false, I.w_bytes, I.st);
  I.lm_head = load_nvfp4(*ckpt, "lm_head", false, I.w_bytes, I.st);
  // Final norm is absolute scale (NO +1.0 offset)
  I.final_norm = upload_norm(ckpt_find(*ckpt, "model.language_model.norm.weight"), "model.language_model.norm.weight",
                             false, I.w_bytes, I.st);

  I.L.resize(I.c.n_layers);
  for (int l = 0; l < I.c.n_layers; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l);
    LayerW& ly = I.L[l];
    // Per-layer norms use +1.0 offset folded on load
    ly.in_ln = upload_norm(ckpt_find(*ckpt, p + ".input_layernorm.weight"), p + ".input_layernorm.weight", true, I.w_bytes, I.st);
    ly.post_attn_ln = upload_norm(ckpt_find(*ckpt, p + ".post_attention_layernorm.weight"), p + ".post_attention_layernorm.weight", true, I.w_bytes, I.st);
    ly.pre_ff_ln = upload_norm(ckpt_find(*ckpt, p + ".pre_feedforward_layernorm.weight"), p + ".pre_feedforward_layernorm.weight", true, I.w_bytes, I.st);
    ly.post_ff_ln = upload_norm(ckpt_find(*ckpt, p + ".post_feedforward_layernorm.weight"), p + ".post_feedforward_layernorm.weight", true, I.w_bytes, I.st);

    if (I.c.use_attn_output_gate) {
      ly.qkvg = load_nvfp4_concat(*ckpt, {p + ".self_attn.q_proj", p + ".self_attn.k_proj",
                                          p + ".self_attn.v_proj", p + ".self_attn.gate_proj"}, I.w_bytes, I.st);
    } else {
      ly.qkvg = load_nvfp4_concat(*ckpt, {p + ".self_attn.q_proj", p + ".self_attn.k_proj",
                                          p + ".self_attn.v_proj"}, I.w_bytes, I.st);
    }
    ly.o = load_nvfp4(*ckpt, p + ".self_attn.o_proj", false, I.w_bytes, I.st);

    const bool w4a4 = !I.mlp_w4a16;
    ly.mlp_gu = load_nvfp4_gu_merged(*ckpt, p + ".mlp.gate_proj", p + ".mlp.up_proj", w4a4, I.w_bytes, I.st, ly.mlp_gu_merged);
    if (!ly.mlp_gu_merged) {
      ly.mlp_gate = load_nvfp4(*ckpt, p + ".mlp.gate_proj", w4a4, I.w_bytes, I.st);
      ly.mlp_up = load_nvfp4(*ckpt, p + ".mlp.up_proj", w4a4, I.w_bytes, I.st);
    }
    ly.mlp_down = load_nvfp4(*ckpt, p + ".mlp.down_proj", w4a4, I.w_bytes, I.st);
  }
  CUDA_CHECK(cudaStreamSynchronize(I.st));

  // RoPE inv_freq for local layers (head_dim / 2 = 64)
  {
    std::vector<float> inv(I.c.head_dim / 2);
    for (int i = 0; i < I.c.head_dim / 2; ++i) {
      inv[i] = 1.0f / std::pow(I.c.rope_theta, (float)(2 * i) / (float)I.c.head_dim);
    }
    I.inv_freq_d.alloc(inv.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(I.inv_freq_d.p, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
  }

  // Vision tower (eager or lazy)
  const bool vision_lazy = env_on("HIVE_VISION_LAZY", true);
  if (I.vision_on && I.c.has_vision && ckpt->has("model.vision_tower.patch_embedder.patch_embedding.weight")) {
    if (!vision_lazy) {
      I.vision = std::make_unique<GlimmerVision>(I.c, *ckpt, *I.blas, I.st, &I.kv_reclaim_cb);
      I.w_bytes += I.vision->weight_bytes();
    } else {
      I.ckpt_keep = std::move(ckpt);
    }
  }

  // Optional persistent MXFP8 weight cache for qkvg/o + lm_head (and shared with DFlash-2 for batched M > 64).
  // Default: auto-enable when prefill_mxfp8 is active and free VRAM >= 24 GiB (solo GPU headroom).
  {
    const int cache_env = env_int("HIVE_GLIMMER_PREFILL_MXFP8_CACHE", -1);
    size_t free_b = 0, total_b = 0;
    const bool ok_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    I.prefill_mxfp8_cache =
        I.prefill_mxfp8 && (cache_env == 1 || (cache_env < 0 && ok_mem && free_b >= (24ull << 30)));
    if (I.prefill_mxfp8_cache) {
      size_t cache_b = 0;
      auto cache_mat = [&](OwnedNvfp4& W) {
        if ((W.K % 128) != 0 || (W.N % 16) != 0) return;
        const size_t q_b = (size_t)W.N * W.K;
        const size_t s_b = k::mxfp8_swz_bytes(W.N, W.K);
        W.mxfp8_q.alloc(q_b);
        W.mxfp8_s.alloc(s_b);
        k::nvfp4_to_mxfp8_swz(W.view(), W.mxfp8_q.as<uint8_t>(), W.mxfp8_s.as<uint8_t>(), I.st);
        cache_b += q_b + s_b;
      };
      for (auto& ly : I.L) {
        cache_mat(ly.qkvg);
        cache_mat(ly.o);
      }
      if (I.lmhead_mxfp8) cache_mat(I.lm_head);
      CUDA_CHECK(cudaStreamSynchronize(I.st));
      I.w_bytes += cache_b;
      fprintf(stderr, "glimmer: cached MXFP8 weights for %dL qkvg+o%s (%.1f MiB)\n",
              I.c.n_layers, I.lmhead_mxfp8 ? "+lm_head" : "", cache_b / 1048576.0);
    }
  }

  // Optional DFlash-2 assistant
  std::string df_dir = assistant_dir;
  if (df_dir.empty()) {
    if (const char* env_d = dflash2_dir()) {
      df_dir = env_d;
    } else if (env_on("HIVE_MTP", true)) {
      const char* v = getenv("HIVE_GLIMMER_DFLASH2_DIR");
      const bool explicitly_off = (v && std::strcmp(v, "0") == 0);
      if (!explicitly_off) {
        const std::string sib = ckpt_dir + "-assistant";
        if (std::filesystem::exists(sib + "/config.json") && std::filesystem::exists(sib + "/model.safetensors")) {
          df_dir = sib;
        }
      }
    }
  }
  if (!df_dir.empty() && I.mtp_k_cap > 0) {
    I.df2 = std::make_unique<GlimmerDFlash2>(
        df_dir, I.c, I.embed.view(), I.lm_head.view(), *I.blas, I.st,
        I.lm_head.mxfp8_q.p ? I.lm_head.mxfp8_q.as<uint8_t>() : nullptr,
        I.lm_head.mxfp8_s.p ? I.lm_head.mxfp8_s.as<uint8_t>() : nullptr,
        I.prefill_mxfp8_cache);
    I.w_bytes += I.df2->weight_bytes();
    fprintf(stderr, "glimmer: DFlash-2 assistant loaded from %s (%.1f MiB, max_k=%d)\n",
            df_dir.c_str(), I.df2->weight_bytes() / 1048576.0, I.mtp_k_cap);
  }

  // Allocate reusable work buffers (ensure capacity covers image token spans even under smaller max_chunk)
  const int W_rows = std::max({I.max_chunk, I.max_batch * 16, I.c.has_vision ? (I.c.v_max_tokens + 64) : 0});
  const int W_pad = ((W_rows + 15) / 16) * 16;
  const int qkvg_dim = I.L[0].qkvg.N;
  const size_t deq_elems = I.mlp_w4a16
                               ? (size_t)(2 * I.c.inter) * I.c.hidden
                               : std::max((size_t)qkvg_dim * I.c.hidden, (size_t)I.c.hidden * I.c.q_dim());
  I.w_deq.alloc(deq_elems * sizeof(bf16));
  I.x_f16.alloc((size_t)64 * std::max({I.c.inter, I.c.hidden, I.c.q_dim()}) * sizeof(uint16_t));
  I.ids_d.alloc((size_t)W_rows * sizeof(int32_t));
  I.seq_of_d.alloc((size_t)W_rows * sizeof(int32_t));
  I.pos_d.alloc((size_t)W_rows * sizeof(int32_t));
  I.kv_pos_d.alloc((size_t)hive::tree::kMaxTreeNodes * sizeof(int32_t));
  I.anc_mask_d.alloc((size_t)hive::tree::kMaxTreeNodes * sizeof(uint64_t));
  I.depth_d.alloc((size_t)hive::tree::kMaxTreeNodes * sizeof(int16_t));
  I.acc_nodes_d.alloc((size_t)hive::tree::kMaxTreeNodes * sizeof(int16_t));
  I.seqs_s_d.alloc((size_t)I.max_batch * sizeof(k::AttnSeq));
  I.seqs_f_d.alloc((size_t)I.max_batch * sizeof(k::AttnSeq));
  I.h_buf.alloc((size_t)W_pad * I.c.hidden * sizeof(bf16));
  I.hn_buf.alloc((size_t)W_pad * I.c.hidden * sizeof(bf16));
  I.qkvg_buf.alloc((size_t)W_pad * qkvg_dim * sizeof(bf16));
  I.q_buf.alloc((size_t)W_pad * I.c.q_dim() * sizeof(bf16));
  I.attn_out_buf.alloc((size_t)W_pad * I.c.q_dim() * sizeof(bf16));
  I.y_buf.alloc((size_t)W_pad * I.c.hidden * sizeof(bf16));
  I.mlp_gu_buf.alloc((size_t)W_pad * (2 * I.c.inter) * sizeof(bf16));
  I.mlp_act_buf.alloc((size_t)W_pad * I.c.inter * sizeof(bf16));

  if (!I.mlp_w4a16) {
    I.act_q_rm.alloc((size_t)32 * (I.c.inter / 2));
    I.act_s_rm.alloc((size_t)32 * (I.c.inter / 16));
    I.act_q_swz.alloc((size_t)W_pad * (I.c.inter / 2));
    I.act_s_swz.alloc(std::max(hive::q27::lowp::swz_bytes(W_pad, I.c.hidden),
                               hive::q27::lowp::swz_bytes(W_pad, I.c.inter)));
    I.act_s_swz_small.alloc(std::max(hive::q27::lowp::swz_bytes(128, I.c.hidden),
                                     hive::q27::lowp::swz_bytes(128, I.c.inter)));
    CUDA_CHECK(cudaMemsetAsync(I.act_s_swz_small.p, 0, I.act_s_swz_small.n, I.st));
    // Pre-warm cuBLASLt NVFP4 and cuBLAS BF16 kernels/heuristics at startup so the first user prefill has zero JIT stall.
    if (env_on("HIVE_WARMUP", true)) {
      const int wm = std::min(W_pad, 1024);
      CUDA_CHECK(cudaMemsetAsync(I.act_q_swz.p, 0, (size_t)wm * (I.c.inter / 2), I.st));
      CUDA_CHECK(cudaMemsetAsync(I.act_s_swz.p, 0, hive::q27::lowp::swz_bytes(wm, I.c.inter), I.st));
      for (int wm : {16, 32, 64, std::min(W_pad, 1024)}) {
        if (I.L[0].mlp_gu_merged) {
          I.lt->nvfp4_bf16(I.act_q_swz.as<uint8_t>(), I.act_s_swz.as<uint8_t>(),
                           I.L[0].mlp_gu.packed.as<uint8_t>(), I.L[0].mlp_gu.scales_swz.as<uint8_t>(),
                           wm, 2 * I.c.inter, I.c.hidden, 1.f, I.mlp_gu_buf.as<bf16>(), 2 * I.c.inter);
        } else {
          I.lt->nvfp4_bf16(I.act_q_swz.as<uint8_t>(), I.act_s_swz.as<uint8_t>(),
                           I.L[0].mlp_gate.packed.as<uint8_t>(), I.L[0].mlp_gate.scales_swz.as<uint8_t>(),
                           wm, I.c.inter, I.c.hidden, 1.f, I.mlp_gu_buf.as<bf16>(), I.c.inter);
        }
        I.lt->nvfp4_bf16(I.act_q_swz.as<uint8_t>(), I.act_s_swz.as<uint8_t>(),
                         I.L[0].mlp_down.packed.as<uint8_t>(), I.L[0].mlp_down.scales_swz.as<uint8_t>(),
                         wm, I.c.hidden, I.c.inter, 1.f, I.y_buf.as<bf16>(), I.c.hidden);
      }
      CUDA_CHECK(cudaMemsetAsync(I.hn_buf.p, 0, (size_t)128 * I.c.hidden * sizeof(bf16), I.st));
      CUDA_CHECK(cudaMemsetAsync(I.w_deq.p, 0, (size_t)qkvg_dim * I.c.hidden * sizeof(bf16), I.st));
      I.blas->gemm_bf16(I.hn_buf.as<bf16>(), I.w_deq.as<bf16>(), I.qkvg_buf.as<bf16>(), 128, qkvg_dim, I.c.hidden);
      I.blas->gemm_bf16(I.hn_buf.as<bf16>(), I.w_deq.as<bf16>(), I.qkvg_buf.as<bf16>(), 16, 1664, I.c.hidden);
      if (I.prefill_mxfp8) {
        auto warm_mxfp8 = [&](const OwnedNvfp4& W, bf16* dst, int m_w) {
          if ((W.K % 128) != 0 || (W.N % 16) != 0) return;
          auto a256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
          const size_t wq_b = a256((size_t)W.N * W.K);
          const size_t ws_b = a256(k::mxfp8_swz_bytes(W.N, W.K));
          const size_t xq_b = a256((size_t)m_w * W.K);
          const size_t xs_b = a256(k::mxfp8_swz_bytes(m_w, W.K));
          if (wq_b + ws_b + xq_b + xs_b > I.w_deq.n) return;
          uint8_t* base = I.w_deq.as<uint8_t>();
          I.blas->gemm_mxfp8(base + wq_b + ws_b, base + wq_b + ws_b + xq_b, base, base + wq_b,
                             dst, nullptr, m_w, W.N, W.K);
        };
        warm_mxfp8(I.L[0].qkvg, I.qkvg_buf.as<bf16>(), wm);
        warm_mxfp8(I.L[0].o, I.y_buf.as<bf16>(), wm);
        if (W_pad != wm) {
          warm_mxfp8(I.L[0].qkvg, I.qkvg_buf.as<bf16>(), W_pad);
          warm_mxfp8(I.L[0].o, I.y_buf.as<bf16>(), W_pad);
        }
      }
      CUDA_CHECK(cudaStreamSynchronize(I.st));
    }
  }
  const int split_cap_rows = 256;
  I.split_cap_entries = split_cap_rows * 96;
  I.attn_split_buf.alloc(k::attn_split_bytes(split_cap_rows, I.c.heads, I.c.head_dim, 96));

  if (I.df2) {
    I.df2_cap_buf.alloc((size_t)W_rows * 5 * I.c.hidden * sizeof(bf16));
    I.df2_cap_acc.alloc((size_t)hive::tree::kMaxTreeNodes * 5 * I.c.hidden * sizeof(bf16));
  }
  I.max_logits_rows = std::min(std::max(128, I.max_batch * 16), 256);
  I.logits_d.alloc((size_t)I.max_logits_rows * I.c.vocab * sizeof(float));
  CUDA_CHECK(cudaHostAlloc(&I.logits_h, (size_t)std::min(I.max_logits_rows, 128) * I.c.vocab * sizeof(float), cudaHostAllocDefault));
  I.row_meta_d.alloc(sizeof(Impl::RowMetaPack));
  CUDA_CHECK(cudaHostAlloc(&I.h_row_meta_pin, sizeof(Impl::RowMetaPack), cudaHostAllocDefault));
  std::memset(I.h_row_meta_pin, 0, sizeof(Impl::RowMetaPack));
  I.tree_meta_d.alloc(sizeof(Impl::TreeMetaPack));
  CUDA_CHECK(cudaHostAlloc(&I.h_tree_meta_pin, sizeof(Impl::TreeMetaPack), cudaHostAllocDefault));
  std::memset(I.h_tree_meta_pin, 0, sizeof(Impl::TreeMetaPack));
  I.vis_hash_d.alloc(2 * sizeof(uint64_t));
  CUDA_CHECK(cudaHostAlloc(&I.h_vis_hash_pin, 2 * sizeof(uint64_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_ids_pin, (size_t)W_rows * sizeof(int32_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_seq_of_pin, (size_t)W_rows * sizeof(int32_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_pos_pin, (size_t)W_rows * sizeof(int32_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_kv_pos_pin, (size_t)hive::tree::kMaxTreeNodes * sizeof(int32_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_anc_mask_pin, (size_t)hive::tree::kMaxTreeNodes * sizeof(uint64_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_depth_pin, (size_t)hive::tree::kMaxTreeNodes * sizeof(int16_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_acc_nodes_pin, (size_t)hive::tree::kMaxTreeNodes * sizeof(int16_t), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_seqs_s_pin, (size_t)I.max_batch * sizeof(k::AttnSeq), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&I.h_seqs_f_pin, (size_t)I.max_batch * sizeof(k::AttnSeq), cudaHostAllocDefault));

  if (I.graph_on && env_on("HIVE_WARMUP", true)) {
    GlimmerSeq wseq;
    init_seq(wseq, std::max<int64_t>(4096, max_ctx > 0 ? std::min<int64_t>(max_ctx, 8192) : 4096));
    I.ensure_pages(wseq, 64);
    const bool do_df2 = (I.df2 != nullptr);
    const int ring_cap = do_df2 ? wseq.df2.capacity : 0;
    CUDA_CHECK(cudaMemsetAsync(I.ids_d.p, 0, 64 * sizeof(int32_t), I.st));
    CUDA_CHECK(cudaMemsetAsync(I.seq_of_d.p, 0, 64 * sizeof(int32_t), I.st));
    CUDA_CHECK(cudaMemsetAsync(I.pos_d.p, 0, 64 * sizeof(int32_t), I.st));
    CUDA_CHECK(cudaMemsetAsync(I.kv_pos_d.p, 0, 64 * sizeof(int32_t), I.st));
    CUDA_CHECK(cudaMemsetAsync(I.anc_mask_d.p, 0, 64 * sizeof(uint64_t), I.st));
    CUDA_CHECK(cudaMemsetAsync(I.depth_d.p, 0, 64 * sizeof(int16_t), I.st));
    I.h_tree_meta_pin->seqs_s = {wseq.tab_s.as<const bf16*>(), 0, 1, 16};
    I.h_tree_meta_pin->seqs_f = {wseq.tab_f.as<const bf16*>(), 0, 1, 16};
    CUDA_CHECK(cudaMemcpyAsync(I.tree_meta_d.p, I.h_tree_meta_pin, sizeof(Impl::TreeMetaPack), cudaMemcpyHostToDevice, I.st));
    for (int s = 0; s < I.max_batch; ++s) {
      I.h_seqs_s_pin[s] = {wseq.tab_s.as<const bf16*>(), 0, 1, 16};
      I.h_seqs_f_pin[s] = {wseq.tab_f.as<const bf16*>(), 0, 1, 16};
      if (s < 64) {
        I.h_row_meta_pin->seqs_s[s] = I.h_seqs_s_pin[s];
        I.h_row_meta_pin->seqs_f[s] = I.h_seqs_f_pin[s];
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(I.row_meta_d.p, I.h_row_meta_pin, sizeof(Impl::RowMetaPack), cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.seqs_s_d.p, I.h_seqs_s_pin, (size_t)I.max_batch * sizeof(k::AttnSeq), cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.seqs_f_d.p, I.h_seqs_f_pin, (size_t)I.max_batch * sizeof(k::AttnSeq), cudaMemcpyHostToDevice, I.st));
    if (do_df2) {
      GlimmerDFlash2State* dfs[1] = {&wseq.df2};
      int64_t st0[1] = {16};
      int nq1[1] = {2};
      I.df2->prepare_append_batch(dfs, st0, nq1, 1);
    }
    // One eager 2-row step configures dynamic SMEM attributes and warms kernels before stream capture.
    I.run_body_gpu(1, 2, 2, 32, 1, 1, nullptr, true, false, do_df2, do_df2, ring_cap, nullptr, false, true);
    CUDA_CHECK(cudaStreamSynchronize(I.st));

    auto pre_tree = [&](int B, int sp_s, int sp_f) {
      const uint64_t gk = Impl::pack_tree_graph_key(B, sp_s, sp_f, true, do_df2, ring_cap, false);
      if (I.tree_graphs.find(gk) != nullptr) return;
      Impl::GraphEntry ge;
      CUDA_CHECK(cudaStreamBeginCapture(I.st, cudaStreamCaptureModeRelaxed));
      I.run_tree_body_gpu(B, (sp_f > 32) ? 65536 : 512, sp_s, sp_f, true, do_df2, ring_cap);
      CUDA_CHECK(cudaStreamEndCapture(I.st, &ge.graph));
      CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
      I.tree_graphs.insert(gk, ge);
    };
    for (int sp : {1, 4, 8, 16, 23}) {
      pre_tree(32, sp, sp);
      pre_tree(16, sp, sp);
    }
    // Pre-capture all long-context full-attention Split-K buckets (8K..32K -> 32, 32K..48K -> 47, 48K..1M -> 94)
    for (int sp_f : {32, 94}) {
      pre_tree(16, 23, sp_f);
    }
    for (int sp_f : {32, 47, 94}) {
      pre_tree(32, 23, sp_f);
    }

    auto pre_row = [&](int S, int tot_rows, int gmq, int sp_s, int sp_f) {
      if (S > I.max_batch) return;
      const uint64_t gk = Impl::pack_row_graph_key(S, tot_rows, gmq, sp_s, sp_f, true, false, do_df2, ring_cap, false);
      if (I.row_graphs.find(gk) != nullptr) return;
      Impl::GraphEntry ge;
      CUDA_CHECK(cudaStreamBeginCapture(I.st, cudaStreamCaptureModeRelaxed));
      I.run_body_gpu(S, tot_rows, gmq, (sp_f > 32) ? 65536 : 512, sp_s, sp_f, nullptr, true, false, do_df2, do_df2, ring_cap, nullptr, false, true);
      CUDA_CHECK(cudaStreamEndCapture(I.st, &ge.graph));
      CUDA_CHECK(cudaGraphInstantiate(&ge.exec, ge.graph, nullptr, nullptr, 0));
      I.row_graphs.insert(gk, ge);
    };
    for (int sp : {1, 2, 4, 8}) {
      pre_row(2, 2, 1, sp, sp);
    }
    for (int sp : {1, 2, 4, 8, 12}) {
      pre_row(2, 16, 2, sp, sp);
    }
    for (int sp_f : {16, 32}) {
      pre_row(2, 16, 2, 12, sp_f);
      pre_row(4, 16, 2, 6, sp_f);
    }
    for (int sp : {1, 4, 6}) {
      pre_row(4, 4, 1, std::min(sp, 4), std::min(sp, 4));
      pre_row(4, 16, 2, sp, sp);
    }
    for (int sp : {1, 4}) {
      pre_row(8, 8, 1, sp, sp);
      pre_row(8, 16, 2, sp, sp);
      pre_row(8, 32, 2, sp, sp);
    }
    for (int sp_f : {8, 16}) {
      pre_row(8, 32, 2, 4, sp_f);
    }
    CUDA_CHECK(cudaStreamSynchronize(I.st));
    release_kv(wseq);
  }

  (void)max_ctx;
  fprintf(stderr, "glimmer: loaded %dL dense NVFP4 (%.1f MiB weights, mlp=%s, prefill=%s, max_chunk=%d, max_batch=%d)\n",
          I.c.n_layers, I.w_bytes / 1048576.0, I.mlp_w4a16 ? "W4A16" : "W4A4",
          I.prefill_mxfp8 ? "MXFP8" : "BF16", I.max_chunk, I.max_batch);
}

GlimmerEngine::~GlimmerEngine() = default;
const GlimmerConfig& GlimmerEngine::cfg() const { return p_->c; }
int GlimmerEngine::max_chunk() const { return p_->max_chunk; }
bool GlimmerEngine::kv_fp8() const { return p_->kv_fp8; }
size_t GlimmerEngine::weight_bytes() const { return p_->w_bytes; }
long GlimmerEngine::graph_captures() const {
  return p_->n_graph_captures + (p_->df2 ? p_->df2->graph_captures() : 0);
}
cudaStream_t GlimmerEngine::stream() const { return p_->st; }
const float* GlimmerEngine::logits_dev() const { return p_->logits_d.as<float>(); }
float* GlimmerEngine::logits_dev_mut() { return p_->logits_d.as<float>(); }
float* GlimmerEngine::logits_host_buf() { return p_->logits_h; }
int GlimmerEngine::max_logits_rows() const { return p_->max_logits_rows; }
void GlimmerEngine::set_host_logits(bool on) { p_->host_logits = on; }

void GlimmerEngine::compute_logits_slice(int row0, int count) {
  if (count <= 0) return;
  p_->run_lm_head(p_->hn_buf.as<bf16>() + (size_t)row0 * p_->c.hidden, count, false);
}

void GlimmerEngine::alloc_yield_rows(int cap) {
  Impl& I = *p_;
  if (cap <= 0 || cap <= I.yield_b.cap) return;
  HIVE_CHECK(!I.in_yield, "glimmer: cannot resize yield buffers while yielded");
  if (I.yield_b.cap > 0) {
    CUDA_CHECK(cudaStreamSynchronize(I.st));
    I.row_graphs.destroy_matching(Impl::kYieldKeyBit, Impl::kYieldKeyBit);
    I.tree_graphs.destroy_matching(Impl::kYieldKeyBit, Impl::kYieldKeyBit);
  }
  const int c_pad = ((cap + 15) / 16) * 16;
  I.yield_b.h_buf.alloc((size_t)c_pad * I.c.hidden * sizeof(bf16));
  I.yield_b.hn_buf.alloc((size_t)c_pad * I.c.hidden * sizeof(bf16));
  if (I.df2) {
    I.yield_b.df2_cap_buf.alloc((size_t)cap * 5 * I.c.hidden * sizeof(bf16));
  }
  I.yield_b.x_f16.alloc((size_t)64 * std::max({I.c.inter, I.c.hidden, I.c.q_dim()}) * sizeof(uint16_t));
  I.yield_b.ids_d.alloc((size_t)cap * sizeof(int32_t));
  I.yield_b.seq_of_d.alloc((size_t)cap * sizeof(int32_t));
  I.yield_b.pos_d.alloc((size_t)cap * sizeof(int32_t));
  I.yield_b.seqs_s_d.alloc((size_t)I.max_batch * sizeof(k::AttnSeq));
  I.yield_b.seqs_f_d.alloc((size_t)I.max_batch * sizeof(k::AttnSeq));
  I.yield_b.row_meta_d.alloc(sizeof(Impl::RowMetaPack));
  I.yield_b.cap = cap;
}

int GlimmerEngine::yield_rows_cap() const { return p_->yield_b.cap; }

void GlimmerEngine::yield_enter() {
  Impl& I = *p_;
  HIVE_CHECK(I.yield_b.cap > 0 && !I.in_yield, "glimmer: invalid yield_enter state");
  std::swap(I.h_buf, I.yield_b.h_buf);
  std::swap(I.hn_buf, I.yield_b.hn_buf);
  std::swap(I.df2_cap_buf, I.yield_b.df2_cap_buf);
  std::swap(I.x_f16, I.yield_b.x_f16);
  std::swap(I.ids_d, I.yield_b.ids_d);
  std::swap(I.seq_of_d, I.yield_b.seq_of_d);
  std::swap(I.pos_d, I.yield_b.pos_d);
  std::swap(I.seqs_s_d, I.yield_b.seqs_s_d);
  std::swap(I.seqs_f_d, I.yield_b.seqs_f_d);
  std::swap(I.row_meta_d, I.yield_b.row_meta_d);
  I.in_yield = true;
  ++I.yield_epoch;
}

void GlimmerEngine::yield_leave() {
  Impl& I = *p_;
  HIVE_CHECK(I.in_yield, "glimmer: invalid yield_leave state");
  std::swap(I.h_buf, I.yield_b.h_buf);
  std::swap(I.hn_buf, I.yield_b.hn_buf);
  std::swap(I.df2_cap_buf, I.yield_b.df2_cap_buf);
  std::swap(I.x_f16, I.yield_b.x_f16);
  std::swap(I.ids_d, I.yield_b.ids_d);
  std::swap(I.seq_of_d, I.yield_b.seq_of_d);
  std::swap(I.pos_d, I.yield_b.pos_d);
  std::swap(I.seqs_s_d, I.yield_b.seqs_s_d);
  std::swap(I.seqs_f_d, I.yield_b.seqs_f_d);
  std::swap(I.row_meta_d, I.yield_b.row_meta_d);
  I.in_yield = false;
}

bool GlimmerEngine::has_vision() const {
  return p_->vision_on && p_->c.has_vision && (p_->vision != nullptr || p_->ckpt_keep != nullptr);
}
bool GlimmerEngine::vision_loaded() const { return p_->vision != nullptr; }
int GlimmerEngine::vision_max_tokens() const { return has_vision() ? p_->c.v_max_tokens : 0; }
void GlimmerEngine::ensure_vision() {
  if (!has_vision() || p_->vision) return;
  p_->kv_reclaim_cb = kv_reclaim;
  p_->vision = std::make_unique<GlimmerVision>(p_->c, *p_->ckpt_keep, *p_->blas, p_->st, &p_->kv_reclaim_cb);
  p_->w_bytes += p_->vision->weight_bytes();
  p_->ckpt_keep.reset();
}

bool GlimmerEngine::mtp_on() const { return p_->df2 != nullptr && p_->mtp_k_cap > 0; }
int GlimmerEngine::mtp_k() const { return mtp_on() ? p_->mtp_k_cap : 0; }

void GlimmerEngine::register_seq(GlimmerSeq& s) {
  auto& v = p_->live_seqs;
  if (std::find(v.begin(), v.end(), &s) == v.end()) v.push_back(&s);
}

void GlimmerEngine::unregister_seq(GlimmerSeq& s) {
  auto& v = p_->live_seqs;
  v.erase(std::remove(v.begin(), v.end(), &s), v.end());
}

bool GlimmerEngine::reclaim_excess_swa() {
  Impl& I = *p_;
  if (I.swa_keep_max_pages <= I.swa_keep_pages) return false;
  GlimmerSeq* victim = nullptr;
  int64_t best_excess = 0;
  for (GlimmerSeq* s : I.live_seqs) {
    if (!s || s->broken || s->pos <= 0 || s->pages_s.empty()) continue;
    const int64_t min_lo =
        (std::max<int64_t>(0, s->pos - I.c.window - (int64_t)I.swa_keep_pages * k::kPage) / k::kPage) * k::kPage;
    if (min_lo <= s->swa_lo) continue;
    const int64_t excess = (min_lo - s->swa_lo) / k::kPage;
    if (excess > best_excess) {
      best_excess = excess;
      victim = s;
    }
  }
  if (!victim) return false;
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  const bool freed = I.trim_old_swa(*victim, true);
  if (freed) I.trim_pools();
  return freed;
}

size_t GlimmerEngine::seq_vram_bytes(const GlimmerSeq& s) const {
  size_t n_f = 0, n_s = 0;
  for (const bf16* pg : s.pages_f) if (pg) ++n_f;
  for (const bf16* pg : s.pages_s) if (pg) ++n_s;
  return n_f * p_->pool_f.page_bytes + n_s * p_->pool_s.page_bytes +
         s.tab_f.n + s.tab_s.n + (p_->df2 ? s.df2.vram_bytes() : 0);
}

void GlimmerEngine::init_seq(GlimmerSeq& s, int64_t cap) {
  s.owner = this;
  s.owner_alive = p_->alive_tok;
  register_seq(s);
  s.pos = 0;
  s.swa_lo = 0;
  s.tokens.clear();
  s.max_ctx = cap;
  s.tb_s = p_->lay_s.token_bytes();
  s.tb_f = p_->lay_f.token_bytes();
  const int64_t max_pg = (cap + k::kPage - 1) / k::kPage + 1;
  s.tab_s.alloc((size_t)max_pg * sizeof(bf16*));
  s.tab_f.alloc((size_t)max_pg * sizeof(bf16*));
  if (p_->df2) s.df2.alloc(p_->df2->cfg().window, p_->df2->cfg().kv_dim());
}

void GlimmerEngine::reset_seq(GlimmerSeq& s) {
  constexpr size_t kBaseKeepPages = 64;  // keep up to 4,096 tokens warm; release larger multi-GiB sessions
  bool trimmed = false;
  if (s.pages_f.size() > kBaseKeepPages) {
    for (size_t i = kBaseKeepPages; i < s.pages_f.size(); ++i) {
      p_->pool_f.release(s.pages_f[i]);
    }
    s.pages_f.resize(kBaseKeepPages);
    if (!s.pages_f.empty() && s.tab_f.p) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_f.p, s.pages_f.data(), s.pages_f.size() * sizeof(bf16*),
                                 cudaMemcpyHostToDevice, p_->st));
    }
    trimmed = true;
  }
  if (s.pages_s.size() > kBaseKeepPages) {
    for (size_t i = kBaseKeepPages; i < s.pages_s.size(); ++i) {
      p_->pool_s.release(s.pages_s[i]);
    }
    s.pages_s.resize(kBaseKeepPages);
    if (!s.pages_s.empty() && s.tab_s.p) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_s.p, s.pages_s.data(), s.pages_s.size() * sizeof(bf16*),
                                 cudaMemcpyHostToDevice, p_->st));
    }
    trimmed = true;
  }
  s.pos = 0;
  s.swa_lo = 0;
  s.tokens.clear();
  s.broken = false;
  s.df2.reset();
  if (trimmed) p_->trim_pools();
}

void GlimmerEngine::release_kv(GlimmerSeq& s) {
  const bool had_pages = !s.pages_s.empty() || !s.pages_f.empty();
  for (bf16* p : s.pages_s) p_->pool_s.release(p);
  for (bf16* p : s.pages_f) p_->pool_f.release(p);
  s.pages_s.clear();
  s.pages_f.clear();
  s.pos = 0;
  s.swa_lo = 0;
  s.tokens.clear();
  s.df2.reset();
  if (had_pages) p_->trim_pools();
}

bool GlimmerEngine::rewind(GlimmerSeq& s, int64_t n) {
  if (n <= 0 || n >= s.pos || s.broken) return false;
  // Require sliding pages covering [max(0, n - window), n) still resident
  const int64_t need_lo = std::max<int64_t>(0, n - p_->c.window);
  if (need_lo < s.swa_lo) return false;
  const size_t keep = (size_t)((n + k::kPage - 1) / k::kPage);
  bool released = false;
  if (s.pages_f.size() > keep) {
    for (size_t i = keep; i < s.pages_f.size(); ++i) {
      if (s.pages_f[i]) p_->pool_f.release(s.pages_f[i]);
    }
    s.pages_f.resize(keep);
    if (!s.pages_f.empty() && s.tab_f.p) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_f.p, s.pages_f.data(), s.pages_f.size() * sizeof(bf16*),
                                 cudaMemcpyHostToDevice, p_->st));
    }
    released = true;
  }
  if (s.pages_s.size() > keep) {
    for (size_t i = keep; i < s.pages_s.size(); ++i) {
      if (s.pages_s[i]) p_->pool_s.release(s.pages_s[i]);
    }
    s.pages_s.resize(keep);
    if (!s.pages_s.empty() && s.tab_s.p) {
      CUDA_CHECK(cudaMemcpyAsync(s.tab_s.p, s.pages_s.data(), s.pages_s.size() * sizeof(bf16*),
                                 cudaMemcpyHostToDevice, p_->st));
    }
    released = true;
  }
  s.pos = n;
  if ((int64_t)s.tokens.size() > n) s.tokens.resize((size_t)n);
  if (p_->df2) s.df2.rewind_to(n);
  if (released) p_->trim_pools();
  return true;
}

bool GlimmerEngine::capture_vram_prefix(const GlimmerSeq& s, VramPrefixBlob& out, size_t max_entry_bytes) {
  if (s.pos <= 0 || s.broken) return false;
  const int64_t n_f = (s.pos + k::kPage - 1) / k::kPage;
  const int64_t save_swa_lo =
      std::max(s.swa_lo, (std::max<int64_t>(0, s.pos - p_->c.window) / k::kPage) * k::kPage);
  const int64_t p_lo = save_swa_lo / k::kPage;
  const int64_t n_s = n_f;
  const size_t pf_b = p_->pool_f.page_bytes;
  const size_t ps_b = p_->pool_s.page_bytes;
  const bool has_df2 = (p_->df2 != nullptr && s.df2.capacity > 0 && s.df2.length > 0);
  const size_t df2_row_b = (size_t)s.df2.kv_dim * sizeof(bf16);
  const size_t df2_slice_b = has_df2
                                 ? ((s.df2.length < s.df2.capacity)
                                        ? std::min(s.df2.key[0].n, (size_t)s.df2.length * df2_row_b)
                                        : s.df2.key[0].n)
                                 : 0;
  size_t tot = (size_t)n_f * pf_b + (size_t)std::max<int64_t>(0, n_s - p_lo) * ps_b;
  if (has_df2) {
    tot += (size_t)GlimmerDFlash2State::kLayers * 2 * df2_slice_b;
  }
  if (tot == 0 || tot > max_entry_bytes) return false;
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
  if (free_b < p_->vram_reserve_bytes + tot + (1536ull << 20)) return false;

  out.pos = s.pos;
  out.swa_lo = save_swa_lo;
  out.df2_len = s.df2.length;
  out.df2_valid_lo = s.df2.valid_lo;
  out.df2_slice_bytes = df2_slice_b;
  out.has_df2 = has_df2;
  out.data.alloc(tot);

  uint8_t* dst = out.data.as<uint8_t>();
  size_t off = 0;
  auto copy_pages_d2d = [&](const std::vector<bf16*>& pages, int64_t lo, int64_t hi, size_t pbytes) {
    const void* run_alloc = nullptr;
    const uint8_t* run_src = nullptr;
    size_t run_off = 0, run_len = 0;
    auto flush = [&]() {
      if (run_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst + run_off, run_src, run_len, cudaMemcpyDeviceToDevice, p_->st));
        run_alloc = nullptr; run_src = nullptr; run_len = 0;
      }
    };
    for (int64_t i = lo; i < hi; ++i) {
      const uint8_t* cur = reinterpret_cast<const uint8_t*>(pages[i]);
      const void* cur_alloc = kv_alloc_base(cur);
      if (run_len > 0 && cur_alloc == run_alloc && cur == run_src + run_len) {
        run_len += pbytes;
      } else {
        flush();
        run_alloc = cur_alloc; run_src = cur; run_off = off; run_len = pbytes;
      }
      off += pbytes;
    }
    flush();
  };
  copy_pages_d2d(s.pages_f, 0, n_f, pf_b);
  copy_pages_d2d(s.pages_s, p_lo, n_s, ps_b);
  if (has_df2 && df2_slice_b > 0) {
    for (int l = 0; l < GlimmerDFlash2State::kLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(dst + off, s.df2.key[l].p, df2_slice_b, cudaMemcpyDeviceToDevice, p_->st));
      off += df2_slice_b;
      CUDA_CHECK(cudaMemcpyAsync(dst + off, s.df2.value[l].p, df2_slice_b, cudaMemcpyDeviceToDevice, p_->st));
      off += df2_slice_b;
    }
  }
  return true;
}

void GlimmerEngine::restore_vram_prefix(GlimmerSeq& s, const VramPrefixBlob& blob) {
  const int64_t n_f = (blob.pos + k::kPage - 1) / k::kPage;
  const int64_t p_lo = blob.swa_lo / k::kPage;
  const int64_t n_s = n_f;
  const size_t pf_b = p_->pool_f.page_bytes;
  const size_t ps_b = p_->pool_s.page_bytes;
  p_->kv_reclaim_cb = kv_reclaim;

  // Release existing pages to free_list without cudaFree so ensure_pages reuses hot slabs with zero driver stall.
  for (bf16* pg : s.pages_s) p_->pool_s.release(pg);
  for (bf16* pg : s.pages_f) p_->pool_f.release(pg);
  s.pages_s.clear();
  s.pages_f.clear();
  s.pos = 0;
  s.swa_lo = blob.swa_lo;
  s.df2.reset();
  p_->ensure_pages(s, blob.pos);

  const uint8_t* src = blob.data.as<uint8_t>();
  size_t off = 0;
  auto restore_pages_d2d = [&](const std::vector<bf16*>& pages, int64_t lo, int64_t hi, size_t pbytes) {
    const void* run_alloc = nullptr;
    uint8_t* run_dst = nullptr;
    size_t run_off = 0, run_len = 0;
    auto flush = [&]() {
      if (run_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(run_dst, src + run_off, run_len, cudaMemcpyDeviceToDevice, p_->st));
        run_alloc = nullptr; run_dst = nullptr; run_len = 0;
      }
    };
    for (int64_t i = lo; i < hi; ++i) {
      uint8_t* cur = reinterpret_cast<uint8_t*>(pages[i]);
      const void* cur_alloc = kv_alloc_base(cur);
      if (run_len > 0 && cur_alloc == run_alloc && cur == run_dst + run_len) {
        run_len += pbytes;
      } else {
        flush();
        run_alloc = cur_alloc; run_dst = cur; run_off = off; run_len = pbytes;
      }
      off += pbytes;
    }
    flush();
  };
  restore_pages_d2d(s.pages_f, 0, n_f, pf_b);
  restore_pages_d2d(s.pages_s, p_lo, n_s, ps_b);
  if (p_->df2 && blob.has_df2) {
    const size_t cb = (blob.df2_slice_bytes > 0) ? std::min(blob.df2_slice_bytes, s.df2.key[0].n) : s.df2.key[0].n;
    for (int l = 0; l < GlimmerDFlash2State::kLayers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(s.df2.key[l].p, src + off, cb, cudaMemcpyDeviceToDevice, p_->st));
      off += cb;
      CUDA_CHECK(cudaMemcpyAsync(s.df2.value[l].p, src + off, cb, cudaMemcpyDeviceToDevice, p_->st));
      off += cb;
    }
    s.df2.length = blob.df2_len;
    s.df2.valid_lo = blob.df2_valid_lo;
  }
  s.pos = blob.pos;
  p_->trim_pools();
}

void GlimmerEngine::load_image_pieces(GlimmerSeq& s, int64_t pos, int64_t swa_lo, int64_t df2_len,
                                      bool has_df2, bool reuse_full_pages,
                                      const std::function<void(int piece_idx, void* dev_dst)>& copy_piece) {
  const int64_t n_f = (pos + k::kPage - 1) / k::kPage;
  const int64_t p_lo = swa_lo / k::kPage;
  const int64_t n_s = n_f;
  const bool inplace_ok = reuse_full_pages && (pos <= s.pos) && ((int64_t)s.pages_f.size() >= n_f);
  p_->kv_reclaim_cb = kv_reclaim;

  if (inplace_ok) {
    // Keep all full-attention pages [0..n_f-1] intact on GPU (write-once append-only).
    // Release only trailing full pages beyond n_f and reload sliding + DFlash-2 state.
    bool f_changed = ((int64_t)s.pages_f.size() > n_f);
    for (int64_t p = n_f; p < (int64_t)s.pages_f.size(); ++p) {
      if (s.pages_f[p]) p_->pool_f.release(s.pages_f[p]);
    }
    if (f_changed) {
      s.pages_f.resize((size_t)n_f);
      if (!s.pages_f.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(s.tab_f.p, s.pages_f.data(), s.pages_f.size() * sizeof(bf16*), cudaMemcpyHostToDevice, p_->st));
      }
    }
    for (bf16* pg : s.pages_s) p_->pool_s.release(pg);
    s.pages_s.clear();
    s.swa_lo = swa_lo;
    s.df2.reset();
    p_->ensure_pages(s, pos);
    if (f_changed) p_->trim_pools();
  } else {
    // Release pages back to pool free_list without cudaFree first so ensure_pages reuses hot slabs with zero driver stall.
    for (bf16* pg : s.pages_s) p_->pool_s.release(pg);
    for (bf16* pg : s.pages_f) p_->pool_f.release(pg);
    s.pages_s.clear();
    s.pages_f.clear();
    s.pos = 0;
    s.swa_lo = swa_lo;
    s.df2.reset();
    p_->ensure_pages(s, pos);
    p_->trim_pools();
  }

  int idx = 0;
  if (inplace_ok) {
    idx = (int)n_f;
  } else {
    for (int64_t p = 0; p < n_f; ++p) {
      copy_piece(idx++, s.pages_f[p]);
    }
  }
  for (int64_t p = p_lo; p < n_s; ++p) {
    copy_piece(idx++, s.pages_s[p]);
  }
  ++idx;  // skip metadata piece
  if (p_->df2 && has_df2) {
    for (int l = 0; l < GlimmerDFlash2State::kLayers; ++l) {
      copy_piece(idx++, s.df2.key[l].p);
      copy_piece(idx++, s.df2.value[l].p);
    }
    s.df2.length = df2_len;
  }
  s.pos = pos;
}

const void* GlimmerEngine::kv_alloc_base(const void* dev_ptr) const {
  if (!dev_ptr) return nullptr;
  if (const void* b = p_->pool_f.slab_of(dev_ptr)) return b;
  if (const void* b = p_->pool_s.slab_of(dev_ptr)) return b;
  return dev_ptr;
}

void GlimmerEngine::load_views(GlimmerSeq& s, const std::vector<std::pair<const uint8_t*, size_t>>& views,
                               const std::function<void(void*, const uint8_t*, size_t)>& h2d) {
  const size_t want_meta = p_->kv_fp8 ? 32u : 24u;
  const int df2_pieces = (p_->df2 ? GlimmerDFlash2State::kLayers * 2 : 0);
  const bool has_df2 = (df2_pieces > 0 && views.size() > (size_t)df2_pieces &&
                        views[views.size() - 1 - df2_pieces].second == want_meta);
  const int meta_idx = (int)views.size() - 1 - (has_df2 ? df2_pieces : 0);
  HIVE_CHECK(meta_idx >= 0 && views[meta_idx].second == want_meta, "glimmer: incompatible or corrupt session image metadata");
  int64_t meta[4] = {};
  memcpy(meta, views[meta_idx].first, want_meta);
  load_image_pieces(s, meta[0], meta[1], meta[2], has_df2, false,
                    [&](int piece_idx, void* dst) { h2d(dst, views[piece_idx].first, views[piece_idx].second); });
}

void GlimmerEngine::prefill(GlimmerSeq& s, const int32_t* ids, int T, float* logits_host,
                            const std::vector<GlimmerImage>* images,
                            const std::function<void(int)>* on_layer,
                            bool compute_logits) {
  if (T <= 0) return;
  p_->kv_reclaim_cb = kv_reclaim;
  static const int wave_chunk_env = env_int("HIVE_GLIMMER_WAVE_CHUNK", -1);
  const int wave_chunk = (wave_chunk_env == 0)
                             ? p_->max_chunk
                             : ((wave_chunk_env > 0) ? std::clamp(wave_chunk_env, 512, p_->max_chunk)
                                                     : k::attn_wave_chunk_tokens(p_->max_chunk));
  const std::function<void(int)>* cb = (on_layer && *on_layer) ? on_layer : (layer_boundary ? &layer_boundary : nullptr);
  int off = 0;
  while (off < T) {
    const int chunk_cap = (s.pos >= 98304) ? wave_chunk : p_->max_chunk;
    int n = std::min(chunk_cap, T - off);
    // Never split inside an image span
    if (images) {
      for (const auto& im : *images) {
        const int soft = (im.gh / 2) * (im.gw / 2);
        const int end = im.row + soft;
        if (im.row >= off && im.row < off + n && end > off + n) {
          if (im.row > off) n = im.row - off;
          else n = soft;  // image itself fits in chunk (<= 4096)
        }
      }
    }
    std::vector<GlimmerImage> chunk_imgs;
    if (images) {
      for (const auto& im : *images) {
        const int soft = (im.gh / 2) * (im.gw / 2);
        if (im.row >= off && im.row + soft <= off + n) {
          GlimmerImage ci = im;
          ci.row -= off;
          chunk_imgs.push_back(ci);
        }
      }
    }
    const bool is_last = (off + n == T);
    const bool want_logits = is_last && compute_logits;
    // DFlash-2 only attends to the last `window` (2048) tokens; skip projection on chunks strictly older than the window!
    const bool skip_df2 = (p_->df2 != nullptr) && ((T - (off + n)) >= p_->df2->cfg().window);
    GlimmerSeq* sp[1] = {&s};
    p_->run_rows(sp, &n, 1, ids + off, chunk_imgs.empty() ? nullptr : &chunk_imgs,
                 want_logits, true, want_logits ? logits_host : nullptr,
                 cb, skip_df2, /*do_trim_swa=*/true);
    off += n;
  }
}

void GlimmerEngine::decode(GlimmerSeq* const* seqs, const int32_t* ids, int M, float* logits_host) {
  if (M <= 0) return;
  p_->kv_reclaim_cb = kv_reclaim;
  int n_q_stack[64];
  std::vector<int> n_q_heap;
  int* n_q_ptr = n_q_stack;
  if (M <= 64) {
    for (int i = 0; i < M; ++i) n_q_stack[i] = 1;
  } else {
    n_q_heap.assign(M, 1);
    n_q_ptr = n_q_heap.data();
  }
  p_->run_rows(seqs, n_q_ptr, M, ids, nullptr, true, false, logits_host, nullptr);
}

void GlimmerEngine::verify_batch(GlimmerSeq* const* seqs, const int* M_arr, int S, const int32_t* ids,
                                 float* logits_host, bool compute_logits) {
  if (S <= 0) return;
  p_->kv_reclaim_cb = kv_reclaim;
  p_->last_v_seqs.assign(seqs, seqs + S);
  p_->last_v_pos0.resize(S);
  for (int s = 0; s < S; ++s) p_->last_v_pos0[s] = seqs[s]->pos;
  p_->run_rows(seqs, M_arr, S, ids, nullptr, compute_logits, false, compute_logits ? logits_host : nullptr,
               nullptr, false, false, /*keep_final_norm=*/!compute_logits);
}

void GlimmerEngine::capture_distill_features(GlimmerSeq& s, const int32_t* ids, int T,
                                             uint16_t* taps_out, uint16_t* final_h_out) {
  HIVE_CHECK(p_->df2 != nullptr, "glimmer: capture_distill_features requires DFlash-2 assistant_dir");
  if (T <= 0) return;
  Impl& I = *p_;
  const int H = I.c.hidden;
  const int chunk_cap = std::min(I.max_chunk, 1024);
  int off = 0;
  while (off < T) {
    const int n = std::min(T - off, chunk_cap);
    GlimmerSeq* sp[1] = {&s};
    I.run_rows(sp, &n, 1, ids + off, nullptr, /*compute_logits=*/false, /*last_only=*/false,
               nullptr, nullptr, /*skip_df2_append=*/false, /*do_trim_swa=*/false, /*keep_final_norm=*/true);
    if (taps_out) {
      CUDA_CHECK(cudaMemcpyAsync(taps_out + (size_t)off * 5 * H, I.df2_cap_buf.p,
                                 (size_t)n * 5 * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, I.st));
    }
    if (final_h_out) {
      CUDA_CHECK(cudaMemcpyAsync(final_h_out + (size_t)off * H, I.hn_buf.p,
                                 (size_t)n * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, I.st));
    }
    CUDA_CHECK(cudaStreamSynchronize(I.st));
    off += n;
  }
}

void GlimmerEngine::rollback_batch(const int* n_keep, int S) {
  HIVE_CHECK(S == (int)p_->last_v_seqs.size(), "glimmer: rollback_batch count mismatch");
  for (int s = 0; s < S; ++s) {
    GlimmerSeq* sq = p_->last_v_seqs[s];
    const int64_t new_pos = p_->last_v_pos0[s] + n_keep[s];
    sq->pos = new_pos;
    if ((int64_t)sq->tokens.size() > new_pos) sq->tokens.resize((size_t)new_pos);
    if (p_->df2) sq->df2.truncate(new_pos);
  }
}

bool GlimmerEngine::mtp_draft_tree(GlimmerSeq& s, int32_t tok, int k, int budget, float temperature,
                                   std::mt19937_64* rng, const std::vector<int32_t>* suffix, hive::tree::DraftTree& out_tree,
                                   const hive::tree::TreeBuildOpts* opts) {
  HIVE_CHECK(p_->df2 != nullptr, "glimmer: mtp_draft_tree called without DFlash-2");
  return p_->df2->propose_tree(s.df2, tok, std::min(k, p_->mtp_k_cap), budget, temperature, rng, suffix, out_tree, opts);
}

void GlimmerEngine::verify_tree(GlimmerSeq& s, const hive::tree::DraftTree& tree, float* logits_host) {
  p_->kv_reclaim_cb = kv_reclaim;
  p_->run_tree(s, tree, logits_host);
}

void GlimmerEngine::commit_tree(GlimmerSeq& s, const hive::tree::DraftTree&, const std::vector<int16_t>& acc_nodes) {
  Impl& I = *p_;
  const int n_keep = (int)acc_nodes.size();
  HIVE_CHECK(n_keep >= 1 && acc_nodes[0] == 0, "glimmer: commit_tree invalid accepted path");
  bool need_compact = false;
  for (int j = 1; j < n_keep; ++j) {
    if (acc_nodes[j] != j) { need_compact = true; break; }
  }
  const int64_t pos0 = I.last_tree_pos0;
  if (need_compact) {
    memcpy(I.h_acc_nodes_pin, acc_nodes.data(), (size_t)n_keep * sizeof(int16_t));
    CUDA_CHECK(cudaMemcpyAsync(I.acc_nodes_d.p, I.h_acc_nodes_pin, (size_t)n_keep * sizeof(int16_t),
                               cudaMemcpyHostToDevice, I.st));
    k::compact_tree_kv_both(s.tab_s.as<const bf16*>(), I.lay_s,
                            s.tab_f.as<const bf16*>(), I.lay_f,
                            (int)pos0, I.acc_nodes_d.as<int16_t>(), n_keep, I.st);
  }
  if (I.df2) {
    // Only project the n_keep (<=16) accepted rows into DFlash-2 ring KV (single GPU gather + fused 5-layer KV projection).
    I.df2->append_accepted_tree(s.df2, pos0, I.df2_cap_buf.as<bf16>(),
                                I.acc_nodes_d.as<int16_t>(), n_keep, need_compact, I.df2_cap_acc.as<bf16>());
  }
  s.pos = pos0 + n_keep;
}

int GlimmerEngine::mtp_draft(GlimmerSeq& s, int32_t tok, int k, std::vector<int32_t>& drafts, std::vector<float>& conf,
                             const Df2SampleSpec* spec, std::vector<hive::spec::Dist>* q_dists) {
  HIVE_CHECK(p_->df2 != nullptr, "glimmer: mtp_draft called without DFlash-2");
  return p_->df2->propose(s.df2, tok, std::min(k, p_->mtp_k_cap), drafts, conf, spec, q_dists);
}

void GlimmerEngine::mtp_draft_batch(GlimmerSeq* const* seqs, const int32_t* toks, int S, int k,
                                    std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                                    const std::vector<Df2SampleSpec>* specs,
                                    std::vector<std::vector<hive::spec::Dist>>* q_dists) {
  HIVE_CHECK(p_->df2 != nullptr, "glimmer: mtp_draft_batch called without DFlash-2");
  const GlimmerDFlash2State* st_stack[64];
  std::vector<const GlimmerDFlash2State*> st_heap;
  const GlimmerDFlash2State** st_ptr = st_stack;
  if (S > 64) {
    st_heap.resize(S);
    st_ptr = st_heap.data();
  }
  for (int s = 0; s < S; ++s) st_ptr[s] = &seqs[s]->df2;
  p_->df2->propose_batch(st_ptr, toks, S, std::min(k, p_->mtp_k_cap), drafts, conf, specs, q_dists);
}

}  // namespace hive::glimmer
