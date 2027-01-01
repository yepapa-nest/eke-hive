// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// hived daemon runtime wrapper for Tencent Hy4 Flash (`hive::hy4::fam`).
#include "hive/hy4/hived_family.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "hive/clock.h"
#include "hive/hy4/hy4_kernels.h"
#include "hive/image_reaper.h"
#include "hive/model_kernels.h"

namespace hive::hy4::fam {

namespace {
template <class T>
T* pinned(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMallocHost(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
template <class T>
T* pinned_mapped(size_t n, T** dev) {
  void* p = nullptr;
  CUDA_CHECK(cudaHostAlloc(&p, std::max<size_t>(n, 1) * sizeof(T), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(dev), p, 0));
  return static_cast<T*>(p);
}
}  // namespace

// ---- Model / ExpertStore ----
Model::Model(const std::string& ckpt, int /*max_layer*/, int64_t /*max_ctx*/) {
  const bool load_dfly = !(getenv("HIVE_HY4_MTP_K") && strcmp(getenv("HIVE_HY4_MTP_K"), "0") == 0);
  m_ = std::make_unique<Hy4Model>(ckpt, load_dfly, 16);
  const Hy4Config& c = m_->cfg();
  cfg_.vocab = c.vocab;
  cfg_.n_layers = c.n_layers;
  // Leave cfg_.engram_layer_ids empty: hived.cpp uses it only for DeepSeek's external /out/engram/engram_hash.json.
  // Hy4 loads its 4 Engram tables directly from checkpoint safetensors inside Hy4Model.
  // Max patches per image = (2048/16)^2 = 16384 -> tokens <= (128/2)*(128/2+1) = 4160; allow headroom
  cfg_.vision_max_tokens = 4224;
  cfg_.vision_downsample = c.vit_merge;
  cfg_.window = c.sliding_window;
  cfg_.hy4 = m_.get();
  ckpt_ref_ = CkptRef(m_.get());
}

ExpertStore::ExpertStore(const Config& c, int, size_t cache_bytes, int cpu_threads, int, bool defer_slots)
    : model_(c.hy4), threads_(std::max(1, cpu_threads)) {
  HIVE_CHECK(c.hy4, "Hy4 store without a model");
  x_ = std::make_unique<Hy4Experts>(*c.hy4, 0, threads_, 24);
  lay_.total = x_->layout().total;
  if (!defer_slots && cache_bytes > 0) x_->alloc_cache(cache_bytes);
}

void ExpertStore::ensure_loaded() {
  if (loaded_) return;
  // MXFP4 converts directly into its final host arena with at most 32 workers.
  // Constructor scratch is already allocated; the engine then reserves its
  // input rows before hived's deferred HIVE_CACHE_FIT query and bulk prewarm.
  x_->load_all(x_->is_mxfp4() ? 32 : std::max(16, threads_));
  loaded_ = true;
}

ExpertStore::CacheStats ExpertStore::cache_stats() const {
  CacheStats s;
  s.resident = s.unique = x_->n_resident();
  s.pending = x_->n_pending();
  const Hy4CacheStats& g = x_->stats();
  s.promotions = g.promoted;
  s.commits = g.promoted;
  s.evictions = g.evicted;
  s.h2d_records = g.promoted + g.streamed;
  return s;
}

// ---- Runtime ----
Runtime::Runtime(Model& model, ExpertStore& store, const void*, const RuntimeOptions& opt)
    : model_(model), store_(store), opt_(opt) {
  opt_.max_batch = std::max(1, std::min(opt_.max_batch, 32));
  if (const char* cv = getenv("HIVE_HY4_CANDS"); cv && *cv) {
    opt_.sampler_cands = std::max(1, std::min(2048, atoi(cv)));
  } else {
    opt_.sampler_cands = std::max(1, std::min(opt_.sampler_cands, 256));
  }
  store_.ensure_loaded();
  eng_ = std::make_unique<Hy4Engine>(model_.hy4(), store_.experts(), std::max(opt_.max_chunk, 64));
  rows_cap_ = std::max(opt_.max_batch, eng_->mtp_on() ? 128 : 1);
  if (const char* mb = getenv("HIVE_MTP_BATCH")) {
    mtp_batch_on_ = (*mb && strcmp(mb, "0") != 0);
  } else {
    // Enable batched speculative verification by default when 100%-resident INT4 experts fit on GPU.
    mtp_batch_on_ = eng_->mtp_on() && store_.experts().is_int4() && opt_.max_batch >= 2;
  }
  // Enable online measured MTP gate + CUDA graph capture/eager filtering + lossless sampled drafting (T>0) by default for Hy4.
  if (eng_->mtp_on()) {
    setenv("HIVE_MTP_GATE2", "1", 0);
    setenv("HIVE_MTP_GATE3", "1", 0);
    setenv("HIVE_MTP_SAMPLE_DRAFTS", "1", 0);
  }
  // Hy4 DFly2/2.1 confidence logits span a tighter range than DeepSeek DSpark; seed a realistic prior
  // (weight = 4 samples in mtp_gate.h, so online measurements override it rapidly) unless caller overrides.
  const char* mtp_prior = getenv("HIVE_MTP_PRIOR");  // unset or "" = this family's prior; any other value is the caller's table
  if (eng_->mtp_on() && !(mtp_prior && *mtp_prior)) {
    setenv("HIVE_MTP_PRIOR", "0.35,0.55,0.72,0.85,0.92,0.96,0.98,0.99", 1);
  }
  if (const char* k = getenv("HIVE_HY4_MTP_K")) {
    const int kv = atoi(k);
    if (kv >= 0) draft_limit_ = std::min(kv, eng_->mtp_k());
  } else {
    draft_limit_ = eng_->mtp_k();
  }
  const Hy4Config& hcfg = model_.hy4().cfg();
  const bool can_tree = eng_->mtp_on() && hcfg.dfly_enable_logit_correction && hcfg.dfly_sample_from_anchor;
  if (const char* ts = getenv("HIVE_HY4_TREE_SPEC"); ts && *ts) {
    tree_spec_on_ = can_tree && (strcmp(ts, "0") != 0);
  } else {
    tree_spec_on_ = can_tree;
  }
  if (const char* tb = getenv("HIVE_HY4_TREE_BUDGET"); tb && *tb) {
    tree_budget_ = std::clamp(atoi(tb), 2, hive::tree::kMaxTreeNodes);
  } else {
    // Allow up to 24 nodes for O(1) V5 Suffix Automaton bursts (>440 tok/s), while Hy4Dfly::propose_tree
    // confidence-gates neural micro-trees to <= 8 nodes to stay inside the 512-expert MoE bandwidth sweet spot.
    tree_budget_ = 24;
  }
  if (const char* tm = getenv("HIVE_HY4_TREE_MODE"); tm && *tm) {
    tree_always_ = (strcmp(tm, "always") == 0 || strcmp(tm, "neural") == 0 || strcmp(tm, "1") == 0);
  } else {
    tree_always_ = false;
  }

  const int NC = std::max(1, opt_.sampler_cands);
  const int V = model_.hy4().cfg().vocab;
  cand_it_h_ = pinned<float>(rows_cap_);
  std::fill_n(cand_it_h_, rows_cap_, 1.f);
  cand_it_shadow_.assign(rows_cap_, 1.f);
  cand_it_dev_.alloc((size_t)rows_cap_ * sizeof(float));
  CUDA_CHECK(cudaMemcpy(cand_it_dev_.p, cand_it_h_, (size_t)rows_cap_ * sizeof(float), cudaMemcpyHostToDevice));
  cand_it_d_ = cand_it_dev_.as<float>();

  const size_t cand_words = 3 * (size_t)rows_cap_ + 2 * (size_t)rows_cap_ * NC + 1;
  next_h_ = pinned<int32_t>(cand_words);
  cand_max_h_ = reinterpret_cast<float*>(next_h_ + rows_cap_);
  cand_sum_h_ = cand_max_h_ + rows_cap_;
  cand_idx_h_ = next_h_ + 3 * rows_cap_;
  cand_val_h_ = reinterpret_cast<float*>(cand_idx_h_ + (size_t)rows_cap_ * NC);
  logits_pin_ = pinned<float>((size_t)rows_cap_ * V);

  cand_results_.alloc(cand_words * sizeof(int32_t));
  cand_ws_.alloc(std::max(k::sample_cands_ws_bytes(rows_cap_), k::topk_select_ws_bytes(rows_cap_)));

  base_seqs_.reserve((size_t)rows_cap_);
  const_base_seqs_.reserve((size_t)rows_cap_);
  verify_eparts_.reserve((size_t)rows_cap_);
  last_vb_seqs_.reserve((size_t)rows_cap_);
  pen_offs_h_.reserve((size_t)rows_cap_ + 1);
  pen_cur_h_.reserve((size_t)rows_cap_);
  for (int s = 0; s < 2; ++s) {
    pen_pin_cap_words_[s] = 16384;
    pen_pin_h_[s] = pinned<uint32_t>(pen_pin_cap_words_[s]);
    CUDA_CHECK(cudaEventCreateWithFlags(&pen_copied_[s], cudaEventDisableTiming));
  }

  // Optional answer-span language-mixing token filter (hive/token_mask.h; tools/build_cjk_mask.py --family hy4).
  // Supports both unconditional 1-list (HIVE_HY4_TOKEN_MASK) and full 5-list contextual mask (HIVE_HY4_TOKEN_CTX + *_KOR/GLUE/ENG).
  if (const char* path = getenv("HIVE_HY4_TOKEN_MASK"); path && *path && strcmp(path, "0") != 0) {
    if (FILE* f = fopen(path, "rb")) {
      int32_t id;
      bool valid = true;
      size_t bytes = 0;
      while ((bytes = fread(&id, 1, sizeof(id), f)) == sizeof(id)) {
        if (id < 0 || id >= V) valid = false;
        else mask_ids_h_.push_back(id);
      }
      valid = valid && bytes == 0 && !ferror(f);
      fclose(f);
      if (!valid) mask_ids_h_.clear();
    }
    std::sort(mask_ids_h_.begin(), mask_ids_h_.end());
    mask_ids_h_.erase(std::unique(mask_ids_h_.begin(), mask_ids_h_.end()), mask_ids_h_.end());
    if (!mask_ids_h_.empty()) {
      mask_ids_d_.alloc(mask_ids_h_.size() * sizeof(int32_t));
      CUDA_CHECK(cudaMemcpy(mask_ids_d_.p, mask_ids_h_.data(), mask_ids_d_.n, cudaMemcpyHostToDevice));
      if (const char* cx = getenv("HIVE_HY4_TOKEN_CTX"); cx && *cx && strcmp(cx, "0") != 0) {
        if (FILE* f = fopen(cx, "rb")) {
          ctx_host_.assign((size_t)V, 0);
          const size_t got = fread(ctx_host_.data(), 1, ctx_host_.size(), f);
          fclose(f);
          if (got == 0) ctx_host_.clear();
        }
        static const char* const envs[3] = {"HIVE_HY4_TOKEN_MASK_KOR", "HIVE_HY4_TOKEN_MASK_GLUE", "HIVE_HY4_TOKEN_MASK_ENG"};
        if (const char* e = getenv("HIVE_HY4_TOKEN_ENG_SHIFT"); e && *e) {
          const float v = (float)std::atof(e);
          eng_cap_ = (v > 0.f && std::isfinite(v)) ? v : 0.f;
        }
        if (const char* e = getenv("HIVE_HY4_TOKEN_PARA_SHIFT"); e && *e) {
          const float v = (float)std::atof(e);
          para_cap_ = (v > 0.f && std::isfinite(v)) ? v : 0.f;
        }
        for (int k = 0; k < 3 && !ctx_host_.empty(); ++k) {
          const char* fn = getenv(envs[k]);
          if (!(fn && *fn && strcmp(fn, "0") != 0)) continue;
          std::vector<int32_t> raw;
          if (FILE* f = fopen(fn, "rb")) {
            int32_t x;
            while (fread(&x, 4, 1, f) == 1) if (x >= 0 && x < V) raw.push_back(x);
            fclose(f);
          }
          std::sort(raw.begin(), raw.end());
          raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
          if (k == 0) {
            for (int32_t x : raw) {
              const uint8_t cb = ctx_host_[x];
              if ((cb & 3) == hive::tmask::kCtxForeign && !(cb & hive::tmask::kCtxOpen)) cond_host_[3].push_back(x);
              else cond_host_[0].push_back(x);
            }
          } else {
            cond_host_[k] = std::move(raw);
          }
        }
        for (int k = 0; k < hive::tmask::kCtxLists && !ctx_host_.empty(); ++k) {
          if (!cond_host_[k].empty()) {
            cond_ids_d_[k].alloc(cond_host_[k].size() * sizeof(int32_t));
            CUDA_CHECK(cudaMemcpy(cond_ids_d_[k].p, cond_host_[k].data(),
                                  cond_host_[k].size() * sizeof(int32_t), cudaMemcpyHostToDevice));
          }
        }
      }
      if (V > 0 && V <= 0x00FFFFFF) {
        constexpr int kSlots = 1 + hive::tmask::kCtxLists;
        std::vector<uint8_t> bits((size_t)V, 0);
        for (int32_t id : mask_ids_h_) if (id >= 0 && id < V) bits[(size_t)id] |= 1u;
        for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
          for (int32_t id : cond_host_[k]) if (id >= 0 && id < V) bits[(size_t)id] |= static_cast<uint8_t>(1u << (1 + k));
        }
        std::vector<uint32_t> packed;
        packed.reserve(mask_ids_h_.size() + cond_host_[0].size() + cond_host_[1].size() + cond_host_[2].size() + cond_host_[3].size());
        for (int id = 0; id < V; ++id) {
          if (bits[(size_t)id]) packed.push_back((static_cast<uint32_t>(bits[(size_t)id]) << 24) | static_cast<uint32_t>(id));
        }
        if (!packed.empty()) {
          mask_packed_n_ = static_cast<int>(packed.size());
          mask_packed_d_.alloc(packed.size() * sizeof(uint32_t));
          CUDA_CHECK(cudaMemcpy(mask_packed_d_.p, packed.data(), mask_packed_d_.n, cudaMemcpyHostToDevice));
          const size_t pen_cnt = static_cast<size_t>(rows_cap_) * kSlots;
          mask_pen_pin_ = pinned<float>(pen_cnt);
          std::fill_n(mask_pen_pin_, pen_cnt, 0.f);
          mask_pen_shadow_.assign(pen_cnt, -1.f);
          eng_->alloc_dev(mask_pen_d_, pen_cnt * sizeof(float));
        }
      }
    }
    fprintf(stderr,
            "[hy4] answer-span mask: %zu unconditional · %zu kor · %zu other · %zu glue · %zu eng\n",
            mask_ids_h_.size(), cond_host_[0].size(), cond_host_[3].size(), cond_host_[1].size(), cond_host_[2].size());
  }

  if (ly::parse_period(getenv("HIVE_LAYER_YIELD")) > 0) {
    auto env_pos = [](const char* name) -> int {
      const char* ev = getenv(name);
      return (ev && *ev) ? std::max(0, atoi(ev)) : 0;
    };
    const int max_c = std::max(opt_.max_chunk, 64);
    const int ycap = std::max({opt_.prefill_threshold, rows_cap_,
                               std::min(max_c, env_pos("HIVE_LAYER_YIELD_MAX")),
                               std::min(max_c, env_pos("HIVE_LAYER_YIELD_SLICE"))});
    eng_->alloc_yield_rows(ycap);
    const char* v = getenv("HIVE_LAYER_YIELD_SMALL");
    ly_small_ = v && *v && strcmp(v, "0") != 0;
  }
  const Hy4KvFmt fmt = eng_->kv_fmt();
  const double sparse_1m = (double)model_.hy4().cfg().n_sparse *
      (1048576ull * (hy4_kv_c_row_bytes(fmt) + 64 * sizeof(bf16)) +
       262144ull * hy4_idx_grp_row_bytes(fmt) + Hy4Seq::kIdxTokRing * 128 * sizeof(bf16)) / (1ull << 30);
  fprintf(stderr, "[hy4] runtime: family %s | max batch %d | chunk %d | context %lld | dfly %s (k=%d, batch=%s, tree=%s/%d) | sampler candidates %d | sparse KV %s (1M: %.4f GiB)\n",
          kFamily, opt_.max_batch, std::max(opt_.max_chunk, 64), (long long)opt_.max_ctx,
          eng_->mtp_on() ? "on" : "off", draft_limit_, mtp_batch_on_ ? "on" : "off",
          !tree_spec_on_ ? "off" : (tree_always_ ? "always" : "hybrid"), tree_budget_,
          opt_.sampler_cands, hy4_kv_fmt_name(fmt), sparse_1m);
}

Runtime::~Runtime() {
  if (eng_) cudaStreamSynchronize(eng_->stream());
  for (int s = 0; s < 2; ++s) {
    if (pen_copied_[s]) cudaEventDestroy(pen_copied_[s]);
    if (pen_pin_h_[s]) cudaFreeHost(pen_pin_h_[s]);
  }
  for (void* p : {(void*)cand_it_h_, (void*)next_h_, (void*)logits_pin_, (void*)mask_pen_pin_}) {
    if (p) cudaFreeHost(p);
  }
}

std::unique_ptr<Seq> Runtime::new_seq() const {
  auto s = std::make_unique<Seq>();
  eng_->init_seq(*s, opt_.max_ctx);
  return s;
}

void Runtime::reset_seq(Seq& s) const {
  eng_->reset_seq(s);
  s.generation = Seq::next_uid();
  s.engram_history.clear();
  s.mtp_hidden_valid = false;
  s.broken = false;
}

bool Runtime::rewind(Seq& s, size_t n) const {
  if (!eng_->rewind(s, (int64_t)n)) return false;
  s.generation = Seq::next_uid();
  s.mtp_hidden_valid = false;
  s.broken = false;
  return true;
}

void Runtime::quiesce_after_host_error() {
  row_pen_.clear();
  row_mask_.clear();
  for (auto& v : row_ctx_) v.clear();
  argmax_only_ = false;
  CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
}

void Runtime::ensure_vision() {
  if (!vision_ && has_vision()) {
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    while (fr < (1500ull << 20) && eng_->kv_reclaim_ && eng_->kv_reclaim_()) {
      CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    }
    if (fr < (1500ull << 20)) {
      store_.experts().shrink_cache((1500ull << 20) - fr);
    }
    const double t0 = hive::mono_ms();
    for (;;) {
      try {
        vision_ = std::make_unique<Hy4Vision>(model_.hy4());
        break;
      } catch (const DeviceOutOfMemory&) {
        if (eng_->reclaim_vram((256ull << 20))) continue;
        throw;
      }
    }
    fprintf(stderr, "[hy4] vision encoder loaded in %.0f ms\n", hive::mono_ms() - t0);
  }
}

// Session image layout:
//   [0]: pos_3d_d [pos * 12 B]
//   [1 .. 1 + 4*n_sparse - 1]: per sparse layer (sp_kv_c, sp_k_pe, sp_idx_tok, sp_idx_grp)
//   [.. + 2*n_swa]: per SWA layer (swa_kv_c, swa_k_pe — full 528-slot ring)
//   [.. + 1 (if h_last)]: h_last [3072 * 2 B]
void Runtime::save_image(const Seq& s, SeqImage& img, const SeqImage* base) const {
  const Hy4Config& c = model_.hy4().cfg();
  const size_t n_bufs = 1 + (size_t)c.n_sparse * 4 + (size_t)c.n_swa * 2 + (s.h_last.p ? 1 : 0);
  static const bool delta = [] { const char* v = getenv("HIVE_CKPT_DELTA"); return v && *v && strcmp(v, "0") != 0; }();
  if (!delta || !base || base == &img || base->generation != s.generation || base->pos > s.pos || base->kv_fmt != (uint32_t)s.kv_fmt ||
      base->bufs.size() != n_bufs || base->tokens.size() > s.tokens.size() ||
      !std::equal(base->tokens.begin(), base->tokens.end(), s.tokens.begin())) {
    base = nullptr;
  }

  CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  SeqImage out;
  out.kv_fmt = (uint32_t)s.kv_fmt;
  out.pos = s.pos;
  out.rope_delta = s.rope_delta;
  out.h_last_valid = s.h_last_valid;
  out.mtp_written = s.mtp_written;
  out.generation = s.generation;
  out.tokens = s.tokens;
  out.engram_history = s.engram_history;
  out.mtp_hidden_valid = s.mtp_hidden_valid;
  out.bufs.reserve(n_bufs);
  static uint64_t next_stamp = 0;  // engine thread only
  out.stamp = ++next_stamp;
  if (s.image_stamps.size() >= 256) s.image_stamps.erase(s.image_stamps.begin(), s.image_stamps.begin() + 128);
  s.image_stamps.emplace_back(out.stamp, s.pos);

  auto grab = [&](const auto& b, size_t bytes, size_t keep) {
    HostImageBuffer dst;
    size_t prefix = 0;
    if (base) {
      keep = std::min(keep, bytes);
      for (const auto& sg : base->bufs[out.bufs.size()].segments) {
        if (prefix >= keep) break;
        const size_t n = std::min(sg.n, keep - prefix);
        dst.segments.push_back({sg.data, n});
        prefix += n;
      }
    }
    if (bytes > prefix) {
      std::shared_ptr<uint8_t> p = hive::reaped_bytes(bytes - prefix);
      CUDA_CHECK(cudaMemcpy(p.get(), static_cast<const uint8_t*>(b.p) + prefix, bytes - prefix, cudaMemcpyDeviceToHost));
      dst.segments.push_back({std::move(p), bytes - prefix});
    }
    out.bufs.push_back(std::move(dst));
  };

  const size_t P = (size_t)s.pos;
  const size_t BP = base ? (size_t)base->pos : 0;
  const size_t pool = (size_t)c.index_kpool;

  grab(s.pos_3d_d, P * 3 * sizeof(int32_t), BP * 3 * sizeof(int32_t));
  for (int si = 0; si < c.n_sparse; ++si) {
    grab(s.sp_kv_c[si], P * hy4_kv_c_row_bytes(s.kv_fmt), BP * hy4_kv_c_row_bytes(s.kv_fmt));
    grab(s.sp_k_pe[si], P * c.qk_rope * 2, BP * c.qk_rope * 2);
    grab(s.sp_idx_tok[si], s.sp_idx_tok[si].n, 0);
    grab(s.sp_idx_grp[si], (P / pool) * hy4_idx_grp_row_bytes(s.kv_fmt), (BP / pool) * hy4_idx_grp_row_bytes(s.kv_fmt));
  }
  for (int wi = 0; wi < c.n_swa; ++wi) {
    grab(s.swa_kv_c[wi], s.swa_kv_c[wi].n, 0);
    grab(s.swa_k_pe[wi], s.swa_k_pe[wi].n, 0);
  }
  if (s.h_last.p) {
    grab(s.h_last, s.h_last.n, 0);
  }
  img = std::move(out);
}

void Runtime::load_image(Seq& s, const SeqImage& img) const {
  HIVE_CHECK(img.pos >= 0 && img.pos <= s.cap, "Hy4 image position outside sequence capacity");
  HIVE_CHECK(img.kv_fmt == (uint32_t)s.kv_fmt && s.kv_fmt == eng_->kv_fmt(), "Hy4 image KV format mismatch");
  const Hy4Config& c = model_.hy4().cfg();
  const size_t P = (size_t)img.pos;
  const size_t pool = (size_t)c.index_kpool;
  // Validate the entire layout before mapping or copying any sequence bytes.
  std::vector<size_t> sizes{P * 3 * sizeof(int32_t)};
  for (int si = 0; si < c.n_sparse; ++si) {
    sizes.push_back(P * hy4_kv_c_row_bytes(s.kv_fmt));
    sizes.push_back(P * c.qk_rope * sizeof(bf16));
    sizes.push_back(s.sp_idx_tok[si].n);
    sizes.push_back((P / pool) * hy4_idx_grp_row_bytes(s.kv_fmt));
  }
  for (int wi = 0; wi < c.n_swa; ++wi) {
    sizes.push_back(s.swa_kv_c[wi].n);
    sizes.push_back(s.swa_k_pe[wi].n);
  }
  if (s.h_last.p) sizes.push_back(s.h_last.n);
  HIVE_CHECK(img.bufs.size() == sizes.size(), "Hy4 image buffer count mismatch");
  for (size_t i = 0; i < sizes.size(); ++i)
    HIVE_CHECK(img.bufs[i].size() == sizes[i], "Hy4 image layout mismatch");
  eng_->kv_reserve(s, std::min<int64_t>(s.cap, img.pos + Hy4Engine::kKvSlack));
  // Rings-only restore: the sequence still holds every row of this very image (Hy4Seq::image_stamps — it was saved from or
  // loaded into this sequence and the position never moved back below it since; rows are written once per position and KV
  // is unmapped only by reset_seq). Since then only the rings (sliding-window KV, token keys) and h_last were overwritten,
  // so only those are copied; the append-only rows (3D positions, sparse latents and rotary keys, pooled group keys) stay.
  // The stamp, not the token sequence, is the identity: another picture with the same placeholder tokens rewrites rows
  // without changing a token. Production log 2026-12-03, reasoning turns restoring the prompt-end checkpoint with the full
  // copy: 98 ms at 45K tokens, 153 ms at 75K, 183 ms at 86K (about 5.2 KB per token from pageable memory).
  // HIVE_HY4_RESTORE_RINGS=0 always copies everything (read per call: hy4_check --restore-check toggles it).
  const char* rings_env = getenv("HIVE_HY4_RESTORE_RINGS");
  const bool held = img.stamp != 0 && std::find(s.image_stamps.begin(), s.image_stamps.end(),
                                                std::make_pair(img.stamp, (int64_t)img.pos)) != s.image_stamps.end();
  const bool rings_only = !(rings_env && strcmp(rings_env, "0") == 0) && held && !s.broken && s.generation == img.generation &&
                          s.pos >= img.pos && s.kv_mapped >= img.pos && s.tokens.size() >= img.tokens.size() &&
                          s.pos_3d_h.size() >= P && std::equal(img.tokens.begin(), img.tokens.end(), s.tokens.begin());
  size_t k = 0;
  auto put = [&](auto& b, size_t bytes, bool append_only = false) {
    HIVE_CHECK(k < img.bufs.size() && img.bufs[k].size() == bytes && bytes <= b.n, "Hy4 image layout mismatch");
    if (append_only && rings_only) { ++k; return; }
    size_t off = 0;
    for (const auto& sg : img.bufs[k].segments) {
      if (sg.n) CUDA_CHECK(cudaMemcpy(static_cast<uint8_t*>(b.p) + off, sg.data.get(), sg.n, cudaMemcpyHostToDevice));
      off += sg.n;
    }
    ++k;
  };

  put(s.pos_3d_d, P * 3 * sizeof(int32_t), true);
  for (int si = 0; si < c.n_sparse; ++si) {
    put(s.sp_kv_c[si], P * hy4_kv_c_row_bytes(s.kv_fmt), true);
    put(s.sp_k_pe[si], P * c.qk_rope * 2, true);
    put(s.sp_idx_tok[si], s.sp_idx_tok[si].n);
    put(s.sp_idx_grp[si], (P / pool) * hy4_idx_grp_row_bytes(s.kv_fmt), true);
    s.sp_grp_done[si] = img.pos / c.index_kpool;
  }
  for (int wi = 0; wi < c.n_swa; ++wi) {
    put(s.swa_kv_c[wi], s.swa_kv_c[wi].n);
    put(s.swa_k_pe[wi], s.swa_k_pe[wi].n);
  }
  if (s.h_last.p && k < img.bufs.size()) {
    put(s.h_last, s.h_last.n);
  }

  if (rings_only) {
    s.forget_images_above(img.pos);
  } else {
    s.image_stamps.clear();
    if (img.stamp) s.image_stamps.emplace_back(img.stamp, (int64_t)img.pos);
  }
  s.pos = img.pos;
  s.rope_delta = img.rope_delta;
  s.h_last_valid = img.h_last_valid;
  s.mtp_written = img.mtp_written;
  s.generation = img.generation;
  s.tokens = img.tokens;
  s.engram_history = img.engram_history;
  s.mtp_hidden_valid = img.mtp_hidden_valid;
  s.broken = false;
  s.pos_3d_h.resize(P);
  if (P > 0 && !rings_only) {
    CUDA_CHECK(cudaMemcpy(s.pos_3d_h.data(), s.pos_3d_d.p, P * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }
  std::fill(std::begin(s.dfly_last_topk_n), std::end(s.dfly_last_topk_n), 0);
  s.dfly_topk_pos = -1;
}

void Runtime::apply_penalties_dev(int M) {
  if (row_pen_.empty() || M <= 0) {
    row_pen_.clear();
    return;
  }
  const int V = model_.hy4().cfg().vocab;
  cudaStream_t st = eng_->stream();
  float* lg = eng_->logits_dev_mut();

  int32_t base_total = 0;
  const bool has_base = (!row_pen_.base_ids.empty() && !row_pen_.seqs.empty());
  if (has_base) {
    pen_offs_h_.assign((size_t)M + 1, 0);
    for (const auto& sq : row_pen_.seqs) {
      const int b = std::max(0, sq.row_begin);
      const int e = std::min(M, sq.row_end);
      if (b < e && sq.count > 0) {
        for (int r = b; r < e; ++r) pen_offs_h_[(size_t)r + 1] += sq.count;
      }
    }
    for (int r = 0; r < M; ++r) pen_offs_h_[(size_t)r + 1] += pen_offs_h_[(size_t)r];
    base_total = pen_offs_h_[(size_t)M];
  }

  int32_t extra_total = 0;
  if (!row_pen_.extra_rows.empty()) {
    for (size_t i = 0; i < row_pen_.extra_rows.size(); ++i) {
      const int r = row_pen_.extra_rows[i];
      if (r >= 0 && r < M) ++extra_total;
    }
  }

  if (base_total == 0 && extra_total == 0) {
    row_pen_.clear();
    return;
  }

  auto up4 = [](size_t n) { return (n + 3u) & ~size_t(3u); };
  const size_t off_words = up4((size_t)M + 1);
  const size_t base_words = base_total > 0 ? (off_words + up4((size_t)base_total) + up4((size_t)base_total)) : 0;
  const size_t extra_words = extra_total > 0 ? (off_words + up4((size_t)extra_total) + up4((size_t)extra_total)) : 0;
  const size_t total_words = base_words + extra_words;

  const int slot = pen_slot_;
  pen_slot_ ^= 1;
  CUDA_CHECK(cudaEventSynchronize(pen_copied_[slot]));
  if (total_words > pen_pin_cap_words_[slot]) {
    if (pen_pin_h_[slot]) cudaFreeHost(pen_pin_h_[slot]);
    pen_pin_cap_words_[slot] = std::max(total_words, pen_pin_cap_words_[slot] * 2);
    pen_pin_h_[slot] = pinned<uint32_t>(pen_pin_cap_words_[slot]);
  }
  const size_t total_bytes = total_words * sizeof(uint32_t);
  if (pen_ids_d_.n < total_bytes) eng_->alloc_dev(pen_ids_d_, total_bytes);

  uint32_t* h_slab = pen_pin_h_[slot];
  if (base_total > 0) {
    // pen_offs_h_ already holds base prefix sums [0 .. M].
    std::memcpy(h_slab, pen_offs_h_.data(), ((size_t)M + 1) * sizeof(int32_t));
    int32_t* h_ids = reinterpret_cast<int32_t*>(h_slab + off_words);
    float* h_vals = reinterpret_cast<float*>(h_slab + off_words + up4((size_t)base_total));
    pen_cur_h_.assign(pen_offs_h_.begin(), pen_offs_h_.begin() + M);
    for (const auto& sq : row_pen_.seqs) {
      const int b = std::max(0, sq.row_begin);
      const int e = std::min(M, sq.row_end);
      if (b >= e || sq.count <= 0) continue;
      const int32_t* src_ids = row_pen_.base_ids.data() + sq.off;
      const float* src_vals = row_pen_.base_deltas.data() + sq.off;
      for (int r = b; r < e; ++r) {
        const int32_t dst = pen_cur_h_[(size_t)r];
        std::memcpy(h_ids + dst, src_ids, (size_t)sq.count * sizeof(int32_t));
        std::memcpy(h_vals + dst, src_vals, (size_t)sq.count * sizeof(float));
        pen_cur_h_[(size_t)r] = dst + sq.count;
      }
    }
  }

  if (extra_total > 0) {
    uint32_t* h_ext = h_slab + base_words;
    pen_offs_h_.assign((size_t)M + 1, 0);
    for (size_t i = 0; i < row_pen_.extra_rows.size(); ++i) {
      const int r = row_pen_.extra_rows[i];
      if (r >= 0 && r < M) ++pen_offs_h_[(size_t)r + 1];
    }
    for (int r = 0; r < M; ++r) pen_offs_h_[(size_t)r + 1] += pen_offs_h_[(size_t)r];
    std::memcpy(h_ext, pen_offs_h_.data(), ((size_t)M + 1) * sizeof(int32_t));
    int32_t* h_ids = reinterpret_cast<int32_t*>(h_ext + off_words);
    float* h_vals = reinterpret_cast<float*>(h_ext + off_words + up4((size_t)extra_total));
    pen_cur_h_.assign(pen_offs_h_.begin(), pen_offs_h_.begin() + M);
    for (size_t i = 0; i < row_pen_.extra_rows.size(); ++i) {
      const int r = row_pen_.extra_rows[i];
      if (r >= 0 && r < M) {
        const int32_t dst = pen_cur_h_[(size_t)r]++;
        h_ids[dst] = row_pen_.extra_toks[i];
        h_vals[dst] = row_pen_.extra_deltas[i];
      }
    }
  }

  // Upload all CSR arrays (both base and extra when present) in one single async pinned H2D DMA!
  CUDA_CHECK(cudaMemcpyAsync(pen_ids_d_.p, h_slab, total_bytes, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaEventRecord(pen_copied_[slot], st));

  uint32_t* d_slab = pen_ids_d_.as<uint32_t>();
  if (base_total > 0) {
    const int32_t* d_offs = reinterpret_cast<const int32_t*>(d_slab);
    const int32_t* d_ids = reinterpret_cast<const int32_t*>(d_slab + off_words);
    const float* d_vals = reinterpret_cast<const float*>(d_slab + off_words + up4((size_t)base_total));
    hy4_apply_penalties(lg, M, V, d_offs, d_ids, d_vals, st);
  }
  if (extra_total > 0) {
    uint32_t* d_ext = d_slab + base_words;
    const int32_t* d_offs = reinterpret_cast<const int32_t*>(d_ext);
    const int32_t* d_ids = reinterpret_cast<const int32_t*>(d_ext + off_words);
    const float* d_vals = reinterpret_cast<const float*>(d_ext + off_words + up4((size_t)extra_total));
    hy4_apply_penalties(lg, M, V, d_offs, d_ids, d_vals, st);
  }
  row_pen_.clear();
}

void Runtime::apply_mask_dev(int M) {
  if (!mask_ids_h_.empty() && M > 0) {
    constexpr int kSlots = 1 + hive::tmask::kCtxLists;
    uint32_t active_mask = 0u;
    auto check_v = [&](const std::vector<float>& v, size_t n_ids) -> bool {
      if (n_ids == 0 || v.empty()) return false;
      const int hi = std::min(M, (int)v.size());
      for (int r = 0; r < hi; ++r) if (v[r] > 0.f) return true;
      return false;
    };
    if (check_v(row_mask_, mask_ids_h_.size())) active_mask |= 1u;
    for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
      if (check_v(row_ctx_[k], cond_host_[k].size())) active_mask |= (1u << (1 + k));
    }
    if (active_mask != 0u) {
      const size_t cnt = (size_t)kSlots * M;
      const size_t fb = cnt * sizeof(float);
      cudaStream_t st = eng_->stream();
      const int V = model_.hy4().cfg().vocab;
      float* lg = eng_->logits_dev_mut();
      if (mask_packed_n_ > 0 && mask_pen_pin_ != nullptr && cnt <= mask_pen_shadow_.size()) {
        std::fill_n(mask_pen_pin_, cnt, 0.f);
        for (int r = 0; r < M && r < (int)row_mask_.size(); ++r) {
          mask_pen_pin_[r] = row_mask_[r] > 0.f ? row_mask_[r] : 0.f;
        }
        for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
          float* dst = mask_pen_pin_ + (size_t)(1 + k) * M;
          for (int r = 0; r < M && r < (int)row_ctx_[k].size(); ++r) {
            dst[r] = row_ctx_[k][r] > 0.f ? row_ctx_[k][r] : 0.f;
          }
        }
        if (mask_pen_d_.n < fb) eng_->alloc_dev(mask_pen_d_, std::max(fb, mask_pen_shadow_.size() * sizeof(float)));
        if (std::memcmp(mask_pen_shadow_.data(), mask_pen_pin_, fb) != 0) {
          std::memcpy(mask_pen_shadow_.data(), mask_pen_pin_, fb);
          CUDA_CHECK(cudaMemcpyAsync(mask_pen_d_.p, mask_pen_pin_, fb, cudaMemcpyHostToDevice, st));
        }
        hy4_mask_logits_packed(lg, M, V, mask_pen_d_.as<float>(), mask_packed_d_.as<uint32_t>(),
                               mask_packed_n_, active_mask, st);
      } else {
        std::vector<float> flat(cnt, 0.f);
        for (int r = 0; r < M && r < (int)row_mask_.size(); ++r) flat[r] = row_mask_[r] > 0.f ? row_mask_[r] : 0.f;
        for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
          for (int r = 0; r < M && r < (int)row_ctx_[k].size(); ++r) {
            flat[(size_t)(1 + k) * M + r] = row_ctx_[k][r] > 0.f ? row_ctx_[k][r] : 0.f;
          }
        }
        if (mask_pen_d_.n < fb) eng_->alloc_dev(mask_pen_d_, std::max(fb, (size_t)rows_cap_ * kSlots * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(mask_pen_d_.p, flat.data(), fb, cudaMemcpyHostToDevice, st));
        const float* pd = mask_pen_d_.as<float>();
        if (active_mask & 1u) hy4_mask_logits(lg, M, V, pd, mask_ids_d_.as<int32_t>(), (int)mask_ids_h_.size(), st);
        for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
          if (active_mask & (1u << (1 + k))) {
            hy4_mask_logits(lg, M, V, pd + (size_t)(1 + k) * M, cond_ids_d_[k].as<int32_t>(), (int)cond_host_[k].size(), st);
          }
        }
      }
    }
  }
  row_mask_.clear();
  for (auto& v : row_ctx_) v.clear();
}

void Runtime::cands_dev(int M, bool argmax_only) {
  HIVE_CHECK(M > 0 && M <= rows_cap_, "Hy4 candidate row count out of range");
  argmax_only_ = argmax_only;
  const int NC = opt_.sampler_cands;
  const int V = model_.hy4().cfg().vocab;
  cudaStream_t st = eng_->stream();
  apply_penalties_dev(M);
  apply_mask_dev(M);

  const float* lg = eng_->logits_dev();
  const bool full = (NC > 0) && !argmax_only_;
  const size_t count = (size_t)M * std::max(1, NC);
  int32_t* next = cand_results_.as<int32_t>();
  float* mx = reinterpret_cast<float*>(next + M);
  float* sum = mx + M;
  int32_t* idx = next + 3 * M;
  float* val = reinterpret_cast<float*>(idx + count);
  int32_t* fallback = idx + 2 * count;

  cand_max_h_ = reinterpret_cast<float*>(next_h_ + M);
  cand_sum_h_ = cand_max_h_ + M;
  cand_idx_h_ = next_h_ + 3 * M;
  cand_val_h_ = reinterpret_cast<float*>(cand_idx_h_ + count);

  if (full && std::memcmp(cand_it_shadow_.data(), cand_it_h_, (size_t)M * sizeof(float)) != 0) {
    std::memcpy(cand_it_shadow_.data(), cand_it_h_, (size_t)M * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(cand_it_dev_.p, cand_it_h_, (size_t)M * sizeof(float), cudaMemcpyHostToDevice, st));
  }

  static const bool fast = !(getenv("HIVE_CANDS_FAST") && strcmp(getenv("HIVE_CANDS_FAST"), "0") == 0);
  const bool fused = fast && V >= 4096 && NC <= 2048;
  const size_t words = 3 * (size_t)M + 2 * count;
  auto select_fallback = [&] {
    k::topk_select_rows_t_ws(lg, M, nullptr, V, NC, V, idx, NC, cand_ws_.p, cand_ws_.n, st);
    k::gather_vals(lg, idx, M, NC, V, val, st);
  };
  if (fused) {
    k::sample_cands_fast(lg, M, V, NC, cand_it_d_, argmax_only_, cand_ws_.p, cand_ws_.n,
                         next, mx, sum, idx, val, fallback, st);
  } else {
    k::argmax_rows(lg, M, V, next, st);
    if (full) {
      k::row_max_sumexp(lg, M, V, cand_it_d_, mx, sum, st);
      select_fallback();
    }
  }
  const size_t copy_words = full ? (words + (size_t)fused) : (size_t)M;
  CUDA_CHECK(cudaMemcpyAsync(next_h_, next, copy_words * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (fused && full && next_h_[words] != 0) {
    select_fallback();
    CUDA_CHECK(cudaMemcpyAsync(cand_idx_h_, idx, 2 * count * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

float* Runtime::verify_row(int row) {
  HIVE_CHECK(row >= 0 && row < rows_cap_, "Hy4 verify_row out of range");
  const int V = model_.hy4().cfg().vocab;
  float* dst = logits_pin_ + (size_t)row * V;
  CUDA_CHECK(cudaMemcpyAsync(dst, eng_->logits_dev() + (size_t)row * V,
                             (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, eng_->stream()));
  CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  return dst;
}

void Runtime::stats_delta(ForwardStats* st, const Hy4CacheStats& before) const {
  if (!st) return;
  const Hy4CacheStats& now = store_.experts().stats();
  st->n_routed += (int)(now.routed - before.routed);
  st->n_hit += (int)(now.hit - before.hit);
  st->n_cpu += (int)(now.cpu - before.cpu);
  st->n_streamed += (int)(now.streamed - before.streamed);
  st->n_promoted += (int)(now.promoted - before.promoted);
  st->ms_cpu_span += now.ms_cpu - before.ms_cpu;
}

void Runtime::layer_yield_point() {
  if (!ly_.on() || ly_.depth >= ly_.h.max_depth) return;
  ly_.floor = rows_cap_;
  ly_.cap = eng_->yield_rows_cap();
  ly::yield_point(
      ly_,
      [&](int) {
        CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
        eng_->yield_enter();
        return true;
      },
      [&](int) {
        cudaStreamSynchronize(eng_->stream());
        eng_->yield_leave();
      },
      [] { return hive::mono_ms(); });
}

int32_t Runtime::forward(Seq& seq, const int32_t* ids, int M, const std::vector<ImageInput>* images,
                         std::vector<float>* logits_out, ForwardStats* stats, bool upper_needed) {
  const double t0 = hive::mono_ms();
  const Hy4CacheStats before = store_.experts().stats();
  store_.experts().reset_row_stats();

  std::vector<Hy4ImageSpan> spans;
  std::vector<DevBuf> host_patch_bufs;
  if (images && !images->empty()) {
    ensure_vision();
    spans.reserve(images->size());
    host_patch_bufs.reserve(images->size());
    for (const auto& im : *images) {
      const bf16* pdev = im.patches_dev;
      if (!pdev && im.patches_host && im.patch_bytes > 0) {
        DevBuf buf;
        eng_->alloc_dev(buf, im.patch_bytes);
        CUDA_CHECK(cudaMemcpyAsync(buf.p, im.patches_host, im.patch_bytes, cudaMemcpyHostToDevice, eng_->stream()));
        pdev = buf.as<bf16>();
        host_patch_bufs.push_back(std::move(buf));
      }
      spans.push_back({im.start, im.n_vit_h, im.n_vit_w, pdev});
    }
  }

  const bool allow_yield = ly_.on() && ly_.depth == 0 && (M >= opt_.prefill_threshold || (ly_small_ && M > 8));
  auto on_layer = [&](int l, int nl) {
    ly_progress_ = (double)(l + 1) / std::max(1, nl);
    progress_point();
    if (allow_yield) layer_yield_point();
  };

  eng_->prefill(seq, ids, M, spans.empty() ? nullptr : &spans, vision_.get(), upper_needed, on_layer);
  seq.mtp_hidden_valid = seq.h_last_valid && eng_->mtp_on();
  since_prefill_ = 0;

  int32_t next_id = 0;
  if (upper_needed) {
    cands_dev(1);
    next_id = next_h_[0];
    if (logits_out) {
      const int V = model_.hy4().cfg().vocab;
      logits_out->resize(V);
      CUDA_CHECK(cudaMemcpy(logits_out->data(), eng_->logits_dev(), (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
    }
  } else {
    CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  }

  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  return next_id;
}

void Runtime::forward_batch(std::vector<Seq*>& seqs, const int32_t* ids, std::vector<int32_t>& next,
                            std::vector<std::vector<float>>* logits_out, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const Hy4CacheStats before = store_.experts().stats();
  store_.experts().reset_row_stats();
  const int B = (int)seqs.size();
  base_seqs_.resize((size_t)B);
  for (int i = 0; i < B; ++i) base_seqs_[(size_t)i] = seqs[(size_t)i];

  const bool full_cands = batch_full_cands_;
  batch_full_cands_ = false;
  eng_->decode_batch(base_seqs_, ids);
  for (Seq* s : seqs) s->mtp_hidden_valid = s->h_last_valid && eng_->mtp_on();
  ++since_prefill_;

  cands_dev(B, logits_out == nullptr && !full_cands);
  next.resize(B);
  for (int i = 0; i < B; ++i) next[i] = next_h_[i];
  if (logits_out) {
    const int V = model_.hy4().cfg().vocab;
    logits_out->resize(B);
    CUDA_CHECK(cudaMemcpy(logits_pin_, eng_->logits_dev(), (size_t)B * V * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < B; ++i) {
      (*logits_out)[i].assign(logits_pin_ + (size_t)i * V, logits_pin_ + (size_t)(i + 1) * V);
    }
  }

  stats_delta(stats, before);
  if (stats) {
    stats->ms_total = hive::mono_ms() - t0;
    stats->row_hit.resize(B);
    stats->row_cpu.resize(B);
    stats->row_dma.assign(B, 0);
    for (int i = 0; i < B; ++i) {
      stats->row_hit[i] = store_.experts().row_hit(i);
      stats->row_cpu[i] = store_.experts().row_cpu(i);
    }
  }
}

void Runtime::forward_multi(std::vector<PrefillPart>& parts, ForwardStats* stats) {
  for (auto& p : parts) {
    p.next = forward(*p.seq, p.ids, p.M, nullptr, p.logits_out, stats, p.upper_needed);
  }
}

void Runtime::mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                        const DraftSampling* sd, std::vector<hive::spec::Dist>* qd) {
  const double t0 = hive::mono_ms();
  eng_->dfly_draft(seq, tok, draft_limit_, drafts, conf, sd, qd);
  if (stats) stats->ms_total = hive::mono_ms() - t0;
}

int Runtime::mtp_draft_stage(Seq& seq, int32_t tok, int k0, int k1, std::vector<int32_t>& drafts, std::vector<float>& conf,
                             ForwardStats* stats, const DraftSampling* sd, std::vector<hive::spec::Dist>* qd) {
  const double t0 = hive::mono_ms();
  const int n = eng_->dfly_draft_stage(seq, tok, k0, k1, draft_limit_, drafts, conf, sd, qd);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  return n;
}

void Runtime::mtp_draft_batch(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                              std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const_base_seqs_.resize(seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) const_base_seqs_[i] = seqs[i];
  eng_->dfly_draft_batch(const_base_seqs_, toks, draft_limit_, drafts, conf);
  if (stats) stats->ms_total = hive::mono_ms() - t0;
}

void Runtime::mtp_draft_batch_sampled(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                                      const std::vector<DraftSampling>& sd,
                                      std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                                      std::vector<std::vector<hive::spec::Dist>>& qd, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const_base_seqs_.resize(seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) const_base_seqs_[i] = seqs[i];
  eng_->dfly_draft_batch_sampled(const_base_seqs_, toks, draft_limit_, sd, drafts, conf, qd);
  if (stats) stats->ms_total = hive::mono_ms() - t0;
}

void Runtime::copy_verify_logits(int rows, std::vector<float>& out) {
  verify_view_size_ = 0;
  if (!verify_logits_) { out.clear(); return; }
  const size_t n = (size_t)rows * model_.hy4().cfg().vocab;
  if (verify_view_) {
    out.clear();
    CUDA_CHECK(cudaMemcpy(logits_pin_, eng_->logits_dev(), n * sizeof(float), cudaMemcpyDeviceToHost));
    verify_view_size_ = n;
  } else {
    out.resize(n);
    CUDA_CHECK(cudaMemcpy(out.data(), eng_->logits_dev(), n * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

std::span<float> Runtime::forward_verify_batch_view(std::vector<VerifyPart>& parts, ForwardStats* stats) {
  struct ViewScope {
    bool& flag;
    explicit ViewScope(bool& f) : flag(f) { flag = true; }
    ~ViewScope() { flag = false; }
  } scope(verify_view_);
  verify_view_size_ = 0;
  forward_verify_batch(parts, verify_unused_logits_, stats);
  return {logits_pin_, verify_view_size_};
}

std::span<float> Runtime::forward_verify_view(Seq& seq, const int32_t* ids, int M, ForwardStats* stats) {
  struct ViewScope {
    bool& flag;
    explicit ViewScope(bool& f) : flag(f) { flag = true; }
    ~ViewScope() { flag = false; }
  } scope(verify_view_);
  verify_view_size_ = 0;
  forward_verify(seq, ids, M, verify_unused_logits_, stats);
  return {logits_pin_, verify_view_size_};
}

void Runtime::forward_verify(Seq& seq, const int32_t* ids, int M, std::vector<float>& logits_rows, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const Hy4CacheStats before = store_.experts().stats();
  store_.experts().reset_row_stats();

  if (since_prefill_ < kWarmSteps) ++warm_samples_;
  eng_->verify(seq, ids, M);
  ++since_prefill_;

  cands_dev(M, !verify_full_cands_);
  copy_verify_logits(M, logits_rows);

  stats_delta(stats, before);
  if (stats) stats->ms_total = hive::mono_ms() - t0;
}

void Runtime::rollback(Seq& seq, int n_keep) {
  eng_->rollback(seq, n_keep);
  seq.mtp_hidden_valid = seq.h_last_valid && eng_->mtp_on();
}

void Runtime::forward_verify_batch(std::vector<VerifyPart>& parts, std::vector<float>& logits_rows, ForwardStats* stats) {
  if (parts.size() == 1) {
    last_vb_seqs_.assign(1, parts[0].seq);
    forward_verify(*parts[0].seq, parts[0].ids, parts[0].M, logits_rows, stats);
    return;
  }
  const double t0 = hive::mono_ms();
  const Hy4CacheStats before = store_.experts().stats();
  store_.experts().reset_row_stats();

  verify_eparts_.resize(parts.size());
  last_vb_seqs_.resize(parts.size());
  int R = 0;
  for (size_t i = 0; i < parts.size(); ++i) {
    verify_eparts_[i] = {parts[i].seq, parts[i].ids, parts[i].M};
    last_vb_seqs_[i] = parts[i].seq;
    R += parts[i].M;
  }

  if (since_prefill_ < kWarmSteps) ++warm_samples_;
  eng_->verify_batch(verify_eparts_);
  ++since_prefill_;

  cands_dev(R, !verify_full_cands_);
  copy_verify_logits(R, logits_rows);

  stats_delta(stats, before);
  if (stats) {
    stats->ms_total = hive::mono_ms() - t0;
    stats->row_hit.resize(R);
    stats->row_cpu.resize(R);
    stats->row_dma.assign(R, 0);
    for (int r = 0; r < R; ++r) {
      stats->row_hit[r] = store_.experts().row_hit(r);
      stats->row_cpu[r] = store_.experts().row_cpu(r);
    }
  }
}

void Runtime::rollback_batch(const std::vector<int>& n_keep) {
  if (last_vb_seqs_.size() == 1) {
    rollback(*last_vb_seqs_[0], n_keep[0]);
    return;
  }
  eng_->rollback_batch(n_keep);
  for (Seq* s : last_vb_seqs_) {
    s->mtp_hidden_valid = s->h_last_valid && eng_->mtp_on();
  }
}

bool Runtime::mtp_draft_tree(Seq& seq, int32_t tok, const std::vector<int32_t>* sfx, int budget, int max_depth,
                             float temp, std::mt19937_64* rng, hive::tree::DraftTree& tree, ForwardStats* stats,
                             const hive::tree::TreeBuildOpts* opts) {
  if (!tree_always_ && (!sfx || (int)sfx->size() < 2)) {
    return false;
  }
  const double t0 = hive::mono_ms();
  const int k = std::min(max_depth, draft_limit_);
  const bool ok = eng_->dfly_draft_tree(seq, tok, sfx, budget, k, temp, rng, tree, opts);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  return ok;
}

void Runtime::forward_verify_tree(Seq& seq, const hive::tree::DraftTree& tree,
                                  std::vector<float>& logits_rows, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const Hy4CacheStats before = store_.experts().stats();
  store_.experts().reset_row_stats();
  const int B = tree.size();

  if (since_prefill_ < kWarmSteps) ++warm_samples_;
  eng_->verify_tree(seq, tree);
  ++since_prefill_;

  cands_dev(B, !verify_full_cands_);
  copy_verify_logits(B, logits_rows);

  stats_delta(stats, before);
  if (stats) {
    stats->ms_total += hive::mono_ms() - t0;
    stats->row_hit.resize(B);
    stats->row_cpu.resize(B);
    stats->row_dma.assign(B, 0);
    for (int r = 0; r < B; ++r) {
      stats->row_hit[r] = store_.experts().row_hit(r);
      stats->row_cpu[r] = store_.experts().row_cpu(r);
    }
  }
}

void Runtime::commit_tree(Seq& seq, const hive::tree::DraftTree& tree, const std::vector<int16_t>& acc_nodes) {
  eng_->commit_tree(seq, tree, acc_nodes);
  seq.mtp_hidden_valid = seq.h_last_valid && eng_->mtp_on();
}

}  // namespace hive::hy4::fam
