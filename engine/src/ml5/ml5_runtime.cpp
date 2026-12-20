// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// hived daemon runtime wrapper for Mistral Large 5 (`hive::ml5::fam`).
#include "hive/ml5/hived_family.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "hive/clock.h"
#include "hive/image_reaper.h"
#include "hive/ml5/ml5_kernels.h"
#include "hive/model_kernels.h"

namespace hive::ml5::fam {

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
Model::Model(const std::string& ckpt, int max_layer, int64_t /*max_ctx*/) {
  m_ = std::make_unique<Ml5Model>(ckpt, max_layer);
  const bool load_mtp_env = !(getenv("HIVE_ML5_MTP_K") && strcmp(getenv("HIVE_ML5_MTP_K"), "0") == 0);
  if (load_mtp_env) m_->load_mtp();
  const Ml5Config& c = m_->cfg();
  cfg_.vocab = c.vocab_size;
  cfg_.n_layers = (int)m_->blocks().size();
  // Max Pixtral merged tokens for 1540x1540: (110/2)*(110/2 + 1) = 3080
  cfg_.vision_max_tokens = 3200;
  cfg_.vision_downsample = c.vis_spatial_merge_size;
  cfg_.window = c.dsa_topk;
  cfg_.ml5 = m_.get();
  ckpt_ref_ = CkptRef(m_.get());
}

ExpertStore::ExpertStore(const Config& c, int, size_t cache_bytes, int cpu_threads, int, bool defer_slots)
    : model_(c.ml5), threads_(std::max(1, cpu_threads)) {
  HIVE_CHECK(c.ml5, "ML5 store without a model");
  x_ = std::make_unique<Ml5Experts>(*c.ml5, 0, threads_, 16);
  lay_.total = x_->layout().total;
  if (!defer_slots && cache_bytes > 0) x_->alloc_cache(cache_bytes);
}

void ExpertStore::ensure_loaded() {
  if (loaded_) return;
  x_->load_all(std::max(16, threads_));
  loaded_ = true;
}

ExpertStore::CacheStats ExpertStore::cache_stats() const {
  CacheStats s;
  s.resident = s.unique = x_->n_resident();
  const Ml5CacheStats& g = x_->stats();
  s.promotions = g.promoted;
  s.commits = g.promoted;
  s.evictions = g.evicted;
  s.h2d_records = g.promoted + g.streamed;
  return s;
}

// ---- Runtime ----
Runtime::Runtime(Model& model, ExpertStore& store, const void*, const RuntimeOptions& opt)
    : model_(model), store_(store), opt_(opt) {
  opt_.max_batch = std::max(1, std::min(opt_.max_batch, 8));
  store_.ensure_loaded();
  const bool mtp_env = !(getenv("HIVE_ML5_MTP_K") && strcmp(getenv("HIVE_ML5_MTP_K"), "0") == 0);
  eng_ = std::make_unique<Ml5Engine>(model_.ml5(), store_.experts(),
                                     std::max<int64_t>(opt_.max_ctx, 4096),
                                     opt_.max_batch, std::max(opt_.max_chunk, 256),
                                     opt_.mtp && mtp_env);
  rows_cap_ = std::max(opt_.max_batch, eng_->mtp_on() ? 32 : 1);
  draft_limit_ = eng_->mtp_k();
  batch_draft_k_ = std::min(3, eng_->mtp_k());
  const char* bk = getenv("HIVE_ML5_MTP_BATCH_K");
  if (bk && *bk) {
    batch_draft_k_ = std::max(1, std::min(atoi(bk), eng_->mtp_k()));
  }

  const int NC = std::max(1, opt_.sampler_cands);
  cand_it_h_ = pinned<float>(rows_cap_);
  for (int i = 0; i < rows_cap_; ++i) cand_it_h_[i] = 1.f;
  cand_it_shadow_.assign(rows_cap_, 1.f);
  cand_it_dev_.alloc((size_t)rows_cap_ * sizeof(float));
  CUDA_CHECK(cudaMemcpy(cand_it_dev_.p, cand_it_h_, (size_t)rows_cap_ * sizeof(float), cudaMemcpyHostToDevice));
  cand_it_d_ = cand_it_dev_.as<float>();
  const size_t words = (size_t)rows_cap_ * (3 + 2 * (size_t)NC) + 1;
  next_h_ = pinned<int32_t>(words);
  cand_results_.alloc(words * sizeof(int32_t));
  cand_ws_.alloc(std::max(k::sample_cands_ws_bytes(rows_cap_), k::topk_select_ws_bytes(rows_cap_)));
  logits_pin_ = pinned<float>((size_t)rows_cap_ * model_.ml5().cfg().vocab_size);

  // Answer-span language-mixing filter (hive/token_mask.h; tools/build_cjk_mask.py --family ml5).
  const int V = model_.ml5().cfg().vocab_size;
  const size_t flag_cap = (size_t)std::max(rows_cap_, 64);
  if (const char* tm = getenv("HIVE_ML5_TOKEN_MASK"); tm && *tm && strcmp(tm, "0") != 0) {
    if (FILE* f = fopen(tm, "rb")) {
      int32_t v;
      while (fread(&v, 4, 1, f) == 1) {
        if (v >= 0 && v < V) mask_ids_h_.push_back(v);
      }
      fclose(f);
    }
    std::sort(mask_ids_h_.begin(), mask_ids_h_.end());
    mask_ids_h_.erase(std::unique(mask_ids_h_.begin(), mask_ids_h_.end()), mask_ids_h_.end());
    if (!mask_ids_h_.empty()) {
      mask_ids_d_.alloc(mask_ids_h_.size() * sizeof(int32_t));
      CUDA_CHECK(cudaMemcpy(mask_ids_d_.p, mask_ids_h_.data(), mask_ids_d_.n, cudaMemcpyHostToDevice));
      mask_flags_h_ = pinned_mapped<float>(flag_cap, &mask_flags_d_);
      std::memset(mask_flags_h_, 0, flag_cap * sizeof(float));
    }
    fprintf(stderr, "[ml5] answer-span token filter: %zu tokens listed (%s)%s\n", mask_ids_h_.size(), tm,
            mask_ids_h_.empty() ? " -- none usable, requests asking for it are served unfiltered" : "");
    const char* cx = getenv("HIVE_ML5_TOKEN_CTX");
    if (mask_flags_h_ && cx && *cx && strcmp(cx, "0") != 0) {
      if (FILE* f = fopen(cx, "rb")) {
        ctx_host_.assign((size_t)V, 0);
        const size_t got = fread(ctx_host_.data(), 1, ctx_host_.size(), f);
        fclose(f);
        if (got == 0) ctx_host_.clear();
      }
      static const char* const envs[3] = {"HIVE_ML5_TOKEN_MASK_KOR", "HIVE_ML5_TOKEN_MASK_GLUE", "HIVE_ML5_TOKEN_MASK_ENG"};
      if (const char* e = getenv("HIVE_ML5_TOKEN_ENG_SHIFT"); e && *e) {
        const float v = (float)atof(e);
        eng_cap_ = v > 0.f && std::isfinite(v) ? v : 0.f;
      }
      if (const char* e = getenv("HIVE_ML5_TOKEN_PARA_SHIFT"); e && *e) {
        const float v = (float)atof(e);
        para_cap_ = v > 0.f && std::isfinite(v) ? v : 0.f;
      }
      for (int k = 0; k < 3 && !ctx_host_.empty(); ++k) {
        const char* fn = getenv(envs[k]);
        if (!(fn && *fn && strcmp(fn, "0") != 0)) continue;
        std::vector<int32_t> raw;
        if (FILE* f = fopen(fn, "rb")) {
          int32_t x;
          while (fread(&x, 4, 1, f) == 1) {
            if (x >= 0 && x < V) raw.push_back(x);
          }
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
        const auto& v = cond_host_[k];
        if (v.empty()) continue;
        cond_ids_d_[k].alloc(v.size() * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpy(cond_ids_d_[k].p, v.data(), cond_ids_d_[k].n, cudaMemcpyHostToDevice));
        cond_flags_h_[k] = pinned_mapped<float>(flag_cap, &cond_flags_d_[k]);
        std::memset(cond_flags_h_[k], 0, flag_cap * sizeof(float));
      }
      bool any_cond = false;
      for (int k = 0; k < hive::tmask::kCtxLists; ++k) any_cond = any_cond || !cond_host_[k].empty();
      if (!any_cond) ctx_host_.clear();
      fprintf(stderr, "[ml5] answer-span token filter, context lists: %zu ideographs in Korean context | %zu other-script | %zu right after Hangul | %zu Latin words after Korean text (shift cap %g) (class table %s%s)\n",
              cond_host_[0].size(), cond_host_[3].size(), cond_host_[1].size(), cond_host_[2].size(), (double)token_eng_cap(), cx,
              ctx_host_.empty() ? " -- not usable" : "");
    }
  }

  const char* vl_env = getenv("HIVE_VISION_LAZY");
  const bool vision_eager = !opt_.vision_lazy || (vl_env && *vl_env && atoi(vl_env) == 0);
  if (vision_eager && has_vision()) ensure_vision();

  fprintf(stderr, "[ml5] runtime: family %s | dim %d | blocks %d (%d GDP, %d DSA, %d MoE) | ctx %lld | mtp %s (k=%d, batch_k=%d, batch_rows=%d)\n",
          kFamily, model_.ml5().cfg().dim, (int)model_.ml5().blocks().size(),
          model_.ml5().cfg().n_gdp, model_.ml5().cfg().n_dsa, model_.ml5().cfg().n_moe,
          (long long)opt_.max_ctx, eng_->mtp_on() ? "on" : "off", draft_limit_, batch_draft_k_, mtp_batch_rows());
}

Runtime::~Runtime() {
  if (ckpt_thr_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(ckpt_mu_);
      ckpt_stop_ = true;
    }
    ckpt_cv_.notify_all();
    ckpt_thr_.join();
  }
  for (int i = 0; i < 2; ++i) {
    if (cstage_[i]) { cudaFreeHost(cstage_[i]); cstage_[i] = nullptr; }
    if (cstage_ev_[i]) { cudaEventDestroy(cstage_ev_[i]); cstage_ev_[i] = nullptr; }
  }
  if (ckpt_st_) { cudaStreamDestroy(ckpt_st_); ckpt_st_ = nullptr; }
  if (stage_buf_) { cudaFreeHost(stage_buf_); stage_buf_ = nullptr; }
  if (eng_) cudaStreamSynchronize(eng_->stream());
  for (void* p : {(void*)cand_it_h_, (void*)next_h_, (void*)logits_pin_, (void*)mask_flags_h_}) {
    if (p) cudaFreeHost(p);
  }
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
    if (cond_flags_h_[k]) cudaFreeHost(cond_flags_h_[k]);
  }
}

void Runtime::stage_d2h(void* dst, const void* src, size_t n) const {
  if (n == 0) return;
  constexpr size_t kChunk = (size_t)16 << 20;
  if (!stage_buf_) {
    stage_cap_ = kChunk;
    CUDA_CHECK(cudaMallocHost(&stage_buf_, stage_cap_));
  }
  uint8_t* out = static_cast<uint8_t*>(dst);
  const uint8_t* in = static_cast<const uint8_t*>(src);
  for (size_t off = 0; off < n; off += stage_cap_) {
    const size_t len = std::min(stage_cap_, n - off);
    CUDA_CHECK(cudaMemcpy(stage_buf_, in + off, len, cudaMemcpyDeviceToHost));
    std::memcpy(out + off, stage_buf_, len);
  }
}

int Runtime::ckpt_slot(size_t bytes) const {
  std::unique_lock<std::mutex> lk(ckpt_mu_);
  if (!ckpt_thr_.joinable()) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&ckpt_st_, cudaStreamNonBlocking));
    ckpt_thr_ = std::thread([this] { ckpt_worker(); });
  }
  ckpt_cv_.wait(lk, [&] { return !ckpt_busy_[0] || !ckpt_busy_[1]; });
  const int sl = ckpt_busy_[0] ? 1 : 0;
  ckpt_busy_[sl] = true;
  lk.unlock();
  if (ckpt_scratch_[sl].n < bytes) ckpt_scratch_[sl].alloc(bytes);
  return sl;
}

void Runtime::ckpt_drain_all() const {
  std::unique_lock<std::mutex> lk(ckpt_mu_);
  ckpt_cv_.wait(lk, [&] { return ckpt_q_.empty() && !ckpt_busy_[0] && !ckpt_busy_[1]; });
  ckpt_scratch_[0].free();
  ckpt_scratch_[1].free();
}

void Runtime::wait_kv_grow(const Seq& s, int extra) const {
  if (extra <= 0) return;
  if (s.pos + extra > s.kv_cap || (eng_->mtp_on() && s.pos + extra > s.mtp_kv_cap)) {
    s.ckpt_fence->wait();
  }
}

void Runtime::ckpt_worker() const {
  constexpr size_t kChunk = (size_t)16 << 20;
  CUDA_CHECK(cudaSetDevice(0));
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaMallocHost(&cstage_[i], kChunk));
    CUDA_CHECK(cudaEventCreateWithFlags(&cstage_ev_[i], cudaEventDisableTiming));
  }
  for (;;) {
    std::shared_ptr<CkptJob> job;
    {
      std::unique_lock<std::mutex> lk(ckpt_mu_);
      ckpt_cv_.wait(lk, [&] { return ckpt_stop_ || !ckpt_q_.empty(); });
      if (ckpt_q_.empty()) return;
      job = ckpt_q_.front();
      ckpt_q_.pop_front();
    }
    CUDA_CHECK(cudaStreamWaitEvent(ckpt_st_, job->ready, 0));
    size_t c = 0;
    std::pair<uint8_t*, size_t> pend[2] = {{nullptr, 0}, {nullptr, 0}};
    auto drain = [&](int b) {
      if (pend[b].first) {
        CUDA_CHECK(cudaEventSynchronize(cstage_ev_[b]));
        std::memcpy(pend[b].first, cstage_[b], pend[b].second);
        pend[b] = {nullptr, 0};
      }
    };
    auto run_range = [&](size_t from, size_t to) {
      for (size_t idx = from; idx < to; ++idx) {
        auto& [dst, src, n] = job->parts[idx];
        for (size_t off = 0; off < n; off += kChunk, ++c) {
          const int b = (int)(c & 1);
          drain(b);
          const size_t len = std::min(kChunk, n - off);
          CUDA_CHECK(cudaMemcpyAsync(cstage_[b], src + off, len, cudaMemcpyDeviceToHost, ckpt_st_));
          CUDA_CHECK(cudaEventRecord(cstage_ev_[b], ckpt_st_));
          pend[b] = {dst + off, len};
          drain(b ^ 1);
        }
      }
    };
    const size_t n_slot = std::min(job->slot_parts, job->parts.size());
    bool slot_released = false;
    if (n_slot > 0 && n_slot < job->parts.size()) {
      run_range(0, n_slot);
      drain(0);
      drain(1);
      {
        std::lock_guard<std::mutex> lk(ckpt_mu_);
        ckpt_busy_[job->slot] = false;
      }
      ckpt_cv_.notify_all();
      slot_released = true;
      run_range(n_slot, job->parts.size());
    } else {
      run_range(0, job->parts.size());
    }
    drain(0);
    drain(1);
    CUDA_CHECK(cudaEventDestroy(job->ready));
    if (!slot_released) {
      {
        std::lock_guard<std::mutex> lk(ckpt_mu_);
        ckpt_busy_[job->slot] = false;
      }
      ckpt_cv_.notify_all();
    }
    if (job->dep_fence) job->dep_fence->wait();
    job->img_fence->done();
    job->seq_fence->done();
  }
}

std::unique_ptr<Seq> Runtime::new_seq() const {
  auto base = eng_->new_seq();
  auto s = std::make_unique<Seq>();
  static_cast<Ml5Seq&>(*s) = std::move(*base);
  return s;
}

void Runtime::reset_seq(Seq& s) const {
  s.ckpt_fence->wait();
  eng_->reset_seq(s);
  s.generation = Seq::next_uid();
  s.tokens.clear();
  s.engram_history.clear();
  s.mtp_hidden_valid = false;
  s.broken = false;
  s.verify_ids.clear();
}

void Runtime::quiesce_after_host_error() {
  clear_row_mask();
  argmax_only_ = false;
  CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
}

void Runtime::ensure_vision() {
  if (!vision_ && has_vision()) {
    const double t0 = hive::mono_ms();
    while (true) {
      try {
        vision_ = std::make_unique<Ml5Vision>(model_.ml5());
        break;
      } catch (const DeviceOutOfMemory&) {
        if (eng_ && eng_->try_reclaim_kv()) continue;
        throw;
      }
    }
    fprintf(stderr, "[ml5] vision encoder loaded in %.0f ms\n", hive::mono_ms() - t0);
  }
}

void Runtime::save_image(const Seq& s, SeqImage& img, const SeqImage* base) const {
  const Ml5Config& c = model_.ml5().cfg();
  const bool mtp = eng_->mtp_on();
  const size_t n_bufs = (size_t)c.n_gdp * 2 + (size_t)c.n_dsa * 2 + 1 + (mtp ? 2 : 0);
  static const bool delta = [] {
    const char* v = getenv("HIVE_CKPT_DELTA");
    return v && *v && atoi(v) != 0;
  }();
  if (!delta || !base || base == &img || base->generation != s.generation || base->pos > s.pos ||
      base->bufs.size() != n_bufs || base->tokens.size() > s.tokens.size() ||
      !std::equal(base->tokens.begin(), base->tokens.end(), s.tokens.begin())) {
    base = nullptr;
  }
  static const bool async = [] {
    const char* v = getenv("HIVE_ML5_CKPT_ASYNC");
    return !(v && *v && atoi(v) == 0);
  }();
  static const bool chain = [] {
    const char* v = getenv("HIVE_ML5_CKPT_CHAIN");
    return !(v && *v && atoi(v) == 0);
  }();
  if ((!async || !chain) && base && base->fence) base->fence->wait();

  std::shared_ptr<CkptJob> job;
  std::vector<std::tuple<uint8_t*, const uint8_t*, size_t>> slot_parts_q, dev_parts_q;
  bool snap_all = false;
  if (async) {
    size_t mut_bytes = 0;
    for (int i = 0; i < c.n_gdp; ++i) mut_bytes += s.gdp_conv[i].n + s.gdp_ssm[i].n + 512;
    mut_bytes += s.h_last.n + 512;
    const size_t P = (size_t)s.pos;
    const size_t BP = base ? (size_t)base->pos : 0;
    const size_t dP = P > BP ? (P - BP) : 0;
    const size_t BM = base ? (size_t)std::min<int64_t>({base->pos, base->mtp_written, s.mtp_pos}) : 0;
    const size_t dM = (size_t)s.mtp_pos > BM ? ((size_t)s.mtp_pos - BM) : 0;
    size_t kv_delta = dP * ((size_t)kMl5KvRowBytes + (size_t)kMl5IdxRowBytes) * (size_t)c.n_dsa + 512 * (size_t)c.n_dsa;
    if (mtp) kv_delta += dM * ((size_t)kMl5KvRowBytes + (size_t)kMl5IdxRowBytes) + 1024;
    static const size_t snap_budget = [] {
      const char* v = getenv("HIVE_ML5_CKPT_SNAP_MB");
      const double mb = (v && *v) ? atof(v) : 192.0;
      return (size_t)(mb > 0.0 ? mb * 1048576.0 : 0.0);
    }();
    snap_all = (mut_bytes + kv_delta <= snap_budget);
    job = std::make_shared<CkptJob>();
    job->slot = ckpt_slot(snap_all ? (mut_bytes + kv_delta) : mut_bytes);
  } else {
    CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  }

  size_t snap_off = 0;
  auto snap = [&](const void* p, size_t n) -> const uint8_t* {
    uint8_t* d = ckpt_scratch_[job->slot].as<uint8_t>() + snap_off;
    CUDA_CHECK(cudaMemcpyAsync(d, p, n, cudaMemcpyDeviceToDevice, eng_->stream()));
    snap_off += (n + 255) / 256 * 256;
    return d;
  };

  SeqImage out;
  out.pos = s.pos;
  out.generation = s.generation;
  out.tokens = s.tokens;
  out.engram_history = s.engram_history;
  out.h_last_valid = s.h_last_valid;
  out.mtp_written = s.mtp_pos;
  out.mtp_hidden_valid = s.mtp_hidden_valid;
  out.bufs.reserve(n_bufs);

  auto grab = [&](const void* p, size_t bytes, size_t keep, bool per_step = false) {
    HostImageBuffer dst;
    size_t prefix = 0;
    if (base && keep > 0) {
      keep = std::min(keep, bytes);
      for (const auto& sg : base->bufs[out.bufs.size()].segments) {
        if (prefix >= keep) break;
        const size_t n = std::min(sg.n, keep - prefix);
        dst.segments.push_back({sg.data, n});
        prefix += n;
      }
    }
    if (bytes > prefix) {
      std::shared_ptr<uint8_t> q = hive::reaped_bytes(bytes - prefix);
      if (job) {
        const uint8_t* src = static_cast<const uint8_t*>(p) + prefix;
        const bool use_slot = per_step || snap_all;
        if (use_slot) src = snap(src, bytes - prefix);
        if (chain) (use_slot ? slot_parts_q : dev_parts_q).emplace_back(q.get(), src, bytes - prefix);
        else job->parts.emplace_back(q.get(), src, bytes - prefix);
        job->keep.push_back(q);
      } else {
        stage_d2h(q.get(), static_cast<const uint8_t*>(p) + prefix, bytes - prefix);
      }
      dst.segments.push_back({std::move(q), bytes - prefix});
    }
    out.bufs.push_back(std::move(dst));
  };

  const size_t P = (size_t)s.pos;
  const size_t BP = base ? (size_t)base->pos : 0;
  const size_t BM = base ? (size_t)std::min<int64_t>({base->pos, base->mtp_written, s.mtp_pos}) : 0;
  for (int i = 0; i < c.n_gdp; ++i) {
    grab(s.gdp_conv[i].p, s.gdp_conv[i].n, 0, true);
    grab(s.gdp_ssm[i].p, s.gdp_ssm[i].n, 0, true);
  }
  const size_t kv_bytes = P * kMl5KvRowBytes, kv_keep = BP * kMl5KvRowBytes;
  const size_t idx_bytes = P * kMl5IdxRowBytes, idx_keep = BP * kMl5IdxRowBytes;
  for (int i = 0; i < c.n_dsa; ++i) {
    grab(s.dsa_kv[i].p, kv_bytes, kv_keep);
    if (s.dsa_idx_k[i].n > 0) {
      grab(s.dsa_idx_k[i].p, idx_bytes, idx_keep);
    } else {
      grab(nullptr, 0, 0);
    }
  }
  grab(s.h_last.p, s.h_last.n, 0, true);
  if (mtp) {
    grab(s.mtp_kv.p, (size_t)s.mtp_pos * kMl5KvRowBytes, BM * kMl5KvRowBytes);
    grab(s.mtp_idx_k.p, (size_t)s.mtp_pos * kMl5IdxRowBytes, BM * kMl5IdxRowBytes);
  }

  if (job) {
    if (chain) {
      job->slot_parts = slot_parts_q.size();
      job->parts = std::move(slot_parts_q);
      job->parts.insert(job->parts.end(), dev_parts_q.begin(), dev_parts_q.end());
      job->dep_fence = base ? base->fence : nullptr;
    } else {
      job->slot_parts = job->parts.size();
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&job->ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(job->ready, eng_->stream()));
    job->seq_fence = snap_all ? std::make_shared<CkptFence>() : s.ckpt_fence;
    job->img_fence = std::make_shared<CkptFence>();
    job->seq_fence->add();
    job->img_fence->add();
    out.fence = job->img_fence;
    {
      std::lock_guard<std::mutex> lk(ckpt_mu_);
      ckpt_q_.push_back(job);
    }
    ckpt_cv_.notify_all();
  }
  img = std::move(out);
}

void Runtime::load_image(Seq& s, const SeqImage& img) const {
  img.wait_ready();
  s.ckpt_fence->wait();
  static const bool inplace_on = [] {
    const char* v = getenv("HIVE_ML5_LOAD_INPLACE");
    return !(v && *v && atoi(v) == 0);
  }();
  int64_t keep_kv = 0;
  int64_t keep_mtp = 0;
  if (inplace_on && !s.broken && s.generation != 0 && s.generation == img.generation) {
    const size_t n_cmp = std::min(s.tokens.size(), img.tokens.size());
    size_t lcp = 0;
    while (lcp < n_cmp && s.tokens[lcp] == img.tokens[lcp]) ++lcp;
    keep_kv = std::min<int64_t>({(int64_t)lcp, s.pos, img.pos});
    keep_mtp = std::min<int64_t>({std::max<int64_t>(0, (int64_t)lcp - 1), s.mtp_pos, img.mtp_written});
  }
  eng_->load_image(s, img.bufs, img.pos, img.h_last_valid, img.mtp_written, keep_kv, keep_mtp);
  s.generation = img.generation;
  s.tokens = img.tokens;
  s.engram_history = img.engram_history;
  s.mtp_hidden_valid = img.mtp_hidden_valid;
  s.broken = false;
}

void Runtime::clear_row_mask() {
  row_mask_.clear();
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) row_ctx_[k].clear();
}

void Runtime::apply_token_mask_dev(int rows) {
  if (mask_ids_h_.empty() || !mask_flags_h_ || rows <= 0) {
    clear_row_mask();
    return;
  }
  HIVE_CHECK(rows <= std::max(rows_cap_, 64), "ML5 token mask row count out of range");
  const int V = model_.ml5().cfg().vocab_size;
  cudaStream_t st = eng_->stream();
  float* lg = eng_->logits_dev();

  auto launch_list = [&](const std::vector<float>& src, float* flags_h, const float* flags_d,
                         const DevBuf& ids_d, size_t n_ids) {
    if (n_ids == 0 || !flags_h || src.empty()) return;
    const int n = std::min(rows, (int)src.size());
    bool any = false;
    for (int r = 0; r < n; ++r) {
      if (src[r] != 0.f) { any = true; break; }
    }
    if (!any) return;
    std::memset(flags_h, 0, (size_t)rows * sizeof(float));
    std::memcpy(flags_h, src.data(), (size_t)n * sizeof(float));
    ml5_mask_logits(lg, rows, V, flags_d, ids_d.as<int32_t>(), (int)n_ids, st);
  };

  launch_list(row_mask_, mask_flags_h_, mask_flags_d_, mask_ids_d_, mask_ids_h_.size());
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
    launch_list(row_ctx_[k], cond_flags_h_[k], cond_flags_d_[k], cond_ids_d_[k], cond_host_[k].size());
  }
  clear_row_mask();
}

void Runtime::cands_dev(int M, bool argmax_only) {
  HIVE_CHECK(M > 0 && M <= rows_cap_, "ML5 candidate row count out of range");
  argmax_only_ = argmax_only;
  const int NC = opt_.sampler_cands;
  const int V = model_.ml5().cfg().vocab_size;
  cudaStream_t st = eng_->stream();
  const float* lg = eng_->logits_dev();
  static const bool fast = !(getenv("HIVE_CANDS_FAST") && strcmp(getenv("HIVE_CANDS_FAST"), "0") == 0);

  const size_t count = (size_t)M * std::max(1, NC);
  const bool full = NC > 0 && !argmax_only_;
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
  const size_t words = 3 * (size_t)M + 2 * count;
  const bool fused = fast && V >= 4096 && NC <= 2048;

  if (full && std::memcmp(cand_it_shadow_.data(), cand_it_h_, (size_t)M * sizeof(float)) != 0) {
    std::memcpy(cand_it_shadow_.data(), cand_it_h_, (size_t)M * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(cand_it_dev_.p, cand_it_h_, (size_t)M * sizeof(float), cudaMemcpyHostToDevice, st));
  }

  auto select = [&] {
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
      select();
    }
  }
  const size_t copy_words = full ? words + (size_t)fused : (size_t)M;
  CUDA_CHECK(cudaMemcpyAsync(next_h_, next, copy_words * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (fused && full && next_h_[words] != 0) {
    select();
    CUDA_CHECK(cudaMemcpyAsync(cand_idx_h_, idx, 2 * count * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

void Runtime::stats_delta(ForwardStats* st, const Ml5CacheStats& before) const {
  if (!st) return;
  const Ml5CacheStats& now = store_.experts().stats();
  st->n_routed += (int)(now.routed - before.routed);
  st->n_hit += (int)(now.hit - before.hit);
  st->n_cpu += (int)(now.cpu - before.cpu);
  st->n_streamed += (int)(now.streamed - before.streamed);
  st->n_promoted += (int)(now.promoted - before.promoted);
  st->ms_cpu_span += now.ms_cpu - before.ms_cpu;
}

void Runtime::layer_yield_point() {
  // Single-stream progress hook (preemption safe point)
  progress_point();
}

int32_t Runtime::forward(Seq& seq, const int32_t* ids, int M, const std::vector<ImageInput>* images,
                         std::vector<float>* logits_out, ForwardStats* stats, bool upper_needed) {
  wait_kv_grow(seq, M);
  verify_rows_ = 0;
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();

  std::vector<Ml5ImagePatch> patches;
  if (images && !images->empty()) {
    ensure_vision();
    size_t total_merged = 0;
    for (const auto& im : *images) {
      total_merged += (size_t)(im.n_vit_h / model_.ml5().cfg().vis_spatial_merge_size) *
                      (size_t)(im.n_vit_w / model_.ml5().cfg().vis_spatial_merge_size);
    }
    const size_t need = total_merged * (size_t)model_.ml5().cfg().dim * sizeof(bf16);
    if (vis_emb_d_.n < need) {
      vis_emb_d_.free();
      while (true) {
        try {
          vis_emb_d_.alloc(need);
          break;
        } catch (const DeviceOutOfMemory&) {
          if (eng_ && eng_->try_reclaim_kv()) continue;
          throw;
        }
      }
    }
    size_t off = 0;
    auto reclaim_cb = [this]() { return eng_ ? eng_->try_reclaim_kv() : false; };
    for (const auto& im : *images) {
      const size_t nm = (size_t)(im.n_vit_h / model_.ml5().cfg().vis_spatial_merge_size) *
                        (size_t)(im.n_vit_w / model_.ml5().cfg().vis_spatial_merge_size);
      bf16* dst = vis_emb_d_.as<bf16>() + off * (size_t)model_.ml5().cfg().dim;
      vision_->encode(im.patches_dev, im.n_vit_h, im.n_vit_w, dst, eng_->stream(), reclaim_cb);
      patches.push_back({im.start, im.n_vit_h, im.n_vit_w, dst});
      off += nm;
    }
  }

  const int chunk = std::max(opt_.max_chunk, 256);
  for (int pos = 0; pos < M; pos += chunk) {
    const int m = std::min(chunk, M - pos);
    const bool last_chunk = (pos + m == M);
    std::vector<Ml5ImagePatch> sub_patches;
    for (const auto& p : patches) {
      if (p.start >= pos && p.start < pos + m) {
        sub_patches.push_back({p.start - pos, p.n_vit_h, p.n_vit_w, p.emb_dev});
      }
    }
    eng_->forward(seq, ids + pos, m, sub_patches.empty() ? nullptr : &sub_patches,
                  last_chunk && upper_needed, false, [this] { layer_yield_point(); },
                  !(last_chunk && upper_needed));
  }
  seq.tokens.insert(seq.tokens.end(), ids, ids + M);
  seq.mtp_hidden_valid = seq.h_last_valid && eng_->mtp_on();

  int32_t next_id = 0;
  clear_row_mask();
  if (upper_needed) {
    cands_dev(1);
    next_id = next_h_[0];
    if (logits_out) {
      const int V = model_.ml5().cfg().vocab_size;
      logits_out->resize(V);
      CUDA_CHECK(cudaMemcpy(logits_out->data(), eng_->logits_dev(), (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
    }
  } else {
    CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  }

  stats_delta(stats, before);
  if (stats) stats->ms_total = hive::mono_ms() - t0;
  return next_id;
}

void Runtime::forward_batch(std::vector<Seq*>& seqs, const int32_t* ids, std::vector<int32_t>& next,
                            std::vector<std::vector<float>>* logits_out, ForwardStats* stats) {
  const int B = (int)seqs.size();
  verify_rows_ = B;
  const bool full_cands = batch_full_cands_;
  batch_full_cands_ = false;
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();
  std::vector<Ml5Seq*> raw(B);
  for (int i = 0; i < B; ++i) {
    wait_kv_grow(*seqs[i], 1);
    raw[i] = seqs[i];
  }

  eng_->forward_batch(raw, ids);
  for (int i = 0; i < B; ++i) {
    seqs[i]->tokens.push_back(ids[i]);
    seqs[i]->mtp_hidden_valid = seqs[i]->h_last_valid && eng_->mtp_on();
  }
  apply_token_mask_dev(B);
  cands_dev(B, logits_out == nullptr && !full_cands);

  next.resize(B);
  for (int i = 0; i < B; ++i) next[i] = next_h_[i];
  if (logits_out) {
    const int V = model_.ml5().cfg().vocab_size;
    logits_out->resize(B);
    for (int i = 0; i < B; ++i) {
      (*logits_out)[i].resize(V);
      CUDA_CHECK(cudaMemcpy((*logits_out)[i].data(),
                            eng_->logits_dev() + (size_t)i * V,
                            (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
    }
  }
  stats_delta(stats, before);
  if (stats) {
    stats->ms_total = hive::mono_ms() - t0;
    stats->row_hit.assign(B, B > 0 ? stats->n_hit / B : 0);
    stats->row_cpu.assign(B, B > 0 ? stats->n_cpu / B : 0);
    stats->row_dma.assign(B, 0);
    if (B > 0) {
      stats->row_hit[0] += stats->n_hit % B;
      stats->row_cpu[0] += stats->n_cpu % B;
    }
  }
}

void Runtime::forward_multi(std::vector<PrefillPart>& parts, ForwardStats* stats) {
  for (auto& p : parts) {
    p.next = forward(*p.seq, p.ids, p.M, nullptr, p.logits_out, stats, p.upper_needed);
  }
}

namespace {

void fill_sparse_dist(int V, const int32_t* q_ids, const float* q_probs, int n_slots,
                      int32_t fallback_tok, hive::spec::Dist& d) {
  d.dense = false;
  d.V = V;
  d.kept.clear();
  d.kept.reserve(n_slots);
  d.total = 0.0;
  float best_p = -1.f;
  int32_t arg = -1;
  for (int j = 0; j < n_slots; ++j) {
    const int32_t id = q_ids[j];
    const float pr = q_probs[j];
    if (id >= 0 && pr > 0.f) {
      d.kept.push_back({id, pr});
      d.total += pr;
      if (pr > best_p) { best_p = pr; arg = id; }
    }
  }
  if (d.kept.empty() && fallback_tok >= 0) {
    d.kept.push_back({fallback_tok, 1.f});
    d.total = 1.0;
    arg = fallback_tok;
  }
  d.argmax = arg;
  std::sort(d.kept.begin(), d.kept.end(),
            [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) { return a.first < b.first; });
}

}  // namespace

void Runtime::mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts,
                        std::vector<float>& conf, ForwardStats* stats,
                        const DraftSampling* sd, std::vector<hive::spec::Dist>* qd) {
  mtp_draft_stage(seq, tok, 0, draft_limit_, drafts, conf, stats, sd, qd);
}

int Runtime::mtp_draft_stage(Seq& seq, int32_t tok, int k0, int k1, std::vector<int32_t>& drafts,
                             std::vector<float>& conf, ForwardStats* stats,
                             const DraftSampling* sd, std::vector<hive::spec::Dist>* qd) {
  verify_rows_ = 0;
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();
  k1 = std::min(k1, draft_limit_);
  wait_kv_grow(seq, k1 + 1);
  const bool do_sd = (sd != nullptr && qd != nullptr && sd->temperature > 0.f && sd->rng != nullptr);
  if (k0 <= 0 && qd) qd->clear();

  const int Kq = eng_->sd_topk();
  Ml5SampleSpec spec{};
  int32_t q_ids[8 * kMl5DraftSdMaxK] = {};
  float q_probs[8 * kMl5DraftSdMaxK] = {};
  if (do_sd) {
    spec.temperature = sd->temperature;
    spec.top_p = sd->top_p;
    spec.top_k = sd->top_k;
    spec.min_p = sd->min_p;
    std::uniform_real_distribution<float> U(0.f, 1.f);
    for (int i = 0; i < 8; ++i) spec.u[i] = U(*sd->rng);
  }
  const int n = eng_->mtp_draft_stage(seq, tok, k0, k1, drafts, conf,
                                      do_sd ? &spec : nullptr,
                                      do_sd ? q_ids : nullptr,
                                      do_sd ? q_probs : nullptr);
  if (do_sd) {
    const int V = model_.ml5().cfg().vocab_size;
    for (int i = std::max(0, k0); i < n; ++i) {
      hive::spec::Dist d;
      fill_sparse_dist(V, q_ids + (size_t)i * Kq, q_probs + (size_t)i * Kq, Kq, drafts[i], d);
      qd->push_back(std::move(d));
    }
  }
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  return n;
}

void Runtime::mtp_draft_batch(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                              std::vector<std::vector<int32_t>>& drafts,
                              std::vector<std::vector<float>>& conf, ForwardStats* stats) {
  verify_rows_ = 0;
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();
  const int S = (int)seqs.size();
  std::vector<Ml5Seq*> raw(S);
  const int k = std::min(draft_limit_, batch_draft_k_);
  for (int i = 0; i < S; ++i) {
    wait_kv_grow(*seqs[i], k + 1);
    raw[i] = seqs[i];
  }
  eng_->mtp_draft_batch(raw, toks, k, drafts, conf);
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

void Runtime::mtp_draft_batch_sampled(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                                      const std::vector<DraftSampling>& sd,
                                      std::vector<std::vector<int32_t>>& drafts,
                                      std::vector<std::vector<float>>& conf,
                                      std::vector<std::vector<hive::spec::Dist>>& qd,
                                      ForwardStats* stats) {
  verify_rows_ = 0;
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();
  const int S = (int)seqs.size();
  const int k = std::min(draft_limit_, batch_draft_k_);
  std::vector<Ml5Seq*> raw(S);
  std::vector<Ml5SampleSpec> specs(S);
  std::uniform_real_distribution<float> U(0.f, 1.f);
  for (int i = 0; i < S; ++i) {
    wait_kv_grow(*seqs[i], k + 1);
    raw[i] = seqs[i];
    specs[i].temperature = sd[i].temperature;
    specs[i].top_p = sd[i].top_p;
    specs[i].top_k = sd[i].top_k;
    specs[i].min_p = sd[i].min_p;
    for (int j = 0; j < 8; ++j) specs[i].u[j] = sd[i].rng ? U(*sd[i].rng) : 0.5f;
  }
  std::vector<int32_t> q_ids;
  std::vector<float> q_probs;
  eng_->mtp_draft_batch(raw, toks, k, drafts, conf, &specs, &q_ids, &q_probs);

  const int V = model_.ml5().cfg().vocab_size;
  const int Kq = eng_->sd_topk();
  qd.assign(S, {});
  for (int i = 0; i < S; ++i) {
    if (sd[i].temperature > 0.f) {
      const int ni = (int)drafts[i].size();
      qd[i].resize(ni);
      for (int step = 0; step < ni; ++step) {
        const size_t off = ((size_t)i * k + step) * Kq;
        fill_sparse_dist(V, q_ids.data() + off, q_probs.data() + off, Kq, drafts[i][step], qd[i][step]);
      }
    }
  }
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

void Runtime::copy_verify_logits(int rows, std::vector<float>& out) {
  const int V = model_.ml5().cfg().vocab_size;
  out.resize((size_t)rows * V);
  CUDA_CHECK(cudaMemcpy(out.data(), eng_->logits_dev(), (size_t)rows * V * sizeof(float), cudaMemcpyDeviceToHost));
}

float* Runtime::verify_row(int row) {
  HIVE_CHECK(row >= 0 && row < verify_rows_, "ML5 verify_row out of range");
  const int V = model_.ml5().cfg().vocab_size;
  float* dst = logits_pin_ + (size_t)row * V;
  cudaStream_t st = eng_->stream();
  CUDA_CHECK(cudaMemcpyAsync(dst, eng_->logits_dev() + (size_t)row * V, (size_t)V * sizeof(float),
                             cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return dst;
}

std::span<float> Runtime::forward_verify_view(Seq& seq, const int32_t* ids, int M, ForwardStats* stats) {
  struct ViewScope {
    bool& flag;
    explicit ViewScope(bool& f) : flag(f) { flag = true; }
    ~ViewScope() { flag = false; }
  } scope(verify_view_);
  std::vector<float> unused;
  const bool copied = verify_logits_;
  forward_verify(seq, ids, M, unused, stats);
  return {logits_pin_, copied ? (size_t)M * model_.ml5().cfg().vocab_size : 0};
}

void Runtime::forward_verify(Seq& seq, const int32_t* ids, int M, std::vector<float>& logits_rows,
                             ForwardStats* stats) {
  wait_kv_grow(seq, M);
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();
  verify_rows_ = M;
  eng_->save_gdp_snapshot(seq);
  seq.verify_ids.assign(ids, ids + M);
  eng_->forward(seq, ids, M, nullptr, true, true, {}, false);
  seq.mtp_hidden_valid = seq.h_last_valid && eng_->mtp_on();
  apply_token_mask_dev(M);
  if (verify_logits_) {
    const int V = model_.ml5().cfg().vocab_size;
    if (verify_view_) {
      CUDA_CHECK(cudaMemcpyAsync(logits_pin_, eng_->logits_dev(), (size_t)M * V * sizeof(float),
                                 cudaMemcpyDeviceToHost, eng_->stream()));
      logits_rows.clear();
    } else {
      copy_verify_logits(M, logits_rows);
    }
  } else {
    logits_rows.clear();
  }
  cands_dev(M, !verify_full_cands_);
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

void Runtime::rollback(Seq& seq, int n_keep) {
  const int total_verified = (int)seq.verify_ids.size();
  const int keep = std::max(0, std::min(n_keep, total_verified));
  const int drop = total_verified - keep;
  if (drop > 0) {
    seq.ckpt_fence->wait();
    seq.pos -= total_verified;
    eng_->rollback_gdp(seq, keep, seq.verify_ids.data());
  } else {
    seq.gdp_snap_valid = false;
  }
  seq.tokens.insert(seq.tokens.end(), seq.verify_ids.begin(), seq.verify_ids.begin() + keep);
  eng_->sync_mtp_after_verify(seq, keep, seq.verify_ids.data());
  seq.verify_ids.clear();
  seq.mtp_hidden_valid = seq.h_last_valid && eng_->mtp_on();
}

void Runtime::forward_verify_batch(std::vector<VerifyPart>& parts, std::vector<float>& logits_rows,
                                   ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const Ml5CacheStats before = store_.experts().stats();
  last_vb_seqs_.clear();
  const int V = model_.ml5().cfg().vocab_size;
  int total_rows = 0;
  std::vector<Ml5VerifyPart> mp;
  mp.reserve(parts.size());
  for (auto& p : parts) {
    wait_kv_grow(*p.seq, p.M);
    last_vb_seqs_.push_back(p.seq);
    p.seq->verify_ids.assign(p.ids, p.ids + p.M);
    mp.push_back(Ml5VerifyPart{p.seq, p.ids, p.M});
    total_rows += p.M;
  }
  HIVE_CHECK(total_rows > 0 && total_rows <= rows_cap_, "ML5 batched verify row count out of range");
  verify_rows_ = total_rows;

  eng_->forward_verify_multi(mp);
  for (auto& p : parts) {
    p.seq->mtp_hidden_valid = p.seq->h_last_valid && eng_->mtp_on();
  }
  apply_token_mask_dev(total_rows);
  verify_view_size_ = 0;
  if (verify_logits_) {
    if (verify_view_) {
      CUDA_CHECK(cudaMemcpyAsync(logits_pin_, eng_->logits_dev(), (size_t)total_rows * V * sizeof(float),
                                 cudaMemcpyDeviceToHost, eng_->stream()));
      verify_view_size_ = (size_t)total_rows * V;
      logits_rows.clear();
    } else {
      copy_verify_logits(total_rows, logits_rows);
    }
  } else {
    logits_rows.clear();
  }
  cands_dev(total_rows, !verify_full_cands_);
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

std::span<float> Runtime::forward_verify_batch_view(std::vector<VerifyPart>& parts, ForwardStats* stats) {
  struct ViewScope {
    bool& flag;
    explicit ViewScope(bool& f) : flag(f) { flag = true; }
    ~ViewScope() { flag = false; }
  } scope(verify_view_);
  verify_view_size_ = 0;
  std::vector<float> unused;
  forward_verify_batch(parts, unused, stats);
  return {logits_pin_, verify_view_size_};
}

void Runtime::rollback_batch(const std::vector<int>& n_keep) {
  for (size_t i = 0; i < last_vb_seqs_.size() && i < n_keep.size(); ++i) {
    rollback(*last_vb_seqs_[i], n_keep[i]);
  }
  last_vb_seqs_.clear();
}

}  // namespace hive::ml5::fam
