// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// hived daemon runtime adapter for the Muse Glimmer 1.5 family.
#include "hive/glimmer/hived_family.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include "hive/clock.h"
#include "hive/model_kernels.h"

namespace hive::glimmer::fam {
namespace {

int env_int_or(const char* name, int def) {
  const char* v = getenv(name);
  return (v && *v) ? std::atoi(v) : def;
}

bool env_on_or(const char* name, bool def) {
  const char* v = getenv(name);
  if (!v || !*v) return def;
  return std::atoi(v) != 0;
}

int batch_draft_k(int S, int k_max, int env_cap) {
  if (env_cap > 0) return std::min(k_max, env_cap);
  if (S <= 1) return k_max;
  // Pack S * (k + 1) <= 16 for S = 2..4 (M <= 16 nostall16 + SK=4 TensorCore fast path),
  // and S * (k + 1) <= 32 for S = 5..8 so 52L o_proj keeps SK=2 and draft+target lm_head stay in 1-tile M=32!
  if (S == 2) return std::min(k_max, 7);
  if (S == 3) return std::min(k_max, 4);
  if (S <= 8) return std::min(k_max, 3);
  return std::min(k_max, 2);
}

// Convert DFlash-2 draft probabilities p in [0, 1] to log-odds log(p / (1 - p)) matching hive::mtpg::bucket().
void probs_to_logodds(std::vector<float>& c) {
  for (float& x : c) {
    const float p = std::min(std::max(x, 1e-6f), 1.f - 1e-6f);
    x = std::log(p / (1.f - p));
  }
}

}  // namespace

Model::Model(const std::string& ckpt, int, int64_t max_ctx) {
  const char* a = dflash2_dir();
  const int mb = std::max(1, env_int_or("HIVE_MAX_BATCH", 8));
  const int mc = std::clamp(env_int_or("HIVE_MAX_CHUNK", 4096), 64, 4096);
  e_ = std::make_unique<GlimmerEngine>(ckpt, a ? a : "", max_ctx, mb, mc);
  const GlimmerConfig& q = e_->cfg();
  cfg_.vocab = q.vocab;
  cfg_.n_layers = q.n_layers;
  cfg_.eng = e_.get();
  cfg_.window = q.window;
  cfg_.vision_max_tokens = e_->vision_max_tokens();
  cfg_.vision_downsample = q.v_merge_size;
}

Runtime::Runtime(Model& model, ExpertStore& store, const void*, const RuntimeOptions& opt)
    : model_(model), store_(store), opt_(opt) {
  opt_.max_batch = std::clamp(opt_.max_batch, 1, 64);
  opt_.max_chunk = std::clamp(opt_.max_chunk, 64, model_.eng().max_chunk());
  opt_.sampler_cands = std::max(1, env_int_or("HIVE_GLIMMER_CANDS", std::min(opt_.sampler_cands, 256)));
  mtp_batch_ = env_on_or("HIVE_MTP_BATCH", true) && model_.eng().mtp_on() && opt_.max_batch >= 2;
  tree_spec_on_ = env_on_or("HIVE_GLIMMER_TREE_SPEC", true) && model_.eng().mtp_on();
  tree_budget_ = std::clamp(env_int_or("HIVE_GLIMMER_TREE_BUDGET", 32), 2, hive::tree::kMaxTreeNodes);
  ckpt_async_ = env_on_or("HIVE_GLIMMER_CKPT_ASYNC", true);
  draft_limit_ = model_.eng().mtp_k();
  mtp_batch_k_ = env_int_or("HIVE_GLIMMER_MTP_BATCH_K", 0);
  {
    const int pfx_mb = std::max(0, env_int_or("HIVE_GLIMMER_VRAM_PREFIX_CACHE_MB", 2048));
    vram_prefix_budget_bytes_ = (size_t)pfx_mb << 20;
  }

  // Optional answer-span language-mixing token filter (hive/token_mask.h; tools/build_cjk_mask.py --family glimmer).
  const int V = model_.eng().cfg().vocab;
  if (const char* tm = getenv("HIVE_GLIMMER_TOKEN_MASK"); tm && *tm && strcmp(tm, "0") != 0) {
    if (FILE* f = fopen(tm, "rb")) {
      int32_t v;
      while (fread(&v, 4, 1, f) == 1) if (v >= 0 && v < V) mask_host_.push_back(v);
      fclose(f);
    }
    std::sort(mask_host_.begin(), mask_host_.end());
    mask_host_.erase(std::unique(mask_host_.begin(), mask_host_.end()), mask_host_.end());
    if (!mask_host_.empty()) {
      mask_ids_d_.alloc(mask_host_.size() * sizeof(int32_t));
      CUDA_CHECK(cudaMemcpy(mask_ids_d_.p, mask_host_.data(), mask_host_.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    const char* cx = getenv("HIVE_GLIMMER_TOKEN_CTX");
    if (!mask_host_.empty() && cx && *cx && strcmp(cx, "0") != 0) {
      if (FILE* f = fopen(cx, "rb")) {
        ctx_host_.assign((size_t)V, 0);
        const size_t got = fread(ctx_host_.data(), 1, ctx_host_.size(), f);
        fclose(f);
        if (got == 0) ctx_host_.clear();
      }
      static const char* const envs[3] = {"HIVE_GLIMMER_TOKEN_MASK_KOR", "HIVE_GLIMMER_TOKEN_MASK_GLUE", "HIVE_GLIMMER_TOKEN_MASK_ENG"};
      if (const char* e = getenv("HIVE_GLIMMER_TOKEN_ENG_SHIFT"); e && *e) {
        const float v = (float)std::atof(e);
        eng_cap_ = (v > 0.f && std::isfinite(v)) ? v : 0.f;
      }
      if (const char* e = getenv("HIVE_GLIMMER_TOKEN_PARA_SHIFT"); e && *e) {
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
    fprintf(stderr,
            "[glimmer] answer-span token filter: %zu unconditional · %zu kor · %zu other · %zu glue · %zu eng\n",
            mask_host_.size(), cond_host_[0].size(), cond_host_[3].size(), cond_host_[1].size(), cond_host_[2].size());
  }

  rows_cap_ = std::max(128, opt_.max_batch * 16);
  const int chunk_cap = std::min(rows_cap_, model_.eng().max_logits_rows());
  const int NC = std::max(1, opt_.sampler_cands);
  const size_t cand_words = 3 * (size_t)rows_cap_ + 2 * (size_t)rows_cap_ * NC + 1;
  CUDA_CHECK(cudaHostAlloc(&cand_it_h_, (size_t)rows_cap_ * sizeof(float), cudaHostAllocDefault));
  std::fill_n(cand_it_h_, rows_cap_, 1.f);
  cand_it_shadow_.assign(rows_cap_, 1.f);
  cand_it_dev_.alloc((size_t)rows_cap_ * sizeof(float));
  CUDA_CHECK(cudaMemcpy(cand_it_dev_.p, cand_it_h_, (size_t)rows_cap_ * sizeof(float), cudaMemcpyHostToDevice));
  cand_it_d_ = cand_it_dev_.as<float>();
  CUDA_CHECK(cudaHostAlloc(&next_h_, cand_words * sizeof(int32_t), cudaHostAllocDefault));
  cand_max_h_ = reinterpret_cast<float*>(next_h_ + rows_cap_);
  cand_sum_h_ = cand_max_h_ + rows_cap_;
  cand_idx_h_ = next_h_ + 3 * rows_cap_;
  cand_val_h_ = reinterpret_cast<float*>(cand_idx_h_ + (size_t)rows_cap_ * NC);
  const size_t dev_cand_words = 3 * (size_t)chunk_cap + 2 * (size_t)chunk_cap * NC + 1;
  cand_results_.alloc(dev_cand_words * sizeof(int32_t));
  const size_t part_ws_b = (k::argmax_sumexp_part_floats(chunk_cap) * sizeof(float) + 255u) & ~size_t(255u);
  cand_ws_.alloc(std::max(hive::k::sample_cands_ws_bytes(chunk_cap),
                          part_ws_b + hive::k::topk_select_ws_bytes(chunk_cap)));

  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaHostAlloc(&pin_buf_[i], kPinChunk, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&pin_ev_[i], cudaEventDisableTiming));
  }
  if (ckpt_async_) {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psize = sysconf(_SC_PAGE_SIZE);
    const size_t phys_ram = (pages > 0 && psize > 0) ? (size_t)pages * (size_t)psize : 0;
    const int def_mb = (phys_ram >= (512ull << 30)) ? 2560 : ((phys_ram >= (256ull << 30)) ? 1536 : ((phys_ram >= (64ull << 30)) ? 512 : 96));
    const int bounce_mb = std::clamp(env_int_or("HIVE_GLIMMER_CKPT_BOUNCE_MB", def_mb), 16, 4096);
    async_bounce_bytes_ = (size_t)bounce_mb << 20;
    CUDA_CHECK(cudaHostAlloc(&async_bounce_, async_bounce_bytes_, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&async_ev_, cudaEventDisableTiming));
    async_th_ = std::thread([this] {
      for (;;) {
        AsyncJob job;
        {
          std::unique_lock<std::mutex> lk(async_mu_);
          async_cv_.wait(lk, [this] { return async_stop_ || async_busy_; });
          if (async_stop_ && !async_busy_) break;
          job = std::move(async_job_);
        }
        if (job.ev) cudaEventSynchronize(job.ev);
        size_t total_b = 0;
        for (const auto& c : job.copies) total_b += c.n;
        if (total_b >= (16u << 20) && job.copies.size() >= 8) {
          const size_t n_th = std::min<size_t>(8, job.copies.size());
          std::vector<std::thread> workers;
          workers.reserve(n_th);
          for (size_t t = 0; t < n_th; ++t) {
            const size_t i0 = (job.copies.size() * t) / n_th;
            const size_t i1 = (job.copies.size() * (t + 1)) / n_th;
            workers.emplace_back([this, &job, i0, i1] {
              for (size_t i = i0; i < i1; ++i) {
                const auto& c = job.copies[i];
                memcpy(c.dst, async_bounce_ + c.off, c.n);
              }
            });
          }
          for (auto& w : workers) w.join();
        } else {
          for (const auto& c : job.copies) memcpy(c.dst, async_bounce_ + c.off, c.n);
        }
        if (job.fence) job.fence->signal();
        {
          std::lock_guard<std::mutex> lk(async_mu_);
          async_busy_ = false;
        }
        async_cv_.notify_all();
      }
    });
  }

  fprintf(stderr,
          "[glimmer] runtime: family %s · DFlash-2 %s (k %d · tree %s B=%d) · ckpt_async %s · max batch %d · chunk %d · context %lld · weights %.0f MiB\n",
          kFamily, model_.eng().mtp_on() ? "on" : "off", model_.eng().mtp_k(),
          tree_spec_on_ ? "on" : "off", tree_budget_, ckpt_async_ ? "on" : "off",
          opt_.max_batch, std::max(opt_.max_chunk, 64), (long long)opt_.max_ctx,
          model_.eng().weight_bytes() / 1048576.0);
}

void Runtime::flush_async_ckpt() const {
  if (!ckpt_async_) return;
  std::unique_lock<std::mutex> lk(async_mu_);
  async_cv_.wait(lk, [this] { return !async_busy_; });
}

Runtime::~Runtime() {
  if (ckpt_async_) {
    {
      std::lock_guard<std::mutex> lk(async_mu_);
      async_stop_ = true;
    }
    async_cv_.notify_all();
    if (async_th_.joinable()) async_th_.join();
    if (async_ev_) cudaEventDestroy(async_ev_);
    if (async_bounce_) cudaFreeHost(async_bounce_);
  }
  for (int i = 0; i < 2; ++i) {
    if (pin_ev_[i]) cudaEventDestroy(pin_ev_[i]);
    if (pin_buf_[i]) cudaFreeHost(pin_buf_[i]);
  }
  if (next_h_) cudaFreeHost(next_h_);
  if (cand_it_h_) cudaFreeHost(cand_it_h_);
}

std::unique_ptr<Seq> Runtime::new_seq() const {
  auto s = std::make_unique<Seq>();
  model_.eng().init_seq(*s, opt_.max_ctx);
  return s;
}

void Runtime::reset_seq(Seq& s) const {
  model_.eng().reset_seq(s);
  s.generation = Seq::next_uid();
  s.engram_history.clear();
  s.mtp_hidden_valid = false;
}

bool Runtime::rewind(Seq& s, size_t n) const {
  if (!model_.eng().rewind(s, (int64_t)n)) return false;
  s.generation = Seq::next_uid();
  s.mtp_hidden_valid = false;
  return true;
}

bool Runtime::evict_one_vram_prefix() const {
  if (vram_prefix_cache_.empty()) return false;
  CUDA_CHECK(cudaStreamSynchronize(model_.eng().stream()));
  auto victim = std::min_element(vram_prefix_cache_.begin(), vram_prefix_cache_.end(),
                                 [](const VramPrefixEntry& a, const VramPrefixEntry& b) {
                                   return a.lru_tick < b.lru_tick;
                                 });
  vram_prefix_used_bytes_ -= std::min(vram_prefix_used_bytes_, victim->blob.data.n);
  vram_prefix_cache_.erase(victim);
  return true;
}

void Runtime::try_store_vram_prefix(const Seq& s) const {
  if (vram_prefix_budget_bytes_ == 0 || s.generation == 0 || s.pos < 128) return;
  for (auto& e : vram_prefix_cache_) {
    if (e.generation == s.generation && e.pos == s.pos && e.tokens == s.tokens) {
      e.lru_tick = ++vram_prefix_tick_;
      return;
    }
  }
  VramPrefixBlob blob;
  const size_t cap = std::min(vram_prefix_entry_cap_bytes_, vram_prefix_budget_bytes_);
  if (!model_.eng().capture_vram_prefix(s, blob, cap)) return;
  while (vram_prefix_used_bytes_ + blob.data.n > vram_prefix_budget_bytes_ && evict_one_vram_prefix()) {}
  if (vram_prefix_used_bytes_ + blob.data.n <= vram_prefix_budget_bytes_) {
    vram_prefix_used_bytes_ += blob.data.n;
    vram_prefix_cache_.push_back(VramPrefixEntry{
        s.generation, s.pos, s.tokens, std::move(blob), ++vram_prefix_tick_,
    });
  }
}

bool Runtime::reclaim_light_vram() {
  if (model_.eng().reclaim_excess_swa()) return true;
  return evict_one_vram_prefix();
}

void Runtime::set_kv_reclaim(std::function<bool()> f) {
  model_.eng().kv_reclaim = [this, upstream = std::move(f)]() -> bool {
    if (reclaim_light_vram()) return true;
    return upstream ? upstream() : false;
  };
}

void Runtime::save_image(const Seq& s, SeqImage& img, const SeqImage* base) const {
  flush_async_ckpt();
  if (base) base->wait_ready();
  img.wait_ready();
  std::vector<GlimmerSeq::Piece> plan;
  std::vector<std::vector<uint8_t>> hold;
  s.save_plan(plan, hold);

  img.pos = s.pos;
  img.generation = s.generation;
  img.tokens = s.tokens;
  img.engram_history = s.engram_history;
  img.mtp_hidden_valid = s.mtp_hidden_valid;
  img.bufs.resize(plan.size());

  cudaStream_t st = model_.eng().stream();
  const bool same_lineage = (base != nullptr && base != &img && base->generation == s.generation &&
                             base->pos <= s.pos && base->tokens.size() <= s.tokens.size() &&
                             std::equal(base->tokens.begin(), base->tokens.end(), s.tokens.begin()));
  const size_t base_n_f = same_lineage ? (size_t)((base->pos + k::kPage - 1) / k::kPage) : 0;
  auto alloc = [](size_t n) {
    return std::shared_ptr<uint8_t>(new uint8_t[n], std::default_delete<uint8_t[]>());
  };

  // Pre-extend buffers and compute total GPU->host delta bytes to decide async bounce vs streaming double-buffer.
  size_t gpu_delta_total = 0;
  std::vector<size_t> keeps(plan.size(), 0);
  for (size_t i = 0; i < plan.size(); ++i) {
    const auto& p = plan[i];
    const HostImageBuffer* bbuf = (same_lineage && p.append && i < base_n_f && i < base->bufs.size()) ? &base->bufs[i] : nullptr;
    keeps[i] = img.bufs[i].extend(bbuf, p.n, alloc);
    if (p.n > keeps[i] && p.dev) gpu_delta_total += (p.n - keeps[i]);
  }

  // Fast async off-thread path: when GPU delta fits in the pinned bounce buffer (512 MiB on >=64 GiB hosts),
  // coalesce contiguous slab pages into burst PCIe DMA transfers on main stream and finish memcpy on background worker.
  if (ckpt_async_ && gpu_delta_total > 0 && gpu_delta_total <= async_bounce_bytes_) {
    auto fence = std::make_shared<SeqImage::ReadyFence>();
    fence->done = false;
    img.fence = fence;
    std::vector<AsyncCopy> copies;
    copies.reserve(plan.size());
    size_t off = 0;
    const void* run_alloc = nullptr;
    const uint8_t* run_dsrc = nullptr;
    size_t run_boff = 0;
    size_t run_len = 0;
    auto flush_dma_run = [&]() {
      if (run_len > 0) {
        CUDA_CHECK(cudaMemcpyAsync(async_bounce_ + run_boff, run_dsrc, run_len, cudaMemcpyDeviceToHost, st));
        run_alloc = nullptr;
        run_dsrc = nullptr;
        run_len = 0;
      }
    };
    for (size_t i = 0; i < plan.size(); ++i) {
      const auto& p = plan[i];
      if (p.n <= keeps[i]) continue;
      uint8_t* dst = img.bufs[i].segments.back().data.get();
      const size_t delta = p.n - keeps[i];
      if (p.dev) {
        const void* cur_alloc = model_.eng().kv_alloc_base(p.dev);
        const uint8_t* dsrc = static_cast<const uint8_t*>(p.dev) + keeps[i];
        if (run_len > 0 && cur_alloc == run_alloc && dsrc == run_dsrc + run_len && off == run_boff + run_len) {
          run_len += delta;
        } else {
          flush_dma_run();
          run_alloc = cur_alloc;
          run_dsrc = dsrc;
          run_boff = off;
          run_len = delta;
        }
        copies.push_back({dst, off, delta});
        off += delta;
      } else {
        memcpy(dst, static_cast<const uint8_t*>(p.host) + keeps[i], delta);
      }
    }
    flush_dma_run();
    CUDA_CHECK(cudaEventRecord(async_ev_, st));
    {
      std::lock_guard<std::mutex> lk(async_mu_);
      async_job_ = {async_ev_, std::move(copies), fence};
      async_busy_ = true;
    }
    async_cv_.notify_one();
    if (!base) try_store_vram_prefix(s);
    return;
  }

  img.fence.reset();
  // Double-buffered pinned D2H staging for huge (>96 MiB) cold snapshots: overlaps GPU->pinned PCIe5 DMA with memcpy.
  struct PendingCopy {
    uint8_t* dst = nullptr;
    size_t off = 0;
    size_t n = 0;
  };
  std::vector<PendingCopy> pend[2];
  size_t used[2] = {0, 0};
  int cur = 0;
  auto flush_slot = [&](int sl) {
    if (pend[sl].empty()) return;
    CUDA_CHECK(cudaEventSynchronize(pin_ev_[sl]));
    for (const auto& pc : pend[sl]) memcpy(pc.dst, pin_buf_[sl] + pc.off, pc.n);
    pend[sl].clear();
    used[sl] = 0;
  };
  auto commit_and_flip = [&]() {
    if (pend[cur].empty()) return;
    CUDA_CHECK(cudaEventRecord(pin_ev_[cur], st));
    const int prev = cur ^ 1;
    flush_slot(prev);
    cur = prev;
  };

  for (size_t i = 0; i < plan.size(); ++i) {
    const auto& p = plan[i];
    const size_t keep = keeps[i];
    if (p.n > keep) {
      uint8_t* dst = img.bufs[i].segments.back().data.get();
      const size_t delta = p.n - keep;
      if (p.dev) {
        const uint8_t* dsrc = static_cast<const uint8_t*>(p.dev) + keep;
        size_t done = 0;
        while (done < delta) {
          const size_t c = std::min(delta - done, kPinChunk);
          if (used[cur] + c > kPinChunk) commit_and_flip();
          CUDA_CHECK(cudaMemcpyAsync(pin_buf_[cur] + used[cur], dsrc + done, c, cudaMemcpyDeviceToHost, st));
          pend[cur].push_back({dst + done, used[cur], c});
          used[cur] += c;
          done += c;
        }
      } else {
        memcpy(dst, static_cast<const uint8_t*>(p.host) + keep, delta);
      }
    }
  }
  if (!pend[cur].empty()) CUDA_CHECK(cudaEventRecord(pin_ev_[cur], st));
  flush_slot(cur ^ 1);
  flush_slot(cur);
  if (!base) try_store_vram_prefix(s);
}

void Runtime::load_image(Seq& s, const SeqImage& img) const {
  img.wait_ready();
  cudaStream_t st = model_.eng().stream();

  // Ultra-fast D2D hit in GPU-resident shared-prefix cache (~0.2 ms vs 24-94 ms host H2D).
  if (vram_prefix_budget_bytes_ > 0 && img.generation != 0 && img.pos > 0) {
    for (auto& e : vram_prefix_cache_) {
      if (e.generation == img.generation && e.pos == img.pos && e.tokens == img.tokens) {
        e.lru_tick = ++vram_prefix_tick_;
        model_.eng().restore_vram_prefix(s, e.blob);
        CUDA_CHECK(cudaStreamSynchronize(st));
        s.generation = img.generation;
        s.tokens = img.tokens;
        s.engram_history = img.engram_history;
        s.mtp_hidden_valid = img.mtp_hidden_valid;
        return;
      }
    }
  }

  flush_async_ckpt();
  const size_t want_meta = model_.eng().kv_fp8() ? 32u : 24u;
  const int df2_pieces = model_.eng().mtp_on() ? (GlimmerDFlash2State::kLayers * 2) : 0;
  const bool has_df2 = (df2_pieces > 0 && img.bufs.size() > (size_t)df2_pieces &&
                        img.bufs[img.bufs.size() - 1 - df2_pieces].size() == want_meta);
  const int meta_idx = (int)img.bufs.size() - 1 - (has_df2 ? df2_pieces : 0);
  HIVE_CHECK(meta_idx >= 0 && img.bufs[meta_idx].size() == want_meta, "glimmer: incompatible or corrupt session image metadata");

  int64_t meta[4] = {};
  {
    uint8_t* m = reinterpret_cast<uint8_t*>(meta);
    size_t off = 0;
    for (const auto& seg : img.bufs[meta_idx].segments) {
      memcpy(m + off, seg.data.get(), seg.n);
      off += seg.n;
    }
  }
  const int64_t pos = meta[0], swa_lo = meta[1], df2_len = meta[2];

  // Fast path: when restoring an ancestor checkpoint of the same live sequence, all full-attention KV pages
  // [0..n_f-1] are already intact on GPU -> skip H2D of gigabytes of global KV and reload only sliding + DFlash-2.
  const bool same_lineage_inplace =
      env_on_or("HIVE_GLIMMER_LOAD_INPLACE", true) &&
      s.generation == img.generation && s.pos >= pos &&
      img.tokens.size() == (size_t)pos && s.tokens.size() >= img.tokens.size() &&
      std::equal(img.tokens.begin(), img.tokens.end(), s.tokens.begin());

  // Double-buffered pinned H2D staging directly from HostImageBuffer segments, coalescing contiguous slab pages
  // into 64 MiB PCIe DMA bursts (reuses idle async_bounce_ after flush_async_ckpt() when available).
  const bool use_big = (async_bounce_ != nullptr && async_bounce_bytes_ >= (128u << 20));
  const size_t chunk_cap = use_big ? (64u << 20) : kPinChunk;
  uint8_t* slot_buf[2] = {
      use_big ? async_bounce_ : pin_buf_[0],
      use_big ? (async_bounce_ + chunk_cap) : pin_buf_[1],
  };
  int slot = 0;
  size_t used = 0;
  bool armed[2] = {false, false};
  const void* run_alloc = nullptr;
  uint8_t* run_ddst = nullptr;
  size_t run_poff = 0;
  size_t run_len = 0;
  auto flush_h2d_run = [&]() {
    if (run_len > 0) {
      CUDA_CHECK(cudaMemcpyAsync(run_ddst, slot_buf[slot] + run_poff, run_len, cudaMemcpyHostToDevice, st));
      run_alloc = nullptr;
      run_ddst = nullptr;
      run_len = 0;
    }
  };
  auto flip_slot = [&]() {
    flush_h2d_run();
    CUDA_CHECK(cudaEventRecord(pin_ev_[slot], st));
    armed[slot] = true;
    slot ^= 1;
    used = 0;
    if (armed[slot]) {
      CUDA_CHECK(cudaEventSynchronize(pin_ev_[slot]));
      armed[slot] = false;
    }
  };
  auto copy_piece = [&](int pi, void* dev_dst) {
    const auto& buf = img.bufs[pi];
    const void* cur_alloc = model_.eng().kv_alloc_base(dev_dst);
    uint8_t* dst = static_cast<uint8_t*>(dev_dst);
    size_t dst_off = 0;
    for (const auto& seg : buf.segments) {
      size_t seg_off = 0;
      while (seg_off < seg.n) {
        if (used == chunk_cap) flip_slot();
        const size_t c = std::min(seg.n - seg_off, chunk_cap - used);
        memcpy(slot_buf[slot] + used, seg.data.get() + seg_off, c);
        uint8_t* cur_dst = dst + dst_off;
        if (run_len > 0 && cur_alloc == run_alloc && cur_dst == run_ddst + run_len && used == run_poff + run_len) {
          run_len += c;
        } else {
          flush_h2d_run();
          run_alloc = cur_alloc;
          run_ddst = cur_dst;
          run_poff = used;
          run_len = c;
        }
        used += c;
        dst_off += c;
        seg_off += c;
      }
    }
  };

  model_.eng().load_image_pieces(s, pos, swa_lo, df2_len, has_df2, same_lineage_inplace, copy_piece);
  flush_h2d_run();
  CUDA_CHECK(cudaStreamSynchronize(st));
  s.generation = img.generation;
  s.tokens = img.tokens;
  s.engram_history = img.engram_history;
  s.mtp_hidden_valid = img.mtp_hidden_valid;

  // Populate GPU-resident shared-prefix cache for hot non-inplace loads (>=1024 tokens) so future shared-prefix hits take <0.5 ms D2D.
  if (!same_lineage_inplace) try_store_vram_prefix(s);
}

void Runtime::apply_penalties_dev_slice(const hive::presence::GpuBatch& pen, int row0, int mc) {
  if (pen.empty() || mc <= 0) return;
  const int V = model_.eng().cfg().vocab;
  const int row_hi = row0 + mc;
  cudaStream_t st = model_.eng().stream();
  if (!pen.base_ids.empty()) {
    bool any_sq = false;
    for (const auto& sq : pen.seqs) {
      if (sq.row_end > row0 && sq.row_begin < row_hi) { any_sq = true; break; }
    }
    if (any_sq) {
      const size_t ib = pen.base_ids.size() * sizeof(int32_t);
      const size_t db = pen.base_deltas.size() * sizeof(float);
      if (pen_ids_d_.n < ib) pen_ids_d_.alloc(ib);
      if (pen_p_d_.n < db) pen_p_d_.alloc(db);
      CUDA_CHECK(cudaMemcpyAsync(pen_ids_d_.p, pen.base_ids.data(), ib, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(pen_p_d_.p, pen.base_deltas.data(), db, cudaMemcpyHostToDevice, st));
      for (const auto& sq : pen.seqs) {
        const int b = std::max(sq.row_begin, row0) - row0;
        const int e = std::min(sq.row_end, row_hi) - row0;
        if (b < e) {
          k::apply_seq_penalties_f32(model_.eng().logits_dev_mut(), V, b, e,
                                     pen_ids_d_.as<int32_t>() + sq.off, pen_p_d_.as<float>() + sq.off, sq.count, st);
        }
      }
    }
  }
  if (!pen.extra_rows.empty()) {
    std::vector<int32_t> er, et;
    std::vector<float> ed;
    for (size_t i = 0; i < pen.extra_rows.size(); ++i) {
      const int r = pen.extra_rows[i];
      if (r >= row0 && r < row_hi) {
        er.push_back(r - row0);
        et.push_back(pen.extra_toks[i]);
        ed.push_back(pen.extra_deltas[i]);
      }
    }
    if (!er.empty()) {
      const int n = (int)er.size();
      const size_t ib = (size_t)n * sizeof(int32_t);
      const size_t db = (size_t)n * sizeof(float);
      if (pen_offs_d_.n < ib) pen_offs_d_.alloc(ib);
      if (pen_cnts_d_.n < ib) pen_cnts_d_.alloc(ib);
      if (pen_f_d_.n < db) pen_f_d_.alloc(db);
      CUDA_CHECK(cudaMemcpyAsync(pen_offs_d_.p, er.data(), ib, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(pen_cnts_d_.p, et.data(), ib, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(pen_f_d_.p, ed.data(), db, cudaMemcpyHostToDevice, st));
      k::apply_extra_penalties_f32(model_.eng().logits_dev_mut(), V,
                                   pen_offs_d_.as<int32_t>(), pen_cnts_d_.as<int32_t>(),
                                   pen_f_d_.as<float>(), n, st);
    }
  }
}

void Runtime::apply_penalties_dev(int M) {
  apply_penalties_dev_slice(row_pen_, 0, M);
  row_pen_.clear();
}

void Runtime::apply_mask_dev_slice(const std::vector<float>& rmask, const std::vector<float>* rctx, int row0, int mc) {
  if (mask_host_.empty() || mc <= 0) return;
  const int n_slots = 1 + hive::tmask::kCtxLists;
  bool active_slot[1 + hive::tmask::kCtxLists] = {};
  bool any = false;
  auto check_vec = [&](const std::vector<float>& v, int n_ids) -> bool {
    if (n_ids <= 0 || v.empty()) return false;
    const int hi = std::min(row0 + mc, (int)v.size());
    for (int r = row0; r < hi; ++r) if (v[r] != 0.f) return true;
    return false;
  };
  if (check_vec(rmask, (int)mask_host_.size())) { active_slot[0] = true; any = true; }
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
    if (check_vec(rctx[k], (int)cond_host_[k].size())) { active_slot[1 + k] = true; any = true; }
  }
  if (!any) return;
  std::vector<float> flat((size_t)n_slots * mc, 0.f);
  for (int i = 0; i < mc && row0 + i < (int)rmask.size(); ++i) flat[i] = rmask[row0 + i];
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
    for (int i = 0; i < mc && row0 + i < (int)rctx[k].size(); ++i) flat[(size_t)(1 + k) * mc + i] = rctx[k][row0 + i];
  }
  const size_t fb = flat.size() * sizeof(float);
  if (mask_pen_d_.n < fb) mask_pen_d_.alloc(std::max(fb, (size_t)model_.eng().max_logits_rows() * n_slots * sizeof(float)));
  cudaStream_t st = model_.eng().stream();
  CUDA_CHECK(cudaMemcpyAsync(mask_pen_d_.p, flat.data(), fb, cudaMemcpyHostToDevice, st));
  const int V = model_.eng().cfg().vocab;
  float* lg = model_.eng().logits_dev_mut();
  const float* pd = mask_pen_d_.as<float>();
  if (active_slot[0]) k::mask_logits_f32(lg, mc, V, pd, mask_ids_d_.as<int32_t>(), (int)mask_host_.size(), st);
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
    if (active_slot[1 + k]) {
      k::mask_logits_f32(lg, mc, V, pd + (size_t)(1 + k) * mc, cond_ids_d_[k].as<int32_t>(), (int)cond_host_[k].size(), st);
    }
  }
}

void Runtime::apply_mask_dev(int rows) {
  apply_mask_dev_slice(row_mask_, row_ctx_, 0, rows);
  row_mask_.clear();
  for (auto& v : row_ctx_) v.clear();
}

void Runtime::cands_slice(int row0, int mc, int total_M, bool argmax_only, bool sync_now) {
  HIVE_CHECK(mc > 0 && mc <= model_.eng().max_logits_rows() && row0 + mc <= rows_cap_,
             "glimmer: candidate slice out of range");
  const int V = model_.eng().cfg().vocab;
  const int NC = opt_.sampler_cands;
  cudaStream_t st = model_.eng().stream();
  const float* dl = model_.eng().logits_dev();
  static const bool fast = env_on_or("HIVE_CANDS_FAST", true);
  const bool softcapped = model_.eng().cfg().softcap > 0.f;

  const size_t count = (size_t)mc * std::max(1, NC);
  const bool full = (NC > 0) && !argmax_only;
  int32_t* next = cand_results_.as<int32_t>();
  float* mx = reinterpret_cast<float*>(next + mc);
  float* sum = mx + mc;
  int32_t* idx = next + 3 * mc;
  float* val = reinterpret_cast<float*>(idx + count);
  int32_t* fallback = idx + 2 * count;

  if (row0 == 0) {
    cand_max_h_ = reinterpret_cast<float*>(next_h_ + total_M);
    cand_sum_h_ = cand_max_h_ + total_M;
    cand_idx_h_ = next_h_ + 3 * total_M;
    cand_val_h_ = reinterpret_cast<float*>(cand_idx_h_ + (size_t)total_M * std::max(1, NC));
  }

  if (full && std::memcmp(cand_it_shadow_.data() + row0, cand_it_h_ + row0, (size_t)mc * sizeof(float)) != 0) {
    std::memcpy(cand_it_shadow_.data() + row0, cand_it_h_ + row0, (size_t)mc * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(cand_it_dev_.as<float>() + row0, cand_it_h_ + row0,
                               (size_t)mc * sizeof(float), cudaMemcpyHostToDevice, st));
  }

  const float* it_d = cand_it_d_ + row0;
  const size_t words = 3 * (size_t)mc + 2 * count;
  const bool fused = fast && V >= 4096 && NC <= 2048 && (!full || !softcapped);
  const int chunk_cap = std::min(rows_cap_, model_.eng().max_logits_rows());

  auto select = [&] {
    const size_t part_b = (k::argmax_sumexp_part_floats(chunk_cap) * sizeof(float) + 255u) & ~size_t(255u);
    void* tk_ws = (cand_ws_.n > part_b) ? (cand_ws_.as<uint8_t>() + part_b) : nullptr;
    const size_t tk_ws_b = (cand_ws_.n > part_b) ? (cand_ws_.n - part_b) : 0;
    hive::k::topk_select_rows_t_ws(dl, mc, nullptr, V, NC, V, idx, NC, tk_ws, tk_ws_b, st);
    hive::k::gather_vals(dl, idx, mc, NC, V, val, st);
  };
  if (fused) {
    hive::k::sample_cands_fast(dl, mc, V, NC, it_d, argmax_only, cand_ws_.p, cand_ws_.n,
                               next, mx, sum, idx, val, fallback, st);
  } else if (full) {
    k::argmax_sumexp(dl, mc, V, cand_ws_.as<float>(), next, mx, sum, st, it_d);
    select();
  } else {
    hive::k::argmax_rows(dl, mc, V, next, st);
  }

  if (row0 == 0 && mc == total_M) {
    const size_t copy_words = full ? (words + (size_t)fused) : (size_t)mc;
    CUDA_CHECK(cudaMemcpyAsync(next_h_, next, copy_words * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (fused && full && next_h_[words] != 0) {
      select();
      CUDA_CHECK(cudaMemcpyAsync(cand_idx_h_, idx, 2 * count * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
    return;
  }

  CUDA_CHECK(cudaMemcpyAsync(next_h_ + row0, next, (size_t)mc * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  if (full) {
    CUDA_CHECK(cudaMemcpyAsync(cand_max_h_ + row0, mx, (size_t)mc * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(cand_sum_h_ + row0, sum, (size_t)mc * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(cand_idx_h_ + (size_t)row0 * NC, idx, count * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(cand_val_h_ + (size_t)row0 * NC, val, count * sizeof(float), cudaMemcpyDeviceToHost, st));
  }
  int32_t fb_flag = 0;
  if (fused && full) {
    CUDA_CHECK(cudaMemcpyAsync(&fb_flag, fallback, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (fb_flag != 0) {
      select();
      CUDA_CHECK(cudaMemcpyAsync(cand_idx_h_ + (size_t)row0 * NC, idx, count * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(cand_val_h_ + (size_t)row0 * NC, val, count * sizeof(float), cudaMemcpyDeviceToHost, st));
      if (sync_now) CUDA_CHECK(cudaStreamSynchronize(st));
    }
  } else if (sync_now) {
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

void Runtime::cands(int M, bool argmax_only) {
  cands_slice(0, M, M, argmax_only);
}

size_t Runtime::prefill_chunk_cap(size_t pos, size_t cap) const {
  static const int wave_chunk_env = env_int_or("HIVE_GLIMMER_WAVE_CHUNK", -1);
  if (wave_chunk_env == 0 || pos < 98304 || cap <= 1024) return cap;
  const int lim = (int)std::min<size_t>(cap, (size_t)model_.eng().max_chunk());
  const int wc = (wave_chunk_env > 0) ? std::clamp(wave_chunk_env, 512, lim) : k::attn_wave_chunk_tokens(lim);
  return (wc > 0 && (size_t)wc < cap) ? (size_t)wc : cap;
}

int32_t Runtime::forward(Seq& seq, const int32_t* ids, int M, const std::vector<ImageInput>* images,
                         std::vector<float>* logits_out, ForwardStats* stats, bool) {
  const double t0 = hive::mono_ms();
  const int V = model_.eng().cfg().vocab;
  std::vector<GlimmerImage> g_imgs;
  if (images && !images->empty()) {
    g_imgs.reserve(images->size());
    for (const auto& im : *images) {
      g_imgs.push_back({im.start, im.n_vit_h, im.n_vit_w, im.patches_dev});
    }
  }
  model_.eng().set_host_logits(false);
  model_.eng().prefill(seq, ids, M, nullptr, g_imgs.empty() ? nullptr : &g_imgs);
  seq.tokens.insert(seq.tokens.end(), ids, ids + M);
  seq.mtp_hidden_valid = model_.eng().mtp_on();
  apply_penalties_dev(1);
  apply_mask_dev(1);
  if (logits_out) {
    logits_out->resize(V);
    CUDA_CHECK(cudaMemcpyAsync(logits_out->data(), model_.eng().logits_dev(), (size_t)V * sizeof(float),
                               cudaMemcpyDeviceToHost, model_.eng().stream()));
  }
  cands(1, false);
  if (stats) {
    stats->row_hit.assign(1, 0);
    stats->row_cpu.assign(1, 0);
    stats->row_dma.assign(1, 0);
    stats->ms_total += hive::mono_ms() - t0;
  }
  return next_h_[0];
}

void Runtime::forward_batch(std::vector<Seq*>& seqs, const int32_t* ids, std::vector<int32_t>& next,
                            std::vector<std::vector<float>>* logits_out, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const int M = (int)seqs.size();
  const int V = model_.eng().cfg().vocab;
  const bool full_cands = batch_full_cands_;
  batch_full_cands_ = false;
  std::vector<GlimmerSeq*> raw(M);
  for (int i = 0; i < M; ++i) raw[i] = seqs[i];
  model_.eng().set_host_logits(false);
  model_.eng().decode(raw.data(), ids, M, nullptr);
  const bool mtp = model_.eng().mtp_on();
  for (int i = 0; i < M; ++i) {
    seqs[i]->tokens.push_back(ids[i]);
    seqs[i]->mtp_hidden_valid = mtp;
  }
  apply_penalties_dev(M);
  apply_mask_dev(M);
  if (logits_out) {
    logits_out->resize(M);
    cudaStream_t st = model_.eng().stream();
    for (int i = 0; i < M; ++i) {
      (*logits_out)[i].resize(V);
      CUDA_CHECK(cudaMemcpyAsync((*logits_out)[i].data(), model_.eng().logits_dev() + (size_t)i * V,
                                 (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
  }
  cands(M, logits_out == nullptr && !full_cands);
  next.assign(next_h_, next_h_ + M);
  if (stats) {
    stats->row_hit.assign(M, 0);
    stats->row_cpu.assign(M, 0);
    stats->row_dma.assign(M, 0);
    stats->ms_total += hive::mono_ms() - t0;
  }
}

void Runtime::mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts, std::vector<float>& conf,
                        ForwardStats* stats, const DraftSampling* sd, std::vector<hive::spec::Dist>* qd) {
  const double t0 = hive::mono_ms();
  Df2SampleSpec sp;
  if (sd) {
    sp.temperature = sd->temperature;
    sp.top_p = sd->top_p;
    sp.top_k = sd->top_k;
    sp.min_p = sd->min_p;
    sp.rng = sd->rng;
  }
  model_.eng().mtp_draft(seq, tok, mtp_block(), drafts, conf, sd ? &sp : nullptr, qd);
  probs_to_logodds(conf);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

void Runtime::mtp_draft_batch(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                              std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                              ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const int S = (int)seqs.size();
  std::vector<GlimmerSeq*> raw(S);
  for (int i = 0; i < S; ++i) raw[i] = seqs[i];
  const int kb = batch_draft_k(S, mtp_block(), mtp_batch_k_);
  model_.eng().mtp_draft_batch(raw.data(), toks.data(), S, kb, drafts, conf, nullptr, nullptr);
  for (auto& c : conf) probs_to_logodds(c);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

void Runtime::mtp_draft_batch_sampled(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                                      const std::vector<DraftSampling>& sd,
                                      std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                                      std::vector<std::vector<hive::spec::Dist>>& qd, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const int S = (int)seqs.size();
  std::vector<GlimmerSeq*> raw(S);
  std::vector<Df2SampleSpec> sp(S);
  for (int i = 0; i < S; ++i) {
    raw[i] = seqs[i];
    if (i < (int)sd.size()) {
      sp[i] = {sd[i].temperature, sd[i].top_p, sd[i].top_k, sd[i].min_p, sd[i].rng};
    }
  }
  const int kb = batch_draft_k(S, mtp_block(), mtp_batch_k_);
  model_.eng().mtp_draft_batch(raw.data(), toks.data(), S, kb, drafts, conf, &sp, &qd);
  for (auto& c : conf) probs_to_logodds(c);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
}

float* Runtime::verify_row(int row) {
  const int V = model_.eng().cfg().vocab;
  if (last_verify_chunked_) {
    // Recompute single row from cached final_norm activations when tot > max_logits_rows (c=17..64 rare tail miss).
    model_.eng().compute_logits_slice(row, 1);
    apply_penalties_dev_slice(last_row_pen_, row, 1);
    apply_mask_dev_slice(last_row_mask_, last_row_ctx_, row, 1);
    float* dst = model_.eng().logits_host_buf();
    CUDA_CHECK(cudaMemcpyAsync(dst, model_.eng().logits_dev(), (size_t)V * sizeof(float),
                               cudaMemcpyDeviceToHost, model_.eng().stream()));
    CUDA_CHECK(cudaStreamSynchronize(model_.eng().stream()));
    return dst;
  }
  float* dst = model_.eng().logits_host_buf() + (size_t)(row % 128) * V;
  CUDA_CHECK(cudaMemcpyAsync(dst, model_.eng().logits_dev() + (size_t)row * V,
                             (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, model_.eng().stream()));
  CUDA_CHECK(cudaStreamSynchronize(model_.eng().stream()));
  return dst;
}

void Runtime::forward_verify(Seq& seq, const int32_t* ids, int M, std::vector<float>& logits_rows, ForwardStats* stats) {
  std::vector<VerifyPart> parts{{&seq, ids, M}};
  forward_verify_batch(parts, logits_rows, stats);
}

std::span<float> Runtime::forward_verify_view(Seq& seq, const int32_t* ids, int M, ForwardStats* stats) {
  std::vector<VerifyPart> parts{{&seq, ids, M}};
  return forward_verify_batch_view(parts, stats);
}

void Runtime::forward_verify_batch(std::vector<VerifyPart>& parts, std::vector<float>& logits_rows, ForwardStats* stats) {
  auto sp = forward_verify_batch_view(parts, stats);
  if (!sp.empty()) {
    logits_rows.assign(sp.begin(), sp.end());
  } else {
    logits_rows.clear();
  }
}

std::span<float> Runtime::forward_verify_batch_view(std::vector<VerifyPart>& parts, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const int S = (int)parts.size();
  const int V = model_.eng().cfg().vocab;
  std::vector<GlimmerSeq*> raw(S);
  std::vector<int> M_arr(S);
  int tot = 0;
  for (int i = 0; i < S; ++i) {
    raw[i] = parts[i].seq;
    M_arr[i] = parts[i].M;
    tot += parts[i].M;
  }
  std::vector<int32_t> flat_ids;
  flat_ids.reserve(tot);
  for (int i = 0; i < S; ++i) flat_ids.insert(flat_ids.end(), parts[i].ids, parts[i].ids + parts[i].M);

  model_.eng().set_host_logits(false);
  const int chunk_lim = model_.eng().max_logits_rows();
  const bool chunked = (tot > chunk_lim);
  last_verify_chunked_ = chunked;
  model_.eng().verify_batch(raw.data(), M_arr.data(), S, flat_ids.data(), nullptr, /*compute_logits=*/!chunked);
  const bool mtp = model_.eng().mtp_on();
  for (int i = 0; i < S; ++i) {
    parts[i].seq->tokens.insert(parts[i].seq->tokens.end(), parts[i].ids, parts[i].ids + parts[i].M);
    parts[i].seq->mtp_hidden_valid = mtp;
  }

  std::span<float> out;
  if (!chunked) {
    apply_penalties_dev(tot);
    apply_mask_dev(tot);
    cands(tot, !verify_full_cands_);
    if (verify_logits_) {
      HIVE_CHECK(tot <= 128, "glimmer: full verify_logits copy exceeds 128-row host staging");
      float* h = model_.eng().logits_host_buf();
      CUDA_CHECK(cudaMemcpyAsync(h, model_.eng().logits_dev(), (size_t)tot * V * sizeof(float),
                                 cudaMemcpyDeviceToHost, model_.eng().stream()));
      CUDA_CHECK(cudaStreamSynchronize(model_.eng().stream()));
      out = std::span<float>(h, (size_t)tot * V);
    }
  } else {
    last_row_pen_ = std::move(row_pen_);
    row_pen_.clear();
    last_row_mask_ = std::move(row_mask_);
    row_mask_.clear();
    for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
      last_row_ctx_[k] = std::move(row_ctx_[k]);
      row_ctx_[k].clear();
    }
    HIVE_CHECK(!verify_logits_, "glimmer: chunked verify_batch (>256 rows) requires lazy rows mode");
    for (int r0 = 0; r0 < tot; r0 += chunk_lim) {
      const int mc = std::min(chunk_lim, tot - r0);
      model_.eng().compute_logits_slice(r0, mc);
      apply_penalties_dev_slice(last_row_pen_, r0, mc);
      apply_mask_dev_slice(last_row_mask_, last_row_ctx_, r0, mc);
      cands_slice(r0, mc, tot, !verify_full_cands_, /*sync_now=*/(r0 + mc >= tot));
    }
  }
  if (stats) {
    stats->row_hit.assign(tot, 0);
    stats->row_cpu.assign(tot, 0);
    stats->row_dma.assign(tot, 0);
    stats->ms_total += hive::mono_ms() - t0;
  }
  return out;
}

void Runtime::rollback(Seq&, int n_keep) {
  const int k[1] = {n_keep};
  model_.eng().rollback_batch(k, 1);
}

void Runtime::rollback_batch(const std::vector<int>& n_keep) {
  model_.eng().rollback_batch(n_keep.data(), (int)n_keep.size());
}

bool Runtime::mtp_draft_tree(Seq& seq, int32_t tok, const std::vector<int32_t>* sfx, int budget, int max_depth,
                             float temp, std::mt19937_64* rng, hive::tree::DraftTree& tree, ForwardStats* stats,
                             const hive::tree::TreeBuildOpts* opts) {
  const double t0 = hive::mono_ms();
  const int k = std::min(max_depth, mtp_block());
  const bool ok = model_.eng().mtp_draft_tree(seq, tok, k, budget, temp, rng, sfx, tree, opts);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  return ok;
}

void Runtime::forward_verify_tree(Seq& seq, const hive::tree::DraftTree& tree,
                                  std::vector<float>& logits_rows, ForwardStats* stats) {
  const double t0 = hive::mono_ms();
  const int B = tree.size();
  const int V = model_.eng().cfg().vocab;
  model_.eng().set_host_logits(false);
  last_verify_chunked_ = false;
  model_.eng().verify_tree(seq, tree, nullptr);
  seq.mtp_hidden_valid = model_.eng().mtp_on();
  apply_penalties_dev(B);
  apply_mask_dev(B);
  cands(B, !verify_full_cands_);
  if (verify_logits_) {
    logits_rows.resize((size_t)B * V);
    CUDA_CHECK(cudaMemcpyAsync(logits_rows.data(), model_.eng().logits_dev(), (size_t)B * V * sizeof(float),
                               cudaMemcpyDeviceToHost, model_.eng().stream()));
    CUDA_CHECK(cudaStreamSynchronize(model_.eng().stream()));
  } else {
    logits_rows.clear();
  }
  if (stats) {
    stats->row_hit.assign(B, 0);
    stats->row_cpu.assign(B, 0);
    stats->row_dma.assign(B, 0);
    stats->ms_total += hive::mono_ms() - t0;
  }
}

void Runtime::commit_tree(Seq& seq, const hive::tree::DraftTree& tree, const std::vector<int16_t>& acc_nodes) {
  model_.eng().commit_tree(seq, tree, acc_nodes);
  for (int16_t ni : acc_nodes) seq.tokens.push_back(tree.tok[ni]);
}

}  // namespace hive::glimmer::fam
