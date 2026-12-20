// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/qwen/hived_family.h"
#include "hive/image_reaper.h"

#include <algorithm>
#include <thread>
#include <cmath>
#include <cstring>
#include <map>
#include <string>

#include "hive/cache_reserve.h"
#include "hive/clock.h"
#include "hive/model_kernels.h"
#include "hive/qwen/qwen_kernels.h"
#include "hive/vram_limit.h"

namespace hive::qwen::fam {

namespace {
template <class T> T* pinned(size_t n) { void* p = nullptr; CUDA_CHECK(cudaMallocHost(&p, std::max<size_t>(n, 1) * sizeof(T))); return (T*)p; }
template <class T> T* pinned_mapped(size_t n, T** dev) {
  void* p = nullptr; CUDA_CHECK(cudaHostAlloc(&p, std::max<size_t>(n, 1) * sizeof(T), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer((void**)dev, p, 0)); return (T*)p;
}
}  // namespace

// ---- Model / ExpertStore ----------------------------------------------------------------------------------------------------------------
// Hybrid placement — layers [0, N) on the GPU, the rest on the CPU (QwenEngine's tail engine):
//   HIVE_QWEN_GPU_LAYERS = N fixes it; otherwise, under HIVE_VRAM_LIMIT_MB, N is the most layers whose dense weights fit beside the rest of
//   the startup (estimated as hived's plan does, hive/vram_limit.h, at its lowest knob settings — hived's plan then sets the knobs) and a
//   minimum expert cache (HIVE_QWEN_PLAN_CACHE_MB, default 256). Unset limit = every layer on the GPU.
static int gpu_layers_for(const std::string& ckpt) {
  if (const char* v = getenv("HIVE_QWEN_GPU_LAYERS"); v && *v) return atoi(v);
  const size_t limit = vram_limit::limit_bytes();
  if (!limit) return -1;
  const QwenConfig q = QwenConfig::load(ckpt);
  Checkpoint ck(ckpt);
  auto bytes_of = [&](const std::string& prefix, bool skip_experts) {
    size_t b = 0;
    for (const std::string& n : ck.names_with_prefix(prefix)) {
      if (skip_experts && n.find(".mlp.experts.") != std::string::npos) continue;
      if (n.find(".ple.ple_embedding.") != std::string::npos) continue;   // the PLE table stays in host RAM (or on the SSD)
      b += ck.get(n).nbytes;
    }
    return b;
  };
  const std::string P = "model.language_model.";
  std::vector<double> layer(q.n_layers);
  for (int l = 0; l < q.n_layers; ++l) layer[l] = (double)bytes_of(P + "layers." + std::to_string(l) + ".", true);
  // always on the GPU: lm_head and the final mixer (the embedding stays in host RAM)
  const double head = (double)bytes_of("lm_head.", false) + (double)bytes_of(P + "hyper_connection_mixer.", false);
  vram_limit::Knobs k;
  k.max_chunk = 1024; k.max_batch = 1; k.max_sessions = 1; k.mtp = false; k.max_ctx = 32768;
  const double cache = (getenv("HIVE_QWEN_PLAN_CACHE_MB") ? atof(getenv("HIVE_QWEN_PLAN_CACHE_MB")) : 256.0) * 1048576.0;
  const double room = (double)limit - (double)vram_limit::kCtxFallback - head - vram_limit::fixed_bytes(vram_limit::Family::Qwen, k) -
                      (double)cache_reserve_bytes() - cache;
  int n = 0;
  double used = 0;
  while (n < q.n_layers && used + layer[n] <= room) used += layer[n++];
  fprintf(stderr, "[qwen] VRAM limit %.0f MiB: %d of %d layers fit on the GPU (%.0f MiB of dense weights; room %.0f MiB after context %.0f, head %.0f, "
          "lowest-setting work buffers %.0f, reserve %.0f, cache %.0f MiB)%s\n", limit / 1048576.0, n, q.n_layers, used / 1048576.0, room / 1048576.0,
          vram_limit::kCtxFallback / 1048576.0, head / 1048576.0, vram_limit::fixed_bytes(vram_limit::Family::Qwen, k) / 1048576.0,
          cache_reserve_bytes() / 1048576.0, cache / 1048576.0, n < q.n_layers ? " — the rest run on the CPU" : "");
  return n >= q.n_layers ? -1 : std::max(1, n);
}
static std::unique_ptr<QwenModel> make_model(const std::string& ckpt) {
  const int n = gpu_layers_for(ckpt);
  // a CPU tail has no MTP (QwenModel skips it): say so to everything that reads the switch (hived's VRAM plan, the runtime)
  if (n >= 0 && n < QwenConfig::load(ckpt).n_layers) setenv("HIVE_QWEN_MTP_K", "0", 1);
  return std::make_unique<QwenModel>(ckpt, !(getenv("HIVE_QWEN_MTP_K") && strcmp(getenv("HIVE_QWEN_MTP_K"), "0") == 0), n);
}
Model::Model(const std::string& ckpt, int /*max_layer*/, int64_t /*max_ctx*/) : m_(make_model(ckpt)) {
  const QwenConfig& q = m_->cfg();
  cfg_.vocab = q.vocab; cfg_.n_layers = q.n_layers; cfg_.qm = m_.get();
  // hived's image admission: at most vision_max_tokens · downsample² patches per span (the server keeps every span within 8000 merged tokens)
  cfg_.vision_max_tokens = 8000; cfg_.vision_downsample = q.vision_merge;
  ckpt_ref_ = CkptRef(m_.get());
}

ExpertStore::ExpertStore(const Config& c, int, size_t cache_bytes, int cpu_threads, int, bool defer_slots) : threads_(std::max(1, cpu_threads)) {
  HIVE_CHECK(c.qm, "qwen store without a model");
  qm_ = c.qm;
  const QwenConfig& q = c.qm->cfg();
  const std::string probe = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
  if (c.qm->ckpt().has(probe) && c.qm->ckpt().get(probe).dtype == "F8_E4M3") {
    HIVE_CHECK(c.qm->gpu_layers() == q.n_layers, "qwen fp8 experts require all layers on the GPU");
    fp8_ = std::make_unique<QwenFp8Experts>(c.qm->ckpt(), q.n_layers, q.n_experts, q.hidden, q.moe_inter);
    lay_.total = fp8_->record_bytes();
    if (!defer_slots) { ensure_loaded(); fp8_->upload_vram(cache_bytes > 0 ? clamp_slots((int)(cache_bytes / lay_.total)) : -1); }
    return;
  }
  glm::ExpertSpec sp;
  sp.hidden = q.hidden; sp.inter = q.moe_inter; sp.n_routed = q.n_experts; sp.n_act = q.n_act; sp.limit = 0.f;  // plain SiLU (no clamp)
  for (int l = 0; l < c.qm->gpu_layers(); ++l) sp.moe_layers.push_back(l);   // every layer is MoE (a CPU tail holds its own experts)
  sp.ckpt = &c.qm->ckpt();
  x_ = std::make_unique<GlmExperts>(sp, 0, threads_, 8);
  lay_.total = x_->layout().total;
  if (!defer_slots && cache_bytes > 0) alloc_cache((int)(cache_bytes / lay_.total));
}
void ExpertStore::ensure_loaded() {
  if (loaded_) return;
  if (fp8_) fp8_->load_all(std::max(16, threads_));
  else x_->load_all(std::max(16, threads_));
  loaded_ = true;
}
// HIVE_QWEN_VRAM_MB: the process may use at most this much device memory in all — the expert slots get what the budget leaves after the
//   weights, the session pool and HIVE_CACHE_RESERVE_MB (the headroom the KV growth and the vision encoder take from)
int ExpertStore::clamp_slots(int slots) const {
  const int total_keys = fp8_ ? fp8_->n_keys() : x_->n_keys();
  slots = std::min(std::max(0, slots), total_keys);
  size_t budget = 0;
  if (runtime_budget_set_) {
    budget = runtime_budget_;
  } else if (const char* v = getenv("HIVE_QWEN_VRAM_MB"); v && *v && atof(v) > 0) {
    budget = (size_t)(atof(v) * 1048576.0);
  }
  if (budget > 0 && qm_) {
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t used = qm_->free_at_load() > fr ? qm_->free_at_load() - fr : 0;
    // the staging ring (allocated before the slots) is part of `used`; the reserve stays free
    const size_t left = budget > used + cache_reserve_bytes() ? budget - used - cache_reserve_bytes() : 0;
    const int cap = (int)(left / lay_.total);
    if (slots > cap) {
      fprintf(stderr, "[qwen] VRAM budget %.0f MiB: expert cache %d → %d slots (used %.0f MiB · reserve %.0f MiB)\n", budget / 1048576.0, slots, cap,
              used / 1048576.0, cache_reserve_bytes() / 1048576.0);
      slots = cap;
    }
  }
  return slots;
}

int ExpertStore::alloc_cache(int slots) {
  if (fp8_) {
    ensure_loaded();
    return fp8_->upload_vram(clamp_slots(slots));
  }
  const int n = x_->alloc_cache((size_t)clamp_slots(slots) * lay_.total);
  fprintf(stderr, "[qwen] expert cache: %d of %d experts can be resident (%.1f %%)%s\n", n, x_->n_keys(), 100.0 * n / std::max(1, x_->n_keys()),
          n >= x_->n_keys() ? " — every expert fits: decode routes on the device once they are loaded" : "");
  return n;
}

int Runtime::wake_restore(size_t reserve, std::string* why) {
  if (store_.is_fp8()) {
    int want = -1;
    const size_t rec = store_.fp8_ptr()->record_bytes();
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const int keys = store_.fp8_ptr()->n_keys();
    int phys_want = reserve > 0 ? (fr > reserve ? (int)((fr - reserve) / rec) : 0) : keys;
    const size_t budget = eng_->vram_budget();
    if (budget > 0) {
      const size_t fixed_and_kv = eng_->own_vram_bytes() - store_.fp8_ptr()->vram_bytes();
      const size_t res = reserve > 0 ? reserve : cache_reserve_bytes();
      const size_t left = budget > fixed_and_kv + res ? budget - fixed_and_kv - res : 0;
      want = std::min(phys_want, std::min(keys, (int)(left / rec)));
    } else {
      want = std::min(phys_want, keys);
    }
    const bool ok = store_.fp8_ptr()->wake_restore(want, why);
    eng_->clear_graphs();
    return ok ? store_.n_resident() : -1;
  }
  GlmExperts& x = store_.experts();
  // the slot count after the wake follows the startup rules: the free VRAM minus the reserve (HIVE_CACHE_FIT) or the count before the
  //   sleep, then the expert count and the VRAM budget (ExpertStore::clamp_slots) — GlmExperts::wake_alloc(-1) would apply neither
  int slots = x.slots_before_sleep();
  if (reserve > 0) {
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t ring = (size_t)x.staging_slots() * x.layout().total;  // allocated by wake_alloc before the slots
    slots = fr > reserve + ring ? (int)((fr - reserve - ring) / x.layout().total) : 0;
  }
  const int n = x.wake_alloc(store_.clamp_slots(slots), 0);
  eng_->clear_graphs();   // device buffers may have moved
  if (n < 0 && why) {
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    *why = "not enough free VRAM for the expert staging ring (free " + std::to_string((long long)(fr >> 20)) + " MiB)";
  }
  return n;
}

int Runtime::resize_vram_budget(size_t limit_bytes, size_t reserve_bytes, std::string* why) {
  if (store_.is_fp8()) {
    vision_.reset();
    CUDA_CHECK(cudaDeviceSynchronize());
    QwenFp8Experts* fp8 = store_.fp8_ptr();
    const int keys = fp8->n_keys();
    const size_t rec = fp8->record_bytes();
    const size_t res = reserve_bytes > 0 ? reserve_bytes : cache_reserve_bytes();
    const size_t cur_exp = fp8->vram_bytes();
    const size_t fixed_and_kv = eng_->own_vram_bytes() > cur_exp ? eng_->own_vram_bytes() - cur_exp : 0;
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t phys_avail = fr + cur_exp > res ? fr + cur_exp - res : 0;
    int want = keys;
    if (limit_bytes > 0) {
      if (limit_bytes < fixed_and_kv + (512ull << 20)) {
        if (why) {
          *why = "limit_mb (" + std::to_string((long long)(limit_bytes >> 20)) +
                 " MiB) is below fixed model+KV footprint (" + std::to_string((long long)(fixed_and_kv >> 20)) + " MiB)";
        }
        return -1;
      }
      const size_t budget_avail = limit_bytes > fixed_and_kv + res ? limit_bytes - fixed_and_kv - res : 0;
      want = std::min(keys, (int)(std::min(budget_avail, phys_avail) / rec));
    } else {
      want = std::min(keys, (int)(phys_avail / rec));
    }
    store_.set_runtime_budget(limit_bytes);
    eng_->set_vram_budget(limit_bytes);
    if (fp8->asleep()) return 0;
    const int got = fp8->resize_vram(want, eng_->stream());
    eng_->clear_graphs();
    return got;
  }
  GlmExperts* ex = store_.nvfp4_ptr();
  if (!ex || (!ex->vmm_enabled() && !ex->asleep())) {
    if (why) *why = "dynamic VRAM resize requires FP8 or VMM-backed NVFP4 expert cache";
    return -1;
  }
  vision_.reset();
  clear_vram_prefix_cache();
  CUDA_CHECK(cudaDeviceSynchronize());
  const int cap_slots = ex->asleep() ? ex->n_keys() : std::min(ex->n_keys(), ex->max_slots());
  const size_t rec = ex->layout().total;
  const size_t res = reserve_bytes > 0 ? reserve_bytes : cache_reserve_bytes();
  const size_t cur_exp = ex->vram_bytes();
  const size_t fixed_and_kv = eng_->own_vram_bytes() > cur_exp ? eng_->own_vram_bytes() - cur_exp : 0;
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const size_t phys_avail = fr + cur_exp > res ? fr + cur_exp - res : 0;
  int want = cap_slots;
  if (limit_bytes > 0) {
    if (limit_bytes < fixed_and_kv + (512ull << 20)) {
      if (why) {
        *why = "limit_mb (" + std::to_string((long long)(limit_bytes >> 20)) +
               " MiB) is below fixed model+KV footprint (" + std::to_string((long long)(fixed_and_kv >> 20)) + " MiB)";
      }
      return -1;
    }
    const size_t budget_avail = limit_bytes > fixed_and_kv + res ? limit_bytes - fixed_and_kv - res : 0;
    want = std::min(cap_slots, (int)(std::min(budget_avail, phys_avail) / rec));
  } else {
    want = std::min(cap_slots, (int)(phys_avail / rec));
  }
  store_.set_runtime_budget(limit_bytes);
  eng_->set_vram_budget(limit_bytes);
  if (ex->asleep()) return 0;
  const int before = ex->n_slots();
  const int got = ex->resize_vram(want);
  if (got != before) eng_->clear_graphs();
  if (got > before || (got >= ex->n_keys() && ex->n_resident() < ex->n_keys())) fill_cache();
  return got;
}

ExpertStore::CacheStats ExpertStore::cache_stats() const {
  CacheStats s;
  s.resident = s.unique = n_resident();
  const GlmCacheStats& g = stats();
  s.promotions = g.promoted; s.commits = g.promoted; s.evictions = g.evicted; s.h2d_records = g.promoted + g.streamed;
  return s;
}

// ---- Runtime ---------------------------------------------------------------------------------------------------------------
Runtime::Runtime(Model& model, ExpertStore& store, const void*, const RuntimeOptions& opt) : model_(model), store_(store), opt_(opt) {
  store_.ensure_loaded();
  eng_ = std::make_unique<QwenEngine>(model_.qm(), store_.nvfp4_ptr(), store_.fp8_ptr(), std::max(opt_.max_chunk, 64));
  static const int batch_k_cap = [] {
    const char* v = getenv("HIVE_QWEN_MTP_BATCH_K");
    return v && *v ? std::max(1, std::min(7, atoi(v))) : 4;
  }();
  const int per_seq = eng_->dflash2_on() ? 8 : std::max(4, std::min(batch_k_cap, eng_->mtp_k()) + 1);
  opt_.max_batch = std::max(1, std::min(opt_.max_batch, kDecRows / per_seq));  // decode / verify kernels take kDecRows (64) rows
  rows_cap_ = std::max(opt_.max_batch, eng_->mtp_on() ? eng_->mtp_k() + 1 : 1);
  // HIVE_MTP_BATCH (same switch as DeepSeek): hived verifies the drafts of several sequences in one step (forward_verify_batch) —
  //   linear-attention / PLE snapshots for max_batch parts, rows up to 8 (the decode kernels' M limit)
  {
    const char* mb = getenv("HIVE_MTP_BATCH");
    mtp_batch_ = mb && *mb && strcmp(mb, "0") != 0 && eng_->mtp_on() && opt_.max_batch >= 2;
    if (mtp_batch_) { eng_->enable_batch_verify(opt_.max_batch); rows_cap_ = std::max(rows_cap_, std::min(kDecRows, opt_.max_batch * (eng_->mtp_k() + 1))); }
  }
  const int NC = std::max(1, opt_.sampler_cands);
  cand_it_h_ = pinned<float>(rows_cap_);
  for (int i = 0; i < rows_cap_; ++i) cand_it_h_[i] = 1.f;
  cand_it_shadow_.assign(rows_cap_, 1.f);
  cand_it_dev_.alloc((size_t)rows_cap_ * sizeof(float));
  CUDA_CHECK(cudaMemcpy(cand_it_dev_.p, cand_it_h_, (size_t)rows_cap_ * sizeof(float), cudaMemcpyHostToDevice));
  cand_it_d_ = cand_it_dev_.as<float>();
  // The result layout is compacted for the actual row count by cands_dev.
  const size_t words = (size_t)rows_cap_ * (3 + 2 * size_t(NC)) + 1;
  next_h_ = pinned<int32_t>(words);
  cand_results_.alloc(words * sizeof(int32_t));
  logits_pin_ = pinned<float>((size_t)rows_cap_ * model_.qm().cfg().vocab);
  cand_ws_.alloc(std::max(k::sample_cands_ws_bytes(rows_cap_), k::topk_select_ws_bytes(rows_cap_)));
  // HIVE_LAYER_YIELD: hc-stream rows for the forwards run inside a yield while a chunked prefill keeps its rows in h_ — the largest of them
  //   is a short request hived admits there (below prefill_threshold rows) or a decode / verify step
  if (ly::parse_period(getenv("HIVE_LAYER_YIELD")) > 0) {
    eng_->alloc_yield_rows(std::max(opt_.prefill_threshold, rows_cap_));
    const char* v = getenv("HIVE_LAYER_YIELD_SMALL");
    ly_small_ = v && *v && strcmp(v, "0") != 0;
  }
  {
    const char* pfx = getenv("HIVE_QWEN_VRAM_PREFIX_CACHE_MB");
    const int pfx_mb = (pfx && *pfx) ? std::max(0, atoi(pfx)) : 2048;
    vram_prefix_budget_bytes_ = (size_t)pfx_mb << 20;
  }
  eng_->kv_reclaim_ = [this]() -> bool { return evict_one_vram_prefix(); };
  fprintf(stderr, "[qwen] runtime: family %s · max batch %d · chunk %d · context %lld · sampler candidates %d\n", kFamily, opt_.max_batch,
          std::max(opt_.max_chunk, 64), (long long)opt_.max_ctx, opt_.sampler_cands);
}

bool Runtime::evict_one_vram_prefix() const {
  if (vram_prefix_cache_.empty()) return false;
  CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  auto victim = std::min_element(vram_prefix_cache_.begin(), vram_prefix_cache_.end(),
                                 [](const VramPrefixEntry& a, const VramPrefixEntry& b) { return a.lru_tick < b.lru_tick; });
  vram_prefix_used_bytes_ -= std::min(vram_prefix_used_bytes_, victim->blob.n);
  vram_prefix_cache_.erase(victim);
  return true;
}

void Runtime::clear_vram_prefix_cache() const {
  vram_prefix_cache_.clear();
  vram_prefix_used_bytes_ = 0;
}

void Runtime::set_kv_reclaim(std::function<bool()> f) {
  eng_->kv_reclaim_ = [this, upstream = std::move(f)]() -> bool {
    if (evict_one_vram_prefix()) return true;
    return upstream ? upstream() : false;
  };
}

Runtime::~Runtime() {
  for (void* p : {(void*)cand_it_h_, (void*)next_h_, (void*)logits_pin_})
    if (p) cudaFreeHost(p);
  if (ckpt_thr_.joinable()) {
    { std::lock_guard<std::mutex> lk(ckpt_mu_); ckpt_stop_ = true; }
    ckpt_cv_.notify_all();
    ckpt_thr_.join();
  }
  for (int i = 0; i < 2; ++i) { if (cstage_[i]) cudaFreeHost(cstage_[i]); if (cstage_ev_[i]) cudaEventDestroy(cstage_ev_[i]); }
  if (ckpt_st_) cudaStreamDestroy(ckpt_st_);
  for (int i = 0; i < 2; ++i) { if (stage_[i]) cudaFreeHost(stage_[i]); if (stage_ev_[i]) cudaEventDestroy(stage_ev_[i]); }
}

// HIVE_QWEN_TRACE_HOST=1: one [qwen-host] line per session-level call (where a request's time goes before its prefill starts)
static bool trace_host() { static const bool on = getenv("HIVE_QWEN_TRACE_HOST") && atoi(getenv("HIVE_QWEN_TRACE_HOST")) > 0; return on; }

std::unique_ptr<Seq> Runtime::new_seq() const {
  const double t0 = hive::mono_ms();
  auto s = std::make_unique<Seq>();
  eng_->init_seq(*s, opt_.max_ctx);
  if (trace_host()) fprintf(stderr, "[qwen-host] new_seq %.2f ms\n", hive::mono_ms() - t0);
  return s;
}

void Runtime::reset_seq(Seq& s) const {
  const double t0 = hive::mono_ms();
  struct T { double t0; ~T() { if (trace_host()) fprintf(stderr, "[qwen-host] reset_seq %.2f ms\n", hive::mono_ms() - t0); } } tr{t0};
  s.ckpt_fence->wait();   // a checkpoint copy may still read the rows reset_seq releases
  eng_->reset_seq(s);
  s.generation = Seq::next_uid();
  s.engram_history.clear();
  s.mtp_hidden_valid = false;
}

// Image layout: per linear layer conv, state (whole) · the PLE conv state · rope coordinates [0, pos) · per attention layer k, v, ik rows
//   [0, pos) and group keys [0, pos/4) · with MTP: its k, v, ik, group-key rows and the last hidden stream.
// HIVE_CKPT_DELTA (the DeepSeek switch, as in the GLM family): when `base` is an earlier image of the same sequence (same generation, its
//   tokens a prefix of the sequence's), the rows it already holds are still exact — rows below a committed position are never rewritten —
//   so their segments are shared and only the new rows are copied. MTP rows are shared only below the base's mtp_written; the fixed-size
//   states change every step and are always copied.
// Session images live in pageable host memory: cudaMemcpy from / to it ran at ~2-3 GB/s (save_image 52 ms per finished c1 request, on
//   the next admission's path when the pool evicts). Two pinned 16 MiB staging buffers: the DMA of chunk i+1 overlaps the host copy of chunk i.
// host copy of a staging chunk on 4 threads (one thread ran ~8-10 GB/s incl. first-touch faults of the image buffers — a 64K prompt-end
//   checkpoint is ~2 GB, copied while the request decodes)
// Persistent worker pool (+ calling thread = up to 8 threads) for staged host copies: avoids spawning/joining OS threads per chunk.
namespace {
class CopyPool {
 public:
  static constexpr int kMaxT = 8;
  void copy(void* dst, const void* src, size_t n) {
    if (n < ((size_t)1 << 20)) { std::memcpy(dst, src, n); return; }
    std::lock_guard<std::mutex> call_lk(call_mu_);
    std::unique_lock<std::mutex> lk(mu_);
    if (!started_) {
      started_ = true;
      const int hw = (int)std::thread::hardware_concurrency();
      nt_ = std::max(1, std::min(kMaxT, hw >= 16 ? 8 : (hw >= 8 ? 4 : 2)));
      for (int t = 1; t < nt_; ++t) workers_[t - 1] = std::thread([this, t] { loop(t); });
    }
    if (nt_ <= 1) { lk.unlock(); std::memcpy(dst, src, n); return; }
    dst_ = static_cast<uint8_t*>(dst);
    src_ = static_cast<const uint8_t*>(src);
    n_ = n;
    part_ = (n / (size_t)nt_ + 4095) / 4096 * 4096;
    rem_ = nt_ - 1;
    ++gen_;
    lk.unlock();
    cv_.notify_all();
    const size_t n0 = std::min(n, part_);
    if (n0) std::memcpy(dst_, src_, n0);
    lk.lock();
    done_cv_.wait(lk, [&] { return rem_ == 0; });
  }
  ~CopyPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!started_) return;
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (int i = 0; i < nt_ - 1; ++i) if (workers_[i].joinable()) workers_[i].join();
  }
 private:
  void loop(int t) {
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return gen_ != seen; });
      seen = gen_;
      if (stop_) return;
      uint8_t* dst = dst_;
      const uint8_t* src = src_;
      const size_t n = n_, part = part_;
      lk.unlock();
      const size_t o = std::min(n, part * (size_t)t), e = std::min(n, part * (size_t)(t + 1));
      if (e > o) std::memcpy(dst + o, src + o, e - o);
      lk.lock();
      if (--rem_ == 0) done_cv_.notify_one();
    }
  }
  std::mutex call_mu_, mu_;
  std::condition_variable cv_, done_cv_;
  std::thread workers_[kMaxT - 1];
  int nt_ = 1;
  bool started_ = false, stop_ = false;
  uint64_t gen_ = 0;
  uint8_t* dst_ = nullptr;
  const uint8_t* src_ = nullptr;
  size_t n_ = 0, part_ = 0;
  int rem_ = 0;
};
}  // namespace
static void par_memcpy(void* dst, const void* src, size_t n) {
  // Checkpoint saves and restores must not serialize on the same worker lock.
  static thread_local CopyPool pool;
  pool.copy(dst, src, n);
}
void Runtime::stage_d2h(void* dst, const void* src, size_t n) const {
  constexpr size_t kChunk = (size_t)16 << 20;
  if (!stage_[0]) for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMallocHost(&stage_[i], kChunk)); CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming)); }
  cudaStream_t st = eng_->stream();
  const size_t nch = (n + kChunk - 1) / kChunk;
  auto issue = [&](size_t c) {
    const size_t off = c * kChunk, len = std::min(kChunk, n - off);
    CUDA_CHECK(cudaMemcpyAsync(stage_[c & 1], static_cast<const uint8_t*>(src) + off, len, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaEventRecord(stage_ev_[c & 1], st));
  };
  if (nch) issue(0);
  for (size_t c = 0; c < nch; ++c) {
    if (c + 1 < nch) issue(c + 1);
    CUDA_CHECK(cudaEventSynchronize(stage_ev_[c & 1]));
    const size_t off = c * kChunk, len = std::min(kChunk, n - off);
    par_memcpy(static_cast<uint8_t*>(dst) + off, stage_[c & 1], len);
  }
}
void Runtime::stage_h2d_begin() const {
  constexpr size_t kChunk = (size_t)16 << 20;
  if (!stage_[0]) for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMallocHost(&stage_[i], kChunk)); CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming)); }
  stage_slot_ = 0;
  stage_used_ = 0;
  stage_inflight_[0] = stage_inflight_[1] = false;
}
void Runtime::stage_h2d_push(void* dst, const void* src, size_t n) const {
  constexpr size_t kChunk = (size_t)16 << 20;
  cudaStream_t st = eng_->stream();
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  while (n > 0) {
    if (stage_used_ == 0 && stage_inflight_[stage_slot_]) {
      CUDA_CHECK(cudaEventSynchronize(stage_ev_[stage_slot_]));
      stage_inflight_[stage_slot_] = false;
    }
    const size_t room = kChunk - stage_used_;
    const size_t take = std::min(n, room);
    uint8_t* p = static_cast<uint8_t*>(stage_[stage_slot_]) + stage_used_;
    par_memcpy(p, s, take);
    CUDA_CHECK(cudaMemcpyAsync(d, p, take, cudaMemcpyHostToDevice, st));
    d += take;
    s += take;
    n -= take;
    stage_used_ += (take + 15) & ~size_t(15);
    if (stage_used_ + 16 > kChunk) {
      CUDA_CHECK(cudaEventRecord(stage_ev_[stage_slot_], st));
      stage_inflight_[stage_slot_] = true;
      stage_slot_ ^= 1;
      stage_used_ = 0;
    }
  }
}
void Runtime::stage_h2d_end() const {
  cudaStream_t st = eng_->stream();
  if (stage_used_ > 0) {
    CUDA_CHECK(cudaEventRecord(stage_ev_[stage_slot_], st));
    stage_inflight_[stage_slot_] = true;
    stage_used_ = 0;
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  stage_inflight_[0] = stage_inflight_[1] = false;
}
void Runtime::stage_h2d(void* dst, const void* src, size_t n) const {
  stage_h2d_begin();
  stage_h2d_push(dst, src, n);
  stage_h2d_end();
}

// device snapshot slot for a job's per-step buffers (2 slots; waits for a free one)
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
void Runtime::ckpt_worker() const {
  constexpr size_t kChunk = (size_t)16 << 20;
  CUDA_CHECK(cudaSetDevice(0));
  for (int i = 0; i < 2; ++i) { CUDA_CHECK(cudaMallocHost(&cstage_[i], kChunk)); CUDA_CHECK(cudaEventCreateWithFlags(&cstage_ev_[i], cudaEventDisableTiming)); }
  for (;;) {
    std::shared_ptr<CkptJob> job;
    {
      std::unique_lock<std::mutex> lk(ckpt_mu_);
      ckpt_cv_.wait(lk, [&] { return ckpt_stop_ || !ckpt_q_.empty(); });
      if (ckpt_q_.empty()) return;
      job = ckpt_q_.front(); ckpt_q_.pop_front();
    }
    CUDA_CHECK(cudaStreamWaitEvent(ckpt_st_, job->ready, 0));
    size_t c = 0;   // global chunk counter over all parts: staging buffer c & 1
    std::vector<std::pair<uint8_t*, size_t>> pend(2);
    auto drain = [&](int b) { if (pend[b].first) { CUDA_CHECK(cudaEventSynchronize(cstage_ev_[b])); par_memcpy(pend[b].first, cstage_[b], pend[b].second); pend[b] = {}; } };
    auto run_range = [&](size_t from, size_t to) {
      for (size_t idx = from; idx < to; ++idx) {
        auto& [dst, src, n] = job->parts[idx];
        for (size_t off = 0; off < n; off += kChunk, ++c) {
          const int b = (int)(c & 1);
          drain(b);   // the buffer's previous chunk is copied out before it is refilled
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
      // Copy device-snapshot (per-step) parts first, drain staging, and release the scratch slot immediately
      // so subsequent multi-chunk snapshots do not block while large immutable KV segments finish D2H.
      run_range(0, n_slot);
      drain(0); drain(1);
      { std::lock_guard<std::mutex> lk(ckpt_mu_); ckpt_busy_[job->slot] = false; }
      ckpt_cv_.notify_all();
      slot_released = true;
      run_range(n_slot, job->parts.size());
    } else {
      run_range(0, job->parts.size());
    }
    drain(0); drain(1);
    CUDA_CHECK(cudaEventDestroy(job->ready));
    if (!slot_released) {
      { std::lock_guard<std::mutex> lk(ckpt_mu_); ckpt_busy_[job->slot] = false; }
      ckpt_cv_.notify_all();
    }
    if (job->dep_fence) job->dep_fence->wait();
    job->img_fence->done();
    job->seq_fence->done();
  }
}

// A trailing format buffer changes the session-store shape key only for FP8 images, including empty sequences.
// BF16 images retain their original serialized fields and buffer count. Scales travel inside each KV head row.
constexpr uint32_t kQsaFp8ImageLayout[] = {0x38415351u, (uint32_t)kQsaKvHeads, (uint32_t)kQsaDim, (uint32_t)kQsaFp8Group, (uint32_t)kQsaFp8RowBytes};
bool fp8_image(const SeqImage& img) {
  if (img.bufs.empty() || img.bufs.back().size() != sizeof(kQsaFp8ImageLayout)) return false;
  size_t off = 0;
  for (const auto& sg : img.bufs.back().segments) {
    if (sg.n && std::memcmp(sg.data.get(), reinterpret_cast<const uint8_t*>(kQsaFp8ImageLayout) + off, sg.n) != 0) return false;
    off += sg.n;
  }
  return true;
}

void Runtime::save_image(const Seq& s, SeqImage& img, const SeqImage* base) const {
  const QwenConfig& c = model_.qm().cfg();
  const double t0 = hive::mono_ms();
  struct T { double t0; ~T() { if (trace_host()) fprintf(stderr, "[qwen-host] save_image %.2f ms\n", hive::mono_ms() - t0); } } tr{t0};
  const size_t n_bufs = s.conv.size() * 2 + (s.ple_state.p ? 1 : 0) + 1 + s.attn.size() * 4 + (s.h_last.p ? 5 : 0) +
                        (s.dflash2 ? 2 * QwenDFlash2Config::layers : 0) + (s.kv_fp8 ? 1 : 0);
  static const bool delta = [] { const char* v = getenv("HIVE_CKPT_DELTA"); return v && *v && strcmp(v, "0") != 0; }();
  if (!delta || !base || base == &img || base->generation != s.generation || base->pos > s.pos || base->bufs.size() != n_bufs ||
      fp8_image(*base) != s.kv_fp8 || base->tokens.size() > s.tokens.size() ||
      !std::equal(base->tokens.begin(), base->tokens.end(), s.tokens.begin())) base = nullptr;
  // HIVE_QWEN_CKPT_ASYNC (default on): the host copy runs on a worker thread and stream — the per-step state (conv, recurrent, PLE, last
  //   hidden) is first snapshotted on the device (~120 MB, ~0.1 ms); the KV rows below pos are never rewritten while the copy runs (reset_seq,
  //   load_image and ~Seq wait for it). A 64K prompt-end checkpoint (2.1 GB) cost the decode 1.3 s synchronous (pageable) / 0.27 s staged.
  static const bool async = !(getenv("HIVE_QWEN_CKPT_ASYNC") && strcmp(getenv("HIVE_QWEN_CKPT_ASYNC"), "0") == 0);
  // HIVE_QWEN_CKPT_CHAIN (default on): defer base->fence wait onto the async worker thread and copy per-step scratch parts first so the
  //   scratch slot frees immediately without stalling the engine thread between multi-chunk prefill snapshots.
  static const bool chain = !(getenv("HIVE_QWEN_CKPT_CHAIN") && strcmp(getenv("HIVE_QWEN_CKPT_CHAIN"), "0") == 0);
  if ((!async || !chain) && base && base->fence) base->fence->wait();   // its segments are shared below: their copies must be complete
  std::shared_ptr<CkptJob> job;
  std::vector<std::tuple<uint8_t*, const uint8_t*, size_t>> slot_parts_q, dev_parts_q;
  size_t mut_bytes = 0, kv_all = 0;
  bool snap_all = false;
  if (async) {
    for (size_t i = 0; i < s.conv.size(); ++i) mut_bytes += s.conv[i].n + s.state[i].n;
    mut_bytes += s.ple_state.n + s.h_last.n + 256 * 8;
    if (s.dflash2) {
      for (int l = 0; l < QwenDFlash2Config::layers; ++l)
        mut_bytes += s.dflash2->bytes_at(l, s.pos) * 2 + 512;
    }
    // short sessions: the KV rows are snapshotted on the device too (≤ HIVE_QWEN_CKPT_SNAP_MB in all, default 192 ≈ 2.4K tokens; a 1K-token image is 150 MB), so the job no longer reads
    //   the sequence and reset_seq / load_image need not wait for it — a pool eviction's copy blocked the next admission 33 ms (c1, 1K tokens)
    {
      const size_t Pp = (size_t)s.pos, rkv = qsa_kv_row_bytes(s.kv_fp8), ri = (size_t)c.idx_dim * 2, Rr = (size_t)c.idx_ratio;
      const size_t per_attn = 2 * Pp * rkv + Pp * ri + (Pp / Rr) * ri;
      kv_all = Pp * 12 + per_attn * (s.attn.size() + (s.h_last.p ? 1 : 0)) + 256 * (4 * s.attn.size() + 8);
      static const size_t budget = (size_t)(getenv("HIVE_QWEN_CKPT_SNAP_MB") ? atof(getenv("HIVE_QWEN_CKPT_SNAP_MB")) : 192.0) * 1048576;
      snap_all = mut_bytes + kv_all <= budget;
    }
    job = std::make_shared<CkptJob>();
    job->slot = ckpt_slot(snap_all ? mut_bytes + kv_all : mut_bytes);
  } else {
    CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
  }
  size_t snap_off = 0;
  auto snap = [&](const void* p, size_t n) -> const uint8_t* {   // device snapshot of a per-step buffer (main stream, ordered after its writers)
    uint8_t* d = ckpt_scratch_[job->slot].as<uint8_t>() + snap_off;
    CUDA_CHECK(cudaMemcpyAsync(d, p, n, cudaMemcpyDeviceToDevice, eng_->stream()));
    snap_off += (n + 255) / 256 * 256;
    return d;
  };
  SeqImage out;
  out.pos = s.pos; out.generation = s.generation; out.tokens = s.tokens; out.mtp_hidden_valid = s.mtp_hidden_valid; out.rope_delta = s.rope_delta;
  out.h_last_valid = s.h_last_valid; out.mtp_written = s.mtp_written;
  out.bufs.reserve(n_bufs);
  size_t copied = 0, total = 0;
  auto grab = [&](const void* p, size_t bytes, size_t keep, bool per_step = false) {  // keep = leading bytes of the base's buffer that are still exact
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
      std::shared_ptr<uint8_t> q = hive::reaped_bytes(bytes - prefix);   // freed off the engine thread (hive/image_reaper.h)
      if (job) {
        const uint8_t* src = static_cast<const uint8_t*>(p) + prefix;
        const bool use_slot = per_step || snap_all;
        if (use_slot) src = snap(src, bytes - prefix);
        if (chain) (use_slot ? slot_parts_q : dev_parts_q).emplace_back(q.get(), src, bytes - prefix);
        else job->parts.emplace_back(q.get(), src, bytes - prefix);
        job->keep.push_back(q);   // the piece outlives the copy even if the image is dropped first (reaper safety rule)
      } else {
        stage_d2h(q.get(), static_cast<const uint8_t*>(p) + prefix, bytes - prefix);
      }
      dst.segments.push_back({std::move(q), bytes - prefix});
      copied += bytes - prefix;
    }
    total += bytes;
    out.bufs.push_back(std::move(dst));
  };
  const size_t P = (size_t)s.pos, BP = base ? (size_t)base->pos : 0, R = (size_t)c.idx_ratio;
  const size_t BM = base ? (size_t)std::min<int64_t>(base->pos, base->mtp_written) : 0;
  const size_t row_kv = qsa_kv_row_bytes(s.kv_fp8), row_i = (size_t)c.idx_dim * 2;
  for (size_t i = 0; i < s.conv.size(); ++i) { grab(s.conv[i].p, s.conv[i].n, 0, true); grab(s.state[i].p, s.state[i].n, 0, true); }
  if (s.ple_state.p) grab(s.ple_state.p, s.ple_state.n, 0, true);
  grab(s.rope.p, P * 12, BP * 12);
  for (const AttnCache& a : s.attn) {
    grab(a.k.p, P * row_kv, BP * row_kv); grab(a.v.p, P * row_kv, BP * row_kv); grab(a.ik.p, P * row_i, BP * row_i);
    grab(a.gk.p, (P / R) * row_i, (BP / R) * row_i);
  }
  if (s.h_last.p) {
    grab(s.mtp.k.p, P * row_kv, BM * row_kv); grab(s.mtp.v.p, P * row_kv, BM * row_kv); grab(s.mtp.ik.p, P * row_i, BM * row_i);
    grab(s.mtp.gk.p, (P / R) * row_i, (BM / R) * row_i); grab(s.h_last.p, s.h_last.n, 0, true);
  }
  if (s.dflash2) {
    HIVE_CHECK(s.dflash2->length == s.pos, "qwen DFlash2 image during an incomplete forward");
    for (int l = 0; l < QwenDFlash2Config::layers; ++l) {
      const size_t df_bytes = s.dflash2->bytes_at(l, s.pos);
      const size_t df_keep = base && s.pos + QwenDFlash2Config::block <= s.dflash2->cap_l[l] ? s.dflash2->bytes_at(l, base->pos) : 0;
      grab(s.dflash2->key[l].p, df_bytes, df_keep, true);
      grab(s.dflash2->value[l].p, df_bytes, df_keep, true);
    }
  }
  if (s.kv_fp8) {
    HostImageBuffer tag;
    auto p = hive::reaped_bytes(sizeof(kQsaFp8ImageLayout));
    std::memcpy(p.get(), kQsaFp8ImageLayout, sizeof(kQsaFp8ImageLayout));
    tag.segments.push_back({std::move(p), sizeof(kQsaFp8ImageLayout)});
    out.bufs.push_back(std::move(tag));
    copied += sizeof(kQsaFp8ImageLayout); total += sizeof(kQsaFp8ImageLayout);
  }
  if (s.tail) { out.tail = s.tail->save_bytes(); for (const auto& t : out.tail) { copied += t.size(); total += t.size(); } }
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
    CUDA_CHECK(cudaEventRecord(job->ready, eng_->stream()));   // after the snapshots and every earlier write of the KV rows
    job->seq_fence = snap_all ? std::make_shared<CkptFence>() : s.ckpt_fence;   // snap_all: the job reads only the device snapshot
    job->img_fence = std::make_shared<CkptFence>();
    job->seq_fence->add(); job->img_fence->add();
    out.fence = job->img_fence;
    { std::lock_guard<std::mutex> lk(ckpt_mu_); ckpt_q_.push_back(job); }
    ckpt_cv_.notify_all();
  }
  img = std::move(out);
  // Pre-populate GPU-resident shared-prefix cache on fresh prefix snapshots (>=512 tokens) so even the very first cross-session reuse hits D2D (<0.5 ms).
  if (!base && vram_prefix_budget_bytes_ > 0 && s.generation != 0 && s.pos >= 512 && !s.tail && !s.dflash2) {
    bool exists = false;
    for (auto& e : vram_prefix_cache_) {
      if (e.generation == s.generation && e.pos == s.pos && e.kv_fp8 == s.kv_fp8 && e.tokens == s.tokens) {
        e.lru_tick = ++vram_prefix_tick_;
        exists = true;
        break;
      }
    }
    if (!exists) {
      const size_t n_pos = (size_t)s.pos, n_grp = n_pos / R;
      const size_t n_mtp = (size_t)std::max<int64_t>(0, std::min<int64_t>(s.mtp_written, s.pos));
      const size_t n_mgrp = n_mtp / R;
      size_t need = 0;
      for (size_t i = 0; i < s.conv.size(); ++i) need += s.conv[i].n + s.state[i].n;
      if (s.ple_state.p) need += s.ple_state.n;
      need += n_pos * 12;
      need += s.attn.size() * (n_pos * row_kv * 2 + n_pos * row_i + n_grp * row_i);
      if (s.h_last.p) {
        need += n_mtp * row_kv * 2 + n_mtp * row_i + n_mgrp * row_i;
        if (s.h_last_valid) need += s.h_last.n;
      }
      const size_t cap = std::min(vram_prefix_entry_cap_bytes_, vram_prefix_budget_bytes_);
      if (need > 0 && need <= cap) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > need + (3ull << 30)) {
          while (vram_prefix_used_bytes_ + need > vram_prefix_budget_bytes_ && evict_one_vram_prefix()) {}
          if (vram_prefix_used_bytes_ + need <= vram_prefix_budget_bytes_) {
            DevBuf blob;
            blob.alloc(need);
            cudaStream_t st = eng_->stream();
            uint8_t* dst = blob.as<uint8_t>();
            size_t off = 0;
            auto d2d_get = [&](const void* src, size_t n) {
              if (n > 0) CUDA_CHECK(cudaMemcpyAsync(dst + off, src, n, cudaMemcpyDeviceToDevice, st));
              off += n;
            };
            for (size_t i = 0; i < s.conv.size(); ++i) { d2d_get(s.conv[i].p, s.conv[i].n); d2d_get(s.state[i].p, s.state[i].n); }
            if (s.ple_state.p) d2d_get(s.ple_state.p, s.ple_state.n);
            d2d_get(s.rope.p, n_pos * 12);
            for (const AttnCache& a : s.attn) {
              d2d_get(a.k.p, n_pos * row_kv); d2d_get(a.v.p, n_pos * row_kv);
              d2d_get(a.ik.p, n_pos * row_i); d2d_get(a.gk.p, n_grp * row_i);
            }
            if (s.h_last.p) {
              d2d_get(s.mtp.k.p, n_mtp * row_kv); d2d_get(s.mtp.v.p, n_mtp * row_kv);
              d2d_get(s.mtp.ik.p, n_mtp * row_i); d2d_get(s.mtp.gk.p, n_mgrp * row_i);
              if (s.h_last_valid) d2d_get(s.h_last.p, s.h_last.n);
            }
            vram_prefix_used_bytes_ += need;
            vram_prefix_cache_.push_back(VramPrefixEntry{
                s.generation, s.pos, s.rope_delta, s.mtp_written, s.h_last_valid, s.kv_fp8, s.tokens, std::move(blob), ++vram_prefix_tick_,
            });
          }
        }
      }
    }
  }
  static const bool trace = getenv("HIVE_PROFILE") && atoi(getenv("HIVE_PROFILE")) > 0;
  if (trace)
    fprintf(stderr, "[qwen-ckpt] pos %lld base %lld · copied %.1f of %.1f MB · %.1f ms\n", (long long)s.pos, base ? (long long)base->pos : -1LL, copied / 1e6,
            total / 1e6, hive::mono_ms() - t0);
}

void Runtime::load_image(Seq& s, const SeqImage& img) const {
  const double t0 = hive::mono_ms();
  struct T { double t0; ~T() { if (trace_host()) fprintf(stderr, "[qwen-host] load_image %.2f ms\n", hive::mono_ms() - t0); } } tr{t0};
  if (fp8_image(img) != s.kv_fp8) throw std::runtime_error("qwen image KV format mismatch (HIVE_QWEN_KV_FP8)");
  HIVE_CHECK(img.pos <= s.cap, "qwen image longer than the sequence capacity");
  const QwenConfig& c = model_.qm().cfg();
  const size_t row_kv = qsa_kv_row_bytes(s.kv_fp8), row_i = (size_t)c.idx_dim * 2, R = (size_t)c.idx_ratio;

  // Fast D2D hit in GPU-resident shared-prefix cache (<0.5 ms vs 20-50 ms PCIe H2D).
  if (vram_prefix_budget_bytes_ > 0 && img.generation != 0 && img.pos > 0 && !s.tail && !s.dflash2) {
    for (auto& e : vram_prefix_cache_) {
      if (e.generation == img.generation && e.pos == img.pos && e.kv_fp8 == s.kv_fp8 && e.tokens == img.tokens) {
        s.ckpt_fence->wait();
        eng_->kv_reserve(s, std::min<int64_t>(s.cap, img.pos + QwenEngine::kKvSlack));
        cudaStream_t st = eng_->stream();
        const uint8_t* src = e.blob.as<uint8_t>();
        size_t off = 0;
        auto d2d_put = [&](void* dst, size_t n) {
          if (n > 0) CUDA_CHECK(cudaMemcpyAsync(dst, src + off, n, cudaMemcpyDeviceToDevice, st));
          off += n;
        };
        const size_t n_pos = (size_t)e.pos;
        const size_t n_grp = n_pos / R;
        const size_t n_mtp = (size_t)std::max<int64_t>(0, std::min<int64_t>(e.mtp_written, e.pos));
        const size_t n_mgrp = n_mtp / R;
        for (size_t i = 0; i < s.conv.size(); ++i) { d2d_put(s.conv[i].p, s.conv[i].n); d2d_put(s.state[i].p, s.state[i].n); }
        if (s.ple_state.p) d2d_put(s.ple_state.p, s.ple_state.n);
        d2d_put(s.rope.p, n_pos * 12);
        for (AttnCache& a : s.attn) {
          d2d_put(a.k.p, n_pos * row_kv); d2d_put(a.v.p, n_pos * row_kv);
          d2d_put(a.ik.p, n_pos * row_i); d2d_put(a.gk.p, n_grp * row_i);
        }
        if (s.h_last.p) {
          d2d_put(s.mtp.k.p, n_mtp * row_kv); d2d_put(s.mtp.v.p, n_mtp * row_kv);
          d2d_put(s.mtp.ik.p, n_mtp * row_i); d2d_put(s.mtp.gk.p, n_mgrp * row_i);
          if (e.h_last_valid) d2d_put(s.h_last.p, s.h_last.n);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        e.lru_tick = ++vram_prefix_tick_;
        s.pos = e.pos; s.tokens = e.tokens; s.generation = e.generation; s.broken = false; s.rope_delta = e.rope_delta;
        s.engram_history.clear();
        s.h_last_valid = e.h_last_valid && s.h_last.p; s.mtp_written = e.mtp_written; s.mtp_hidden_valid = eng_->draft_ready(s);
        return;
      }
    }
  }

  if (img.fence) img.fence->wait();   // its copies finished
  s.ckpt_fence->wait();               // no copy still reads this sequence's rows (they are rewritten below)
  eng_->kv_reserve(s, std::min<int64_t>(s.cap, img.pos + QwenEngine::kKvSlack));
  // HIVE_QWEN_LOAD_INPLACE (default on): when restoring an image from the same sequence lineage (same generation,
  //   not broken, matching prefix tokens), the append-only GPU KV/RoPE/MTP rows below the common prefix are already
  //   exact in VRAM and need not be re-uploaded from host memory. Only the mutable per-step states (conv, recurrent,
  //   PLE, h_last) and any unshared suffix rows are copied H2D.
  static const bool inplace = !(getenv("HIVE_QWEN_LOAD_INPLACE") && strcmp(getenv("HIVE_QWEN_LOAD_INPLACE"), "0") == 0);
  size_t keep_pos = 0, keep_mtp = 0;
  if (inplace && !s.broken && s.generation != 0 && s.generation == img.generation && s.pos > 0 && img.pos > 0 &&
      s.tokens.size() >= (size_t)s.pos && img.tokens.size() >= (size_t)img.pos) {
    const size_t lim = (size_t)std::min(s.pos, img.pos);
    size_t m = 0;
    while (m < lim && s.tokens[m] == img.tokens[m]) ++m;
    const bool mapped_ok = s.rope.mapped >= m * 12 &&
                           (s.attn.empty() || (s.attn[0].k.mapped >= m * row_kv && s.attn[0].ik.mapped >= m * row_i));
    if (mapped_ok) {
      keep_pos = m;
      keep_mtp = (size_t)std::min<int64_t>({(int64_t)keep_pos, s.mtp_written, img.mtp_written});
    }
  }
  const size_t n_bufs = img.bufs.size() - (s.kv_fp8 ? 1 : 0);
  stage_h2d_begin();
  size_t k = 0, copied = 0, total = 0;
  auto put = [&](void* p, size_t cap, size_t skip = 0) {
    HIVE_CHECK(k < n_bufs && img.bufs[k].size() <= cap, "qwen image layout mismatch");
    const size_t bsz = img.bufs[k].size();
    skip = std::min(skip, bsz);
    size_t off = 0;
    for (const auto& sg : img.bufs[k].segments) {
      const size_t end = off + sg.n;
      if (end > skip) {
        const size_t s_off = skip > off ? skip - off : 0;
        const size_t n = sg.n - s_off;
        stage_h2d_push(static_cast<uint8_t*>(p) + off + s_off, sg.data.get() + s_off, n);
        copied += n;
      }
      off = end;
    }
    total += bsz;
    ++k;
  };
  for (size_t i = 0; i < s.conv.size(); ++i) { put(s.conv[i].p, s.conv[i].n); put(s.state[i].p, s.state[i].n); }
  if (s.ple_state.p) put(s.ple_state.p, s.ple_state.n);
  put(s.rope.p, s.rope.mapped, keep_pos * 12);
  for (AttnCache& a : s.attn) {
    put(a.k.p, a.k.mapped, keep_pos * row_kv); put(a.v.p, a.v.mapped, keep_pos * row_kv);
    put(a.ik.p, a.ik.mapped, keep_pos * row_i); put(a.gk.p, a.gk.mapped, (keep_pos / R) * row_i);
  }
  if (s.h_last.p) {
    put(s.mtp.k.p, s.mtp.k.mapped, keep_mtp * row_kv); put(s.mtp.v.p, s.mtp.v.mapped, keep_mtp * row_kv);
    put(s.mtp.ik.p, s.mtp.ik.mapped, keep_mtp * row_i); put(s.mtp.gk.p, s.mtp.gk.mapped, (keep_mtp / R) * row_i);
    put(s.h_last.p, s.h_last.n);
  }
  if (s.dflash2) {
    for (int l = 0; l < QwenDFlash2Config::layers; ++l) {
      put(s.dflash2->key[l].p, s.dflash2->key[l].mapped);
      put(s.dflash2->value[l].p, s.dflash2->value[l].mapped);
    }
    s.dflash2->length = img.pos;
  }
  stage_h2d_end();
  HIVE_CHECK(k == n_bufs, "qwen image layout mismatch (count)");
  HIVE_CHECK(!s.tail == img.tail.empty(), "qwen image layout mismatch (CPU-tail state)");
  if (s.tail) s.tail->load_bytes(img.tail);
  s.pos = img.pos; s.tokens = img.tokens; s.generation = img.generation; s.broken = false; s.rope_delta = img.rope_delta;
  s.engram_history.clear();
  s.h_last_valid = img.h_last_valid && s.h_last.p; s.mtp_written = img.mtp_written; s.mtp_hidden_valid = eng_->draft_ready(s);

  // Populate GPU-resident shared-prefix cache for hot non-inplace loads (>=512 tokens) when physical VRAM has comfortable headroom.
  if (keep_pos == 0 && vram_prefix_budget_bytes_ > 0 && img.generation != 0 && img.pos >= 512 && !s.tail && !s.dflash2) {
    const size_t n_pos = (size_t)s.pos;
    const size_t n_grp = n_pos / R;
    const size_t n_mtp = (size_t)std::max<int64_t>(0, std::min<int64_t>(s.mtp_written, s.pos));
    const size_t n_mgrp = n_mtp / R;
    size_t need = 0;
    for (size_t i = 0; i < s.conv.size(); ++i) need += s.conv[i].n + s.state[i].n;
    if (s.ple_state.p) need += s.ple_state.n;
    need += n_pos * 12;
    need += s.attn.size() * (n_pos * row_kv * 2 + n_pos * row_i + n_grp * row_i);
    if (s.h_last.p) {
      need += n_mtp * row_kv * 2 + n_mtp * row_i + n_mgrp * row_i;
      if (s.h_last_valid) need += s.h_last.n;
    }
    const size_t cap = std::min(vram_prefix_entry_cap_bytes_, vram_prefix_budget_bytes_);
    if (need > 0 && need <= cap) {
      size_t fr = 0, tot = 0;
      if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > need + (3ull << 30)) {
        while (vram_prefix_used_bytes_ + need > vram_prefix_budget_bytes_ && evict_one_vram_prefix()) {}
        if (vram_prefix_used_bytes_ + need <= vram_prefix_budget_bytes_) {
          DevBuf blob;
          blob.alloc(need);
          cudaStream_t st = eng_->stream();
          uint8_t* dst = blob.as<uint8_t>();
          size_t off = 0;
          auto d2d_get = [&](const void* src, size_t n) {
            if (n > 0) CUDA_CHECK(cudaMemcpyAsync(dst + off, src, n, cudaMemcpyDeviceToDevice, st));
            off += n;
          };
          for (size_t i = 0; i < s.conv.size(); ++i) { d2d_get(s.conv[i].p, s.conv[i].n); d2d_get(s.state[i].p, s.state[i].n); }
          if (s.ple_state.p) d2d_get(s.ple_state.p, s.ple_state.n);
          d2d_get(s.rope.p, n_pos * 12);
          for (const AttnCache& a : s.attn) {
            d2d_get(a.k.p, n_pos * row_kv); d2d_get(a.v.p, n_pos * row_kv);
            d2d_get(a.ik.p, n_pos * row_i); d2d_get(a.gk.p, n_grp * row_i);
          }
          if (s.h_last.p) {
            d2d_get(s.mtp.k.p, n_mtp * row_kv); d2d_get(s.mtp.v.p, n_mtp * row_kv);
            d2d_get(s.mtp.ik.p, n_mtp * row_i); d2d_get(s.mtp.gk.p, n_mgrp * row_i);
            if (s.h_last_valid) d2d_get(s.h_last.p, s.h_last.n);
          }
          CUDA_CHECK(cudaStreamSynchronize(st));
          vram_prefix_used_bytes_ += need;
          vram_prefix_cache_.push_back(VramPrefixEntry{
              s.generation, s.pos, s.rope_delta, s.mtp_written, s.h_last_valid, s.kv_fp8, s.tokens, std::move(blob), ++vram_prefix_tick_,
          });
        }
      }
    }
  }
  static const bool trace = getenv("HIVE_PROFILE") && atoi(getenv("HIVE_PROFILE")) > 0;
  if (trace)
    fprintf(stderr, "[qwen-ckpt] load pos %lld keep %zu (mtp %zu) · copied %.1f of %.1f MB · %.1f ms\n", (long long)img.pos, keep_pos, keep_mtp,
            copied / 1e6, total / 1e6, hive::mono_ms() - t0);
}

// Every expert fits the cache (the whole card, no budget): the slots are allocated after this runtime (hived sizes them after the session
//   pool), so the missing records are copied in on the first call that finds room for all of them — and again after the cache shrank for a
//   long context and grew back. Decode then routes on the device (QwenEngine::moe_device).
void Runtime::fill_cache() {
  if (store_.is_fp8()) return;
  GlmExperts& x = store_.experts();
  // mapped device routing (QwenEngine, HIVE_QWEN_MAPPED_ROUTE) with a cache that cannot hold every expert: its free slots are filled (every
  //   layer alike, expert ids in turn — no scores yet at startup); the step bookkeeping then promotes the hot ones
  if (!x.asleep() && x.n_slots() < x.n_keys() && eng_ && eng_->mapped_route() && x.n_resident() < x.n_slots() - x.n_pending()) {
    std::vector<int32_t> keys;
    const int E = x.n_experts(), L = x.n_moe_layers();
    for (int e = 0; e < E; ++e) for (int li = 0; li < L; ++li) if (x.slot_of(li * E + e) < 0) keys.push_back(li * E + e);
    const double t0 = hive::mono_ms();
    const int n = x.warm_from_keys(keys);
    if (n > 0)
      fprintf(stderr, "[qwen] expert cache warmed: %d experts loaded in %.1f s (%d / %d resident, %d slots)\n", n, (hive::mono_ms() - t0) / 1000,
              x.n_resident(), x.n_keys(), x.n_slots());
    return;
  }
  if (x.asleep() || x.n_slots() < x.n_keys()) return;
  if (x.n_resident() == x.n_keys()) return;
  std::vector<int32_t> miss;
  for (int k = 0; k < x.n_keys(); ++k) if (x.slot_of(k) < 0) miss.push_back(k);
  const double t0 = hive::mono_ms();
  const int n = x.warm_from_keys(miss);
  fprintf(stderr, "[qwen] expert cache filled: %d of %zu missing experts loaded in %.1f s (%d / %d resident)\n", n, miss.size(), (hive::mono_ms() - t0) / 1000,
          x.n_resident(), x.n_keys());
}

void Runtime::quiesce_after_host_error() { cudaStreamSynchronize(eng_->stream()); }

void Runtime::ensure_vision() {
  if (vision_) return;
  const double t0 = hive::mono_ms();
  eng_->make_room((size_t)1100 << 20);  // the weights are ~0.9 GB (BF16)
  vision_ = std::make_unique<QwenVision>(model_.qm());
  fprintf(stderr, "[qwen] vision encoder loaded: %.0f MiB in %.0f ms\n", vision_->weight_bytes() / 1048576.0, hive::mono_ms() - t0);
}

// HIVE_QWEN_PROF (measurement only): per call kind (decode by rows, verify by rows, draft), the wall time of hived's calls and the expert
//   counters, accumulated and printed every 400 calls of a kind. Engine thread only.
namespace {
struct ProfKind {
  long n = 0;
  double wall = 0, moe = 0;
  GlmCacheStats x;
  long dev = 0;
};
std::map<std::string, ProfKind>& prof_kinds() { static std::map<std::string, ProfKind> m; return m; }
bool prof_on() { static const bool on = getenv("HIVE_QWEN_PROF") && atoi(getenv("HIVE_QWEN_PROF")) > 0; return on; }
void prof_add(const std::string& kind, double wall, const QwenForwardStats& e0, const QwenForwardStats& e1, const GlmCacheStats& x0, const GlmCacheStats& x1) {
  ProfKind& k = prof_kinds()[kind];
  ++k.n; k.wall += wall; k.moe += e1.ms_moe - e0.ms_moe; k.dev += e1.device_route_steps - e0.device_route_steps;
  auto dx = [&](uint64_t GlmCacheStats::*f) { k.x.*f += x1.*f - x0.*f; };
  for (auto f : {&GlmCacheStats::routed, &GlmCacheStats::hit, &GlmCacheStats::cpu, &GlmCacheStats::promoted, &GlmCacheStats::cpu_jobs}) dx(f);
  auto dt = [&](double GlmCacheStats::*f) { k.x.*f += x1.*f - x0.*f; };
  for (auto f : {&GlmCacheStats::ms_cpu, &GlmCacheStats::ms_layer}) dt(f);
  if (k.n % 400) return;
  const double n = (double)k.n;
  fprintf(stderr, "[qwen-prof] %s · calls %ld · wall %.2f ms/call · device-routed %.0f %% · hit %.1f %% of %.1f routed/call · cpu %.1f/call · "
                  "host MoE %.2f ms/call (CPU experts %.2f) · promoted %.2f/call\n",
          kind.c_str(), k.n, k.wall / n, 100.0 * k.dev / n, k.x.routed ? 100.0 * k.x.hit / k.x.routed : 0.0, k.x.routed / n, k.x.cpu / n, k.moe / n,
          k.x.ms_cpu / n, k.x.promoted / n);
}
}  // namespace

void Runtime::stats_delta(ForwardStats* st, const GlmCacheStats& b) const {
  if (!st) return;
  const GlmCacheStats& a = store_.stats();
  st->n_routed += (int)(a.routed - b.routed); st->n_hit += (int)(a.hit - b.hit); st->n_cpu += (int)(a.cpu - b.cpu);
  st->n_streamed += (int)(a.streamed - b.streamed); st->n_promoted += (int)(a.promoted - b.promoted);
}

// HIVE_PROFILE=N [call-host <kind>] (hived_family.h CallHost)
void Runtime::call_host(int kind, int rows, double t0, double eng_ms, double logits_ms, double cands_ms) {
  static const int every = getenv("HIVE_PROFILE") ? std::max(0, atoi(getenv("HIVE_PROFILE"))) : 0;
  if (every <= 0) return;
  static const char* const names[3] = {"decode", "verify", "verify-batch"};
  CallHost& c = call_host_[kind];
  const double t1 = hive::mono_ms();
  ++c.n; c.rows += rows; c.eng += eng_ms; c.logits += logits_ms; c.cands += cands_ms; c.total += t1 - t0;
  if (c.n < every) return;
  const double n = (double)c.n;
  fprintf(stderr, "[call-host %s] calls %ld · rows %.2f · eng %.3f · logits %.3f · cands %.3f · rest %.3f ms/call\n", names[kind], c.n, c.rows / n, c.eng / n,
          c.logits / n, c.cands / n, (c.total - c.eng - c.logits - c.cands) / n);
  c = CallHost{};
}

// HIVE_TRACE_CACHE (the DeepSeek switch and line format — tools/hive_monitor.py): one [cache] line per decode / verify step, with the VRAM
//   headroom every 64 steps and the wall time of the step (hived's call, candidates included)
void Runtime::cache_line(int M, const GlmCacheStats& b, double t0) {
  static const bool on = getenv("HIVE_TRACE_CACHE") && *getenv("HIVE_TRACE_CACHE") && strcmp(getenv("HIVE_TRACE_CACHE"), "0") != 0;
  if (!on) return;
  const GlmCacheStats& a = store_.stats();
  size_t vfree = 0, vtot = 0;
  if ((cache_step_ & 63) == 0) cudaMemGetInfo(&vfree, &vtot);
  fprintf(stderr, "[cache] step %ld M=%d routed %d hit %d cpu %d streamed %d · resident %d pending %d / %d%s · wall %.2f ms\n", cache_step_, M,
          (int)(a.routed - b.routed), (int)(a.hit - b.hit), (int)(a.cpu - b.cpu), (int)(a.streamed - b.streamed), store_.n_resident(), store_.n_pending(), store_.n_slots(),
          vtot ? (" · vram free " + std::to_string(vfree >> 20) + " MiB").c_str() : "", hive::mono_ms() - t0);
  ++cache_step_;
}

// answer-span token filter: every decode / verify call is armed while the engine holds a list (flags of rows hived did not set = 0), so the
//   captured graphs hold the masking kernel
const std::vector<int32_t>* Runtime::token_mask() const { return eng_->token_mask().empty() ? nullptr : &eng_->token_mask(); }
const std::vector<uint8_t>* Runtime::token_ctx() const { return eng_->token_ctx().empty() ? nullptr : &eng_->token_ctx(); }
float Runtime::token_eng_cap() const { return eng_->token_eng_cap(); }
float Runtime::token_para_cap() const { return eng_->token_para_cap(); }
void Runtime::arm_mask(int rows) {
  if (eng_->token_mask().empty()) { row_mask_.clear(); for (auto& v : row_ctx_) v.clear(); return; }
  const size_t n = (size_t)rows;
  row_mask_.resize(std::max(row_mask_.size(), n), 0.f);
  const float* ctx[hive::tmask::kCtxLists];
  for (int k = 0; k < hive::tmask::kCtxLists; ++k) { row_ctx_[k].resize(std::max(row_ctx_[k].size(), n), 0.f); ctx[k] = row_ctx_[k].data(); }
  eng_->arm_mask(row_mask_.data(), rows, ctx);
  row_mask_.clear(); for (auto& v : row_ctx_) v.clear();
}

void Runtime::apply_penalties_dev(int rows) {
  if (!pen_armed_) return;
  pen_armed_ = false;
  if (pen_batch_.empty() || rows <= 0) return;
  const int V = model_.qm().cfg().vocab;
  cudaStream_t st = eng_->stream();
  float* lg = eng_->logits_dev_mut();
  auto ensure_buf = [](DevBuf& b, size_t bytes) {
    if (bytes > b.n) b.alloc(std::max(bytes, b.n * 2));
  };
  if (!pen_batch_.base_ids.empty()) {
    const size_t nb = pen_batch_.base_ids.size();
    // Reuse only the byte-identical prefix, even across reordered batches.
    auto upload_changes = [&](DevBuf& buf, auto& resident, const auto& values) {
      using T = typename std::decay_t<decltype(values)>::value_type;
      size_t first = 0;
      if (buf.n >= nb * sizeof(T)) {
        const size_t common = std::min(nb, resident.size());
        while (first < common && std::memcmp(&resident[first], &values[first], sizeof(T)) == 0) ++first;
      }
      if (first == nb) return;
      resident.resize(first);
      ensure_buf(buf, nb * sizeof(T));
      CUDA_CHECK(cudaMemcpyAsync(buf.as<T>() + first, values.data() + first,
                                 (nb - first) * sizeof(T), cudaMemcpyHostToDevice, st));
      resident.insert(resident.end(), values.begin() + first, values.end());
    };
    upload_changes(pen_ids_d_, resident_pen_ids_, pen_batch_.base_ids);
    upload_changes(pen_del_d_, resident_pen_deltas_, pen_batch_.base_deltas);
    const int32_t* ids_d = pen_ids_d_.as<int32_t>();
    const float* del_d = pen_del_d_.as<float>();
    for (const auto& s : pen_batch_.seqs) {
      const int r0 = std::max(0, s.row_begin);
      const int r1 = std::min(rows, s.row_end);
      if (r1 > r0 && s.count > 0)
        qwen::apply_seq_penalties(lg, V, r0, r1 - r0, ids_d + s.off, del_d + s.off, s.count, st);
    }
  }
  if (!pen_batch_.extra_rows.empty()) {
    const size_t ne = pen_batch_.extra_rows.size();
    ensure_buf(pen_erows_d_, ne * sizeof(int32_t));
    ensure_buf(pen_etoks_d_, ne * sizeof(int32_t));
    ensure_buf(pen_edel_d_, ne * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(pen_erows_d_.p, pen_batch_.extra_rows.data(), ne * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pen_etoks_d_.p, pen_batch_.extra_toks.data(), ne * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pen_edel_d_.p, pen_batch_.extra_deltas.data(), ne * sizeof(float), cudaMemcpyHostToDevice, st));
    qwen::apply_extra_penalties(lg, V, pen_erows_d_.as<int32_t>(), pen_etoks_d_.as<int32_t>(), pen_edel_d_.as<float>(), (int)ne, st);
  }
}

void Runtime::cands_dev(int M, bool argmax_only) {
  argmax_only_ = argmax_only;
  const int NC = opt_.sampler_cands, V = model_.qm().cfg().vocab;
  cudaStream_t st = eng_->stream();
  const float* lg = eng_->logits_dev();
  static const bool fast = !(getenv("HIVE_CANDS_FAST") && strcmp(getenv("HIVE_CANDS_FAST"), "0") == 0);
  HIVE_CHECK(M > 0 && M <= rows_cap_, "Qwen candidate rows");
  // One D2H copy, with the greedy result first so it can be copied alone.
  // All arrays are 32-bit scalars, indexed at identical offsets on host and device.
  const size_t count = size_t(M) * std::max(1, NC);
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
  const size_t words = 3 * M + 2 * count;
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
  const size_t copy_words = full ? words + size_t(fused) : size_t(M);
  CUDA_CHECK(cudaMemcpyAsync(next_h_, next, copy_words * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (fused && full && next_h_[words] != 0) {
    select();
    CUDA_CHECK(cudaMemcpyAsync(cand_idx_h_, idx, 2 * count * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

int32_t Runtime::forward(Seq& seq, const int32_t* ids, int M, const std::vector<ImageInput>* images, std::vector<float>* logits_out,
                         ForwardStats* stats, bool upper_needed) {
  HIVE_CHECK(M >= 1, "qwen forward: no tokens");
  verify_rows_ = 0;
  fill_cache();
  // images: encode each span (one temporal patch: an image, or a pair of video frames), then let the prefill take those rows' embeddings
  //   from the encoder output; the merged grid (n_vit_h/2 × n_vit_w/2) gives the span's rope coordinates
  std::vector<DevBuf> vis_out;
  const bool has_images = images && !images->empty();
  if (has_images) {
    ensure_vision();
    const size_t H = model_.qm().cfg().hidden;
    std::vector<QwenEngine::EmbedOverride> ov;
    vis_out.reserve(images->size());
    for (const ImageInput& im : *images) {
      const int n = im.n_vit_h * im.n_vit_w;
      HIVE_CHECK(im.n_vit_h % 2 == 0 && im.n_vit_w % 2 == 0 && (int)im.types.size() == n / 4 && im.start >= 0 && im.start + n / 4 <= M,
                 "qwen: image span does not match its patches");
      const bool retain = n <= 12288 && eng_->vram_avail() > (size_t(1) << 30);
      const size_t scratch = vision_->prepare(im.n_vit_h, im.n_vit_w, retain);
      eng_->make_room(scratch + (size_t)(n / 4) * H * 2);
      vis_out.emplace_back((size_t)(n / 4) * H * 2);
      vision_->encode(im.patches_dev, im.n_vit_h, im.n_vit_w, vis_out.back().as<bf16>(), eng_->stream());
      ov.push_back({im.start, n / 4, vis_out.back().as<bf16>(), im.n_vit_h / 2, im.n_vit_w / 2});
    }
    eng_->set_embed_override(std::move(ov));
  }
  struct ClearOv {
    QwenEngine& e; bool on;
    ~ClearOv() { if (on) e.set_embed_override({}); }
  } clear_ov{*eng_, has_images};
  if (M == 1) {
    std::vector<Seq*> seqs{&seq};
    std::vector<int32_t> next;
    std::vector<std::vector<float>> lg;
    forward_batch(seqs, ids, next, logits_out ? &lg : nullptr, stats);
    if (logits_out) *logits_out = std::move(lg[0]);
    return next[0];
  }
  const QwenConfig& c = model_.qm().cfg();
  const GlmCacheStats before = store_.stats();
  const double t0 = hive::mono_ms();
  // layer yields: only an outer prefill (not one run inside a yield) of at least prefill_threshold rows — or, with HIVE_LAYER_YIELD_SMALL,
  //   of more rows than the decode-path size (64: those run in tens of milliseconds)
  const bool ly_ok = ly_.on() && ly_.depth < ly_.h.max_depth && (M >= opt_.prefill_threshold || (ly_small_ && M > 64));
  // read progress (layer_yield.h Progress — the API server's stage status): the layer hook is also installed when only it is on;
  //   the yield point still runs only for ly_ok
  const bool pg_ok = prog_.on() && ly_.depth == 0 && M >= opt_.prefill_threshold;
  const bool hook_on = ly_ok || pg_ok;
  struct LyHook {  // restores the hook of the forward this one runs inside (a level-2 yield)
    QwenEngine& e; bool on; std::function<void(int)> prev; bool prev_yields; std::function<bool()> prev_due;
    ~LyHook() { if (on) { e.layer_boundary = std::move(prev); e.layer_boundary_yields = prev_yields; e.yield_due = std::move(prev_due); } }
  } ly_hook{*eng_, hook_on, hook_on ? eng_->layer_boundary : std::function<void(int)>{}, eng_->layer_boundary_yields,
            hook_on ? eng_->yield_due : std::function<bool()>{}};
  if (pg_ok) pg_marks_.begin();
  if (hook_on) {
    if (ly_ok && ly_.depth == 0) ly_.last = hive::mono_ms();
    eng_->layer_boundary_yields = ly_ok;
    // the same tests as ly::yield_point before it parks (period passed, hived wants rows) — want() only reads hived's queues
    eng_->yield_due = [this] { return ly_.on() && ly_.depth < std::max(1, ly_.h.max_depth) && hive::mono_ms() - ly_.last >= ly_.h.period_ms && ly_.h.want() > 0; };
    eng_->layer_boundary = [this, ly_ok, pg_ok](int l) { ly_progress_ = eng_->boundary_base + eng_->boundary_span * (l + 1.0) / std::max(1, model_.qm().cfg().n_layers); if (pg_ok && ly_.depth == 0) { pg_marks_.mark(eng_->stream(), ly_progress_); progress_point_gpu(); } if (ly_ok && !eng_->pre_normed()) layer_yield_point(); };
  }
  const bool need_logits = upper_needed || logits_out != nullptr;
  try {
    if (need_logits) prefill_logits_.resize(c.vocab);
    eng_->prefill(seq, ids, M, need_logits ? prefill_logits_.data() : nullptr, need_logits);
  } catch (...) { seq.broken = true; throw; }
  if (has_images) {  // the encoder outputs are no longer needed: free them and let the expert cache take that memory back
    eng_->set_embed_override({});
    vis_out.clear();
    eng_->give_back_room();
  }
  since_prefill_ = 0;
  int32_t next_id = 0;
  if (need_logits) {
    cand_it_h_[0] = 1.f;
    cands_dev(1);
    if (logits_out) *logits_out = prefill_logits_;
    next_id = next_h_[0];
  }
  seq.mtp_hidden_valid = eng_->draft_ready(seq);
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  return next_id;
}

void Runtime::forward_batch(std::vector<Seq*>& seqs, const int32_t* ids, std::vector<int32_t>& next, std::vector<std::vector<float>>* logits_out,
                            ForwardStats* stats) {
  const int M = (int)seqs.size();
  HIVE_CHECK(M >= 1 && M <= rows_cap_, "qwen decode batch size");
  const bool full_cands = batch_full_cands_;
  batch_full_cands_ = false;
  verify_rows_ = M;
  fill_cache();
  const int V = model_.qm().cfg().vocab;
  const GlmCacheStats before = store_.stats();
  const double t0 = hive::mono_ms();
  std::vector<QwenSeq*> gs(M);
  for (int m = 0; m < M; ++m) gs[m] = seqs[m];
  store_.reset_row_stats();
  const QwenForwardStats e0 = eng_->stats();
  const bool defer_copy = logits_out != nullptr && pen_armed_;
  try {
    arm_mask(M);
    eng_->decode(gs.data(), ids, M, (logits_out && !defer_copy) ? logits_pin_ : nullptr);   // no full-logit copy unless asked (16 rows: 16 MB per step)
    eng_->disarm_mask();
    apply_penalties_dev(M);
    if (defer_copy) CUDA_CHECK(cudaMemcpyAsync(logits_pin_, eng_->logits_dev(), (size_t)M * V * 4, cudaMemcpyDeviceToHost, eng_->stream()));
  } catch (...) { eng_->disarm_mask(); pen_armed_ = false; for (Seq* s : seqs) s->broken = true; throw; }
  const double t_eng = hive::mono_ms();
  if (prof_on()) prof_add("decode M=" + std::to_string(M), t_eng - t0, e0, eng_->stats(), before, store_.stats());
  if (since_prefill_ < (1 << 30)) ++since_prefill_;
  const double t_c0 = hive::mono_ms();
  cands_dev(M, logits_out == nullptr && !full_cands);
  const double t_c1 = hive::mono_ms();
  for (Seq* q : seqs) q->mtp_hidden_valid = eng_->draft_ready(*q);
  next.assign(next_h_, next_h_ + M);
  if (logits_out) {
    logits_out->assign(M, std::vector<float>());
    for (int m = 0; m < M; ++m) (*logits_out)[m].assign(logits_pin_ + (size_t)m * V, logits_pin_ + (size_t)(m + 1) * V);
  }
  const double t_lg = hive::mono_ms();
  stats_delta(stats, before);
  if (stats) {
    stats->row_hit.assign(M, 0); stats->row_cpu.assign(M, 0); stats->row_dma.assign(M, 0);
    for (int m = 0; m < M; ++m) { stats->row_hit[m] = store_.row_hit(m); stats->row_cpu[m] = store_.row_cpu(m); }
    stats->ms_total += hive::mono_ms() - t0;
  }  cache_line(M, before, t0);
  call_host(0, M, t0, t_eng - t0, t_lg - t_c1, t_c1 - t_c0);
}

void Runtime::mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                        const DraftSampling* sd, std::vector<hive::spec::Dist>* qd) {
  const GlmCacheStats before = store_.stats();
  const int k = eng_->mtp_k();
  verify_rows_ = 0;
  drafts.assign(k, 0); conf.assign(k, 0.f);
  if (qd) qd->clear();
  const QwenForwardStats e0 = eng_->stats();
  const double t0 = hive::mono_ms();
  int n = 0;
  if (sd && qd && sd->temperature > 0.f && sd->rng && (eng_->dflash2_on() || eng_->mtp_on())) {
    Df2SampleSpec spec;
    spec.temperature = sd->temperature;
    spec.top_p = sd->top_p;
    spec.top_k = sd->top_k;
    spec.min_p = sd->min_p;
    std::uniform_real_distribution<float> U(0.f, 1.f);
    for (int i = 0; i < 7; ++i) spec.u[i] = U(*sd->rng);
    int32_t q_ids[7 * 16];
    float q_probs[7 * 16];
    n = eng_->dflash2_on() ? eng_->dflash2_draft_sampled(seq, tok, k, spec, drafts.data(), conf.data(), q_ids, q_probs)
                           : eng_->mtp_draft_sampled(seq, tok, k, spec, drafts.data(), conf.data(), q_ids, q_probs);
    qd->resize(n);
    const int V = model_.qm().cfg().vocab;
    for (int i = 0; i < n; ++i) {
      hive::spec::Dist& d = (*qd)[i];
      d.dense = false;
      d.V = V;
      d.kept.clear();
      d.kept.reserve(16);
      d.total = 0.0;
      float best_p = -1.f;
      int32_t arg = -1;
      for (int j = 0; j < 16; ++j) {
        const int32_t id = q_ids[i * 16 + j];
        const float pr = q_probs[i * 16 + j];
        if (id >= 0 && pr > 0.f) {
          d.kept.push_back({id, pr});
          d.total += pr;
          if (pr > best_p) { best_p = pr; arg = id; }
        }
      }
      d.argmax = arg;
      std::sort(d.kept.begin(), d.kept.end(), [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
        return a.first < b.first;
      });
    }
  } else {
    n = eng_->mtp_draft(seq, tok, k, drafts.data(), conf.data());
  }
  if (prof_on()) prof_add("draft k=" + std::to_string(k), hive::mono_ms() - t0, e0, eng_->stats(), before, store_.stats());
  drafts.resize(n); conf.resize(n);
  // hived's MTP gate buckets a logit-scale confidence (DeepSeek: its confidence head); this family gives the draft's softmax probability p —
  //   pass log(p / (1 − p)), monotone in p, so the gate's online acceptance table per bucket applies (HIVE_MTP_GATE2 learns it)
  for (float& c : conf) { const float p = std::min(std::max(c, 1e-6f), 1.f - 1e-6f); c = std::log(p / (1.f - p)); }
  stats_delta(stats, before);
}

int Runtime::mtp_draft_stage(Seq& seq, int32_t tok, int k0, int k1, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                             const DraftSampling* sd, std::vector<hive::spec::Dist>* qd,
                             const hive::presence::State* presence) {
  const GlmCacheStats before = store_.stats();
  k1 = std::min(k1, eng_->mtp_k());
  verify_rows_ = 0;
  const bool do_sd = sd && qd && sd->temperature > 0.f && sd->rng;
  if (do_sd && eng_->dflash2_on()) return 0;   // DFlash2/DMTP runs in one pass via mtp_draft
  if (k0 == 0) { drafts.clear(); conf.clear(); if (qd) qd->clear(); }
  if (k1 <= k0 || (int)drafts.size() != k0) return (int)drafts.size();
  int32_t d[8] = {0}; float c[8] = {0};
  int32_t q_ids[7 * 16] = {};
  float q_probs[7 * 16] = {};
  const QwenForwardStats e0 = eng_->stats();
  const double t0 = hive::mono_ms();
  int n = 0;
  if (do_sd) {
    Df2SampleSpec spec{};
    if (k0 == 0) {
      spec.temperature = sd->temperature;
      spec.top_p = sd->top_p;
      spec.top_k = sd->top_k;
      spec.min_p = sd->min_p;
      std::uniform_real_distribution<float> U(0.f, 1.f);
      for (int i = 0; i < 7; ++i) spec.u[i] = U(*sd->rng);
    }
    n = eng_->mtp_draft_sampled(seq, tok, k1, spec, d, c, q_ids, q_probs, k0);
  } else {
    n = eng_->mtp_draft(seq, tok, k1, d, c, k0, presence ? &presence->seen : nullptr, presence ? presence->pp : 0.f);
  }
  if (prof_on()) prof_add("draft k=" + std::to_string(k0) + ".." + std::to_string(k1), hive::mono_ms() - t0, e0, eng_->stats(), before, store_.stats());
  const int V = model_.qm().cfg().vocab;
  for (int i = k0; i < n; ++i) {
    drafts.push_back(d[i]);
    const float p = std::min(std::max(c[i], 1e-6f), 1.f - 1e-6f);   // as mtp_draft: log(p / (1 − p)) for the gate's buckets
    conf.push_back(std::log(p / (1.f - p)));
    if (do_sd) {
      hive::spec::Dist dist;
      dist.dense = false;
      dist.V = V;
      dist.kept.reserve(16);
      dist.total = 0.0;
      float best_p = -1.f;
      int32_t arg = -1;
      for (int j = 0; j < 16; ++j) {
        const int32_t id = q_ids[i * 16 + j];
        const float pr = q_probs[i * 16 + j];
        if (id >= 0 && pr > 0.f) {
          dist.kept.push_back({id, pr});
          dist.total += pr;
          if (pr > best_p) { best_p = pr; arg = id; }
        }
      }
      dist.argmax = arg;
      std::sort(dist.kept.begin(), dist.kept.end(), [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
        return a.first < b.first;
      });
      qd->push_back(std::move(dist));
    }
  }
  stats_delta(stats, before);
  return (int)drafts.size();
}

void Runtime::mtp_draft_batch(const std::vector<Seq*>& seqs, const std::vector<int32_t>& toks, std::vector<std::vector<int32_t>>& drafts,
                              std::vector<std::vector<float>>& conf, ForwardStats* stats) {
  const GlmCacheStats before = store_.stats();
  const int S = (int)seqs.size(), k = eng_->mtp_k();
  verify_rows_ = 0;
  drafts.assign(S, {}); conf.assign(S, {});
  std::vector<QwenSeq*> qs(S);
  std::vector<int32_t> tk(S);
  for (int s = 0; s < S; ++s) { qs[s] = seqs[s]; tk[s] = toks[s]; }
  std::vector<int32_t> d((size_t)S * k);
  std::vector<float> c((size_t)S * k);
  std::vector<int> n(S);
  eng_->mtp_draft_batch(qs.data(), tk.data(), S, k, d.data(), c.data(), n.data());
  for (int s = 0; s < S; ++s) {
    drafts[s].assign(d.begin() + (size_t)s * k, d.begin() + (size_t)s * k + n[s]);
    conf[s].assign(c.begin() + (size_t)s * k, c.begin() + (size_t)s * k + n[s]);
    for (float& x : conf[s]) { const float p = std::min(std::max(x, 1e-6f), 1.f - 1e-6f); x = std::log(p / (1.f - p)); }   // as mtp_draft
  }
  stats_delta(stats, before);
}

void Runtime::mtp_draft_batch_sampled(const std::vector<Seq*>& seqs, const std::vector<int32_t>& toks, const std::vector<DraftSampling>& sd,
                                      std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                                      std::vector<std::vector<hive::spec::Dist>>& qd, ForwardStats* stats) {
  const GlmCacheStats before = store_.stats();
  const int S = (int)seqs.size(), k = eng_->mtp_k();
  verify_rows_ = 0;
  drafts.assign(S, {}); conf.assign(S, {}); qd.assign(S, {});
  std::vector<QwenSeq*> qs(S);
  std::vector<int32_t> tk(S);
  std::vector<Df2SampleSpec> specs(S);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  for (int s = 0; s < S; ++s) {
    qs[s] = seqs[s]; tk[s] = toks[s];
    specs[s].temperature = sd[s].temperature;
    specs[s].top_p = sd[s].top_p;
    specs[s].top_k = sd[s].top_k;
    specs[s].min_p = sd[s].min_p;
    for (int i = 0; i < 7; ++i) specs[s].u[i] = sd[s].rng ? (float)u01(*sd[s].rng) : 0.5f;
  }
  std::vector<int32_t> d((size_t)S * k);
  std::vector<float> c((size_t)S * k);
  std::vector<int32_t> qids((size_t)S * k * 16, -1);
  std::vector<float> qprobs((size_t)S * k * 16, 0.f);
  std::vector<int> n(S);
  eng_->mtp_draft_batch_sampled(qs.data(), tk.data(), specs.data(), S, k, d.data(), c.data(), qids.data(), qprobs.data(), n.data());
  for (int s = 0; s < S; ++s) {
    drafts[s].assign(d.begin() + (size_t)s * k, d.begin() + (size_t)s * k + n[s]);
    conf[s].assign(c.begin() + (size_t)s * k, c.begin() + (size_t)s * k + n[s]);
    for (float& x : conf[s]) { const float p = std::min(std::max(x, 1e-6f), 1.f - 1e-6f); x = std::log(p / (1.f - p)); }
    if (sd[s].temperature > 0.f) {
      qd[s].resize(n[s]);
      const int V = model_.qm().cfg().vocab;
      for (int i = 0; i < n[s]; ++i) {
        hive::spec::Dist& ds_out = qd[s][i];
        ds_out.dense = false;
        ds_out.V = V;
        ds_out.kept.clear();
        ds_out.kept.reserve(16);
        ds_out.total = 0.0;
        float best_p = -1.f;
        int32_t arg = -1;
        const size_t base = ((size_t)s * k + i) * 16;
        for (int j = 0; j < 16; ++j) {
          const int32_t id = qids[base + j];
          const float pr = qprobs[base + j];
          if (id >= 0 && pr > 0.f) {
            ds_out.kept.push_back({id, pr});
            ds_out.total += pr;
            if (pr > best_p) { best_p = pr; arg = id; }
          }
        }
        if (ds_out.kept.empty() && drafts[s][i] >= 0) {
          ds_out.kept.push_back({drafts[s][i], 1.f});
          ds_out.total = 1.0;
          arg = drafts[s][i];
        }
        ds_out.argmax = arg;
        std::sort(ds_out.kept.begin(), ds_out.kept.end(), [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
          return a.first < b.first;
        });
      }
    }
  }
  stats_delta(stats, before);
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
  return {logits_pin_, copied ? (size_t)M * model_.qm().cfg().vocab : 0};
}

float* Runtime::verify_row(int row) {
  HIVE_CHECK(row >= 0 && row < verify_rows_, "qwen verify_row: no such row in the last verify call");
  const int V = model_.qm().cfg().vocab;
  float* dst = logits_pin_ + (size_t)row * V;
  cudaStream_t st = eng_->stream();
  CUDA_CHECK(cudaMemcpyAsync(dst, eng_->logits_dev() + (size_t)row * V, (size_t)V * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return dst;
}

void Runtime::forward_verify(Seq& seq, const int32_t* ids, int M, std::vector<float>& logits_rows, ForwardStats* stats) {
  HIVE_CHECK(M >= 1 && M <= rows_cap_, "qwen verify rows");
  verify_rows_ = M;
  fill_cache();
  const int V = model_.qm().cfg().vocab;
  const GlmCacheStats before = store_.stats();
  const double t0 = hive::mono_ms();
  const QwenForwardStats e0 = eng_->stats();
  const bool defer_copy = verify_logits_ && pen_armed_;
  try {
    arm_mask(M);
    eng_->verify(seq, ids, M, (verify_logits_ && !defer_copy) ? logits_pin_ : nullptr);
    eng_->disarm_mask();
    apply_penalties_dev(M);
    if (defer_copy) {
      CUDA_CHECK(cudaMemcpyAsync(logits_pin_, eng_->logits_dev(), (size_t)M * V * 4, cudaMemcpyDeviceToHost, eng_->stream()));
      if (!verify_view_) CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
    }
  } catch (...) { eng_->disarm_mask(); pen_armed_ = false; seq.broken = true; throw; }
  const double t_eng = hive::mono_ms();
  if (verify_logits_ && !verify_view_) logits_rows.assign(logits_pin_, logits_pin_ + (size_t)M * V);
  else logits_rows.clear();   // no copy asked (set_verify_logits(false) / set_verify_mode), or the caller reads the pinned rows (forward_verify_view)
  const double t_lg = hive::mono_ms();
  if (prof_on()) prof_add(std::string(since_prefill_ < kWarmSteps ? "verify(warm) M=" : "verify M=") + std::to_string(M), hive::mono_ms() - t0, e0, eng_->stats(), before,
                          store_.stats());
  if (since_prefill_ < kWarmSteps) ++warm_samples_;  // cache still warming: not a representative step cost (see graph_captures)
  if (since_prefill_ < (1 << 30)) ++since_prefill_;
  const double t_c0 = hive::mono_ms();
  cands_dev(M, !verify_full_cands_);  // candidates of every verify row (greedy steps skip top-k / softmax)
  const double t_c1 = hive::mono_ms();
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;  cache_line(M, before, t0);
  call_host(1, M, t0, t_eng - t0, t_lg - t_eng, t_c1 - t_c0);
}

void Runtime::rollback(Seq& seq, int n_keep) {
  eng_->rollback(seq, n_keep);
  seq.mtp_hidden_valid = eng_->draft_ready(seq);
}

void Runtime::forward_verify_batch(std::vector<VerifyPart>& parts, std::vector<float>& logits_rows, ForwardStats* stats) {
  const int S = (int)parts.size();
  HIVE_CHECK(mtp_batch_ && S >= 1 && S <= eng_->verify_parts_cap(), "qwen batched verify: parts");
  const int V = model_.qm().cfg().vocab;
  std::vector<QwenSeq*> seqs(S);
  std::vector<int> Ms(S);
  std::vector<int32_t> ids;
  for (int p = 0; p < S; ++p) { seqs[p] = parts[p].seq; Ms[p] = parts[p].M; ids.insert(ids.end(), parts[p].ids, parts[p].ids + parts[p].M); }
  const int R = (int)ids.size();
  HIVE_CHECK(R >= 1 && R <= rows_cap_, "qwen batched verify rows");
  verify_rows_ = R;
  fill_cache();
  const GlmCacheStats before = store_.stats();
  const QwenForwardStats e0 = eng_->stats();
  const double t0 = hive::mono_ms();
  const bool defer_copy = verify_logits_ && pen_armed_;
  try {
    arm_mask(R);
    eng_->verify_batch(seqs.data(), Ms.data(), S, ids.data(), (verify_logits_ && !defer_copy) ? logits_pin_ : nullptr);
    eng_->disarm_mask();
    apply_penalties_dev(R);
    if (defer_copy) {
      CUDA_CHECK(cudaMemcpyAsync(logits_pin_, eng_->logits_dev(), (size_t)R * V * 4, cudaMemcpyDeviceToHost, eng_->stream()));
      if (!verify_view_) CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
    }
  } catch (...) { eng_->disarm_mask(); pen_armed_ = false; for (auto& p : parts) p.seq->broken = true; throw; }
  const double t_eng = hive::mono_ms();
  verify_view_size_ = 0;
  if (verify_logits_) {
    if (verify_view_) { logits_rows.clear(); verify_view_size_ = (size_t)R * V; }
    else logits_rows.assign(logits_pin_, logits_pin_ + (size_t)R * V);
  } else {
    logits_rows.clear();
  }
  const double t_lg = hive::mono_ms();
  if (prof_on()) prof_add("verify-batch S=" + std::to_string(S) + " R=" + std::to_string(R), hive::mono_ms() - t0, e0, eng_->stats(), before,
                          store_.stats());
  if (since_prefill_ < kWarmSteps) ++warm_samples_;
  if (since_prefill_ < (1 << 30)) ++since_prefill_;
  const double t_c0 = hive::mono_ms();
  cands_dev(R, !verify_full_cands_);
  const double t_c1 = hive::mono_ms();
  stats_delta(stats, before);
  if (stats) stats->ms_total += hive::mono_ms() - t0;
  vb_seqs_ = seqs;  cache_line(R, before, t0);
  call_host(2, R, t0, t_eng - t0, t_lg - t_eng, t_c1 - t_c0);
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
  HIVE_CHECK(n_keep.size() == vb_seqs_.size(), "qwen batched rollback: parts");
  eng_->rollback_batch(n_keep.data(), (int)n_keep.size());
  for (QwenSeq* s : vb_seqs_) static_cast<Seq*>(s)->mtp_hidden_valid = eng_->draft_ready(*s);
  vb_seqs_.clear();
}

// A layer boundary of an outer prefill: yield_point decides (period, hived's want) and runs hived's yield body between yield_enter and yield_exit.
//   floor = the most rows a decode / verify step uses; cap = the rows the inner forwards may use at this boundary. The stream is drained first so
//   the time hived measures as prefill ends here.
void Runtime::layer_yield_point() {
  if (!ly_.on() || ly_.depth >= ly_.h.max_depth) return;
  ly_.floor = rows_cap_;
  ly_.cap = eng_->yield_rows_cap();
  QwenEngine::YieldSave sv;
  double t_body = 0;  // yield time (QwenEngine::pf_yield_body_ms): entry after the stream is drained → exit
  ly::yield_point(
      ly_,
      [&](int) {
        CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
        const bool ok = eng_->yield_enter(sv);
        if (ok) t_body = hive::mono_ms();
        return ok;
      },
      [&](int) {
        if (t_body > 0) { eng_->pf_yield_body_ms += hive::mono_ms() - t_body; t_body = 0; }
        cudaStreamSynchronize(eng_->stream());  // (no throw — this also runs while an exception from the yield body unwinds)
        eng_->yield_exit(sv);
      },
      [] { return hive::mono_ms(); });
}

void Runtime::forward_multi(std::vector<PrefillPart>& parts, ForwardStats* stats) {
  for (auto& p : parts) p.next = forward(*p.seq, p.ids, p.M, nullptr, p.logits_out, stats, p.upper_needed);
}

}  // namespace hive::qwen::fam
