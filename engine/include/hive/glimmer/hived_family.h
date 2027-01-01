// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Muse Glimmer 1.5 family for hived (built as hived_glimmer with -DHIVE_FAMILY_GLIMMER).
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/devmem.h"
#include "hive/glimmer/glimmer_engine.h"
#include "hive/host_image.h"
#include "hive/layer_yield.h"
#include "hive/presence.h"
#include "hive/spec_sample.h"
#include "hive/token_mask.h"
#include "hive/tree_spec.h"

namespace hive::glimmer::fam {

constexpr const char* kFamily = "muse_glimmer";

struct Config {
  int vocab = 0, n_layers = 0;
  std::vector<int> engram_layer_ids;
  int vision_max_tokens = 0, vision_downsample = 2;
  int window = 2048;
  GlimmerEngine* eng = nullptr;
};

class CkptRef {
 public:
  size_t release_all() { return 0; }
};

class Model {
 public:
  Model(const std::string& ckpt, int max_layer, int64_t max_ctx);
  const Config& cfg() const { return cfg_; }
  int n_loaded_layers() const { return cfg_.n_layers; }
  bool has_head() const { return true; }
  void load_mtp() {}
  int n_mtp() const { return e_->mtp_on() ? e_->mtp_k() : 0; }
  CkptRef& ckpt() { return ckpt_ref_; }
  GlimmerEngine& eng() { return *e_; }
 private:
  std::unique_ptr<GlimmerEngine> e_;
  Config cfg_;
  CkptRef ckpt_ref_;
};

struct RecLayout { size_t total = 1; };

class ExpertStore {
 public:
  struct CacheStats {
    int resident = 0, unique = 0, pending = 0, duplicates = 0, invalid_mappings = 0;
    uint64_t promotions = 0, commits = 0, evictions = 0, duplicate_skips = 0, h2d_records = 0, d2d_records = 0;
  };
  ExpertStore(const Config&, int, size_t, int, int, bool) {}
  void load_layer_experts(CkptRef&, int) {}
  template <class... A> void load_bulk(A&&...) {}
  void ensure_loaded() {}
  void pin_all() {}
  template <class... A> void load_engram(A&&...) {}
  template <class... A> void engram_ssd_finish(A&&...) {}
  std::vector<uint64_t> host_checksums(int) const { return {}; }
  const RecLayout& layout() const { return lay_; }
  int alloc_cache(int) { return 0; }
  static int fit_slots(size_t, size_t, size_t) { return 0; }
  CacheStats cache_stats() const { return {}; }
  int n_slots() const { return 0; }
  int n_resident() const { return 0; }
  uint64_t total_uses() const { return 0; }
  size_t experts_host_bytes() const { return 0; }
  size_t engram_host_bytes() const { return 0; }
  std::vector<std::pair<int, double>> coverage(const std::vector<int>&) const { return {}; }
  int staging_slots() const { return 0; }
  int elastic_slots() const { return 0; }
  int sleep_phys_slots() const { return 0; }
  std::vector<int32_t> resident_keys_by_score() const { return {}; }
  int n_layers() const { return 0; }
  int E() const { return 0; }
 private:
  RecLayout lay_;
};

inline int load_par_threads() { return 0; }
inline int load_prefault_threads() { return 0; }
inline bool load_checksum_on() { return false; }
inline int load_opts_from_env(int) { return 0; }
struct DensePrefetch {
  double bytes_v = 0, sec = 0;
  struct { double load() const { return 0; } } bytes;
  void start(const std::string&, int, int) {}
  void join() {}
};
struct HostPrefault {
  static int predict(const std::string&, int, bool) { return 0; }
  static void start(int, int) {}
  static void finish() {}
};

struct RuntimeOptions {
  int max_chunk = 1024, max_batch = 8;
  int64_t max_ctx = 131072;
  std::string dump_dir, inject_dir;
  int prefill_threshold = 1024, decode_gpu_share = 0, promote_per_token = 8, promote_misses = 0;
  float promote_miss_ratio = 0.f;
  int warm_cap = 2048;
  bool vision = false, vision_lazy = true, decoder_replay = false, mtp = false;
  int decoder_tail = 0, prefill_tile = 1, vision_max_patches = 0;
  int sampler_cands = 256;
};

struct ForwardStats {
  int n_routed = 0, n_hit = 0, n_cpu = 0, n_streamed = 0, tail_rows = 0, n_dma_rows = 0, n_promoted = 0;
  double ms_cpu_span = 0, ms_total = 0, ms_cpu_wait = 0, ms_host = 0;
  std::vector<int> row_hit, row_cpu, row_dma;
};

struct ImageInput {
  int start = 0, n_vit_h = 0, n_vit_w = 0;
  std::vector<int8_t> types;
  const bf16* patches_dev = nullptr;
  const uint8_t* patches_host = nullptr;
  size_t patch_bytes = 0;
};

struct Seq;
struct PrefillPart {
  Seq* seq = nullptr;
  const int32_t* ids = nullptr;
  int M = 0;
  std::vector<float>* logits_out = nullptr;
  bool upper_needed = true;
  int32_t next = -1;
  int tail_rows = 0;
};

struct Seq : GlimmerSeq {
  static uint32_t next_uid() { static uint32_t n = 0; return ++n; }
  uint32_t uid = next_uid();
  uint32_t generation = uid;
  std::vector<int64_t> engram_history;
  bool mtp_hidden_valid = false;
};

struct SeqImage {
  struct ReadyFence {
    std::mutex mu;
    std::condition_variable cv;
    bool done = true;
    void wait() {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return done; });
    }
    void signal() {
      {
        std::lock_guard<std::mutex> lk(mu);
        done = true;
      }
      cv.notify_all();
    }
  };
  int64_t pos = 0;
  uint32_t generation = 0;
  std::vector<int32_t> tokens;
  std::vector<int64_t> engram_history;
  bool mtp_hidden_valid = false;
  std::vector<HostImageBuffer> bufs;
  mutable std::shared_ptr<ReadyFence> fence;

  template <class A>
  void fields(A& a) {
    wait_ready();
    a.i64(pos); a.u32(generation); a.vi32(tokens); a.vi64(engram_history); a.flag(mtp_hidden_valid); a.bufs(bufs);
  }
  void wait_ready() const { if (fence) fence->wait(); }
  size_t allocated_bytes(std::set<const void*>& seen) const {
    if (!seen.insert(this).second) return 0;
    size_t b = sizeof(*this) + tokens.capacity() * 4 + bufs.capacity() * sizeof(HostImageBuffer);
    for (auto& v : bufs) b += v.allocated_bytes(seen);
    return b;
  }
  size_t bytes() const { std::set<const void*> seen; return allocated_bytes(seen); }
};

class Runtime {
 public:
  Runtime(Model& model, ExpertStore& store, const void* engram_hash, const RuntimeOptions& opt);
  ~Runtime();

  std::unique_ptr<Seq> new_seq() const;
  void reset_seq(Seq& s) const;
  bool rewind(Seq& s, size_t n) const;
  void trim_seq(Seq& s) const { reset_seq(s); model_.eng().release_kv(s); }
  void set_kv_reclaim(std::function<bool()> f);
  bool reclaim_light_vram();
  size_t seq_vram_bytes(const Seq& s) const { return model_.eng().seq_vram_bytes(s); }
  bool kv_reclaimable(const Seq& s) const { return !s.pages_f.empty() || !s.pages_s.empty() || s.df2.vram_bytes() > 0; }
  void save_image(const Seq& s, SeqImage& img, const SeqImage* base = nullptr) const;
  void load_image(Seq& s, const SeqImage& img) const;
  void quiesce_after_host_error();

  int32_t forward(Seq& seq, const int32_t* ids, int M, const std::vector<ImageInput>* images,
                  std::vector<float>* logits_out, ForwardStats* stats, bool upper_needed = true);
  int32_t forward(Seq& seq, const int32_t* ids, int M, std::vector<float>* logits_out, ForwardStats* stats) {
    return forward(seq, ids, M, nullptr, logits_out, stats);
  }
  void forward_batch(std::vector<Seq*>& seqs, const int32_t* ids, std::vector<int32_t>& next,
                     std::vector<std::vector<float>>* logits_out, ForwardStats* stats);
  void forward_multi(std::vector<PrefillPart>& parts, ForwardStats* stats) {
    for (auto& p : parts) p.next = forward(*p.seq, p.ids, p.M, nullptr, p.logits_out, stats, p.upper_needed);
  }

  bool tail_mode_for(int) const { return false; }
  bool has_vision() const { return opt_.vision && model_.eng().has_vision(); }
  bool vision_loaded() const { return model_.eng().vision_loaded(); }
  void ensure_vision() { model_.eng().ensure_vision(); }
  void release_vision_if_idle() {}
  int max_batch() const { return opt_.max_batch; }
  size_t prefill_chunk_cap(size_t pos, size_t cap) const;
  int prefill_tile() const { return 1; }
  int prefill_slots() const { return 1; }
  int host_slots() const { return 0; }
  bool batch_prefill() const { return false; }
  int slots_for(int M) const { const int c = std::max(opt_.max_chunk, 64); return std::max(1, (M + c - 1) / c); }
  void set_prefill_pending(bool on) { prefill_pending_ = on; }
  bool prefill_pending() const { return prefill_pending_; }
  std::vector<uint64_t> prefetch_stats() const { return {0, 0, 0}; }
  double prefetch_copy_ms() const { return 0; }
  size_t snapshot_pool_cached_bytes() const { return 0; }
  void trim_snapshot_pool() {}
  int warm_cache() { return 0; }
  int warm_cap() const { return opt_.warm_cap; }
  void set_warm_cap(int n) { opt_.warm_cap = n; }
  void warm_defer(int) {}
  int warm_left() const { return 0; }
  int image_patch_bytes() const { return model_.eng().cfg().v_patch_dim() * 2; }  // 1176 * 2 = 2352 B
  int promote_after_step() { return 0; }
  int warm_from_keys(const std::vector<int32_t>&) { return 0; }
  size_t sleep_release() { return 0; }
  int wake_restore(size_t, std::string*) { return 0; }
  int wake_warm(const std::vector<int32_t>&, const std::function<void(int, int)>& = {}) { return 0; }
  bool asleep() const { return false; }

  void set_layer_yield(ly::Hooks h) { ly_.h = std::move(h); }
  void set_progress(ly::Progress p) { prog_ = std::move(p); }
  void progress_point() { ly::progress_point(prog_, ly_progress_, ly_.depth, ly::steady_ms); }
  bool layer_yield_on() const { return ly_.on(); }
  int layer_yield_kind() const { return ly::kLayer; }
  bool in_layer_yield() const { return ly_.depth > 0; }
  const ly::Stats& layer_yield_stats() const { return ly_.st; }
  double layer_yield_resume_ms() const { return ly_.last; }
  double layer_yield_progress() const { return ly_progress_; }
  int layer_yield_cap() const { return ly_.cap; }
  const RuntimeOptions& opt() const { return opt_; }

  // GPU-side presence / frequency penalties and answer-span language-mixing token filter
  void set_row_penalties(const hive::presence::GpuBatch& b) { row_pen_ = b; }
  const std::vector<int32_t>* token_mask() const { return mask_host_.empty() ? nullptr : &mask_host_; }
  void set_row_mask(const std::vector<float>& f) { row_mask_ = f; }
  const std::vector<uint8_t>* token_ctx() const { return ctx_host_.empty() ? nullptr : &ctx_host_; }
  float token_eng_cap() const { return eng_cap_; }
  float token_para_cap() const { return para_cap_; }
  void set_row_mask_ctx(const std::vector<float>* f) {
    for (int k = 0; k < hive::tmask::kCtxLists; ++k) row_ctx_[k] = f[k];
  }

  int n_cands() const { return opt_.sampler_cands; }
  float* row_inv_temp() { return cand_it_h_; }
  const int32_t* cand_idx(int m) const { return cand_idx_h_ + (size_t)m * opt_.sampler_cands; }
  const float* cand_val(int m) const { return cand_val_h_ + (size_t)m * opt_.sampler_cands; }
  float row_max(int m) const { return cand_max_h_[m]; }
  float row_sumexp(int m) const { return cand_sum_h_[m]; }
  int32_t row_argmax(int m) const { return next_h_[m]; }

  // DFlash-2 speculative decoding hooks
  struct DraftSampling {
    float temperature = 0.f, top_p = 1.f;
    int top_k = 0;
    float min_p = 0.f;
    std::mt19937_64* rng = nullptr;
  };
  bool mtp_enabled() const { return model_.eng().mtp_on(); }
  int mtp_block() const { return model_.eng().mtp_on() ? std::min(draft_limit_, model_.eng().mtp_k()) : 0; }
  void set_draft_limit(int k) { draft_limit_ = std::max(0, std::min(k, model_.eng().mtp_k())); }
  void mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                 const DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* qd = nullptr);
  void mtp_draft_batch(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                       std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf, ForwardStats* stats);
  void mtp_draft_batch_sampled(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                               const std::vector<DraftSampling>& sd,
                               std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                               std::vector<std::vector<hive::spec::Dist>>& qd, ForwardStats* stats);

  void set_verify_logits(bool on) { verify_logits_ = on; }
  void set_verify_mode(bool copy, bool full_cands) { verify_logits_ = copy; verify_full_cands_ = full_cands; }
  void set_batch_full_cands(bool on) { batch_full_cands_ = on; }
  float* verify_row(int row);
  void forward_verify(Seq& seq, const int32_t* ids, int M, std::vector<float>& logits_rows, ForwardStats* stats);
  std::span<float> forward_verify_view(Seq& seq, const int32_t* ids, int M, ForwardStats* stats);
  void rollback(Seq& seq, int n_keep);
  struct VerifyPart { Seq* seq = nullptr; const int32_t* ids = nullptr; int M = 0; };
  void forward_verify_batch(std::vector<VerifyPart>& parts, std::vector<float>& logits_rows, ForwardStats* stats);
  std::span<float> forward_verify_batch_view(std::vector<VerifyPart>& parts, ForwardStats* stats);
  void rollback_batch(const std::vector<int>& n_keep);

  // Lossless general tree speculative verification hooks (RtHasTreeSpec)
  bool tree_spec_enabled() const { return tree_spec_on_ && model_.eng().mtp_on(); }
  int tree_budget() const { return tree_budget_; }
  bool mtp_draft_tree(Seq& seq, int32_t tok, const std::vector<int32_t>* sfx, int budget, int max_depth,
                      float temp, std::mt19937_64* rng, hive::tree::DraftTree& tree, ForwardStats* stats,
                      const hive::tree::TreeBuildOpts* opts = nullptr);
  void forward_verify_tree(Seq& seq, const hive::tree::DraftTree& tree, std::vector<float>& logits_rows, ForwardStats* stats);
  void commit_tree(Seq& seq, const hive::tree::DraftTree& tree, const std::vector<int16_t>& acc_nodes);

  bool mtp_batch_enabled() const { return mtp_batch_ && model_.eng().mtp_on(); }
  void set_mtp_batch(bool on) { mtp_batch_ = on && model_.eng().mtp_on(); }
  int mtp_batch_rows() const { return mtp_batch_enabled() ? std::min(1024, opt_.max_batch * 16) : 0; }
  double single_prior_slope() const { return 0.011; }
  double batch_prior_slope() const { return 0.008; }
  // Calibrated log-odds acceptance prior for DFlash-2 softmax probabilities (buckets: <0, 0..1, 1..2, 2..3, 3..4, 4..5, 5..7, >=7).
  const double* default_mtp_prior() const {
    static constexpr double kPrior[8] = {0.30, 0.62, 0.81, 0.92, 0.97, 0.99, 0.995, 0.998};
    return kPrior;
  }
  long graph_captures() const { return model_.eng().graph_captures(); }
  long graph_eager_runs() const { return 0; }

 private:
  void layer_yield_point();
  std::span<float> forward_verify_parts_view(const VerifyPart* parts, int S, ForwardStats* stats);
  void apply_penalties_dev(int M);
  void apply_penalties_dev_slice(const hive::presence::GpuBatch& pen, int row0, int mc);
  void apply_mask_dev(int M);
  void apply_mask_dev_slice(const std::vector<float>& rmask, const std::vector<float>* rctx, int row0, int mc);
  void cands(int M, bool argmax_only = false);
  void cands_slice(int row0, int mc, int total_M, bool argmax_only, bool sync_now = true);

  Model& model_;
  ExpertStore& store_;
  RuntimeOptions opt_;
  bool prefill_pending_ = false;
  bool verify_logits_ = true;
  bool verify_full_cands_ = true;
  bool batch_full_cands_ = false;
  bool last_verify_chunked_ = false;
  bool mtp_batch_ = false;
  bool tree_spec_on_ = true;
  int tree_budget_ = 32;
  int draft_limit_ = 15;
  int mtp_batch_k_ = 0;
  int rows_cap_ = 128;

  ly::State ly_;
  double ly_progress_ = 0;
  ly::Progress prog_;
  bool ly_small_ = false;

  hive::presence::GpuBatch row_pen_, last_row_pen_;
  DevBuf pen_ids_d_, pen_cnts_d_, pen_offs_d_, pen_p_d_, pen_f_d_;
  uint8_t* pen_stage_pin_ = nullptr;
  size_t pen_stage_pin_cap_ = 0;
  DevBuf pen_stage_d_;

  std::vector<int32_t> mask_host_, cond_host_[hive::tmask::kCtxLists];
  std::vector<uint8_t> ctx_host_;
  DevBuf mask_ids_d_, cond_ids_d_[hive::tmask::kCtxLists], mask_pen_d_;
  DevBuf mask_packed_d_;
  int mask_packed_n_ = 0;
  float* mask_pen_pin_ = nullptr;
  std::vector<float> mask_pen_shadow_;
  int mask_pen_shadow_rows_ = 0;
  std::vector<float> row_mask_, row_ctx_[hive::tmask::kCtxLists];
  std::vector<float> last_row_mask_, last_row_ctx_[hive::tmask::kCtxLists];
  float eng_cap_ = hive::tmask::kCtxMaxShift;
  float para_cap_ = hive::tmask::kCtxParaShift;
  std::vector<int32_t> flat_ids_scratch_;

  float* cand_it_h_ = nullptr;
  float* cand_it_d_ = nullptr;
  std::vector<float> cand_it_shadow_;
  DevBuf cand_it_dev_;
  int32_t* next_h_ = nullptr;
  float* cand_max_h_ = nullptr;
  float* cand_sum_h_ = nullptr;
  int32_t* cand_idx_h_ = nullptr;
  float* cand_val_h_ = nullptr;
  DevBuf cand_results_, cand_ws_;

  static constexpr size_t kPinChunk = 8u << 20;  // 8 MiB x 2 = 16 MiB pinned double-buffer for save_image/load_image
  mutable uint8_t* pin_buf_[2] = {nullptr, nullptr};
  mutable cudaEvent_t pin_ev_[2] = {nullptr, nullptr};

  // Async off-thread checkpoint finalization (HIVE_GLIMMER_CKPT_ASYNC=1): GPU->pinned DMA runs on main stream,
  // pinned->host memcpy finishes on background worker thread with zero decode stall.
  struct AsyncCopy {
    uint8_t* dst = nullptr;
    size_t off = 0;
    size_t n = 0;
  };
  struct AsyncJob {
    cudaEvent_t ev = nullptr;
    std::vector<AsyncCopy> copies;
    std::shared_ptr<SeqImage::ReadyFence> fence;
  };
  void flush_async_ckpt() const;
  bool ckpt_async_ = true;
  size_t async_bounce_bytes_ = 96u << 20;
  mutable uint8_t* async_bounce_ = nullptr;
  mutable cudaEvent_t async_ev_ = nullptr;
  mutable std::mutex async_mu_;
  mutable std::condition_variable async_cv_;
  mutable bool async_stop_ = false;
  mutable bool async_busy_ = false;
  mutable AsyncJob async_job_;
  mutable std::thread async_th_;

  // GPU-resident LRU shared-prefix cache (HIVE_GLIMMER_VRAM_PREFIX_CACHE_MB, default 2048 MiB):
  // restores hot shared prefixes via D2D cudaMemcpyAsync (~0.2 ms) instead of host H2D (24-94 ms).
  // Automatically evicted first inside kv_reclaim before any live session is touched.
  struct VramPrefixEntry {
    uint32_t generation = 0;
    int64_t pos = 0;
    std::vector<int32_t> tokens;
    VramPrefixBlob blob;
    uint64_t lru_tick = 0;
  };
  bool evict_one_vram_prefix() const;
  void try_store_vram_prefix(const Seq& s) const;
  size_t vram_prefix_budget_bytes_ = 0;
  size_t vram_prefix_entry_cap_bytes_ = 512u << 20;
  mutable size_t vram_prefix_used_bytes_ = 0;
  mutable uint64_t vram_prefix_tick_ = 0;
  mutable std::vector<VramPrefixEntry> vram_prefix_cache_;
};

}  // namespace hive::glimmer::fam
