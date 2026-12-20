// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Mistral Large 5 (NemoChonk) family for hived (built as hived_ml5 with -DHIVE_FAMILY_ML5).
// Wraps Ml5Model, Ml5Experts, Ml5Engine, and Ml5Vision into the shared hived.cpp daemon contract.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/devmem.h"
#include "hive/gpu_marks.h"
#include "hive/host_image.h"
#include "hive/layer_yield.h"
#include "hive/ml5/ml5_engine.h"
#include "hive/ml5/ml5_experts.h"
#include "hive/ml5/ml5_model.h"
#include "hive/ml5/ml5_vision.h"
#include "hive/spec_sample.h"
#include "hive/token_mask.h"

namespace hive::ml5::fam {

constexpr const char* kFamily = "mistral_large5";

struct Config {
  int vocab = 0, n_layers = 0;
  std::vector<int> engram_layer_ids;
  int vision_max_tokens = 0, vision_downsample = 2;
  int window = 2048;
  Ml5Model* ml5 = nullptr;
};

class CkptRef {
 public:
  explicit CkptRef(Ml5Model* m = nullptr) : m_(m) {}
  size_t release_all() { return m_ ? m_->ckpt().release_all() : 0; }
 private:
  Ml5Model* m_ = nullptr;
};

class Model {
 public:
  Model(const std::string& ckpt, int max_layer, int64_t max_ctx);
  const Config& cfg() const { return cfg_; }
  int n_loaded_layers() const { return cfg_.n_layers; }
  bool has_head() const { return true; }
  void load_mtp() { m_->load_mtp(); }
  int n_mtp() const { return m_->mtp().loaded ? m_->cfg().mtp_depth : 0; }
  CkptRef& ckpt() { return ckpt_ref_; }
  Ml5Model& ml5() { return *m_; }
 private:
  std::unique_ptr<Ml5Model> m_;
  Config cfg_;
  CkptRef ckpt_ref_{nullptr};
};

struct RecLayout { size_t total = 0; };

class ExpertStore {
 public:
  struct CacheStats {
    int resident = 0, unique = 0, pending = 0, duplicates = 0, invalid_mappings = 0;
    uint64_t promotions = 0, commits = 0, evictions = 0, duplicate_skips = 0, h2d_records = 0, d2d_records = 0;
  };
  ExpertStore(const Config& c, int n_layers, size_t cache_bytes, int cpu_threads, int n_mtp, bool defer_slots);
  void load_layer_experts(CkptRef&, int) { ensure_loaded(); }
  template <class... A> void load_bulk(A&&...) { ensure_loaded(); }
  void ensure_loaded();
  void pin_all() {}
  template <class... A> void load_engram(A&&...) {}
  template <class... A> void engram_ssd_finish(A&&...) {}
  std::vector<uint64_t> host_checksums(int) const { return {}; }
  const RecLayout& layout() const { return lay_; }
  int alloc_cache(int slots) { return x_->alloc_cache((size_t)std::max(0, slots) * lay_.total); }
  static int fit_slots(size_t free_bytes, size_t reserve, size_t rec) {
    return free_bytes > reserve ? (int)((free_bytes - reserve) / rec) : 0;
  }
  CacheStats cache_stats() const;
  int n_slots() const { return x_->n_slots(); }
  int n_resident() const { return x_->n_resident(); }
  uint64_t total_uses() const { return x_->stats().routed; }
  size_t experts_host_bytes() const { return x_->host_bytes(); }
  size_t engram_host_bytes() const { return 0; }
  std::vector<std::pair<int, double>> coverage(const std::vector<int>&) const { return {}; }
  int staging_slots() const { return x_->staging_slots(); }
  int elastic_slots() const { return 0; }
  int sleep_phys_slots() const { return x_->slots_before_sleep(); }
  std::vector<int32_t> resident_keys_by_score() const { return x_->resident_keys_by_score(); }
  int n_layers() const { return x_->n_moe_layers(); }
  int E() const { return x_->n_experts(); }
  Ml5Experts& experts() { return *x_; }
 private:
  Ml5Model* model_ = nullptr;
  std::unique_ptr<Ml5Experts> x_;
  RecLayout lay_;
  int threads_ = 16;
  bool loaded_ = false;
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
  int max_chunk = 256, max_batch = 8;
  int64_t max_ctx = 65536;
  std::string dump_dir, inject_dir;
  int prefill_threshold = 1024, decode_gpu_share = 0, promote_per_token = 8, promote_misses = 0;
  float promote_miss_ratio = 0.f;
  int warm_cap = 2048;
  bool vision = false, vision_lazy = true, decoder_replay = false, mtp = false;
  int decoder_tail = 0, prefill_tile = 1, vision_max_patches = 0;
  int sampler_cands = 1024;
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

// Asynchronous checkpoint fence (Runtime::save_image, HIVE_ML5_CKPT_ASYNC):
// tracks in-flight D2H copies for a sequence or host image so resets, KV reallocs,
// loads, and destruction wait cleanly before touching device/host buffers.
struct CkptFence {
  std::mutex m;
  std::condition_variable cv;
  int n = 0;
  void add() { std::lock_guard<std::mutex> lk(m); ++n; }
  void done() { { std::lock_guard<std::mutex> lk(m); --n; } cv.notify_all(); }
  void wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return n == 0; }); }
};

struct Seq : Ml5Seq {
  static uint32_t next_uid() { static uint32_t n = 0; return ++n; }
  uint32_t uid = next_uid();
  uint32_t generation = uid;
  std::vector<int32_t> tokens;
  std::vector<int64_t> engram_history;
  bool mtp_hidden_valid = false;
  bool broken = false;
  std::vector<int32_t> verify_ids;
  std::shared_ptr<CkptFence> ckpt_fence = std::make_shared<CkptFence>();
  ~Seq() { ckpt_fence->wait(); }
};

struct SeqImage {
  int64_t pos = 0;
  int64_t rope_delta = 0;
  bool h_last_valid = false;
  int64_t mtp_written = 0;
  uint32_t generation = 0;
  std::vector<int32_t> tokens;
  std::vector<int64_t> engram_history;
  bool mtp_hidden_valid = false;
  std::vector<HostImageBuffer> bufs;
  std::shared_ptr<CkptFence> fence;

  template <class A>
  void fields(A& a) {
    a.i64(pos); a.i64(rope_delta); a.flag(h_last_valid); a.i64(mtp_written);
    a.u32(generation); a.vi32(tokens); a.vi64(engram_history); a.flag(mtp_hidden_valid); a.bufs(bufs);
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
  void trim_seq(Seq& s) const { reset_seq(s); }
  void set_kv_reclaim(std::function<bool()> f) { eng_->kv_reclaim_ = std::move(f); }
  bool kv_reclaimable(const Seq& s) const { return eng_->kv_above_base(s); }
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
  bool tail_mode_for(int) const { return false; }
  bool has_vision() const {
    return opt_.vision && model_.ml5().cfg().has_vision &&
           const_cast<Model&>(model_).ml5().ckpt().has("vision_encoder.patch_conv.weight");
  }
  void ensure_vision();
  void release_vision_if_idle() {}
  int max_batch() const { return opt_.max_batch; }
  int prefill_tile() const { return 1; }
  int prefill_slots() const { return 1; }
  int host_slots() const { return 0; }
  bool batch_prefill() const { return false; }
  int slots_for(int M) const { const int c = std::max(opt_.max_chunk, 64); return std::max(1, (M + c - 1) / c); }
  void forward_multi(std::vector<PrefillPart>& parts, ForwardStats* stats);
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
  int image_patch_bytes() const { return Ml5Vision::kPatchDim * 2; }  // 3 * 14 * 14 bf16 = 1176 B
  int promote_after_step() { return 0; }
  int warm_from_keys(const std::vector<int32_t>& keys) { return store_.experts().warm_from_keys(keys); }
  size_t sleep_release() {
    ckpt_drain_all();
    if (eng_) {
      CUDA_CHECK(cudaStreamSynchronize(eng_->stream()));
      eng_->clear_decode_graphs();
    }
    vision_.reset();
    return store_.experts().sleep_release();
  }
  int wake_restore(size_t reserve, std::string* why) {
    Ml5Experts& x = store_.experts();
    const int n = x.wake_alloc(reserve > 0 ? -1 : x.slots_before_sleep(), reserve);
    if (n < 0 && why) {
      size_t fr = 0, tot = 0;
      cudaMemGetInfo(&fr, &tot);
      *why = "not enough free VRAM for ML5 expert cache (free " + std::to_string((long long)(fr >> 20)) + " MiB)";
    }
    return n;
  }
  int wake_warm(const std::vector<int32_t>& keys, const std::function<void(int, int)>& progress = {}) {
    if (store_.experts().asleep()) return 0;
    const int n = warm_from_keys(keys);
    if (progress) progress((int)keys.size(), (int)keys.size());
    return n;
  }
  bool asleep() const { return const_cast<ExpertStore&>(store_).experts().asleep(); }
  void set_layer_yield(ly::Hooks h) { ly_.h = std::move(h); }
  void set_progress(ly::Progress p) { prog_ = std::move(p); }
  void progress_point() { ly::progress_point(prog_, ly_progress_, ly_.depth, ly::steady_ms); }
  void progress_point_gpu() { ly::progress_point_f(prog_, [this] { return pg_marks_.reached(); }, ly_.depth, ly::steady_ms); }
  bool layer_yield_on() const { return ly_.on(); }
  int layer_yield_kind() const { return ly::kLayer; }
  bool in_layer_yield() const { return ly_.depth > 0; }
  const ly::Stats& layer_yield_stats() const { return ly_.st; }
  double layer_yield_resume_ms() const { return ly_.last; }
  double layer_yield_progress() const { return ly_progress_; }
  int layer_yield_cap() const { return ly_.cap; }
  const RuntimeOptions& opt() const { return opt_; }
  const std::vector<int32_t>* token_mask() const { return mask_ids_h_.empty() ? nullptr : &mask_ids_h_; }
  void set_row_mask(const std::vector<float>& flags) { row_mask_ = flags; }
  const std::vector<uint8_t>* token_ctx() const { return ctx_host_.empty() ? nullptr : &ctx_host_; }
  float token_eng_cap() const { return cond_host_[2].empty() ? 0.f : eng_cap_; }
  float token_para_cap() const { return para_cap_; }
  void set_row_mask_ctx(const std::vector<float>* rows) {
    for (int k = 0; k < hive::tmask::kCtxLists; ++k) {
      if (rows) row_ctx_[k] = rows[k];
      else row_ctx_[k].clear();
    }
  }
  bool cands_argmax_only() const { return argmax_only_; }
  int n_cands() const { return opt_.sampler_cands; }
  float* row_inv_temp() { return cand_it_h_; }
  const int32_t* cand_idx(int m) const { return cand_idx_h_ + (size_t)m * opt_.sampler_cands; }
  const float* cand_val(int m) const { return cand_val_h_ + (size_t)m * opt_.sampler_cands; }
  float row_max(int m) const { return cand_max_h_[m]; }
  float row_sumexp(int m) const { return cand_sum_h_[m]; }
  int32_t row_argmax(int m) const { return next_h_[m]; }

  // Sequential MTP speculative decoding hooks (staged, sampled, and batched)
  struct DraftSampling {
    float temperature = 0.f, top_p = 1.f;
    int top_k = 0;
    float min_p = 0.f;
    std::mt19937_64* rng = nullptr;
  };
  bool mtp_enabled() const { return eng_->mtp_on(); }
  int mtp_block() const { return eng_->mtp_on() ? eng_->mtp_k() : 0; }
  void set_draft_limit(int k) { draft_limit_ = std::max(0, std::min(k, eng_->mtp_k())); }
  void mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                 const DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* qd = nullptr);
  int mtp_draft_stage(Seq& seq, int32_t tok, int k0, int k1, std::vector<int32_t>& drafts, std::vector<float>& conf,
                      ForwardStats* stats, const DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* qd = nullptr);
  void mtp_draft_batch(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                       std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf, ForwardStats* stats);
  void mtp_draft_batch_sampled(std::vector<Seq*>& seqs, const std::vector<int32_t>& toks,
                               const std::vector<DraftSampling>& sd,
                               std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                               std::vector<std::vector<hive::spec::Dist>>& qd, ForwardStats* stats);
  void set_verify_logits(bool on) { verify_logits_ = on; verify_full_cands_ = true; }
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
  bool mtp_batch_enabled() const { return eng_->mtp_on() && mtp_batch_on_; }
  void set_mtp_batch(bool on) { mtp_batch_on_ = on; }
  int mtp_batch_rows() const {
    if (!eng_->mtp_on()) return 0;
    static const int cap = [] {
      const char* v = getenv("HIVE_ML5_MTP_BATCH_ROWS");
      return (v && *v) ? std::max(0, std::min(32, atoi(v))) : 8;
    }();
    return cap;
  }
  long graph_captures() const { return eng_->graph_captures(); }
  long graph_eager_runs() const { return 0; }
  long graph_replays() const { return eng_->graph_replays(); }
  long timing_warmup_samples() const { return 0; }

 private:
  struct CkptJob {
    int slot = 0;
    size_t slot_parts = 0;
    cudaEvent_t ready = nullptr;
    std::vector<std::tuple<uint8_t*, const uint8_t*, size_t>> parts;
    std::vector<std::shared_ptr<uint8_t>> keep;
    std::shared_ptr<CkptFence> seq_fence, img_fence, dep_fence;
  };
  void stage_d2h(void* dst, const void* src, size_t n) const;
  int ckpt_slot(size_t bytes) const;
  void ckpt_worker() const;
  void ckpt_drain_all() const;
  void wait_kv_grow(const Seq& s, int extra) const;
  void apply_token_mask_dev(int rows);
  void clear_row_mask();
  void cands_dev(int M, bool argmax_only = false);
  void copy_verify_logits(int rows, std::vector<float>& out);
  void stats_delta(ForwardStats* st, const Ml5CacheStats& before) const;
  void layer_yield_point();

  Model& model_;
  ExpertStore& store_;
  RuntimeOptions opt_;
  std::unique_ptr<Ml5Engine> eng_;
  std::unique_ptr<Ml5Vision> vision_;
  bool prefill_pending_ = false;
  bool verify_logits_ = true;
  bool verify_full_cands_ = true;
  bool batch_full_cands_ = false;
  bool verify_view_ = false;
  int verify_rows_ = 0;
  size_t verify_view_size_ = 0;
  bool mtp_batch_on_ = false;
  int draft_limit_ = 3;
  int batch_draft_k_ = 3;
  int rows_cap_ = 32;
  std::vector<Seq*> last_vb_seqs_;

  ly::State ly_;
  double ly_progress_ = 0;
  ly::Progress prog_;
  ly::GpuMarks pg_marks_;

  std::vector<int32_t> mask_ids_h_;
  std::vector<float> row_mask_;
  DevBuf mask_ids_d_;
  float* mask_flags_h_ = nullptr;
  float* mask_flags_d_ = nullptr;
  std::vector<uint8_t> ctx_host_;
  std::vector<int32_t> cond_host_[hive::tmask::kCtxLists];
  std::vector<float> row_ctx_[hive::tmask::kCtxLists];
  DevBuf cond_ids_d_[hive::tmask::kCtxLists];
  float* cond_flags_h_[hive::tmask::kCtxLists] = {};
  float* cond_flags_d_[hive::tmask::kCtxLists] = {};
  float eng_cap_ = hive::tmask::kCtxMaxShift;
  float para_cap_ = hive::tmask::kCtxParaShift;
  bool argmax_only_ = false;
  float* cand_it_h_ = nullptr;
  float* cand_it_d_ = nullptr;
  std::vector<float> cand_it_shadow_;
  DevBuf cand_it_dev_;
  int32_t* cand_idx_h_ = nullptr;
  float* cand_val_h_ = nullptr;
  float* cand_max_h_ = nullptr;
  float* cand_sum_h_ = nullptr;
  int32_t* next_h_ = nullptr;
  float* logits_pin_ = nullptr;
  DevBuf cand_results_, cand_ws_;
  DevBuf vis_emb_d_;

  mutable uint8_t* stage_buf_ = nullptr;
  mutable size_t stage_cap_ = 0;
  mutable std::mutex ckpt_mu_;
  mutable std::condition_variable ckpt_cv_;
  mutable std::thread ckpt_thr_;
  mutable bool ckpt_stop_ = false;
  mutable cudaStream_t ckpt_st_ = nullptr;
  mutable std::deque<std::shared_ptr<CkptJob>> ckpt_q_;
  mutable bool ckpt_busy_[2] = {false, false};
  mutable DevBuf ckpt_scratch_[2];
  mutable uint8_t* cstage_[2] = {nullptr, nullptr};
  mutable cudaEvent_t cstage_ev_[2] = {nullptr, nullptr};
};

}  // namespace hive::ml5::fam
