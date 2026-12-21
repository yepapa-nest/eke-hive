// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Qwen3.8-Flash-Next family for hived (built as hived_qwen with -DHIVE_FAMILY_QWEN). The same surface hived sees in every family (see
//   hive/glm/hived_family.h, which this file follows): Config, Model, ExpertStore, RuntimeOptions, ForwardStats, ImageInput, PrefillPart,
//   Seq, SeqImage, Runtime and the load helpers — here wrapping QwenModel, GlmExperts (the shared NVFP4 expert store) and QwenEngine.
//   Not supported yet in this family (reported, not faked): batched prefill. Images and video frame pairs go through QwenVision (one
//   span per temporal patch — the server sends each pair of video frames as its own span).
#pragma once
#include <cstdint>
#include "hive/presence.h"
#include "hive/token_mask.h"
#include <functional>
#include <thread>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/devmem.h"
#include "hive/glm/glm_experts.h"
#include "hive/qwen/qwen_engine.h"
#include "hive/qwen/qwen_fp8_experts.h"
#include "hive/qwen/qwen_model.h"
#include "hive/qwen/qwen_vision.h"
#include "hive/host_image.h"
#include "hive/layer_yield.h"
#include "hive/gpu_marks.h"  // read progress the GPU has reached (HIVE_STAGE_PROGRESS_MS)
#include "hive/spec_sample.h"

namespace hive::qwen::fam {

using glm::GlmExperts;
using glm::GlmCacheStats;

constexpr const char* kFamily = "qwen4_exp";

struct Config {
  int vocab = 0, n_layers = 0;
  std::vector<int> engram_layer_ids;    // none (no engram tables in this family; the PLE table is the engine's)
  int vision_max_tokens = 0, vision_downsample = 1;
  int window = 0;
  QwenModel* qm = nullptr;              // back pointer for the store/runtime wrappers
};

// Checkpoint page cache release after the load (same call hived makes on the DeepSeek checkpoint).
class CkptRef {
 public:
  explicit CkptRef(QwenModel* m) : m_(m) {}
  size_t release_all() { return m_ ? m_->ckpt().release_all() : 0; }
 private:
  QwenModel* m_;
};

class Model {
 public:
  Model(const std::string& ckpt, int max_layer, int64_t max_ctx);
  const Config& cfg() const { return cfg_; }
  int n_loaded_layers() const { return cfg_.n_layers; }
  bool has_head() const { return true; }
  void load_mtp() {}                    // the MTP layer is loaded by the constructor (HIVE_QWEN_MTP_K=0 skips it)
  int n_mtp() const { return 0; }       // (no separate expert layers for the store: the MTP experts live in VRAM, QwenModel)
  CkptRef& ckpt() { return ckpt_ref_; }
  QwenModel& qm() { return *m_; }
 private:
  std::unique_ptr<QwenModel> m_;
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
  void load_layer_experts(CkptRef&, int) { ensure_loaded(); }  // the first call loads every routed expert (GlmExperts::load_all)
  template <class... A> void load_bulk(A&&...) { ensure_loaded(); }
  void ensure_loaded();
  void pin_all() {}
  template <class... A> void load_engram(A&&...) {}
  template <class... A> void engram_ssd_finish(A&&...) {}
  std::vector<uint64_t> host_checksums(int) const { return {}; }
  const RecLayout& layout() const { return lay_; }
  // slots beyond the expert count are not allocated (with the whole card every record fits); a VRAM budget (HIVE_QWEN_VRAM_MB) caps them
  int alloc_cache(int slots);
  int clamp_slots(int slots) const;   // at most the expert count, and what HIVE_QWEN_VRAM_MB / runtime budget leaves
  void set_runtime_budget(size_t bytes) { runtime_budget_set_ = true; runtime_budget_ = bytes; }
  bool has_runtime_budget() const { return runtime_budget_set_; }
  size_t runtime_budget() const { return runtime_budget_; }
  static int fit_slots(size_t free_bytes, size_t reserve, size_t rec) { return free_bytes > reserve ? (int)((free_bytes - reserve) / rec) : 0; }
  CacheStats cache_stats() const;
  int n_slots() const { return fp8_ ? fp8_->n_keys() : x_->n_slots(); }
  int n_resident() const { return fp8_ ? fp8_->n_resident() : x_->n_resident(); }
  int n_pending() const { return fp8_ ? 0 : x_->n_pending(); }
  uint64_t total_uses() const { return stats().routed; }
  size_t experts_host_bytes() const { return fp8_ ? fp8_->host_bytes() : x_->host_bytes(); }
  size_t engram_host_bytes() const { return 0; }
  std::vector<std::pair<int, double>> coverage(const std::vector<int>&) const { return {}; }
  int staging_slots() const { return fp8_ ? 0 : x_->staging_slots(); }
  int elastic_slots() const { return 0; }
  int sleep_phys_slots() const { return fp8_ ? fp8_->n_keys() : x_->slots_before_sleep(); }
  std::vector<int32_t> resident_keys_by_score() const { return fp8_ ? std::vector<int32_t>{} : x_->resident_keys_by_score(); }
  int n_layers() const { return fp8_ ? fp8_->n_layers() : x_->n_moe_layers(); }
  int E() const { return fp8_ ? fp8_->n_experts() : x_->n_experts(); }
  bool is_fp8() const { return fp8_ != nullptr; }
  bool asleep() const { return fp8_ ? fp8_->asleep() : x_->asleep(); }
  const GlmCacheStats& stats() const { return fp8_ ? fp8_->stats() : x_->stats(); }
  void reset_row_stats() { if (x_) x_->reset_row_stats(); }
  int row_hit(int m) const { return x_ ? x_->row_hit(m) : 0; }
  int row_cpu(int m) const { return x_ ? x_->row_cpu(m) : 0; }
  size_t sleep_release() { return fp8_ ? fp8_->sleep_release() : x_->sleep_release(); }
  int warm_from_keys(const std::vector<int32_t>& keys) { return fp8_ ? fp8_->n_resident() : x_->warm_from_keys(keys); }
  GlmExperts* nvfp4_ptr() { return x_.get(); }
  QwenFp8Experts* fp8_ptr() { return fp8_.get(); }
  GlmExperts& experts() { return *x_; }
 private:
  std::unique_ptr<GlmExperts> x_;
  std::unique_ptr<QwenFp8Experts> fp8_;
  RecLayout lay_;
  int threads_;
  bool loaded_ = false;
  QwenModel* qm_ = nullptr;
  bool runtime_budget_set_ = false;
  size_t runtime_budget_ = 0;
};

// load helpers (DeepSeek: bulk_load.h / expert_store.h) — the expert load is one parallel pass (GlmExperts::load_all)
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
  int max_chunk = 64, max_batch = 8;
  int64_t max_ctx = 4096;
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

// Asynchronous checkpoint copies (Runtime::save_image, HIVE_QWEN_CKPT_ASYNC): a sequence / image with copies in flight. Everything that
//   rewrites a sequence's rows below its imaged position (reset_seq, load_image, destruction) or reads an image waits for zero.
struct CkptFence {
  std::mutex m;
  std::condition_variable cv;
  int n = 0;
  void add() { std::lock_guard<std::mutex> lk(m); ++n; }
  void done() { { std::lock_guard<std::mutex> lk(m); --n; } cv.notify_all(); }
  void wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return n == 0; }); }
};

struct Seq : QwenSeq {
  static uint32_t next_uid() { static uint32_t n = 0; return ++n; }
  uint32_t uid = next_uid();
  uint32_t generation = uid;
  std::vector<int64_t> engram_history;  // always empty (hived copies it around)
  bool mtp_hidden_valid = false;
  std::shared_ptr<CkptFence> ckpt_fence = std::make_shared<CkptFence>();
  ~Seq() { ckpt_fence->wait(); }   // device buffers are freed after this: no copy may still read them
};

// Host image of a sequence: linear-attention conv + recurrent states and the PLE conv state (fixed size), the attention / indexer caches and
//   rope coordinates up to pos, the MTP cache and last hidden stream.
struct SeqImage {
  int64_t pos = 0;
  int64_t rope_delta = 0;
  bool h_last_valid = false;
  int64_t mtp_written = 0;
  uint32_t generation = 0;
  std::vector<int32_t> tokens;
  std::vector<int64_t> engram_history;
  bool mtp_hidden_valid = false;
  // in Runtime::save_image order; HIVE_CKPT_DELTA shares the still-exact prefix segments of the previous image (host_image.h)
  std::vector<HostImageBuffer> bufs;
  std::vector<std::vector<uint8_t>> tail;   // hybrid placement: the CPU-tail layers' state (cpu::CpuSeq::save_bytes)
  std::shared_ptr<CkptFence> fence;         // copies into bufs still in flight (load_image waits)
  // session store (hive/session_store.h): every member in a fixed order · waits for the copies in flight before the bytes are read
  template <class A> void fields(A& a) { a.i64(pos); a.i64(rope_delta); a.flag(h_last_valid); a.i64(mtp_written); a.u32(generation); a.vi32(tokens); a.vi64(engram_history); a.flag(mtp_hidden_valid); a.bufs(bufs); a.bytesv(tail); }
  void wait_ready() const { if (fence) fence->wait(); }
  size_t allocated_bytes(std::set<const void*>& seen) const {
    if (!seen.insert(this).second) return 0;
    size_t b = sizeof(*this) + tokens.capacity() * 4 + bufs.capacity() * sizeof(HostImageBuffer);
    for (const auto& t : tail) b += t.capacity();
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
  // a sequence whose contents are no longer needed (its session evicted to a host image or flushed): reset and release all KV VRAM back to CUDA
  void trim_seq(Seq& s) const { reset_seq(s); eng_->release_kv(s); }
  bool kv_reclaimable(const Seq& s) const { return eng_->kv_above_base(s); }
  // RtHasBatchLazyRows: compute full candidate lists in forward_batch without copying full B x V logits to host
  void set_batch_full_cands(bool on) { batch_full_cands_ = on; }
  // false: forward_verify(_batch) skip the full-logit copy (rows × vocab floats to the host) and return logits_rows empty — for steps whose
  //   rows are all greedy (hived samples them from the device candidates' argmax)
  void set_verify_logits(bool on) { verify_logits_ = on; verify_full_cands_ = on; }
  // Rows on demand (2026-12-04): copy = the rows × vocab copy to the host as above; full_cands = the sampler's candidate lists (false = the
  //   argmax only). With copy off and full_cands on, a sampled request whose rule is decided by the candidates alone (0 < top_k ≤ n_cands,
  //   no presence penalty) takes no full row at all: the 3–5 MB device → host copy and its host copy per verify step are gone, and a row
  //   that is needed after all (a tool-name span) is read with verify_row(). Same tokens: the sampler reads the same numbers.
  void set_verify_mode(bool copy, bool full_cands) { verify_logits_ = copy; verify_full_cands_ = full_cands; }
  // forward_verify without the copy into the caller's vector: the pinned rows of this call (empty when the copy was off), valid until the
  //   next decode / verify call
  std::span<float> forward_verify_view(Seq& seq, const int32_t* ids, int M, ForwardStats* stats);
  // row `row` of the last verify call, read from the device into the pinned buffer (for calls made with the copy off)
  float* verify_row(int row);
  // answer-span token filter (hive/token_mask.h): the engine's list (nullptr = none loaded) and the per-row flags of the next decode / verify
  //   call (hived sets them before forward_batch / forward_verify / forward_verify_batch; consumed by that call)
  const std::vector<int32_t>* token_mask() const;
  void set_row_mask(const std::vector<float>& f) { row_mask_ = f; }
  // context lists (hive/token_mask.h): the engine's token class table (nullptr = none loaded) and the rows' shifts of the "kor" / "glue" lists
  const std::vector<uint8_t>* token_ctx() const;
  float token_eng_cap() const;
  float token_para_cap() const;
  void set_row_mask_ctx(const std::vector<float>* rows) { for (int k = 0; k < hive::tmask::kCtxLists; ++k) row_ctx_[k] = rows[k]; }
  // device-side presence / frequency penalties (hive/presence.h): applied to device logits after graph execution and before candidate extraction
  void set_row_penalties(hive::presence::GpuBatch b) { pen_batch_ = std::move(b); pen_armed_ = !pen_batch_.empty(); }
 private:
  bool verify_logits_ = true, verify_full_cands_ = true;
  bool batch_full_cands_ = false;
  int verify_rows_ = 0;                    // rows of the last verify call (verify_row)
  std::vector<float> row_mask_, row_ctx_[hive::tmask::kCtxLists];
  hive::presence::GpuBatch pen_batch_;
  bool pen_armed_ = false;
  std::vector<int32_t> resident_pen_ids_;
  std::vector<float> resident_pen_deltas_;
  DevBuf pen_ids_d_, pen_del_d_, pen_erows_d_, pen_etoks_d_, pen_edel_d_;
  void arm_mask(int rows);
  void apply_penalties_dev(int rows);
  // asynchronous checkpoint copies: a job copies host segments from device sources (immutable KV rows, or a device snapshot of the
  //   per-step state) on its own stream and thread
  struct CkptJob { std::vector<std::tuple<uint8_t*, const uint8_t*, size_t>> parts; size_t slot_parts = 0; int slot = -1; cudaEvent_t ready = nullptr;
                   std::shared_ptr<CkptFence> seq_fence, img_fence, dep_fence;
                   std::vector<std::shared_ptr<uint8_t>> keep; };   // references to the destination pieces until the copy is done
  mutable std::mutex ckpt_mu_;
  mutable std::condition_variable ckpt_cv_;
  mutable std::deque<std::shared_ptr<CkptJob>> ckpt_q_;
  mutable std::thread ckpt_thr_;
  mutable bool ckpt_stop_ = false;
  mutable cudaStream_t ckpt_st_ = nullptr;
  mutable DevBuf ckpt_scratch_[2];
  mutable bool ckpt_busy_[2] = {false, false};
  mutable void* cstage_[2] = {nullptr, nullptr};
  mutable cudaEvent_t cstage_ev_[2] = {nullptr, nullptr};
  void ckpt_worker() const;
  int ckpt_slot(size_t bytes) const;
  mutable void* stage_[2] = {nullptr, nullptr};   // pinned staging for save_image / load_image
  mutable cudaEvent_t stage_ev_[2] = {nullptr, nullptr};
  mutable int stage_slot_ = 0;
  mutable size_t stage_used_ = 0;
  mutable bool stage_inflight_[2] = {false, false};
  void stage_d2h(void* dst, const void* src, size_t n) const;
  void stage_h2d_begin() const;
  void stage_h2d_push(void* dst, const void* src, size_t n) const;
  void stage_h2d_end() const;
  void stage_h2d(void* dst, const void* src, size_t n) const;
 public:
  // hived's idle-session reclaim (one session per call, false when none): evict GPU prefix cache first before touching live sessions or expert slots
  void set_kv_reclaim(std::function<bool()> f);
  void save_image(const Seq& s, SeqImage& img, const SeqImage* base = nullptr) const;
  void load_image(Seq& s, const SeqImage& img) const;
  void quiesce_after_host_error();
  int32_t forward(Seq& seq, const int32_t* ids, int M, const std::vector<ImageInput>* images, std::vector<float>* logits_out,
                  ForwardStats* stats, bool upper_needed = true);
  int32_t forward(Seq& seq, const int32_t* ids, int M, std::vector<float>* logits_out, ForwardStats* stats) {
    return forward(seq, ids, M, nullptr, logits_out, stats);
  }
  void forward_batch(std::vector<Seq*>& seqs, const int32_t* ids, std::vector<int32_t>& next, std::vector<std::vector<float>>* logits_out,
                     ForwardStats* stats);
  bool tail_mode_for(int) const { return false; }
  // Vision encoder (model.visual, BF16, ~0.9 GB): loaded on the first image and kept until the next sleep (release_vision_if_idle is a
  //   no-op — reloading it for every request would shrink and regrow the expert cache each time).
  bool has_vision() const { return opt_.vision && const_cast<Model&>(model_).qm().ckpt().has("model.visual.patch_embed.proj.weight"); }
  void ensure_vision();
  void release_vision_if_idle() {}
  int max_batch() const { return opt_.max_batch; }
  // prefill "slots" = blocks of max_chunk rows the engine takes per call (layer-major prefill, HIVE_QWEN_PREFILL_TILES): hived sizes its
  //   prompt chunks as max_chunk × prefill_slots()
  int prefill_tile() const { return eng_->prefill_tiles(); }
  int prefill_slots() const { return eng_->prefill_tiles(); }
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
  int warm_cache() { return 0; }  // warming is paced inside GlmExperts::after_step (warm quota set after each prefill)
  int warm_cap() const { return opt_.warm_cap; }
  void set_warm_cap(int n) { opt_.warm_cap = n; }
  void warm_defer(int) {}
  int warm_left() const { return 0; }
  int image_patch_bytes() const { return QwenVision::kPatchDim * 2; }  // one temporal patch: 3 × 2 × 16 × 16 bf16
  int promote_after_step() { return 0; }
  int warm_from_keys(const std::vector<int32_t>& keys) { return store_.warm_from_keys(keys); }
  // Sleep (hived {"op":"sleep"} — level 1 here; level 2 offloads sessions through save_image, level 3 releases every VMM region: weights,
  //   sessions, scratch, cuBLAS workspace, all allocated through hive/devmem.h when HIVE_SLEEP_VMM=1): the expert slots and the staging ring
  //   are freed; wake re-allocates them (reserve > 0 = HIVE_CACHE_FIT: as many slots as the free VRAM minus reserve holds, else the count
  //   before the sleep) and wake_warm refills them from the resident list hived saved before the sleep.
  size_t sleep_release() { clear_vram_prefix_cache(); vision_.reset(); return store_.sleep_release(); }
  int wake_restore(size_t reserve, std::string* why);  // qwen_runtime.cpp (slot count clamped like at startup)
  // Runtime dynamic VRAM budget control (FP8 or NVFP4 VMM): trims idle KV, resizes expert cache and updates engine budget in place.
  bool supports_vram_resize() const {
    if (store_.is_fp8()) return true;
    const GlmExperts* ex = store_.nvfp4_ptr();
    return ex && (ex->vmm_enabled() || ex->asleep());
  }
  int resize_vram_budget(size_t limit_bytes, size_t reserve_bytes, std::string* why);
  void set_own_kv_fn(std::function<size_t()> fn) { eng_->set_own_kv_fn(std::move(fn)); }
  size_t seq_vram_bytes(const Seq& s) const { return s.vram_bytes(); }
  size_t vision_vram_bytes() const { return vision_ ? vision_->weight_bytes() : 0; }
  size_t vram_budget() const { return eng_->vram_budget(); }
  size_t own_vram_bytes() const { return eng_->own_vram_bytes(); }
  size_t experts_vram_bytes() const {
    if (const QwenFp8Experts* f = store_.fp8_ptr()) return f->vram_bytes();
    if (const GlmExperts* x = store_.nvfp4_ptr()) return x->vram_bytes();
    return 0;
  }
  bool experts_vmm() const {
    if (const QwenFp8Experts* f = store_.fp8_ptr()) return f->vmm_enabled();
    if (const GlmExperts* x = store_.nvfp4_ptr()) return x->vmm_enabled();
    return false;
  }
  int wake_warm(const std::vector<int32_t>& keys, const std::function<void(int, int)>& progress = {}) {
    if (store_.asleep()) return 0;
    const int n = warm_from_keys(keys);
    if (progress) progress((int)keys.size(), (int)keys.size());
    return n;
  }
  bool asleep() const { return store_.asleep(); }
  // Layer yield (HIVE_LAYER_YIELD — hive/layer_yield.h, the same hooks hived gives the DeepSeek runtime): a prefill forward pauses at layer
  //   boundaries (QwenEngine::layer_boundary) so hived can admit short requests and run decode steps of the active set. Nothing is copied:
  //   the inner forwards use rows the outer prefill does not hold (QwenEngine::yield_enter).
  void set_layer_yield(ly::Hooks h) { ly_.h = std::move(h); }
  void set_progress(ly::Progress p) { prog_ = std::move(p); }  // read progress inside a prefill forward (layer_yield.h Progress)
  void progress_point() { ly::progress_point(prog_, ly_progress_, ly_.depth, ly::steady_ms); }
  void progress_point_gpu() { ly::progress_point_f(prog_, [this] { return pg_marks_.reached(); }, ly_.depth, ly::steady_ms); }  // GPU runtimes: what the GPU passed
  bool layer_yield_on() const { return ly_.on(); }
  int layer_yield_kind() const { return ly::kLayer; }  // HIVE_LAYER_YIELD_INTRA is DeepSeek-only: this family pauses at layer boundaries only
  bool in_layer_yield() const { return ly_.depth > 0; }
  const ly::Stats& layer_yield_stats() const { return ly_.st; }
  double layer_yield_resume_ms() const { return ly_.last; }
  double layer_yield_progress() const { return ly_progress_; }  // (layers done) / layers of the paused prefill forward
  int layer_yield_cap() const { return ly_.cap; }  // the most rows a layer yield can lend (hived: whether a later yield can admit a waiting request)
  const RuntimeOptions& opt() const { return opt_; }
  int n_cands() const { return opt_.sampler_cands; }
  bool cands_argmax_only() const { return argmax_only_; }
  float* row_inv_temp() { return cand_it_h_; }
  const int32_t* cand_idx(int m) const { return cand_idx_h_ + (size_t)m * opt_.sampler_cands; }
  const float* cand_val(int m) const { return cand_val_h_ + (size_t)m * opt_.sampler_cands; }
  float row_max(int m) const { return cand_max_h_[m]; }
  float row_sumexp(int m) const { return cand_sum_h_[m]; }
  int32_t row_argmax(int m) const { return next_h_[m]; }
  bool mtp_enabled() const { return eng_->mtp_on(); }
  int mtp_block() const { return eng_->mtp_on() ? std::min(eng_->mtp_k(), draft_limit_) : 0; }
  void set_draft_limit(int k) { if (dflash2_dir()) draft_limit_ = std::max(0, k); }
  struct DraftSampling {
    float temperature = 0.f, top_p = 1.f;
    int top_k = 0;
    float min_p = 0.f;
    std::mt19937_64* rng = nullptr;
  };
  void mtp_draft(Seq& seq, int32_t tok, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                 const DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* qd = nullptr);
  // Steps k0 .. k1−1 of the draft chain (k0 = 0 starts it and clears drafts / conf; k0 > 0 continues the chain this sequence's last call
  //   left and appends). Returns the drafts made in all. hived's gate looks at the confidences between the stages (mtp_gate.h wants_more).
  int mtp_draft_stage(Seq& seq, int32_t tok, int k0, int k1, std::vector<int32_t>& drafts, std::vector<float>& conf, ForwardStats* stats,
                      const DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* qd = nullptr,
                      const hive::presence::State* presence = nullptr);
  // drafts for several sequences in one MTP chain of S rows (hived's spec-batch block; same drafts as S mtp_draft calls). seqs without a
  //   hidden state get no drafts (drafts[s] empty)
  void mtp_draft_batch(const std::vector<Seq*>& seqs, const std::vector<int32_t>& toks, std::vector<std::vector<int32_t>>& drafts,
                       std::vector<std::vector<float>>& conf, ForwardStats* stats);
  void mtp_draft_batch_sampled(const std::vector<Seq*>& seqs, const std::vector<int32_t>& toks, const std::vector<DraftSampling>& sd,
                               std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                               std::vector<std::vector<hive::spec::Dist>>& qd, ForwardStats* stats);
  void forward_verify(Seq& seq, const int32_t* ids, int M, std::vector<float>& logits_rows, ForwardStats* stats);
  void rollback(Seq& seq, int n_keep);
  struct VerifyPart { Seq* seq = nullptr; const int32_t* ids = nullptr; int M = 0; };
  void forward_verify_batch(std::vector<VerifyPart>& parts, std::vector<float>& logits_rows, ForwardStats* stats);
  std::span<float> forward_verify_batch_view(std::vector<VerifyPart>& parts, ForwardStats* stats);
  void rollback_batch(const std::vector<int>& n_keep);
  bool mtp_batch_enabled() const { return mtp_batch_; }
  // {"op":"set","mtp_batch":...} (hived): run-time switch. Batched verify buffers exist only when HIVE_MTP_BATCH was on at startup, so turning it on
  //   is absorbed (stays off) unless the startup value was on; turning it off and back on is allowed.
  void set_mtp_batch(bool on) {
    if (!mtp_batch_seen_) { mtp_batch_seen_ = true; mtp_batch_start_ = mtp_batch_; }
    mtp_batch_ = on && mtp_batch_start_;
  }
  int mtp_batch_rows() const { return mtp_batch_ ? std::min(kDecRows, rows_cap_) : 0; }   // verify rows of all parts in one forward
  // Not a graph-capture count (the engine captures decode / verify / draft graphs; the first two uses of a shape run eager): hived's MTP
  //   gate (HIVE_MTP_GATE3) drops step-cost samples taken while this counter moved — moved for verify steps within kWarmSteps decode steps
  //   after a prefill, when the expert cache may still be filling (the GLM runtime's reason).
  long graph_captures() const { return warm_samples_; }
  long graph_eager_runs() const { return warm_samples_; }

 private:
  void cands_dev(int M, bool argmax_only = false);
  bool argmax_only_ = false, verify_view_ = false;
  size_t verify_view_size_ = 0;
  void fill_cache();  // every expert resident whenever the slots can hold them all (see qwen_runtime.cpp)
  void stats_delta(ForwardStats* st, const GlmCacheStats& before) const;
  void cache_line(int M, const GlmCacheStats& before, double t0);  // HIVE_TRACE_CACHE: the [cache] line of a decode / verify step
  long cache_step_ = 0;
  // HIVE_PROFILE=N: host time inside a decode / verify call, one [call-host <kind>] line per N calls of a kind (tools/hive_monitor.py) —
  //   eng = the engine's forward call (its GPU part is in [fwd-host]) · logits = copying the pinned logits into the caller's vectors ·
  //   cands = sampler candidates on the GPU and their copy back (cands_dev) · rest = the remainder of the call (stats, [cache] line).
  //   Kinds: 0 decode (forward_batch) · 1 verify · 2 verify-batch.
  struct CallHost { long n = 0, rows = 0; double eng = 0, logits = 0, cands = 0, total = 0; };
  CallHost call_host_[3];
  void call_host(int kind, int rows, double t0, double eng_ms, double logits_ms, double cands_ms);  // t0 = call start (mono_ms)
  Model& model_;
  ExpertStore& store_;
  RuntimeOptions opt_;
  std::unique_ptr<QwenEngine> eng_;
  std::unique_ptr<QwenVision> vision_;
  bool prefill_pending_ = false;
  static constexpr int kWarmSteps = 32;
  long warm_samples_ = 0;
  int since_prefill_ = 1 << 30;
  ly::State ly_;
  bool ly_small_ = false;                  // HIVE_LAYER_YIELD_SMALL: also yield inside prefills below prefill_threshold (above the decode-path size)
  std::vector<float> prefill_logits_;      // logits of a prefill's last row (not logits_h_: decode steps run inside its layer yields resize that)
  double ly_progress_ = 0;
  ly::Progress prog_;                        // set_progress
  ly::GpuMarks pg_marks_;                    // layer-boundary events of the reporting forward
  void layer_yield_point();
  int rows_cap_ = 0;
  int draft_limit_ = 8;
  bool mtp_batch_ = false;                 // HIVE_MTP_BATCH (constructor)
  bool mtp_batch_seen_ = false, mtp_batch_start_ = false;  // set_mtp_batch: the startup value (captured on the first call, after the constructor)
  std::vector<QwenSeq*> vb_seqs_;          // parts of the last forward_verify_batch (for rollback_batch)
  float* cand_it_h_ = nullptr; float* cand_it_d_ = nullptr;
  std::vector<float> cand_it_shadow_;
  DevBuf cand_it_dev_;
  int32_t* cand_idx_h_ = nullptr; float* cand_val_h_ = nullptr; float* cand_max_h_ = nullptr; float* cand_sum_h_ = nullptr;
  int32_t* next_h_ = nullptr;
  DevBuf cand_results_, cand_ws_;
  // logits of the last decode / verify step, pinned: a copy into pageable memory that hived had just allocated took ~4.5 ms per verify step
  //   (CUPTI timeline, real chat c1: 66 gaps of 4.47 ms in 3 s between the head GEMM and the candidate kernels — ~10 % of the step time)
  float* logits_pin_ = nullptr;
  // GPU-resident LRU shared-prefix D2D cache (HIVE_QWEN_VRAM_PREFIX_CACHE_MB, default 2048 MiB):
  // restores cross-session shared prefixes via GPU D2D (<0.5 ms) instead of host PCIe H2D (20-50 ms).
  // Evicted first inside kv_reclaim before any live session or expert-cache slots.
  struct VramPrefixEntry {
    uint32_t generation = 0;
    int64_t pos = 0;
    int64_t rope_delta = 0;
    int64_t mtp_written = 0;
    bool h_last_valid = false;
    bool kv_fp8 = false;
    bool has_dflash2 = false;
    std::vector<int32_t> tokens;
    DevBuf blob;
    uint64_t lru_tick = 0;
  };
  mutable std::vector<VramPrefixEntry> vram_prefix_cache_;
  mutable size_t vram_prefix_used_bytes_ = 0;
  size_t vram_prefix_budget_bytes_ = 0;
  size_t vram_prefix_entry_cap_bytes_ = 512ull << 20;
  mutable uint64_t vram_prefix_tick_ = 0;
  bool evict_one_vram_prefix() const;
  void clear_vram_prefix_cache() const;
  void try_store_vram_prefix(const Seq& s, bool sync_stream) const;
};

}  // namespace hive::qwen::fam
