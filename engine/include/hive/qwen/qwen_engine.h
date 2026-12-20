// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Qwen3.8-Flash-Next forward pass: prefill of one sequence in chunks (or layer-major over several chunks), batched decode (one token per
//   sequence), MTP drafting / verify / rollback. Built after GlmEngine (hive/glm/glm_engine.h) — the same contract towards fam::Runtime and
//   hived, the same routed-expert store (GlmExperts: VRAM slot cache + pinned RAM + CPU misses), plus:
//   · Device routing (HIVE_QWEN_DEVICE_ROUTE, default on): while every routed expert is resident in VRAM (the "VRAM 100 %" configuration —
//     all 24,576 records fit the slot cache), decode and verify route on the device and run the experts from a device table of record
//     pointers: no host round trip per MoE layer (GlmExperts::decode_layer synchronizes the stream once per layer to read the routing).
//     As soon as one expert is not resident (the cache shrank for a long context, or a VRAM budget is set) the host path is used.
//   · VRAM budget (HIVE_QWEN_VRAM_MB, startup only; unset = the whole card): the most device memory this process may use. Everything that
//     sizes itself from free VRAM — the expert cache at startup, KV growth, the vision encoder — counts against min(free VRAM, budget − used).
//   · Rope coordinates per token (M-RoPE: images take (t, h, w) coordinates and shift the text after them — QwenSeq::rope_delta).
#pragma once
#include <functional>
#include <map>
#include <string>
#include <future>
#include <memory>
#include <vector>

#include "hive/cublas_ops.h"
#include "hive/grow_buf.h"
#include "hive/token_mask.h"
#include "hive/glm/glm_experts.h"
#include "hive/qwen/fn_mx.h"
#include "hive/qwen/gdn.h"
#include "hive/qwen/ple.h"
#include "hive/qwen/qsa.h"
#include "hive/qwen/qwen_cpu.h"
#include "hive/qwen/qwen_dflash2.h"
#include "hive/qwen/qwen_fp8_experts.h"
#include "hive/qwen/qwen_model.h"

namespace hive::qwen {

// decode / verify rows per forward (batched sequences × their verify rows): the GEMV kernels take up to 64 activation rows in one weight pass
constexpr int kDraftRows = 16;   // sequences per batched MTP draft (mtp_draft_batch)
constexpr int kDecRows = 64;


using glm::GlmExperts;
using glm::GlmCacheStats;

// One full-attention cache (main layer or MTP): address range for cap positions, memory mapped as the sequence grows (kv_reserve).
struct AttnCache {
  GrowBuf k, v, ik, gk;
  QsaCache view(const int32_t* rope, bool kv_fp8 = false) const {
    return QsaCache{kv_fp8 ? nullptr : k.as<bf16>(), kv_fp8 ? nullptr : v.as<bf16>(), ik.as<bf16>(), gk.as<bf16>(), rope,
                    kv_fp8 ? k.as<uint8_t>() : nullptr, kv_fp8 ? v.as<uint8_t>() : nullptr};
  }
};

struct QwenSeq {
  int64_t pos = 0, cap = 0;
  std::vector<int32_t> tokens;
  int64_t rope_delta = 0;             // text token at position p has rope coordinates p + rope_delta (≤ 0 after images)
  std::vector<DevBuf> conv, state;    // per linear layer: fp32 [3·10240], fp32 [48·128·128]
  std::vector<AttnCache> attn;        // per full-attention layer
  GrowBuf rope;                       // int32 [cap, 3]
  DevBuf ple_state;                   // fp32 [9, hc·hidden] (PLE conv inputs t−9 … t−1)
  bool broken = false;
  bool kv_fp8 = false;                // HIVE_QWEN_KV_FP8: QSA K/V stored as E4M3 + per-64 FP32 scales (kQsaFp8RowBytes/pos)
  size_t device_bytes = 0;
  int64_t kv_tokens = 0;              // positions backed by memory in every growing buffer
  // MTP: its own attention cache; entry j = f(main stream h_j, token x_{j+1}) at position j. Entries < mtp_written are exact.
  AttnCache mtp;
  DevBuf h_last;                      // bf16 [hc·hidden]: final hidden stream (before the mixer) of the last processed position
  bool h_last_valid = false;
  int64_t mtp_written = 0;
  std::unique_ptr<QwenDFlash2State> dflash2;
  std::unique_ptr<cpu::CpuSeq> tail;  // hybrid placement: the state of the CPU-tail layers (host memory)
  size_t vram_bytes() const {
    auto ab = [](const AttnCache& a) { return a.k.mapped + a.v.mapped + a.ik.mapped + a.gk.mapped; };
    size_t n = device_bytes + rope.mapped;
    for (const auto& a : attn) n += ab(a);
    if (h_last.p) n += ab(mtp);
    if (dflash2) n += dflash2->vram_bytes();
    return n;
  }
};

struct QwenForwardStats {
  double ms_total = 0, ms_moe = 0, ms_tail = 0;   // ms_tail: the CPU-tail layers (hybrid placement)
  int steps = 0;
  long device_route_steps = 0, host_route_steps = 0, hybrid_route_steps = 0;   // (hybrid steps also count as device-routed)
};

struct DraftPresence;

class QwenEngine {
 public:
  QwenEngine(QwenModel& m, GlmExperts& x, int max_chunk) : QwenEngine(m, &x, nullptr, max_chunk) {}
  QwenEngine(QwenModel& m, GlmExperts* x, QwenFp8Experts* fp8, int max_chunk);
  ~QwenEngine();
  void init_seq(QwenSeq& s, int64_t cap);
  // called by kv_reserve while VRAM is short, before the expert cache lends slots: free one idle sequence's KV, false when none is left
  std::function<bool()> kv_reclaim_;
  void reset_seq(QwenSeq& s);
  const float* logits_dev() const { return logits_dev_.as<float>(); }
  float* logits_dev_mut() { return logits_dev_.as<float>(); }
  // answer-span token filter (hive/token_mask.h): the list from HIVE_QWEN_TOKEN_MASK (int32 ids); arm_mask(flags, rows) makes the next
  //   decode / verify heads lower the listed logits of rows with a non-zero shift (the runtime arms every decode / verify call while a list is loaded,
  //   so captured graphs always hold the masking kernel); prefill heads are never masked (the host masks that row)
  const std::vector<int32_t>& token_mask() const { return mask_host_; }
  // context lists (hive/token_mask.h): HIVE_QWEN_TOKEN_MASK_KOR / _GLUE / _ENG (int32 ids) and HIVE_QWEN_TOKEN_CTX (one class byte per
  //   token); ctx[k] are the rows' shifts of list k (nullptr = none). They need the unconditional list and the class table.
  //   token_eng_cap(): the "eng" list's shift cap — HIVE_QWEN_TOKEN_ENG_SHIFT (default 5; 0 or no list = off).
  const std::vector<uint8_t>& token_ctx() const { return ctx_host_; }
  float token_eng_cap() const { return cond_host_[2].empty() ? 0.f : eng_cap_; }
  float token_para_cap() const { return para_cap_; }
  void arm_mask(const float* pen, int rows, const float* const* ctx = nullptr);
  void disarm_mask() { mask_armed_ = false; }
  const int32_t* route_ids_dev() const { return rids_.as<int32_t>(); }   // the last MoE layer's top-k ids [rows, k] (validation)
  // KV / rope memory follows use (cap only reserves addresses); growth takes VRAM above HIVE_CACHE_RESERVE_MB (within the budget), giving
  //   back expert-cache tail slots when needed. Throws if even that is not enough.
  void kv_reserve(QwenSeq& s, int64_t tokens, bool reclaim = true);   // reclaim: may call kv_reclaim_ (not from init_seq)
  static constexpr int64_t kKvSlack = 16;
  // Vision input of the next prefill: rows [row, row + n) of the ids passed to prefill() take their embedding from dev (bf16 [n, hidden]);
  //   images also carry their merged grid (gh × gw tokens) for the rope coordinates. The caller clears it after the prefill.
  struct EmbedOverride { int64_t row; int n; const bf16* dev; int gh, gw; };
  void set_embed_override(std::vector<EmbedOverride> v) { emb_over_ = std::move(v); }
  // Device memory for `bytes` within the budget and the reserve (expert-cache tail slots are given back first); give_back_room() regrows.
  void make_room(size_t bytes);
  void give_back_room();
  size_t vram_avail() const;          // min(free VRAM, budget − own_used) — what the engine may still allocate
  size_t own_vram_bytes() const;      // process-owned VRAM estimate (immune to co-resident GPU processes)
  size_t vram_budget() const { return budget_; }
  void set_vram_budget(size_t bytes) { budget_ = bytes; }
  void set_own_kv_fn(std::function<size_t()> fn) { own_kv_fn_ = std::move(fn); }
  bool kv_above_base(const QwenSeq& s) const { return s.kv_tokens > 0; }
  void release_kv(QwenSeq& s) { kv_trim(s, 0); }
  void prefill(QwenSeq& s, const int32_t* ids, int T, float* logits_last, bool compute_head = true);
  void decode(QwenSeq* const* seqs, const int32_t* ids, int M, float* logits);
  // MTP / DFlash2 (hived contract, as GlmEngine)
  bool mtp_on() const { return mtp_k_ > 0 && (dflash2_ != nullptr || m_.mtp() != nullptr); }
  bool dflash2_on() const { return dflash2_ != nullptr; }
  bool draft_ready(const QwenSeq& s) const {
    if (!mtp_on()) return false;
    if (dflash2_) {
      const bool df_ok = s.dflash2 != nullptr && s.pos > 0 && s.dflash2->length == s.pos;
      return dflash2_->is_dmtp() ? (df_ok && s.h_last_valid && m_.mtp() != nullptr) : df_ok;
    }
    return s.h_last_valid;
  }
  int mtp_k() const { return mtp_k_; }
  // k0 > 0 continues the chain of the previous call for the same sequence and entry (steps k0 .. k−1 from the hidden state step k0−1
  //   left; nothing else may have run on the engine in between): the same kernels on the same bytes as one call of k steps, so a caller
  //   can look at the first drafts' confidences before paying for the later ones. Returns the drafts made in all (k0 when the chain cannot
  //   be continued).
  int mtp_draft(QwenSeq& s, int32_t tok, int k, int32_t* drafts, float* conf, int k0 = 0,
                const std::vector<int32_t>* seen = nullptr, float pp = 0.f);
  // Sampled native MTP draft for temperature > 0 (HIVE_MTP_SAMPLE_DRAFTS): runs the k-step chain in a single CUDA graph,
  //   sampling each draft from the top-16 filtered distribution and returning (q_ids, q_probs) for exact lossless min(1, p/q) verification.
  int mtp_draft_sampled(QwenSeq& s, int32_t tok, int k, const Df2SampleSpec& spec, int32_t* drafts, float* conf,
                        int32_t* q_ids_out, float* q_probs_out, int k0 = 0);
  // Sampled DFlash2 draft for temperature > 0 (HIVE_MTP_SAMPLE_DRAFTS): draws tokens from the top-16 selector distribution and writes
  //   q_ids[i*16..i*16+15], q_probs[i*16..i*16+15] for exact lossless min(1, p/q) verification.
  int dflash2_draft_sampled(QwenSeq& s, int32_t tok, int k, const Df2SampleSpec& spec, int32_t* drafts, float* conf,
                            int32_t* q_ids_out, float* q_probs_out);
  // Drafts for S sequences at once (S ≤ kDraftRows): the k-step MTP chain runs with S rows (one per sequence); drafts / conf [S · k],
  //   n_out[s] = drafts made for sequence s (0 when it has no hidden state). Same results as S calls of mtp_draft.
  void mtp_draft_batch(QwenSeq* const* seqs, const int32_t* toks, int S, int k, int32_t* drafts, float* conf, int* n_out);
  void mtp_draft_batch_sampled(QwenSeq* const* seqs, const int32_t* toks, const Df2SampleSpec* specs, int S, int k,
                               int32_t* drafts, float* conf, int32_t* q_ids_out, float* q_probs_out, int* n_out);
  void verify(QwenSeq& s, const int32_t* ids, int M, float* logits_host) { QwenSeq* sp[1] = {&s}; verify_batch(sp, &M, 1, ids, logits_host); }
  void rollback(QwenSeq& s, int n_keep) {
    HIVE_CHECK(vparts_.size() == 1 && vparts_[0].s == &s, "qwen rollback without a matching verify");
    rollback_batch(&n_keep, 1);
  }
  void verify_batch(QwenSeq* const* seqs, const int* M, int S, const int32_t* ids, float* logits_host);
  void rollback_batch(const int* n_keep, int S);
  void enable_batch_verify(int parts);
  int verify_parts_cap() const { return snap_parts_; }
  int prefill_tiles() const { return tiles_; }
  QwenForwardStats& stats() { return st_; }
  cudaStream_t stream() const { return stream_; }
  bool device_route_ready() const;    // every routed expert resident and device routing on
  void clear_graphs();                // drop the captured decode / verify graphs (buffers moved: sleep / wake)
  // Hybrid placement (QwenModel::gpu_layers() < n_layers): layers from gpu_layers() on run in this CPU engine; the hidden streams cross
  //   PCIe once per forward in each direction (bf16 values, exact). nullptr = everything on the GPU.
  cpu::QwenCpuEngine* tail() { return tail_.get(); }
  int gpu_layers() const { return m_.gpu_layers(); }
  // Validation hook: after every layer with the hidden stream h [rows, hc·hidden] (device, bf16, stream synchronized).
  std::function<void(int layer, const bf16* h_dev, int rows)> layer_hook;
  // Validation hook: before every layer l ≥ 1 of a forward (prefill or decode), may overwrite h [rows, hc·hidden] (device, bf16, stream synchronized) — per-layer
  //   injection of a reference's layer inputs.
  std::function<void(int layer, bf16* h_dev, int rows)> layer_inject;
  // Layer yield (see GlmEngine): called between layers of a prefill; the callback may run other forwards inside yield_enter / yield_exit.
  std::function<void(int layer)> layer_boundary;
  // false = the hook only reports read progress (layer_yield.h Progress) and never runs another forward — the combine + next-norm fusion
  //   (combine_mlp may_fuse) stays on, so a progress-only hook costs nothing on the GPU side
  bool layer_boundary_yields = true;
  // With a yielding hook: true when the coming boundary may yield (the yield's period has passed and hived has work) — only then is the
  //   combine + next-norm fusion turned off for the prefill layer (the inner forwards reuse hn_ / dl_). Unset = always may yield. A boundary
  //   reached with the fusion pending (pre_normed()) does not yield; the next one does (layer_yield_point is skipped there).
  std::function<bool()> yield_due;
  bool pre_normed() const { return pre_normed_; }
  // Where the running sub-forward sits in the prefill call: prefill() runs a long chunk as several forwards (max_chunk rows, or
  //   layer-major spans), each over all layers — a layer index alone restarted at 0 for every one of them, so read progress jumped to
  //   ~98 % of a 65,536-row chunk within 2.5 s and then stood still for 6.5 s (measured 2026-10-15). Fraction of the call =
  //   boundary_base + boundary_span × (layers done / layers).
  double boundary_base = 0, boundary_span = 1;
  double pf_yield_body_ms = 0;
  // What a prefill forward parked at a layer boundary needs back after the forwards run inside the yield. Besides the hidden-stream buffer
  //   and the embedding override, that is every engine member forward() / verify_batch() / the graph paths decide per forward:
  //   2026-11-11 — only hcur / emb / emb_base were saved, so a decode or verify forward run inside the yield left pf_dev_ = false (its own
  //   `prefill && …`), and the remaining layers of the parked prefill fell from fn_moe_prefill to the host route (ex_.prefill_layer: a
  //   routing D2H + stream sync per layer, other fp32 rounding than the layers before the yield); map_now_ left true made the prefill's
  //   closing route_bookkeeping() count the inner step's routing a second time.
  //   pf_dev is restored as saved and then re-checked against the cache by forward() (yields_ — the residency may have changed inside the
  //   yield: KV growth of an inner sequence lends expert slots).
  struct YieldSave {
    bf16* hcur = nullptr; std::vector<EmbedOverride> emb; int64_t emb_base = 0; bool on = false;
    bool pf_dev = false, dr_now = false, hyb_now = false, map_now = false, pre_normed = false, verify = false, vdyn = false, mask_armed = false;
    int nonres_now = 0, hyb_rows = 0, gphase = 0, graph_ctx = 0, mtp_slot = 0, route_rows = 0;
    QwenDFlash2::Capture* df2_cap = nullptr; int df2_off = 0;
  };
  bool yield_enter(YieldSave& s);
  void yield_exit(YieldSave& s);   // (no throw: it also runs while an exception from the yield body unwinds)
  int yield_rows_cap() const { return hcur_ ? max_chunk_ : hy_rows_; }
  void alloc_yield_rows(int rows);

 private:
  // rows = consecutive tokens of one sequence (prefill / verify part) or one token per sequence (decode)
  struct RowInfo { QwenSeq* s; int64_t pos; };
  void forward(const std::vector<RowInfo>& rows, const int32_t* ids, bool prefill, float* logits_host, bool all_logits, bool compute_head = true);
  void prefill_layer_major(QwenSeq& s, const int32_t* ids, int T, float* logits_last);
  // the layer up to the MoE input: PLE (its layer), attention-side mix → linear / full attention → combine, MLP-side mix → x_ (dl_ keeps
  //   the MLP side's inject logits for the combine after the MoE)
  void layer_front(int l, const std::vector<RowInfo>& rows, const int32_t* ids, bool prefill, bf16* h);
  void embed(const std::vector<RowInfo>& rows, const int32_t* ids, int64_t emb_base, bf16* h);
  void set_rope(const std::vector<RowInfo>& rows, int64_t emb_base, bool prefill);
  void hc_mix(const HcW& w, const bf16* h, int rows, bf16* x, bool normed = false);
  void combine_mlp(int l, bf16* h, int rows, bool may_fuse);
  static bool hc_fuse();
  bool pre_normed_ = false;   // leaves hn_ / dl_ (inject logits) for the combine
  void hc_combine_(const HcW& w, bf16* h, const bf16* y, int rows, const bf16* dl);
  void ple_block(const std::vector<RowInfo>& rows, const int32_t* ids, bf16* h, bool prefill);
  void lin_layer(int l, const std::vector<RowInfo>& rows, bool prefill, const bf16* x, bf16* out);
  void attn_layer(int l, const std::vector<RowInfo>& rows, const bf16* x, bf16* out, bool mtp_layer = false);
  void moe_layer(int l, int rows, bool prefill, const bf16* x, bf16* out);
  void moe_shared(const MoeW& w, const bf16* x, int rows, bf16* shared_out);
  void lin(const QMat& W, const bf16* A, int lda, int rows, bf16* C, int ldc);
  void head_logits(const bf16* x, int rows, float* logits_dev);
  void head_logits_draft(const bf16* x, int rows, float* logits_dev);
  int dflash2_head_vocab() const;
  const int32_t* dflash2_vocab_map() const;
  void head(const bf16* h, int rows, float* logits_host);
  void router_logits(const QMat& W, const bf16* x, int rows, float* lg, int ld);         // final mixer → lm_head over the rows' hidden streams
  void dflash2_after_forward(const bf16* cap_buf, int cap_first, int cap_rows, const std::vector<RowInfo>& rows, bool prefill);
  int dflash2_draft(QwenSeq& s, int32_t tok, int k, int32_t* drafts, float* conf, int k0 = 0);
  void dmtp_run_t1_single(QwenSeq& s, int32_t tok, int32_t* t1_out, float* conf_out);
  void dmtp_run_t1_batch(QwenSeq* const* seqs, const int32_t* toks, int n, int32_t* t1_out, float* conf_out);
  // MTP (qwen_mtp.cpp)
  // ov_row: index (in the current prefill call's ids) of next_ids[0], so pad tokens of an image span take the vision rows as their
  //   embedding like the main model did (−1 = no image rows in this call)
  void mtp_kv(QwenSeq& s, int64_t pos0, int n, const bf16* h_rows, const int32_t* next_ids, int64_t ov_row = -1, const bf16* prompt_emb = nullptr);
  // mtp_kv for several sequences in one pass (the rollback of a batched verify): same rows, same per-row arithmetic, one stream sync
  struct MtpKvPart { QwenSeq* s; int64_t pos0; int n; const bf16* h_rows; const int32_t* next_ids; };
  bool mtp_kv_multi(const MtpKvPart* parts, int P);
  DevBuf mtp_hin_, mtpkv_qrows_dev_;   // mtp_kv_multi: gathered hidden rows & dedicated row table for async graphed updates
  bf16* mtpkv_emb_pin_ = nullptr;
  QsaRow* mtpkv_qrows_pin_ = nullptr;
  cudaEvent_t mtpkv_done_ = nullptr;
  bool mtpkv_inflight_ = false;
  void mtp_input(const bf16* emb, const bf16* h_rows, int n, bf16* hc_out);
  void mtp_step(QwenSeq& s, int step, int32_t tok, const bf16* h_in, int64_t pos, bf16* h_out, bool sampled = false, bool biased = false);
  void mtp_after_forward(const std::vector<RowInfo>& rows, const int32_t* ids, bool prefill, const bf16* prompt_emb = nullptr);
  void mtp_moe(const MoeW& w, const bf16* x, int rows, bf16* out);
  void alloc_snapshots(int parts);
  size_t kv_bytes(const QwenSeq& s, int64_t tokens) const;
  void kv_trim(QwenSeq& s, int64_t tokens);
  void apply_embed_override(bf16* x_dev, int64_t base, int rows);
  QwenModel& m_;
  GlmExperts* ex_ = nullptr;
  QwenFp8Experts* fp8_ = nullptr;
  const QwenConfig& c_;
  cudaStream_t stream_ = nullptr;
  Blas blas_;
  int max_chunk_;
  int n_lin_ = 0, n_attn_ = 0;
  std::vector<int> lin_index_, attn_index_;
  int64_t kv_base_ = 0, kv_step_ = 4096;
  size_t kv_headroom_ = 0;
  size_t budget_ = 0, free0_ = 0;     // HIVE_QWEN_VRAM_MB or runtime budget (0 = none) · free VRAM before the model was loaded
  size_t base_vram_bytes_ = 0;        // fixed model + MTP + engine workspace VRAM measured at startup
  std::function<size_t()> own_kv_fn_; // callback returning live KV + vision VRAM owned by this daemon
  // hidden stream rows: the work buffer h_, a block of the layer-major buffer, or hy_ (inner forwards of a layer yield)
  bf16* hcur_ = nullptr;
  bf16* hb() const { return hcur_ ? hcur_ : h_.as<bf16>(); }
  DevBuf hy_; int hy_rows_ = 0;
  int tiles_ = 1;
  uint64_t yields_ = 0;               // yield_exit calls: forward() re-checks pf_dev_ against the cache after a boundary that yielded
  std::vector<EmbedOverride> emb_over_;
  int64_t emb_base_ = 0;
  // work buffers (rows ≤ max_chunk; large prefill buffers use GrowBuf under HIVE_QWEN_SCRATCH_VMM so decode keeps only kDecRows mapped at fixed VA)
  GrowBuf h_, hn_, hu_, proj_, q_, idx_, attn_out_, gdn_out_, mlp_out_f32_;
  DevBuf x_, y_, dl_, hs_, iq_, shared_out_, sh_gu_, sh_y_, router_, rids_, rw_;
  DevBuf ws_, logits_dev_, xfin_, gemv_ws_;
  bool scratch_vmm_ = false;
  int prefill_depth_ = 0;
  size_t scratch_base_bytes_ = 0, scratch_max_bytes_ = 0, pf_ws_bytes_ = 0;
  size_t scratch_mapped_bytes() const;
  void scratch_ensure(int rows, bool need_pf_ws);
  void scratch_trim();
  std::vector<int32_t> mask_host_;
  DevBuf mask_ids_;
  float* mask_flags_ = nullptr;       // mapped pinned [64]: per-row shift
  float* mask_flags_d_ = nullptr;
  std::vector<int32_t> cond_host_[hive::tmask::kCtxLists];   // context lists: 0 "kor", 1 "glue", 2 "eng", 3 "other" (split from kor via ctx)
  std::vector<uint8_t> ctx_host_;
  DevBuf cond_ids_[hive::tmask::kCtxLists];
  float* cond_flags_[hive::tmask::kCtxLists] = {};
  float* cond_flags_d_[hive::tmask::kCtxLists] = {};
  float eng_cap_ = 5.f;
  float para_cap_ = 3.5f;
  bool mask_armed_ = false;
  size_t ws_bytes_ = 0;
  // PLE
  uint8_t* ple_rows_pin_ = nullptr;   // pinned [max_chunk, 2560] FP8 rows of the lookup (read by ple_dequant through UVA)
  std::vector<int64_t> ple_ids_;
  std::unique_ptr<PleTable> ple_;
  PleHash ple_hash_;
  float ple_scale_ = 1.f;
  bool ple_nv_ = false;
  std::future<void> ple_prefetch_fut_;
  bool ple_prefetch_ready_ = false;
  uint64_t ple_prefetch_yields_ = 0;               // NVFP4 table (FP4-Local): rows = 80 data + 10 scale bytes per 160-byte slot
  // attention row tables: a ring in pinned memory (a call's table stays untouched until the stream passed it — qrows_alloc)
  QsaRow* qrows_pin_ = nullptr;
  int qrows_cap_ = 0;
  size_t qrows_off_ = 0;
  QsaRow* qrows_alloc(int n);
  DevBuf rope_inv_freq_, rope_axis_;
  int32_t* rope_pin_ = nullptr;       // pinned [max_chunk, 3] rope coordinates of the rows
  int32_t** rope_dst_pin_ = nullptr;  // pinned [max_chunk]: where each row's coordinates go (its sequence's rope buffer)
  float** gdn_ptr_pin_ = nullptr;     // pinned [n_lin · 16]: 8 conv then 8 state pointers per linear layer (decode / verify rows)
  float** ple_ptr_pin_ = nullptr;     // pinned [8]: PLE conv state per decode row
  bf16* emb_pin_ = nullptr;           // pinned [max_chunk, hidden] embedding rows
  std::vector<int32_t> h_ids_; std::vector<float> h_w_;
  int32_t* rids_h_ = nullptr; float* rw_h_ = nullptr;   // mapped host router outputs (≤ 64 rows)
  // device routing (every expert resident): record pointer per (MoE layer, expert), rebuilt when the residency changed
  DevBuf rec_tab_, pairs_, moe_ws_;
  size_t moe_ws_bytes_ = 0;
  bool device_route_ = true, dr_now_ = false, fn_moe_ = true, fuse_ = true;
  bool fn_pf_ = false, pf_dev_ = false;   // FN grouped prefill MoE (HIVE_QWEN_FN_PREFILL) · this forward is a prefill with every expert resident
  int pf_rows_ = 0;                       // its sub-chunk (HIVE_QWEN_MOE_PF_ROWS)
  GrowBuf pf_ws_;
  int qsa_split_ = 0;
  DevBuf qsa_split_ws_;
  DevBuf qrows_dev_;
  DevBuf ptr_dev_;                        // device mirror of gdn_ptr_pin_ | ple_ptr_pin_ | snap_ptr_pin_ (upload_ptr_tables)
  size_t ptr_gdn_n_ = 0, ptr_snap_n_ = 0;
  void upload_ptr_tables();
  float** dev_ptr(float** pin) const;
  bool no_regrow_ = false;
  bool snap_replay_ = false, snap_replay_p0_ = false;   // HIVE_QWEN_SNAP_REPLAY[_P0]: verify parts keep one state snapshot and replay on rollback
  bool replay_part(int p) const { return snap_replay_ && (snap_replay_p0_ || p >= 1); }
  std::vector<DevBuf> snap_conv0_;         // per (part, linear layer): conv window before the verify (replay parts)
  DevBuf proj_save_, rb_dev_;              // projections of the verify rows per linear layer · replay pointer table
  float** rb_pin_ = nullptr;
  int rb_parts_ = 0;   // parts rb_pin_ / rb_dev_ hold a section for
  DevBuf dq_;                             // bf16 expansion of an 8-bit-only matrix for a prefill GEMM (HIVE_QWEN_DENSE8)
  // HIVE_QWEN_DENSE_MX (off by default): prefill GEMMs of the checkpoint's MXFP8 matrices on the block-scaled FP8 path (hive/qwen/fn_mx.h) —
  //   the weight bytes as stored, their ue8m0 scales laid out into mxws_, the activation rows quantized into mxa_ / mxas_ (K ≤ mx_kcap_).
  //   Lossless against the quality gate on FP4-Local (169, the N4 mix); no effect on a checkpoint without MXFP8 matrices.
  std::unique_ptr<FnMx> mx_;
  int mx_rows_ = kDecRows + 1;   // HIVE_QWEN_DENSE_MX_ROWS: the smallest row count a lin() call takes the MXFP8 GEMM for (default: prefill chunks only)
  DevBuf mxa_, mxas_, mxws_;   // activations e4m3 + ue8m0 scales · weight scales laid out in cuBLASLt tiles (the weight bytes are the checkpoint's)
  int mx_kcap_ = 0;
  std::vector<DevBuf> rs_;            // fused decode: per layer [router 513 | shared gate 640 | shared up 640] rows (bf16)
  DevBuf mtp_rs_;                     // the same for the MTP layer
  glm::Fp8BMat* mtp_tab_ = nullptr;   // device table of the MTP layer's FP8 experts (fn_moe_fp8_routed)
  DevBuf mtp_nv_tab_;                 // or: the MTP layer's NVFP4 record addresses (fn_moe_decode_routed, FP4-Local checkpoint)
  bool mtp_dev_ = false;              // the MTP MoE runs on the device (either table)
  int mtp_slot_ = 0;                  // draft step: the attention row-table slot in graph phases
  std::vector<const uint8_t*> rec_host_, rec_up_;   // the table built for this step · the one on the device
  // allow_host: experts that are not resident get the address of their record in pinned host memory (mapped device routing) ·
  //   allow_null: they get nullptr (hybrid route: the CPU computes them)
  bool refresh_rec_table(bool allow_host = false, bool allow_null = false);
  bool mapped_route_ = false;           // HIVE_QWEN_MAPPED_ROUTE: decode / verify route on the device with a partial expert cache
  double mapped_min_ = 0.6;             // … while the cache holds at least this share of the experts (HIVE_QWEN_MAPPED_MIN)
  int mapped_nonres_ = -1, nonres_now_ = 0;
  bool map_now_ = false;                // this decode / verify forward reads some experts from host memory
  int32_t* route_h_ = nullptr;          // its routing, per MoE layer [kDecRows · K] (pinned, D2H nodes of the forward)
  int route_rows_ = 0;
  void route_note(int li, int rows);
  void route_bookkeeping();
  // Hybrid route (HIVE_QWEN_HYBRID_ROUTE, default on): decode / verify with a partial expert cache below the mapped threshold. The step
  //   stays on the device (CUDA graph): per MoE layer the routing (mapped) and the MoE input (D2H node) go to pinned host memory, a host
  //   node on a side stream runs the non-resident experts on the CPU pool (GlmExperts::cpu_rows) while the resident ones run on the GPU,
  //   and the reduce adds the CPU share (fn_moe_decode_routed's add / join). Replaces the host route's 48+ stream syncs and eager launches.
  bool hybrid_route_ = false, hyb_now_ = false;
  cudaStream_t hyb_st_ = nullptr;
  std::vector<cudaEvent_t> hyb_ev_;      // [2 · layers]: fork (MoE input copied), join (CPU share written)
  struct HybArg { QwenEngine* e; int li; };
  std::vector<HybArg> hyb_arg_;
  bf16* hyb_x_ = nullptr;                // pinned [kDecRows, hidden]: the MoE input rows
  float* hyb_y_ = nullptr;               // pinned [kDecRows, hidden]: the CPU share (read by the reduce through UVA)
  std::vector<float> hyb_xf_;
  std::vector<int32_t> hyb_ids_;
  int hyb_rows_ = 0;                     // rows of the running forward (the host nodes read it)
  long hyb_cpu_pairs_ = 0;               // pairs the CPU computed since the last bookkeeping
  int hyb_max_rows_ = 0;                 // HIVE_QWEN_HYB_ROWS: steps with more rows take the host route (0 = no limit)
  int hyb_pcie_div_ = 0;                 // HIVE_QWEN_HYB_PCIE: every n-th non-resident expert of a layer is read over PCIe by the GPU (0 = CPU only)
  DevBuf host_tab_;                      // pinned host record per key (device array; the PCIe share)
  bool hyb_diag_nocpu_ = false;          // HIVE_QWEN_HYB_DIAG=nocpu (measurement only, wrong outputs): the host nodes skip the CPU experts
  std::vector<int> hyb_mrank_;
  static void CUDART_CB hyb_host(void* arg);
  void hyb_cpu(int li);
  void hyb_fork(int li, int rows, const bf16* x);
 public:
  bool mapped_route() const { return mapped_route_; }
  bool kv_fp8() const { return kv_fp8_; }
 private:
  bool kv_fp8_ = false;                 // HIVE_QWEN_KV_FP8 (default off): E4M3 + FP32/64-element QSA K/V cache
  void moe_device(int li, int rows, const bf16* x, float* out);
  // verify
  bool verify_ = false;
  struct VPart { QwenSeq* s; int64_t pos0; int M, r0; };
  std::vector<VPart> vparts_;
  // HIVE_QWEN_VERIFY_DYN (default on): the parts' (first row, rows) go to device memory (vpt_pin_ → vpt_dev_ with the pointer tables) and the
  //   GDN / PLE verify kernels read them there, so one captured graph per (rows, parts) serves every split of the rows over the sequences —
  //   with the split baked in, batched verify steps at 8 sequences almost never met a captured graph (the gate varies each sequence's drafts)
  int* vpt_pin_ = nullptr;
  DevBuf vpt_dev_;
  bool vdyn_ = false;
  std::vector<int32_t> verify_ids_;
  int mtp_k_ = 0, snap_parts_ = 1, snap_live_ = 0, snap_idle_ = 0;
  static constexpr int kSnapIdle = 256;   // single-part verify steps before parts 1.. are freed
  void ensure_parts(int n);
  void release_parts(int keep);
  std::vector<DevBuf> snap_state_, snap_conv_, snap_ple_;   // [(part · kmax + row) · n_lin + li] · ple [part · kmax + row]
  float** snap_ptr_pin_ = nullptr;    // [part][n_lin][conv 8 | state 8], then [part][ple 8]
  GrowBuf fh_;                          // [rows, hc·hidden] final hidden streams of the last forward (MTP inputs)
  // MTP work
  GrowBuf mtp_hn_, mtp_h_;
  DevBuf mtp_emb_, mtp_en_, mtp_fc_, mtp_hout_, mtp_ids_d_, mtp_conf_d_, one_f_, draft_rows_, draft_idx_;
  const QwenSeq* chain_seq_ = nullptr;     // mtp_draft: the sequence, entry and steps done of the last single-sequence chain (continuation)
  int64_t chain_pos_ = -1;
  int chain_n_ = 0;
  bool chain_sd_ = false;
  DevBuf mtpb_h_, mtpb_ids_d_, mtpb_conf_d_;   // batched drafts: hidden rows [3][S][HC] (input, ping, pong), ids / conf [step][S]
  void mtp_step_rows(QwenSeq* const* seqs, int S, int step, const int32_t* toks, const int64_t* pos, const bf16* h_in, bf16* h_out, bool sampled = false);
  DevBuf draft_q_, draft_s_, draft_lg_, draft_part_;   // 8-bit draft head (HIVE_QWEN_DRAFT_FP8), its bf16 logits, fn_draft_pick partials
  DevBuf mtp_sd_params_d_, mtp_sd_tval_, mtp_sd_tidx_, mtp_sd_cand_, mtp_results_;
  Df2StepParams* mtp_sd_params_pin_ = nullptr;
  // Keep each step contiguous so a whole chain (or extension) takes one DMA.
  template<int Rows> struct DraftResult {
    int32_t ids[Rows];
    float confidence[Rows];
    int32_t tokens[Rows * 16];
    float probabilities[Rows * 16];
  };
  struct GreedyResults {
    int32_t ids[8 * kDraftRows];
    float stats[16 * kDraftRows];
  };
  GreedyResults* greedy_results_ = nullptr;
  std::vector<int32_t> draft_row_for_token_;
  DraftPresence* draft_presence_pin_ = nullptr;
  DevBuf draft_presence_d_;
  DraftResult<1>* single_results_ = nullptr;
  DraftResult<kDraftRows>* batch_results_ = nullptr;
  bf16* mtp_emb_pin_ = nullptr;
  int draft_n_ = 0, draft_fmt_ = 0, draft_gs_ = 128;
  // DFlash2 drafter (opt-in via HIVE_QWEN_DFLASH2_DIR)
  std::unique_ptr<QwenDFlash2> dflash2_;
  bf16* df2_emb_pin_ = nullptr;            // pinned [64, hidden] pre-filled with mask_token_id for DFlash2/DMTP
  DevBuf df2_cap_dec_;                          // fixed [kDecRows, 5*H] capture buffer for CUDA-graph decode/verify
  QwenDFlash2::Capture* df2_cap_ = nullptr;     // active prefill capture (saved/restored across layer yields)
  int df2_off_ = 0;
  const QwenSeq* df2_cseq_ = nullptr;           // 1-pass cache for staged draft calls (HIVE_MTP_DRAFT_STAGE)
  int64_t df2_cpos_ = -1;
  int32_t df2_ctok_ = -1;
  int df2_cn_ = 0;
  int32_t df2_cids_[8]{};
  float df2_cconf_[8]{};
  QwenForwardStats st_;
  // hybrid placement
  std::unique_ptr<cpu::QwenCpuEngine> tail_;
  bf16* tail_pin_ = nullptr;          // pinned bf16 [max_chunk, hc·hidden]: the streams on their way to / from the CPU tail
  std::vector<float> tail_h_;
  void run_tail(const std::vector<RowInfo>& rows, const int32_t* ids, bool prefill, const int32_t* coords, bf16* h);
  // CUDA graphs of decode / verify forwards
  int gphase_ = 0;                    // 0 = eager, 1 = host part only (before a replay), 2 = device part only (capture)
  int graph_ctx_ = 0;
  std::map<std::string, cudaGraphExec_t> graphs_;
  std::map<std::string, int> graph_seen_;
  // HIVE_QWEN_GRAPH_CAP (default: 32 while the expert cache cannot hold every expert, else no cap): at most this many captured graphs,
  //   least recently launched dropped first. Graph executables take device memory, and on a VRAM budget every MiB of it is taken from the
  //   expert cache (KV growth and make_room lend slots while vram_avail is short). Measured (32 GB, hybrid route, short pass c4/c8 2026-10-13):
  //   the cache fell 2797 → 1354 → 331 slots over the c4 / c8 / 64K steps against 2797 → 1181 on the host route (no graphs) — the batched
  //   verify keys (rows, part layout, context bucket) and per-sequence draft keys accumulate without bound. Cap 128 → 32 at 48 GB:
  //   c1 / c4 / c8 129.8 / 181.9 / 230.0 → 131.4 / 186.5 / 248.4 tok/s; 64K TTFT at 32 GB 20.2 s (no cap) → 15.0 (host route 14.8).
  long gstat_n_ = 0, gstat_replay_ = 0, gstat_capture_ = 0, gstat_first_ = 0;   // HIVE_QWEN_GRAPH_TRACE
  std::map<std::string, uint64_t> graph_tick_;
  uint64_t graph_clock_ = 0;
  size_t graph_cap_ = 0;
  bool graph_cap_set_ = false;
  std::map<std::string, cudaGraphExec_t>::iterator graph_put(const std::string& key, cudaGraphExec_t ex);
  void graph_used(const std::string& key) { if (graph_cap_) graph_tick_[key] = ++graph_clock_; }
 public:
  size_t n_graphs() const { return graphs_.size(); }
 private:
  bool graph_forward(const std::vector<RowInfo>& rows, const int32_t* ids, float* logits_host, bool all_logits);
  void graph_body(const std::vector<RowInfo>& rows, const int32_t* ids, float* logits_host, bool all_logits);
};

}  // namespace hive::qwen
