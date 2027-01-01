// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash inference engine: sequence state (12 growable sparse MLA+indexer caches, 30 rollback-safe 528-slot SWA rings,
//   3D M-RoPE position history, Engram token history, DFly2 target top-k snapshot + last hidden state),
//   prefill (chunked with images, 3D M-RoPE, Engram, and layer-boundary yields), batched decode, DFly2 draft, verify & rollback.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/grow_buf.h"
#include "hive/hy4/hy4_dfly.h"
#include "hive/hy4/hy4_experts.h"
#include "hive/hy4/hy4_model.h"
#include "hive/hy4/hy4_kv_fmt.h"
#include "hive/hy4/hy4_vision.h"
#include "hive/tree_spec.h"
#include "hive/vision_cache.h"

namespace hive::hy4 {

struct Hy4ImageSpan {
  int start = 0;         // offset within the current prefill chunk
  int n_vit_h = 0;       // patch rows (H / 16)
  int n_vit_w = 0;       // patch cols (W / 16)
  const bf16* patches_dev = nullptr;  // [n_vit_h * n_vit_w, 768] BF16 on device
};

struct Hy4Seq {
  static constexpr int kSwaRing = 528;  // 512 sliding window + 16 rollback margin (zero-copy rollback!)

  static constexpr int kIdxTokRing = 32;  // 4-token pooling tail + at most 8 speculative rows
  static_assert(kIdxTokRing >= 4 + 8, "Indexer ring must survive speculative rollback");
  Hy4KvFmt kv_fmt = Hy4KvFmt::BF16;

  int64_t pos = 0;
  int64_t cap = 0;
  int64_t kv_mapped = 0;       // sparse KV slots backed by physical VRAM
  int64_t rope_delta = 0;      // 3D M-RoPE offset for text tokens after images (`next_rope_pos - pos`)
  std::vector<int32_t> tokens; // full token history for Engram lookback & session reuse
  std::vector<std::array<int32_t, 3>> pos_3d_h;  // host copy of 3D positions (for session images & group RoPE)
  // Session images whose rows this sequence still holds byte for byte, as (image stamp, position): recorded when an image is
  // saved from or fully loaded into the sequence, forgotten once the position moves back below them (the rows above the new
  // position are written again, possibly from other tokens or another picture with the same placeholder tokens).
  mutable std::vector<std::pair<uint64_t, int64_t>> image_stamps;
  void forget_images_above(int64_t p) {
    image_stamps.erase(std::remove_if(image_stamps.begin(), image_stamps.end(), [p](const auto& e) { return e.second > p; }),
                       image_stamps.end());
  }

  // Device 3D positions [cap, 3] int32 (growable)
  GrowBuf pos_3d_d;

  // 12 sparse layers: growable caches
  std::vector<GrowBuf> sp_kv_c;      // cap rows of hy4_kv_c_row_bytes(kv_fmt)
  std::vector<GrowBuf> sp_k_pe;      // BF16 [cap, 64]
  std::vector<DevBuf> sp_idx_tok;    // BF16 [kIdxTokRing, 128], fixed rollback-safe ring
  std::vector<GrowBuf> sp_idx_grp;   // ceil(cap/4) rows of hy4_idx_grp_row_bytes(kv_fmt)
  std::vector<int64_t> sp_grp_done;  // number of complete 4-token groups already pooled into sp_idx_grp

  // 30 SWA layers: fixed 528-slot ring buffers (~18.3 MiB total per sequence)
  std::vector<DevBuf> swa_kv_c;      // BF16 [528, 512]
  std::vector<DevBuf> swa_k_pe;      // BF16 [528, 64]

  // DFly2 state: last pre-lm_head hidden state [3072] BF16 + last topk indices for target sparse layers [25,29,33,37,41]
  DevBuf h_last;                     // BF16 [3072]
  bool h_last_valid = false;
  std::vector<DevBuf> dfly_last_topk;  // 5 x int32[2048]
  int dfly_last_topk_n[5]{};           // valid count (0 = dense history)
  int64_t dfly_topk_pos = -1;          // token slot at which dfly_last_topk was recorded
  int64_t mtp_written = 0;

  // Verify rollback snapshot (for rollback of sp_grp_done & tokens/pos_3d)
  int64_t pre_verify_pos = 0;
  int64_t pre_verify_rope_delta = 0;
};

class Hy4Engine {
 public:
  static constexpr int64_t kKvBase = 4096;
  static constexpr int64_t kKvStep = 4096;
  static constexpr int64_t kKvSlack = 1024;

  Hy4Engine(Hy4Model& model, Hy4Experts& experts, int max_chunk);
  ~Hy4Engine();

  void init_seq(Hy4Seq& seq, int64_t max_ctx);
  void reset_seq(Hy4Seq& seq);
  bool rewind(Hy4Seq& seq, int64_t target_pos);
  size_t seq_vram_bytes(const Hy4Seq& seq) const;
  void kv_reserve(Hy4Seq& seq, int64_t need_pos);
  bool kv_above_base(const Hy4Seq& seq) const { return seq.kv_mapped > kKvBase; }

  // Prefill M tokens in bounded chunks or layer-major panels, with optional images.
  // If want_logits is true, compute last-row logits into logits_d_.
  void prefill(Hy4Seq& seq, const int32_t* ids_h, int M, const std::vector<Hy4ImageSpan>* images,
               Hy4Vision* vision, bool want_logits, std::function<void(int, int)> on_layer = {});

  // Offline DFly2.1 distillation capture (requires M <= max_chunk_ and kv_fmt_ == BF16):
  // Runs full target prefill on `ids_h[0..M-1]` and downloads:
  //   `h_out`:  [M, H] BF16 (pre-lm_head hidden states after hc_head + final norm)
  //   `kv_out`: [5, M, kv_lora + qk_rope] BF16 (target sparse MLA KV at the 5 dfly target layers)
  void capture_prefill(Hy4Seq& seq, const int32_t* ids_h, int M, std::vector<bf16>& h_out, std::vector<bf16>& kv_out);

  // Batched decode: `B <= 32` sequences, 1 token each (`ids_h[0..B-1]`); writes logits [B, V] into `logits_d_`.
  void decode_batch(std::vector<Hy4Seq*>& seqs, const int32_t* ids_h);

  // Speculative verify for 1 sequence (`M <= 8` rows: anchor + draft tokens); writes logits [M, V] into `logits_d_`.
  void verify(Hy4Seq& seq, const int32_t* ids_h, int M);
  void rollback(Hy4Seq& seq, int n_keep);

  // Batched speculative verify (`S` sequences, total rows `R = sum(M_s) <= 128`); writes logits [R, V] into `logits_d_`.
  struct VerifySeqPart {
    Hy4Seq* seq = nullptr;
    const int32_t* ids = nullptr;
    int M = 0;
  };
  void verify_batch(const std::vector<VerifySeqPart>& parts);
  void rollback_batch(const std::vector<int>& n_keep);

  // DFly2 drafting (single & batched `S <= 8`) + main decode/verify CUDA graphs
  long graph_captures() const { return dec_graph_captures_ + (dfly_ ? dfly_->graph_captures() : 0); }
  long graph_eager_runs() const { return dec_graph_eager_ + (dfly_ ? dfly_->graph_eager_runs() : 0); }
  long graph_replays() const { return dec_graph_replays_ + (dfly_ ? dfly_->graph_replays() : 0); }
  bool mtp_on() const { return dfly_ && dfly_->enabled(); }
  int mtp_k() const { return dfly_ && dfly_->enabled() ? dfly_->max_drafts() : 0; }
  int prefill_tiles() const { return tiles_; }
  bool experts_all_resident() const { return experts_.all_resident(); }
  void dfly_draft(const Hy4Seq& seq, int32_t anchor_tok, int n_drafts,
                  std::vector<int32_t>& out_tokens, std::vector<float>& out_conf,
                  const Hy4DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* out_qd = nullptr);
  int dfly_draft_stage(const Hy4Seq& seq, int32_t anchor_tok, int k0, int k1, int total_steps,
                       std::vector<int32_t>& out_tokens, std::vector<float>& out_conf,
                       const Hy4DraftSampling* sd = nullptr, std::vector<hive::spec::Dist>* out_qd = nullptr);
  void dfly_draft_batch(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                        std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf);
  void dfly_draft_batch_sampled(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                                const std::vector<Hy4DraftSampling>& sd,
                                std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf,
                                std::vector<std::vector<hive::spec::Dist>>& out_qd);

  // Lossless tree speculative drafting, verification, and linear path commit (`RtHasTreeSpec`, `B <= 64`).
  bool dfly_draft_tree(const Hy4Seq& seq, int32_t anchor_tok, const std::vector<int32_t>* sfx,
                       int budget, int max_depth, float sample_temp, std::mt19937_64* sample_rng,
                       hive::tree::DraftTree& out_tree, const hive::tree::TreeBuildOpts* opts = nullptr);
  void verify_tree(Hy4Seq& seq, const hive::tree::DraftTree& tree);
  void commit_tree(Hy4Seq& seq, const hive::tree::DraftTree& tree, const std::vector<int16_t>& acc_nodes);

  // Layer yield support: allocate separate small scratch rows when pausing an outer prefill.
  void alloc_yield_rows(int cap);
  int yield_rows_cap() const { return yield_w_.cap; }
  void yield_enter();
  void yield_leave();

  Hy4KvFmt kv_fmt() const { return kv_fmt_; }
  cudaStream_t stream() const { return st_; }
  Blas& blas() { return *blas_; }
  const float* logits_dev() const { return logits_d_.as<float>(); }
  float* logits_dev_mut() { return logits_d_.as<float>(); }
  size_t logits_cap_rows() const { return logits_cap_rows_; }
  bool reclaim_vram(size_t need_bytes);
  void alloc_dev(DevBuf& buf, size_t bytes);

  std::function<bool()> kv_reclaim_;

 private:
  struct BufView {
    void* p = nullptr;
    size_t n = 0;
    template <class T>
    T* as() const {
      return static_cast<T*>(p);
    }
  };

  static constexpr int kBatchMetaStride = 128;
  struct alignas(256) BatchMeta {
    const void* kv_c[kBatchMetaStride]{};
    const bf16* k_pe[kBatchMetaStride]{};
    int32_t pos[kBatchMetaStride]{};
    uint8_t topk_used[kBatchMetaStride]{};
  };

  struct WorkBufs {
    int cap = 0;
    // Persistent across the whole step/layer
    DevBuf ids_d, pos3d_d, streams_d;
    bf16* streams_view = nullptr;  // non-owning panel slice; yield_w_ has its own view
    bf16* streams() const { return streams_view ? streams_view : streams_d.as<bf16>(); }
    DevBuf rope_swa_d, rope_sparse_d, rope_groups_d;
    int rope_group0[kBatchMetaStride]{};
    int rope_group_off[kBatchMetaStride]{};
    BatchMeta* batch_meta_h[2]{nullptr, nullptr};
    BatchMeta* batch_meta_cur_h = nullptr;
    DevBuf batch_meta_d;
    cudaEvent_t batch_meta_copied[2]{nullptr, nullptr};
    int batch_meta_slot = 0;
    DevBuf hc_flat_d, hc_mix_d, hc_post_d;
    DevBuf sub_in_d, ln_d, sub_out_d;
    DevBuf idx_qslots_d;
    // Shared scratch arena aliasing mutually-exclusive phases (Pre-L0 embed | Engram | Attention+Indexer | MLP+MoE)
    // Allows `work_cap = 8192` in ~2.1 GiB (vs ~1.85 GiB unaliased at 4096), cutting prefill PCIe chunks nearly in half!
    DevBuf phase_arena_d;
    BufView emb_d;
    // Attention scratch (views into phase_arena_d)
    BufView q_a_d, q_b_d, q_nope_d, q_pe_d, q_abs_d;
    BufView kv_a_d, kv_c_d, k_pe_d;
    BufView o_lat_d, attn_out_d, attn_gate_d;
    // Indexer scratch (views into phase_arena_d, aliased with q_b_d; idx_scores_d is bounded to 256 MiB per WorkBufs)
    BufView idx_q_d, idx_hw_d, idx_tok_k_d, idx_topk_d, idx_cnt_d;
    DevBuf idx_scores_d;
    size_t idx_scores_cap = 0;
    // MLP / MoE scratch (views into phase_arena_d)
    BufView mlp_g_d, mlp_u_d, mlp_mid_d;
    BufView router_in_f32_d, router_logits_d, topk_ids_d, topk_w_d;
    BufView moe_lat_in_d, moe_lat_out_f32_d, moe_lat_out_bf16_d;
    // Engram scratch (views into phase_arena_d)
    BufView eng_gathered_d, eng_normed_d, eng_keys_d, eng_val_d, eng_mask_d;
    struct EngramStage {
      bf16* gathered = nullptr;
      uint8_t* mask = nullptr;
      cudaEvent_t copied = nullptr;
    };
    EngramStage eng_stage[2];
    // Pre-uploaded all-layer Engram staging for small decode/verify batches (R <= 64, zero mid-loop H2D/sync)
    DevBuf eng_all_gathered_d, eng_all_mask_d;
    bf16* eng_all_gathered_h = nullptr;
    uint8_t* eng_all_mask_h = nullptr;
    cudaEvent_t eng_all_copied = nullptr;
    // GPU-direct UVA Engram inputs (single contiguous 3 * kBatchMetaStride int32 slab, double-buffered pinned host)
    DevBuf eng_t_slab_d;
    int32_t* eng_t_slab_h[2]{nullptr, nullptr};
    cudaEvent_t eng_t_copied[2]{nullptr, nullptr};
    int eng_t_slot = 0;
    int32_t* eng_t0_d() const { return eng_t_slab_d.as<int32_t>(); }
    int32_t* eng_t1_d() const { return eng_t_slab_d.as<int32_t>() + kBatchMetaStride; }
    int32_t* eng_t2_d() const { return eng_t_slab_d.as<int32_t>() + 2 * kBatchMetaStride; }
    bool eng_uva_active = false;
    std::future<void> eng_future;
    bool eng_prefetch_active = false;
    std::array<std::vector<int32_t>, 3> eng_history;
    // Pinned routing / batch metadata
    int32_t* topk_ids_h = nullptr;
    float* topk_w_h = nullptr;
    bf16* moe_lat_in_h = nullptr;
    int32_t* pos3d_h = nullptr;
    int32_t* ids_h = nullptr;
    int32_t* idx_qslots_h = nullptr;
    void alloc(int max_rows, const Hy4Config& c);
    void free_host();
    ~WorkBufs() { free_host(); }
  };

  void prepare_rope(WorkBufs& W, int rows, Hy4Seq* const* seqs, int n_seqs,
                    const int* pos0, const int* counts);
  void prepare_batch_meta(WorkBufs& W, Hy4Seq* const* rows, int n_rows, const int32_t* pos);
  void start_engram(WorkBufs& W, int rows, const std::vector<int32_t>& t0,
                    const std::vector<int32_t>& t1, const std::vector<int32_t>& t2);
  void gather_engram(WorkBufs& W, int ei, int rows, const int32_t* t0, const int32_t* t1, const int32_t* t2, int slot);
  void prefetch_engram(WorkBufs& W, int ei, int rows);
  void run_engram_layer(int ei, int M, const int32_t* hist_t0, const int32_t* hist_t1, const int32_t* hist_t2, WorkBufs& W);
  void prepare_engram_batch(WorkBufs& W, int rows, const int32_t* t0, const int32_t* t1, const int32_t* t2);
  bool launch_engram_uva_seg(int l_start, int l_end_incl, int R, WorkBufs& W);
  void run_engram_layer_preloaded(int ei, int R, WorkBufs& W, bool pre_normed = false);
  void run_batch_layer_pre_attn(int l, int R, WorkBufs& W);
  void run_batch_layer_sparse_mid(int l, int R, const int32_t* row_pos,
                                  Hy4Seq* const* uniq_seqs, int n_seqs, const int* seq_row0, const int* seq_ms,
                                  bool record_verify_topk, WorkBufs& W);
  void run_batch_layer_post_attn(int l, int R, WorkBufs& W, bool direct_gpu_moe, bool record_moe_stats);
  bool can_decode_graph(int R) const;
  void invalidate_dec_graphs();
  void check_dec_graph_ptrs();
  template <class Fn>
  void run_dec_graph_seg(int seg, int R, bool copy_verify_h, int n_moe_layers, Fn&& body);
  void run_forward_batch_graphed(const int32_t* row_pos,
                                 Hy4Seq* const* uniq_seqs, int n_seqs, const int* seq_row0, const int* seq_ms,
                                 int R, bool record_verify_topk, bool copy_verify_h, WorkBufs& W);
  struct PrefillBlock {
    bf16* latent_in;
    bf16* sub_out;
    float* hc_post;
    int32_t* ids_d;
    float* w_d;
    int32_t* ids_h;
    float* w_h;
  };
  void run_layer_single(Hy4Seq& seq, int l, int M, int pos0, bool record_dfly_topk, bool record_all_verify_topk,
                         WorkBufs& W, const PrefillBlock* panel = nullptr);
  size_t layer_major_bytes(int T) const;
  int layer_major_span() const;
  void prefill_layer_major(Hy4Seq& seq, const int32_t* ids_h, int T, int call_off,
                            const std::vector<Hy4ImageSpan>* images, const std::vector<DevBuf>& encoded_imgs,
                            bool want_logits, const std::function<void(int, int)>& on_layer);
  void run_layer_batch(const int32_t* row_pos,
                       Hy4Seq* const* uniq_seqs, int n_seqs, const int* seq_row0, const int* seq_ms,
                       int l, int R, bool record_verify_topk, WorkBufs& W);
  void compute_q_abs(const bf16* q_b, int M, int n_heads, const bf16* w_uk, bf16* q_nope, bf16* q_pe, bf16* q_abs);
  void compute_o_v(const bf16* o_lat, int M, int n_heads, const bf16* w_uv, bf16* attn_out);
  int ensure_idx_scores(WorkBufs& W, int M, int num_groups);
  void indexer_score_select(WorkBufs& W, const void* groups, const int32_t* slots,
                            int row0, int M, int num_groups);
  void ensure_logits_buf(int rows);
  void ensure_tree_bufs();
  void run_tree_layer_pre_attn(int l, int B, WorkBufs& W);
  void run_tree_layer_sparse_mid(Hy4Seq& seq, int l, int B, int pos0, int max_depth, WorkBufs& W);
  void run_verify_tree_graphed(Hy4Seq& seq, int B, int pos0, int max_depth, WorkBufs& W);
  void run_layer_tree(Hy4Seq& seq, int l, int B, int pos0, int max_depth, WorkBufs& W);

  Hy4KvFmt kv_fmt_ = Hy4KvFmt::BF16;
  Hy4Model& model_;
  Hy4Experts& experts_;
  std::unique_ptr<Hy4Dfly> dfly_;
  hive::VisionEmbedCache vis_cache_;
  cudaStream_t st_ = nullptr;
  cudaStream_t eng_uva_st_ = nullptr;      // auxiliary stream for CUDA-Graph fork-join async UVA Engram gather
  cudaEvent_t eng_uva_start_ = nullptr;
  static constexpr int kMaxEngramEvents = 8;
  cudaEvent_t eng_uva_done_[kMaxEngramEvents]{};
  cudaEvent_t router_ready_ev_ = nullptr;  // signals topk+latent_x D2H ready BEFORE Shared Expert finishes
  std::unique_ptr<Blas> blas_;

  int max_chunk_ = 8192;
  int tiles_ = 4;
  int panel_host_cap_ = 0;
  int32_t* panel_ids_h_ = nullptr;
  float* panel_w_h_ = nullptr;
  WorkBufs main_w_;
  WorkBufs yield_w_;
  bool in_yield_ = false;
  WorkBufs& wb() { return in_yield_ ? yield_w_ : main_w_; }

  // Shared dequant scratch (largest FP8 matrix: SWA linear_gate/o_proj = 16384 * 3072 * 2 = 96 MiB)
  DevBuf dequant_tmp_;
  // Logits buffer [rows, vocab] FP32
  DevBuf logits_d_;
  size_t logits_cap_rows_ = 0;

  // Layer index -> DFly target slot (0..4) or -1
  std::vector<int> layer_to_dfly_slot_;
  // Saved verify hidden rows [16, H] BF16 and per-row DFly top-k snapshots [16, 2048] int32 until rollback(_batch)
  DevBuf verify_h_d_;
  std::vector<DevBuf> verify_topk_d_;
  uint8_t verify_topk_used_[5][kBatchMetaStride]{};
  std::vector<Hy4Seq*> last_vb_seqs_;
  std::vector<int> last_vb_row0_;
  std::vector<int> last_vb_ms_;
  bool tree_bufs_ready_ = false;
  std::vector<DevBuf> tree_swa_kvc_d_, tree_swa_kpe_d_;
  std::vector<DevBuf> tree_sp_kvc_d_, tree_sp_kpe_d_, tree_sp_idx_tok_d_;
  DevBuf tree_depth_d_, tree_anc_mask_d_, tree_acc_d_;

  // Main decode/verify multi-layer CUDA graph cache (active when 100% MXFP4 resident, R <= 8)
  struct DecGraphEntry {
    cudaGraphExec_t exec = nullptr;
    bool seen = false;
    bool disabled = false;
    int n_moe_layers = 0;
  };
  std::vector<int> sparse_layers_;
  int dec_graph_seg_stride_ = 1;
  std::vector<DecGraphEntry> dec_graphs_;
  std::vector<uint32_t> active_dec_graphs_;
  const void* graph_slots_ptr_ = nullptr;
  const void* graph_dequant_ptr_ = nullptr;
  const void* graph_logits_ptr_ = nullptr;
  Hy4KvFmt graph_kv_fmt_ = Hy4KvFmt::BF16;
  long dec_graph_captures_ = 0;
  long dec_graph_eager_ = 0;
  long dec_graph_replays_ = 0;
};

}  // namespace hive::hy4
