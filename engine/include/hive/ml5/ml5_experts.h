// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Mistral Large 5 routed experts store: 512 experts per MoE layer (top-10), native MXFP4 (E2M1 + UE8M0/32),
// non-gated ClampedReLU^2 (w1 [I, H], w2 [H, I]).
// Nano (28 MoE layers x 512 = 44.6 GiB) fits 100% resident in 96 GiB VRAM.
// Flash (36 MoE layers x 512 = 200.8 GiB) uses pinned host RAM + LRU VRAM cache + AVX2 CPU fallback.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "hive/common.h"
#include "hive/devbuf.h"
#include "hive/ml5/ml5_model.h"

namespace hive::ml5 {

struct Ml5ExpertLayout {
  int H = 768;          // latent dim (768 Nano, 1536 Flash)
  int I = 4096;         // expert intermediate dim (4096 Nano, 7168 Flash)
  size_t w1_bytes = 0;  // I * (H / 2)
  size_t s1_bytes = 0;  // I * (H / 32)
  size_t w2_bytes = 0;  // H * (I / 2)
  size_t s2_bytes = 0;  // H * (I / 32)
  size_t off_w1 = 0, off_s1 = 0, off_w2 = 0, off_s2 = 0;
  size_t total = 0;

  static Ml5ExpertLayout make(int H_dim, int I_dim) {
    HIVE_CHECK(H_dim > 0 && I_dim > 0 && H_dim % 32 == 0 && I_dim % 32 == 0,
               "ML5 MXFP4 layout requires H and I divisible by 32");
    auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    Ml5ExpertLayout L;
    L.H = H_dim;
    L.I = I_dim;
    L.w1_bytes = (size_t)I_dim * (H_dim / 2);
    L.s1_bytes = (size_t)I_dim * (H_dim / 32);
    L.w2_bytes = (size_t)H_dim * (I_dim / 2);
    L.s2_bytes = (size_t)H_dim * (I_dim / 32);
    L.off_w1 = 0;
    L.off_s1 = up256(L.off_w1 + L.w1_bytes);
    L.off_w2 = up256(L.off_s1 + L.s1_bytes);
    L.off_s2 = up256(L.off_w2 + L.w2_bytes);
    L.total = up256(L.off_s2 + L.s2_bytes);
    return L;
  }
};

struct Ml5HalfLayout {
  int H = 0, I = 0;      // full expert dims
  int Hh = 0, Ih = 0;    // half rows per NUMA node (H/2, I/2)
  size_t w1_bytes = 0;   // Ih * (H / 2)
  size_t s1_bytes = 0;   // Ih * (H / 32)
  size_t w2_bytes = 0;   // Hh * (I / 2)
  size_t s2_bytes = 0;   // Hh * (I / 32)
  size_t off_w1 = 0, off_s1 = 0, off_w2 = 0, off_s2 = 0;
  size_t total = 0;

  static Ml5HalfLayout make(const Ml5ExpertLayout& L) {
    auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    Ml5HalfLayout HL;
    HL.H = L.H;
    HL.I = L.I;
    HL.Hh = L.H / 2;
    HL.Ih = L.I / 2;
    HL.w1_bytes = (size_t)HL.Ih * (L.H / 2);
    HL.s1_bytes = (size_t)HL.Ih * (L.H / 32);
    HL.w2_bytes = (size_t)HL.Hh * (L.I / 2);
    HL.s2_bytes = (size_t)HL.Hh * (L.I / 32);
    HL.off_w1 = 0;
    HL.off_s1 = up256(HL.off_w1 + HL.w1_bytes);
    HL.off_w2 = up256(HL.off_s1 + HL.s1_bytes);
    HL.off_s2 = up256(HL.off_w2 + HL.w2_bytes);
    HL.total = up256(HL.off_s2 + HL.s2_bytes);
    return HL;
  }
};

struct Ml5CacheStats {
  uint64_t routed = 0, hit = 0, cpu = 0, streamed = 0, promoted = 0, evicted = 0;
  double ms_cpu = 0, ms_layer = 0;
};

// Pure CPU AVX2 v2 non-gated MXFP4 expert forward (2-row unrolled pshufb E2M1->FP32):
//   h = clamped_relu2(w1 @ x_f32, clamp_scale)
//   out_f32[j] += weight * (w2[j] @ h)
void ml5_expert_cpu_accum(const uint8_t* rec, const Ml5ExpertLayout& L,
                          const float* x_f32, float weight, float clamp_scale,
                          float* out_f32);

// Multi-row grouped AVX2 v2 MXFP4 expert forward (R <= 8): unpacks each expert's weights ONCE
// across all R rows sharing that expert (2-4x speedup for MTP verify & batched decode on Flash).
void ml5_expert_cpu_accum_multi(const uint8_t* rec, const Ml5ExpertLayout& L,
                                const float* const* x_ptrs, const float* weights, int R,
                                float clamp_scale, float* const* out_ptrs);

// Row-sharded 2-phase AVX2 v2 primitives (lets 24-32 CPU cores saturate DDR4 bandwidth when
// only 4-10 experts miss the GPU cache per MoE layer on Flash 422B).
void ml5_expert_cpu_phase1(const uint8_t* rec, const Ml5ExpertLayout& L,
                           const float* const* x_ptrs, int R, float clamp_scale,
                           int i0, int i1, float* mid_flat);
void ml5_expert_cpu_phase2(const uint8_t* rec, const Ml5ExpertLayout& L,
                           const float* mid_flat, const float* weights, int R,
                           int h0, int h1, float* const* out_ptrs);

// GPU decode kernel for non-gated MXFP4 routed experts (M <= 8, resident slots).
// Vectorized 256-elem coalesced warp-level MXFP4 GEMV (L1::no_allocate streaming).
// If n_groups_d != nullptr, grid.y is launched as max_groups and inactive blocks return immediately (GPU-direct).
void ml5_moe_mxfp4_decode_grouped(const uint8_t* const* grp_rec_ptrs_d,
                                  const int32_t* grp_off_d, const int32_t* grp_cnt_d,
                                  int max_groups, const int32_t* n_groups_d, int max_cnt_hint,
                                  const Ml5ExpertLayout& L,
                                  const int32_t* pair_row_d, const float* pair_w_d,
                                  const bf16* x_d, float clamp_scale,
                                  bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);

// Zero-sync GPU-direct grouping kernel for 100%-resident MoE layers (M <= 64, M*K <= 640, E <= 1024).
// Reads ids_d/w_d on device, fills grp_* / pair_* / n_groups_d without host synchronization,
// and optionally zeros zero_out_f32[0..zero_f32_elems) in the same kernel launch.
void ml5_mx_direct_group(const int32_t* ids_d, const float* w_d,
                         const uint8_t* layer_slots_base, const Ml5ExpertLayout& L,
                         int M, int K, int E,
                         const uint8_t** grp_rec_ptrs_d, int32_t* grp_off_d, int32_t* grp_cnt_d,
                         int32_t* pair_row_d, float* pair_w_d, int32_t* n_groups_d,
                         cudaStream_t st,
                         float* zero_out_f32 = nullptr, int zero_f32_elems = 0);

// Zero-sync GPU-direct prefill grouping kernel for 100%-resident MoE layers (M > 32, E <= 1024).
// Builds gather_rows_d, scatter_w_d, and GroupDesc arrays [max_descs] on device without host syncs.
// Unused descriptors in [actual_descs..max_descs) have n == 0 and are skipped by gemm_bs_mx_tiled_grouped.
void ml5_mx_prefill_group(const int32_t* ids_d, const float* w_d,
                          const uint8_t* layer_slots_base, const Ml5ExpertLayout& L,
                          int M, int K, int E, int max_descs,
                          int32_t* exp_cnt_d, int32_t* exp_off_d, int32_t* exp_cur_d,
                          int32_t* gather_rows_d, float* scatter_w_d,
                          void* gdesc_w1_d, void* gdesc_w2_d, cudaStream_t st,
                          int32_t* pair_pos_d = nullptr, int tile_m = 128);

class Ml5Experts {
 public:
  Ml5Experts(Ml5Model& model, size_t cache_bytes, int cpu_threads, int staging_slots = 16);
  ~Ml5Experts();

  void load_all(int threads);
  int alloc_cache(size_t bytes);
  size_t sleep_release();
  int wake_alloc(int slots, size_t reserve);
  bool asleep() const { return asleep_; }
  int slots_before_sleep() const { return slots_before_sleep_; }

  // Run one MoE layer (moe_li in [0..n_moe-1], or moe_li == n_moe for MTP MoE layer).
  // x_dev: [M, H] BF16 latent input (post down_proj).
  // ids_dev: [M, top_k] int32, w_dev: [M, top_k] FP32.
  // out_f32_dev: [M, H] FP32 (zeroed and accumulated in place).
  void run_layer(int moe_li, int M, const int32_t* ids_dev, const float* w_dev,
                 const bf16* x_dev, float* out_f32_dev, cudaStream_t st);

  // Split async interface for Flash Shortcut MoE overlap:
  //   1) begin_shortcut_layer(): called BEFORE GDP/DSA mixer starts -> copies ids/w/x D2H and wakes
  //      CPU workers for missed experts while GPU concurrently runs GDP/DSA mixer + shared_experts!
  //   2) finish_shortcut_layer(): runs GPU hit experts, joins CPU workers, adds FP32 partial result,
  //      and schedules async promotion on copy_stream_.
  struct ShortcutPending {
    bool active = false;
    int moe_li = 0;
    int M = 0;
    double t0 = 0.0;
    bool has_cpu = false;
  };
  ShortcutPending begin_shortcut_layer(int moe_li, int M, const int32_t* ids_dev, const float* w_dev,
                                       const bf16* x_dev, cudaStream_t st);
  void finish_shortcut_layer(ShortcutPending& pend, const bf16* x_dev, float* out_f32_dev, cudaStream_t st);

  int n_moe_layers() const { return n_moe_total_; }
  int n_experts() const { return E_; }
  int n_slots() const { return n_slots_; }
  int n_resident() const { return n_resident_; }
  int staging_slots() const { return staging_slots_; }
  bool all_resident() const { return all_resident_; }
  bool mx_direct_on() const { return mx_direct_ && all_resident_; }
  size_t host_bytes() const { return host_bytes_; }
  const Ml5ExpertLayout& layout() const { return lay_; }
  const Ml5CacheStats& stats() const { return stats_; }
  std::vector<int32_t> resident_keys_by_score() const;
  int warm_from_keys(const std::vector<int32_t>& keys);

 private:
  void prealloc_prefill_scratch(int max_M);
  void load_layer_from_ckpt(int moe_li, int sublayer_idx, bool is_mtp);
  void build_numa_halves(int threads);
  int key_of(int moe_li, int e) const { return moe_li * E_ + e; }
  const uint8_t* host_rec(int key) const { return host_arena_ + (size_t)key * lay_.total; }
  const uint8_t* half_rec(int node, int key) const { return half_arena_[node] + (size_t)key * half_lay_.total; }
  uint8_t* gpu_slot(int slot) const { return slots_dev_ + (size_t)slot * lay_.total; }
  float eff_score(int key) const { return key_score_[key]; }
  int promote_one(int key, cudaStream_t st);
  void start_workers();
  void stop_workers();

  Ml5Model& model_;
  Ml5ExpertLayout lay_;
  Ml5HalfLayout half_lay_;
  int n_main_moe_ = 0;
  int n_moe_total_ = 0;  // main MoE layers + optional MTP MoE layer
  int E_ = 512;
  int top_k_ = 10;
  float clamp_scale_ = 16.0f;
  size_t cache_bytes_req_ = 0;
  int cpu_threads_ = 16;
  int staging_slots_ = 16;

  uint8_t* host_arena_ = nullptr;
  bool host_pinned_ = false;
  bool host_numa_interleaved_ = false;
  bool host_registered_ = false;
  bool host_mmap_ = false;
  size_t host_bytes_ = 0;
  bool numa_split_ = false;
  uint8_t* half_arena_[2] = {nullptr, nullptr};
  size_t half_bytes_ = 0;
  bool loaded_ = false;

  uint8_t* slots_dev_ = nullptr;
  uint8_t* stage_dev_ = nullptr;
  int n_slots_ = 0;
  int n_resident_ = 0;
  bool all_resident_ = false;
  bool mx_direct_ = true;
  bool asleep_ = false;
  int slots_before_sleep_ = 0;

  // Exponentially-decayed recency-weighted LFU-LRU cache tables
  std::vector<int32_t> key_to_slot_;
  std::vector<float> key_score_;
  std::vector<int32_t> slot_to_key_;
  std::vector<uint64_t> slot_stamp_;
  std::vector<uint8_t> slot_in_flight_;
  bool has_in_flight_ = false;
  uint64_t clock_ = 0;
  uint64_t layer_ticks_ = 0;
  double decay_scale_ = 1.0;
  int next_free_slot_ = 0;
  int promote_per_layer_ = 2;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t comp_ev_ = nullptr;
  cudaEvent_t prom_ev_ = nullptr;
  std::vector<cudaEvent_t> stage_ready_ev_;
  std::vector<cudaEvent_t> stage_done_ev_;

  // Scratch buffers for GPU execution and host routing copies
  DevBuf x_act_q_, x_act_s_, mid_bf16_, pre_mid_bf16_, mid_q_, mid_s_, out_bf16_;
  DevBuf grp_ptrs_d_, grp_off_d_, grp_cnt_d_, pair_row_d_, pair_w_d_, n_groups_d_;
  DevBuf gather_rows_d_, gather_x_d_, scatter_w_d_, cpu_out_d_, gdesc_w1_d_, gdesc_w2_d_;
  DevBuf pre_exp_cnt_d_, pre_exp_off_d_, pre_exp_cur_d_, pair_pos_d_, x_q_ptrs_d_;
  int32_t* ids_pin_ = nullptr;
  float* w_pin_ = nullptr;
  bf16* x_pin_ = nullptr;
  float* cpu_out_pin_ = nullptr;
  int pin_rows_cap_ = 0;
  const uint8_t** grp_ptrs_pin_ = nullptr;
  int32_t* grp_off_pin_ = nullptr;
  int32_t* grp_cnt_pin_ = nullptr;
  int32_t* pair_row_pin_ = nullptr;
  float* pair_w_pin_ = nullptr;
  int grp_pin_cap_ = 0;
  int32_t* pre_rows_pin_ = nullptr;
  float* pre_w_pin_ = nullptr;
  void* pre_g1_pin_ = nullptr;
  void* pre_g2_pin_ = nullptr;
  size_t pre_pair_cap_ = 0;
  size_t pre_desc_cap_ = 0;

  // Persistent per-layer grouping scratch (avoids 512 heap allocs per MoE layer)
  struct Pair { int row; float w; };
  std::vector<std::vector<Pair>> by_exp_;
  std::vector<int> active_exps_;
  std::vector<int> gpu_exps_;
  std::vector<int> stream_exps_;
  std::vector<float> x_f32_buf_;
  std::vector<int> pending_cpu_keys_;

  Ml5CacheStats stats_{};

  // CPU thread pool for hybrid miss execution (grouped by unique expert for multi-row reuse)
  static constexpr int kMaxCpuRows = 16;
  struct CpuTask {
    int key = 0;
    int n_rows = 0;
    int rows[kMaxCpuRows] = {};
    float weights[kMaxCpuRows] = {};
  };
  std::vector<CpuTask> cpu_tasks_buf_;
  std::vector<std::thread> workers_;
  std::mutex wmu_;
  std::condition_variable wcv_, wdone_;
  bool wstop_ = false;
  uint64_t wgen_ = 0;
  const std::vector<CpuTask>* wtasks_ = nullptr;
  const float* wx_f32_ = nullptr;
  float* wout_pin_ = nullptr;
  int wM_ = 0;
  int wrow_stride_ = 1;
  std::vector<float> wmid_buf_;
  std::atomic<uint64_t> wgen_atomic_{0};
  std::atomic<int> wactive_atomic_{0};
  std::atomic<int> wphase1_done_{0};
  int wactive_ = 0;
};

}  // namespace hive::ml5
