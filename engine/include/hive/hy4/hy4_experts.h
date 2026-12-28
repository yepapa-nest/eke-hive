// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash LatentMoE routed experts: 41 MoE layers x 512 experts, latent dim H=1536, inter I=1536, FP8 E4M3 block-128 scales.
// Default: 6.75 MiB FP8 records. HIVE_HY4_EXPERTS_MXFP4=1 opts only routed
// experts into 3,760,128-byte E2M1/UE8M0 records and native SM120 execution.
// FP8: pinned host records, VRAM hits on GPU, and optional AVX2 misses.
// MXFP4: 73.51171875 GiB for all 20,992 records; native fused decode and
// bounded grouped prefill with ordered FP32 accumulation and staged misses.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/devbuf.h"
#include "hive/grow_buf.h"
#include "hive/hy4/hy4_model.h"
#include "hive/kernels.h"

namespace hive::hy4 {

struct Hy4ExpertLayout {
  bool mxfp4 = false;
  bool int4 = false;
  int H = 1536;
  int I = 1536;
  int sb_h = 12;          // ceil(H / 128)
  int sb_i = 12;          // ceil(I / 128)
  size_t w_gu_bytes = 0;  // I * H bytes for FP8; I * H / 2 for MXFP4 / INT4
  size_t w_dn_bytes = 0;  // H * I bytes for FP8; H * I / 2 for MXFP4 / INT4
  size_t s_gu_bytes = 0;  // FP32 block-128 (FP8), I*H/32 UE8M0 (MXFP4), or I*sb_h*2 BF16 (INT4)
  size_t s_dn_bytes = 0;  // FP32 block-128 (FP8), H*I/32 UE8M0 (MXFP4), or H*sb_i*2 BF16 (INT4)
  size_t off_gw = 0, off_uw = 0, off_dw = 0;
  size_t off_gs = 0, off_us = 0, off_ds = 0;
  size_t total = 0;

  static Hy4ExpertLayout make(int H_dim, int I_dim) {
    auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    Hy4ExpertLayout L;
    L.H = H_dim; L.I = I_dim;
    L.sb_h = (H_dim + 127) / 128;
    L.sb_i = (I_dim + 127) / 128;
    L.w_gu_bytes = (size_t)I_dim * H_dim;
    L.w_dn_bytes = (size_t)H_dim * I_dim;
    L.s_gu_bytes = (size_t)L.sb_i * L.sb_h * sizeof(float);
    L.s_dn_bytes = (size_t)L.sb_h * L.sb_i * sizeof(float);
    L.off_gw = 0;
    L.off_uw = up256(L.off_gw + L.w_gu_bytes);
    L.off_dw = up256(L.off_uw + L.w_gu_bytes);
    L.off_gs = up256(L.off_dw + L.w_dn_bytes);
    L.off_us = up256(L.off_gs + L.s_gu_bytes);
    L.off_ds = up256(L.off_us + L.s_gu_bytes);
    L.total = up256(L.off_ds + L.s_dn_bytes);
    return L;
  }

  static Hy4ExpertLayout make_int4(int H_dim, int I_dim) {
    HIVE_CHECK(H_dim > 0 && I_dim > 0 && H_dim % 128 == 0 && I_dim % 128 == 0,
               "Hy4 INT4 layout requires H and I divisible by 128");
    auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    auto L = make(H_dim, I_dim);
    L.int4 = true;
    L.w_gu_bytes = (size_t)I_dim * (H_dim / 2);
    L.w_dn_bytes = (size_t)H_dim * (I_dim / 2);
    L.s_gu_bytes = (size_t)I_dim * L.sb_h * sizeof(bf16);
    L.s_dn_bytes = (size_t)H_dim * L.sb_i * sizeof(bf16);
    L.off_gw = 0;
    L.off_uw = up256(L.off_gw + L.w_gu_bytes);
    L.off_dw = up256(L.off_uw + L.w_gu_bytes);
    L.off_gs = up256(L.off_dw + L.w_dn_bytes);
    L.off_us = up256(L.off_gs + L.s_gu_bytes);
    L.off_ds = up256(L.off_us + L.s_gu_bytes);
    L.total = up256(L.off_ds + L.s_dn_bytes);
    return L;
  }

  static Hy4ExpertLayout make_mxfp4(int H_dim, int I_dim) {
    HIVE_CHECK(H_dim > 0 && I_dim > 0 && H_dim % 32 == 0 && I_dim % 32 == 0,
               "Hy4 MXFP4 layout requires H and I divisible by 32");
    auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    auto L = make(H_dim, I_dim);
    L.mxfp4 = true;
    // sb_h/sb_i still describe the source checkpoint's block-128 scales.
    L.w_gu_bytes = (size_t)I_dim * (H_dim / 2);
    L.w_dn_bytes = (size_t)H_dim * (I_dim / 2);
    L.s_gu_bytes = (size_t)I_dim * (H_dim / 32);
    L.s_dn_bytes = (size_t)H_dim * (I_dim / 32);
    L.off_uw = up256(L.off_gw + L.w_gu_bytes);
    L.off_dw = up256(L.off_uw + L.w_gu_bytes);
    L.off_gs = up256(L.off_dw + L.w_dn_bytes);
    L.off_us = up256(L.off_gs + L.s_gu_bytes);
    L.off_ds = up256(L.off_us + L.s_gu_bytes);
    L.total = up256(L.off_ds + L.s_dn_bytes);
    return L;
  }
};

struct Hy4CacheStats {
  uint64_t routed = 0, hit = 0, cpu = 0, streamed = 0, promoted = 0, evicted = 0;
  double ms_cpu = 0, ms_layer = 0;
};

// GPU kernels for FP8 block-128 LatentMoE (engine/src/hy4/hy4_moe_fp8.cu)
// Decode: computes every resident (row, expert) pair in `pair_row[0..np-1]`, `pair_slot[0..np-1]`, `pair_w[0..np-1]`
// and accumulates weighted outputs into `out_f32 [M, H]`.
void hy4_moe_fp8_decode(const uint8_t* slots_base, const Hy4ExpertLayout& L, int M, int np,
                        const int32_t* pair_row_d, const int32_t* pair_slot_d, const float* pair_w_d,
                        const bf16* x_d, float swiglu_limit, bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);

// Grouped decode: `n_groups` unique experts (`grp_rec_ptrs[g]`), each serving `grp_cnt[g]` (<= 8) pairs
// at `pair_row_d[grp_off[g]..]` / `pair_w_d[grp_off[g]..]`. Streams each unique expert's 6.75 MiB weights ONCE!
void hy4_moe_fp8_decode_grouped(const uint8_t* const* grp_rec_ptrs_d, const int32_t* grp_off_d,
                                const int32_t* grp_cnt_d, int n_groups, int max_cnt, const Hy4ExpertLayout& L,
                                const int32_t* pair_row_d, const float* pair_w_d,
                                const bf16* x_d, float swiglu_limit, bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);

// Single-expert direct FP8 GEMV for R <= 8 rows during prefill (zero dequant, zero cuBLAS overhead!).
void hy4_moe_fp8_single_small(const uint8_t* rec_d, const Hy4ExpertLayout& L,
                              const int32_t* rows_d, const float* weights_d, int R,
                              const bf16* x_d, float swiglu_limit, bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);

// Fused prefill: on-chip FP8->BF16 weight conversion, gate+up+clamped SwiGLU,
// then down+weighted scatter. mid_d holds R*I BF16 values. Experts must be
// submitted sequentially to preserve their accumulation order into out_d.
void hy4_moe_fp8_prefill_fused(const uint8_t* rec_d, const Hy4ExpertLayout& L,
                               const int32_t* rows_d, const float* weights_d, int R,
                               const bf16* x_d, float limit, bf16* mid_d, float* out_d, cudaStream_t st);

// Prefill helper: dequant one FP8 expert record into bf16 buffers (gate [I,H], up [I,H], down [H,I]).
void hy4_moe_fp8_dequant_rec(const uint8_t* rec_d, const Hy4ExpertLayout& L, bf16* g_out, bf16* u_out, bf16* d_out, cudaStream_t st);
// recs_d is a DEVICE array. Each output contains B consecutive matrices.
void hy4_moe_fp8_dequant_batch(const uint8_t* const* recs_d, int B, const Hy4ExpertLayout& L,
                              bf16* g_out, bf16* u_out, bf16* d_out, cudaStream_t st);

struct Hy4MoeDest {
  int32_t row, off, count;
};
// Unique destination rows, with contributions in ascending expert order.
void hy4_moe_scatter_add_ordered(const bf16* y_d, const Hy4MoeDest* dests_d, int n_dest,
                                const int32_t* contrib_idx_d, const float* contrib_w_d,
                                int H, float* out_f32_d, cudaStream_t st);

// Prefill gather / clamped SwiGLU / weighted scatter-add helpers
void hy4_moe_gather_rows(const bf16* x_d, const int32_t* rows_d, int n_rows, int H, bf16* out_d, cudaStream_t st);
void hy4_moe_swiglu_clamped(const bf16* gate_d, const bf16* up_d, bf16* out_d, int n_rows, int I, float limit, cudaStream_t st);
void hy4_moe_scatter_add(const bf16* y_d, const int32_t* rows_d, const float* weights_d, int n_rows, int H, float* out_f32_d, cudaStream_t st);
void hy4_moe_scatter_add_f32(const float* y_f32, const int32_t* rows_d, int n_rows, int H, float* out_f32_d, cudaStream_t st);

// GPU-side direct grouping for 100%-resident MXFP4 decode/verify (M <= 8, M*K <= 128, E <= 1024).
// Emits ascending-expert GroupDesc[], rows[], rw[], and counts = {ng, nr} with zero host sync.
void hy4_mx_direct_group(const int32_t* ids_d, const float* w_d,
                         const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                         int M, int K, int E,
                         k::GroupDesc* desc_out, int32_t* rows_out, float* rw_out,
                         int32_t* counts_out, cudaStream_t st);

// Native compressed-tensors uint4b8 group-128 LatentMoE kernels (engine/src/hy4/hy4_moe_int4.cu)
struct Hy4Int4Group {
  const uint8_t* rec = nullptr;
  int32_t off = 0;
  int32_t cnt = 0;
};
void hy4_int4_direct_group(const int32_t* ids_d, const float* w_d,
                           const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                           int M, int K, int E,
                           Hy4Int4Group* groups_out, int32_t* pair_row_out, float* pair_w_out,
                           int32_t* counts_out, cudaStream_t st);
void hy4_moe_int4_decode_direct(const Hy4Int4Group* groups_d, const int32_t* counts_d,
                                int max_groups, int M, const Hy4ExpertLayout& L,
                                const int32_t* pair_row_d, const float* pair_w_d,
                                const bf16* x_d, float swiglu_limit,
                                bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);
void hy4_moe_int4_single_small(const uint8_t* rec_d, const Hy4ExpertLayout& L,
                               const int32_t* rows_d, const float* weights_d, int R,
                               const bf16* x_d, float swiglu_limit,
                               bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);
void hy4_moe_int4_dequant_batch(const uint8_t* const* recs_d, int B, const Hy4ExpertLayout& L,
                                bf16* g_out, bf16* u_out, bf16* d_out, cudaStream_t st);
// Flattened Tensor-Core tile descriptor for 100%-resident INT4 MoE prefill (no weight dequantization buffer).
struct Hy4Int4Tile {
  const uint8_t* rec = nullptr;
  int32_t off = 0;
  int32_t cnt = 0;
};
void hy4_moe_int4_tc_prefill(const Hy4Int4Tile* tiles_d, int n_tiles, const Hy4ExpertLayout& L,
                             const int32_t* pair_row_d, const float* pair_w_d,
                             const bf16* x_d, float swiglu_limit,
                             bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);
// Zero-sync GPU-direct grouping + 64-row tile builder + indirect TC dispatch for 100%-resident INT4 MoE prefill.
void hy4_int4_prefill_group(const int32_t* ids_d, const float* w_d,
                            const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                            int sub_T, int row_base, int K, int E,
                            Hy4Int4Tile* tiles_out, int32_t* n_tiles_out,
                            int32_t* pair_row_out, float* pair_w_out, cudaStream_t st);
void hy4_moe_int4_tc_prefill_indirect(const Hy4Int4Tile* tiles_d, const int32_t* n_tiles_d, int max_tiles,
                                      const Hy4ExpertLayout& L,
                                      const int32_t* pair_row_d, const float* pair_w_d,
                                      const bf16* x_d, float swiglu_limit,
                                      bf16* mid_buf_d, float* out_f32_d, cudaStream_t st);
// Pre-quantized FP8 input + fused FP8 (per-64 scale) intermediate MoE prefill (2x smaller mid_buf -> 8K in 1 wave,
// zero per-block BF16->FP8 re-quantization across 24 GU / 12 Down blocks).
void hy4_moe_int4_tc_prefill_fp8mid(const Hy4Int4Tile* tiles_d, const int32_t* n_tiles_d, int max_tiles,
                                    const Hy4ExpertLayout& L, int T,
                                    const int32_t* pair_row_d, const float* pair_w_d,
                                    const bf16* x_d, uint8_t* x_q_d, float* x_s_d,
                                    float swiglu_limit,
                                    uint8_t* mid_q_d, float* mid_s_d,
                                    float* out_f32_d, cudaStream_t st);

class Hy4Experts {
 public:
  Hy4Experts(Hy4Model& model, size_t cache_bytes, int cpu_threads, int staging_slots = 24);
  ~Hy4Experts();

  void load_all(int threads);
  // Reserve activation input storage and preload fused decode on the engine's
  // actual stream at initialization, before HIVE_CACHE_FIT sizes the cache.
  void prepare_mxfp4(int input_rows, cudaStream_t st);
  bool is_mxfp4() const { return mxfp4_; }
  bool is_int4() const { return int4_; }
  bool all_resident() const { return all_resident_; }
  const uint8_t* slots_dev() const { return slots_; }
  bool can_direct_gpu_decode(int M) const;
  void decode_layer_gpu_direct(int moe_li, int M, const int32_t* ids_d, const float* w_d,
                               const bf16* x_dev, float* out_f32_dev, cudaStream_t st,
                               bool record_stats = true);
  bool can_direct_gpu_prefill() const;
  void prefill_layer_gpu_direct(int moe_li, int T, const int32_t* ids_d, const float* w_d,
                                const bf16* x_dev, float* out_f32_dev, cudaStream_t st);
  void record_direct_hit_stats(int n_moe_layers, int M);
  int alloc_cache(size_t bytes);
  size_t sleep_release();
  int wake_alloc(int slots, size_t reserve);
  bool asleep() const { return asleep_; }
  int slots_before_sleep() const { return slots_before_sleep_; }
  int staging_slots() const { return n_staging_; }

  size_t shrink_cache(size_t bytes);
  int regrow_cache(size_t reserve);
  // Borrow an aligned tail without unmapping it. Caller synchronizes its
  // panel work before returning; decode/promotions use only active slots.
  uint8_t* lend_tail_slots(int n);
  void return_tail_slots();
  int active_slots() const { return active_slots_; }

  // Decode/verify (M <= 32): FP8 uses GPU hits and concurrent CPU misses;
  // MXFP4 uses native fused decode (M <= 8) or grouped GPU execution.
  // `x_dev` is BF16 [M, 1536] latent input; `out_f32_dev` is FP32 [M, 1536] (accumulated into).
  void decode_layer(int moe_li, int M, const int32_t* ids_h, const float* w_h, const bf16* x_dev, float* out_f32_dev,
                    cudaStream_t st, const bf16* x_host = nullptr);

  // Prefill step (T rows): resident/staged GPU experts plus an optional compact CPU split.
  void prefill_layer(int moe_li, int T, const int32_t* ids_h, const float* w_h, const bf16* x_dev, float* out_f32_dev,
                     Blas& blas, cudaStream_t st);

  // Cache policy after each decode step: decay scores + async promote top non-resident keys on side stream.
  // If `compute_st` is provided, side stream waits on an event recorded on `compute_st` before overwriting victim slots.
  void after_step(int tokens = 1, cudaStream_t compute_st = nullptr);
  void warm_quota(int n) { warm_left_ = n; }

  // Residency bitmap for optional HIVE_CACHE_PRIOR routing bias (device uint8[E] per layer or host query)
  const uint8_t* resident_mask_dev(int moe_li, cudaStream_t st);

  int n_slots() const { return n_slots_; }
  int max_slots() const { return max_slots_; }
  int n_resident() const;
  int n_pending() const { return (int)promos_.size(); }
  int n_moe_layers() const { return n_moe_; }
  int n_experts() const { return E_; }
  const Hy4ExpertLayout& layout() const { return L_; }
  size_t host_bytes() const { return (mxfp4_ || int4_) && !host_ ? 0 : host_bytes_; }
  const Hy4CacheStats& stats() const { return stats_; }
  std::vector<int32_t> resident_keys_by_score() const;
  int warm_from_keys(const std::vector<int32_t>& keys);
  void reset_row_stats() { std::fill(std::begin(row_hit_), std::end(row_hit_), 0); std::fill(std::begin(row_cpu_), std::end(row_cpu_), 0); }
  int row_hit(int m) const { return (m >= 0 && m < 128) ? row_hit_[m] : 0; }
  int row_cpu(int m) const { return (m >= 0 && m < 128) ? row_cpu_[m] : 0; }

 private:
  friend struct Hy4ExpertsTestAccess;
  Hy4Experts(const Hy4Config& c, size_t cache_bytes, int cpu_threads, int staging_slots);
  struct CpuJob {
    int key = 0;
    std::vector<std::pair<int, float>> rows;  // (row_idx, weight)
  };
  void commit_ready();
  void promote_key(int key, const std::vector<int>& victims, size_t& next);
  void cpu_run_jobs(const std::vector<CpuJob>& jobs, const float* x_f32, int M, float* y_f32);
  void cpu_worker_loop(int tid);
  void ensure_prefill_scratch(int max_rows);
  void prefill_layer_batched(int moe_li, int T, const int32_t* ids_h, const float* w_h,
                             const bf16* x_dev, float* out_f32_dev, Blas& blas, cudaStream_t st);
  void load_all_mxfp4(int threads);
  void load_all_int4(int threads);
  void prewarm_int4();
  void prefill_layer_int4_tc(int moe_li, int T, const int32_t* ids_h, const float* w_h,
                             const bf16* x_dev, float* out_f32_dev, cudaStream_t st);
  void prefill_layer_int4(int moe_li, int T, const int32_t* ids_h, const float* w_h,
                          const bf16* x_dev, float* out_f32_dev, cudaStream_t st);
  void allocate_mxfp4_host();
  void restore_mxfp4_host();
  void prewarm_mxfp4();
  void run_mxfp4_layer(int moe_li, int M, const int32_t* ids_h, const float* w_h,
                       const bf16* x_dev, float* out_f32_dev, cudaStream_t st, bool decode);

  Hy4Model* model_ = nullptr;  // only needed by load_all; cache execution uses the copied geometry
  Hy4ExpertLayout L_;
  int H_ = 1536, I_ = 1536, E_ = 512, K_ = 16, n_moe_ = 41;
  float limit_ = 10.0f;
  bool mxfp4_ = false, int4_ = false, mx_loaded_ = false, all_resident_ = false;
  bool mx_mse_ = true, mx_free_host_ = false;
  DevBuf dec_xq_d_, dec_xs_d_, mx_xq_d_, mx_xs_d_;
  int mx_input_cap_ = 0;
  std::vector<int> moe_layer_ids_;  // moe_li -> backbone layer_idx (1..41)

  // Host expert storage (pinned, NUMA-interleaved)
  uint8_t* host_ = nullptr;
  size_t host_bytes_ = 0;
  bool numa_interleaved_ = false;

  // VRAM slot cache (VMM GrowBuf)
  GrowBuf slot_buf_;
  uint8_t* slots_ = nullptr;
  int n_slots_ = 0, max_slots_ = 0;
  int active_slots_ = 0, lent_slots_ = 0;
  cudaStream_t compute_st_ = nullptr;
  size_t slot_step_ = 0;
  bool slots_vmm_ = false;
  bool asleep_ = false;
  int slots_before_sleep_ = 0;

  std::vector<int> slot_of_;      // key -> slot or -1
  std::vector<int> key_of_slot_;  // slot -> key or -1
  std::vector<float> score_;      // key -> decayed use count
  std::vector<uint8_t> pending_;  // slot -> promotion copy in flight
  struct Promo { int slot, key; cudaEvent_t ev; };
  std::deque<Promo> promos_;
  std::vector<cudaEvent_t> ev_pool_;
  cudaStream_t side_ = nullptr;
  int promote_per_step_ = 16;
  int warm_left_ = 0, warm_per_step_ = 32;
  std::vector<int> step_used_;
  Hy4CacheStats stats_;
  int row_hit_[128]{}, row_cpu_[128]{};

  // Decode pinned/device buffers (M <= 32, MK <= 512)
  int32_t* dec_row_h_ = nullptr;
  int32_t* dec_slot_h_ = nullptr;
  float* dec_w_h_ = nullptr;
  bf16* dec_x_h_ = nullptr;
  float* dec_y_h_ = nullptr;
  DevBuf dec_row_d_, dec_slot_d_, dec_w_d_, dec_mid_d_, dec_y_d_;

  // Prefill staging ring + dequant workspace
  uint8_t* staging_ = nullptr;
  int n_staging_ = 16;
  std::vector<cudaEvent_t> stage_ev_, copy_ev_;
  bool batch_prefill_ = false;
  int prefill_cpu_max_rows_ = 1024;
  int batch_experts_ = 16, batch_rows_cap_ = 8192;
  DevBuf pf_gw_d_, pf_uw_d_, pf_dw_d_;        // dequantized BF16 weights (bounded expert batch)
  DevBuf pf_x_d_, pf_g_d_, pf_u_d_, pf_y_d_;  // gathered rows & intermediate activations
  int pf_row_cap_ = 0;

  // CPU AVX2 FP8 worker pool
  int n_workers_ = 1;
  std::vector<std::thread> workers_;
  std::mutex cpu_mu_;
  std::condition_variable cpu_cv_, cpu_done_cv_;
  bool cpu_stop_ = false;
  uint64_t cpu_gen_ = 0;
  int cpu_active_ = 0;
  const std::vector<CpuJob>* cpu_jobs_ = nullptr;
  const float* cpu_x_ = nullptr;
  int cpu_M_ = 0;
  std::vector<float> cpu_tls_y_;  // [n_workers_, 16, H]
  std::atomic<size_t> cpu_next_job_{0};
};

}  // namespace hive::hy4
