// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/ml5/ml5_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "hive/cache_reserve.h"
#include "hive/cublas_ops.h"
#include "hive/image_reaper.h"
#include "hive/kernels.h"
#include "hive/model_kernels.h"
#include "hive/qwen/fn_gemv.h"
#include "hive/qwen/qwen_dflash2.h"

namespace hive::ml5 {

namespace {

Blas& engine_blas(cudaStream_t st) {
  static thread_local Blas b(st);
  b.set_stream(st);
  return b;
}

bool fused_norms_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_FUSED_NORMS");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

bool mtp_moe_overlap_enabled() {
  static const bool on = [] {
    const char* v = getenv("HIVE_ML5_MTP_MOE_OVERLAP");
    return !(v && *v && atoi(v) == 0);
  }();
  return on;
}

void latent_f32_rmsnorm(const float* acc_f32, bf16* lat_tmp_bf16, const bf16* w_norm,
                        float eps, int M, int H_lat, bf16* norm_out, cudaStream_t st) {
  if (fused_norms_enabled()) {
    ml5_f32_rmsnorm_bf16(acc_f32, w_norm, eps, M, H_lat, norm_out, st);
  } else {
    ml5_f32_to_bf16(acc_f32, lat_tmp_bf16, (int64_t)M * H_lat, st);
    k::rmsnorm(lat_tmp_bf16, w_norm, eps, M, H_lat, norm_out, st);
  }
}

}  // namespace

Ml5Engine::Ml5Engine(Ml5Model& model, Ml5Experts& experts, int64_t max_ctx,
                     int max_batch, int max_chunk, bool enable_mtp)
    : model_(model),
      experts_(experts),
      cfg_(model.cfg()),
      max_ctx_(std::max<int64_t>(max_ctx, 2048)),
      max_batch_(std::max(1, std::min(max_batch, 32))),
      max_chunk_(std::max(64, max_chunk)),
      mtp_on_(enable_mtp && model.cfg().has_mtp && model.mtp().loaded),
      mtp_k_(model.cfg().mtp_depth) {
  const char* k = getenv("HIVE_ML5_MTP_K");
  if (k && *k) {
    const int kv = atoi(k);
    if (kv == 0) mtp_on_ = false;
    else if (kv > 0) mtp_k_ = std::min(kv, Ml5Seq::kMaxVerifySteps - 1);
  }
  decode_graph_on_ = !(getenv("HIVE_ML5_DECODE_GRAPH") && strcmp(getenv("HIVE_ML5_DECODE_GRAPH"), "0") == 0);
  moe_overlap_on_ = !(getenv("HIVE_ML5_MOE_OVERLAP") && strcmp(getenv("HIVE_ML5_MOE_OVERLAP"), "0") == 0);
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&moe_side_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_fork_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_join_, cudaEventDisableTiming));
  // Pre-create per-stream cuBLAS handles outside CUDA Graph capture.
  (void)engine_blas(stream_);
  ml5_warm_blas(stream_);
  ml5_warm_blas(moe_side_stream_);

  // Round Mmax up to 16 so prefill cuBLASLt MXFP8 (M % 16 == 0) & BF16 (M % 8 == 0) padding stays in bounds.
  const int Mmax = ((std::max(max_chunk_, std::max(max_batch_, 32)) + 15) & ~15);
  const int D = cfg_.dim;
  const int S = cfg_.num_residuals;
  const int H_lat = cfg_.expert_latent_dim;
  const int I_dense = std::max(cfg_.hidden_dim, cfg_.expert_hidden_dim * cfg_.num_shared_experts);

  emb_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  streams_d_.alloc((size_t)Mmax * S * D * sizeof(bf16));
  normed_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  shortcut_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  ffn_in_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  mixer_out_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  ffn_out_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  shared_out_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  routed_out_d_.alloc((size_t)Mmax * D * sizeof(bf16));

  const int gdp_qkvg = cfg_.gdp_conv_dim() + cfg_.gdp_out_dim();
  gdp_qkv_gate_d_.alloc((size_t)Mmax * gdp_qkvg * sizeof(bf16));
  gdp_decay_beta_d_.alloc((size_t)Mmax * cfg_.gdp_n_v_heads * (1 + cfg_.gdp_num_householder) * sizeof(bf16));
  gdp_core_d_.alloc((size_t)Mmax * cfg_.gdp_out_dim() * sizeof(bf16));
  gdp_normed_d_.alloc((size_t)Mmax * cfg_.gdp_out_dim() * sizeof(bf16));

  const int dsa_qkv = (cfg_.n_heads + 2) * cfg_.head_dim;
  dsa_qkv_d_.alloc((size_t)Mmax * dsa_qkv * sizeof(bf16));
  dsa_attn_d_.alloc((size_t)Mmax * cfg_.n_heads * cfg_.head_dim * sizeof(bf16));
  idx_q_in_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  const int idx_hi = std::max(cfg_.dsa_n_heads, cfg_.mtp_dsa_n_heads);
  const int idx_k_stride = (128 + idx_hi + 7) & ~7;
  idx_q_d_.alloc((size_t)Mmax * idx_hi * 128 * sizeof(bf16));
  idx_k_d_.alloc((size_t)Mmax * idx_k_stride * sizeof(bf16));
  idx_w_d_.alloc((size_t)Mmax * idx_hi * sizeof(bf16));
  idx_q_fp8_d_.alloc((size_t)Mmax * idx_hi * 128);
  idx_w_eff_d_.alloc((size_t)Mmax * idx_hi * sizeof(float));
  if (cfg_.n_dsa > 0) {
    const size_t max_t = (size_t)std::min<int64_t>(std::max<int64_t>(max_ctx_, 4096), 131072);
    const size_t score_elems = std::max<size_t>((size_t)std::min(Mmax, 4096) * 4096, (size_t)512 * max_t);
    idx_scores_d_.alloc(score_elems * sizeof(float));
  }
  vram_reserve_ = hive::cache_reserve_bytes();
  if (cfg_.n_gdp > 0) {
    ml5_gdp_prealloc_ws(Mmax, cfg_.gdp_n_v_heads, cfg_.gdp_conv_dim(), cfg_.gdp_num_householder);
  }
  topk_idx_d_.alloc((size_t)Mmax * cfg_.dsa_topk * sizeof(int32_t));
  topk_ws_d_.alloc(k::topk_select_ws_bytes(512));
  // FlashDecoding Split-K scratch for M,B <= 8 up to kMl5DsaMaxSplitK=32 splits (16B aligned)
  splitk_scratch_d_.alloc((size_t)std::max(8, max_batch_) * cfg_.n_heads * kMl5DsaMaxSplitK * 260 * sizeof(float));

  dense_mid_d_.alloc((size_t)Mmax * I_dense * sizeof(bf16));
  moe_router_logits_d_.alloc((size_t)Mmax * (cfg_.num_experts + H_lat) * sizeof(float));
  moe_ids_d_.alloc((size_t)Mmax * cfg_.top_k * sizeof(int32_t));
  moe_w_d_.alloc((size_t)Mmax * cfg_.top_k * sizeof(float));
  moe_latent_d_.alloc((size_t)Mmax * H_lat * sizeof(bf16));
  moe_acc_f32_d_.alloc((size_t)Mmax * H_lat * sizeof(float));
  moe_latent_out_d_.alloc((size_t)Mmax * H_lat * sizeof(bf16));
  moe_latent_norm_d_.alloc((size_t)Mmax * H_lat * sizeof(bf16));

  // Scratch for tiled MXFP8 dequantization and FP32 prefill router GEMM (>= max(64 MiB, Mmax * D * 4))
  linear_deq_elems_ = std::max<size_t>(32ull << 20, (size_t)Mmax * D * 2);
  linear_deq_d_.alloc(linear_deq_elems_ * sizeof(bf16));

  // MTP scratch (staged, CUDA-graphed, sampled, and batched drafting; prefill KV-only sub-chunks at 2048)
  const int M_mtp = std::min(Mmax, 2048);
  mtp_ne_d_.alloc((size_t)M_mtp * D * sizeof(bf16));
  mtp_nh_d_.alloc((size_t)M_mtp * D * sizeof(bf16));
  mtp_cat_d_.alloc((size_t)M_mtp * 2 * D * sizeof(bf16));
  mtp_x_d_.alloc((size_t)Mmax * D * sizeof(bf16));
  mtp_res_d_.alloc((size_t)M_mtp * D * sizeof(bf16));
  mtp_h_out_d_.alloc((size_t)M_mtp * D * sizeof(bf16));
  mtp_h_ping_d_.alloc((size_t)2 * std::max(max_batch_, 8) * D * sizeof(bf16));
  mtp_tok_d_.alloc((size_t)std::max(max_batch_, 8) * sizeof(int32_t));
  mtp_pos_d_.alloc((size_t)std::max(max_batch_, 8) * 8 * sizeof(int64_t));
  mtp_stage_ids_d_.alloc((size_t)std::max(max_batch_, 8) * 8 * sizeof(int32_t));
  mtp_stage_prob_d_.alloc((size_t)std::max(max_batch_, 8) * 8 * sizeof(float));
  draft_pick_part_d_.alloc((size_t)std::max(max_batch_, 8) * kMl5DraftPickParts * 3 * sizeof(float));

  sd_topk_ = kMl5DraftSdMaxK;
  if (const char* tk = getenv("HIVE_ML5_SD_TOPK"); tk && *tk) {
    sd_topk_ = std::max(16, std::min(kMl5DraftSdMaxK, atoi(tk)));
  }
  const int sd_rows = std::max(max_batch_, 8);
  mtp_sd_tval_d_.alloc((size_t)sd_rows * kMl5DraftSdParts * sd_topk_ * sizeof(float));
  mtp_sd_tidx_d_.alloc((size_t)sd_rows * kMl5DraftSdParts * sd_topk_ * sizeof(int32_t));
  mtp_sd_params_d_.alloc((size_t)sd_rows * 8 * sizeof(Ml5DraftSdParams));
  mtp_stage_qids_d_.alloc((size_t)sd_rows * 8 * sd_topk_ * sizeof(int32_t));
  mtp_stage_qprobs_d_.alloc((size_t)sd_rows * 8 * sd_topk_ * sizeof(float));
  CUDA_CHECK(cudaMallocHost(&mtp_sd_params_pin_, (size_t)sd_rows * 8 * sizeof(Ml5DraftSdParams)));
  CUDA_CHECK(cudaMallocHost(&mtp_stage_ids_pin_, (size_t)sd_rows * 8 * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&mtp_stage_prob_pin_, (size_t)sd_rows * 8 * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&mtp_stage_qids_pin_, (size_t)sd_rows * 8 * sd_topk_ * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&mtp_stage_qprobs_pin_, (size_t)sd_rows * 8 * sd_topk_ * sizeof(float)));

  // Persistent pinned + device batch pointer tables (1 upload per step in forward_batch / verify / rollback)
  const size_t mb_slots = (size_t)std::max(max_batch_, 8);
  const size_t dsa_slots = (size_t)std::max(max_batch_ * 8, 32);
  const size_t n_gdp_ptrs = std::max<size_t>(1, (size_t)std::max(cfg_.n_gdp, 1) * mb_slots);
  const size_t n_dsa_ptrs = std::max<size_t>(1, (size_t)std::max(cfg_.n_dsa, 1) * dsa_slots);
  CUDA_CHECK(cudaMallocHost(&batch_conv_pin_, n_gdp_ptrs * sizeof(bf16*)));
  CUDA_CHECK(cudaMallocHost(&batch_conv_snap_pin_, n_gdp_ptrs * sizeof(bf16*)));
  CUDA_CHECK(cudaMallocHost(&batch_ssm_pin_, n_gdp_ptrs * sizeof(float*)));
  CUDA_CHECK(cudaMallocHost(&batch_ssm_snap_pin_, n_gdp_ptrs * sizeof(float*)));
  CUDA_CHECK(cudaMallocHost(&batch_kv_pin_, n_dsa_ptrs * sizeof(uint8_t*)));
  CUDA_CHECK(cudaMallocHost(&batch_idx_pin_, n_dsa_ptrs * sizeof(uint8_t*)));
  CUDA_CHECK(cudaMallocHost(&batch_h_last_pin_, mb_slots * sizeof(bf16*)));
  CUDA_CHECK(cudaMallocHost(&batch_h_snap_pin_, dsa_slots * sizeof(bf16*)));
  CUDA_CHECK(cudaMallocHost(&batch_h_last_row_pin_, mb_slots * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&batch_mtp_kv_pin_, mb_slots * sizeof(uint8_t*)));
  CUDA_CHECK(cudaMallocHost(&batch_mtp_idx_pin_, mb_slots * sizeof(uint8_t*)));
  CUDA_CHECK(cudaMallocHost(&batch_mtp_pos_pin_, mb_slots * sizeof(int64_t)));
  CUDA_CHECK(cudaMallocHost(&batch_pos_pin_, (size_t)std::max(max_batch_, 32) * 8 * sizeof(int64_t)));
  CUDA_CHECK(cudaMallocHost(&batch_row_off_pin_, mb_slots * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&batch_row_m_pin_, mb_slots * sizeof(int32_t)));
  batch_conv_d_.alloc(n_gdp_ptrs * sizeof(bf16*));
  batch_conv_snap_d_.alloc(n_gdp_ptrs * sizeof(bf16*));
  batch_ssm_d_.alloc(n_gdp_ptrs * sizeof(float*));
  batch_ssm_snap_d_.alloc(n_gdp_ptrs * sizeof(float*));
  batch_kv_d_.alloc(n_dsa_ptrs * sizeof(uint8_t*));
  batch_idx_d_.alloc(n_dsa_ptrs * sizeof(uint8_t*));
  batch_h_last_d_.alloc(mb_slots * sizeof(bf16*));
  batch_h_snap_d_.alloc(dsa_slots * sizeof(bf16*));
  batch_h_last_row_d_.alloc(mb_slots * sizeof(int32_t));
  batch_mtp_kv_d_.alloc(mb_slots * sizeof(uint8_t*));
  batch_mtp_idx_d_.alloc(mb_slots * sizeof(uint8_t*));
  batch_mtp_pos_d_.alloc(mb_slots * sizeof(int64_t));
  batch_row_off_d_.alloc(mb_slots * sizeof(int32_t));
  batch_row_m_d_.alloc(mb_slots * sizeof(int32_t));

  const int logits_rows = std::max(max_batch_, 32);
  logits_dev_.alloc((size_t)logits_rows * cfg_.vocab_size * sizeof(float));

  ids_dev_.alloc((size_t)Mmax * sizeof(int32_t));
  pos_d_.alloc(sizeof(int64_t));
  batch_ptrs_d_.alloc((size_t)std::max(max_batch_, 32) * sizeof(void*));
  batch_pos_d_.alloc((size_t)std::max(max_batch_, 32) * sizeof(int64_t));
  CUDA_CHECK(cudaMallocHost(&ids_pin_, (size_t)Mmax * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&pos_pin_, sizeof(int64_t)));
  CUDA_CHECK(cudaMalloc(&argmax_d_, sizeof(int32_t) * 32));
  CUDA_CHECK(cudaMallocHost(&argmax_pin_, sizeof(int32_t) * 32));
  CUDA_CHECK(cudaMalloc(&conf_d_, sizeof(float) * 32));
  CUDA_CHECK(cudaMallocHost(&conf_pin_, sizeof(float) * 32));
  // conf_d_[2] holds constant inv_temp = 1.0f for calibrated MTP confidence (k::row_max_sumexp).
  conf_pin_[2] = 1.0f;
  CUDA_CHECK(cudaMemcpy(conf_d_ + 2, conf_pin_ + 2, sizeof(float), cudaMemcpyHostToDevice));
}

void Ml5Engine::ensure_scratch(DevBuf& b, size_t need) {
  if (b.n < need) {
    if (!decode_graphs_.empty() || !mtp_graphs_.empty() ||
        !mtp_batch_graphs_.empty() || !batch_graphs_.empty() ||
        !verify_multi_graphs_.empty()) {
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      clear_decode_graphs();
    }
    b.free();
    while (true) {
      try {
        b.alloc(need);
        break;
      } catch (const DeviceOutOfMemory&) {
        if (kv_reclaim_ && kv_reclaim_()) continue;
        throw;
      }
    }
  }
}

void Ml5Engine::clear_decode_graphs() {
  for (auto& g : decode_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
    if (g.graph) cudaGraphDestroy(g.graph);
  }
  decode_graphs_.clear();
  for (auto& g : mtp_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
    if (g.graph) cudaGraphDestroy(g.graph);
  }
  mtp_graphs_.clear();
  for (auto& g : mtp_batch_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
    if (g.graph) cudaGraphDestroy(g.graph);
  }
  mtp_batch_graphs_.clear();
  for (auto& g : batch_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
    if (g.graph) cudaGraphDestroy(g.graph);
  }
  batch_graphs_.clear();
  for (auto& g : verify_multi_graphs_) {
    if (g.exec) cudaGraphExecDestroy(g.exec);
    if (g.graph) cudaGraphDestroy(g.graph);
  }
  verify_multi_graphs_.clear();
}

Ml5Engine::~Ml5Engine() {
  if (stream_) cudaStreamSynchronize(stream_);
  if (moe_side_stream_) cudaStreamSynchronize(moe_side_stream_);
  clear_decode_graphs();
  for (void* p : {(void*)ids_pin_, (void*)pos_pin_, (void*)argmax_pin_, (void*)conf_pin_,
                  (void*)mtp_sd_params_pin_, (void*)mtp_stage_ids_pin_, (void*)mtp_stage_prob_pin_,
                  (void*)mtp_stage_qids_pin_, (void*)mtp_stage_qprobs_pin_,
                  (void*)batch_conv_pin_, (void*)batch_conv_snap_pin_,
                  (void*)batch_ssm_pin_, (void*)batch_ssm_snap_pin_,
                  (void*)batch_kv_pin_, (void*)batch_idx_pin_,
                  (void*)batch_h_last_pin_, (void*)batch_h_snap_pin_, (void*)batch_h_last_row_pin_,
                  (void*)batch_mtp_kv_pin_, (void*)batch_mtp_idx_pin_,
                  (void*)batch_mtp_pos_pin_, (void*)batch_pos_pin_,
                  (void*)batch_row_off_pin_, (void*)batch_row_m_pin_}) {
    if (p) cudaFreeHost(p);
  }
  if (argmax_d_) cudaFree(argmax_d_);
  if (conf_d_) cudaFree(conf_d_);
  if (ev_moe_fork_) cudaEventDestroy(ev_moe_fork_);
  if (ev_moe_join_) cudaEventDestroy(ev_moe_join_);
  if (moe_side_stream_) cudaStreamDestroy(moe_side_stream_);
  if (stream_) cudaStreamDestroy(stream_);
}

std::unique_ptr<Ml5Seq> Ml5Engine::new_seq() const {
  auto s = std::make_unique<Ml5Seq>();
  const size_t conv_bytes = (size_t)cfg_.gdp_conv_dim() * (cfg_.gdp_conv_kernel - 1) * sizeof(bf16);
  const size_t ssm_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

  s->gdp_conv.resize(cfg_.n_gdp);
  s->gdp_ssm.resize(cfg_.n_gdp);
  for (int i = 0; i < cfg_.n_gdp; ++i) {
    s->gdp_conv[i].alloc(conv_bytes);
    s->gdp_ssm[i].alloc(ssm_bytes);
    CUDA_CHECK(cudaMemsetAsync(s->gdp_conv[i].p, 0, conv_bytes, stream_));
    CUDA_CHECK(cudaMemsetAsync(s->gdp_ssm[i].p, 0, ssm_bytes, stream_));
  }

  s->dsa_kv.resize(cfg_.n_dsa);
  s->dsa_idx_k.resize(cfg_.n_dsa);
  const size_t max_kv_bytes = (size_t)max_ctx_ * kMl5KvRowBytes;
  const size_t max_idx_bytes = (size_t)max_ctx_ * kMl5IdxRowBytes;
  for (const auto& b : model_.blocks()) {
    if (b.spec.mixer != MixerKind::DSA) continue;
    const int di = b.spec.dsa_idx;
    s->dsa_kv[di].reserve(max_kv_bytes);
    if (b.spec.has_indexer) s->dsa_idx_k[di].reserve(max_idx_bytes);
  }
  s->kv_cap = 0;
  ensure_kv_cap(*s, kKvBaseCap);

  if (mtp_on_) {
    s->mtp_kv.reserve(max_kv_bytes);
    s->mtp_idx_k.reserve(max_idx_bytes);
    s->mtp_kv_cap = 0;
    ensure_mtp_kv_cap(*s, kKvBaseCap);
  }
  s->h_last.alloc((size_t)cfg_.dim * sizeof(bf16));
  CUDA_CHECK(cudaMemsetAsync(s->h_last.p, 0, (size_t)cfg_.dim * sizeof(bf16), stream_));
  return s;
}

void Ml5Engine::reset_seq(Ml5Seq& s) const {
  s.pos = 0;
  s.mtp_pos = 0;
  s.h_last_valid = false;
  s.gdp_snap_valid = false;
  for (int i = 0; i < cfg_.n_gdp; ++i) {
    CUDA_CHECK(cudaMemsetAsync(s.gdp_conv[i].p, 0, s.gdp_conv[i].n, stream_));
    CUDA_CHECK(cudaMemsetAsync(s.gdp_ssm[i].p, 0, s.gdp_ssm[i].n, stream_));
  }
  if (s.kv_cap > kKvBaseCap) {
    for (int i = 0; i < cfg_.n_dsa; ++i) {
      s.dsa_kv[i].trim((size_t)kKvBaseCap * kMl5KvRowBytes);
      if (s.dsa_idx_k[i].n > 0) s.dsa_idx_k[i].trim((size_t)kKvBaseCap * kMl5IdxRowBytes);
    }
    s.kv_cap = kKvBaseCap;
  }
  if (mtp_on_ && s.mtp_kv_cap > kKvBaseCap) {
    s.mtp_kv.trim((size_t)kKvBaseCap * kMl5KvRowBytes);
    s.mtp_idx_k.trim((size_t)kKvBaseCap * kMl5IdxRowBytes);
    s.mtp_kv_cap = kKvBaseCap;
  }
}

void Ml5Engine::ensure_kv_cap(Ml5Seq& s, int64_t need_pos) const {
  if (need_pos <= s.kv_cap) return;
  int64_t next_cap = ((need_pos + kKvStep - 1) / kKvStep) * kKvStep;
  next_cap = std::min(next_cap, max_ctx_);
  HIVE_CHECK(next_cap >= need_pos, "Sequence exceeds max_ctx");
  auto try_grow = [&]() -> bool {
    for (int i = 0; i < cfg_.n_dsa; ++i) {
      if (!s.dsa_kv[i].ensure((size_t)next_cap * kMl5KvRowBytes)) return false;
      if (s.dsa_idx_k[i].n > 0 && !s.dsa_idx_k[i].ensure((size_t)next_cap * kMl5IdxRowBytes)) return false;
    }
    return true;
  };
  if (vram_reserve_ > 0 && kv_reclaim_) {
    const size_t delta = (size_t)(next_cap - s.kv_cap) * (size_t)cfg_.n_dsa * (kMl5KvRowBytes + kMl5IdxRowBytes);
    size_t free_b = 0, total_b = 0;
    while (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < vram_reserve_ + delta) {
      if (!kv_reclaim_()) break;
    }
  }
  while (!try_grow()) {
    if (kv_reclaim_ && kv_reclaim_()) continue;
    throw std::runtime_error("Out of VRAM expanding ML5 DSA KV cache");
  }
  s.kv_cap = next_cap;
}

void Ml5Engine::ensure_mtp_kv_cap(Ml5Seq& s, int64_t need_pos) const {
  if (!mtp_on_ || need_pos <= s.mtp_kv_cap) return;
  int64_t next_cap = ((need_pos + kKvStep - 1) / kKvStep) * kKvStep;
  next_cap = std::min(next_cap, max_ctx_);
  HIVE_CHECK(next_cap >= need_pos, "MTP sequence exceeds max_ctx");
  while (!s.mtp_kv.ensure((size_t)next_cap * kMl5KvRowBytes) ||
         !s.mtp_idx_k.ensure((size_t)next_cap * kMl5IdxRowBytes)) {
    if (kv_reclaim_ && kv_reclaim_()) continue;
    throw std::runtime_error("Out of VRAM expanding ML5 MTP KV cache");
  }
  s.mtp_kv_cap = next_cap;
}

void Ml5Engine::save_image(const Ml5Seq& s, std::vector<HostImageBuffer>& bufs, int64_t& pos_out,
                           bool& h_valid_out, int64_t& mtp_pos_out) const {
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  pos_out = s.pos;
  h_valid_out = s.h_last_valid;
  mtp_pos_out = s.mtp_pos;
  bufs.clear();

  auto push_dev = [&](const void* src, size_t nbytes) {
    HostImageBuffer hb;
    if (nbytes > 0) {
      std::shared_ptr<uint8_t> p = hive::reaped_bytes(nbytes);
      CUDA_CHECK(cudaMemcpy(p.get(), src, nbytes, cudaMemcpyDeviceToHost));
      hb.segments.push_back({std::move(p), nbytes});
    }
    bufs.push_back(std::move(hb));
  };

  for (int i = 0; i < cfg_.n_gdp; ++i) {
    push_dev(s.gdp_conv[i].p, s.gdp_conv[i].n);
    push_dev(s.gdp_ssm[i].p, s.gdp_ssm[i].n);
  }
  const size_t kv_bytes = (size_t)s.pos * kMl5KvRowBytes;
  const size_t idx_bytes = (size_t)s.pos * kMl5IdxRowBytes;
  for (int i = 0; i < cfg_.n_dsa; ++i) {
    push_dev(s.dsa_kv[i].p, kv_bytes);
    push_dev(s.dsa_idx_k[i].n > 0 ? s.dsa_idx_k[i].p : nullptr,
             s.dsa_idx_k[i].n > 0 ? idx_bytes : 0);
  }
  push_dev(s.h_last.p, s.h_last.n);
  if (mtp_on_) {
    push_dev(s.mtp_kv.p, (size_t)s.mtp_pos * kMl5KvRowBytes);
    push_dev(s.mtp_idx_k.p, (size_t)s.mtp_pos * kMl5IdxRowBytes);
  }
}

void Ml5Engine::load_image(Ml5Seq& s, const std::vector<HostImageBuffer>& bufs, int64_t pos,
                           bool h_valid, int64_t mtp_pos, int64_t keep_kv, int64_t keep_mtp) const {
  keep_kv = std::max<int64_t>(0, std::min({keep_kv, pos, s.pos}));
  keep_mtp = std::max<int64_t>(0, std::min({keep_mtp, mtp_pos, s.mtp_pos}));
  if (keep_kv == 0) {
    reset_seq(s);
  } else {
    s.gdp_snap_valid = false;
    s.verify_steps_recorded = 0;
  }
  ensure_kv_cap(s, std::max<int64_t>(pos, kKvBaseCap));
  if (mtp_on_) ensure_mtp_kv_cap(s, std::max<int64_t>(mtp_pos, kKvBaseCap));

  size_t bi = 0;
  auto pop_dev_tail = [&](void* dst, size_t skip_bytes, size_t total_bytes) {
    HIVE_CHECK(bi < bufs.size(), "ML5 SeqImage buffer underflow");
    const auto& hb = bufs[bi++];
    if (total_bytes == 0 || skip_bytes >= total_bytes) return;
    HIVE_CHECK(hb.size() >= total_bytes, "ML5 SeqImage buffer size mismatch");
    size_t pos_b = 0;
    for (const auto& sg : hb.segments) {
      if (pos_b >= total_bytes) break;
      const size_t seg_end = std::min(pos_b + sg.n, total_bytes);
      if (seg_end > skip_bytes) {
        const size_t seg_start = std::max(pos_b, skip_bytes);
        const size_t c = seg_end - seg_start;
        CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + seg_start,
                                   sg.data.get() + (seg_start - pos_b),
                                   c, cudaMemcpyHostToDevice, stream_));
      }
      pos_b += sg.n;
    }
  };
  for (int i = 0; i < cfg_.n_gdp; ++i) {
    pop_dev_tail(s.gdp_conv[i].p, 0, s.gdp_conv[i].n);
    pop_dev_tail(s.gdp_ssm[i].p, 0, s.gdp_ssm[i].n);
  }
  const size_t kv_skip = (size_t)keep_kv * kMl5KvRowBytes;
  const size_t kv_bytes = (size_t)pos * kMl5KvRowBytes;
  const size_t idx_skip = (size_t)keep_kv * kMl5IdxRowBytes;
  const size_t idx_bytes = (size_t)pos * kMl5IdxRowBytes;
  for (int i = 0; i < cfg_.n_dsa; ++i) {
    pop_dev_tail(s.dsa_kv[i].p, kv_skip, kv_bytes);
    pop_dev_tail(s.dsa_idx_k[i].n > 0 ? s.dsa_idx_k[i].p : nullptr,
                 s.dsa_idx_k[i].n > 0 ? idx_skip : 0,
                 s.dsa_idx_k[i].n > 0 ? idx_bytes : 0);
  }
  pop_dev_tail(s.h_last.p, 0, s.h_last.n);
  if (mtp_on_ && bi + 2 <= bufs.size()) {
    pop_dev_tail(s.mtp_kv.p, (size_t)keep_mtp * kMl5KvRowBytes, (size_t)mtp_pos * kMl5KvRowBytes);
    pop_dev_tail(s.mtp_idx_k.p, (size_t)keep_mtp * kMl5IdxRowBytes, (size_t)mtp_pos * kMl5IdxRowBytes);
  }
  s.pos = pos;
  s.mtp_pos = mtp_pos;
  s.h_last_valid = h_valid;
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Ml5Engine::run_router(const MoeDenseW& moe, const bf16* x, int M, float* out_f32,
                           cudaStream_t st, float* f32_scratch) {
  if (moe.gate_w_bf16) {
    ml5_router_gemm_bf16_f32(x, moe.gate_w_bf16, M, cfg_.num_experts, cfg_.dim, out_f32, st);
  } else {
    ml5_router_gemm_f32(x, moe.gate_w, M, cfg_.num_experts, cfg_.dim, out_f32, st, f32_scratch);
  }
}

void Ml5Engine::embed_tokens(const int32_t* ids_host, int M, bf16* out_dev) {
  if (model_.tok_emb_on_gpu()) {
    std::memcpy(ids_pin_, ids_host, (size_t)M * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(ids_dev_.p, ids_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(ids_dev_.p), M, cfg_.dim, out_dev, stream_);
  } else {
    const bf16* tbl = model_.tok_embeddings_host();
    std::vector<bf16> host((size_t)M * cfg_.dim);
    for (int m = 0; m < M; ++m) {
      const int32_t id = std::clamp(ids_host[m], 0, cfg_.vocab_size - 1);
      std::memcpy(host.data() + (size_t)m * cfg_.dim, tbl + (size_t)id * cfg_.dim, (size_t)cfg_.dim * sizeof(bf16));
    }
    CUDA_CHECK(cudaMemcpyAsync(out_dev, host.data(), host.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }
}

void Ml5Engine::run_block_single(Ml5Seq& seq, const Ml5BlockW& b, int M, int64_t pos0,
                                 const int64_t* pos0_d, int T_stride, bool pre_read_done,
                                 const Ml5BlockW* next_blk, bool is_last_block, bool record_verify_snaps) {
  const int D = cfg_.dim;
  const int S = cfg_.num_residuals;
  bf16* streams = static_cast<bf16*>(streams_d_.p);
  bf16* normed = static_cast<bf16*>(normed_d_.p);
  bf16* shortcut = static_cast<bf16*>(shortcut_d_.p);
  bf16* mixer_out = static_cast<bf16*>(mixer_out_d_.p);
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);

  // 1. Read mixer input (and MoE shortcut input) unless already fused into the previous block's wide write.
  if (!pre_read_done) {
    ml5_wide_read_rmsnorm(streams, b.attn_conn.read_logit, b.attn_norm, cfg_.norm_eps, M, D, S, normed, stream_);
    if (b.spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1) {
      ml5_wide_read_rmsnorm(streams, b.moe.shortcut_read_logit, b.moe.shortcut_pre_norm, cfg_.norm_eps,
                            M, D, S, shortcut, stream_);
    }
  }

  // Shortcut MoE parallel overlap (Branch B depends ONLY on `shortcut`, independent of Mixer + Shared Experts):
  //   - Nano (100% resident GPU-Direct, M <= 32): fork moe_side_stream_ (CUDA-Graph capturable!).
  //   - Nano prefill (M > 32, BF16 trunk + GPU-Direct prefill MoE): overlap Shortcut MoE with GDP/DSA mixer + shared FFN.
  //   - Flash (hybrid CPU+GPU, M <= 32): launch router + down_proj + CPU workers BEFORE Mixer starts!
  static const bool prefill_moe_overlap = [] {
    const char* v = getenv("HIVE_ML5_PREFILL_MOE_OVERLAP");
    return !(v && *v && atoi(v) == 0);
  }();
  const bool need_sparse_blk = (b.spec.mixer == MixerKind::DSA) && (T_stride > cfg_.dsa_topk);
  const int idx_tile_m = (M > 512 && T_stride > 4096) ? 512 : M;
  if (b.spec.mixer == MixerKind::DSA && b.dsa.has_indexer && need_sparse_blk && !pos0_d) {
    ensure_scratch(idx_scores_d_, (size_t)idx_tile_m * (size_t)T_stride * sizeof(float));
  }
  const bool sc_moe_dec = moe_overlap_on_ && b.spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1 && M <= 32;
  const bool sc_moe_pre = prefill_moe_overlap && moe_overlap_on_ && b.spec.ffn == FfnKind::MoE &&
                          cfg_.shortcut_moe_pos1 && M > 32 && M <= 4096 && experts_.mx_direct_on();
  const bool gpu_side_overlap = (sc_moe_dec && experts_.mx_direct_on()) || sc_moe_pre;
  const bool cpu_side_overlap = sc_moe_dec && !experts_.all_resident() && !pos0_d;
  Ml5Experts::ShortcutPending sc_pend{};

  bf16* side_deq = nullptr;
  size_t side_deq_elems = 0;
  if (sc_moe_pre && (b.moe.down_proj.is_mxfp8 || b.moe.up_proj.is_mxfp8)) {
    const size_t need_elems = std::max((size_t)b.moe.down_proj.N * (size_t)b.moe.down_proj.K,
                                       (size_t)b.moe.up_proj.N * (size_t)b.moe.up_proj.K);
    if (side_linear_deq_elems_ < need_elems) {
      ensure_scratch(side_linear_deq_d_, need_elems * sizeof(bf16));
      side_linear_deq_elems_ = need_elems;
    }
    side_deq = static_cast<bf16*>(side_linear_deq_d_.p);
    side_deq_elems = side_linear_deq_elems_;
  }

  static const bool prof_prefill = [] {
    const char* v = getenv("HIVE_ML5_PROF_PREFILL");
    return v && *v && atoi(v) != 0;
  }();
  const bool do_prof = prof_prefill && M >= 1024 && !pos0_d;
  double t_prof0 = 0.0, t_prof1 = 0.0, t_prof2 = 0.0;
  if (do_prof) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    t_prof0 = hive::mono_ms();
  }

  auto dispatch_router_down = [&](const MoeDenseW& moe, const bf16* xin, int rows,
                                  bf16* d_scr, size_t d_elems, float* r_scr, cudaStream_t st) {
    if (!ml5_router_gate_down_fused(moe, xin, rows, cfg_.num_experts, cfg_.expert_latent_dim, D,
                                    cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                                    static_cast<float*>(moe_router_logits_d_.p),
                                    static_cast<int32_t*>(moe_ids_d_.p),
                                    static_cast<float*>(moe_w_d_.p),
                                    static_cast<bf16*>(moe_latent_d_.p), st)) {
      run_router(moe, xin, rows, static_cast<float*>(moe_router_logits_d_.p), st, r_scr);
      ml5_router_sigmoid_topk(static_cast<const float*>(moe_router_logits_d_.p), moe.router_biases,
                              rows, cfg_.num_experts, cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                              static_cast<int32_t*>(moe_ids_d_.p), static_cast<float*>(moe_w_d_.p), st);
      ml5_linear(moe.down_proj, xin, rows, static_cast<bf16*>(moe_latent_d_.p), nullptr, d_scr, d_elems, st);
    }
  };

  if (gpu_side_overlap) {
    CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(moe_side_stream_, ev_moe_fork_, 0));
    dispatch_router_down(b.moe, shortcut, M, side_deq, side_deq_elems, nullptr, moe_side_stream_);
    experts_.run_layer(b.spec.moe_idx, M,
                       static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                       static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), moe_side_stream_);
    latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                       b.moe.latent_norm, cfg_.norm_eps, M, cfg_.expert_latent_dim,
                       static_cast<bf16*>(moe_latent_norm_d_.p), moe_side_stream_);
    ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), M,
               static_cast<bf16*>(routed_out_d_.p), nullptr, side_deq, side_deq_elems, moe_side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_moe_join_, moe_side_stream_));
  } else if (cpu_side_overlap) {
    dispatch_router_down(b.moe, shortcut, M, deq, linear_deq_elems_, nullptr, stream_);
    sc_pend = experts_.begin_shortcut_layer(b.spec.moe_idx, M,
                                            static_cast<const int32_t*>(moe_ids_d_.p),
                                            static_cast<const float*>(moe_w_d_.p),
                                            static_cast<const bf16*>(moe_latent_d_.p), stream_);
  }

  // 2. Run mixer (GDP linear attention or DSA sparse MQA)
  if (b.spec.mixer == MixerKind::GDP) {
    const int gi = b.spec.gdp_idx;
    const int conv_dim = cfg_.gdp_conv_dim();
    const int out_dim = cfg_.gdp_out_dim();
    const int qkv_stride = conv_dim + out_dim;
    bf16* qkvg = static_cast<bf16*>(gdp_qkv_gate_d_.p);
    bf16* db = static_cast<bf16*>(gdp_decay_beta_d_.p);
    bf16* core = static_cast<bf16*>(gdp_core_d_.p);
    bf16* gnorm = static_cast<bf16*>(gdp_normed_d_.p);

    ml5_linear(b.gdp.wqkv_gate, normed, M, qkvg, nullptr, deq, linear_deq_elems_, stream_);
    ml5_linear(b.gdp.w_decay_beta, normed, M, db, nullptr, deq, linear_deq_elems_, stream_);

    // Zero-copy strided GDP: mixed_qkv at qkvg[0..conv_dim), gate at qkvg[conv_dim..qkv_stride)
    bf16* conv_snap = (record_verify_snaps && gi < (int)seq.gdp_conv_snap.size())
                          ? static_cast<bf16*>(seq.gdp_conv_snap[gi].p)
                          : nullptr;
    float* ssm_snap = (record_verify_snaps && gi < (int)seq.gdp_ssm_snap.size())
                          ? static_cast<float*>(seq.gdp_ssm_snap[gi].p)
                          : nullptr;
    ml5_gdp_conv1d_silu(qkvg, b.gdp.conv1d, static_cast<bf16*>(seq.gdp_conv[gi].p),
                        M, conv_dim, qkv_stride, cfg_.gdp_conv_kernel, stream_, conv_snap);
    ml5_gdp_recur(qkvg, qkv_stride, db, b.gdp.A_log, b.gdp.dt_bias,
                  cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                  static_cast<float*>(seq.gdp_ssm[gi].p), core,
                  M, cfg_.gdp_n_v_heads, cfg_.gdp_num_householder,
                  cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_, ssm_snap);
    ml5_gdp_o_norm(core, qkvg + conv_dim, qkv_stride, b.gdp.o_norm, cfg_.norm_eps,
                   M, cfg_.gdp_n_v_heads, cfg_.gdp_v_head_dim, gnorm, stream_);
    ml5_linear(b.gdp.wo, gnorm, M, mixer_out, nullptr, deq, linear_deq_elems_, stream_);
  } else {
    const int di = b.spec.dsa_idx;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int qkv_stride = q_dim + 2 * cfg_.head_dim;
    bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
    bf16* attn_out = static_cast<bf16*>(dsa_attn_d_.p);

    ml5_linear(b.dsa.qkv, normed, M, qkv, nullptr, deq, linear_deq_elems_, stream_);

    const int32_t* topk_ptr = nullptr;
    const bool need_sparse = (T_stride > cfg_.dsa_topk);
    if (b.dsa.has_indexer) {
      // Rows with (pos0 + m) < dsa_topk have <= dsa_topk visible keys, so every MQA kernel runs dense causal
      // attention and never reads topk_idx for those rows. Only compute indexer Q + scores + top-K on rem_m rows.
      const int skip_m = (!pos0_d && need_sparse)
                             ? (int)std::max<int64_t>(0, std::min<int64_t>(M, (int64_t)cfg_.dsa_topk - pos0))
                             : 0;
      const int rem_m = need_sparse ? (M - skip_m) : 0;
      if (rem_m > 0) {
        ml5_layernorm(normed + (size_t)skip_m * D, b.dsa.idx.q_in_norm_w, b.dsa.idx.q_in_norm_b, cfg_.dsa_norm_eps,
                      rem_m, D, static_cast<bf16*>(idx_q_in_d_.p), stream_);
        ml5_linear(b.dsa.idx.wq_b, static_cast<const bf16*>(idx_q_in_d_.p), rem_m,
                   static_cast<bf16*>(idx_q_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      }
      const bf16* w_idx_ptr = nullptr;
      int k_str = 128;
      int w_str = cfg_.dsa_n_heads;
      if (b.dsa.idx.wk_wproj.w != nullptr) {
        k_str = b.dsa.idx.wk_wproj.N;
        w_str = k_str;
        ml5_linear(b.dsa.idx.wk_wproj, normed, M, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        w_idx_ptr = static_cast<const bf16*>(idx_k_d_.p) + 128;
      } else {
        ml5_linear(b.dsa.idx.wk, normed, M, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        if (rem_m > 0) {
          ml5_linear(b.dsa.idx.weights_proj, normed + (size_t)skip_m * D, rem_m,
                     static_cast<bf16*>(idx_w_d_.p) + (size_t)skip_m * w_str, nullptr, deq, linear_deq_elems_, stream_);
        }
        w_idx_ptr = static_cast<const bf16*>(idx_w_d_.p);
      }
      ml5_dsa_write_kv_and_idx(qkv, q_dim, M, pos0, pos0_d, static_cast<uint8_t*>(seq.dsa_kv[di].p),
                               static_cast<const bf16*>(idx_k_d_.p), k_str,
                               b.dsa.idx.k_norm_w, b.dsa.idx.k_norm_b, cfg_.dsa_norm_eps,
                               static_cast<uint8_t*>(seq.dsa_idx_k[di].p), stream_);
      if (rem_m > 0) {
        if (rem_m > 512 && T_stride > 4096 && !pos0_d) {
          for (int m0 = 0; m0 < rem_m; m0 += 512) {
            const int cm = std::min(512, rem_m - m0);
            ml5_dsa_indexer_topk(
                static_cast<const bf16*>(idx_q_d_.p) + (size_t)m0 * cfg_.dsa_n_heads * 128,
                w_idx_ptr + (size_t)(skip_m + m0) * w_str,
                static_cast<const uint8_t*>(seq.dsa_idx_k[di].p),
                cm, cfg_.dsa_n_heads, pos0 + skip_m + m0, nullptr, T_stride, cfg_.dsa_topk,
                static_cast<float*>(idx_scores_d_.p),
                static_cast<int32_t*>(topk_idx_d_.p) + (size_t)(skip_m + m0) * cfg_.dsa_topk, stream_,
                topk_ws_d_.p, topk_ws_d_.n,
                static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                w_str);
          }
        } else {
          if (!pos0_d) ensure_scratch(idx_scores_d_, (size_t)rem_m * (size_t)T_stride * sizeof(float));
          ml5_dsa_indexer_topk(static_cast<const bf16*>(idx_q_d_.p),
                               w_idx_ptr + (size_t)skip_m * w_str,
                               static_cast<const uint8_t*>(seq.dsa_idx_k[di].p),
                               rem_m, cfg_.dsa_n_heads, pos0 + skip_m, pos0_d, T_stride, cfg_.dsa_topk,
                               static_cast<float*>(idx_scores_d_.p),
                               static_cast<int32_t*>(topk_idx_d_.p) + (size_t)skip_m * cfg_.dsa_topk, stream_,
                               topk_ws_d_.p, topk_ws_d_.n,
                               static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                               w_str);
        }
        topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
      }
    } else {
      ml5_dsa_write_kv_fp8(qkv, q_dim, M, pos0, pos0_d, static_cast<uint8_t*>(seq.dsa_kv[di].p), stream_);
      if (b.spec.use_sparse && need_sparse) {
        topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
      }
    }

    const float scale = 1.0f / sqrtf((float)cfg_.head_dim);
    float* sk_buf = (M <= 8) ? static_cast<float*>(splitk_scratch_d_.p) : nullptr;
    ml5_dsa_sparse_mqa(qkv, qkv_stride, static_cast<const uint8_t*>(seq.dsa_kv[di].p),
                       topk_ptr, cfg_.dsa_topk, M, cfg_.n_heads, pos0, pos0_d, scale,
                       attn_out, sk_buf, stream_);
    ml5_linear(b.dsa.wo, attn_out, M, mixer_out, nullptr, deq, linear_deq_elems_, stream_);
  }

  if (do_prof) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    t_prof1 = hive::mono_ms();
  }

  auto write_and_read_next = [&](const bf16* u1, const bf16* u2, const WideConnW& conn) {
    if (next_blk) {
      const bool next_sc = (next_blk->spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
      ml5_wide_write_read_rmsnorm(
          streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget,
          next_blk->attn_conn.read_logit, next_blk->attn_norm, normed,
          next_sc ? next_blk->moe.shortcut_read_logit : nullptr,
          next_sc ? next_blk->moe.shortcut_pre_norm : nullptr,
          next_sc ? shortcut : nullptr,
          cfg_.norm_eps, M, D, S, stream_);
    } else if (is_last_block) {
      ml5_wide_write_read_rmsnorm(
          streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget,
          model_.readout_logit(), model_.final_norm(), normed,
          nullptr, nullptr, nullptr,
          cfg_.norm_eps, M, D, S, stream_);
    } else {
      ml5_wide_write(streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget, M, D, S, stream_);
    }
  };

  // 3. Fused mixer wide-write + FFN read (or next-block read if no FFN)
  if (b.spec.ffn == FfnKind::None) {
    write_and_read_next(mixer_out, nullptr, b.attn_conn);
    return;
  }

  bf16* ffn_in = static_cast<bf16*>(ffn_in_d_.p);
  ml5_wide_write_read_rmsnorm(streams, mixer_out, nullptr,
                              b.attn_conn.write_logit, b.attn_conn.retention_logit, cfg_.max_forget,
                              b.ffn_conn.read_logit, b.ffn_norm, ffn_in,
                              nullptr, nullptr, nullptr,
                              cfg_.norm_eps, M, D, S, stream_);

  // 4. Optional FFN (Dense ClampedReLU^2 or Shortcut Latent MoE) + fused wide-write into next block / readout
  if (b.spec.ffn == FfnKind::Dense) {
    bf16* mid = static_cast<bf16*>(dense_mid_d_.p);
    bf16* ffn_out = static_cast<bf16*>(ffn_out_d_.p);
    ml5_linear(b.dense_ffn.w1, ffn_in, M, mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2_linear(b.dense_ffn.w2, mid, M, cfg_.clamp_scale, ffn_out, deq, linear_deq_elems_, stream_);
    write_and_read_next(ffn_out, nullptr, b.ffn_conn);
  } else {
    bf16* sh_mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(b.moe.shared_w1, ffn_in, M, sh_mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2_linear(b.moe.shared_w2, sh_mid, M, cfg_.clamp_scale,
                             static_cast<bf16*>(shared_out_d_.p), deq, linear_deq_elems_, stream_);

    if (gpu_side_overlap) {
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
    } else if (sc_pend.active) {
      experts_.finish_shortcut_layer(sc_pend, static_cast<const bf16*>(moe_latent_d_.p),
                                     static_cast<float*>(moe_acc_f32_d_.p), stream_);
      latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                         b.moe.latent_norm, cfg_.norm_eps, M, cfg_.expert_latent_dim,
                         static_cast<bf16*>(moe_latent_norm_d_.p), stream_);
      ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), M,
                 static_cast<bf16*>(routed_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    } else {
      const bf16* routed_in = cfg_.shortcut_moe_pos1 ? shortcut : ffn_in;
      float* r_scratch = (M > 8 && linear_deq_d_.n >= (size_t)M * D * sizeof(float))
                             ? static_cast<float*>(linear_deq_d_.p)
                             : nullptr;
      dispatch_router_down(b.moe, routed_in, M, deq, linear_deq_elems_, r_scratch, stream_);
      experts_.run_layer(b.spec.moe_idx, M,
                         static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                         static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), stream_);
      latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                         b.moe.latent_norm, cfg_.norm_eps, M, cfg_.expert_latent_dim,
                         static_cast<bf16*>(moe_latent_norm_d_.p), stream_);
      ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), M,
                 static_cast<bf16*>(routed_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    }

    write_and_read_next(static_cast<const bf16*>(routed_out_d_.p),
                        static_cast<const bf16*>(shared_out_d_.p), b.ffn_conn);
    if (do_prof) {
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      t_prof2 = hive::mono_ms();
      if (b.spec.moe_idx == 0 || b.spec.mixer == MixerKind::DSA) {
        fprintf(stderr, "[ml5-prof] M=%d T=%d blk=%s(moe=%d) mixer=%.2fms ffn+join=%.2fms overlap=%d\n",
                M, T_stride, b.spec.mixer == MixerKind::DSA ? "DSA" : "GDP", b.spec.moe_idx,
                t_prof1 - t_prof0, t_prof2 - t_prof1, gpu_side_overlap ? 1 : 0);
      }
    }
  }
}

void Ml5Engine::run_block_batch(std::vector<Ml5Seq*>& seqs, const Ml5BlockW& b, int B, int T_max,
                                bool pre_read_done, const Ml5BlockW* next_blk, bool is_last_block) {
  const int D = cfg_.dim;
  const int S = cfg_.num_residuals;
  bf16* streams = static_cast<bf16*>(streams_d_.p);
  bf16* normed = static_cast<bf16*>(normed_d_.p);
  bf16* shortcut = static_cast<bf16*>(shortcut_d_.p);
  bf16* mixer_out = static_cast<bf16*>(mixer_out_d_.p);
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);

  if (!pre_read_done) {
    ml5_wide_read_rmsnorm(streams, b.attn_conn.read_logit, b.attn_norm, cfg_.norm_eps, B, D, S, normed, stream_);
    if (b.spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1) {
      ml5_wide_read_rmsnorm(streams, b.moe.shortcut_read_logit, b.moe.shortcut_pre_norm, cfg_.norm_eps,
                            B, D, S, shortcut, stream_);
    }
  }

  const bool sc_moe = moe_overlap_on_ && b.spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1 && B <= 8;
  const bool gpu_side_overlap = sc_moe && experts_.mx_direct_on();
  const bool cpu_side_overlap = sc_moe && !experts_.all_resident();
  Ml5Experts::ShortcutPending sc_pend{};

  auto dispatch_router_down = [&](const MoeDenseW& moe, const bf16* xin,
                                  bf16* d_scr, size_t d_elems, cudaStream_t st) {
    if (!ml5_router_gate_down_fused(moe, xin, B, cfg_.num_experts, cfg_.expert_latent_dim, D,
                                    cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                                    static_cast<float*>(moe_router_logits_d_.p),
                                    static_cast<int32_t*>(moe_ids_d_.p),
                                    static_cast<float*>(moe_w_d_.p),
                                    static_cast<bf16*>(moe_latent_d_.p), st)) {
      run_router(moe, xin, B, static_cast<float*>(moe_router_logits_d_.p), st);
      ml5_router_sigmoid_topk(static_cast<const float*>(moe_router_logits_d_.p), moe.router_biases,
                              B, cfg_.num_experts, cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                              static_cast<int32_t*>(moe_ids_d_.p), static_cast<float*>(moe_w_d_.p), st);
      ml5_linear(moe.down_proj, xin, B, static_cast<bf16*>(moe_latent_d_.p), nullptr, d_scr, d_elems, st);
    }
  };

  if (gpu_side_overlap) {
    CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(moe_side_stream_, ev_moe_fork_, 0));
    dispatch_router_down(b.moe, shortcut, nullptr, 0, moe_side_stream_);
    experts_.run_layer(b.spec.moe_idx, B,
                       static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                       static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), moe_side_stream_);
    latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                       b.moe.latent_norm, cfg_.norm_eps, B, cfg_.expert_latent_dim,
                       static_cast<bf16*>(moe_latent_norm_d_.p), moe_side_stream_);
    ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), B,
               static_cast<bf16*>(routed_out_d_.p), nullptr, nullptr, 0, moe_side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_moe_join_, moe_side_stream_));
  } else if (cpu_side_overlap) {
    dispatch_router_down(b.moe, shortcut, deq, linear_deq_elems_, stream_);
    sc_pend = experts_.begin_shortcut_layer(b.spec.moe_idx, B,
                                            static_cast<const int32_t*>(moe_ids_d_.p),
                                            static_cast<const float*>(moe_w_d_.p),
                                            static_cast<const bf16*>(moe_latent_d_.p), stream_);
  }

  if (b.spec.mixer == MixerKind::GDP) {
    const int gi = b.spec.gdp_idx;
    const int conv_dim = cfg_.gdp_conv_dim();
    const int out_dim = cfg_.gdp_out_dim();
    const int qkv_stride = conv_dim + out_dim;
    bf16* qkvg = static_cast<bf16*>(gdp_qkv_gate_d_.p);
    bf16* db = static_cast<bf16*>(gdp_decay_beta_d_.p);
    bf16* core = static_cast<bf16*>(gdp_core_d_.p);
    bf16* gnorm = static_cast<bf16*>(gdp_normed_d_.p);

    ml5_linear(b.gdp.wqkv_gate, normed, B, qkvg, nullptr, deq, linear_deq_elems_, stream_);
    ml5_linear(b.gdp.w_decay_beta, normed, B, db, nullptr, deq, linear_deq_elems_, stream_);

    bf16* const* conv_ptrs_d = static_cast<bf16* const*>(batch_conv_d_.p) + (size_t)gi * B;
    float* const* ssm_ptrs_d = static_cast<float* const*>(batch_ssm_d_.p) + (size_t)gi * B;
    ml5_gdp_conv1d_silu_batch(qkvg, b.gdp.conv1d, conv_ptrs_d,
                              B, conv_dim, qkv_stride, cfg_.gdp_conv_kernel, stream_);
    ml5_gdp_recur_batch(qkvg, qkv_stride, db, b.gdp.A_log, b.gdp.dt_bias,
                        cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                        ssm_ptrs_d, core,
                        B, cfg_.gdp_n_v_heads, cfg_.gdp_num_householder,
                        cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
    ml5_gdp_o_norm(core, qkvg + conv_dim, qkv_stride, b.gdp.o_norm, cfg_.norm_eps,
                   B, cfg_.gdp_n_v_heads, cfg_.gdp_v_head_dim, gnorm, stream_);
    ml5_linear(b.gdp.wo, gnorm, B, mixer_out, nullptr, deq, linear_deq_elems_, stream_);
  } else {
    const int di = b.spec.dsa_idx;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int qkv_stride = q_dim + 2 * cfg_.head_dim;
    bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
    bf16* attn_out = static_cast<bf16*>(dsa_attn_d_.p);

    uint8_t* const* kv_ptrs_d = static_cast<uint8_t* const*>(batch_kv_d_.p) + (size_t)di * B;
    uint8_t* const* idx_ptrs_d = static_cast<uint8_t* const*>(batch_idx_d_.p) + (size_t)di * B;

    ml5_linear(b.dsa.qkv, normed, B, qkv, nullptr, deq, linear_deq_elems_, stream_);

    const int32_t* topk_ptr = nullptr;
    const bool need_sparse = (T_max > cfg_.dsa_topk);
    if (b.dsa.has_indexer) {
      if (need_sparse) {
        ml5_layernorm(normed, b.dsa.idx.q_in_norm_w, b.dsa.idx.q_in_norm_b, cfg_.dsa_norm_eps,
                      B, D, static_cast<bf16*>(idx_q_in_d_.p), stream_);
        ml5_linear(b.dsa.idx.wq_b, static_cast<const bf16*>(idx_q_in_d_.p), B,
                   static_cast<bf16*>(idx_q_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      }
      const bf16* w_idx_ptr = nullptr;
      int k_str = 128;
      int w_str = cfg_.dsa_n_heads;
      if (b.dsa.idx.wk_wproj.w != nullptr) {
        k_str = b.dsa.idx.wk_wproj.N;
        w_str = k_str;
        ml5_linear(b.dsa.idx.wk_wproj, normed, B, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        w_idx_ptr = static_cast<const bf16*>(idx_k_d_.p) + 128;
      } else {
        ml5_linear(b.dsa.idx.wk, normed, B, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        if (need_sparse) {
          ml5_linear(b.dsa.idx.weights_proj, normed, B, static_cast<bf16*>(idx_w_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        }
        w_idx_ptr = static_cast<const bf16*>(idx_w_d_.p);
      }
      ml5_dsa_write_kv_and_idx_batch(qkv, q_dim, B, static_cast<const int64_t*>(batch_pos_d_.p),
                                     kv_ptrs_d, static_cast<const bf16*>(idx_k_d_.p), k_str,
                                     b.dsa.idx.k_norm_w, b.dsa.idx.k_norm_b, cfg_.dsa_norm_eps,
                                     idx_ptrs_d, stream_);
      if (need_sparse) {
        ensure_scratch(idx_scores_d_, (size_t)B * (size_t)T_max * sizeof(float));
        ml5_dsa_indexer_topk_batch(static_cast<const bf16*>(idx_q_d_.p), w_idx_ptr,
                                   idx_ptrs_d,
                                   static_cast<const int64_t*>(batch_pos_d_.p),
                                   B, cfg_.dsa_n_heads, T_max, cfg_.dsa_topk,
                                   static_cast<float*>(idx_scores_d_.p), static_cast<int32_t*>(topk_idx_d_.p), stream_,
                                   topk_ws_d_.p, topk_ws_d_.n,
                                   static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                                   w_str);
        topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
      }
    } else {
      ml5_dsa_write_kv_fp8_batch(qkv, q_dim, B, static_cast<const int64_t*>(batch_pos_d_.p),
                                 kv_ptrs_d, stream_);
      if (b.spec.use_sparse && T_max > cfg_.dsa_topk) {
        topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
      }
    }

    const float scale = 1.0f / sqrtf((float)cfg_.head_dim);
    float* sk_buf = (B <= 8) ? static_cast<float*>(splitk_scratch_d_.p) : nullptr;
    ml5_dsa_sparse_mqa_batch(qkv, qkv_stride, kv_ptrs_d,
                             static_cast<const int64_t*>(batch_pos_d_.p), topk_ptr, cfg_.dsa_topk,
                             B, cfg_.n_heads, scale, attn_out, stream_, sk_buf, T_max);
    ml5_linear(b.dsa.wo, attn_out, B, mixer_out, nullptr, deq, linear_deq_elems_, stream_);
  }

  auto write_and_read_next = [&](const bf16* u1, const bf16* u2, const WideConnW& conn) {
    if (next_blk) {
      const bool next_sc = (next_blk->spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
      ml5_wide_write_read_rmsnorm(
          streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget,
          next_blk->attn_conn.read_logit, next_blk->attn_norm, normed,
          next_sc ? next_blk->moe.shortcut_read_logit : nullptr,
          next_sc ? next_blk->moe.shortcut_pre_norm : nullptr,
          next_sc ? shortcut : nullptr,
          cfg_.norm_eps, B, D, S, stream_);
    } else if (is_last_block) {
      ml5_wide_write_read_rmsnorm(
          streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget,
          model_.readout_logit(), model_.final_norm(), normed,
          nullptr, nullptr, nullptr,
          cfg_.norm_eps, B, D, S, stream_);
    } else {
      ml5_wide_write(streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget, B, D, S, stream_);
    }
  };

  if (b.spec.ffn == FfnKind::None) {
    write_and_read_next(mixer_out, nullptr, b.attn_conn);
    return;
  }

  bf16* ffn_in = static_cast<bf16*>(ffn_in_d_.p);
  ml5_wide_write_read_rmsnorm(streams, mixer_out, nullptr,
                              b.attn_conn.write_logit, b.attn_conn.retention_logit, cfg_.max_forget,
                              b.ffn_conn.read_logit, b.ffn_norm, ffn_in,
                              nullptr, nullptr, nullptr,
                              cfg_.norm_eps, B, D, S, stream_);

  if (b.spec.ffn == FfnKind::Dense) {
    bf16* mid = static_cast<bf16*>(dense_mid_d_.p);
    bf16* ffn_out = static_cast<bf16*>(ffn_out_d_.p);
    ml5_linear(b.dense_ffn.w1, ffn_in, B, mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2_linear(b.dense_ffn.w2, mid, B, cfg_.clamp_scale, ffn_out, deq, linear_deq_elems_, stream_);
    write_and_read_next(ffn_out, nullptr, b.ffn_conn);
  } else {
    bf16* sh_mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(b.moe.shared_w1, ffn_in, B, sh_mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2_linear(b.moe.shared_w2, sh_mid, B, cfg_.clamp_scale,
                             static_cast<bf16*>(shared_out_d_.p), deq, linear_deq_elems_, stream_);

    if (gpu_side_overlap) {
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
    } else if (sc_pend.active) {
      experts_.finish_shortcut_layer(sc_pend, static_cast<const bf16*>(moe_latent_d_.p),
                                     static_cast<float*>(moe_acc_f32_d_.p), stream_);
      latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                         b.moe.latent_norm, cfg_.norm_eps, B, cfg_.expert_latent_dim,
                         static_cast<bf16*>(moe_latent_norm_d_.p), stream_);
      ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), B,
                 static_cast<bf16*>(routed_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    } else {
      const bf16* routed_in = cfg_.shortcut_moe_pos1 ? shortcut : ffn_in;
      dispatch_router_down(b.moe, routed_in, deq, linear_deq_elems_, stream_);
      experts_.run_layer(b.spec.moe_idx, B,
                         static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                         static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), stream_);
      latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                         b.moe.latent_norm, cfg_.norm_eps, B, cfg_.expert_latent_dim,
                         static_cast<bf16*>(moe_latent_norm_d_.p), stream_);
      ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), B,
                 static_cast<bf16*>(routed_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    }

    write_and_read_next(static_cast<const bf16*>(routed_out_d_.p),
                        static_cast<const bf16*>(shared_out_d_.p), b.ffn_conn);
  }
}

void Ml5Engine::run_block_verify_multi(const std::vector<Ml5VerifyPart>& parts, const std::vector<int>& row_off,
                                       const Ml5BlockW& b, int R, bool pre_read_done,
                                       const Ml5BlockW* next_blk, bool is_last_block,
                                       bool use_batched_dsa, int T_arg) {
  const int D = cfg_.dim;
  const int S = cfg_.num_residuals;
  const int np = (int)parts.size();
  bf16* streams = static_cast<bf16*>(streams_d_.p);
  bf16* normed = static_cast<bf16*>(normed_d_.p);
  bf16* shortcut = static_cast<bf16*>(shortcut_d_.p);
  bf16* mixer_out = static_cast<bf16*>(mixer_out_d_.p);
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);

  if (!pre_read_done) {
    ml5_wide_read_rmsnorm(streams, b.attn_conn.read_logit, b.attn_norm, cfg_.norm_eps, R, D, S, normed, stream_);
    if (b.spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1) {
      ml5_wide_read_rmsnorm(streams, b.moe.shortcut_read_logit, b.moe.shortcut_pre_norm, cfg_.norm_eps,
                            R, D, S, shortcut, stream_);
    }
  }

  const bool sc_base = moe_overlap_on_ && b.spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1;
  const bool gpu_side_overlap = sc_base && experts_.mx_direct_on() && R <= 32;
  const bool cpu_side_overlap = sc_base && !experts_.all_resident() && R <= 32;
  Ml5Experts::ShortcutPending sc_pend{};

  auto dispatch_router_down = [&](const MoeDenseW& moe, const bf16* xin,
                                  bf16* d_scr, size_t d_elems, float* r_scr, cudaStream_t st) {
    if (!ml5_router_gate_down_fused(moe, xin, R, cfg_.num_experts, cfg_.expert_latent_dim, D,
                                    cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                                    static_cast<float*>(moe_router_logits_d_.p),
                                    static_cast<int32_t*>(moe_ids_d_.p),
                                    static_cast<float*>(moe_w_d_.p),
                                    static_cast<bf16*>(moe_latent_d_.p), st)) {
      run_router(moe, xin, R, static_cast<float*>(moe_router_logits_d_.p), st, r_scr);
      ml5_router_sigmoid_topk(static_cast<const float*>(moe_router_logits_d_.p), moe.router_biases,
                              R, cfg_.num_experts, cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                              static_cast<int32_t*>(moe_ids_d_.p), static_cast<float*>(moe_w_d_.p), st);
      ml5_linear(moe.down_proj, xin, R, static_cast<bf16*>(moe_latent_d_.p), nullptr, d_scr, d_elems, st);
    }
  };

  if (gpu_side_overlap) {
    CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(moe_side_stream_, ev_moe_fork_, 0));
    dispatch_router_down(b.moe, shortcut, nullptr, 0, nullptr, moe_side_stream_);
    experts_.run_layer(b.spec.moe_idx, R,
                       static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                       static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), moe_side_stream_);
    latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                       b.moe.latent_norm, cfg_.norm_eps, R, cfg_.expert_latent_dim,
                       static_cast<bf16*>(moe_latent_norm_d_.p), moe_side_stream_);
    ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), R,
               static_cast<bf16*>(routed_out_d_.p), nullptr, nullptr, 0, moe_side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_moe_join_, moe_side_stream_));
  } else if (cpu_side_overlap) {
    dispatch_router_down(b.moe, shortcut, deq, linear_deq_elems_, nullptr, stream_);
    sc_pend = experts_.begin_shortcut_layer(b.spec.moe_idx, R,
                                            static_cast<const int32_t*>(moe_ids_d_.p),
                                            static_cast<const float*>(moe_w_d_.p),
                                            static_cast<const bf16*>(moe_latent_d_.p), stream_);
  }

  if (b.spec.mixer == MixerKind::GDP) {
    const int gi = b.spec.gdp_idx;
    const int conv_dim = cfg_.gdp_conv_dim();
    const int out_dim = cfg_.gdp_out_dim();
    const int qkv_stride = conv_dim + out_dim;
    const int db_stride = cfg_.gdp_n_v_heads * (1 + cfg_.gdp_num_householder);
    bf16* qkvg = static_cast<bf16*>(gdp_qkv_gate_d_.p);
    bf16* db = static_cast<bf16*>(gdp_decay_beta_d_.p);
    bf16* core = static_cast<bf16*>(gdp_core_d_.p);
    bf16* gnorm = static_cast<bf16*>(gdp_normed_d_.p);

    ml5_linear(b.gdp.wqkv_gate, normed, R, qkvg, nullptr, deq, linear_deq_elems_, stream_);
    ml5_linear(b.gdp.w_decay_beta, normed, R, db, nullptr, deq, linear_deq_elems_, stream_);

    if (cfg_.gdp_conv_kernel == 4 && np <= max_batch_) {
      bf16* const* conv_ptrs_d = static_cast<bf16* const*>(batch_conv_d_.p) + (size_t)gi * np;
      bf16* const* conv_snap_d = static_cast<bf16* const*>(batch_conv_snap_d_.p) + (size_t)gi * np;
      float* const* ssm_ptrs_d = static_cast<float* const*>(batch_ssm_d_.p) + (size_t)gi * np;
      float* const* ssm_snap_d = static_cast<float* const*>(batch_ssm_snap_d_.p) + (size_t)gi * np;
      ml5_gdp_conv1d_silu_multi(qkvg, b.gdp.conv1d, conv_ptrs_d, conv_snap_d,
                                static_cast<const int32_t*>(batch_row_off_d_.p),
                                static_cast<const int32_t*>(batch_row_m_d_.p),
                                np, conv_dim, qkv_stride, cfg_.gdp_conv_kernel, stream_);
      ml5_gdp_recur_multi(qkvg, qkv_stride, db, b.gdp.A_log, b.gdp.dt_bias,
                          cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                          ssm_ptrs_d, ssm_snap_d,
                          static_cast<const int32_t*>(batch_row_off_d_.p),
                          static_cast<const int32_t*>(batch_row_m_d_.p),
                          core, np, cfg_.gdp_n_v_heads, cfg_.gdp_num_householder,
                          cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_);
    } else {
      for (int s = 0; s < np; ++s) {
        Ml5Seq& seq = *parts[s].seq;
        const int m = parts[s].M;
        const int r0 = row_off[s];
        bf16* conv_snap = (seq.gdp_snap_valid && gi < (int)seq.gdp_conv_snap.size())
                              ? static_cast<bf16*>(seq.gdp_conv_snap[gi].p)
                              : nullptr;
        float* ssm_snap = (seq.gdp_snap_valid && gi < (int)seq.gdp_ssm_snap.size())
                              ? static_cast<float*>(seq.gdp_ssm_snap[gi].p)
                              : nullptr;
        ml5_gdp_conv1d_silu(qkvg + (size_t)r0 * qkv_stride, b.gdp.conv1d, static_cast<bf16*>(seq.gdp_conv[gi].p),
                            m, conv_dim, qkv_stride, cfg_.gdp_conv_kernel, stream_, conv_snap);
        ml5_gdp_recur(qkvg + (size_t)r0 * qkv_stride, qkv_stride, db + (size_t)r0 * db_stride,
                      b.gdp.A_log, b.gdp.dt_bias,
                      cfg_.gdp_has_decay_lower_bound, cfg_.gdp_decay_lower_bound,
                      static_cast<float*>(seq.gdp_ssm[gi].p), core + (size_t)r0 * out_dim,
                      m, cfg_.gdp_n_v_heads, cfg_.gdp_num_householder,
                      cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, stream_, ssm_snap);
      }
    }
    ml5_gdp_o_norm(core, qkvg + conv_dim, qkv_stride, b.gdp.o_norm, cfg_.norm_eps,
                   R, cfg_.gdp_n_v_heads, cfg_.gdp_v_head_dim, gnorm, stream_);
    ml5_linear(b.gdp.wo, gnorm, R, mixer_out, nullptr, deq, linear_deq_elems_, stream_);
  } else {
    const int di = b.spec.dsa_idx;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int qkv_stride = q_dim + 2 * cfg_.head_dim;
    bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
    bf16* attn_out = static_cast<bf16*>(dsa_attn_d_.p);

    ml5_linear(b.dsa.qkv, normed, R, qkv, nullptr, deq, linear_deq_elems_, stream_);
    bool any_need_sparse = false;
    if (use_batched_dsa) {
      any_need_sparse = (T_arg > cfg_.dsa_topk);
    } else {
      for (int s = 0; s < np; ++s) {
        if (parts[s].seq->pos + parts[s].M > cfg_.dsa_topk) { any_need_sparse = true; break; }
      }
    }
    const bf16* w_idx_ptr = nullptr;
    int k_str = 128;
    int w_str = cfg_.dsa_n_heads;
    if (b.dsa.has_indexer) {
      if (any_need_sparse) {
        ml5_layernorm(normed, b.dsa.idx.q_in_norm_w, b.dsa.idx.q_in_norm_b, cfg_.dsa_norm_eps,
                      R, D, static_cast<bf16*>(idx_q_in_d_.p), stream_);
        ml5_linear(b.dsa.idx.wq_b, static_cast<const bf16*>(idx_q_in_d_.p), R,
                   static_cast<bf16*>(idx_q_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      }
      if (b.dsa.idx.wk_wproj.w != nullptr) {
        k_str = b.dsa.idx.wk_wproj.N;
        w_str = k_str;
        ml5_linear(b.dsa.idx.wk_wproj, normed, R, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        w_idx_ptr = static_cast<const bf16*>(idx_k_d_.p) + 128;
      } else {
        ml5_linear(b.dsa.idx.wk, normed, R, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        if (any_need_sparse) {
          ml5_linear(b.dsa.idx.weights_proj, normed, R, static_cast<bf16*>(idx_w_d_.p), nullptr, deq, linear_deq_elems_, stream_);
        }
        w_idx_ptr = static_cast<const bf16*>(idx_w_d_.p);
      }
    }

    const float scale = 1.0f / sqrtf((float)cfg_.head_dim);
    if (use_batched_dsa) {
      uint8_t* const* kv_ptrs_d = static_cast<uint8_t* const*>(batch_kv_d_.p) + (size_t)di * R;
      uint8_t* const* idx_ptrs_d = static_cast<uint8_t* const*>(batch_idx_d_.p) + (size_t)di * R;
      const int64_t* pos_d = static_cast<const int64_t*>(batch_pos_d_.p);
      const int32_t* topk_ptr = nullptr;
      const bool need_sparse = (T_arg > cfg_.dsa_topk);
      if (b.dsa.has_indexer) {
        ml5_dsa_write_kv_and_idx_batch(qkv, q_dim, R, pos_d, kv_ptrs_d,
                                       static_cast<const bf16*>(idx_k_d_.p), k_str,
                                       b.dsa.idx.k_norm_w, b.dsa.idx.k_norm_b, cfg_.dsa_norm_eps,
                                       idx_ptrs_d, stream_);
        if (need_sparse) {
          ml5_dsa_indexer_topk_batch(static_cast<const bf16*>(idx_q_d_.p),
                                     w_idx_ptr,
                                     idx_ptrs_d, pos_d,
                                     R, cfg_.dsa_n_heads, T_arg, cfg_.dsa_topk,
                                     static_cast<float*>(idx_scores_d_.p),
                                     static_cast<int32_t*>(topk_idx_d_.p), stream_,
                                     topk_ws_d_.p, topk_ws_d_.n,
                                     static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                                     w_str);
          topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
        }
      } else {
        ml5_dsa_write_kv_fp8_batch(qkv, q_dim, R, pos_d, kv_ptrs_d, stream_);
        if (b.spec.use_sparse && need_sparse) {
          topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
        }
      }
      float* sk_buf = (R <= 32) ? static_cast<float*>(splitk_scratch_d_.p) : nullptr;
      ml5_dsa_sparse_mqa_batch(qkv, qkv_stride, kv_ptrs_d, pos_d, topk_ptr, cfg_.dsa_topk,
                               R, cfg_.n_heads, scale, attn_out, stream_, sk_buf, T_arg);
    } else {
      for (int s = 0; s < np; ++s) {
        Ml5Seq& seq = *parts[s].seq;
        const int m = parts[s].M;
        const int r0 = row_off[s];
        const int64_t pos0 = seq.pos;
        const int T_stride = (int)(pos0 + m);
        const int32_t* topk_ptr = nullptr;
        const bool need_sparse = (T_stride > cfg_.dsa_topk);
        if (b.dsa.has_indexer) {
          ml5_dsa_write_kv_and_idx(qkv + (size_t)r0 * qkv_stride, q_dim, m, pos0, nullptr,
                                   static_cast<uint8_t*>(seq.dsa_kv[di].p),
                                   static_cast<const bf16*>(idx_k_d_.p) + (size_t)r0 * k_str, k_str,
                                   b.dsa.idx.k_norm_w, b.dsa.idx.k_norm_b, cfg_.dsa_norm_eps,
                                   static_cast<uint8_t*>(seq.dsa_idx_k[di].p), stream_);
          if (need_sparse) {
            ensure_scratch(idx_scores_d_, (size_t)m * (size_t)T_stride * sizeof(float));
            ml5_dsa_indexer_topk(static_cast<const bf16*>(idx_q_d_.p) + (size_t)r0 * cfg_.dsa_n_heads * 128,
                                 w_idx_ptr + (size_t)r0 * w_str,
                                 static_cast<const uint8_t*>(seq.dsa_idx_k[di].p),
                                 m, cfg_.dsa_n_heads, pos0, nullptr, T_stride, cfg_.dsa_topk,
                                 static_cast<float*>(idx_scores_d_.p),
                                 static_cast<int32_t*>(topk_idx_d_.p) + (size_t)r0 * cfg_.dsa_topk, stream_,
                                 topk_ws_d_.p, topk_ws_d_.n,
                                 static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                                 w_str);
            topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p) + (size_t)r0 * cfg_.dsa_topk;
          }
        } else {
          ml5_dsa_write_kv_fp8(qkv + (size_t)r0 * qkv_stride, q_dim, m, pos0, nullptr,
                               static_cast<uint8_t*>(seq.dsa_kv[di].p), stream_);
          if (b.spec.use_sparse && need_sparse) {
            topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p) + (size_t)r0 * cfg_.dsa_topk;
          }
        }
        float* sk_buf = (m <= 8) ? static_cast<float*>(splitk_scratch_d_.p) : nullptr;
        ml5_dsa_sparse_mqa(qkv + (size_t)r0 * qkv_stride, qkv_stride,
                           static_cast<const uint8_t*>(seq.dsa_kv[di].p),
                           topk_ptr, cfg_.dsa_topk, m, cfg_.n_heads, pos0, nullptr, scale,
                           attn_out + (size_t)r0 * q_dim, sk_buf, stream_);
      }
    }
    ml5_linear(b.dsa.wo, attn_out, R, mixer_out, nullptr, deq, linear_deq_elems_, stream_);
  }

  auto write_and_read_next = [&](const bf16* u1, const bf16* u2, const WideConnW& conn) {
    if (next_blk) {
      const bool next_sc = (next_blk->spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
      ml5_wide_write_read_rmsnorm(
          streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget,
          next_blk->attn_conn.read_logit, next_blk->attn_norm, normed,
          next_sc ? next_blk->moe.shortcut_read_logit : nullptr,
          next_sc ? next_blk->moe.shortcut_pre_norm : nullptr,
          next_sc ? shortcut : nullptr,
          cfg_.norm_eps, R, D, S, stream_);
    } else if (is_last_block) {
      ml5_wide_write_read_rmsnorm(
          streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget,
          model_.readout_logit(), model_.final_norm(), normed,
          nullptr, nullptr, nullptr,
          cfg_.norm_eps, R, D, S, stream_);
    } else {
      ml5_wide_write(streams, u1, u2, conn.write_logit, conn.retention_logit, cfg_.max_forget, R, D, S, stream_);
    }
  };

  if (b.spec.ffn == FfnKind::None) {
    write_and_read_next(mixer_out, nullptr, b.attn_conn);
    return;
  }

  bf16* ffn_in = static_cast<bf16*>(ffn_in_d_.p);
  ml5_wide_write_read_rmsnorm(streams, mixer_out, nullptr,
                              b.attn_conn.write_logit, b.attn_conn.retention_logit, cfg_.max_forget,
                              b.ffn_conn.read_logit, b.ffn_norm, ffn_in,
                              nullptr, nullptr, nullptr,
                              cfg_.norm_eps, R, D, S, stream_);

  if (b.spec.ffn == FfnKind::Dense) {
    bf16* mid = static_cast<bf16*>(dense_mid_d_.p);
    bf16* ffn_out = static_cast<bf16*>(ffn_out_d_.p);
    ml5_linear(b.dense_ffn.w1, ffn_in, R, mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2_linear(b.dense_ffn.w2, mid, R, cfg_.clamp_scale, ffn_out, deq, linear_deq_elems_, stream_);
    write_and_read_next(ffn_out, nullptr, b.ffn_conn);
  } else {
    bf16* sh_mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(b.moe.shared_w1, ffn_in, R, sh_mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2_linear(b.moe.shared_w2, sh_mid, R, cfg_.clamp_scale,
                             static_cast<bf16*>(shared_out_d_.p), deq, linear_deq_elems_, stream_);

    if (gpu_side_overlap) {
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
    } else if (sc_pend.active) {
      experts_.finish_shortcut_layer(sc_pend, static_cast<const bf16*>(moe_latent_d_.p),
                                     static_cast<float*>(moe_acc_f32_d_.p), stream_);
      latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                         b.moe.latent_norm, cfg_.norm_eps, R, cfg_.expert_latent_dim,
                         static_cast<bf16*>(moe_latent_norm_d_.p), stream_);
      ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), R,
                 static_cast<bf16*>(routed_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    } else {
      const bf16* routed_in = cfg_.shortcut_moe_pos1 ? shortcut : ffn_in;
      float* r_scratch = (R > 8 && linear_deq_d_.n >= (size_t)R * D * sizeof(float))
                             ? static_cast<float*>(linear_deq_d_.p)
                             : nullptr;
      dispatch_router_down(b.moe, routed_in, deq, linear_deq_elems_, r_scratch, stream_);
      experts_.run_layer(b.spec.moe_idx, R,
                         static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                         static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), stream_);
      latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                         b.moe.latent_norm, cfg_.norm_eps, R, cfg_.expert_latent_dim,
                         static_cast<bf16*>(moe_latent_norm_d_.p), stream_);
      ml5_linear(b.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), R,
                 static_cast<bf16*>(routed_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    }

    write_and_read_next(static_cast<const bf16*>(routed_out_d_.p),
                        static_cast<const bf16*>(shared_out_d_.p), b.ffn_conn);
  }
}

void Ml5Engine::compute_lm_head(const bf16* h_normed, int rows) {
  static const bool fast_int8_head = !(getenv("HIVE_ML5_FAST_INT8_HEAD") && strcmp(getenv("HIVE_ML5_FAST_INT8_HEAD"), "0") == 0);
  if (model_.has_lm_head_q()) {
    const int V = cfg_.vocab_size, D = cfg_.dim;
    float* out = static_cast<float*>(logits_dev_.p);
    const bool ok_fast = fast_int8_head && (D % 256) == 0 &&
                         ((reinterpret_cast<uintptr_t>(model_.lm_head_q()) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(h_normed) & 15u) == 0);
    for (int r0 = 0; r0 < rows; r0 += 64) {
      const int rc = std::min(64, rows - r0);
      if (ok_fast) {
        ml5_gemv_int8_head(model_.lm_head_q(), model_.lm_head_s(), V, D,
                           h_normed + (size_t)r0 * D, rc, out + (size_t)r0 * V, stream_);
      } else {
        hive::qwen::fn_gemv8(model_.lm_head_q(), model_.lm_head_s(), 2, 128,
                             V, D, h_normed + (size_t)r0 * D, D, rc, nullptr, V, stream_,
                             out + (size_t)r0 * V);
      }
    }
    return;
  }
  static const bool use_fn_head = !(getenv("HIVE_ML5_FN_GEMV_TC") && strcmp(getenv("HIVE_ML5_FN_GEMV_TC"), "0") == 0);
  if (use_fn_head && rows == 1 && (cfg_.dim % 32) == 0 &&
      ((reinterpret_cast<uintptr_t>(model_.lm_head()) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(h_normed) & 15u) == 0)) {
    hive::qwen::fn_gemv_tc(model_.lm_head(), cfg_.vocab_size, cfg_.dim, h_normed, cfg_.dim, 1,
                           nullptr, cfg_.vocab_size, static_cast<float*>(logits_dev_.p), stream_);
    return;
  }
  auto& blas = engine_blas(stream_);
  blas.gemm_bf16_f32out(h_normed, model_.lm_head(), static_cast<float*>(logits_dev_.p), rows, cfg_.vocab_size, cfg_.dim);
}

int Ml5Engine::compute_draft_head(const bf16* h_normed, int rows, float* out_f32) {
  if (model_.has_draft_head_q4() && rows <= 64 &&
      ((reinterpret_cast<uintptr_t>(h_normed) & 15u) == 0)) {
    const int Vd = model_.draft_vocab_size();
    ml5_gemv_fp4_head(model_.draft_head_q4(), model_.draft_head_s4(),
                      Vd, cfg_.dim, h_normed, rows, out_f32, stream_);
    return Vd;
  }
  static const bool fast_int8_head = !(getenv("HIVE_ML5_FAST_INT8_HEAD") && strcmp(getenv("HIVE_ML5_FAST_INT8_HEAD"), "0") == 0);
  if (model_.has_draft_head() && rows <= 64 &&
      ((reinterpret_cast<uintptr_t>(h_normed) & 15u) == 0)) {
    const int Vd = model_.draft_vocab_size();
    if (fast_int8_head && (cfg_.dim % 256) == 0 &&
        ((reinterpret_cast<uintptr_t>(model_.draft_head_q()) & 15u) == 0)) {
      ml5_gemv_int8_head(model_.draft_head_q(), model_.draft_head_s(), Vd, cfg_.dim, h_normed, rows, out_f32, stream_);
    } else {
      hive::qwen::fn_gemv8(model_.draft_head_q(), model_.draft_head_s(), 2, 128,
                           Vd, cfg_.dim, h_normed, cfg_.dim, rows, nullptr, Vd, stream_, out_f32);
    }
    return Vd;
  }
  if (out_f32 == static_cast<float*>(logits_dev_.p)) {
    compute_lm_head(h_normed, rows);
  } else if (model_.has_lm_head_q()) {
    const int V = cfg_.vocab_size, D = cfg_.dim;
    const bool ok_fast = fast_int8_head && (D % 256) == 0 &&
                         ((reinterpret_cast<uintptr_t>(model_.lm_head_q()) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(h_normed) & 15u) == 0);
    for (int r0 = 0; r0 < rows; r0 += 64) {
      const int rc = std::min(64, rows - r0);
      if (ok_fast) {
        ml5_gemv_int8_head(model_.lm_head_q(), model_.lm_head_s(), V, D,
                           h_normed + (size_t)r0 * D, rc, out_f32 + (size_t)r0 * V, stream_);
      } else {
        hive::qwen::fn_gemv8(model_.lm_head_q(), model_.lm_head_s(), 2, 128,
                             V, D, h_normed + (size_t)r0 * D, D, rc, nullptr, V, stream_,
                             out_f32 + (size_t)r0 * V);
      }
    }
  } else {
    auto& blas = engine_blas(stream_);
    blas.gemm_bf16_f32out(h_normed, model_.lm_head(), out_f32, rows, cfg_.vocab_size, cfg_.dim);
  }
  return cfg_.vocab_size;
}

int32_t Ml5Engine::forward(Ml5Seq& seq, const int32_t* ids_host, int M,
                           const std::vector<Ml5ImagePatch>* images,
                           bool compute_logits, bool all_logits,
                           const std::function<void()>& layer_yield,
                           bool sync_argmax) {
  HIVE_CHECK(M > 0 && M <= max_chunk_, "Ml5Engine::forward invalid chunk size M=" + std::to_string(M));
  mtp_chain_seq_ = nullptr;
  ensure_kv_cap(seq, seq.pos + M);
  const int64_t pos0 = seq.pos;
  const auto& blks = model_.blocks();
  const int nb = (int)blks.size();

  const bool record_verify_snaps = all_logits && seq.gdp_snap_valid && M <= Ml5Seq::kMaxVerifySteps &&
                                   (int)seq.gdp_conv_snap.size() == cfg_.n_gdp;
  if (record_verify_snaps) seq.verify_steps_recorded = M;

  // Session-independent Zero-Sync CUDA Graph fast path for single-seq decode & MTP verify (M <= 8, all-resident GPU-Direct).
  // All per-sequence pointers indirect through persistent device tables -> zero recaptures across session swaps or KV grows!
  const bool can_graph = decode_graph_on_ && experts_.mx_direct_on() && model_.tok_emb_on_gpu() &&
                         M <= 8 && (!images || images->empty()) && !layer_yield && nb > 0 &&
                         cfg_.gdp_conv_kernel == 4;
  if (can_graph) {
    const int T_bucket = (pos0 + M <= cfg_.dsa_topk)
                             ? 0
                             : (int)(((pos0 + M + 2047) / 2048) * 2048);
    const int T_arg = (T_bucket > 0) ? T_bucket : cfg_.dsa_topk;
    if (T_bucket > 0) {
      ensure_scratch(idx_scores_d_, (size_t)M * (size_t)T_bucket * sizeof(float));
    }
    if (compute_logits && all_logits) {
      ensure_scratch(logits_dev_, (size_t)M * cfg_.vocab_size * sizeof(float));
    }
    std::memcpy(ids_pin_, ids_host, (size_t)M * sizeof(int32_t));
    for (int j = 0; j < M; ++j) {
      batch_pos_pin_[j] = pos0 + j;
      batch_h_snap_pin_[j] = (record_verify_snaps && seq.h_verify_snap.p)
                                 ? (static_cast<bf16*>(seq.h_verify_snap.p) + (size_t)j * cfg_.dim)
                                 : nullptr;
    }
    batch_h_last_pin_[0] = static_cast<bf16*>(seq.h_last.p);
    batch_h_last_row_pin_[0] = M - 1;
    batch_row_off_pin_[0] = 0;
    batch_row_m_pin_[0] = M;
    for (int gi = 0; gi < cfg_.n_gdp; ++gi) {
      batch_conv_pin_[gi] = static_cast<bf16*>(seq.gdp_conv[gi].p);
      batch_ssm_pin_[gi] = static_cast<float*>(seq.gdp_ssm[gi].p);
      batch_conv_snap_pin_[gi] = (record_verify_snaps && seq.gdp_snap_valid && gi < (int)seq.gdp_conv_snap.size())
                                     ? static_cast<bf16*>(seq.gdp_conv_snap[gi].p)
                                     : nullptr;
      batch_ssm_snap_pin_[gi] = (record_verify_snaps && seq.gdp_snap_valid && gi < (int)seq.gdp_ssm_snap.size())
                                    ? static_cast<float*>(seq.gdp_ssm_snap[gi].p)
                                    : nullptr;
    }
    for (int di = 0; di < cfg_.n_dsa; ++di) {
      uint8_t* kv_p = static_cast<uint8_t*>(seq.dsa_kv[di].p);
      uint8_t* ik_p = (seq.dsa_idx_k[di].n > 0) ? static_cast<uint8_t*>(seq.dsa_idx_k[di].p) : nullptr;
      for (int j = 0; j < M; ++j) {
        batch_kv_pin_[(size_t)di * M + j] = kv_p;
        batch_idx_pin_[(size_t)di * M + j] = ik_p;
      }
    }

    CUDA_CHECK(cudaMemcpyAsync(ids_dev_.p, ids_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_pos_d_.p, batch_pos_pin_, (size_t)M * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_h_last_d_.p, batch_h_last_pin_, sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_h_last_row_d_.p, batch_h_last_row_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (record_verify_snaps) {
      CUDA_CHECK(cudaMemcpyAsync(batch_h_snap_d_.p, batch_h_snap_pin_, (size_t)M * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    }
    if (cfg_.n_gdp > 0) {
      CUDA_CHECK(cudaMemcpyAsync(batch_row_off_d_.p, batch_row_off_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_row_m_d_.p, batch_row_m_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_conv_d_.p, batch_conv_pin_, (size_t)cfg_.n_gdp * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_ssm_d_.p, batch_ssm_pin_, (size_t)cfg_.n_gdp * sizeof(float*), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_conv_snap_d_.p, batch_conv_snap_pin_, (size_t)cfg_.n_gdp * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_ssm_snap_d_.p, batch_ssm_snap_pin_, (size_t)cfg_.n_gdp * sizeof(float*), cudaMemcpyHostToDevice, stream_));
    }
    if (cfg_.n_dsa > 0) {
      CUDA_CHECK(cudaMemcpyAsync(batch_kv_d_.p, batch_kv_pin_, (size_t)cfg_.n_dsa * M * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_idx_d_.p, batch_idx_pin_, (size_t)cfg_.n_dsa * M * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    }

    int hit_idx = -1;
    for (int i = 0; i < (int)decode_graphs_.size(); ++i) {
      const auto& g = decode_graphs_[i];
      if (g.M == M && g.T_bucket == T_bucket && g.compute_logits == compute_logits &&
          g.all_logits == all_logits && g.record_snaps == record_verify_snaps &&
          g.sync_argmax == sync_argmax) {
        hit_idx = i;
        break;
      }
    }
    DecodeGraphEntry* hit = nullptr;
    if (hit_idx < 0) {
      if (decode_graphs_.size() >= 64) {
        auto& old = decode_graphs_.front();
        if (old.exec) cudaGraphExecDestroy(old.exec);
        if (old.graph) cudaGraphDestroy(old.graph);
        decode_graphs_.erase(decode_graphs_.begin());
      }
      std::vector<Ml5VerifyPart> p1(1);
      p1[0] = Ml5VerifyPart{&seq, ids_host, M};
      std::vector<int> roff1(1, 0);
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      bf16* emb = static_cast<bf16*>(emb_d_.p);
      ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(ids_dev_.p), M, cfg_.dim, emb, stream_);
      const bool sc0_g = (blks[0].spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
      ml5_wide_init_read_rmsnorm(
          emb, static_cast<bf16*>(streams_d_.p),
          blks[0].attn_conn.read_logit, blks[0].attn_norm, static_cast<bf16*>(normed_d_.p),
          sc0_g ? blks[0].moe.shortcut_read_logit : nullptr,
          sc0_g ? blks[0].moe.shortcut_pre_norm : nullptr,
          sc0_g ? static_cast<bf16*>(shortcut_d_.p) : nullptr,
          cfg_.norm_eps, M, cfg_.dim, cfg_.num_residuals, stream_);
      for (int i = 0; i < nb; ++i) {
        const Ml5BlockW* nxt = (i + 1 < nb) ? &blks[i + 1] : nullptr;
        run_block_verify_multi(p1, roff1, blks[i], M, true, nxt, i + 1 == nb, true, T_arg);
      }
      bf16* h_final = static_cast<bf16*>(normed_d_.p);
      if (record_verify_snaps) {
        ml5_scatter_rows_bf16(h_final, static_cast<bf16* const*>(batch_h_snap_d_.p), M, cfg_.dim, stream_);
      }
      ml5_scatter_indexed_rows_bf16(h_final, static_cast<const int32_t*>(batch_h_last_row_d_.p),
                                    static_cast<bf16* const*>(batch_h_last_d_.p), 1, cfg_.dim, stream_);
      if (compute_logits) {
        if (all_logits) {
          compute_lm_head(h_final, M);
          if (sync_argmax) {
            k::argmax_rows(static_cast<const float*>(logits_dev_.p) + (size_t)(M - 1) * cfg_.vocab_size,
                           1, cfg_.vocab_size, argmax_d_, stream_);
          }
        } else {
          compute_lm_head(h_final + (size_t)(M - 1) * cfg_.dim, 1);
          if (sync_argmax) {
            k::argmax_rows(static_cast<const float*>(logits_dev_.p), 1, cfg_.vocab_size, argmax_d_, stream_);
          }
        }
      }
      DecodeGraphEntry entry;
      entry.M = M;
      entry.T_bucket = T_bucket;
      entry.compute_logits = compute_logits;
      entry.all_logits = all_logits;
      entry.record_snaps = record_verify_snaps;
      entry.sync_argmax = sync_argmax;
      CUDA_CHECK(cudaStreamEndCapture(stream_, &entry.graph));
      CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
      decode_graphs_.push_back(entry);
      hit = &decode_graphs_.back();
      ++graph_captures_;
    } else {
      if (hit_idx + 1 < (int)decode_graphs_.size()) {
        DecodeGraphEntry e = decode_graphs_[hit_idx];
        decode_graphs_.erase(decode_graphs_.begin() + hit_idx);
        decode_graphs_.push_back(e);
      }
      hit = &decode_graphs_.back();
      ++graph_replays_;
    }
    const bool need_mtp_graph_sync = mtp_on_ && !all_logits && (pos0 + M - 1 > seq.mtp_pos);
    const bool prev_h_valid_g = seq.h_last_valid;
    if (need_mtp_graph_sync && pos0 > 0 && prev_h_valid_g) {
      CUDA_CHECK(cudaMemcpyAsync(mtp_x_d_.p, seq.h_last.p, (size_t)cfg_.dim * sizeof(bf16),
                                 cudaMemcpyDeviceToDevice, stream_));
    }
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream_));
    seq.pos = pos0 + M;
    seq.h_last_valid = true;
    if (need_mtp_graph_sync) {
      const bf16* emb = static_cast<const bf16*>(emb_d_.p);
      const bf16* h_final = static_cast<const bf16*>(normed_d_.p);
      if (pos0 == 0 && M > 1) {
        CUDA_CHECK(cudaMemcpyAsync(mtp_x_d_.p, h_final, (size_t)(M - 1) * cfg_.dim * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, stream_));
        run_mtp_kv_only(seq, emb + cfg_.dim, static_cast<const bf16*>(mtp_x_d_.p), M - 1, 0);
        seq.mtp_pos = M - 1;
      } else if (pos0 > 0 && prev_h_valid_g) {
        if (M > 1) {
          CUDA_CHECK(cudaMemcpyAsync(static_cast<bf16*>(mtp_x_d_.p) + cfg_.dim, h_final,
                                     (size_t)(M - 1) * cfg_.dim * sizeof(bf16),
                                     cudaMemcpyDeviceToDevice, stream_));
        }
        run_mtp_kv_only(seq, emb, static_cast<const bf16*>(mtp_x_d_.p), M, pos0 - 1);
        seq.mtp_pos = pos0 + M - 1;
      }
    }
    if (!compute_logits) {
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      return -1;
    }
    if (!sync_argmax) return -1;
    CUDA_CHECK(cudaMemcpyAsync(argmax_pin_, argmax_d_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return argmax_pin_[0];
  }

  const bool prev_h_valid = seq.h_last_valid;
  const bool need_mtp_sync = mtp_on_ && !all_logits && (pos0 + M - 1 > seq.mtp_pos);
  if (need_mtp_sync && pos0 > 0 && prev_h_valid) {
    CUDA_CHECK(cudaMemcpyAsync(mtp_x_d_.p, seq.h_last.p, (size_t)cfg_.dim * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream_));
  }

  bf16* emb = static_cast<bf16*>(emb_d_.p);
  embed_tokens(ids_host, M, emb);

  // Overwrite [IMG] token positions with Pixtral vision embeddings (keeping [IMG_BREAK] / [IMG_END] as text embeddings).
  if (images && !images->empty()) {
    for (const auto& img : *images) {
      if (!img.emb_dev) continue;
      const int mh = img.n_vit_h / cfg_.vis_spatial_merge_size;
      const int mw = img.n_vit_w / cfg_.vis_spatial_merge_size;
      int dst_tok = img.start;
      int src_idx = 0;
      for (int r = 0; r < mh; ++r) {
        if (dst_tok + mw <= M) {
          CUDA_CHECK(cudaMemcpyAsync(emb + (size_t)dst_tok * cfg_.dim,
                                     img.emb_dev + (size_t)src_idx * cfg_.dim,
                                     (size_t)mw * cfg_.dim * sizeof(bf16),
                                     cudaMemcpyDeviceToDevice, stream_));
        }
        src_idx += mw;
        dst_tok += mw + 1;
      }
    }
  }

  if (nb > 0) {
    const bool sc0 = (blks[0].spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
    ml5_wide_init_read_rmsnorm(
        emb, static_cast<bf16*>(streams_d_.p),
        blks[0].attn_conn.read_logit, blks[0].attn_norm, static_cast<bf16*>(normed_d_.p),
        sc0 ? blks[0].moe.shortcut_read_logit : nullptr,
        sc0 ? blks[0].moe.shortcut_pre_norm : nullptr,
        sc0 ? static_cast<bf16*>(shortcut_d_.p) : nullptr,
        cfg_.norm_eps, M, cfg_.dim, cfg_.num_residuals, stream_);
  } else {
    ml5_wide_init(emb, static_cast<bf16*>(streams_d_.p), M, cfg_.dim, cfg_.num_residuals, stream_);
  }

  const int T_stride = (int)(pos0 + M);
  for (int i = 0; i < nb; ++i) {
    const Ml5BlockW* nxt = (i + 1 < nb) ? &blks[i + 1] : nullptr;
    run_block_single(seq, blks[i], M, pos0, nullptr, T_stride, true, nxt, i + 1 == nb, record_verify_snaps);
    if (layer_yield) layer_yield();
  }

  seq.pos = pos0 + M;

  bf16* h_final = static_cast<bf16*>(normed_d_.p);
  if (nb == 0) {
    ml5_wide_read_rmsnorm(static_cast<const bf16*>(streams_d_.p), model_.readout_logit(),
                          model_.final_norm(), cfg_.norm_eps, M, cfg_.dim, cfg_.num_residuals, h_final, stream_);
  }

  if (record_verify_snaps && seq.h_verify_snap.p) {
    CUDA_CHECK(cudaMemcpyAsync(seq.h_verify_snap.p, h_final,
                               (size_t)M * cfg_.dim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
  }
  CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, h_final + (size_t)(M - 1) * cfg_.dim,
                             (size_t)cfg_.dim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
  seq.h_last_valid = true;

  if (compute_logits) {
    if (all_logits) {
      ensure_scratch(logits_dev_, (size_t)M * cfg_.vocab_size * sizeof(float));
      compute_lm_head(h_final, M);
      if (sync_argmax) {
        k::argmax_rows(static_cast<const float*>(logits_dev_.p) + (size_t)(M - 1) * cfg_.vocab_size, 1, cfg_.vocab_size, argmax_d_, stream_);
      }
    } else {
      compute_lm_head(h_final + (size_t)(M - 1) * cfg_.dim, 1);
      if (sync_argmax) {
        k::argmax_rows(static_cast<const float*>(logits_dev_.p), 1, cfg_.vocab_size, argmax_d_, stream_);
      }
    }
  }

  // Populate exact MTP DSA KV & indexer K rows for prompt / non-verify tokens (skips unused MTP attn/MoE).
  if (need_mtp_sync) {
    if (pos0 == 0 && M > 1) {
      CUDA_CHECK(cudaMemcpyAsync(mtp_x_d_.p, h_final, (size_t)(M - 1) * cfg_.dim * sizeof(bf16),
                                 cudaMemcpyDeviceToDevice, stream_));
      run_mtp_kv_only(seq, emb + cfg_.dim, static_cast<const bf16*>(mtp_x_d_.p), M - 1, 0);
      seq.mtp_pos = M - 1;
    } else if (pos0 > 0 && prev_h_valid) {
      if (M > 1) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<bf16*>(mtp_x_d_.p) + cfg_.dim, h_final,
                                   (size_t)(M - 1) * cfg_.dim * sizeof(bf16),
                                   cudaMemcpyDeviceToDevice, stream_));
      }
      run_mtp_kv_only(seq, emb, static_cast<const bf16*>(mtp_x_d_.p), M, pos0 - 1);
      seq.mtp_pos = pos0 + M - 1;
    }
  }

  if (!compute_logits) {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return -1;
  }
  if (!sync_argmax) return -1;
  CUDA_CHECK(cudaMemcpyAsync(argmax_pin_, argmax_d_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  return argmax_pin_[0];
}

void Ml5Engine::forward_batch(std::vector<Ml5Seq*>& seqs, const int32_t* ids_host) {
  const int B = (int)seqs.size();
  HIVE_CHECK(B > 0 && B <= max_batch_, "Ml5Engine::forward_batch invalid B");
  mtp_chain_seq_ = nullptr;
  if (B == 1) {
    forward(*seqs[0], ids_host, 1, nullptr, true, false, {}, false);
    return;
  }
  int64_t max_pos = 0;
  int n_need_mtp = 0;
  for (int i = 0; i < B; ++i) {
    ensure_kv_cap(*seqs[i], seqs[i]->pos + 1);
    batch_pos_pin_[i] = seqs[i]->pos;
    batch_h_last_pin_[i] = static_cast<bf16*>(seqs[i]->h_last.p);
    max_pos = std::max(max_pos, batch_pos_pin_[i]);
    if (mtp_on_ && seqs[i]->h_last_valid && seqs[i]->pos > 0 && seqs[i]->mtp_pos < seqs[i]->pos) {
      ensure_mtp_kv_cap(*seqs[i], seqs[i]->pos);
      ++n_need_mtp;
    }
  }
  const bool sync_mtp_all = mtp_on_ && (n_need_mtp == B);
  for (int gi = 0; gi < cfg_.n_gdp; ++gi) {
    for (int i = 0; i < B; ++i) {
      batch_conv_pin_[(size_t)gi * B + i] = static_cast<bf16*>(seqs[i]->gdp_conv[gi].p);
      batch_ssm_pin_[(size_t)gi * B + i] = static_cast<float*>(seqs[i]->gdp_ssm[gi].p);
    }
  }
  for (int di = 0; di < cfg_.n_dsa; ++di) {
    for (int i = 0; i < B; ++i) {
      batch_kv_pin_[(size_t)di * B + i] = static_cast<uint8_t*>(seqs[i]->dsa_kv[di].p);
      batch_idx_pin_[(size_t)di * B + i] =
          seqs[i]->dsa_idx_k[di].n > 0 ? static_cast<uint8_t*>(seqs[i]->dsa_idx_k[di].p) : nullptr;
    }
  }
  if (sync_mtp_all) {
    for (int i = 0; i < B; ++i) {
      batch_mtp_kv_pin_[i] = static_cast<uint8_t*>(seqs[i]->mtp_kv.p);
      batch_mtp_idx_pin_[i] = static_cast<uint8_t*>(seqs[i]->mtp_idx_k.p);
      batch_mtp_pos_pin_[i] = seqs[i]->pos - 1;
    }
    CUDA_CHECK(cudaMemcpyAsync(batch_mtp_kv_d_.p, batch_mtp_kv_pin_, (size_t)B * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_mtp_idx_d_.p, batch_mtp_idx_pin_, (size_t)B * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_mtp_pos_d_.p, batch_mtp_pos_pin_, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
  }
  CUDA_CHECK(cudaMemcpyAsync(batch_pos_d_.p, batch_pos_pin_, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(batch_h_last_d_.p, batch_h_last_pin_, (size_t)B * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
  if (cfg_.n_gdp > 0) {
    CUDA_CHECK(cudaMemcpyAsync(batch_conv_d_.p, batch_conv_pin_, (size_t)cfg_.n_gdp * B * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_ssm_d_.p, batch_ssm_pin_, (size_t)cfg_.n_gdp * B * sizeof(float*), cudaMemcpyHostToDevice, stream_));
  }
  if (cfg_.n_dsa > 0) {
    CUDA_CHECK(cudaMemcpyAsync(batch_kv_d_.p, batch_kv_pin_, (size_t)cfg_.n_dsa * B * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_idx_d_.p, batch_idx_pin_, (size_t)cfg_.n_dsa * B * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
  }
  const int T_max = (int)(max_pos + 1);
  const auto& blks = model_.blocks();
  const int nb = (int)blks.size();

  // Partial MTP KV sync (rare mixed step where only some sequences in the batch need MTP sync)
  if (mtp_on_ && n_need_mtp > 0 && !sync_mtp_all) {
    bf16* emb = static_cast<bf16*>(emb_d_.p);
    embed_tokens(ids_host, B, emb);
    for (int i = 0; i < B; ++i) {
      if (seqs[i]->h_last_valid && seqs[i]->pos > 0 && seqs[i]->mtp_pos < seqs[i]->pos) {
        run_mtp_kv_only(*seqs[i], emb + (size_t)i * cfg_.dim,
                        static_cast<const bf16*>(seqs[i]->h_last.p), 1, seqs[i]->pos - 1);
        seqs[i]->mtp_pos = seqs[i]->pos;
      }
    }
  }

  // Zero-Sync CUDA Graph fast path for batched 1-token decode (B=2..8, 100%-resident GPU-Direct).
  const bool can_batch_graph = decode_graph_on_ && experts_.mx_direct_on() && model_.tok_emb_on_gpu() &&
                               B >= 2 && B <= 8 && nb > 0;
  if (can_batch_graph) {
    const int T_bucket = (T_max <= cfg_.dsa_topk) ? 0 : (int)(((T_max + 2047) / 2048) * 2048);
    if (T_bucket > 0) ensure_scratch(idx_scores_d_, (size_t)B * (size_t)T_bucket * sizeof(float));
    ensure_scratch(logits_dev_, (size_t)B * cfg_.vocab_size * sizeof(float));
    std::memcpy(ids_pin_, ids_host, (size_t)B * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(ids_dev_.p, ids_pin_, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    int hit_idx = -1;
    for (int i = 0; i < (int)batch_graphs_.size(); ++i) {
      const auto& g = batch_graphs_[i];
      if (g.B == B && g.T_bucket == T_bucket && g.sync_mtp_all == sync_mtp_all) {
        hit_idx = i;
        break;
      }
    }
    BatchGraphEntry* hit = nullptr;
    if (hit_idx < 0) {
      if (batch_graphs_.size() >= 64) {
        auto& old = batch_graphs_.front();
        if (old.exec) cudaGraphExecDestroy(old.exec);
        if (old.graph) cudaGraphDestroy(old.graph);
        batch_graphs_.erase(batch_graphs_.begin());
      }
      const int T_arg = (T_bucket > 0) ? T_bucket : cfg_.dsa_topk;
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      bf16* emb = static_cast<bf16*>(emb_d_.p);
      ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(ids_dev_.p), B, cfg_.dim, emb, stream_);
      if (sync_mtp_all) run_mtp_kv_only_batch(emb, B);
      const bool sc0_b = (blks[0].spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
      ml5_wide_init_read_rmsnorm(
          emb, static_cast<bf16*>(streams_d_.p),
          blks[0].attn_conn.read_logit, blks[0].attn_norm, static_cast<bf16*>(normed_d_.p),
          sc0_b ? blks[0].moe.shortcut_read_logit : nullptr,
          sc0_b ? blks[0].moe.shortcut_pre_norm : nullptr,
          sc0_b ? static_cast<bf16*>(shortcut_d_.p) : nullptr,
          cfg_.norm_eps, B, cfg_.dim, cfg_.num_residuals, stream_);
      for (int i = 0; i < nb; ++i) {
        const Ml5BlockW* nxt = (i + 1 < nb) ? &blks[i + 1] : nullptr;
        run_block_batch(seqs, blks[i], B, T_arg, true, nxt, i + 1 == nb);
      }
      bf16* h_final = static_cast<bf16*>(normed_d_.p);
      ml5_scatter_rows_bf16(h_final, static_cast<bf16* const*>(batch_h_last_d_.p), B, cfg_.dim, stream_);
      compute_lm_head(h_final, B);

      BatchGraphEntry entry;
      entry.B = B;
      entry.T_bucket = T_bucket;
      entry.sync_mtp_all = sync_mtp_all;
      CUDA_CHECK(cudaStreamEndCapture(stream_, &entry.graph));
      CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
      batch_graphs_.push_back(entry);
      hit = &batch_graphs_.back();
      ++graph_captures_;
    } else {
      if (hit_idx + 1 < (int)batch_graphs_.size()) {
        BatchGraphEntry e = batch_graphs_[hit_idx];
        batch_graphs_.erase(batch_graphs_.begin() + hit_idx);
        batch_graphs_.push_back(e);
      }
      hit = &batch_graphs_.back();
      ++graph_replays_;
    }
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream_));
    for (int i = 0; i < B; ++i) {
      if (sync_mtp_all) seqs[i]->mtp_pos = seqs[i]->pos;
      seqs[i]->pos += 1;
      seqs[i]->h_last_valid = true;
    }
    return;
  }

  bf16* emb = static_cast<bf16*>(emb_d_.p);
  embed_tokens(ids_host, B, emb);
  if (sync_mtp_all) {
    run_mtp_kv_only_batch(emb, B);
    for (int i = 0; i < B; ++i) seqs[i]->mtp_pos = seqs[i]->pos;
  }
  if (nb > 0) {
    const bool sc0 = (blks[0].spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
    ml5_wide_init_read_rmsnorm(
        emb, static_cast<bf16*>(streams_d_.p),
        blks[0].attn_conn.read_logit, blks[0].attn_norm, static_cast<bf16*>(normed_d_.p),
        sc0 ? blks[0].moe.shortcut_read_logit : nullptr,
        sc0 ? blks[0].moe.shortcut_pre_norm : nullptr,
        sc0 ? static_cast<bf16*>(shortcut_d_.p) : nullptr,
        cfg_.norm_eps, B, cfg_.dim, cfg_.num_residuals, stream_);
  } else {
    ml5_wide_init(emb, static_cast<bf16*>(streams_d_.p), B, cfg_.dim, cfg_.num_residuals, stream_);
  }

  for (int i = 0; i < nb; ++i) {
    const Ml5BlockW* nxt = (i + 1 < nb) ? &blks[i + 1] : nullptr;
    run_block_batch(seqs, blks[i], B, T_max, true, nxt, i + 1 == nb);
  }
  for (int i = 0; i < B; ++i) seqs[i]->pos += 1;

  bf16* h_final = static_cast<bf16*>(normed_d_.p);
  if (nb == 0) {
    ml5_wide_read_rmsnorm(static_cast<const bf16*>(streams_d_.p), model_.readout_logit(),
                          model_.final_norm(), cfg_.norm_eps, B, cfg_.dim, cfg_.num_residuals, h_final, stream_);
  }
  ml5_scatter_rows_bf16(h_final, static_cast<bf16* const*>(batch_h_last_d_.p), B, cfg_.dim, stream_);
  for (int i = 0; i < B; ++i) seqs[i]->h_last_valid = true;
  ensure_scratch(logits_dev_, (size_t)B * cfg_.vocab_size * sizeof(float));
  compute_lm_head(h_final, B);
}

void Ml5Engine::forward_verify_multi(const std::vector<Ml5VerifyPart>& parts) {
  mtp_chain_seq_ = nullptr;
  HIVE_CHECK(!parts.empty(), "Ml5Engine::forward_verify_multi empty parts");
  if (parts.size() == 1) {
    save_gdp_snapshot(*parts[0].seq);
    forward(*parts[0].seq, parts[0].ids, parts[0].M, nullptr, true, true, {}, false);
    return;
  }
  const int np = (int)parts.size();
  std::vector<int> row_off(np);
  std::vector<int32_t> all_ids;
  int R = 0;
  int64_t T_max = 0;
  for (int s = 0; s < np; ++s) {
    HIVE_CHECK(parts[s].seq && parts[s].M > 0 && parts[s].M <= Ml5Seq::kMaxVerifySteps,
               "Ml5Engine::forward_verify_multi invalid part");
    save_gdp_snapshot(*parts[s].seq);
    ensure_kv_cap(*parts[s].seq, parts[s].seq->pos + parts[s].M);
    row_off[s] = R;
    R += parts[s].M;
    T_max = std::max(T_max, parts[s].seq->pos + parts[s].M);
    all_ids.insert(all_ids.end(), parts[s].ids, parts[s].ids + parts[s].M);
  }
  HIVE_CHECK(R <= max_chunk_, "Ml5Engine::forward_verify_multi R exceeds max_chunk");

  if (cfg_.n_gdp > 0 && np <= max_batch_) {
    for (int s = 0; s < np; ++s) {
      batch_row_off_pin_[s] = row_off[s];
      batch_row_m_pin_[s] = parts[s].M;
    }
    for (int gi = 0; gi < cfg_.n_gdp; ++gi) {
      for (int s = 0; s < np; ++s) {
        Ml5Seq& seq = *parts[s].seq;
        batch_conv_pin_[(size_t)gi * np + s] = static_cast<bf16*>(seq.gdp_conv[gi].p);
        batch_conv_snap_pin_[(size_t)gi * np + s] =
            (seq.gdp_snap_valid && gi < (int)seq.gdp_conv_snap.size())
                ? static_cast<bf16*>(seq.gdp_conv_snap[gi].p)
                : nullptr;
        batch_ssm_pin_[(size_t)gi * np + s] = static_cast<float*>(seq.gdp_ssm[gi].p);
        batch_ssm_snap_pin_[(size_t)gi * np + s] =
            (seq.gdp_snap_valid && gi < (int)seq.gdp_ssm_snap.size())
                ? static_cast<float*>(seq.gdp_ssm_snap[gi].p)
                : nullptr;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(batch_row_off_d_.p, batch_row_off_pin_, (size_t)np * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_row_m_d_.p, batch_row_m_pin_, (size_t)np * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_conv_d_.p, batch_conv_pin_, (size_t)cfg_.n_gdp * np * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_conv_snap_d_.p, batch_conv_snap_pin_, (size_t)cfg_.n_gdp * np * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_ssm_d_.p, batch_ssm_pin_, (size_t)cfg_.n_gdp * np * sizeof(float*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_ssm_snap_d_.p, batch_ssm_snap_pin_, (size_t)cfg_.n_gdp * np * sizeof(float*), cudaMemcpyHostToDevice, stream_));
  }

  static const bool verify_multi_graph_on = [] {
    const char* v = getenv("HIVE_ML5_VERIFY_MULTI_GRAPH");
    return !(v && *v && atoi(v) == 0);
  }();
  const auto& blks = model_.blocks();
  const int nb = (int)blks.size();
  const bool can_graph = verify_multi_graph_on && decode_graph_on_ && experts_.mx_direct_on() &&
                         model_.tok_emb_on_gpu() && nb > 0 && np <= max_batch_ && R <= 32 &&
                         cfg_.gdp_conv_kernel == 4;
  if (can_graph) {
    const int T_bucket = (T_max <= cfg_.dsa_topk)
                             ? 0
                             : (int)(((T_max + 2047) / 2048) * 2048);
    const int T_arg = (T_bucket > 0) ? T_bucket : cfg_.dsa_topk;
    if (T_bucket > 0) {
      ensure_scratch(idx_scores_d_, (size_t)R * (size_t)T_bucket * sizeof(float));
    }
    ensure_scratch(logits_dev_, (size_t)R * cfg_.vocab_size * sizeof(float));

    std::memcpy(ids_pin_, all_ids.data(), (size_t)R * sizeof(int32_t));
    for (int s = 0; s < np; ++s) {
      Ml5Seq& seq = *parts[s].seq;
      const int m = parts[s].M;
      const int r0 = row_off[s];
      batch_h_last_pin_[s] = static_cast<bf16*>(seq.h_last.p);
      batch_h_last_row_pin_[s] = r0 + m - 1;
      for (int j = 0; j < m; ++j) {
        const int r = r0 + j;
        batch_pos_pin_[r] = seq.pos + j;
        batch_h_snap_pin_[r] = seq.h_verify_snap.p
                                   ? (static_cast<bf16*>(seq.h_verify_snap.p) + (size_t)j * cfg_.dim)
                                   : nullptr;
      }
    }
    for (int di = 0; di < cfg_.n_dsa; ++di) {
      for (int s = 0; s < np; ++s) {
        Ml5Seq& seq = *parts[s].seq;
        const int m = parts[s].M;
        const int r0 = row_off[s];
        uint8_t* kv_p = static_cast<uint8_t*>(seq.dsa_kv[di].p);
        uint8_t* ik_p = static_cast<uint8_t*>(seq.dsa_idx_k[di].p);
        for (int j = 0; j < m; ++j) {
          batch_kv_pin_[(size_t)di * R + (r0 + j)] = kv_p;
          batch_idx_pin_[(size_t)di * R + (r0 + j)] = ik_p;
        }
      }
    }

    CUDA_CHECK(cudaMemcpyAsync(ids_dev_.p, ids_pin_, (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_pos_d_.p, batch_pos_pin_, (size_t)R * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
    if (cfg_.n_dsa > 0) {
      CUDA_CHECK(cudaMemcpyAsync(batch_kv_d_.p, batch_kv_pin_, (size_t)cfg_.n_dsa * R * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(batch_idx_d_.p, batch_idx_pin_, (size_t)cfg_.n_dsa * R * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(batch_h_snap_d_.p, batch_h_snap_pin_, (size_t)R * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_h_last_d_.p, batch_h_last_pin_, (size_t)np * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_h_last_row_d_.p, batch_h_last_row_pin_, (size_t)np * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    int hit_idx = -1;
    for (int i = 0; i < (int)verify_multi_graphs_.size(); ++i) {
      const auto& g = verify_multi_graphs_[i];
      if (g.np == np && g.R == R && g.T_bucket == T_bucket) {
        hit_idx = i;
        break;
      }
    }
    VerifyMultiGraphEntry* hit = nullptr;
    if (hit_idx < 0) {
      if (verify_multi_graphs_.size() >= 256) {
        auto& old = verify_multi_graphs_.front();
        if (old.exec) cudaGraphExecDestroy(old.exec);
        if (old.graph) cudaGraphDestroy(old.graph);
        verify_multi_graphs_.erase(verify_multi_graphs_.begin());
      }
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      bf16* emb = static_cast<bf16*>(emb_d_.p);
      ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(ids_dev_.p), R, cfg_.dim, emb, stream_);
      const bool sc0_v = (blks[0].spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
      ml5_wide_init_read_rmsnorm(
          emb, static_cast<bf16*>(streams_d_.p),
          blks[0].attn_conn.read_logit, blks[0].attn_norm, static_cast<bf16*>(normed_d_.p),
          sc0_v ? blks[0].moe.shortcut_read_logit : nullptr,
          sc0_v ? blks[0].moe.shortcut_pre_norm : nullptr,
          sc0_v ? static_cast<bf16*>(shortcut_d_.p) : nullptr,
          cfg_.norm_eps, R, cfg_.dim, cfg_.num_residuals, stream_);
      for (int i = 0; i < nb; ++i) {
        const Ml5BlockW* nxt = (i + 1 < nb) ? &blks[i + 1] : nullptr;
        run_block_verify_multi(parts, row_off, blks[i], R, true, nxt, i + 1 == nb, true, T_arg);
      }
      bf16* h_final = static_cast<bf16*>(normed_d_.p);
      ml5_scatter_rows_bf16(h_final, static_cast<bf16* const*>(batch_h_snap_d_.p), R, cfg_.dim, stream_);
      ml5_scatter_indexed_rows_bf16(h_final, static_cast<const int32_t*>(batch_h_last_row_d_.p),
                                    static_cast<bf16* const*>(batch_h_last_d_.p), np, cfg_.dim, stream_);
      compute_lm_head(h_final, R);

      VerifyMultiGraphEntry entry;
      entry.np = np;
      entry.R = R;
      entry.T_bucket = T_bucket;
      CUDA_CHECK(cudaStreamEndCapture(stream_, &entry.graph));
      CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
      verify_multi_graphs_.push_back(entry);
      hit = &verify_multi_graphs_.back();
      ++graph_captures_;
    } else {
      if (hit_idx + 1 < (int)verify_multi_graphs_.size()) {
        VerifyMultiGraphEntry e = verify_multi_graphs_[hit_idx];
        verify_multi_graphs_.erase(verify_multi_graphs_.begin() + hit_idx);
        verify_multi_graphs_.push_back(e);
      }
      hit = &verify_multi_graphs_.back();
      ++graph_replays_;
    }
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream_));
    for (int s = 0; s < np; ++s) {
      Ml5Seq& seq = *parts[s].seq;
      seq.pos += parts[s].M;
      seq.verify_steps_recorded = parts[s].M;
      seq.h_last_valid = true;
    }
    return;
  }

  bf16* emb = static_cast<bf16*>(emb_d_.p);
  embed_tokens(all_ids.data(), R, emb);
  if (nb > 0) {
    const bool sc0 = (blks[0].spec.ffn == FfnKind::MoE && cfg_.shortcut_moe_pos1);
    ml5_wide_init_read_rmsnorm(
        emb, static_cast<bf16*>(streams_d_.p),
        blks[0].attn_conn.read_logit, blks[0].attn_norm, static_cast<bf16*>(normed_d_.p),
        sc0 ? blks[0].moe.shortcut_read_logit : nullptr,
        sc0 ? blks[0].moe.shortcut_pre_norm : nullptr,
        sc0 ? static_cast<bf16*>(shortcut_d_.p) : nullptr,
        cfg_.norm_eps, R, cfg_.dim, cfg_.num_residuals, stream_);
  } else {
    ml5_wide_init(emb, static_cast<bf16*>(streams_d_.p), R, cfg_.dim, cfg_.num_residuals, stream_);
  }

  for (int i = 0; i < nb; ++i) {
    const Ml5BlockW* nxt = (i + 1 < nb) ? &blks[i + 1] : nullptr;
    run_block_verify_multi(parts, row_off, blks[i], R, true, nxt, i + 1 == nb);
  }

  bf16* h_final = static_cast<bf16*>(normed_d_.p);
  if (nb == 0) {
    ml5_wide_read_rmsnorm(static_cast<const bf16*>(streams_d_.p), model_.readout_logit(),
                          model_.final_norm(), cfg_.norm_eps, R, cfg_.dim, cfg_.num_residuals, h_final, stream_);
  }
  for (int s = 0; s < np; ++s) {
    Ml5Seq& seq = *parts[s].seq;
    const int m = parts[s].M;
    const int r0 = row_off[s];
    if (seq.h_verify_snap.p) {
      CUDA_CHECK(cudaMemcpyAsync(seq.h_verify_snap.p, h_final + (size_t)r0 * cfg_.dim,
                                 (size_t)m * cfg_.dim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, h_final + (size_t)(r0 + m - 1) * cfg_.dim,
                               (size_t)cfg_.dim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
    seq.pos += m;
    seq.verify_steps_recorded = m;
    seq.h_last_valid = true;
  }

  ensure_scratch(logits_dev_, (size_t)R * cfg_.vocab_size * sizeof(float));
  compute_lm_head(h_final, R);
}

void Ml5Engine::save_gdp_snapshot(Ml5Seq& seq) {
  if ((int)seq.gdp_conv_snap.size() != cfg_.n_gdp) {
    // Only need slices 0..mtp_k_-1 (final slice M-1 is already live in gdp_conv/gdp_ssm).
    const int n_snaps = std::max(1, std::min(mtp_k_, Ml5Seq::kMaxVerifySteps - 1));
    seq.gdp_conv_snap.resize(cfg_.n_gdp);
    seq.gdp_ssm_snap.resize(cfg_.n_gdp);
    for (int i = 0; i < cfg_.n_gdp; ++i) {
      seq.gdp_conv_snap[i].alloc(seq.gdp_conv[i].n * n_snaps);
      seq.gdp_ssm_snap[i].alloc(seq.gdp_ssm[i].n * n_snaps);
    }
    seq.h_verify_snap.alloc((size_t)Ml5Seq::kMaxVerifySteps * cfg_.dim * sizeof(bf16));
    seq.h_pre_verify.alloc((size_t)cfg_.dim * sizeof(bf16));
  }
  // Only copy pre-verify h_last when MTP KV wasn't already synced up to seq.pos.
  if (seq.h_last_valid && seq.h_pre_verify.p && seq.mtp_pos < seq.pos) {
    CUDA_CHECK(cudaMemcpyAsync(seq.h_pre_verify.p, seq.h_last.p,
                               (size_t)cfg_.dim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
  }
  seq.verify_steps_recorded = 0;
  seq.gdp_snap_valid = true;
}

void Ml5Engine::rollback_gdp(Ml5Seq& seq, int n_keep, const int32_t* /*accepted_ids*/) {
  if (!seq.gdp_snap_valid) return;
  if (n_keep >= seq.verify_steps_recorded && seq.verify_steps_recorded > 0) {
    seq.pos += seq.verify_steps_recorded;
    seq.gdp_snap_valid = false;
    seq.verify_steps_recorded = 0;
    return;
  }
  HIVE_CHECK(n_keep > 0 && n_keep < seq.verify_steps_recorded,
             "Ml5Engine::rollback_gdp expects 0 < n_keep < verify_steps_recorded");
  const size_t idx = (size_t)(n_keep - 1);
  if (cfg_.n_gdp > 0) {
    const int slot = rollback_slot_++ & 7;
    const size_t off = (size_t)slot * cfg_.n_gdp;
    bf16** cd_h = batch_conv_pin_ + off;
    bf16** cs_h = batch_conv_snap_pin_ + off;
    float** sd_h = batch_ssm_pin_ + off;
    float** ss_h = batch_ssm_snap_pin_ + off;
    const size_t cn = seq.gdp_conv[0].n;
    const size_t sn = seq.gdp_ssm[0].n;
    for (int i = 0; i < cfg_.n_gdp; ++i) {
      cd_h[i] = static_cast<bf16*>(seq.gdp_conv[i].p);
      cs_h[i] = reinterpret_cast<bf16*>(static_cast<uint8_t*>(seq.gdp_conv_snap[i].p) + idx * cn);
      sd_h[i] = static_cast<float*>(seq.gdp_ssm[i].p);
      ss_h[i] = reinterpret_cast<float*>(static_cast<uint8_t*>(seq.gdp_ssm_snap[i].p) + idx * sn);
    }
    bf16** cd_d = static_cast<bf16**>(batch_conv_d_.p) + off;
    bf16** cs_d = static_cast<bf16**>(batch_conv_snap_d_.p) + off;
    float** sd_d = static_cast<float**>(batch_ssm_d_.p) + off;
    float** ss_d = static_cast<float**>(batch_ssm_snap_d_.p) + off;
    CUDA_CHECK(cudaMemcpyAsync(cd_d, cd_h, (size_t)cfg_.n_gdp * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(cs_d, cs_h, (size_t)cfg_.n_gdp * sizeof(bf16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(sd_d, sd_h, (size_t)cfg_.n_gdp * sizeof(float*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(ss_d, ss_h, (size_t)cfg_.n_gdp * sizeof(float*), cudaMemcpyHostToDevice, stream_));
    ml5_gdp_restore_snaps(cd_d, const_cast<const bf16* const*>(cs_d), cn / sizeof(bf16),
                          sd_d, const_cast<const float* const*>(ss_d), sn / sizeof(float),
                          cfg_.n_gdp, stream_);
  }
  if (seq.h_verify_snap.p) {
    CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p,
                               static_cast<const bf16*>(seq.h_verify_snap.p) + idx * cfg_.dim,
                               (size_t)cfg_.dim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream_));
    seq.h_last_valid = true;
  }
  seq.pos += n_keep;
  seq.gdp_snap_valid = false;
  seq.verify_steps_recorded = 0;
}

void Ml5Engine::run_mtp_kv_only_batch(const bf16* tok_embs_d, int B) {
  if (!mtp_on_ || B <= 0) return;
  const auto& m = model_.mtp();
  const int D = cfg_.dim;
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);
  bf16* h_in = static_cast<bf16*>(mtp_x_d_.p);
  ml5_gather_ptrs_bf16(static_cast<const bf16* const*>(batch_h_last_d_.p), h_in, B, D, stream_);

  if (m.norm_e && m.norm_h && fused_norms_enabled()) {
    ml5_rmsnorm2_concat_bf16(tok_embs_d, m.norm_e, h_in, m.norm_h, cfg_.norm_eps, B, D,
                             static_cast<bf16*>(mtp_cat_d_.p), stream_);
  } else {
    const bf16* ne = tok_embs_d;
    const bf16* nh = h_in;
    if (m.norm_e && m.norm_h) {
      k::rmsnorm(tok_embs_d, m.norm_e, cfg_.norm_eps, B, D, static_cast<bf16*>(mtp_ne_d_.p), stream_);
      k::rmsnorm(h_in, m.norm_h, cfg_.norm_eps, B, D, static_cast<bf16*>(mtp_nh_d_.p), stream_);
      ne = static_cast<const bf16*>(mtp_ne_d_.p);
      nh = static_cast<const bf16*>(mtp_nh_d_.p);
    }
    ml5_concat_bf16(ne, nh, static_cast<bf16*>(mtp_cat_d_.p), B, D, stream_);
  }
  ml5_linear(m.linear, static_cast<const bf16*>(mtp_cat_d_.p), B, static_cast<bf16*>(mtp_res_d_.p),
             nullptr, deq, linear_deq_elems_, stream_);
  bf16* normed = static_cast<bf16*>(normed_d_.p);
  k::rmsnorm(static_cast<const bf16*>(mtp_res_d_.p), m.attn_norm, cfg_.norm_eps, B, D, normed, stream_);

  const int q_dim = cfg_.n_heads * cfg_.head_dim;
  bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
  ml5_linear(m.dsa.qkv, normed, B, qkv, nullptr, deq, linear_deq_elems_, stream_);
  if (m.dsa.has_indexer) {
    ml5_linear(m.dsa.idx.wk, normed, B, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    ml5_dsa_write_kv_and_idx_batch(qkv, q_dim, B, static_cast<const int64_t*>(batch_mtp_pos_d_.p),
                                   static_cast<uint8_t* const*>(batch_mtp_kv_d_.p),
                                   static_cast<const bf16*>(idx_k_d_.p), 128,
                                   m.dsa.idx.k_norm_w, m.dsa.idx.k_norm_b, cfg_.mtp_dsa_norm_eps,
                                   static_cast<uint8_t* const*>(batch_mtp_idx_d_.p), stream_);
  } else {
    ml5_dsa_write_kv_fp8_batch(qkv, q_dim, B, static_cast<const int64_t*>(batch_mtp_pos_d_.p),
                               static_cast<uint8_t* const*>(batch_mtp_kv_d_.p), stream_);
  }
}

void Ml5Engine::run_mtp_kv_only(Ml5Seq& seq, const bf16* tok_embs_d, const bf16* h_in_d, int M, int64_t pos0) {
  if (!mtp_on_ || M <= 0 || pos0 < 0) return;
  const auto& m = model_.mtp();
  const int D = cfg_.dim;
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);
  ensure_mtp_kv_cap(seq, pos0 + M);

  constexpr int kMtpChunk = 2048;
  for (int off = 0; off < M; off += kMtpChunk) {
    const int cm = std::min(kMtpChunk, M - off);
    const bf16* te = tok_embs_d + (size_t)off * D;
    const bf16* hi = h_in_d + (size_t)off * D;
    if (m.norm_e && m.norm_h && fused_norms_enabled()) {
      ml5_rmsnorm2_concat_bf16(te, m.norm_e, hi, m.norm_h, cfg_.norm_eps, cm, D,
                               static_cast<bf16*>(mtp_cat_d_.p), stream_);
    } else {
      const bf16* ne = te;
      const bf16* nh = hi;
      if (m.norm_e && m.norm_h) {
        k::rmsnorm(te, m.norm_e, cfg_.norm_eps, cm, D, static_cast<bf16*>(mtp_ne_d_.p), stream_);
        k::rmsnorm(hi, m.norm_h, cfg_.norm_eps, cm, D, static_cast<bf16*>(mtp_nh_d_.p), stream_);
        ne = static_cast<const bf16*>(mtp_ne_d_.p);
        nh = static_cast<const bf16*>(mtp_nh_d_.p);
      }
      ml5_concat_bf16(ne, nh, static_cast<bf16*>(mtp_cat_d_.p), cm, D, stream_);
    }
    ml5_linear(m.linear, static_cast<const bf16*>(mtp_cat_d_.p), cm, static_cast<bf16*>(mtp_res_d_.p),
               nullptr, deq, linear_deq_elems_, stream_);
    bf16* normed = static_cast<bf16*>(normed_d_.p);
    k::rmsnorm(static_cast<const bf16*>(mtp_res_d_.p), m.attn_norm, cfg_.norm_eps, cm, D, normed, stream_);

    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
    ml5_linear(m.dsa.qkv, normed, cm, qkv, nullptr, deq, linear_deq_elems_, stream_);
    if (m.dsa.has_indexer) {
      ml5_linear(m.dsa.idx.wk, normed, cm, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      ml5_dsa_write_kv_and_idx(qkv, q_dim, cm, pos0 + off, nullptr, static_cast<uint8_t*>(seq.mtp_kv.p),
                               static_cast<const bf16*>(idx_k_d_.p), 128,
                               m.dsa.idx.k_norm_w, m.dsa.idx.k_norm_b, cfg_.mtp_dsa_norm_eps,
                               static_cast<uint8_t*>(seq.mtp_idx_k.p), stream_);
    } else {
      ml5_dsa_write_kv_fp8(qkv, q_dim, cm, pos0 + off, nullptr, static_cast<uint8_t*>(seq.mtp_kv.p), stream_);
    }
  }
}

void Ml5Engine::sync_mtp_after_verify(Ml5Seq& seq, int n_keep, const int32_t* verify_ids) {
  if (!mtp_on_) return;
  const int64_t target_mtp = std::max<int64_t>(0, seq.pos - 1);
  if (n_keep <= 0 || !verify_ids || !seq.h_verify_snap.p) {
    seq.mtp_pos = std::min(seq.mtp_pos, target_mtp);
    return;
  }
  const int64_t pre_pos = seq.pos - n_keep;
  if (seq.mtp_pos >= target_mtp) {
    seq.mtp_pos = target_mtp;
    return;
  }
  const bool need_row0 = (pre_pos > 0 && seq.mtp_pos < pre_pos && seq.h_pre_verify.p != nullptr);
  const int n_extra = n_keep - 1;
  const int total = (need_row0 ? 1 : 0) + n_extra;
  if (total <= 0) {
    seq.mtp_pos = target_mtp;
    return;
  }
  const int id_start = need_row0 ? 0 : 1;
  const int64_t pos0 = need_row0 ? (pre_pos - 1) : pre_pos;
  bf16* emb = static_cast<bf16*>(emb_d_.p);
  embed_tokens(verify_ids + id_start, total, emb);

  bf16* h_in = static_cast<bf16*>(mtp_x_d_.p);
  if (need_row0) {
    CUDA_CHECK(cudaMemcpyAsync(h_in, seq.h_pre_verify.p, (size_t)cfg_.dim * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream_));
    if (n_extra > 0) {
      CUDA_CHECK(cudaMemcpyAsync(h_in + cfg_.dim, seq.h_verify_snap.p,
                                 (size_t)n_extra * cfg_.dim * sizeof(bf16),
                                 cudaMemcpyDeviceToDevice, stream_));
    }
  } else {
    CUDA_CHECK(cudaMemcpyAsync(h_in, seq.h_verify_snap.p,
                               (size_t)n_extra * cfg_.dim * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream_));
  }
  run_mtp_kv_only(seq, emb, h_in, total, pos0);
  seq.mtp_pos = target_mtp;
}

void Ml5Engine::run_mtp_step(Ml5Seq& seq, const bf16* tok_emb_d, const bf16* h_in_d, bf16* h_out_d,
                             int64_t pos, const int64_t* pos_d, int T_stride) {
  const auto& m = model_.mtp();
  const int D = cfg_.dim;
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);
  if (!pos_d) ensure_mtp_kv_cap(seq, pos + 1);
  if (T_stride <= 0) T_stride = (int)(pos + 1);
  const bool fnorm = fused_norms_enabled();

  if (fnorm && m.norm_e && m.norm_h) {
    ml5_rmsnorm2_concat_bf16(tok_emb_d, m.norm_e, h_in_d, m.norm_h, cfg_.norm_eps, 1, D,
                             static_cast<bf16*>(mtp_cat_d_.p), stream_);
  } else {
    k::rmsnorm(tok_emb_d, m.norm_e, cfg_.norm_eps, 1, D, static_cast<bf16*>(mtp_ne_d_.p), stream_);
    k::rmsnorm(h_in_d, m.norm_h, cfg_.norm_eps, 1, D, static_cast<bf16*>(mtp_nh_d_.p), stream_);
    ml5_concat_bf16(static_cast<const bf16*>(mtp_ne_d_.p), static_cast<const bf16*>(mtp_nh_d_.p),
                    static_cast<bf16*>(mtp_cat_d_.p), 1, D, stream_);
  }
  ml5_linear(m.linear, static_cast<const bf16*>(mtp_cat_d_.p), 1, static_cast<bf16*>(mtp_res_d_.p),
             nullptr, deq, linear_deq_elems_, stream_);

  bf16* res = static_cast<bf16*>(mtp_res_d_.p);
  bf16* normed = static_cast<bf16*>(normed_d_.p);
  k::rmsnorm(res, m.attn_norm, cfg_.norm_eps, 1, D, normed, stream_);

  bf16* shortcut = static_cast<bf16*>(shortcut_d_.p);
  if (m.is_moe && m.has_shortcut && m.moe.shortcut_pre_norm) {
    k::rmsnorm(res, m.moe.shortcut_pre_norm, cfg_.norm_eps, 1, D, shortcut, stream_);
  }

  auto run_mtp_routed = [&](const bf16* routed_in, bf16* d_scr, size_t d_elems, cudaStream_t st) {
    if (!ml5_router_gate_down_fused(m.moe, routed_in, 1, cfg_.num_experts, cfg_.expert_latent_dim, D,
                                    cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                                    static_cast<float*>(moe_router_logits_d_.p),
                                    static_cast<int32_t*>(moe_ids_d_.p),
                                    static_cast<float*>(moe_w_d_.p),
                                    static_cast<bf16*>(moe_latent_d_.p), st)) {
      run_router(m.moe, routed_in, 1, static_cast<float*>(moe_router_logits_d_.p), st);
      ml5_router_sigmoid_topk(static_cast<const float*>(moe_router_logits_d_.p), m.moe.router_biases,
                              1, cfg_.num_experts, cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                              static_cast<int32_t*>(moe_ids_d_.p), static_cast<float*>(moe_w_d_.p), st);
      ml5_linear(m.moe.down_proj, routed_in, 1, static_cast<bf16*>(moe_latent_d_.p), nullptr, d_scr, d_elems, st);
    }
    experts_.run_layer(cfg_.n_moe, 1,
                       static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                       static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), st);
    latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                       m.moe.latent_norm, cfg_.norm_eps, 1, cfg_.expert_latent_dim,
                       static_cast<bf16*>(moe_latent_norm_d_.p), st);
    ml5_linear(m.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), 1,
               static_cast<bf16*>(routed_out_d_.p), nullptr, d_scr, d_elems, st);
  };

  const bool sc_mtp_overlap = mtp_moe_overlap_enabled() && moe_overlap_on_ && m.is_moe &&
                              m.has_shortcut && m.moe.shortcut_pre_norm && experts_.mx_direct_on();
  if (sc_mtp_overlap) {
    CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(moe_side_stream_, ev_moe_fork_, 0));
    run_mtp_routed(shortcut, nullptr, 0, moe_side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_moe_join_, moe_side_stream_));
  }

  const int q_dim = cfg_.n_heads * cfg_.head_dim;
  const int qkv_stride = q_dim + 2 * cfg_.head_dim;
  bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
  bf16* attn_out = static_cast<bf16*>(dsa_attn_d_.p);
  bf16* mixer_out = static_cast<bf16*>(mixer_out_d_.p);

  ml5_linear(m.dsa.qkv, normed, 1, qkv, nullptr, deq, linear_deq_elems_, stream_);

  const int32_t* topk_ptr = nullptr;
  const bool need_sparse = (T_stride > cfg_.mtp_dsa_topk);
  if (m.dsa.has_indexer) {
    if (need_sparse) {
      ml5_layernorm(normed, m.dsa.idx.q_in_norm_w, m.dsa.idx.q_in_norm_b, cfg_.mtp_dsa_norm_eps,
                    1, D, static_cast<bf16*>(idx_q_in_d_.p), stream_);
      ml5_linear(m.dsa.idx.wq_b, static_cast<const bf16*>(idx_q_in_d_.p), 1,
                 static_cast<bf16*>(idx_q_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    }
    const bf16* w_idx_ptr = nullptr;
    int k_str = 128;
    int w_str = cfg_.mtp_dsa_n_heads;
    if (m.dsa.idx.wk_wproj.w != nullptr) {
      k_str = m.dsa.idx.wk_wproj.N;
      w_str = k_str;
      ml5_linear(m.dsa.idx.wk_wproj, normed, 1, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      w_idx_ptr = static_cast<const bf16*>(idx_k_d_.p) + 128;
    } else {
      ml5_linear(m.dsa.idx.wk, normed, 1, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      if (need_sparse) {
        ml5_linear(m.dsa.idx.weights_proj, normed, 1, static_cast<bf16*>(idx_w_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      }
      w_idx_ptr = static_cast<const bf16*>(idx_w_d_.p);
    }
    ml5_dsa_write_kv_and_idx(qkv, q_dim, 1, pos, pos_d, static_cast<uint8_t*>(seq.mtp_kv.p),
                             static_cast<const bf16*>(idx_k_d_.p), k_str,
                             m.dsa.idx.k_norm_w, m.dsa.idx.k_norm_b, cfg_.mtp_dsa_norm_eps,
                             static_cast<uint8_t*>(seq.mtp_idx_k.p), stream_);
    if (need_sparse) {
      if (!pos_d) ensure_scratch(idx_scores_d_, (size_t)T_stride * sizeof(float));
      ml5_dsa_indexer_topk(static_cast<const bf16*>(idx_q_d_.p), w_idx_ptr,
                           static_cast<const uint8_t*>(seq.mtp_idx_k.p),
                           1, cfg_.mtp_dsa_n_heads, pos, pos_d, T_stride, cfg_.mtp_dsa_topk,
                           static_cast<float*>(idx_scores_d_.p), static_cast<int32_t*>(topk_idx_d_.p), stream_,
                           topk_ws_d_.p, topk_ws_d_.n,
                           static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                           w_str);
      topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
    }
  } else {
    ml5_dsa_write_kv_fp8(qkv, q_dim, 1, pos, pos_d, static_cast<uint8_t*>(seq.mtp_kv.p), stream_);
  }
  const float scale = 1.0f / sqrtf((float)cfg_.head_dim);
  ml5_dsa_sparse_mqa(qkv, qkv_stride, static_cast<const uint8_t*>(seq.mtp_kv.p),
                     topk_ptr, cfg_.mtp_dsa_topk, 1, cfg_.n_heads, pos, pos_d, scale,
                     attn_out, static_cast<float*>(splitk_scratch_d_.p), stream_);
  ml5_linear(m.dsa.wo, attn_out, 1, mixer_out, nullptr, deq, linear_deq_elems_, stream_);

  bf16* ffn_in = static_cast<bf16*>(ffn_in_d_.p);
  if (fnorm) {
    ml5_add_rmsnorm_bf16(res, mixer_out, nullptr, m.ffn_norm, cfg_.norm_eps, 1, D, ffn_in, stream_);
  } else {
    ml5_add_bf16(res, mixer_out, res, D, stream_);
    k::rmsnorm(res, m.ffn_norm, cfg_.norm_eps, 1, D, ffn_in, stream_);
  }

  bf16* ffn_out = static_cast<bf16*>(ffn_out_d_.p);
  if (m.is_moe) {
    if (!sc_mtp_overlap) {
      const bf16* routed_in = (m.has_shortcut && m.moe.shortcut_pre_norm) ? shortcut : ffn_in;
      run_mtp_routed(routed_in, deq, linear_deq_elems_, stream_);
    }
    const int shared_I = cfg_.expert_hidden_dim * cfg_.num_shared_experts;
    if (!pos_d) ensure_scratch(dense_mid_d_, (size_t)shared_I * sizeof(bf16));
    bf16* sh_mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(m.moe.shared_w1, ffn_in, 1, sh_mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2(sh_mid, sh_mid, shared_I, cfg_.clamp_scale, stream_);
    ml5_linear(m.moe.shared_w2, sh_mid, 1, static_cast<bf16*>(shared_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    if (sc_mtp_overlap) {
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
    }
    if (fnorm) {
      ml5_add_rmsnorm_bf16(res, static_cast<const bf16*>(routed_out_d_.p),
                           static_cast<const bf16*>(shared_out_d_.p),
                           m.final_norm, cfg_.norm_eps, 1, D, h_out_d, stream_);
      return;
    }
    ml5_add_bf16(static_cast<const bf16*>(routed_out_d_.p), static_cast<const bf16*>(shared_out_d_.p), ffn_out, D, stream_);
  } else {
    if (!pos_d) ensure_scratch(dense_mid_d_, (size_t)cfg_.hidden_dim * sizeof(bf16));
    bf16* mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(m.dense_ffn.w1, ffn_in, 1, mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2(mid, mid, cfg_.hidden_dim, cfg_.clamp_scale, stream_);
    ml5_linear(m.dense_ffn.w2, mid, 1, ffn_out, nullptr, deq, linear_deq_elems_, stream_);
    if (fnorm) {
      ml5_add_rmsnorm_bf16(res, ffn_out, nullptr, m.final_norm, cfg_.norm_eps, 1, D, h_out_d, stream_);
      return;
    }
  }

  ml5_add_bf16(res, ffn_out, res, D, stream_);
  k::rmsnorm(res, m.final_norm, cfg_.norm_eps, 1, D, h_out_d, stream_);
}

void Ml5Engine::run_mtp_step_batch(std::vector<Ml5Seq*>& seqs, const bf16* tok_embs_d, const bf16* h_in_d,
                                   bf16* h_out_d, int B, int T_max, const int64_t* pos_d) {
  const auto& m = model_.mtp();
  const int D = cfg_.dim;
  bf16* deq = static_cast<bf16*>(linear_deq_d_.p);
  const int64_t* pos_ptr = pos_d ? pos_d : static_cast<const int64_t*>(mtp_pos_d_.p);
  const bool fnorm = fused_norms_enabled();

  if (fnorm && m.norm_e && m.norm_h) {
    ml5_rmsnorm2_concat_bf16(tok_embs_d, m.norm_e, h_in_d, m.norm_h, cfg_.norm_eps, B, D,
                             static_cast<bf16*>(mtp_cat_d_.p), stream_);
  } else {
    k::rmsnorm(tok_embs_d, m.norm_e, cfg_.norm_eps, B, D, static_cast<bf16*>(mtp_ne_d_.p), stream_);
    k::rmsnorm(h_in_d, m.norm_h, cfg_.norm_eps, B, D, static_cast<bf16*>(mtp_nh_d_.p), stream_);
    ml5_concat_bf16(static_cast<const bf16*>(mtp_ne_d_.p), static_cast<const bf16*>(mtp_nh_d_.p),
                    static_cast<bf16*>(mtp_cat_d_.p), B, D, stream_);
  }
  ml5_linear(m.linear, static_cast<const bf16*>(mtp_cat_d_.p), B, static_cast<bf16*>(mtp_res_d_.p),
             nullptr, deq, linear_deq_elems_, stream_);

  bf16* res = static_cast<bf16*>(mtp_res_d_.p);
  bf16* normed = static_cast<bf16*>(normed_d_.p);
  k::rmsnorm(res, m.attn_norm, cfg_.norm_eps, B, D, normed, stream_);

  bf16* shortcut = static_cast<bf16*>(shortcut_d_.p);
  if (m.is_moe && m.has_shortcut && m.moe.shortcut_pre_norm) {
    k::rmsnorm(res, m.moe.shortcut_pre_norm, cfg_.norm_eps, B, D, shortcut, stream_);
  }

  auto run_mtp_routed = [&](const bf16* routed_in, bf16* d_scr, size_t d_elems, cudaStream_t st) {
    if (!ml5_router_gate_down_fused(m.moe, routed_in, B, cfg_.num_experts, cfg_.expert_latent_dim, D,
                                    cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                                    static_cast<float*>(moe_router_logits_d_.p),
                                    static_cast<int32_t*>(moe_ids_d_.p),
                                    static_cast<float*>(moe_w_d_.p),
                                    static_cast<bf16*>(moe_latent_d_.p), st)) {
      run_router(m.moe, routed_in, B, static_cast<float*>(moe_router_logits_d_.p), st);
      ml5_router_sigmoid_topk(static_cast<const float*>(moe_router_logits_d_.p), m.moe.router_biases,
                              B, cfg_.num_experts, cfg_.top_k, cfg_.routed_scale, cfg_.bias_on_logits,
                              static_cast<int32_t*>(moe_ids_d_.p), static_cast<float*>(moe_w_d_.p), st);
      ml5_linear(m.moe.down_proj, routed_in, B, static_cast<bf16*>(moe_latent_d_.p), nullptr, d_scr, d_elems, st);
    }
    experts_.run_layer(cfg_.n_moe, B,
                       static_cast<const int32_t*>(moe_ids_d_.p), static_cast<const float*>(moe_w_d_.p),
                       static_cast<const bf16*>(moe_latent_d_.p), static_cast<float*>(moe_acc_f32_d_.p), st);
    latent_f32_rmsnorm(static_cast<const float*>(moe_acc_f32_d_.p), static_cast<bf16*>(moe_latent_out_d_.p),
                       m.moe.latent_norm, cfg_.norm_eps, B, cfg_.expert_latent_dim,
                       static_cast<bf16*>(moe_latent_norm_d_.p), st);
    ml5_linear(m.moe.up_proj, static_cast<const bf16*>(moe_latent_norm_d_.p), B,
               static_cast<bf16*>(routed_out_d_.p), nullptr, d_scr, d_elems, st);
  };

  const bool sc_mtp_overlap = mtp_moe_overlap_enabled() && moe_overlap_on_ && B <= 8 && m.is_moe &&
                              m.has_shortcut && m.moe.shortcut_pre_norm && experts_.mx_direct_on();
  if (sc_mtp_overlap) {
    CUDA_CHECK(cudaEventRecord(ev_moe_fork_, stream_));
    CUDA_CHECK(cudaStreamWaitEvent(moe_side_stream_, ev_moe_fork_, 0));
    run_mtp_routed(shortcut, nullptr, 0, moe_side_stream_);
    CUDA_CHECK(cudaEventRecord(ev_moe_join_, moe_side_stream_));
  }

  const int q_dim = cfg_.n_heads * cfg_.head_dim;
  const int qkv_stride = q_dim + 2 * cfg_.head_dim;
  bf16* qkv = static_cast<bf16*>(dsa_qkv_d_.p);
  bf16* attn_out = static_cast<bf16*>(dsa_attn_d_.p);
  bf16* mixer_out = static_cast<bf16*>(mixer_out_d_.p);

  uint8_t* const* kv_ptrs_d = static_cast<uint8_t* const*>(batch_kv_d_.p);
  uint8_t* const* idx_ptrs_d = static_cast<uint8_t* const*>(batch_idx_d_.p);

  ml5_linear(m.dsa.qkv, normed, B, qkv, nullptr, deq, linear_deq_elems_, stream_);

  const int32_t* topk_ptr = nullptr;
  const bool mtp_need_sparse = (T_max > cfg_.mtp_dsa_topk);
  if (m.dsa.has_indexer) {
    if (mtp_need_sparse) {
      ml5_layernorm(normed, m.dsa.idx.q_in_norm_w, m.dsa.idx.q_in_norm_b, cfg_.mtp_dsa_norm_eps,
                    B, D, static_cast<bf16*>(idx_q_in_d_.p), stream_);
      ml5_linear(m.dsa.idx.wq_b, static_cast<const bf16*>(idx_q_in_d_.p), B,
                 static_cast<bf16*>(idx_q_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    }
    const bf16* w_idx_ptr = nullptr;
    int k_str = 128;
    int w_str = cfg_.mtp_dsa_n_heads;
    if (m.dsa.idx.wk_wproj.w != nullptr) {
      k_str = m.dsa.idx.wk_wproj.N;
      w_str = k_str;
      ml5_linear(m.dsa.idx.wk_wproj, normed, B, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      w_idx_ptr = static_cast<const bf16*>(idx_k_d_.p) + 128;
    } else {
      ml5_linear(m.dsa.idx.wk, normed, B, static_cast<bf16*>(idx_k_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      if (mtp_need_sparse) {
        ml5_linear(m.dsa.idx.weights_proj, normed, B, static_cast<bf16*>(idx_w_d_.p), nullptr, deq, linear_deq_elems_, stream_);
      }
      w_idx_ptr = static_cast<const bf16*>(idx_w_d_.p);
    }
    ml5_dsa_write_kv_and_idx_batch(qkv, q_dim, B, pos_ptr, kv_ptrs_d,
                                   static_cast<const bf16*>(idx_k_d_.p), k_str,
                                   m.dsa.idx.k_norm_w, m.dsa.idx.k_norm_b, cfg_.mtp_dsa_norm_eps,
                                   idx_ptrs_d, stream_);
    if (mtp_need_sparse) {
      ensure_scratch(idx_scores_d_, (size_t)B * (size_t)T_max * sizeof(float));
      ml5_dsa_indexer_topk_batch(static_cast<const bf16*>(idx_q_d_.p), w_idx_ptr,
                                 idx_ptrs_d, pos_ptr,
                                 B, cfg_.mtp_dsa_n_heads, T_max, cfg_.mtp_dsa_topk,
                                 static_cast<float*>(idx_scores_d_.p), static_cast<int32_t*>(topk_idx_d_.p), stream_,
                                 topk_ws_d_.p, topk_ws_d_.n,
                                 static_cast<uint8_t*>(idx_q_fp8_d_.p), static_cast<float*>(idx_w_eff_d_.p),
                                 w_str);
      topk_ptr = static_cast<const int32_t*>(topk_idx_d_.p);
    }
  } else {
    ml5_dsa_write_kv_fp8_batch(qkv, q_dim, B, pos_ptr, kv_ptrs_d, stream_);
  }
  const float scale = 1.0f / sqrtf((float)cfg_.head_dim);
  float* sk_buf = (B <= 8) ? static_cast<float*>(splitk_scratch_d_.p) : nullptr;
  ml5_dsa_sparse_mqa_batch(qkv, qkv_stride, kv_ptrs_d, pos_ptr,
                           topk_ptr, cfg_.mtp_dsa_topk, B, cfg_.n_heads, scale, attn_out, stream_,
                           sk_buf, T_max);
  ml5_linear(m.dsa.wo, attn_out, B, mixer_out, nullptr, deq, linear_deq_elems_, stream_);

  bf16* ffn_in = static_cast<bf16*>(ffn_in_d_.p);
  if (fnorm) {
    ml5_add_rmsnorm_bf16(res, mixer_out, nullptr, m.ffn_norm, cfg_.norm_eps, B, D, ffn_in, stream_);
  } else {
    ml5_add_bf16(res, mixer_out, res, (int64_t)B * D, stream_);
    k::rmsnorm(res, m.ffn_norm, cfg_.norm_eps, B, D, ffn_in, stream_);
  }

  bf16* ffn_out = static_cast<bf16*>(ffn_out_d_.p);
  if (m.is_moe) {
    if (!sc_mtp_overlap) {
      const bf16* routed_in = (m.has_shortcut && m.moe.shortcut_pre_norm) ? shortcut : ffn_in;
      run_mtp_routed(routed_in, deq, linear_deq_elems_, stream_);
    }
    const int shared_I = cfg_.expert_hidden_dim * cfg_.num_shared_experts;
    bf16* sh_mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(m.moe.shared_w1, ffn_in, B, sh_mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2(sh_mid, sh_mid, (int64_t)B * shared_I, cfg_.clamp_scale, stream_);
    ml5_linear(m.moe.shared_w2, sh_mid, B, static_cast<bf16*>(shared_out_d_.p), nullptr, deq, linear_deq_elems_, stream_);
    if (sc_mtp_overlap) {
      CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_moe_join_, 0));
    }
    if (fnorm) {
      ml5_add_rmsnorm_bf16(res, static_cast<const bf16*>(routed_out_d_.p),
                           static_cast<const bf16*>(shared_out_d_.p),
                           m.final_norm, cfg_.norm_eps, B, D, h_out_d, stream_);
      (void)seqs;
      return;
    }
    ml5_add_bf16(static_cast<const bf16*>(routed_out_d_.p), static_cast<const bf16*>(shared_out_d_.p), ffn_out, (int64_t)B * D, stream_);
  } else {
    bf16* mid = static_cast<bf16*>(dense_mid_d_.p);
    ml5_linear(m.dense_ffn.w1, ffn_in, B, mid, nullptr, deq, linear_deq_elems_, stream_);
    ml5_clamped_relu2(mid, mid, (int64_t)B * cfg_.hidden_dim, cfg_.clamp_scale, stream_);
    ml5_linear(m.dense_ffn.w2, mid, B, ffn_out, nullptr, deq, linear_deq_elems_, stream_);
    if (fnorm) {
      ml5_add_rmsnorm_bf16(res, ffn_out, nullptr, m.final_norm, cfg_.norm_eps, B, D, h_out_d, stream_);
      (void)seqs;
      return;
    }
  }

  ml5_add_bf16(res, ffn_out, res, (int64_t)B * D, stream_);
  k::rmsnorm(res, m.final_norm, cfg_.norm_eps, B, D, h_out_d, stream_);
  (void)seqs;
}

int Ml5Engine::mtp_draft_stage(Ml5Seq& seq, int32_t last_tok, int k0, int k1,
                               std::vector<int32_t>& drafts, std::vector<float>& conf,
                               const Ml5SampleSpec* sd,
                               int32_t* q_ids_out, float* q_probs_out) {
  if (k0 <= 0) {
    k0 = 0;
    drafts.clear();
    conf.clear();
    mtp_chain_seq_ = nullptr;
    mtp_chain_n_ = 0;
  }
  if (!mtp_on_ || !seq.h_last_valid || k1 <= k0) return (int)drafts.size();
  k1 = std::min(k1, mtp_k_);
  if (k1 <= k0) return (int)drafts.size();

  const bool sampled = (sd != nullptr && sd->temperature > 0.f);
  const int64_t base_pos = std::max<int64_t>(0, seq.pos - 1);
  if (k0 > 0) {
    if (mtp_chain_seq_ != &seq || mtp_chain_pos_ != base_pos || mtp_chain_n_ != k0 ||
        mtp_chain_sd_ != sampled || (int)drafts.size() != k0) {
      return (int)drafts.size();
    }
  } else {
    ensure_mtp_kv_cap(seq, base_pos + mtp_k_ + 1);
    CUDA_CHECK(cudaMemcpyAsync(mtp_h_ping_d_.p, seq.h_last.p, (size_t)cfg_.dim * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream_));
    mtp_chain_seq_ = &seq;
    mtp_chain_pos_ = base_pos;
    mtp_chain_n_ = 0;
    mtp_chain_tok_ = last_tok;
    mtp_chain_sd_ = sampled;
    if (sampled) mtp_chain_sd_spec_ = *sd;
    if (model_.tok_emb_on_gpu()) {
      ids_pin_[0] = last_tok;
      CUDA_CHECK(cudaMemcpyAsync(mtp_tok_d_.p, ids_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
  }

  const int D = cfg_.dim;
  const int Kq = sd_topk_;
  const int32_t* vmap = model_.has_any_draft_head() ? model_.draft_vocab_ids() : nullptr;
  const bool can_mtp_graph = decode_graph_on_ && experts_.mx_direct_on() && model_.tok_emb_on_gpu();
  const int cnt = k1 - k0;

  auto tb_of = [&](int64_t mpos) -> int {
    if (mpos + 1 <= cfg_.mtp_dsa_topk) return 0;
    return (int)(((mpos + 1 + 2047) / 2048) * 2048);
  };

  for (int step = k0; step < k1; ++step) {
    batch_pos_pin_[step] = base_pos + step;
    if (sampled) {
      Ml5DraftSdParams sp{};
      sp.inv_temp = 1.0f / mtp_chain_sd_spec_.temperature;
      sp.top_p = mtp_chain_sd_spec_.top_p;
      sp.top_k = mtp_chain_sd_spec_.top_k;
      sp.min_p = mtp_chain_sd_spec_.min_p;
      sp.u = (step < 8) ? mtp_chain_sd_spec_.u[step] : 0.5f;
      mtp_sd_params_pin_[step] = sp;
    }
  }

  std::vector<Ml5Seq*> single_seq_vec(1, &seq);
  auto emit_single_step = [&](int step, int T_stride, const int64_t* pos_dev_ptr) {
    const int slot_in = step & 1;
    const int slot_out = slot_in ^ 1;
    bf16* h_in = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_in * D;
    bf16* h_out = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_out * D;
    ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(mtp_tok_d_.p), 1, D,
                     static_cast<bf16*>(emb_d_.p), stream_);
    run_mtp_step_batch(single_seq_vec, static_cast<const bf16*>(emb_d_.p), h_in, h_out, 1, T_stride, pos_dev_ptr);
    const int lg_v = compute_draft_head(h_out, 1, static_cast<float*>(logits_dev_.p));
    if (sampled) {
      ml5_draft_sample_sparse(static_cast<const float*>(logits_dev_.p), 1, lg_v, Kq, vmap,
                              static_cast<const Ml5DraftSdParams*>(mtp_sd_params_d_.p) + step,
                              static_cast<float*>(mtp_sd_tval_d_.p),
                              static_cast<int32_t*>(mtp_sd_tidx_d_.p),
                              static_cast<int32_t*>(mtp_tok_d_.p),
                              static_cast<float*>(mtp_stage_prob_d_.p) + step,
                              static_cast<int32_t*>(mtp_stage_qids_d_.p) + (size_t)step * Kq,
                              static_cast<float*>(mtp_stage_qprobs_d_.p) + (size_t)step * Kq, stream_);
    } else {
      ml5_draft_pick(static_cast<const float*>(logits_dev_.p), 1, lg_v, vmap,
                     static_cast<float*>(draft_pick_part_d_.p),
                     static_cast<int32_t*>(mtp_tok_d_.p),
                     static_cast<float*>(mtp_stage_prob_d_.p) + step, stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(mtp_stage_ids_d_.p) + step, mtp_tok_d_.p,
                               sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
  };

  const int tb0 = tb_of(base_pos + k0);
  const int tb1 = tb_of(base_pos + k1 - 1);
  if (can_mtp_graph && tb0 == tb1) {
    if (tb0 > 0) ensure_scratch(idx_scores_d_, (size_t)tb0 * sizeof(float));
    batch_kv_pin_[0] = static_cast<uint8_t*>(seq.mtp_kv.p);
    batch_idx_pin_[0] = static_cast<uint8_t*>(seq.mtp_idx_k.p);
    CUDA_CHECK(cudaMemcpyAsync(batch_kv_d_.p, batch_kv_pin_, sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(batch_idx_d_.p, batch_idx_pin_, sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<int64_t*>(mtp_pos_d_.p) + k0, batch_pos_pin_ + k0,
                               (size_t)cnt * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
    if (sampled) {
      CUDA_CHECK(cudaMemcpyAsync(static_cast<Ml5DraftSdParams*>(mtp_sd_params_d_.p) + k0,
                                 mtp_sd_params_pin_ + k0, (size_t)cnt * sizeof(Ml5DraftSdParams),
                                 cudaMemcpyHostToDevice, stream_));
    }
    int hit_idx = -1;
    for (int i = 0; i < (int)mtp_graphs_.size(); ++i) {
      const auto& g = mtp_graphs_[i];
      if (g.T_bucket == tb0 && g.k0 == k0 && g.k1 == k1 && g.sampled == sampled) {
        hit_idx = i;
        break;
      }
    }
    MtpGraphEntry* hit = nullptr;
    if (hit_idx < 0) {
      if (mtp_graphs_.size() >= 64) {
        auto& old = mtp_graphs_.front();
        if (old.exec) cudaGraphExecDestroy(old.exec);
        if (old.graph) cudaGraphDestroy(old.graph);
        mtp_graphs_.erase(mtp_graphs_.begin());
      }
      const int T_stride = (tb0 > 0) ? tb0 : cfg_.mtp_dsa_topk;
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      for (int step = k0; step < k1; ++step) {
        emit_single_step(step, T_stride, static_cast<const int64_t*>(mtp_pos_d_.p) + step);
      }
      MtpGraphEntry entry;
      entry.T_bucket = tb0;
      entry.k0 = k0;
      entry.k1 = k1;
      entry.sampled = sampled;
      CUDA_CHECK(cudaStreamEndCapture(stream_, &entry.graph));
      CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
      mtp_graphs_.push_back(entry);
      hit = &mtp_graphs_.back();
      ++graph_captures_;
    } else {
      if (hit_idx + 1 < (int)mtp_graphs_.size()) {
        MtpGraphEntry e = mtp_graphs_[hit_idx];
        mtp_graphs_.erase(mtp_graphs_.begin() + hit_idx);
        mtp_graphs_.push_back(e);
      }
      hit = &mtp_graphs_.back();
      ++graph_replays_;
    }
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream_));
  } else {
    // Eager fallback (Flash hybrid CPU+GPU, host tok_embeddings, or rare 2048-token bucket crossing)
    if (sampled) {
      CUDA_CHECK(cudaMemcpyAsync(static_cast<Ml5DraftSdParams*>(mtp_sd_params_d_.p) + k0,
                                 mtp_sd_params_pin_ + k0, (size_t)cnt * sizeof(Ml5DraftSdParams),
                                 cudaMemcpyHostToDevice, stream_));
    }
    int32_t cur_tok_host = mtp_chain_tok_;
    for (int step = k0; step < k1; ++step) {
      const int64_t mpos = base_pos + step;
      const int slot_in = step & 1;
      const int slot_out = slot_in ^ 1;
      bf16* h_in = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_in * D;
      bf16* h_out = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_out * D;
      if (model_.tok_emb_on_gpu()) {
        ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(mtp_tok_d_.p), 1, D,
                         static_cast<bf16*>(emb_d_.p), stream_);
      } else {
        embed_tokens(&cur_tok_host, 1, static_cast<bf16*>(emb_d_.p));
      }
      run_mtp_step(seq, static_cast<const bf16*>(emb_d_.p), h_in, h_out, mpos);
      const int lg_v = compute_draft_head(h_out, 1, static_cast<float*>(logits_dev_.p));
      if (sampled) {
        ml5_draft_sample_sparse(static_cast<const float*>(logits_dev_.p), 1, lg_v, Kq, vmap,
                                static_cast<const Ml5DraftSdParams*>(mtp_sd_params_d_.p) + step,
                                static_cast<float*>(mtp_sd_tval_d_.p),
                                static_cast<int32_t*>(mtp_sd_tidx_d_.p),
                                static_cast<int32_t*>(mtp_tok_d_.p),
                                static_cast<float*>(mtp_stage_prob_d_.p) + step,
                                static_cast<int32_t*>(mtp_stage_qids_d_.p) + (size_t)step * Kq,
                                static_cast<float*>(mtp_stage_qprobs_d_.p) + (size_t)step * Kq, stream_);
      } else {
        ml5_draft_pick(static_cast<const float*>(logits_dev_.p), 1, lg_v, vmap,
                       static_cast<float*>(draft_pick_part_d_.p),
                       static_cast<int32_t*>(mtp_tok_d_.p),
                       static_cast<float*>(mtp_stage_prob_d_.p) + step, stream_);
      }
      CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(mtp_stage_ids_d_.p) + step, mtp_tok_d_.p,
                                 sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
      if (!model_.tok_emb_on_gpu() && step + 1 < k1) {
        CUDA_CHECK(cudaMemcpyAsync(argmax_pin_, mtp_tok_d_.p, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok_host = argmax_pin_[0];
      }
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(mtp_stage_ids_pin_ + k0, static_cast<const int32_t*>(mtp_stage_ids_d_.p) + k0,
                             (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(mtp_stage_prob_pin_ + k0, static_cast<const float*>(mtp_stage_prob_d_.p) + k0,
                             (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, stream_));
  if (sampled && q_ids_out && q_probs_out) {
    CUDA_CHECK(cudaMemcpyAsync(mtp_stage_qids_pin_ + (size_t)k0 * Kq,
                               static_cast<const int32_t*>(mtp_stage_qids_d_.p) + (size_t)k0 * Kq,
                               (size_t)cnt * Kq * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(mtp_stage_qprobs_pin_ + (size_t)k0 * Kq,
                               static_cast<const float*>(mtp_stage_qprobs_d_.p) + (size_t)k0 * Kq,
                               (size_t)cnt * Kq * sizeof(float), cudaMemcpyDeviceToHost, stream_));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  for (int i = k0; i < k1; ++i) {
    drafts.push_back(mtp_stage_ids_pin_[i]);
    const float p = std::clamp(mtp_stage_prob_pin_[i], 1e-6f, 1.0f - 1e-6f);
    conf.push_back(std::log(p / (1.0f - p)));
    if (sampled && q_ids_out && q_probs_out) {
      std::memcpy(q_ids_out + (size_t)i * Kq, mtp_stage_qids_pin_ + (size_t)i * Kq, (size_t)Kq * sizeof(int32_t));
      std::memcpy(q_probs_out + (size_t)i * Kq, mtp_stage_qprobs_pin_ + (size_t)i * Kq, (size_t)Kq * sizeof(float));
    }
  }
  mtp_chain_tok_ = mtp_stage_ids_pin_[k1 - 1];
  mtp_chain_n_ = k1;
  seq.mtp_pos = seq.pos;
  return (int)drafts.size();
}

void Ml5Engine::mtp_draft_batch(std::vector<Ml5Seq*>& seqs, const std::vector<int32_t>& toks, int k_draft,
                                std::vector<std::vector<int32_t>>& drafts, std::vector<std::vector<float>>& conf,
                                const std::vector<Ml5SampleSpec>* sd,
                                std::vector<int32_t>* q_ids_out, std::vector<float>* q_probs_out) {
  mtp_chain_seq_ = nullptr;
  const int B = (int)seqs.size();
  drafts.assign(B, {});
  conf.assign(B, {});
  if (!mtp_on_ || B <= 0 || k_draft <= 0) return;
  const int K = std::min(k_draft, mtp_k_);
  const int Kq = sd_topk_;
  const bool any_sd = (sd != nullptr && (int)sd->size() == B);
  if (any_sd && q_ids_out && q_probs_out) {
    q_ids_out->assign((size_t)B * K * Kq, -1);
    q_probs_out->assign((size_t)B * K * Kq, 0.f);
  }
  if (B == 1) {
    if (!seqs[0]->h_last_valid) return;
    const Ml5SampleSpec* s0 = (any_sd && (*sd)[0].temperature > 0.f) ? &(*sd)[0] : nullptr;
    mtp_draft_stage(*seqs[0], toks[0], 0, K, drafts[0], conf[0], s0,
                    (s0 && q_ids_out) ? q_ids_out->data() : nullptr,
                    (s0 && q_probs_out) ? q_probs_out->data() : nullptr);
    return;
  }

  const int D = cfg_.dim;
  const int32_t* vmap = model_.has_any_draft_head() ? model_.draft_vocab_ids() : nullptr;

  std::vector<int64_t> base_pos(B);
  int64_t max_base = 0;
  for (int i = 0; i < B; ++i) {
    base_pos[i] = std::max<int64_t>(0, seqs[i]->pos - 1);
    if (base_pos[i] > max_base) max_base = base_pos[i];
    ensure_mtp_kv_cap(*seqs[i], base_pos[i] + K + 1);
    batch_kv_pin_[i] = static_cast<uint8_t*>(seqs[i]->mtp_kv.p);
    batch_idx_pin_[i] = static_cast<uint8_t*>(seqs[i]->mtp_idx_k.p);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)i * D,
                               seqs[i]->h_last.p, (size_t)D * sizeof(bf16),
                               cudaMemcpyDeviceToDevice, stream_));
  }
  CUDA_CHECK(cudaMemcpyAsync(batch_kv_d_.p, batch_kv_pin_, (size_t)B * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(batch_idx_d_.p, batch_idx_pin_, (size_t)B * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_));

  for (int step = 0; step < K; ++step) {
    int64_t* pos_row = batch_pos_pin_ + (size_t)step * B;
    for (int i = 0; i < B; ++i) pos_row[i] = base_pos[i] + step;
    if (any_sd) {
      Ml5DraftSdParams* sd_row = mtp_sd_params_pin_ + (size_t)step * B;
      for (int i = 0; i < B; ++i) {
        Ml5DraftSdParams sp{};
        const auto& si = (*sd)[i];
        if (si.temperature > 0.f) {
          sp.inv_temp = 1.0f / si.temperature;
          sp.top_p = si.top_p;
          sp.top_k = si.top_k;
          sp.min_p = si.min_p;
          sp.u = (step < 8) ? si.u[step] : 0.5f;
        }
        sd_row[i] = sp;
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(mtp_pos_d_.p, batch_pos_pin_, (size_t)K * B * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
  if (any_sd) {
    CUDA_CHECK(cudaMemcpyAsync(mtp_sd_params_d_.p, mtp_sd_params_pin_,
                               (size_t)K * B * sizeof(Ml5DraftSdParams), cudaMemcpyHostToDevice, stream_));
  }

  std::vector<int32_t> cur_toks = toks;
  if (model_.tok_emb_on_gpu()) {
    std::memcpy(ids_pin_, cur_toks.data(), (size_t)B * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(mtp_tok_d_.p, ids_pin_, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
  }

  const bool can_batch_graph = decode_graph_on_ && experts_.mx_direct_on() && model_.tok_emb_on_gpu() && B <= 8;
  auto tb_of = [&](int64_t p) -> int {
    return (p + 1 <= cfg_.mtp_dsa_topk) ? 0 : (int)(((p + 1 + 2047) / 2048) * 2048);
  };
  const int tb0 = tb_of(max_base);
  const int tb1 = tb_of(max_base + K - 1);

  if (can_batch_graph && tb0 == tb1) {
    const int T_stride = (tb0 > 0) ? tb0 : cfg_.mtp_dsa_topk;
    if (tb0 > 0) ensure_scratch(idx_scores_d_, (size_t)B * (size_t)tb0 * sizeof(float));
    int hit_idx = -1;
    for (int i = 0; i < (int)mtp_batch_graphs_.size(); ++i) {
      const auto& g = mtp_batch_graphs_[i];
      if (g.B == B && g.K == K && g.T_bucket == tb0 && g.sampled == any_sd) {
        hit_idx = i;
        break;
      }
    }
    MtpBatchGraphEntry* hit = nullptr;
    if (hit_idx < 0) {
      if (mtp_batch_graphs_.size() >= 64) {
        auto& old = mtp_batch_graphs_.front();
        if (old.exec) cudaGraphExecDestroy(old.exec);
        if (old.graph) cudaGraphDestroy(old.graph);
        mtp_batch_graphs_.erase(mtp_batch_graphs_.begin());
      }
      CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
      for (int step = 0; step < K; ++step) {
        const int slot_in = step & 1;
        const int slot_out = slot_in ^ 1;
        bf16* h_in = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_in * B * D;
        bf16* h_out = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_out * B * D;
        ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(mtp_tok_d_.p), B, D,
                         static_cast<bf16*>(emb_d_.p), stream_);
        run_mtp_step_batch(seqs, static_cast<const bf16*>(emb_d_.p), h_in, h_out, B, T_stride,
                           static_cast<const int64_t*>(mtp_pos_d_.p) + (size_t)step * B);
        const int lg_v = compute_draft_head(h_out, B, static_cast<float*>(logits_dev_.p));
        if (any_sd) {
          ml5_draft_sample_sparse(static_cast<const float*>(logits_dev_.p), B, lg_v, Kq, vmap,
                                  static_cast<const Ml5DraftSdParams*>(mtp_sd_params_d_.p) + (size_t)step * B,
                                  static_cast<float*>(mtp_sd_tval_d_.p),
                                  static_cast<int32_t*>(mtp_sd_tidx_d_.p),
                                  static_cast<int32_t*>(mtp_tok_d_.p),
                                  static_cast<float*>(mtp_stage_prob_d_.p) + (size_t)step * B,
                                  static_cast<int32_t*>(mtp_stage_qids_d_.p) + (size_t)step * B * Kq,
                                  static_cast<float*>(mtp_stage_qprobs_d_.p) + (size_t)step * B * Kq, stream_);
        } else {
          ml5_draft_pick(static_cast<const float*>(logits_dev_.p), B, lg_v, vmap,
                         static_cast<float*>(draft_pick_part_d_.p),
                         static_cast<int32_t*>(mtp_tok_d_.p),
                         static_cast<float*>(mtp_stage_prob_d_.p) + (size_t)step * B, stream_);
        }
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(mtp_stage_ids_d_.p) + (size_t)step * B,
                                   mtp_tok_d_.p, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
      }
      MtpBatchGraphEntry entry;
      entry.B = B;
      entry.K = K;
      entry.T_bucket = tb0;
      entry.sampled = any_sd;
      CUDA_CHECK(cudaStreamEndCapture(stream_, &entry.graph));
      CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
      mtp_batch_graphs_.push_back(entry);
      hit = &mtp_batch_graphs_.back();
      ++graph_captures_;
    } else {
      if (hit_idx + 1 < (int)mtp_batch_graphs_.size()) {
        MtpBatchGraphEntry e = mtp_batch_graphs_[hit_idx];
        mtp_batch_graphs_.erase(mtp_batch_graphs_.begin() + hit_idx);
        mtp_batch_graphs_.push_back(e);
      }
      hit = &mtp_batch_graphs_.back();
      ++graph_replays_;
    }
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream_));
  } else {
    for (int step = 0; step < K; ++step) {
      const int64_t max_p = max_base + step;
      const int slot_in = step & 1;
      const int slot_out = slot_in ^ 1;
      bf16* h_in = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_in * B * D;
      bf16* h_out = static_cast<bf16*>(mtp_h_ping_d_.p) + (size_t)slot_out * B * D;

      if (model_.tok_emb_on_gpu()) {
        ml5_embed_gather(model_.tok_embeddings(), static_cast<const int32_t*>(mtp_tok_d_.p), B, D,
                         static_cast<bf16*>(emb_d_.p), stream_);
      } else {
        embed_tokens(cur_toks.data(), B, static_cast<bf16*>(emb_d_.p));
      }

      run_mtp_step_batch(seqs, static_cast<const bf16*>(emb_d_.p), h_in, h_out, B, (int)(max_p + 1),
                         static_cast<const int64_t*>(mtp_pos_d_.p) + (size_t)step * B);
      const int lg_v = compute_draft_head(h_out, B, static_cast<float*>(logits_dev_.p));

      if (any_sd) {
        ml5_draft_sample_sparse(static_cast<const float*>(logits_dev_.p), B, lg_v, Kq, vmap,
                                static_cast<const Ml5DraftSdParams*>(mtp_sd_params_d_.p) + (size_t)step * B,
                                static_cast<float*>(mtp_sd_tval_d_.p),
                                static_cast<int32_t*>(mtp_sd_tidx_d_.p),
                                static_cast<int32_t*>(mtp_tok_d_.p),
                                static_cast<float*>(mtp_stage_prob_d_.p) + (size_t)step * B,
                                static_cast<int32_t*>(mtp_stage_qids_d_.p) + (size_t)step * B * Kq,
                                static_cast<float*>(mtp_stage_qprobs_d_.p) + (size_t)step * B * Kq, stream_);
      } else {
        ml5_draft_pick(static_cast<const float*>(logits_dev_.p), B, lg_v, vmap,
                       static_cast<float*>(draft_pick_part_d_.p),
                       static_cast<int32_t*>(mtp_tok_d_.p),
                       static_cast<float*>(mtp_stage_prob_d_.p) + (size_t)step * B, stream_);
      }
      CUDA_CHECK(cudaMemcpyAsync(static_cast<int32_t*>(mtp_stage_ids_d_.p) + (size_t)step * B,
                                 mtp_tok_d_.p, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
      if (!model_.tok_emb_on_gpu() && step + 1 < K) {
        CUDA_CHECK(cudaMemcpyAsync(argmax_pin_, mtp_tok_d_.p, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_toks.assign(argmax_pin_, argmax_pin_ + B);
      }
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(mtp_stage_ids_pin_, mtp_stage_ids_d_.p,
                             (size_t)K * B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaMemcpyAsync(mtp_stage_prob_pin_, mtp_stage_prob_d_.p,
                             (size_t)K * B * sizeof(float), cudaMemcpyDeviceToHost, stream_));
  if (any_sd && q_ids_out && q_probs_out) {
    CUDA_CHECK(cudaMemcpyAsync(mtp_stage_qids_pin_, mtp_stage_qids_d_.p,
                               (size_t)K * B * Kq * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(mtp_stage_qprobs_pin_, mtp_stage_qprobs_d_.p,
                               (size_t)K * B * Kq * sizeof(float), cudaMemcpyDeviceToHost, stream_));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));

  for (int i = 0; i < B; ++i) {
    drafts[i].resize(K);
    conf[i].resize(K);
    for (int step = 0; step < K; ++step) {
      drafts[i][step] = mtp_stage_ids_pin_[step * B + i];
      const float p = std::clamp(mtp_stage_prob_pin_[step * B + i], 1e-6f, 1.0f - 1e-6f);
      conf[i][step] = std::log(p / (1.0f - p));
      if (any_sd && q_ids_out && q_probs_out) {
        const size_t src_off = ((size_t)step * B + i) * Kq;
        const size_t dst_off = ((size_t)i * K + step) * Kq;
        std::memcpy(q_ids_out->data() + dst_off, mtp_stage_qids_pin_ + src_off, (size_t)Kq * sizeof(int32_t));
        std::memcpy(q_probs_out->data() + dst_off, mtp_stage_qprobs_pin_ + src_off, (size_t)Kq * sizeof(float));
      }
    }
    seqs[i]->mtp_pos = seqs[i]->pos;
  }
}

}  // namespace hive::ml5
