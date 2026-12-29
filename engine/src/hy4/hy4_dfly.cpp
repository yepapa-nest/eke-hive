// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 / Hy4.1 Flash DFly2 & DFly2.1 5-layer speculative drafter (`model.dfly_layers.*`):
//   - DFly2:   block_size = 6 (Q = 6), slot0 fusion, hidden_correction, shared BF16 lm_head
//   - DFly2.1: block_size = 8, sample_from_anchor (Q = steps <= 7), fuse012 (gate/gate1/gate2),
//              single batched private FP8 lm_head pass, sequential native INT4 low-rank logit_correction
//              with slot_scale, and 3200-dim confidence_head_with_lc.
//   Packed contiguous H2D/D2H metadata & output slabs, precomputed M-RoPE coefficients, zero-transpose
//   absorbed MLA + fused triple/gated-sigmoid projections, flat MRU CUDA Graph cache, zero host heap allocs.
#include "hive/hy4/hy4_dfly.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "hive/hy4/hy4_attn.h"
#include "hive/hy4/hy4_engine.h"
#include "hive/hy4/hy4_kernels.h"
#include "hive/model_kernels.h"

namespace hive::hy4 {

namespace {
template <class T>
T* alloc_pinned(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMallocHost(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}

inline bool dfly_zero_transpose_on() {
  static const bool on = !(getenv("HIVE_HY4_ZERO_TRANSPOSE") && strcmp(getenv("HIVE_HY4_ZERO_TRANSPOSE"), "0") == 0);
  return on;
}
}  // namespace

Hy4Dfly::Hy4Dfly(Hy4Model& model, Hy4KvFmt kv_fmt) : model_(model), kv_fmt_(kv_fmt) {
  const Hy4Config& c = model.cfg();
  if (!model.has_dfly()) return;
  enabled_ = true;
  fuse012_ = c.dfly_fuse012;
  sample_from_anchor_ = c.dfly_sample_from_anchor;
  use_logit_corr_ = c.dfly_enable_logit_correction;
  has_own_lm_head_ = c.dfly_has_own_lm_head && model.dfly().own_lm_head.w_buf.p != nullptr;
  conf_with_lc_ = model.dfly().conf_with_lc;
  block_size_ = c.dfly_block_size;
  mask_tok_ = c.dfly_mask_token_id;
  n_layers_ = c.dfly_layers;
  H_ = c.hidden;
  V_ = c.vocab;
  I_ = c.dfly_inter;
  hc_I_ = c.dfly_hc_inter;
  lc_I_ = c.dfly_lc_inter;
  lc_R_ = c.dfly_lc_rank;
  n_heads_ = c.sparse_heads;  // 32
  q_lora_ = c.q_lora;
  kv_lora_ = c.kv_lora;
  qk_nope_ = c.qk_nope;
  qk_rope_ = c.qk_rope;
  v_head_ = c.v_head;

  HIVE_CHECK(block_size_ <= kMaxSteps && n_layers_ <= kMaxMetaLayers,
             "Hy4Dfly block_size/n_layers exceeds packed metadata capacity");

  tgt_sparse_idx_.resize(n_layers_);
  for (int i = 0; i < n_layers_; ++i) {
    const int tl = c.dfly_target_layers[i];
    HIVE_CHECK(tl >= 0 && tl < c.n_layers && c.sparse_idx[tl] >= 0, "DFly target layer must be a sparse layer");
    tgt_sparse_idx_[i] = c.sparse_idx[tl];
  }

  // Cache minimum dequant scratch bytes once so prepare_graphs() is an O(1) check.
  min_tmp_bytes_ = (size_t)kMaxBatch * std::max(1, block_size_) * (size_t)std::max(H_, I_) * 2 + 65536;
  for (const auto& lw : model_.dfly().layers) {
    for (const Hy4Linear* w : {&lw.attn.linear_gate, &lw.attn.q_b, &lw.attn.o_proj, &lw.mlp_gate, &lw.mlp_up, &lw.mlp_down})
      if (w->is_fp8) min_tmp_bytes_ = std::max(min_tmp_bytes_, (size_t)w->N * w->K * sizeof(bf16));
  }

  const int max_S = kMaxBatch;
  const int max_steps = std::max(1, block_size_ - 1);
  const int max_Q = max_S * block_size_;

  s_meta_h_ = alloc_pinned<SingleMeta>(1);
  b_meta_h_ = alloc_pinned<BatchMeta>(1);
  s_meta_d_.alloc(sizeof(SingleMeta));
  b_meta_d_.alloc(sizeof(BatchMeta));

  rope_coeff_d_.alloc((size_t)max_Q * (size_t)(qk_rope_ / 2) * sizeof(float2));
  h_d_.alloc((size_t)max_Q * H_ * 2);
  ln_d_.alloc((size_t)max_Q * H_ * 2);
  sub_d_.alloc((size_t)max_Q * H_ * 2);
  h_last_batch_d_.alloc((size_t)max_S * H_ * 2);
  fusion_cat_d_.alloc((size_t)max_S * 2 * H_ * 2);
  fusion_out_d_.alloc((size_t)max_S * H_ * 2);

  q_a_d_.alloc((size_t)max_Q * q_lora_ * 2);
  q_b_d_.alloc((size_t)max_Q * n_heads_ * (qk_nope_ + qk_rope_) * 2);
  q_nope_d_.alloc((size_t)max_Q * n_heads_ * qk_nope_ * 2);
  q_pe_d_.alloc((size_t)max_Q * n_heads_ * qk_rope_ * 2);
  q_abs_d_.alloc((size_t)max_Q * n_heads_ * kv_lora_ * 2);
  kv_a_d_.alloc((size_t)max_Q * (kv_lora_ + qk_rope_) * 2);
  draft_kv_c_d_.alloc((size_t)max_Q * kv_lora_ * 2);
  draft_k_pe_d_.alloc((size_t)max_Q * qk_rope_ * 2);
  o_lat_d_.alloc((size_t)max_Q * n_heads_ * kv_lora_ * 2);
  attn_out_d_.alloc((size_t)max_Q * n_heads_ * v_head_ * 2);
  gate_d_.alloc((size_t)max_Q * n_heads_ * v_head_ * 2);

  mlp_g_d_.alloc((size_t)max_Q * I_ * 2);
  mlp_u_d_.alloc((size_t)max_Q * I_ * 2);
  mlp_mid_d_.alloc((size_t)max_Q * I_ * 2);

  const int corr_I = use_logit_corr_ ? lc_I_ : hc_I_;
  hc_cat_d_.alloc((size_t)max_S * 2 * H_ * 2);
  hc_g_d_.alloc((size_t)max_S * corr_I * 2);
  hc_u_d_.alloc((size_t)max_S * corr_I * 2);
  hc_mid_d_.alloc((size_t)max_S * corr_I * 2);
  hc_out_d_.alloc((size_t)max_S * H_ * 2);
  prev_emb_d_.alloc((size_t)max_S * H_ * 2);
  if (use_logit_corr_) {
    lc_low_d_.alloc((size_t)max_S * lc_R_ * 2);
    step_h_d_.alloc((size_t)max_Q * H_ * 2);
    const size_t n_blks = (size_t)(V_ + 255) / 256;
    lc_blk_val_d_.alloc((size_t)max_S * n_blks * sizeof(float));
    lc_blk_idx_d_.alloc((size_t)max_S * n_blks * sizeof(int32_t));
    tree_blk_val_d_.alloc((size_t)kTreeMaxBr * n_blks * 8u * sizeof(float));
    tree_blk_idx_d_.alloc((size_t)kTreeMaxBr * n_blks * 8u * sizeof(int32_t));
    tree_step0_d_.alloc(sizeof(TreeStep0Out));
    tree_roll_in_d_.alloc(sizeof(TreeRolloutIn));
    tree_roll_out_d_.alloc(sizeof(TreeRolloutOut));
    tree_step0_h_ = alloc_pinned<TreeStep0Out>(1);
    tree_roll_in_h_ = alloc_pinned<TreeRolloutIn>(1);
    tree_roll_out_h_ = alloc_pinned<TreeRolloutOut>(1);
  }

  // Pre-allocate logits for S=8 * max_steps (27 MiB for DFly2.1) or S=max_S (15 MiB for DFly2); grows on demand for S>8.
  ensure_logits(use_logit_corr_ ? (std::min(max_S, 8) * max_steps) : max_S);

  const size_t samp_words = 3 * (size_t)max_S + 2 * (size_t)max_S * kSampNC + 1;
  samp_cands_d_.alloc(samp_words * sizeof(int32_t));
  samp_ws_d_.alloc(k::sample_cands_ws_bytes(max_S));
  samp_params_d_.alloc(sizeof(SampParams));
  s_out_d_.alloc(sizeof(SingleSampOut));
  b_greedy_out_d_.alloc(sizeof(BatchGreedyOut));
  b_samp_out_d_.alloc(sizeof(BatchSampOut));
  samp_params_h_ = alloc_pinned<SampParams>(1);
  s_out_h_ = alloc_pinned<SingleSampOut>(1);
  b_greedy_out_h_ = alloc_pinned<BatchGreedyOut>(1);
  b_samp_out_h_ = alloc_pinned<BatchSampOut>(1);

  graphs_.reserve(32);
}

Hy4Dfly::~Hy4Dfly() {
  for (auto& entry : graphs_) if (entry.exec) cudaGraphExecDestroy(entry.exec);
  for (void* p : {(void*)s_meta_h_, (void*)b_meta_h_, (void*)samp_params_h_, (void*)s_out_h_,
                  (void*)b_greedy_out_h_, (void*)b_samp_out_h_, (void*)tree_step0_h_,
                  (void*)tree_roll_in_h_, (void*)tree_roll_out_h_}) {
    if (p) cudaFreeHost(p);
  }
}

void Hy4Dfly::clear_graphs() {
  for (auto& entry : graphs_) if (entry.exec) CUDA_CHECK(cudaGraphExecDestroy(entry.exec));
  graphs_.clear();
  last_graph_exec_[0] = last_graph_exec_[1] = nullptr;
  last_graph_key_[0] = last_graph_key_[1] = {~0ULL, ~0ULL};
}

void Hy4Dfly::ensure_logits(int rows) {
  if ((size_t)rows <= logits_cap_rows_) return;
  clear_graphs();
  logits_d_.alloc((size_t)rows * V_ * sizeof(float));
  logits_cap_rows_ = (size_t)rows;
}

void Hy4Dfly::prepare_graphs(DevBuf& tmp) {
  if (tmp.n < min_tmp_bytes_) tmp.alloc(min_tmp_bytes_);
  if (graph_tmp_ != tmp.p) {
    clear_graphs();
    graph_tmp_ = tmp.p;
  }
}

template <class Fn>
void Hy4Dfly::gpu_region(int batch, int region, int aux, int steps, cudaStream_t st, Fn&& body, uint64_t extra) {
  static const bool off = getenv("HIVE_NO_GRAPH") && strcmp(getenv("HIVE_NO_GRAPH"), "0") != 0;
  if (off) { ++graph_eager_; body(); return; }
  const GraphKey key{
      (static_cast<uint64_t>(static_cast<uint32_t>(batch)) << 36) |
      (static_cast<uint64_t>(static_cast<uint32_t>(region) & 0xFFFu) << 24) |
      (static_cast<uint64_t>(static_cast<uint32_t>(aux) & 0xFFFu) << 12) |
      static_cast<uint64_t>(static_cast<uint32_t>(steps) & 0xFFFu),
      extra};
  // 2-entry MRU hit (covers alternating region-31 + region-33/34 in propose_tree with 0 table scan).
  if (last_graph_exec_[0] != nullptr && key == last_graph_key_[0]) {
    CUDA_CHECK(cudaGraphLaunch(last_graph_exec_[0], st));
    ++graph_replays_;
    return;
  }
  if (last_graph_exec_[1] != nullptr && key == last_graph_key_[1]) {
    std::swap(last_graph_key_[0], last_graph_key_[1]);
    std::swap(last_graph_exec_[0], last_graph_exec_[1]);
    CUDA_CHECK(cudaGraphLaunch(last_graph_exec_[0], st));
    ++graph_replays_;
    return;
  }
  GraphEntry* gp = nullptr;
  for (auto& e : graphs_) {
    if (e.key == key) { gp = &e; break; }
  }
  if (!gp) {
    graphs_.push_back(GraphEntry{key, nullptr, false, false});
    gp = &graphs_.back();
  }
  if (!gp->seen || gp->disabled) {
    gp->seen = true;
    ++graph_eager_;
    body();
    return;
  }
  if (!gp->exec) {
    cudaGraph_t captured = nullptr;
    cudaError_t status = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
      try { body(); }
      catch (...) {
        cudaStreamEndCapture(st, &captured);
        if (captured) cudaGraphDestroy(captured);
        (void)cudaGetLastError();
        throw;
      }
      status = cudaStreamEndCapture(st, &captured);
      if (status == cudaSuccess) status = cudaGraphInstantiate(&gp->exec, captured, 0);
      if (captured) CUDA_CHECK(cudaGraphDestroy(captured));
    }
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      gp->disabled = true;
      ++graph_eager_;
      body();
      return;
    }
    ++graph_captures_;
  }
  last_graph_key_[1] = last_graph_key_[0];
  last_graph_exec_[1] = last_graph_exec_[0];
  last_graph_key_[0] = key;
  last_graph_exec_[0] = gp->exec;
  CUDA_CHECK(cudaGraphLaunch(gp->exec, st));
  ++graph_replays_;
}

void Hy4Dfly::run_dfly_layers(int S, int Q, const void* const* kvc_ptrs_d, const bf16* const* kpe_ptrs_d,
                              const int32_t* const* hidx_ptrs_d, const int32_t* hn_d, const uint8_t* dense_d,
                              const int32_t* pos3d_d, int n_splits, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  const Hy4Config& c = model_.cfg();
  const Hy4DflyWeights& dw = model_.dfly();
  const int M = S * Q;
  const float scale = 1.0f / std::sqrt((float)(qk_nope_ + qk_rope_));
  const bool zero_trans = dfly_zero_transpose_on();
  const int q_head = qk_nope_ + qk_rope_;

  // Precompute M-RoPE (cos, sin) ONCE for all 5 DFly layers (5x fewer FP64 pow/sincos).
  hy4_mrope_coefficients(pos3d_d, M, 3, c.sparse_rope_theta,
                         c.mrope_section[0], c.mrope_section[1], c.mrope_section[2],
                         rope_coeff_d_.as<float2>(), st);

  for (int li = 0; li < n_layers_; ++li) {
    const Hy4DflyLayerWeights& lw = dw.layers[li];
    const size_t loff = (size_t)li * S;
    hy4_rmsnorm(h_d_.as<bf16>(), lw.in_norm.as<bf16>(), ln_d_.as<bf16>(), M, H_, c.rms_eps, st);
    hy4_linear_triple(lw.attn.linear_gate, lw.attn.q_a, lw.attn.kv_a, ln_d_.as<bf16>(), M,
                      gate_d_.as<bf16>(), q_a_d_.as<bf16>(), kv_a_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_rmsnorm(q_a_d_.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), q_a_d_.as<bf16>(), M, q_lora_, c.rms_eps, st);
    hy4_linear(lw.attn.q_b, q_a_d_.as<bf16>(), M, q_b_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_split_kv_a_norm(kv_a_d_.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), draft_kv_c_d_.as<bf16>(), draft_k_pe_d_.as<bf16>(),
                        M, c.rms_eps, st);

    if (M == 1) {
      hy4_q_abs_gemv(q_b_d_.as<bf16>(), lw.attn.w_uk.as<bf16>(), M, n_heads_, q_pe_d_.as<bf16>(), q_abs_d_.as<bf16>(), st);
    } else if (zero_trans && qk_nope_ == 192 && qk_rope_ == 64) {
      hy4_extract_q_pe(q_b_d_.as<bf16>(), M, n_heads_, q_pe_d_.as<bf16>(), st);
      blas.gemm_bf16_nn_batched_ld(q_b_d_.as<bf16>(), n_heads_ * q_head, q_head,
                                   lw.attn.w_uk.as<bf16>(), kv_lora_, (long)qk_nope_ * kv_lora_,
                                   q_abs_d_.as<bf16>(), n_heads_ * kv_lora_, kv_lora_,
                                   M, kv_lora_, qk_nope_, n_heads_);
    } else {
      hy4_split_q_b(q_b_d_.as<bf16>(), M, n_heads_, q_nope_d_.as<bf16>(), q_pe_d_.as<bf16>(), st);
      blas.gemm_bf16_nn_batched(q_nope_d_.as<bf16>(), (long)M * qk_nope_, lw.attn.w_uk.as<bf16>(), (long)qk_nope_ * kv_lora_,
                                o_lat_d_.as<bf16>(), (long)M * kv_lora_, M, kv_lora_, qk_nope_, n_heads_);
      hy4_transpose_hm_to_mh(o_lat_d_.as<bf16>(), q_abs_d_.as<bf16>(), n_heads_, M, kv_lora_, st);
    }
    hy4_mrope_inplace(q_pe_d_.as<bf16>(), n_heads_, qk_rope_, 0, draft_k_pe_d_.as<bf16>(), qk_rope_, 0,
                      pos3d_d, M, c.sparse_rope_theta,
                      c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st, rope_coeff_d_.as<float2>());

    hy4_dfly_mla_attn_batch_splits(q_abs_d_.as<bf16>(), q_pe_d_.as<bf16>(),
                                   kvc_ptrs_d + loff, kpe_ptrs_d + loff,
                                   hidx_ptrs_d + loff, hn_d + loff, dense_d + loff, n_splits,
                                   draft_kv_c_d_.as<bf16>(), draft_k_pe_d_.as<bf16>(),
                                   lw.attn.sinks.as<float>(), S, Q, n_heads_, scale, o_lat_d_.as<bf16>(), st, kv_fmt_);

    if (M <= 8) {
      hy4_o_v_gated_gemv(o_lat_d_.as<bf16>(), lw.attn.w_uv.as<bf16>(), gate_d_.as<bf16>(), M, n_heads_,
                         attn_out_d_.as<bf16>(), st);
      hy4_linear(lw.attn.o_proj, attn_out_d_.as<bf16>(), M, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    } else if (zero_trans) {
      blas.gemm_bf16_batched_ld(o_lat_d_.as<bf16>(), n_heads_ * kv_lora_, kv_lora_,
                                lw.attn.w_uv.as<bf16>(), kv_lora_, (long)v_head_ * kv_lora_,
                                attn_out_d_.as<bf16>(), n_heads_ * v_head_, v_head_,
                                M, v_head_, kv_lora_, n_heads_);
      hy4_linear_gated_sigmoid(lw.attn.o_proj, attn_out_d_.as<bf16>(), gate_d_.as<bf16>(), M,
                               sub_d_.as<bf16>(), blas, dequant_tmp, st);
    } else {
      hy4_transpose_mh_to_hm(o_lat_d_.as<bf16>(), q_abs_d_.as<bf16>(), M, n_heads_, kv_lora_, st);
      blas.gemm_bf16_batched(q_abs_d_.as<bf16>(), (long)M * kv_lora_, lw.attn.w_uv.as<bf16>(), (long)v_head_ * kv_lora_,
                             mlp_g_d_.as<bf16>(), (long)M * v_head_, M, v_head_, kv_lora_, n_heads_);
      hy4_transpose_hm_to_mh(mlp_g_d_.as<bf16>(), attn_out_d_.as<bf16>(), n_heads_, M, v_head_, st);
      hy4_sigmoid_gate_mul(attn_out_d_.as<bf16>(), gate_d_.as<bf16>(), M, n_heads_ * v_head_, st);
      hy4_linear(lw.attn.o_proj, attn_out_d_.as<bf16>(), M, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    }

    if (lw.attn.post_proj_norm.p) {
      hy4_rmsnorm(sub_d_.as<bf16>(), lw.attn.post_proj_norm.as<bf16>(), sub_d_.as<bf16>(), M, H_, c.rms_eps, st);
    }
    hy4_add_bf16(h_d_.as<bf16>(), sub_d_.as<bf16>(), h_d_.as<bf16>(), M * H_, st);

    hy4_rmsnorm(h_d_.as<bf16>(), lw.post_attn_norm.as<bf16>(), ln_d_.as<bf16>(), M, H_, c.rms_eps, st);
    hy4_fp8_gu_silu_gemv(ln_d_.as<bf16>(), lw.mlp_gate, lw.mlp_up, mlp_mid_d_.as<bf16>(),
                         mlp_g_d_.as<bf16>(), mlp_u_d_.as<bf16>(), M, blas, dequant_tmp, st);
    hy4_linear(lw.mlp_down, mlp_mid_d_.as<bf16>(), M, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_add_bf16(h_d_.as<bf16>(), sub_d_.as<bf16>(), h_d_.as<bf16>(), M * H_, st);
  }
}

int Hy4Dfly::draft_stage(const Hy4Seq& seq, int32_t anchor_tok, int k0, int k1, int total_steps,
                         std::vector<int32_t>& out_tokens, std::vector<float>& out_conf,
                         Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                         const Hy4DraftSampling* sd, std::vector<hive::spec::Dist>* out_qd) {
  if (!enabled_ || !use_logit_corr_ || !sample_from_anchor_ || !seq.h_last_valid || seq.pos <= 0 || total_steps <= 0) {
    return 0;
  }
  const int max_steps = std::min(total_steps, block_size_ - 1);
  k1 = std::min(k1, max_steps);
  if (k0 < 0 || k1 <= k0 || seq.pos + max_steps > seq.cap) return k0;

  const bool do_sample = (sd != nullptr && out_qd != nullptr && sd->temperature > 0.f && sd->rng != nullptr);
  const Hy4Config& c = model_.cfg();
  const Hy4DflyWeights& dw = model_.dfly();
  const int NC = kSampNC;
  int32_t* s_next = samp_cands_d_.as<int32_t>();
  float* s_mx = reinterpret_cast<float*>(s_next + 1);
  float* s_sum = s_mx + 1;
  int32_t* s_idx = reinterpret_cast<int32_t*>(s_sum + 1);
  float* s_val = reinterpret_cast<float*>(s_idx + NC);
  int32_t* s_fb = reinterpret_cast<int32_t*>(s_val + NC);
  const SampParams* sp_d = samp_params_d_.as<SampParams>();
  const SingleMeta* sm_d = s_meta_d_.as<SingleMeta>();
  SingleSampOut* so_d = s_out_d_.as<SingleSampOut>();

  auto run_lc_step = [&](int step) {
    const bf16* h_row = h_d_.as<bf16>() + (size_t)step * H_;
    const int32_t* prev_tok_d = (step == 0) ? sm_d->ids : (so_d->argmax + (step - 1));
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), 1, H_, st);
    hy4_rmsnorm_concat2(h_row, dw.lc_hidden_norm.as<bf16>(), prev_emb_d_.as<bf16>(), dw.lc_embed_norm.as<bf16>(),
                        hc_cat_d_.as<bf16>(), H_, c.rms_eps, st);
    hy4_int4_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.lc_gate_proj, dw.lc_up_proj, 1, hc_mid_d_.as<bf16>(), st);
    hy4_int4_gemv_scaled(hc_mid_d_.as<bf16>(), dw.lc_down_proj, 1,
                         dw.lc_slot_scale.p ? dw.lc_slot_scale.as<float>() : nullptr, step, lc_low_d_.as<bf16>(), st);
    float* step_logits = logits_d_.as<float>() + (size_t)step * V_;
    if (do_sample) {
      if (dw.lc_out_proj.K == 128) {
        hy4_int4_out_proj_add_write_max(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits,
                                        s_next, s_mx, lc_blk_val_d_.as<float>(), lc_blk_idx_d_.as<int32_t>(), st);
        k::sample_cands_fast_from_max(step_logits, 1, V_, NC, sp_d->cands_it,
                                      samp_ws_d_.p, samp_ws_d_.n, s_mx, s_sum, s_idx, s_val, s_fb, st);
      } else {
        hy4_int4_out_proj_add(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits, st);
        k::sample_cands_fast(step_logits, 1, V_, NC, sp_d->cands_it, false,
                             samp_ws_d_.p, samp_ws_d_.n, s_next, s_mx, s_sum, s_idx, s_val, s_fb, st);
      }
      hy4_dfly_sample_draw(s_next, s_mx, s_sum, s_idx, s_val, s_fb,
                           sp_d->it, sp_d->top_p, sp_d->min_p, sp_d->top_k, sp_d->u,
                           1, NC, step,
                           so_d->argmax, so_d->mx, so_d->argmax_id, so_d->keep,
                           so_d->ids, so_d->probs, st);
    } else {
      if (dw.lc_out_proj.K == 128) {
        hy4_int4_out_proj_add_argmax(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits,
                                     so_d->argmax + step,
                                     lc_blk_val_d_.as<float>(), lc_blk_idx_d_.as<int32_t>(), st);
      } else {
        hy4_int4_out_proj_add(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits, st);
        k::argmax_rows(step_logits, 1, V_, so_d->argmax + step, st);
      }
    }
    if (dw.conf_w.p) {
      if (conf_with_lc_) {
        hy4_dfly_confidence_lc(h_row, H_, lc_low_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                               so_d->conf + step, H_, lc_R_, 1, st);
      } else {
        hy4_dfly_confidence(h_row, dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                            so_d->conf + step, H_, st, 1);
      }
    }
  };

  if (k0 == 0) {
    out_tokens.clear();
    out_conf.clear();
    if (out_qd) out_qd->clear();
    const int Q = max_steps;
    HIVE_CHECK(Q <= kMaxSteps, "Hy4Dfly::draft_stage steps exceeds kMaxSteps");
    ensure_logits(Q);
    prepare_graphs(dequant_tmp);

    s_meta_h_->ids[0] = anchor_tok;
    for (int i = 1; i < Q; ++i) s_meta_h_->ids[i] = mask_tok_;
    for (int i = 0; i < Q; ++i) {
      const int32_t rp = static_cast<int32_t>(seq.pos + seq.rope_delta + i);
      s_meta_h_->pos3d[3 * i + 0] = rp;
      s_meta_h_->pos3d[3 * i + 1] = rp;
      s_meta_h_->pos3d[3 * i + 2] = rp;
    }

    HIVE_CHECK(seq.kv_fmt == kv_fmt_, "DFly target KV format mismatch");
    int max_hist = 0;
    for (int li = 0; li < n_layers_; ++li) {
      const int si = tgt_sparse_idx_[li];
      const bool dense = (seq.pos <= c.dfly_target_topk) || (seq.dfly_last_topk_n[li] <= 0);
      const int hn = dense ? (int)seq.pos : seq.dfly_last_topk_n[li];
      s_meta_h_->tgt_kvc[li] = seq.sp_kv_c[si].p;
      s_meta_h_->tgt_kpe[li] = seq.sp_k_pe[si].as<bf16>();
      s_meta_h_->hist_idx[li] = dense ? nullptr : seq.dfly_last_topk[li].as<int32_t>();
      s_meta_h_->hist_n[li] = hn;
      s_meta_h_->dense[li] = dense ? 1 : 0;
      if (hn > max_hist) max_hist = hn;
    }
    const int n_splits = hy4_dfly_mla_splits(1, Q, n_heads_, max_hist);

    // Single 496 B H2D slab replaces 7 separate cudaMemcpyAsync calls!
    CUDA_CHECK(cudaMemcpyAsync(s_meta_d_.p, s_meta_h_, sizeof(SingleMeta), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(h_last_batch_d_.p, seq.h_last.p, (size_t)H_ * sizeof(bf16), cudaMemcpyDeviceToDevice, st));

    if (do_sample) {
      const float it = 1.0f / sd->temperature;
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      for (int step = 0; step < k1; ++step) samp_params_h_->u[step] = u01(*sd->rng);
      samp_params_h_->cands_it[0] = it;
      samp_params_h_->it[0] = it;
      samp_params_h_->top_p[0] = sd->top_p;
      samp_params_h_->min_p[0] = sd->min_p;
      samp_params_h_->top_k[0] = sd->top_k;
      const size_t sp_bytes = offsetof(SampParams, u) + (size_t)k1 * sizeof(double);
      CUDA_CHECK(cudaMemcpyAsync(samp_params_d_.p, samp_params_h_, sp_bytes, cudaMemcpyHostToDevice, st));
    }

    // ONE single CUDA Graph covering embed + fuse012 + all 5 DFly layers + final_norm + own_lm_head + steps [0..k1-1]!
    gpu_region(1, do_sample ? 12 : 11, (n_splits << 4) | Q, k1, st, [&] {
      hy4_embed_lookup(model_.embed_tokens().as<bf16>(), sm_d->ids, h_d_.as<bf16>(), Q, H_, st);
      hy4_rmsnorm_concat2(h_d_.as<bf16>(), dw.fusion_enorm.as<bf16>(), h_last_batch_d_.as<bf16>(), dw.fusion_hnorm.as<bf16>(),
                          fusion_cat_d_.as<bf16>(), H_, c.rms_eps, st);
      hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), 1, H_, 2 * H_, blas, st);
      if (fuse012_) {
        hy4_dfly_fuse012_add(h_d_.as<bf16>(), 1, Q, H_, dw.fusion_gate.as<bf16>(), dw.fusion_gate1.as<bf16>(),
                             dw.fusion_gate2.as<bf16>(), fusion_out_d_.as<bf16>(), st);
      } else {
        hy4_gated_residual_add(h_d_.as<bf16>(), dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), H_, st);
      }

      run_dfly_layers(1, Q, sm_d->tgt_kvc, sm_d->tgt_kpe, sm_d->hist_idx, sm_d->hist_n, sm_d->dense,
                      sm_d->pos3d, n_splits, blas, dequant_tmp, st);

      hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), Q, H_, c.rms_eps, st);
      if (has_own_lm_head_) {
        hy4_linear_f32out(dw.own_lm_head, h_d_.as<bf16>(), Q, logits_d_.as<float>(), blas, dequant_tmp, st);
      } else {
        hy4_linear_f32out(model_.lm_head(), h_d_.as<bf16>(), Q, logits_d_.as<float>(), blas, dequant_tmp, st);
      }
      for (int step = 0; step < k1; ++step) run_lc_step(step);
    });

    stage_seq_ = &seq;
    stage_pos_ = seq.pos;
    stage_steps_ = Q;
    stage_done_ = k1;
    stage_do_sample_ = do_sample;
  } else {
    if (stage_seq_ != &seq || stage_pos_ != seq.pos || stage_done_ != k0 || stage_do_sample_ != do_sample || k1 > stage_steps_) {
      return k0;
    }
    if (do_sample) {
      std::uniform_real_distribution<double> u01(0.0, 1.0);
      for (int step = k0; step < k1; ++step) samp_params_h_->u[step] = u01(*sd->rng);
      CUDA_CHECK(cudaMemcpyAsync(samp_params_d_.as<SampParams>()->u + k0, samp_params_h_->u + k0,
                                 (size_t)(k1 - k0) * sizeof(double), cudaMemcpyHostToDevice, st));
    }
    gpu_region(1, do_sample ? 22 : 21, k0, k1, st, [&] {
      for (int step = k0; step < k1; ++step) run_lc_step(step);
    });
    stage_done_ = k1;
  }

  // Single packed D2H copy (128 B greedy or 8.5 KiB sampled; replaces 2-7 separate cudaMemcpyAsync calls).
  const size_t d2h_bytes = do_sample ? sizeof(SingleSampOut) : offsetof(SingleSampOut, mx);
  CUDA_CHECK(cudaMemcpyAsync(s_out_h_, s_out_d_.p, d2h_bytes, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  out_tokens.resize(k1);
  out_conf.resize(k1);
  if (do_sample) out_qd->resize(k1);
  const float it = do_sample ? (1.0f / sd->temperature) : 1.0f;
  for (int step = k0; step < k1; ++step) {
    out_tokens[step] = s_out_h_->argmax[step];
    out_conf[step] = dw.conf_w.p ? s_out_h_->conf[step] : 5.0f;
    if (do_sample) {
      const int keep = std::clamp<int>(s_out_h_->keep[step], 0, NC);
      hive::spec::Dist& dist = (*out_qd)[step];
      if (keep <= 0) {
        dist = hive::spec::dist_point(s_out_h_->argmax[step]);
      } else {
        dist.dense = false;
        dist.V = V_;
        dist.it = it;
        dist.mx = s_out_h_->mx[step];
        dist.min_p = sd->min_p;
        dist.argmax = s_out_h_->argmax_id[step];
        dist.kept.resize(keep);
        double total = 0.0;
        for (int i = 0; i < keep; ++i) {
          const int32_t tid = s_out_h_->ids[step * NC + i];
          const float pr = s_out_h_->probs[step * NC + i];
          dist.kept[i] = {tid, pr};
          total += static_cast<double>(pr);
        }
        dist.total = total;
      }
    }
  }
  return k1;
}

void Hy4Dfly::draft(const Hy4Seq& seq, int32_t anchor_tok, int n_drafts, std::vector<int32_t>& out_tokens,
                    std::vector<float>& out_conf, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                    const Hy4DraftSampling* sd, std::vector<hive::spec::Dist>* out_qd) {
  if (use_logit_corr_ && sample_from_anchor_) {
    out_tokens.clear();
    out_conf.clear();
    if (out_qd) out_qd->clear();
    if (!enabled_ || !seq.h_last_valid || seq.pos <= 0 || n_drafts <= 0) return;
    const int steps = std::min(n_drafts, block_size_ - 1);
    (void)draft_stage(seq, anchor_tok, 0, steps, steps, out_tokens, out_conf, blas, dequant_tmp, st, sd, out_qd);
    return;
  }
  stage_seq_ = nullptr;
  out_tokens.clear();
  out_conf.clear();
  if (out_qd) out_qd->clear();
  if (!enabled_ || !seq.h_last_valid || seq.pos <= 0 || n_drafts <= 0) return;
  const bool do_sample = (sd != nullptr && out_qd != nullptr && sd->temperature > 0.f && sd->rng != nullptr);
  const int steps = std::min(n_drafts, block_size_ - 1);
  // DFly2.1 (sample_from_anchor=true) runs Q = steps rows (slot 0 predicts draft 0); DFly2 runs Q = block_size_ rows.
  const int Q = sample_from_anchor_ ? steps : block_size_;
  const int slot_offset = sample_from_anchor_ ? 0 : 1;
  const Hy4Config& c = model_.cfg();
  const Hy4DflyWeights& dw = model_.dfly();
  if (seq.pos + Q > seq.cap) return;

  if (use_logit_corr_) ensure_logits(steps);
  prepare_graphs(dequant_tmp);

  // 1. Prepare block input_ids = [anchor_tok, mask, ...] and 3D M-RoPE positions in packed SingleMeta.
  s_meta_h_->ids[0] = anchor_tok;
  for (int i = 1; i < Q; ++i) s_meta_h_->ids[i] = mask_tok_;
  for (int i = 0; i < Q; ++i) {
    const int32_t rp = static_cast<int32_t>(seq.pos + seq.rope_delta + i);
    s_meta_h_->pos3d[3 * i + 0] = rp;
    s_meta_h_->pos3d[3 * i + 1] = rp;
    s_meta_h_->pos3d[3 * i + 2] = rp;
  }
  HIVE_CHECK(seq.kv_fmt == kv_fmt_, "DFly target KV format mismatch");
  int max_hist = 0;
  for (int li = 0; li < n_layers_; ++li) {
    const int si = tgt_sparse_idx_[li];
    const bool dense = (seq.pos <= c.dfly_target_topk) || (seq.dfly_last_topk_n[li] <= 0);
    const int hn = dense ? (int)seq.pos : seq.dfly_last_topk_n[li];
    s_meta_h_->tgt_kvc[li] = seq.sp_kv_c[si].p;
    s_meta_h_->tgt_kpe[li] = seq.sp_k_pe[si].as<bf16>();
    s_meta_h_->hist_idx[li] = dense ? nullptr : seq.dfly_last_topk[li].as<int32_t>();
    s_meta_h_->hist_n[li] = hn;
    s_meta_h_->dense[li] = dense ? 1 : 0;
    if (hn > max_hist) max_hist = hn;
  }
  const int n_splits = hy4_dfly_mla_splits(1, Q, n_heads_, max_hist);

  CUDA_CHECK(cudaMemcpyAsync(s_meta_d_.p, s_meta_h_, sizeof(SingleMeta), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(h_last_batch_d_.p, seq.h_last.p, (size_t)H_ * sizeof(bf16), cudaMemcpyDeviceToDevice, st));

  const SingleMeta* sm_d = s_meta_d_.as<SingleMeta>();
  SingleSampOut* so_d = s_out_d_.as<SingleSampOut>();

  if (do_sample) {
    HIVE_CHECK(steps <= kMaxSteps, "Hy4Dfly::draft sampled steps exceeds kMaxSteps");
    const float it = 1.0f / sd->temperature;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int step = 0; step < steps; ++step) samp_params_h_->u[step] = u01(*sd->rng);
    samp_params_h_->cands_it[0] = it;
    samp_params_h_->it[0] = it;
    samp_params_h_->top_p[0] = sd->top_p;
    samp_params_h_->min_p[0] = sd->min_p;
    samp_params_h_->top_k[0] = sd->top_k;
    const size_t sp_bytes = offsetof(SampParams, u) + (size_t)steps * sizeof(double);
    CUDA_CHECK(cudaMemcpyAsync(samp_params_d_.p, samp_params_h_, sp_bytes, cudaMemcpyHostToDevice, st));

    const int NC = kSampNC;
    int32_t* s_next = samp_cands_d_.as<int32_t>();
    float* s_mx = reinterpret_cast<float*>(s_next + 1);
    float* s_sum = s_mx + 1;
    int32_t* s_idx = reinterpret_cast<int32_t*>(s_sum + 1);
    float* s_val = reinterpret_cast<float*>(s_idx + NC);
    int32_t* s_fb = reinterpret_cast<int32_t*>(s_val + NC);
    const SampParams* sp_d = samp_params_d_.as<SampParams>();

    // Single CUDA Graph for full DFly2 sampled pass (backbone + correction + sampling)!
    gpu_region(1, 14, (n_splits << 4) | Q, steps, st, [&] {
      hy4_embed_lookup(model_.embed_tokens().as<bf16>(), sm_d->ids, h_d_.as<bf16>(), Q, H_, st);
      hy4_rmsnorm_concat2(h_d_.as<bf16>(), dw.fusion_enorm.as<bf16>(), h_last_batch_d_.as<bf16>(), dw.fusion_hnorm.as<bf16>(),
                          fusion_cat_d_.as<bf16>(), H_, c.rms_eps, st);
      hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), 1, H_, 2 * H_, blas, st);
      if (fuse012_) {
        hy4_dfly_fuse012_add(h_d_.as<bf16>(), 1, Q, H_, dw.fusion_gate.as<bf16>(), dw.fusion_gate1.as<bf16>(),
                             dw.fusion_gate2.as<bf16>(), fusion_out_d_.as<bf16>(), st);
      } else {
        hy4_gated_residual_add(h_d_.as<bf16>(), dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), H_, st);
      }
      run_dfly_layers(1, Q, sm_d->tgt_kvc, sm_d->tgt_kpe, sm_d->hist_idx, sm_d->hist_n, sm_d->dense,
                      sm_d->pos3d, n_splits, blas, dequant_tmp, st);
      hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), Q, H_, c.rms_eps, st);
      const bf16* h_steps = h_d_.as<bf16>() + (size_t)slot_offset * H_;
      if (use_logit_corr_) {
        if (has_own_lm_head_) {
          hy4_linear_f32out(dw.own_lm_head, h_steps, steps, logits_d_.as<float>(), blas, dequant_tmp, st);
        } else {
          hy4_linear_f32out(model_.lm_head(), h_steps, steps, logits_d_.as<float>(), blas, dequant_tmp, st);
        }
      }
      for (int step = 0; step < steps; ++step) {
        const bf16* h_row = h_steps + (size_t)step * H_;
        const int32_t* prev_tok_d = (step == 0) ? sm_d->ids : (so_d->argmax + (step - 1));
        float* step_logits = nullptr;
        if (use_logit_corr_) {
          hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), 1, H_, st);
          hy4_rmsnorm_concat2(h_row, dw.lc_hidden_norm.as<bf16>(), prev_emb_d_.as<bf16>(), dw.lc_embed_norm.as<bf16>(),
                              hc_cat_d_.as<bf16>(), H_, c.rms_eps, st);
          hy4_int4_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.lc_gate_proj, dw.lc_up_proj, 1, hc_mid_d_.as<bf16>(), st);
          hy4_int4_gemv_scaled(hc_mid_d_.as<bf16>(), dw.lc_down_proj, 1,
                               dw.lc_slot_scale.p ? dw.lc_slot_scale.as<float>() : nullptr, step, lc_low_d_.as<bf16>(), st);
          step_logits = logits_d_.as<float>() + (size_t)step * V_;
          hy4_int4_out_proj_add(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits, st);
          if (dw.conf_w.p) {
            if (conf_with_lc_) {
              hy4_dfly_confidence_lc(h_row, H_, lc_low_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                     so_d->conf + step, H_, lc_R_, 1, st);
            } else {
              hy4_dfly_confidence(h_row, dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                  so_d->conf + step, H_, st, 1);
            }
          }
        } else {
          hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), 1, H_, st);
          hy4_rmsnorm_concat2(h_row, dw.hc_hidden_norm.as<bf16>(), prev_emb_d_.as<bf16>(), dw.hc_embed_norm.as<bf16>(),
                              hc_cat_d_.as<bf16>(), H_, c.rms_eps, st);
          hy4_bf16_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.hc_gate_proj.as<bf16>(), dw.hc_up_proj.as<bf16>(),
                                hc_mid_d_.as<bf16>(), hc_g_d_.as<bf16>(), hc_u_d_.as<bf16>(), 1, hc_I_, 2 * H_, blas, st);
          hy4_bf16_gemv(hc_mid_d_.as<bf16>(), dw.hc_down_proj.as<bf16>(), hc_out_d_.as<bf16>(), 1, H_, hc_I_, blas, st);
          hy4_add_bf16(h_row, hc_out_d_.as<bf16>(), hc_out_d_.as<bf16>(), H_, st);
          step_logits = logits_d_.as<float>();
          if (has_own_lm_head_) {
            hy4_linear_f32out(dw.own_lm_head, hc_out_d_.as<bf16>(), 1, step_logits, blas, dequant_tmp, st);
          } else {
            hy4_linear_f32out(model_.lm_head(), hc_out_d_.as<bf16>(), 1, step_logits, blas, dequant_tmp, st);
          }
          if (dw.conf_w.p) {
            hy4_dfly_confidence(hc_out_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                so_d->conf + step, H_, st, 1);
          }
        }
        k::sample_cands_fast(step_logits, 1, V_, NC, sp_d->cands_it, false,
                             samp_ws_d_.p, samp_ws_d_.n, s_next, s_mx, s_sum, s_idx, s_val, s_fb, st);
        hy4_dfly_sample_draw(s_next, s_mx, s_sum, s_idx, s_val, s_fb,
                             sp_d->it, sp_d->top_p, sp_d->min_p, sp_d->top_k, sp_d->u,
                             1, NC, step,
                             so_d->argmax, so_d->mx, so_d->argmax_id, so_d->keep,
                             so_d->ids, so_d->probs, st);
      }
    });

    CUDA_CHECK(cudaMemcpyAsync(s_out_h_, s_out_d_.p, sizeof(SingleSampOut), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    out_tokens.assign(s_out_h_->argmax, s_out_h_->argmax + steps);
    out_conf.resize(steps);
    out_qd->resize(steps);
    for (int step = 0; step < steps; ++step) {
      out_conf[step] = dw.conf_w.p ? s_out_h_->conf[step] : 5.0f;
      const int keep = std::clamp<int>(s_out_h_->keep[step], 0, NC);
      hive::spec::Dist& dist = (*out_qd)[step];
      if (keep <= 0) {
        dist = hive::spec::dist_point(s_out_h_->argmax[step]);
      } else {
        dist.dense = false;
        dist.V = V_;
        dist.it = it;
        dist.mx = s_out_h_->mx[step];
        dist.min_p = sd->min_p;
        dist.argmax = s_out_h_->argmax_id[step];
        dist.kept.resize(keep);
        double total = 0.0;
        for (int i = 0; i < keep; ++i) {
          const int32_t tid = s_out_h_->ids[step * NC + i];
          const float pr = s_out_h_->probs[step * NC + i];
          dist.kept[i] = {tid, pr};
          total += static_cast<double>(pr);
        }
        dist.total = total;
      }
    }
    return;
  }

  // Single CUDA Graph for full DFly2 greedy pass!
  gpu_region(1, 13, (n_splits << 4) | Q, steps, st, [&] {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), sm_d->ids, h_d_.as<bf16>(), Q, H_, st);
    hy4_rmsnorm_concat2(h_d_.as<bf16>(), dw.fusion_enorm.as<bf16>(), h_last_batch_d_.as<bf16>(), dw.fusion_hnorm.as<bf16>(),
                        fusion_cat_d_.as<bf16>(), H_, c.rms_eps, st);
    hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), 1, H_, 2 * H_, blas, st);
    if (fuse012_) {
      hy4_dfly_fuse012_add(h_d_.as<bf16>(), 1, Q, H_, dw.fusion_gate.as<bf16>(), dw.fusion_gate1.as<bf16>(),
                           dw.fusion_gate2.as<bf16>(), fusion_out_d_.as<bf16>(), st);
    } else {
      hy4_gated_residual_add(h_d_.as<bf16>(), dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), H_, st);
    }
    run_dfly_layers(1, Q, sm_d->tgt_kvc, sm_d->tgt_kpe, sm_d->hist_idx, sm_d->hist_n, sm_d->dense,
                    sm_d->pos3d, n_splits, blas, dequant_tmp, st);
    hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), Q, H_, c.rms_eps, st);

    if (use_logit_corr_) {
      const bf16* h_steps = h_d_.as<bf16>() + (size_t)slot_offset * H_;
      if (has_own_lm_head_) {
        hy4_linear_f32out(dw.own_lm_head, h_steps, steps, logits_d_.as<float>(), blas, dequant_tmp, st);
      } else {
        hy4_linear_f32out(model_.lm_head(), h_steps, steps, logits_d_.as<float>(), blas, dequant_tmp, st);
      }
      for (int step = 0; step < steps; ++step) {
        const bf16* h_row = h_steps + (size_t)step * H_;
        const int32_t* prev_tok_d = (step == 0) ? sm_d->ids : (so_d->argmax + (step - 1));
        hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), 1, H_, st);
        hy4_rmsnorm_concat2(h_row, dw.lc_hidden_norm.as<bf16>(), prev_emb_d_.as<bf16>(), dw.lc_embed_norm.as<bf16>(),
                            hc_cat_d_.as<bf16>(), H_, c.rms_eps, st);
        hy4_int4_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.lc_gate_proj, dw.lc_up_proj, 1, hc_mid_d_.as<bf16>(), st);
        hy4_int4_gemv_scaled(hc_mid_d_.as<bf16>(), dw.lc_down_proj, 1,
                             dw.lc_slot_scale.p ? dw.lc_slot_scale.as<float>() : nullptr, step, lc_low_d_.as<bf16>(), st);
        float* step_logits = logits_d_.as<float>() + (size_t)step * V_;
        if (dw.lc_out_proj.K == 128) {
          hy4_int4_out_proj_add_argmax(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits,
                                       so_d->argmax + step,
                                       lc_blk_val_d_.as<float>(), lc_blk_idx_d_.as<int32_t>(), st);
        } else {
          hy4_int4_out_proj_add(lc_low_d_.as<bf16>(), dw.lc_out_proj, 1, step_logits, st);
          k::argmax_rows(step_logits, 1, V_, so_d->argmax + step, st);
        }
        if (dw.conf_w.p) {
          if (conf_with_lc_) {
            hy4_dfly_confidence_lc(h_row, H_, lc_low_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                   so_d->conf + step, H_, lc_R_, 1, st);
          } else {
            hy4_dfly_confidence(h_row, dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                so_d->conf + step, H_, st, 1);
          }
        }
      }
    } else {
      for (int step = 0; step < steps; ++step) {
        const bf16* h_row = h_d_.as<bf16>() + (size_t)(step + slot_offset) * H_;
        const int32_t* prev_tok_d = (step == 0) ? sm_d->ids : (so_d->argmax + (step - 1));
        hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), 1, H_, st);
        hy4_rmsnorm_concat2(h_row, dw.hc_hidden_norm.as<bf16>(), prev_emb_d_.as<bf16>(), dw.hc_embed_norm.as<bf16>(),
                            hc_cat_d_.as<bf16>(), H_, c.rms_eps, st);
        hy4_bf16_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.hc_gate_proj.as<bf16>(), dw.hc_up_proj.as<bf16>(),
                              hc_mid_d_.as<bf16>(), hc_g_d_.as<bf16>(), hc_u_d_.as<bf16>(), 1, hc_I_, 2 * H_, blas, st);
        hy4_bf16_gemv(hc_mid_d_.as<bf16>(), dw.hc_down_proj.as<bf16>(), hc_out_d_.as<bf16>(), 1, H_, hc_I_, blas, st);
        hy4_add_bf16(h_row, hc_out_d_.as<bf16>(), hc_out_d_.as<bf16>(), H_, st);

        if (has_own_lm_head_) {
          hy4_linear_f32out(dw.own_lm_head, hc_out_d_.as<bf16>(), 1, logits_d_.as<float>(), blas, dequant_tmp, st);
        } else {
          hy4_linear_f32out(model_.lm_head(), hc_out_d_.as<bf16>(), 1, logits_d_.as<float>(), blas, dequant_tmp, st);
        }
        k::argmax_rows(logits_d_.as<float>(), 1, V_, so_d->argmax + step, st);
        if (dw.conf_w.p) {
          hy4_dfly_confidence(hc_out_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                              so_d->conf + step, H_, st, 1);
        }
      }
    }
  });

  CUDA_CHECK(cudaMemcpyAsync(s_out_h_, s_out_d_.p, offsetof(SingleSampOut, mx), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  out_tokens.assign(s_out_h_->argmax, s_out_h_->argmax + steps);
  out_conf.resize(steps);
  for (int step = 0; step < steps; ++step) {
    out_conf[step] = dw.conf_w.p ? s_out_h_->conf[step] : 5.0f;
  }
}

void Hy4Dfly::draft_batch(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                          std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf,
                          Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                          const std::vector<Hy4DraftSampling>* sd,
                          std::vector<std::vector<hive::spec::Dist>>* out_qd) {
  const int N_in = (int)seqs.size();
  out_tokens.assign(N_in, {});
  out_conf.assign(N_in, {});
  if (out_qd) out_qd->assign(N_in, {});
  if (!enabled_ || N_in <= 0 || n_drafts <= 0) return;

  const int steps = std::min(n_drafts, block_size_ - 1);
  if (steps <= 0) return;
  const int Q = sample_from_anchor_ ? steps : block_size_;
  const int slot_offset = sample_from_anchor_ ? 0 : 1;

  // Stack-allocated eligible list (zero host heap allocation).
  int elig[kMaxBatch];
  int S = 0;
  for (int i = 0; i < N_in; ++i) {
    const Hy4Seq* s = seqs[i];
    if (s && s->h_last_valid && s->pos > 0 && s->pos + Q <= s->cap) {
      HIVE_CHECK(S < kMaxBatch, "Hy4Dfly::draft_batch S exceeds kMaxBatch");
      elig[S++] = i;
    }
  }
  if (S == 0) return;
  if (S == 1) {
    const int i = elig[0];
    const Hy4DraftSampling* sdi = (sd && i < (int)sd->size()) ? &(*sd)[i] : nullptr;
    std::vector<hive::spec::Dist>* qdi = out_qd ? &(*out_qd)[i] : nullptr;
    draft(*seqs[i], anchor_toks[i], n_drafts, out_tokens[i], out_conf[i], blas, dequant_tmp, st, sdi, qdi);
    return;
  }

  stage_seq_ = nullptr;
  const Hy4Config& c = model_.cfg();
  const Hy4DflyWeights& dw = model_.dfly();
  const int M = S * Q;

  ensure_logits(use_logit_corr_ ? (steps * S) : S);
  prepare_graphs(dequant_tmp);

  for (int s = 0; s < S; ++s) {
    const int orig = elig[s];
    const Hy4Seq& seq = *seqs[orig];
    b_meta_h_->prev_ids[s] = anchor_toks[orig];
    b_meta_h_->ids[s * Q + 0] = anchor_toks[orig];
    for (int i = 1; i < Q; ++i) b_meta_h_->ids[s * Q + i] = mask_tok_;
    for (int i = 0; i < Q; ++i) {
      const int row = s * Q + i;
      const int32_t rp = static_cast<int32_t>(seq.pos + seq.rope_delta + i);
      b_meta_h_->pos3d[3 * row + 0] = rp;
      b_meta_h_->pos3d[3 * row + 1] = rp;
      b_meta_h_->pos3d[3 * row + 2] = rp;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_last_batch_d_.as<bf16>() + (size_t)s * H_, seq.h_last.p,
                               (size_t)H_ * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
  }

  int max_hist = 0;
  for (int li = 0; li < n_layers_; ++li) {
    const int si = tgt_sparse_idx_[li];
    const size_t loff = (size_t)li * S;
    for (int s = 0; s < S; ++s) {
      const Hy4Seq& seq = *seqs[elig[s]];
      const bool dense = (seq.pos <= c.dfly_target_topk) || (seq.dfly_last_topk_n[li] <= 0);
      const int hn = dense ? (int)seq.pos : seq.dfly_last_topk_n[li];
      HIVE_CHECK(seq.kv_fmt == kv_fmt_, "DFly batch target KV format mismatch");
      b_meta_h_->tgt_kvc[loff + s] = seq.sp_kv_c[si].p;
      b_meta_h_->tgt_kpe[loff + s] = seq.sp_k_pe[si].as<bf16>();
      b_meta_h_->hist_idx[loff + s] = dense ? nullptr : seq.dfly_last_topk[li].as<int32_t>();
      b_meta_h_->hist_n[loff + s] = hn;
      b_meta_h_->dense[loff + s] = dense ? 1 : 0;
      if (hn > max_hist) max_hist = hn;
    }
  }
  const int n_splits = hy4_dfly_mla_splits(S, Q, n_heads_, max_hist);

  // Single contiguous H2D copy replaces 8 separate cudaMemcpyAsync calls!
  CUDA_CHECK(cudaMemcpyAsync(b_meta_d_.p, b_meta_h_, sizeof(BatchMeta), cudaMemcpyHostToDevice, st));

  bool any_sample = false;
  uint32_t sample_mask = 0;
  if (sd != nullptr && out_qd != nullptr) {
    for (int s = 0; s < S; ++s) {
      const int orig = elig[s];
      if (orig < (int)sd->size() && (*sd)[orig].temperature > 0.f && (*sd)[orig].rng != nullptr) {
        any_sample = true;
        sample_mask |= (1u << s);
      }
    }
  }

  const BatchMeta* bm_d = b_meta_d_.as<BatchMeta>();
  BatchGreedyOut* bg_d = b_greedy_out_d_.as<BatchGreedyOut>();

  auto run_batch_backbone = [&] {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), bm_d->ids, h_d_.as<bf16>(), M, H_, st);
    hy4_rmsnorm_concat2_batch(h_d_.as<bf16>(), Q * H_, dw.fusion_enorm.as<bf16>(),
                              h_last_batch_d_.as<bf16>(), H_, dw.fusion_hnorm.as<bf16>(),
                              fusion_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
    hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), S, H_, 2 * H_, blas, st);
    if (fuse012_) {
      hy4_dfly_fuse012_add(h_d_.as<bf16>(), S, Q, H_, dw.fusion_gate.as<bf16>(), dw.fusion_gate1.as<bf16>(),
                           dw.fusion_gate2.as<bf16>(), fusion_out_d_.as<bf16>(), st);
    } else {
      hy4_gated_residual_add_strided(h_d_.as<bf16>(), Q * H_, dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), S, H_, st);
    }
    run_dfly_layers(S, Q, bm_d->tgt_kvc, bm_d->tgt_kpe, bm_d->hist_idx, bm_d->hist_n, bm_d->dense,
                    bm_d->pos3d, n_splits, blas, dequant_tmp, st);
  };

  if (any_sample) {
    HIVE_CHECK(steps <= kMaxSteps, "Hy4Dfly::draft_batch sampled steps exceeds kMaxSteps");
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int s = 0; s < S; ++s) {
      const int orig = elig[s];
      if ((sample_mask >> s) & 1u) {
        const Hy4DraftSampling& d = (*sd)[orig];
        const float it_s = 1.0f / d.temperature;
        samp_params_h_->cands_it[s] = it_s;
        samp_params_h_->it[s] = it_s;
        samp_params_h_->top_p[s] = d.top_p;
        samp_params_h_->min_p[s] = d.min_p;
        samp_params_h_->top_k[s] = d.top_k;
        for (int step = 0; step < steps; ++step) {
          samp_params_h_->u[step * S + s] = u01(*d.rng);
        }
      } else {
        samp_params_h_->cands_it[s] = 1.0f;
        samp_params_h_->it[s] = 0.0f;
        samp_params_h_->top_p[s] = 1.0f;
        samp_params_h_->min_p[s] = 0.0f;
        samp_params_h_->top_k[s] = 0;
        for (int step = 0; step < steps; ++step) {
          samp_params_h_->u[step * S + s] = 0.0;
        }
      }
    }
    const size_t sp_bytes = offsetof(SampParams, u) + (size_t)steps * S * sizeof(double);
    CUDA_CHECK(cudaMemcpyAsync(samp_params_d_.p, samp_params_h_, sp_bytes, cudaMemcpyHostToDevice, st));

    const int NC = kSampNC;
    int32_t* s_next = samp_cands_d_.as<int32_t>();
    float* s_mx = reinterpret_cast<float*>(s_next + S);
    float* s_sum = s_mx + S;
    int32_t* s_idx = reinterpret_cast<int32_t*>(s_sum + S);
    float* s_val = reinterpret_cast<float*>(s_idx + (size_t)S * NC);
    int32_t* s_fb = reinterpret_cast<int32_t*>(s_val + (size_t)S * NC);
    const SampParams* sp_d = samp_params_d_.as<SampParams>();
    BatchSampOut* so_d = b_samp_out_d_.as<BatchSampOut>();

    gpu_region(S, 32, (n_splits << 4) | Q, steps, st, [&] {
      run_batch_backbone();
      hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), M, H_, c.rms_eps, st);
      if (use_logit_corr_) {
        hy4_transpose_mh_to_hm(h_d_.as<bf16>(), step_h_d_.as<bf16>(), S, Q, H_, st);
        const bf16* h_steps = step_h_d_.as<bf16>() + (size_t)slot_offset * S * H_;
        if (has_own_lm_head_) {
          hy4_linear_f32out(dw.own_lm_head, h_steps, steps * S, logits_d_.as<float>(), blas, dequant_tmp, st);
        } else {
          hy4_linear_f32out(model_.lm_head(), h_steps, steps * S, logits_d_.as<float>(), blas, dequant_tmp, st);
        }
        for (int step = 0; step < steps; ++step) {
          const bf16* h_step = h_steps + (size_t)step * S * H_;
          const int32_t* prev_toks_d = (step == 0) ? bm_d->prev_ids : (bg_d->argmax + (step - 1) * S);
          hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_toks_d, prev_emb_d_.as<bf16>(), S, H_, st);
          hy4_rmsnorm_concat2_batch(h_step, H_, dw.lc_hidden_norm.as<bf16>(),
                                    prev_emb_d_.as<bf16>(), H_, dw.lc_embed_norm.as<bf16>(),
                                    hc_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
          hy4_int4_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.lc_gate_proj, dw.lc_up_proj, S, hc_mid_d_.as<bf16>(), st);
          hy4_int4_gemv_scaled(hc_mid_d_.as<bf16>(), dw.lc_down_proj, S,
                               dw.lc_slot_scale.p ? dw.lc_slot_scale.as<float>() : nullptr, step, lc_low_d_.as<bf16>(), st);
          float* step_logits = logits_d_.as<float>() + (size_t)step * S * V_;
          const bool fused_wm = (dw.lc_out_proj.K == 128);
          if (fused_wm) {
            hy4_int4_out_proj_add_write_max(lc_low_d_.as<bf16>(), dw.lc_out_proj, S, step_logits,
                                            s_next, s_mx, lc_blk_val_d_.as<float>(), lc_blk_idx_d_.as<int32_t>(), st);
          } else {
            hy4_int4_out_proj_add(lc_low_d_.as<bf16>(), dw.lc_out_proj, S, step_logits, st);
          }
          if (dw.conf_w.p) {
            if (conf_with_lc_) {
              hy4_dfly_confidence_lc(h_step, H_, lc_low_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                     bg_d->conf + step * S, H_, lc_R_, S, st);
            } else {
              hy4_dfly_confidence(h_step, dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                  bg_d->conf + step * S, H_, st, S);
            }
          }
          if (fused_wm) {
            k::sample_cands_fast_from_max(step_logits, S, V_, NC, sp_d->cands_it,
                                          samp_ws_d_.p, samp_ws_d_.n, s_mx, s_sum, s_idx, s_val, s_fb, st);
          } else {
            k::sample_cands_fast(step_logits, S, V_, NC, sp_d->cands_it, false,
                                 samp_ws_d_.p, samp_ws_d_.n, s_next, s_mx, s_sum, s_idx, s_val, s_fb, st);
          }
          hy4_dfly_sample_draw(s_next, s_mx, s_sum, s_idx, s_val, s_fb,
                               sp_d->it, sp_d->top_p, sp_d->min_p, sp_d->top_k, sp_d->u,
                               S, NC, step,
                               bg_d->argmax, so_d->mx, so_d->argmax_id, so_d->keep,
                               so_d->ids, so_d->probs, st);
        }
      } else {
        for (int step = 0; step < steps; ++step) {
          const bf16* h_step_base = h_d_.as<bf16>() + (size_t)(step + slot_offset) * H_;
          const int32_t* prev_toks_d = (step == 0) ? bm_d->prev_ids : (bg_d->argmax + (step - 1) * S);
          hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_toks_d, prev_emb_d_.as<bf16>(), S, H_, st);
          hy4_rmsnorm_concat2_batch(h_step_base, Q * H_, dw.hc_hidden_norm.as<bf16>(),
                                    prev_emb_d_.as<bf16>(), H_, dw.hc_embed_norm.as<bf16>(),
                                    hc_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
          hy4_bf16_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.hc_gate_proj.as<bf16>(), dw.hc_up_proj.as<bf16>(),
                                hc_mid_d_.as<bf16>(), hc_g_d_.as<bf16>(), hc_u_d_.as<bf16>(), S, hc_I_, 2 * H_, blas, st);
          hy4_bf16_gemv(hc_mid_d_.as<bf16>(), dw.hc_down_proj.as<bf16>(), hc_out_d_.as<bf16>(), S, H_, hc_I_, blas, st);
          hy4_add_bf16_strided(h_step_base, Q * H_, hc_out_d_.as<bf16>(), H_, hc_out_d_.as<bf16>(), H_, S, H_, st);
          float* step_logits = logits_d_.as<float>();
          if (has_own_lm_head_) {
            hy4_linear_f32out(dw.own_lm_head, hc_out_d_.as<bf16>(), S, step_logits, blas, dequant_tmp, st);
          } else {
            hy4_linear_f32out(model_.lm_head(), hc_out_d_.as<bf16>(), S, step_logits, blas, dequant_tmp, st);
          }
          if (dw.conf_w.p) {
            hy4_dfly_confidence(hc_out_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                bg_d->conf + step * S, H_, st, S);
          }
          k::sample_cands_fast(step_logits, S, V_, NC, sp_d->cands_it, false,
                               samp_ws_d_.p, samp_ws_d_.n, s_next, s_mx, s_sum, s_idx, s_val, s_fb, st);
          hy4_dfly_sample_draw(s_next, s_mx, s_sum, s_idx, s_val, s_fb,
                               sp_d->it, sp_d->top_p, sp_d->min_p, sp_d->top_k, sp_d->u,
                               S, NC, step,
                               bg_d->argmax, so_d->mx, so_d->argmax_id, so_d->keep,
                               so_d->ids, so_d->probs, st);
        }
      }
    });

    const size_t n_out = (size_t)steps * S;
    CUDA_CHECK(cudaMemcpyAsync(b_greedy_out_h_, b_greedy_out_d_.p, sizeof(BatchGreedyOut), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(b_samp_out_h_->mx, so_d->mx, n_out * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(b_samp_out_h_->argmax_id, so_d->argmax_id, n_out * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(b_samp_out_h_->keep, so_d->keep, n_out * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(b_samp_out_h_->ids, so_d->ids, n_out * NC * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(b_samp_out_h_->probs, so_d->probs, n_out * NC * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    for (int s = 0; s < S; ++s) {
      const int orig = elig[s];
      out_tokens[orig].resize(steps);
      out_conf[orig].resize(steps);
      const bool do_sample_s = ((sample_mask >> s) & 1u) != 0;
      if (do_sample_s) (*out_qd)[orig].resize(steps);
      for (int step = 0; step < steps; ++step) {
        const size_t slot = (size_t)step * S + s;
        out_tokens[orig][step] = b_greedy_out_h_->argmax[slot];
        out_conf[orig][step] = dw.conf_w.p ? b_greedy_out_h_->conf[slot] : 5.0f;
        if (do_sample_s) {
          const Hy4DraftSampling& d = (*sd)[orig];
          const int keep = std::clamp<int>(b_samp_out_h_->keep[slot], 0, NC);
          hive::spec::Dist& dist = (*out_qd)[orig][step];
          if (keep <= 0) {
            dist = hive::spec::dist_point(b_greedy_out_h_->argmax[slot]);
          } else {
            dist.dense = false;
            dist.V = V_;
            dist.it = 1.0f / d.temperature;
            dist.mx = b_samp_out_h_->mx[slot];
            dist.min_p = d.min_p;
            dist.argmax = b_samp_out_h_->argmax_id[slot];
            dist.kept.resize(keep);
            double total = 0.0;
            for (int i = 0; i < keep; ++i) {
              const int32_t tid = b_samp_out_h_->ids[slot * NC + i];
              const float pr = b_samp_out_h_->probs[slot * NC + i];
              dist.kept[i] = {tid, pr};
              total += static_cast<double>(pr);
            }
            dist.total = total;
          }
        }
      }
    }
    return;
  }

  gpu_region(S, 31, (n_splits << 4) | Q, steps, st, [&] {
    run_batch_backbone();
    hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), M, H_, c.rms_eps, st);

    if (use_logit_corr_) {
      // Transpose [S, Q, H] -> [Q, S, H] so step_h_d_[slot_offset .. slot_offset + steps - 1] is contiguous [steps, S, H].
      hy4_transpose_mh_to_hm(h_d_.as<bf16>(), step_h_d_.as<bf16>(), S, Q, H_, st);
      const bf16* h_steps = step_h_d_.as<bf16>() + (size_t)slot_offset * S * H_;
      if (has_own_lm_head_) {
        hy4_linear_f32out(dw.own_lm_head, h_steps, steps * S, logits_d_.as<float>(), blas, dequant_tmp, st);
      } else {
        hy4_linear_f32out(model_.lm_head(), h_steps, steps * S, logits_d_.as<float>(), blas, dequant_tmp, st);
      }
      for (int step = 0; step < steps; ++step) {
        const bf16* h_step = h_steps + (size_t)step * S * H_;
        const int32_t* prev_toks_d = (step == 0) ? bm_d->prev_ids : (bg_d->argmax + (step - 1) * S);
        hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_toks_d, prev_emb_d_.as<bf16>(), S, H_, st);
        hy4_rmsnorm_concat2_batch(h_step, H_, dw.lc_hidden_norm.as<bf16>(),
                                  prev_emb_d_.as<bf16>(), H_, dw.lc_embed_norm.as<bf16>(),
                                  hc_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
        hy4_int4_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.lc_gate_proj, dw.lc_up_proj, S, hc_mid_d_.as<bf16>(), st);
        hy4_int4_gemv_scaled(hc_mid_d_.as<bf16>(), dw.lc_down_proj, S,
                             dw.lc_slot_scale.p ? dw.lc_slot_scale.as<float>() : nullptr, step, lc_low_d_.as<bf16>(), st);
        float* step_logits = logits_d_.as<float>() + (size_t)step * S * V_;
        if (dw.lc_out_proj.K == 128) {
          hy4_int4_out_proj_add_argmax(lc_low_d_.as<bf16>(), dw.lc_out_proj, S, step_logits,
                                       bg_d->argmax + step * S,
                                       lc_blk_val_d_.as<float>(), lc_blk_idx_d_.as<int32_t>(), st);
        } else {
          hy4_int4_out_proj_add(lc_low_d_.as<bf16>(), dw.lc_out_proj, S, step_logits, st);
          k::argmax_rows(step_logits, S, V_, bg_d->argmax + step * S, st);
        }
        if (dw.conf_w.p) {
          if (conf_with_lc_) {
            hy4_dfly_confidence_lc(h_step, H_, lc_low_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                   bg_d->conf + step * S, H_, lc_R_, S, st);
          } else {
            hy4_dfly_confidence(h_step, dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                                bg_d->conf + step * S, H_, st, S);
          }
        }
      }
    } else {
      for (int step = 0; step < steps; ++step) {
        const bf16* h_step_base = h_d_.as<bf16>() + (size_t)(step + slot_offset) * H_;
        const int32_t* prev_toks_d = (step == 0) ? bm_d->prev_ids : (bg_d->argmax + (step - 1) * S);
        hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_toks_d, prev_emb_d_.as<bf16>(), S, H_, st);

        hy4_rmsnorm_concat2_batch(h_step_base, Q * H_, dw.hc_hidden_norm.as<bf16>(),
                                  prev_emb_d_.as<bf16>(), H_, dw.hc_embed_norm.as<bf16>(),
                                  hc_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
        hy4_bf16_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.hc_gate_proj.as<bf16>(), dw.hc_up_proj.as<bf16>(),
                              hc_mid_d_.as<bf16>(), hc_g_d_.as<bf16>(), hc_u_d_.as<bf16>(), S, hc_I_, 2 * H_, blas, st);
        hy4_bf16_gemv(hc_mid_d_.as<bf16>(), dw.hc_down_proj.as<bf16>(), hc_out_d_.as<bf16>(), S, H_, hc_I_, blas, st);
        hy4_add_bf16_strided(h_step_base, Q * H_, hc_out_d_.as<bf16>(), H_, hc_out_d_.as<bf16>(), H_, S, H_, st);

        if (has_own_lm_head_) {
          hy4_linear_f32out(dw.own_lm_head, hc_out_d_.as<bf16>(), S, logits_d_.as<float>(), blas, dequant_tmp, st);
        } else {
          hy4_linear_f32out(model_.lm_head(), hc_out_d_.as<bf16>(), S, logits_d_.as<float>(), blas, dequant_tmp, st);
        }
        k::argmax_rows(logits_d_.as<float>(), S, V_, bg_d->argmax + step * S, st);
        if (dw.conf_w.p) {
          hy4_dfly_confidence(hc_out_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                              bg_d->conf + step * S, H_, st, S);
        }
      }
    }
  });

  // Single contiguous D2H copy (4 KiB max) replaces 2 separate cudaMemcpyAsync calls.
  CUDA_CHECK(cudaMemcpyAsync(b_greedy_out_h_, b_greedy_out_d_.p, sizeof(BatchGreedyOut), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  for (int s = 0; s < S; ++s) {
    const int orig = elig[s];
    out_tokens[orig].resize(steps);
    out_conf[orig].resize(steps);
    for (int step = 0; step < steps; ++step) {
      out_tokens[orig][step] = b_greedy_out_h_->argmax[step * S + s];
      out_conf[orig][step] = dw.conf_w.p ? b_greedy_out_h_->conf[step * S + s] : 5.0f;
    }
  }
}

bool Hy4Dfly::propose_tree(const Hy4Seq& seq, int32_t anchor_tok, const std::vector<int32_t>* sfx,
                           int budget, int max_depth, float sample_temp, std::mt19937_64* sample_rng,
                           hive::tree::DraftTree& out_tree, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st,
                           const hive::tree::TreeBuildOpts* opts) {
  out_tree.reset(anchor_tok);
  const int cap = std::clamp(budget, 2, hive::tree::kMaxTreeNodes);
  const Hy4DflyWeights& dw = model_.dfly();
  if (!enabled_ || !use_logit_corr_ || !sample_from_anchor_ || dw.lc_out_proj.K != 128 ||
      !seq.h_last_valid || seq.pos <= 0 || max_depth <= 0) {
    if (sfx && !sfx->empty()) hive::tree::merge_suffix_branch(out_tree, *sfx, cap);
    return out_tree.size() >= 2;
  }

  stage_seq_ = nullptr;
  const int Q = std::min(max_depth, block_size_ - 1);
  if (Q <= 0 || seq.pos + cap > seq.cap) {
    if (sfx && !sfx->empty()) hive::tree::merge_suffix_branch(out_tree, *sfx, cap);
    return out_tree.size() >= 2;
  }

  const Hy4Config& c = model_.cfg();
  ensure_logits(Q);
  prepare_graphs(dequant_tmp);

  s_meta_h_->ids[0] = anchor_tok;
  for (int i = 1; i < Q; ++i) s_meta_h_->ids[i] = mask_tok_;
  for (int i = 0; i < Q; ++i) {
    const int32_t rp = static_cast<int32_t>(seq.pos + seq.rope_delta + i);
    s_meta_h_->pos3d[3 * i + 0] = rp;
    s_meta_h_->pos3d[3 * i + 1] = rp;
    s_meta_h_->pos3d[3 * i + 2] = rp;
  }

  HIVE_CHECK(seq.kv_fmt == kv_fmt_, "DFly target KV format mismatch");
  int max_hist = 0;
  for (int li = 0; li < n_layers_; ++li) {
    const int si = tgt_sparse_idx_[li];
    const bool dense = (seq.pos <= c.dfly_target_topk) || (seq.dfly_last_topk_n[li] <= 0);
    const int hn = dense ? static_cast<int>(seq.pos) : seq.dfly_last_topk_n[li];
    s_meta_h_->tgt_kvc[li] = seq.sp_kv_c[si].p;
    s_meta_h_->tgt_kpe[li] = seq.sp_k_pe[si].as<bf16>();
    s_meta_h_->hist_idx[li] = dense ? nullptr : seq.dfly_last_topk[li].as<int32_t>();
    s_meta_h_->hist_n[li] = hn;
    s_meta_h_->dense[li] = dense ? 1 : 0;
    if (hn > max_hist) max_hist = hn;
  }
  const int n_splits = hy4_dfly_mla_splits(1, Q, n_heads_, max_hist);

  // Single 496 B H2D slab replaces 7 separate cudaMemcpyAsync calls!
  CUDA_CHECK(cudaMemcpyAsync(s_meta_d_.p, s_meta_h_, sizeof(SingleMeta), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(h_last_batch_d_.p, seq.h_last.p, (size_t)H_ * sizeof(bf16), cudaMemcpyDeviceToDevice, st));

  const SingleMeta* sm_d = s_meta_d_.as<SingleMeta>();
  TreeStep0Out* ts0_d = tree_step0_d_.as<TreeStep0Out>();
  TreeRolloutIn* tri_d = tree_roll_in_d_.as<TreeRolloutIn>();
  TreeRolloutOut* tro_d = tree_roll_out_d_.as<TreeRolloutOut>();

  auto run_lc_branches = [&](int step, const int32_t* prev_tok_d, int M, float* conf_out_d) {
    const bf16* h_row = h_d_.as<bf16>() + (size_t)step * H_;
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), M, H_, st);
    hy4_rmsnorm_concat2_batch(h_row, 0, dw.lc_hidden_norm.as<bf16>(),
                              prev_emb_d_.as<bf16>(), H_, dw.lc_embed_norm.as<bf16>(),
                              hc_cat_d_.as<bf16>(), M, H_, c.rms_eps, st);
    hy4_int4_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.lc_gate_proj, dw.lc_up_proj, M, hc_mid_d_.as<bf16>(), st);
    hy4_int4_gemv_scaled(hc_mid_d_.as<bf16>(), dw.lc_down_proj, M,
                         dw.lc_slot_scale.p ? dw.lc_slot_scale.as<float>() : nullptr, step, lc_low_d_.as<bf16>(), st);
    const float* base_logits = logits_d_.as<float>() + (size_t)step * V_;
    hy4_int4_out_proj_branch_top16(lc_low_d_.as<bf16>(), dw.lc_out_proj, M, base_logits,
                                   ts0_d->top_ids, ts0_d->top_vals,
                                   tree_blk_val_d_.as<float>(), tree_blk_idx_d_.as<int32_t>(), st);
    if (conf_out_d != nullptr && dw.conf_w.p) {
      if (conf_with_lc_) {
        hy4_dfly_confidence_lc(h_row, H_, lc_low_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                               conf_out_d, H_, lc_R_, 1, st);
      } else {
        hy4_dfly_confidence(h_row, dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(), conf_out_d, H_, st, 1);
      }
    }
  };

  // Single CUDA Graph: 5-layer DFly2.1 block pass + own_lm_head [Q, V] + depth-0 root logit_correction top-16.
  gpu_region(1, 31, (n_splits << 4) | Q, 1, st, [&] {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), sm_d->ids, h_d_.as<bf16>(), Q, H_, st);
    hy4_rmsnorm_concat2(h_d_.as<bf16>(), dw.fusion_enorm.as<bf16>(), h_last_batch_d_.as<bf16>(), dw.fusion_hnorm.as<bf16>(),
                        fusion_cat_d_.as<bf16>(), H_, c.rms_eps, st);
    hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), 1, H_, 2 * H_, blas, st);
    if (fuse012_) {
      hy4_dfly_fuse012_add(h_d_.as<bf16>(), 1, Q, H_, dw.fusion_gate.as<bf16>(), dw.fusion_gate1.as<bf16>(),
                           dw.fusion_gate2.as<bf16>(), fusion_out_d_.as<bf16>(), st);
    } else {
      hy4_gated_residual_add(h_d_.as<bf16>(), dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), H_, st);
    }

    run_dfly_layers(1, Q, sm_d->tgt_kvc, sm_d->tgt_kpe, sm_d->hist_idx, sm_d->hist_n, sm_d->dense,
                    sm_d->pos3d, n_splits, blas, dequant_tmp, st);

    hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), Q, H_, c.rms_eps, st);
    if (has_own_lm_head_) {
      hy4_linear_f32out(dw.own_lm_head, h_d_.as<bf16>(), Q, logits_d_.as<float>(), blas, dequant_tmp, st);
    } else {
      hy4_linear_f32out(model_.lm_head(), h_d_.as<bf16>(), Q, logits_d_.as<float>(), blas, dequant_tmp, st);
    }
    run_lc_branches(0, sm_d->ids, 1, &ts0_d->conf0);
  });

  // Single 528 B D2H copy replaces 3 separate cudaMemcpyAsync calls!
  CUDA_CHECK(cudaMemcpyAsync(tree_step0_h_, tree_step0_d_.p, sizeof(TreeStep0Out), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  static const int neural_max_env = [] {
    if (const char* v = getenv("HIVE_HY4_NEURAL_TREE_BUDGET"); v && *v) {
      return std::clamp(atoi(v), 2, hive::tree::kMaxTreeNodes);
    }
    return 8;
  }();
  const int neural_cap = std::min(cap, neural_max_env);

  const bool use_ze = (opts != nullptr && opts->use_ze && sample_temp > 0.f);
  const bool do_sample = (!use_ze && sample_temp > 0.f && sample_rng != nullptr);
  const float inv_st = (sample_temp > 0.f) ? (1.f / (sample_temp * hive::tree::q_temp_scale())) : 1.0f;
  const float inv_true = (sample_temp > 0.f) ? std::min(1.25f, 1.f / sample_temp) : 1.0f;
  const float q_it = (do_sample || use_ze) ? inv_st : inv_true;
  const bool same_it = (std::fabs(q_it - inv_true) < 1e-6f);
  const hive::pmi::PmiTable* pmi = (opts && opts->pmi && opts->pmi->valid()) ? opts->pmi : nullptr;

  auto softmax16 = [&](const int32_t* ids, const float* sc, float it, int32_t p2, int32_t p1, bool on_sp,
                       float* out_p, int* ord) {
    float mx = sc[0];
    for (int i = 1; i < kTreeTopK; ++i) mx = std::max(mx, sc[i]);
    float sum = 0.f;
    for (int i = 0; i < kTreeTopK; ++i) {
      out_p[i] = std::isfinite(sc[i]) ? std::exp((sc[i] - mx) * it) : 0.f;
      sum += out_p[i];
      ord[i] = i;
    }
    const float inv_s = (sum > 0.f) ? (1.f / sum) : 0.f;
    for (int i = 0; i < kTreeTopK; ++i) out_p[i] *= inv_s;
    if (pmi) pmi->rescore_row(ids, out_p, kTreeTopK, p2, p1, on_sp);
    std::sort(ord, ord + kTreeTopK, [&](int a, int b) { return out_p[a] > out_p[b]; });
  };

  auto compute_row_probs = [&](const int32_t* ids, const float* sc, int32_t p2, int32_t p1, bool on_sp,
                               float* probs, int* order, float* tprobs, int* torder) {
    softmax16(ids, sc, inv_true, p2, p1, on_sp, tprobs, torder);
    if (same_it) {
      std::memcpy(probs, tprobs, kTreeTopK * sizeof(float));
      std::memcpy(order, torder, kTreeTopK * sizeof(int));
    } else {
      softmax16(ids, sc, q_it, p2, p1, on_sp, probs, order);
    }
  };

  auto attach_q = [&](int u, const int32_t* ids, const float* probs) {
    auto& qd = out_tree.node_q[u];
    qd.dense = false;
    qd.kept.clear();
    qd.kept.reserve(kTreeTopK);
    for (int i = 0; i < kTreeTopK; ++i) qd.kept.push_back({ids[i], probs[i]});
    std::sort(qd.kept.begin(), qd.kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    qd.total = 1.0;
  };

  const int32_t root_p2 = (opts != nullptr) ? opts->prev1 : -1;
  const int32_t* ids0 = tree_step0_h_->top_ids;
  const float* sc0 = tree_step0_h_->top_vals;
  float probs0[kTreeTopK], tprobs0[kTreeTopK];
  int order0[kTreeTopK], torder0[kTreeTopK];
  compute_row_probs(ids0, sc0, root_p2, anchor_tok, true, probs0, order0, tprobs0, torder0);

  std::uniform_real_distribution<double> uni(0.0, 1.0);
  int ch0_idx = torder0[0];
  if (use_ze) {
    float ze_lw[kTreeTopK];
    hive::ze::row_log_weights(ids0, probs0, kTreeTopK, opts->ze_seed, opts->ze_abs_pos, opts->ze_beta, ze_lw);
    for (int i = 0; i < kTreeTopK; ++i) {
      probs0[i] = std::isfinite(ze_lw[i]) ? std::exp(ze_lw[i]) : 0.f;
      order0[i] = i;
    }
    std::sort(order0, order0 + kTreeTopK, [&](int a, int b) { return probs0[a] > probs0[b]; });
    ch0_idx = order0[0];
  } else if (do_sample) {
    const double rv = uni(*sample_rng);
    double cdf = 0.0;
    ch0_idx = 15;
    for (int i = 0; i < kTreeTopK; ++i) {
      cdf += probs0[i];
      if (rv < cdf) { ch0_idx = i; break; }
    }
  }

  const int nid0 = out_tree.add_child(0, ids0[ch0_idx], neural_cap);
  if (nid0 < 0) return false;
  if (do_sample) attach_q(0, ids0, probs0);

  const float p0_top1 = tprobs0[torder0[0]];
  const float conf0 = dw.conf_w.p ? (1.0f / (1.0f + std::exp(-tree_step0_h_->conf0))) : p0_top1;
  const float score0 = 0.55f * p0_top1 + 0.45f * conf0;

  // Confidence-gated spine depth: avoids wasting 512-expert MoE bandwidth on unreachable deep nodes.
  int spine_Q = Q;
  if (score0 < 0.25f) spine_Q = 1;
  else if (score0 < 0.46f) spine_Q = std::min(Q, 3);
  else if (score0 < 0.68f) spine_Q = std::min(Q, 5);

  struct ForkCand {
    int par_nid;
    int32_t tok;
    float gain;
    bool is_root_ch1;
  };
  ForkCand forks[kMaxSteps + 2];
  int n_forks = 0;

  // Best root sibling candidate (ch1)
  int ch1_idx = -1;
  float ch1_gain = 0.f;
  for (int r = 0; r < kTreeTopK; ++r) {
    const int ci = (do_sample || use_ze) ? order0[r] : torder0[r];
    if (ci == ch0_idx) continue;
    if (do_sample) {
      const float alpha0 = std::clamp(0.48f + 0.48f * probs0[order0[0]], 0.54f, 0.96f);
      const float inv_non = 1.0f / std::max(0.05f, 1.0f - probs0[ch0_idx]);
      ch1_gain = (1.0f - alpha0) * std::min(1.0f, probs0[ci] * inv_non);
    } else if (use_ze) {
      ch1_gain = probs0[ci];
    } else {
      ch1_gain = tprobs0[ci];
    }
    ch1_idx = ci;
    break;
  }
  const float min_fork_gain = do_sample ? 0.11f : 0.135f;
  if (ch1_idx >= 0 && ch1_gain >= min_fork_gain) {
    forks[n_forks++] = {0, ids0[ch1_idx], ch1_gain, true};
  }
  const bool eval_ch1_step1 = (spine_Q > 1 && ch1_idx >= 0 && ch1_gain >= 0.16f && p0_top1 < 0.78f && neural_cap >= 4);

  int32_t ch1_next_tok = -1;
  float ch1_next_gain = 0.f;
  int32_t ch1_q_ids[kTreeTopK];
  float ch1_q_probs[kTreeTopK];
  bool ch1_has_q = false;

  if (spine_Q > 1 && out_tree.size() < neural_cap) {
    tree_roll_in_h_->prev_ids[0] = ids0[ch0_idx];
    if (eval_ch1_step1) tree_roll_in_h_->prev_ids[1] = ids0[ch1_idx];
    const int M1 = eval_ch1_step1 ? 2 : 1;

    if (do_sample) {
      for (int step = 1; step < spine_Q; ++step) tree_roll_in_h_->u[step] = uni(*sample_rng);
      if (eval_ch1_step1) tree_roll_in_h_->u[spine_Q] = uni(*sample_rng);
    }
    // Single packed H2D copy (16 B greedy or <= 144 B sampled) replaces 2 separate H2D calls!
    const size_t h2d_bytes = do_sample ? (offsetof(TreeRolloutIn, u) + (size_t)(spine_Q + (eval_ch1_step1 ? 1 : 0)) * sizeof(double))
                                       : ((size_t)M1 * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(tree_roll_in_d_.p, tree_roll_in_h_, h2d_bytes, cudaMemcpyHostToDevice, st));

    // Single CUDA Graph rolling out ALL steps `1 .. spine_Q - 1` on GPU with zero intermediate host syncs!
    // Encode exact float bit pattern of gpu_pick_it + pmi flag in extra key so changing temperature never replays stale args.
    const float gpu_pick_it = (do_sample && !pmi) ? inv_st : 0.f;
    const double* u_dev = (do_sample && !pmi) ? tri_d->u : nullptr;
    uint32_t it_bits = 0;
    std::memcpy(&it_bits, &gpu_pick_it, sizeof(it_bits));
    const uint64_t roll_extra = (static_cast<uint64_t>(pmi != nullptr ? 1u : 0u) << 32) | it_bits;
    gpu_region(M1, do_sample ? 34 : 33, spine_Q, Q, st, [&] {
      run_lc_branches(1, tri_d->prev_ids, M1, tro_d->conf + 1);
      hy4_tree_spine_pick(ts0_d->top_ids, ts0_d->top_vals, M1,
                          gpu_pick_it, u_dev, 1, /*out_slot=*/0,
                          tro_d->hist_ids, tro_d->hist_vals,
                          tro_d->chosen, tri_d->prev_ids, st);
      for (int step = 2; step < spine_Q; ++step) {
        const int out_slot = (step - 1) + (eval_ch1_step1 ? 1 : 0);
        run_lc_branches(step, tri_d->prev_ids, 1, tro_d->conf + step);
        hy4_tree_spine_pick(ts0_d->top_ids, ts0_d->top_vals, 1,
                            gpu_pick_it, u_dev, step, out_slot,
                            tro_d->hist_ids, tro_d->hist_vals,
                            tro_d->chosen, tri_d->prev_ids, st);
      }
    }, roll_extra);

    // Single 2.1 KiB D2H copy replaces 4 separate cudaMemcpyAsync calls!
    CUDA_CHECK(cudaMemcpyAsync(tree_roll_out_h_, tree_roll_out_d_.p, sizeof(TreeRolloutOut), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    float spine_reach = do_sample ? std::clamp(0.48f + 0.48f * probs0[order0[0]], 0.54f, 0.96f)
                                  : (use_ze ? probs0[ch0_idx] : p0_top1);
    int cur_u = nid0;
    int32_t prev2_tok = anchor_tok;
    int32_t prev1_tok = ids0[ch0_idx];

    for (int step = 1; step < spine_Q && out_tree.size() < neural_cap; ++step) {
      const int row_idx = (step == 1) ? 0 : ((step - 1) + (eval_ch1_step1 ? 1 : 0));
      const int32_t* ids_s = tree_roll_out_h_->hist_ids + row_idx * kTreeTopK;
      const float* sc_s = tree_roll_out_h_->hist_vals + row_idx * kTreeTopK;
      float probs_s[kTreeTopK], tprobs_s[kTreeTopK];
      int order_s[kTreeTopK], torder_s[kTreeTopK];
      compute_row_probs(ids_s, sc_s, prev2_tok, prev1_tok, true, probs_s, order_s, tprobs_s, torder_s);

      const float p_top1 = tprobs_s[torder_s[0]];
      const float conf_s = dw.conf_w.p ? (1.0f / (1.0f + std::exp(-tree_roll_out_h_->conf[step]))) : p_top1;
      if (step >= 2 && (spine_reach < 0.18f || (0.5f * p_top1 + 0.5f * conf_s) < 0.24f)) {
        break;
      }

      int chosen_s = 0;
      if (use_ze) {
        float ze_lw[kTreeTopK];
        hive::ze::row_log_weights(ids_s, probs_s, kTreeTopK, opts->ze_seed, opts->ze_abs_pos + (int64_t)step, opts->ze_beta, ze_lw);
        for (int i = 0; i < kTreeTopK; ++i) {
          probs_s[i] = std::isfinite(ze_lw[i]) ? std::exp(ze_lw[i]) : 0.f;
          order_s[i] = i;
        }
        std::sort(order_s, order_s + kTreeTopK, [&](int a, int b) { return probs_s[a] > probs_s[b]; });
        chosen_s = order_s[0];
      } else if (do_sample && !pmi) {
        chosen_s = std::clamp<int>(tree_roll_out_h_->chosen[step], 0, kTreeTopK - 1);
      } else if (do_sample) {
        const double rv = tree_roll_in_h_->u[step];
        double cdf = 0.0;
        chosen_s = 15;
        for (int i = 0; i < kTreeTopK; ++i) {
          cdf += probs_s[i];
          if (rv < cdf) { chosen_s = i; break; }
        }
      } else {
        chosen_s = torder_s[0];
      }

      const int nid_s = out_tree.add_child(cur_u, ids_s[chosen_s], neural_cap);
      if (nid_s < 0) break;
      if (do_sample) attach_q(cur_u, ids_s, probs_s);

      // Record best mid-spine fork candidate if marginal expected acceptance gain exceeds MoE break-even threshold.
      for (int r = 0; r < kTreeTopK; ++r) {
        const int ci = (do_sample || use_ze) ? order_s[r] : torder_s[r];
        if (ci == chosen_s) continue;
        float fg = 0.f;
        if (do_sample) {
          const float alpha_s = std::clamp(0.48f + 0.48f * probs_s[order_s[0]], 0.54f, 0.96f);
          const float inv_non = 1.0f / std::max(0.05f, 1.0f - probs_s[chosen_s]);
          fg = spine_reach * (1.0f - alpha_s) * std::min(1.0f, probs_s[ci] * inv_non);
        } else if (use_ze) {
          fg = spine_reach * probs_s[ci];
        } else {
          fg = spine_reach * tprobs_s[ci];
        }
        if (fg >= min_fork_gain && n_forks < kMaxSteps + 2) forks[n_forks++] = {cur_u, ids_s[ci], fg, false};
        break;
      }

      const float step_surv = do_sample ? std::clamp(0.48f + 0.48f * probs_s[order_s[0]], 0.54f, 0.96f)
                                        : (use_ze ? probs_s[chosen_s] : (0.6f * p_top1 + 0.4f * conf_s));
      spine_reach *= step_surv;
      prev2_tok = prev1_tok;
      prev1_tok = ids_s[chosen_s];
      cur_u = nid_s;
      // If ZE or PMI picked a non-0 token different from GPU rollout's ids_s[0], stop deeper spine to keep 100% conditioning.
      if (!do_sample && chosen_s != 0) break;
    }

    if (eval_ch1_step1) {
      const int32_t* ids_b = tree_roll_out_h_->hist_ids + 1 * kTreeTopK;
      const float* sc_b = tree_roll_out_h_->hist_vals + 1 * kTreeTopK;
      float probs_b[kTreeTopK], tprobs_b[kTreeTopK];
      int order_b[kTreeTopK], torder_b[kTreeTopK];
      compute_row_probs(ids_b, sc_b, anchor_tok, ids0[ch1_idx], false, probs_b, order_b, tprobs_b, torder_b);
      if (do_sample) {
        const double rv = tree_roll_in_h_->u[spine_Q];
        double cdf = 0.0;
        int cb = 15;
        for (int i = 0; i < kTreeTopK; ++i) {
          cdf += probs_b[i];
          if (rv < cdf) { cb = i; break; }
        }
        ch1_next_tok = ids_b[cb];
        ch1_next_gain = ch1_gain * std::clamp(0.48f + 0.48f * probs_b[order_b[0]], 0.54f, 0.96f);
        std::memcpy(ch1_q_ids, ids_b, kTreeTopK * sizeof(int32_t));
        std::memcpy(ch1_q_probs, probs_b, kTreeTopK * sizeof(float));
        ch1_has_q = true;
      } else {
        const int cb = torder_b[0];
        ch1_next_tok = ids_b[cb];
        ch1_next_gain = ch1_gain * tprobs_b[cb];
      }
    }
  }

  // Attach up to 2 high-expected-gain side forks (strictly above MoE bandwidth break-even).
  std::sort(forks, forks + n_forks, [](const ForkCand& a, const ForkCand& b) { return a.gain > b.gain; });
  int forks_added = 0;
  int root_ch1_nid = -1;
  for (int fi = 0; fi < n_forks; ++fi) {
    const auto& fc = forks[fi];
    if (forks_added >= 2 || out_tree.size() >= neural_cap) break;
    const int fnid = out_tree.add_child(fc.par_nid, fc.tok, neural_cap);
    if (fnid >= 0) {
      ++forks_added;
      if (fc.is_root_ch1) root_ch1_nid = fnid;
    }
  }
  if (root_ch1_nid >= 0 && ch1_next_tok >= 0 && ch1_next_gain >= min_fork_gain &&
      forks_added < 2 && out_tree.size() < neural_cap) {
    const int cnid = out_tree.add_child(root_ch1_nid, ch1_next_tok, neural_cap);
    if (cnid >= 0 && do_sample && ch1_has_q) {
      attach_q(root_ch1_nid, ch1_q_ids, ch1_q_probs);
    }
  }

  if (sfx && !sfx->empty()) {
    const int sfx_cap = std::min(cap, ((int)sfx->size() >= 4) ? std::max(neural_cap, 12) : neural_cap);
    if (out_tree.size() < sfx_cap) {
      hive::tree::merge_suffix_branch(out_tree, *sfx, sfx_cap);
    }
  }
  return out_tree.size() >= 2;
}

}  // namespace hive::hy4
