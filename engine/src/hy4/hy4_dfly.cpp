// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash DFly2 5-layer speculative drafter (`model.dfly_layers.*`):
//   Zero-sync single-sequence drafting and batched `S <= 8` drafting in 1 forward pass + 1 stream sync.
#include "hive/hy4/hy4_dfly.h"

#include <algorithm>
#include <cmath>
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
}  // namespace

Hy4Dfly::Hy4Dfly(Hy4Model& model, Hy4KvFmt kv_fmt) : model_(model), kv_fmt_(kv_fmt) {
  const Hy4Config& c = model.cfg();
  if (!model.has_dfly()) return;
  enabled_ = true;
  block_size_ = c.dfly_block_size;
  mask_tok_ = c.dfly_mask_token_id;
  n_layers_ = c.dfly_layers;
  H_ = c.hidden;
  V_ = c.vocab;
  I_ = c.dfly_inter;
  hc_I_ = c.dfly_hc_inter;
  n_heads_ = c.sparse_heads;  // 32
  q_lora_ = c.q_lora;
  kv_lora_ = c.kv_lora;
  qk_nope_ = c.qk_nope;
  qk_rope_ = c.qk_rope;
  v_head_ = c.v_head;

  tgt_sparse_idx_.resize(n_layers_);
  for (int i = 0; i < n_layers_; ++i) {
    const int tl = c.dfly_target_layers[i];
    HIVE_CHECK(tl >= 0 && tl < c.n_layers && c.sparse_idx[tl] >= 0, "DFly target layer must be a sparse layer");
    tgt_sparse_idx_[i] = c.sparse_idx[tl];
  }

  const int max_S = kMaxBatch;
  const int max_Q = max_S * block_size_;  // 48 rows
  const int max_steps = std::max(1, block_size_ - 1);

  ids_d_.alloc((size_t)max_Q * sizeof(int32_t));
  pos3d_d_.alloc((size_t)max_Q * 3 * sizeof(int32_t));
  prev_ids_d_.alloc((size_t)max_S * sizeof(int32_t));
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

  hc_cat_d_.alloc((size_t)max_S * 2 * H_ * 2);
  hc_g_d_.alloc((size_t)max_S * hc_I_ * 2);
  hc_u_d_.alloc((size_t)max_S * hc_I_ * 2);
  hc_mid_d_.alloc((size_t)max_S * hc_I_ * 2);
  hc_out_d_.alloc((size_t)max_S * H_ * 2);
  prev_emb_d_.alloc((size_t)max_S * H_ * 2);

  logits_d_.alloc((size_t)max_S * V_ * sizeof(float));
  conf_d_.alloc((size_t)max_steps * max_S * sizeof(float));
  argmax_d_.alloc((size_t)max_steps * max_S * sizeof(int32_t));

  ids_h_ = alloc_pinned<int32_t>(max_Q);
  pos3d_h_ = alloc_pinned<int32_t>(max_Q * 3);
  prev_ids_h_ = alloc_pinned<int32_t>(max_S);
  argmax_h_ = alloc_pinned<int32_t>((size_t)max_steps * max_S);
  conf_h_ = alloc_pinned<float>((size_t)max_steps * max_S);

  const size_t meta_slots = (size_t)std::max(1, n_layers_) * max_S;
  b_tgt_kvc_h_ = alloc_pinned<const void*>(meta_slots);
  b_tgt_kpe_h_ = alloc_pinned<const bf16*>(meta_slots);
  b_hist_idx_h_ = alloc_pinned<const int32_t*>(meta_slots);
  b_hist_n_h_ = alloc_pinned<int32_t>(meta_slots);
  b_dense_h_ = alloc_pinned<uint8_t>(meta_slots);
  b_tgt_kvc_d_.alloc((size_t)max_S * sizeof(const void*));
  b_tgt_kpe_d_.alloc((size_t)max_S * sizeof(const bf16*));
  b_hist_idx_d_.alloc((size_t)max_S * sizeof(const int32_t*));
  b_hist_n_d_.alloc((size_t)max_S * sizeof(int32_t));
  b_dense_d_.alloc((size_t)max_S);
}

Hy4Dfly::~Hy4Dfly() {
  for (auto& entry : graphs_) if (entry.second.exec) cudaGraphExecDestroy(entry.second.exec);
  for (void* p : {(void*)ids_h_, (void*)pos3d_h_, (void*)prev_ids_h_, (void*)argmax_h_, (void*)conf_h_,
                  (void*)b_tgt_kvc_h_, (void*)b_tgt_kpe_h_, (void*)b_hist_idx_h_, (void*)b_hist_n_h_,
                  (void*)b_dense_h_}) {
    if (p) cudaFreeHost(p);
  }
}

void Hy4Dfly::prepare_graphs(DevBuf& tmp) {
  size_t bytes = 0;
  for (const auto& lw : model_.dfly().layers) {
    for (const Hy4Linear* w : {&lw.attn.linear_gate, &lw.attn.q_b, &lw.attn.o_proj, &lw.mlp_gate, &lw.mlp_up, &lw.mlp_down})
      if (w->is_fp8) bytes = std::max(bytes, (size_t)w->N * w->K * sizeof(bf16));
  }
  // All allocation happens before capture. Invalidate captures if a caller replaces its scratch.
  if (tmp.n < bytes) tmp.alloc(bytes);
  if (graph_tmp_ != tmp.p) {
    for (auto& entry : graphs_) if (entry.second.exec) CUDA_CHECK(cudaGraphExecDestroy(entry.second.exec));
    graphs_.clear();
    graph_tmp_ = tmp.p;
  }
}

void Hy4Dfly::gpu_region(int batch, int region, int steps, cudaStream_t st, const std::function<void()>& body) {
  static const bool off = getenv("HIVE_NO_GRAPH") && strcmp(getenv("HIVE_NO_GRAPH"), "0") != 0;
  if (off) { ++graph_eager_; body(); return; }
  const int key = (batch << 16) | (region << 8) | steps;
  auto& g = graphs_[key];
  if (!g.seen || g.disabled) {
    g.seen = true;
    ++graph_eager_;
    body();  // First use loads modules and warms cuBLAS outside capture.
    return;
  }
  if (!g.exec) {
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
      if (status == cudaSuccess) status = cudaGraphInstantiate(&g.exec, captured, 0);
      if (captured) CUDA_CHECK(cudaGraphDestroy(captured));
    }
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      g.disabled = true;
      ++graph_eager_;
      body();
      return;
    }
    ++graph_captures_;
  }
  CUDA_CHECK(cudaGraphLaunch(g.exec, st));
  ++graph_replays_;
}

void Hy4Dfly::draft(const Hy4Seq& seq, int32_t anchor_tok, int n_drafts, std::vector<int32_t>& out_tokens,
                    std::vector<float>& out_conf, Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  out_tokens.clear();
  out_conf.clear();
  if (!enabled_ || !seq.h_last_valid || seq.pos <= 0 || n_drafts <= 0) return;
  const int steps = std::min(n_drafts, block_size_ - 1);
  const int Q = block_size_;
  const Hy4Config& c = model_.cfg();
  const Hy4DflyWeights& dw = model_.dfly();
  if (seq.pos + Q > seq.cap) return;

  prepare_graphs(dequant_tmp);
  // 1. Prepare block input_ids = [anchor_tok, mask, mask, mask, mask, mask] and 3D M-RoPE positions
  ids_h_[0] = anchor_tok;
  for (int i = 1; i < Q; ++i) ids_h_[i] = mask_tok_;
  for (int i = 0; i < Q; ++i) {
    const int32_t rp = static_cast<int32_t>(seq.pos + seq.rope_delta + i);
    pos3d_h_[3 * i + 0] = rp;
    pos3d_h_[3 * i + 1] = rp;
    pos3d_h_[3 * i + 2] = rp;
  }
  CUDA_CHECK(cudaMemcpyAsync(ids_d_.p, ids_h_, (size_t)Q * sizeof(int32_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(pos3d_d_.p, pos3d_h_, (size_t)Q * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st));

  CUDA_CHECK(cudaMemcpyAsync(h_last_batch_d_.p, seq.h_last.p, (size_t)H_ * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
  gpu_region(1, 0, 0, st, [&] {
  // 2. Embed block tokens + mtp_fusion on slot 0: anchors + gate * eh_proj([enorm(anchors), hnorm(h_last)])
  hy4_embed_lookup(model_.embed_tokens().as<bf16>(), ids_d_.as<int32_t>(), h_d_.as<bf16>(), Q, H_, st);
  hy4_rmsnorm_concat2(h_d_.as<bf16>(), dw.fusion_enorm.as<bf16>(), h_last_batch_d_.as<bf16>(), dw.fusion_hnorm.as<bf16>(),
                      fusion_cat_d_.as<bf16>(), H_, c.rms_eps, st);
  hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), 1, H_, 2 * H_, blas, st);
  hy4_gated_residual_add(h_d_.as<bf16>(), dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), H_, st);

  });

  // 3. Run 5 DFly layers reusing target sparse KV & top-2048 indices of layers [25, 29, 33, 37, 41]
  const float scale = 1.0f / std::sqrt((float)(qk_nope_ + qk_rope_));
  for (int li = 0; li < n_layers_; ++li) {
    const Hy4DflyLayerWeights& lw = dw.layers[li];
    const int si = tgt_sparse_idx_[li];

    gpu_region(1, 1 + li, 0, st, [&] {
    // Pre-attention norm
    hy4_rmsnorm(h_d_.as<bf16>(), lw.in_norm.as<bf16>(), ln_d_.as<bf16>(), Q, H_, c.rms_eps, st);

    // Gated MLA projections
    hy4_linear(lw.attn.linear_gate, ln_d_.as<bf16>(), Q, gate_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_bf16_gemv(ln_d_.as<bf16>(), lw.attn.q_a.as<bf16>(), q_a_d_.as<bf16>(), Q, q_lora_, H_, blas, st);
    hy4_rmsnorm(q_a_d_.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), q_a_d_.as<bf16>(), Q, q_lora_, c.rms_eps, st);
    hy4_linear(lw.attn.q_b, q_a_d_.as<bf16>(), Q, q_b_d_.as<bf16>(), blas, dequant_tmp, st);

    // Draft KV projection (causal across the 6 block rows; does not mutate target KV)
    hy4_bf16_gemv(ln_d_.as<bf16>(), lw.attn.kv_a.as<bf16>(), kv_a_d_.as<bf16>(), Q, kv_lora_ + qk_rope_, H_, blas, st);
    hy4_split_kv_a_norm(kv_a_d_.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), draft_kv_c_d_.as<bf16>(), draft_k_pe_d_.as<bf16>(),
                        Q, c.rms_eps, st);

    // Split q_b -> q_nope_hm [32, Q, 192] + q_pe_mh [Q, 32, 64]
    hy4_split_q_b(q_b_d_.as<bf16>(), Q, n_heads_, q_nope_d_.as<bf16>(), q_pe_d_.as<bf16>(), st);
    hy4_mrope_inplace(q_pe_d_.as<bf16>(), n_heads_, qk_rope_, 0, draft_k_pe_d_.as<bf16>(), qk_rope_, 0,
                      pos3d_d_.as<int32_t>(), Q, c.sparse_rope_theta,
                      c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st);

    // Absorbed q_abs: [32, Q, 192] @ [32, 192, 512] -> [32, Q, 512] -> transpose to [Q, 32, 512]
    blas.gemm_bf16_nn_batched(q_nope_d_.as<bf16>(), (long)Q * qk_nope_, lw.attn.w_uk.as<bf16>(), (long)qk_nope_ * kv_lora_,
                              o_lat_d_.as<bf16>(), (long)Q * kv_lora_, Q, kv_lora_, qk_nope_, n_heads_);
    hy4_transpose_hm_to_mh(o_lat_d_.as<bf16>(), q_abs_d_.as<bf16>(), n_heads_, Q, kv_lora_, st);

    });

    // Attention over target sparse KV history + causal draft rows
    HIVE_CHECK(seq.kv_fmt == kv_fmt_, "DFly target KV format mismatch");
    const bool dense_hist = (seq.pos <= c.dfly_target_topk) || (seq.dfly_last_topk_n[li] <= 0);
    const int hist_n = dense_hist ? (int)seq.pos : seq.dfly_last_topk_n[li];
    const int32_t* hist_idx = dense_hist ? nullptr : seq.dfly_last_topk[li].as<int32_t>();
    hy4_dfly_mla_attn(q_abs_d_.as<bf16>(), q_pe_d_.as<bf16>(),
                      seq.sp_kv_c[si].p, seq.sp_k_pe[si].as<bf16>(),
                      hist_idx, hist_n, dense_hist,
                      draft_kv_c_d_.as<bf16>(), draft_k_pe_d_.as<bf16>(),
                      lw.attn.sinks.as<float>(), Q, n_heads_, scale, o_lat_d_.as<bf16>(), st, kv_fmt_);

    gpu_region(1, 1 + n_layers_ + li, 0, st, [&] {
    // Project absorbed output through w_uv
    hy4_transpose_mh_to_hm(o_lat_d_.as<bf16>(), q_abs_d_.as<bf16>(), Q, n_heads_, kv_lora_, st);
    blas.gemm_bf16_batched(q_abs_d_.as<bf16>(), (long)Q * kv_lora_, lw.attn.w_uv.as<bf16>(), (long)v_head_ * kv_lora_,
                           mlp_g_d_.as<bf16>(), (long)Q * v_head_, Q, v_head_, kv_lora_, n_heads_);
    hy4_transpose_hm_to_mh(mlp_g_d_.as<bf16>(), attn_out_d_.as<bf16>(), n_heads_, Q, v_head_, st);

    // Output gating + o_proj + post_proj_norm + residual
    hy4_sigmoid_gate_mul(attn_out_d_.as<bf16>(), gate_d_.as<bf16>(), Q, n_heads_ * v_head_, st);
    hy4_linear(lw.attn.o_proj, attn_out_d_.as<bf16>(), Q, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    if (lw.attn.post_proj_norm.p) {
      hy4_rmsnorm(sub_d_.as<bf16>(), lw.attn.post_proj_norm.as<bf16>(), sub_d_.as<bf16>(), Q, H_, c.rms_eps, st);
    }
    hy4_add_bf16(h_d_.as<bf16>(), sub_d_.as<bf16>(), h_d_.as<bf16>(), Q * H_, st);

    // Post-attention norm + FP8 dense MLP (inter=9216, plain SwiGLU) + residual
    hy4_rmsnorm(h_d_.as<bf16>(), lw.post_attn_norm.as<bf16>(), ln_d_.as<bf16>(), Q, H_, c.rms_eps, st);
    hy4_linear(lw.mlp_gate, ln_d_.as<bf16>(), Q, mlp_g_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_linear(lw.mlp_up, ln_d_.as<bf16>(), Q, mlp_u_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_silu_mul(mlp_g_d_.as<bf16>(), mlp_u_d_.as<bf16>(), mlp_mid_d_.as<bf16>(), Q, I_, st);
    hy4_linear(lw.mlp_down, mlp_mid_d_.as<bf16>(), Q, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_add_bf16(h_d_.as<bf16>(), sub_d_.as<bf16>(), h_d_.as<bf16>(), Q * H_, st);
    });
  }

  gpu_region(1, 1 + 2 * n_layers_, steps, st, [&] {
  // 4. Final norm
  hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), Q, H_, c.rms_eps, st);

  // 5. Zero-sync sequential hidden_correction + lm_head argmax + confidence for step = 0..steps-1
  //    Step 0 reads `anchor_tok` directly from `ids_d_[0]`; step > 0 reads previous `argmax_d_[step - 1]` on GPU.
  for (int step = 0; step < steps; ++step) {
    const bf16* h_row = h_d_.as<bf16>() + (size_t)(step + 1) * H_;
    const int32_t* prev_tok_d = (step == 0) ? ids_d_.as<int32_t>() : (argmax_d_.as<int32_t>() + (step - 1));
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_tok_d, prev_emb_d_.as<bf16>(), 1, H_, st);

    hy4_rmsnorm_concat2(h_row, dw.hc_hidden_norm.as<bf16>(), prev_emb_d_.as<bf16>(), dw.hc_embed_norm.as<bf16>(),
                        hc_cat_d_.as<bf16>(), H_, c.rms_eps, st);
    hy4_bf16_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.hc_gate_proj.as<bf16>(), dw.hc_up_proj.as<bf16>(),
                          hc_mid_d_.as<bf16>(), hc_g_d_.as<bf16>(), hc_u_d_.as<bf16>(), 1, hc_I_, 2 * H_, blas, st);
    hy4_bf16_gemv(hc_mid_d_.as<bf16>(), dw.hc_down_proj.as<bf16>(), hc_out_d_.as<bf16>(), 1, H_, hc_I_, blas, st);
    hy4_add_bf16(h_row, hc_out_d_.as<bf16>(), hc_out_d_.as<bf16>(), H_, st);

    hy4_bf16_gemv_f32out(hc_out_d_.as<bf16>(), model_.lm_head().as<bf16>(), logits_d_.as<float>(), 1, V_, H_, blas, st);
    k::argmax_rows(logits_d_.as<float>(), 1, V_, argmax_d_.as<int32_t>() + step, st);
    if (dw.conf_w.p) {
      hy4_dfly_confidence(hc_out_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                          conf_d_.as<float>() + step, H_, st, 1);
    }
  }

  });

  CUDA_CHECK(cudaMemcpyAsync(argmax_h_, argmax_d_.p, (size_t)steps * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  if (dw.conf_w.p) {
    CUDA_CHECK(cudaMemcpyAsync(conf_h_, conf_d_.p, (size_t)steps * sizeof(float), cudaMemcpyDeviceToHost, st));
  }
  CUDA_CHECK(cudaStreamSynchronize(st));

  out_tokens.assign(argmax_h_, argmax_h_ + steps);
  out_conf.resize(steps);
  for (int step = 0; step < steps; ++step) {
    out_conf[step] = dw.conf_w.p ? conf_h_[step] : 5.0f;
  }
}

void Hy4Dfly::draft_batch(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                          std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf,
                          Blas& blas, DevBuf& dequant_tmp, cudaStream_t st) {
  const int N_in = (int)seqs.size();
  out_tokens.assign(N_in, {});
  out_conf.assign(N_in, {});
  if (!enabled_ || N_in <= 0 || n_drafts <= 0) return;

  const int Q = block_size_;
  const int steps = std::min(n_drafts, Q - 1);
  if (steps <= 0) return;

  // Filter eligible sequences
  std::vector<int> elig;
  elig.reserve(N_in);
  for (int i = 0; i < N_in; ++i) {
    const Hy4Seq* s = seqs[i];
    if (s && s->h_last_valid && s->pos > 0 && s->pos + Q <= s->cap) elig.push_back(i);
  }
  const int S = (int)elig.size();
  if (S == 0) return;
  if (S == 1) {
    const int i = elig[0];
    draft(*seqs[i], anchor_toks[i], n_drafts, out_tokens[i], out_conf[i], blas, dequant_tmp, st);
    return;
  }
  HIVE_CHECK(S <= kMaxBatch, "Hy4Dfly::draft_batch S exceeds kMaxBatch");

  const Hy4Config& c = model_.cfg();
  const Hy4DflyWeights& dw = model_.dfly();
  const int M = S * Q;

  prepare_graphs(dequant_tmp);
  // 1. Pack [S, Q] block input_ids and 3D M-RoPE positions
  for (int s = 0; s < S; ++s) {
    const int orig = elig[s];
    const Hy4Seq& seq = *seqs[orig];
    prev_ids_h_[s] = anchor_toks[orig];
    ids_h_[s * Q + 0] = anchor_toks[orig];
    for (int i = 1; i < Q; ++i) ids_h_[s * Q + i] = mask_tok_;
    for (int i = 0; i < Q; ++i) {
      const int row = s * Q + i;
      const int32_t rp = static_cast<int32_t>(seq.pos + seq.rope_delta + i);
      pos3d_h_[3 * row + 0] = rp;
      pos3d_h_[3 * row + 1] = rp;
      pos3d_h_[3 * row + 2] = rp;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_last_batch_d_.as<bf16>() + (size_t)s * H_, seq.h_last.p,
                               (size_t)H_ * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
  }
  CUDA_CHECK(cudaMemcpyAsync(ids_d_.p, ids_h_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(pos3d_d_.p, pos3d_h_, (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(prev_ids_d_.p, prev_ids_h_, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));

  gpu_region(S, 0, 0, st, [&] {
  // 2. Embed all S*Q rows + batched mtp_fusion on slot 0 of every sequence
  hy4_embed_lookup(model_.embed_tokens().as<bf16>(), ids_d_.as<int32_t>(), h_d_.as<bf16>(), M, H_, st);
  hy4_rmsnorm_concat2_batch(h_d_.as<bf16>(), Q * H_, dw.fusion_enorm.as<bf16>(),
                            h_last_batch_d_.as<bf16>(), H_, dw.fusion_hnorm.as<bf16>(),
                            fusion_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
  hy4_bf16_gemv(fusion_cat_d_.as<bf16>(), dw.fusion_eh_proj.as<bf16>(), fusion_out_d_.as<bf16>(), S, H_, 2 * H_, blas, st);
  hy4_gated_residual_add_strided(h_d_.as<bf16>(), Q * H_, dw.fusion_gate.as<bf16>(), fusion_out_d_.as<bf16>(), S, H_, st);

  });

  // 3. Run all 5 DFly layers batched across M = S * Q rows
  const float scale = 1.0f / std::sqrt((float)(qk_nope_ + qk_rope_));
  for (int li = 0; li < n_layers_; ++li) {
    const Hy4DflyLayerWeights& lw = dw.layers[li];
    const int si = tgt_sparse_idx_[li];

    gpu_region(S, 1 + li, 0, st, [&] {
    hy4_rmsnorm(h_d_.as<bf16>(), lw.in_norm.as<bf16>(), ln_d_.as<bf16>(), M, H_, c.rms_eps, st);

    hy4_linear(lw.attn.linear_gate, ln_d_.as<bf16>(), M, gate_d_.as<bf16>(), blas, dequant_tmp, st);
    blas.gemm_bf16(ln_d_.as<bf16>(), lw.attn.q_a.as<bf16>(), q_a_d_.as<bf16>(), M, q_lora_, H_);
    hy4_rmsnorm(q_a_d_.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), q_a_d_.as<bf16>(), M, q_lora_, c.rms_eps, st);
    hy4_linear(lw.attn.q_b, q_a_d_.as<bf16>(), M, q_b_d_.as<bf16>(), blas, dequant_tmp, st);

    blas.gemm_bf16(ln_d_.as<bf16>(), lw.attn.kv_a.as<bf16>(), kv_a_d_.as<bf16>(), M, kv_lora_ + qk_rope_, H_);
    hy4_split_kv_a_norm(kv_a_d_.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), draft_kv_c_d_.as<bf16>(), draft_k_pe_d_.as<bf16>(),
                        M, c.rms_eps, st);

    hy4_split_q_b(q_b_d_.as<bf16>(), M, n_heads_, q_nope_d_.as<bf16>(), q_pe_d_.as<bf16>(), st);
    hy4_mrope_inplace(q_pe_d_.as<bf16>(), n_heads_, qk_rope_, 0, draft_k_pe_d_.as<bf16>(), qk_rope_, 0,
                      pos3d_d_.as<int32_t>(), M, c.sparse_rope_theta,
                      c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st);

    blas.gemm_bf16_nn_batched(q_nope_d_.as<bf16>(), (long)M * qk_nope_, lw.attn.w_uk.as<bf16>(), (long)qk_nope_ * kv_lora_,
                              o_lat_d_.as<bf16>(), (long)M * kv_lora_, M, kv_lora_, qk_nope_, n_heads_);
    hy4_transpose_hm_to_mh(o_lat_d_.as<bf16>(), q_abs_d_.as<bf16>(), n_heads_, M, kv_lora_, st);

    });

    // Upload per-sequence target sparse KV/topk metadata for this DFly layer
    const size_t loff = (size_t)li * kMaxBatch;
    int max_hist = 0;
    for (int s = 0; s < S; ++s) {
      const Hy4Seq& seq = *seqs[elig[s]];
      const bool dense = (seq.pos <= c.dfly_target_topk) || (seq.dfly_last_topk_n[li] <= 0);
      const int hn = dense ? (int)seq.pos : seq.dfly_last_topk_n[li];
      HIVE_CHECK(seq.kv_fmt == kv_fmt_, "DFly batch target KV format mismatch");
      b_tgt_kvc_h_[loff + s] = seq.sp_kv_c[si].p;
      b_tgt_kpe_h_[loff + s] = seq.sp_k_pe[si].as<bf16>();
      b_hist_idx_h_[loff + s] = dense ? nullptr : seq.dfly_last_topk[li].as<int32_t>();
      b_hist_n_h_[loff + s] = hn;
      b_dense_h_[loff + s] = dense ? 1 : 0;
      if (hn > max_hist) max_hist = hn;
    }
    CUDA_CHECK(cudaMemcpyAsync(b_tgt_kvc_d_.p, b_tgt_kvc_h_ + loff, (size_t)S * sizeof(const void*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b_tgt_kpe_d_.p, b_tgt_kpe_h_ + loff, (size_t)S * sizeof(const bf16*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b_hist_idx_d_.p, b_hist_idx_h_ + loff, (size_t)S * sizeof(const int32_t*), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b_hist_n_d_.p, b_hist_n_h_ + loff, (size_t)S * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(b_dense_d_.p, b_dense_h_ + loff, (size_t)S, cudaMemcpyHostToDevice, st));

    hy4_dfly_mla_attn_batch(q_abs_d_.as<bf16>(), q_pe_d_.as<bf16>(),
                            b_tgt_kvc_d_.as<const void*>(), b_tgt_kpe_d_.as<const bf16*>(),
                            b_hist_idx_d_.as<const int32_t*>(), b_hist_n_d_.as<int32_t>(),
                            b_dense_d_.as<uint8_t>(), max_hist,
                            draft_kv_c_d_.as<bf16>(), draft_k_pe_d_.as<bf16>(),
                            lw.attn.sinks.as<float>(), S, Q, n_heads_, scale, o_lat_d_.as<bf16>(), st, kv_fmt_);

    gpu_region(S, 1 + n_layers_ + li, 0, st, [&] {
    hy4_transpose_mh_to_hm(o_lat_d_.as<bf16>(), q_abs_d_.as<bf16>(), M, n_heads_, kv_lora_, st);
    blas.gemm_bf16_batched(q_abs_d_.as<bf16>(), (long)M * kv_lora_, lw.attn.w_uv.as<bf16>(), (long)v_head_ * kv_lora_,
                           mlp_g_d_.as<bf16>(), (long)M * v_head_, M, v_head_, kv_lora_, n_heads_);
    hy4_transpose_hm_to_mh(mlp_g_d_.as<bf16>(), attn_out_d_.as<bf16>(), n_heads_, M, v_head_, st);

    hy4_sigmoid_gate_mul(attn_out_d_.as<bf16>(), gate_d_.as<bf16>(), M, n_heads_ * v_head_, st);
    hy4_linear(lw.attn.o_proj, attn_out_d_.as<bf16>(), M, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    if (lw.attn.post_proj_norm.p) {
      hy4_rmsnorm(sub_d_.as<bf16>(), lw.attn.post_proj_norm.as<bf16>(), sub_d_.as<bf16>(), M, H_, c.rms_eps, st);
    }
    hy4_add_bf16(h_d_.as<bf16>(), sub_d_.as<bf16>(), h_d_.as<bf16>(), M * H_, st);

    hy4_rmsnorm(h_d_.as<bf16>(), lw.post_attn_norm.as<bf16>(), ln_d_.as<bf16>(), M, H_, c.rms_eps, st);
    hy4_linear(lw.mlp_gate, ln_d_.as<bf16>(), M, mlp_g_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_linear(lw.mlp_up, ln_d_.as<bf16>(), M, mlp_u_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_silu_mul(mlp_g_d_.as<bf16>(), mlp_u_d_.as<bf16>(), mlp_mid_d_.as<bf16>(), M, I_, st);
    hy4_linear(lw.mlp_down, mlp_mid_d_.as<bf16>(), M, sub_d_.as<bf16>(), blas, dequant_tmp, st);
    hy4_add_bf16(h_d_.as<bf16>(), sub_d_.as<bf16>(), h_d_.as<bf16>(), M * H_, st);
    });
  }

  gpu_region(S, 1 + 2 * n_layers_, steps, st, [&] {
  // 4. Final norm
  hy4_rmsnorm(h_d_.as<bf16>(), dw.final_norm.as<bf16>(), h_d_.as<bf16>(), M, H_, c.rms_eps, st);

  // 5. Batched 5-step zero-sync hidden_correction + lm_head + argmax + confidence (all S sequences together!)
  for (int step = 0; step < steps; ++step) {
    const bf16* h_step_base = h_d_.as<bf16>() + (size_t)(step + 1) * H_;
    const int32_t* prev_toks_d = (step == 0) ? prev_ids_d_.as<int32_t>() : (argmax_d_.as<int32_t>() + (step - 1) * S);
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), prev_toks_d, prev_emb_d_.as<bf16>(), S, H_, st);

    hy4_rmsnorm_concat2_batch(h_step_base, Q * H_, dw.hc_hidden_norm.as<bf16>(),
                              prev_emb_d_.as<bf16>(), H_, dw.hc_embed_norm.as<bf16>(),
                              hc_cat_d_.as<bf16>(), S, H_, c.rms_eps, st);
    hy4_bf16_gu_silu_gemv(hc_cat_d_.as<bf16>(), dw.hc_gate_proj.as<bf16>(), dw.hc_up_proj.as<bf16>(),
                          hc_mid_d_.as<bf16>(), hc_g_d_.as<bf16>(), hc_u_d_.as<bf16>(), S, hc_I_, 2 * H_, blas, st);
    hy4_bf16_gemv(hc_mid_d_.as<bf16>(), dw.hc_down_proj.as<bf16>(), hc_out_d_.as<bf16>(), S, H_, hc_I_, blas, st);
    hy4_add_bf16_strided(h_step_base, Q * H_, hc_out_d_.as<bf16>(), H_, hc_out_d_.as<bf16>(), H_, S, H_, st);

    hy4_bf16_gemv_f32out(hc_out_d_.as<bf16>(), model_.lm_head().as<bf16>(), logits_d_.as<float>(), S, V_, H_, blas, st);
    k::argmax_rows(logits_d_.as<float>(), S, V_, argmax_d_.as<int32_t>() + step * S, st);
    if (dw.conf_w.p) {
      hy4_dfly_confidence(hc_out_d_.as<bf16>(), dw.conf_w.as<bf16>(), dw.conf_b.as<bf16>(),
                          conf_d_.as<float>() + step * S, H_, st, S);
    }
  }

  });

  const size_t n_out = (size_t)steps * S;
  CUDA_CHECK(cudaMemcpyAsync(argmax_h_, argmax_d_.p, n_out * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
  if (dw.conf_w.p) {
    CUDA_CHECK(cudaMemcpyAsync(conf_h_, conf_d_.p, n_out * sizeof(float), cudaMemcpyDeviceToHost, st));
  }
  CUDA_CHECK(cudaStreamSynchronize(st));

  for (int s = 0; s < S; ++s) {
    const int orig = elig[s];
    out_tokens[orig].resize(steps);
    out_conf[orig].resize(steps);
    for (int step = 0; step < steps; ++step) {
      out_tokens[orig][step] = argmax_h_[step * S + s];
      out_conf[orig][step] = dw.conf_w.p ? conf_h_[step * S + s] : 5.0f;
    }
  }
}

}  // namespace hive::hy4
