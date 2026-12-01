// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/glm/glm_engine.h"
#include "hive/decode_handshake.h"
#include "hive/decode_mxtc.h"
#include "hive/glm/mxfp8.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "hive/glm/glm_kernels.h"
#include "hive/glm/glm_moe_fp8.h"
#include "hive/kernels.h"
#include "hive/model_kernels.h"

namespace hive::glm {
using namespace hive::k;

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// C[M, N] at column offset (row stride ldc) = A[M, K] · W[N, K]ᵀ
void gemm_into(Blas& b, const bf16* A, int lda, const bf16* W, bf16* C, int ldc, int M, int N, int K) {
  b.gemm_bf16_batched_ld(A, lda, 0, W, K, 0, C, ldc, 0, M, N, K, 1);
}
}  // namespace

void GlmEngine::prof_mark(double* acc) {
  if (!prof_) return;
  if (prof_ == 2) {
    if (ev_marks_.size() >= ev_pool_.size()) { cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); ev_pool_.push_back(e); }
    cudaEvent_t e = ev_pool_[ev_marks_.size()];
    CUDA_CHECK(cudaEventRecord(e, stream_));
    ev_marks_.push_back({e, acc});
    return;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  const double t = now_ms();
  if (acc) *acc += t - prof_t_;
  prof_t_ = t;
}

// HIVE_GLM_PROF=2: the time between consecutive events goes to the category named by the later mark
void GlmEngine::prof_flush() {
  if (prof_ != 2 || ev_marks_.empty()) return;
  CUDA_CHECK(cudaEventSynchronize(ev_marks_.back().first));
  for (size_t i = 1; i < ev_marks_.size(); ++i) {
    float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, ev_marks_[i - 1].first, ev_marks_[i].first));
    if (ev_marks_[i].second) *ev_marks_[i].second += ms;
  }
  ev_marks_.clear();
}

GlmEngine::GlmEngine(GlmModel& m, GlmExperts& x, int max_chunk) : m_(m), ex_(x), c_(m.cfg()), blas_(nullptr), max_chunk_(max_chunk) {
  prof_ = getenv("HIVE_GLM_PROF") ? atoi(getenv("HIVE_GLM_PROF")) : 0;
  pred_eval_ = getenv("HIVE_GLM_PREDICT_EVAL") ? atoi(getenv("HIVE_GLM_PREDICT_EVAL")) : 0;
  pf_n_ = getenv("HIVE_GLM_PREFETCH") ? std::max(0, atoi(getenv("HIVE_GLM_PREFETCH"))) : 0;
  probe_every_ = getenv("HIVE_GLM_LAUNCH_PROBE") ? std::max(0, atoi(getenv("HIVE_GLM_LAUNCH_PROBE"))) : 0;
  if (const char* cp = getenv("HIVE_CACHE_PRIOR")) cache_prior_ = std::max(0.f, (float)atof(cp));
  if (ex_.defer_enabled()) post_def_.alloc((size_t)8 * c_.hc * 4);
  if (const char* cj = getenv("HIVE_CACHE_PRIOR_TOPJ")) cache_prior_j_ = std::min(4, std::max(0, atoi(cj)));
  if (cache_prior_ > 0.f) {
    CUDA_CHECK(cudaMallocHost(&cache_mask_h_, (size_t)c_.n_moe * c_.n_routed));
    std::memset(cache_mask_h_, 0, (size_t)c_.n_moe * c_.n_routed);
    prior_range_.alloc((size_t)c_.n_moe * sizeof(float));
    CUDA_CHECK(cudaMemset(prior_range_.p, 0, (size_t)c_.n_moe * sizeof(float)));
    fprintf(stderr, "[glm] cache prior on: λ %.3f · top-%d always kept (decode routing biased toward VRAM-resident experts)\n", cache_prior_, cache_prior_j_);
  }
  if (probe_every_ > 0) {
    for (auto& e : probe_ev_) CUDA_CHECK(cudaEventCreate(&e));
  }
  pf_prof_ = getenv("HIVE_PROFILE") && atoi(getenv("HIVE_PROFILE")) > 0;  // [glm-prefill] (glm_engine.h)
  if (const char* p = getenv("HIVE_PROFILE"); p && atoi(p) > 0 && prof_ == 0) {  // sample steps (glm_engine.h)
    sample_every_ = atoi(p);
    dh_.resize(c_.n_layers);
    for (DhLayer& d : dh_)
      for (cudaEvent_t* e : {&d.start, &d.front, &d.end, &d.x.exp, &d.x.gend, &d.x.acc}) CUDA_CHECK(cudaEventCreate(e));
    for (cudaEvent_t* e : {&dh_head_, &dh_entry_, &dh_done_}) CUDA_CHECK(cudaEventCreate(e));
  }
  fused_ = !(getenv("HIVE_GLM_DECODE_FUSED") && strcmp(getenv("HIVE_GLM_DECODE_FUSED"), "0") == 0);  // default on; "0" = off
  early_route_ = fused_ && !(getenv("HIVE_GLM_EARLY_ROUTE") && strcmp(getenv("HIVE_GLM_EARLY_ROUTE"), "0") == 0);
  if (early_route_) {
    CUDA_CHECK(cudaHostAlloc(&er_flag_h_, sizeof(uint32_t), cudaHostAllocMapped));
    *er_flag_h_ = 0;
    CUDA_CHECK(cudaMalloc((void**)&er_ctr_d_, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(er_ctr_d_, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaEventCreateWithFlags(&er_front_, cudaEventDisableTiming));
    fprintf(stderr, "[glm] decode early route on (routing posted after the router · experts launched while the shared expert runs)\n");
  }
  hc_sync_.alloc(kGlmDecodeSyncInts * 4); CUDA_CHECK(cudaMemset(hc_sync_.p, 0, kGlmDecodeSyncInts * 4));
  rlog_.alloc(glm_router_logits_floats(8, c_.n_routed, c_.hidden) * 4);
  CUDA_CHECK(cudaHostAlloc(&rids_h_, 8 * c_.n_act * 4, cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&rw_h_, 8 * c_.n_act * 4, cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&pf_ids_map_, 8 * c_.n_act * 4, cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&pf_w_map_, 8 * c_.n_act * 4, cudaHostAllocMapped));
  n_gpu_ = m_.n_gpu_layers();
  // next MoE layer on the GPU (prefetch prediction, expert deferral: the last GPU MoE layer is never deferred)
  next_moe_.assign(c_.n_layers, -1);
  for (int l = 0; l < n_gpu_; ++l)
    for (int t = l + 1; t < n_gpu_; ++t) if (c_.is_moe[t]) { next_moe_[l] = t; break; }
  if (n_gpu_ < c_.n_layers) {
    cpu::GlmCpuEngine::Hybrid hy;
    hy.first = n_gpu_; hy.last = c_.n_layers - 1;
    hy.experts = [this](int layer, int M, const int32_t* ids, const float* w, const float* x, float* y) { ex_.cpu_rows(c_.moe_index[layer], M, ids, w, x, y); };
    const double t0 = now_ms();
    cpu_ = std::make_unique<cpu::GlmCpuEngine>(m_.dir(), hy);
    fprintf(stderr, "[glm] hybrid: layers 0..%d on the GPU, %d..%d on the CPU (loaded in %.1f s; routed experts of CPU layers from the expert store's RAM)\n",
            n_gpu_ - 1, n_gpu_, c_.n_layers - 1, (now_ms() - t0) / 1000);
  }
  if (pf_n_ > 0 && !fused_) {  // stacked router gates [gate(l) ; gate(next MoE layer)] per MoE layer — only the unfused path uses them
    pair_gate_.resize(c_.n_moe);
    const size_t gb = (size_t)c_.n_routed * c_.hidden * 2;
    for (int l = 0; l < c_.n_layers; ++l) {
      if (!c_.is_moe[l] || next_moe_[l] < 0) continue;
      DevBuf& g = pair_gate_[c_.moe_index[l]];
      g.alloc(2 * gb);
      CUDA_CHECK(cudaMemcpy(g.p, m_.layer(l).moe_w.gate.p(), gb, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy((uint8_t*)g.p + gb, m_.layer(next_moe_[l]).moe_w.gate.p(), gb, cudaMemcpyDeviceToDevice));
    }
    fprintf(stderr, "[glm] prediction prefetch (unfused path): stacked router gates %.0f MiB\n", 2.0 * gb * c_.n_moe / 1048576.0);
  }
  if (pf_n_ > 0) {
    pf_ids_d_.alloc((size_t)max_chunk * c_.n_act * 4); pf_w_d_.alloc((size_t)max_chunk * c_.n_act * 4);
    fprintf(stderr, "[glm] prediction prefetch: up to %d experts per MoE layer\n", pf_n_);
  }
  if (pred_eval_) {
    pred_logits_.alloc((size_t)8 * c_.n_routed * 4); pred_ids_d_.alloc((size_t)8 * c_.n_act * 4); pred_w_d_.alloc((size_t)8 * c_.n_act * 4);
    for (auto& v : pred_) v.assign(c_.n_moe, {});
    for (auto& v : pred_nonres_) v.assign(c_.n_moe, {});
    p_mix_.alloc(8 * 24 * 4); p_rsq_.alloc(8 * 4); p_pre_.alloc(8 * 4 * 4); p_post_.alloc(8 * 4 * 4); p_comb_.alloc(8 * 16 * 4);
    p_x_.alloc((size_t)8 * c_.hidden * 2); p_xn_.alloc((size_t)8 * c_.hidden * 2);
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  blas_.set_stream(stream_);
  if (const char* v = getenv("HIVE_GLM_KV_FP8")) kv_fp8_ = *v && strcmp(v, "0") != 0;
  if (kv_fp8_) HIVE_CHECK(c_.kv_lora == kDsaLat, "GLM FP8 KV requires a 512-value latent");
  kv_base_ = max_chunk;
  if (const char* v = getenv("HIVE_GLM_KV_BASE")) { const long long x = atoll(v); if (x >= 0 && *v) kv_base_ = x; }
  if (const char* v = getenv("HIVE_GLM_KV_STEP")) { const long long x = atoll(v); if (x > 0) kv_step_ = x; }
  kv_headroom_ = cache_reserve_bytes();
  kda_index_.assign(c_.n_layers, -1); dsa_index_.assign(c_.n_layers, -1);
  for (int l = 0; l < c_.n_layers; ++l) {
    if (c_.is_kda[l]) { kda_index_[l] = n_kda_++; kda_layer_.push_back(l); } else { dsa_index_[l] = n_dsa_++; dsa_layer_.push_back(l); }
  }
  CUDA_CHECK(cudaMallocHost(&kda_ptr_h_, (size_t)2 * n_kda_ * 8 * sizeof(float*) + 64));
  CUDA_CHECK(cudaMallocHost(&dsa_rows_h_, (size_t)n_dsa_ * 8 * sizeof(DsaDecodeRow)));
  CUDA_CHECK(cudaMallocHost(&emb_pin_, (size_t)8 * c_.hidden * 2));
  CUDA_CHECK(cudaMallocHost(&xin_pin_, (size_t)64 * c_.hidden * 2));
  { int32_t io[8] = {0, 1, 2, 3, 4, 5, 6, 7}; iota_.alloc(32); CUDA_CHECK(cudaMemcpy(iota_.p, io, 32, cudaMemcpyHostToDevice)); }
  const size_t R = max_chunk, H = c_.hidden, HC = (size_t)c_.hc * H;
  auto al = [](DevBuf& b, size_t bytes) { b.alloc(std::max<size_t>(bytes, 256)); };
  al(h_, R * HC * 2); al(x_, R * H * 2); al(xn_, R * H * 2); al(attn_, R * H * 2);
  // fp32 copy of h for the cuBLAS hc reference path only (HIVE_GLM_HC_CUBLAS) — 1 GiB at a 16K chunk
  if (getenv("HIVE_GLM_HC_CUBLAS") && atoi(getenv("HIVE_GLM_HC_CUBLAS")) > 0) al(mix_f32_, R * HC * 4);
  al(mixes_, R * 24 * 4); al(rsq_, R * 4); al(pre_, R * 4 * 4); al(post_, R * 4 * 4); al(comb_, R * 16 * 4);
  const size_t W = (size_t)c_.kda_heads * c_.kda_dim;  // 8192
  al(qkv_, R * 3 * W * 2); al(gpre_, R * W * 2); al(gate_, R * W * 2); al(beta_, R * c_.kda_heads * 2); al(fa_, R * 128 * 2); al(ga_, R * 128 * 2);
  al(kda_out_, R * W * 2);
  al(qa_, R * c_.q_lora * 2); al(qres_, R * c_.q_lora * 2); al(q_, R * c_.n_heads * c_.qk_head * 2); al(ckv_, R * c_.kv_lora * 2); al(cn_, R * c_.kv_lora * 2);
  al(qI_, R * c_.index_heads * c_.index_dim * 2); al(kI_raw_, R * c_.index_dim * 2); al(kI_, R * c_.index_dim * 2); al(gs_, R * c_.index_dim * 2);
  al(wI_, R * c_.index_heads * 4); al(idx_, R * (c_.index_topk + 3) * 4); al(dsa_out_, R * c_.n_heads * c_.v_head * 2);
  al(mlp_out_f32_, R * H * 4); al(mlp_out_, R * H * 2); al(sh_gu_, R * 2 * c_.moe_inter * 2); al(sh_y_, R * c_.moe_inter * 2);
  al(dense_gu_, R * 2 * c_.dense_inter * 2); al(dense_y_, R * c_.dense_inter * 2);
  al(router_logits_, R * 2 * c_.n_routed * 4); al(router_ids_, R * c_.n_act * 4); al(router_w_, R * c_.n_act * 4);
  size_t deq_elements = std::max<size_t>({(size_t)c_.dense_inter * H, (size_t)c_.n_heads * c_.qk_head * c_.q_lora,
                                        (size_t)H * c_.n_heads * c_.v_head});
  for (int l = 0; l < n_gpu_; ++l) {
    const Mat& qkv = m_.layer(l).kda_w.qkv;
    if (qkv.mxfp8) deq_elements = std::max(deq_elements, size_t(qkv.out) * qkv.in);
  }
  al(deq_, deq_elements * 2);
  ws_bytes_ = std::max({kda_workspace_bytes(max_chunk), dsa_select_ws_bytes(max_chunk, 262144), dsa_attention_ws_bytes(max_chunk),
                        dsa_select_decode_ws_bytes(8, 262144), dsa_attention_decode_ws_bytes(8)});
  al(ws_, ws_bytes_);
  const int mx_k = std::max({c_.hidden * 2, c_.dense_inter, c_.kda_heads * c_.kda_dim, c_.n_heads * c_.v_head, c_.q_lora});
  al(mx_decode_ws_, k::mxtc_w8a16_workspace_bytes(16, mx_k));
  al(logits_dev_, (size_t)64 * c_.vocab * 4); al(final_x_, 64 * H * 2); al(final_xn_, 64 * H * 2);
  // layer-major prefill buffers for up to tiles × max_chunk rows (HIVE_GLM_PREFILL_TILES, default 4; 1 = off)
  tiles_ = std::max(1, getenv("HIVE_GLM_PREFILL_TILES") ? atoi(getenv("HIVE_GLM_PREFILL_TILES")) : 4);
  if (cpu_ && m_.streaming()) {
    if (const char* v = getenv("HIVE_GLM_STREAM_ROWS")) stream_rows_ = std::max(1, atoi(v));
    s_conv_.alloc((size_t)3 * 3 * c_.kda_heads * c_.kda_dim * 4); s_state_.alloc((size_t)c_.kda_heads * c_.kda_dim * c_.kda_dim * 4);
    fprintf(stderr, "[glm] hybrid: prompts of %d rows or more run the CPU-placed layers on the GPU, their weights streamed from pinned RAM\n", stream_rows_);
  }
  if (cpu_) tiles_ = 1;  // hybrid: chunked prefill only (the layer-major path does not hand rows to the CPU layers)
  elastic_ = !(getenv("HIVE_GLM_PREFILL_ELASTIC") && strcmp(getenv("HIVE_GLM_PREFILL_ELASTIC"), "0") == 0);
  if (tiles_ > 1 && elastic_) {
    fprintf(stderr, "[glm] layer-major prefill: up to %zu rows per call (%d blocks of %d) · buffers borrowed from the expert cache tail while it runs\n",
            (size_t)tiles_ * R, tiles_, max_chunk);
  } else if (tiles_ > 1) {
    const size_t RA = (size_t)tiles_ * R;
    al(hall_, RA * HC * 2); al(xnall_, RA * H * 2); al(outall_, RA * H * 4);
    al(postall_, RA * c_.hc * 4); al(comball_, RA * c_.hc * c_.hc * 4);
    al(rlog_all_, RA * c_.n_routed * 4); al(rids_all_, RA * c_.n_act * 4); al(rw_all_, RA * c_.n_act * 4);
    fprintf(stderr, "[glm] layer-major prefill: up to %zu rows per call (%d blocks of %d) · %.2f GiB\n", RA, tiles_, max_chunk,
            (double)(hall_.n + xnall_.n + outall_.n + postall_.n + comball_.n + rlog_all_.n + rids_all_.n + rw_all_.n) / 1073741824.0);
  }
  if (const char* dir = dflash2_dir()) {
    HIVE_CHECK(!m_.mtp(), "DFlash2 must replace the NextN weights at model load");
    HIVE_CHECK(c_.hidden == 4096 && c_.vocab == 154880 && c_.n_layers == 45, "DFlash2 requires the GLM-5.3-Flash target");
    dflash2_ = std::make_unique<DFlash2>(dir, stream_, max_chunk);
  }
  // MTP (HIVE_GLM_MTP_K drafts per step, default 3; 0 = off) — needs the NextN layer (GlmModel load_mtp + FP8 experts)
  mtp_k_ = m_.mtp() ? (getenv("HIVE_GLM_MTP_K") ? std::max(0, std::min(7, atoi(getenv("HIVE_GLM_MTP_K")))) : 3) : 0;
  if (dflash2_) { mtp_k_ = dflash2_max_drafts(); alloc_snapshots(1); }
  if (m_.mtp()) {
    al(fx_, R * H * 2); al(fh_, R * H * 2);
    CUDA_CHECK(cudaMallocHost(&mtp_emb_pin_, R * H * 2));
    al(mtp_en_, R * H * 2); al(mtp_hn_, R * H * 2); al(mtp_cat_, R * 2 * H * 2); al(mtp_x0_, R * H * 2); al(mtp_xn_, R * H * 2);
    al(mtp_h1_, 8 * H * 2); al(mtp_tmp_, 8 * H * 2); al(mtp_hout_, 2 * H * 2);
    const int kmax = std::max(1, mtp_k_);
    alloc_snapshots(1);
    al(mtp_ids_d_, 16 * 4); al(mtp_conf_d_, 32 * 4);
    if (!one_f_.p) { one_f_.alloc(16); const float one = 1.f; CUDA_CHECK(cudaMemcpy(one_f_.p, &one, 4, cudaMemcpyHostToDevice)); }
    if (m_.mtp()->nvfp4) {
      mtp_nv_arena_ = m_.mtp()->expert_arena.as<uint8_t>();
      al(mtp_nv_pairs_, size_t(c_.n_act) * sizeof(MoePair));
    } else mtp_moe_tab_ = glm_moe_fp8_table_create(m_.mtp()->experts.data()->data(), (int)m_.mtp()->experts.size(), c_.hidden, c_.moe_inter);
    if (const char* v = getenv("HIVE_GLM_MTP_LEND"); v && *v && strcmp(v, "0") != 0 && mtp_k_ > 0) {
      const char* mb = getenv("HIVE_MTP_BATCH");
      const MtpW& w = *m_.mtp();
      if (mb && *mb && strcmp(mb, "0") != 0) fprintf(stderr, "[glm] MTP lend off: needs HIVE_MTP_BATCH=0 (batched drafts use the experts with several streams)\n");
      else if (!grow_backend()) fprintf(stderr, "[glm] MTP lend off: needs CUDA VMM (the expert cache grows in place)\n");
      else {
        lend_.on = true;
        lend_.dev = w.expert_arena.p; lend_.bytes = w.expert_arena.n;
        if (const char* a = getenv("HIVE_GLM_MTP_LEND_AFTER"); a && atoi(a) > 0) lend_.lend_after = atoi(a);
        if (const char* a = getenv("HIVE_GLM_MTP_RECLAIM_AFTER"); a && atoi(a) > 0) lend_.reclaim_after = atoi(a);
        if (const char* a = getenv("HIVE_GLM_MTP_LEND_GAP_MS"); a && atof(a) >= 0) lend_.gap_ms = atof(a);
        CUDA_CHECK(cudaHostAlloc((void**)&lend_.host, lend_.bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaMemcpy(lend_.host, lend_.dev, lend_.bytes, cudaMemcpyDeviceToHost));
        const uint8_t* b = static_cast<const uint8_t*>(lend_.dev);
        for (const auto& t : w.experts) {
          std::array<Fp8BMat, 3> r = t;
          for (auto& m : r) { m.w = (const uint8_t*)(uintptr_t)(m.w - b); m.s = (const float*)(uintptr_t)((const uint8_t*)m.s - b); }
          lend_.rel.push_back(r);
        }
        // Move the experts into an arena of our own now, at load: freeing the model's original arena (one region allocated during the
        //   checkpoint load) took 2,128 ms at the first lend (measured, GLM 48 GB); our own arena frees in ~6 ms. Freed first, then
        //   reloaded from the pinned copy, so the two never coexist in VRAM.
        m_.mtp_mut()->expert_arena.free();
        void* p = mtp_arena_alloc();
        HIVE_CHECK(p != nullptr, "GLM MTP lend: re-allocating the NextN expert arena failed");
        mtp_arena_load(p);
        lend_.dev = p; lend_.own = true;
        const size_t rec = ex_.record_bytes();
        ex_.set_va_extra((int)((lend_.bytes + rec - 1) / rec) + 8);
        fprintf(stderr, "[glm] MTP lend on: the NextN experts' %.2f GiB go to the expert cache after %d multi-stream steps, back after %d single-stream "
                        "drafts (≥ %.0f ms between switches; pinned copy kept)\n", lend_.bytes / 1073741824.0, lend_.lend_after, lend_.reclaim_after, lend_.gap_ms);
      }
    }
    al(mtp_moe_ws_, m_.mtp()->nvfp4 ? moe_decode_ws_bytes(c_.n_act, c_.hidden, c_.moe_inter) : glm_moe_fp8_ws_bytes(1, c_.n_act, c_.moe_inter));
    // the embedding table read by the draft chain on the device (embed_gather_dev): pin + map it (it stays in host RAM)
    CUDA_CHECK(cudaHostRegister(const_cast<bf16*>(m_.embed_host()), (size_t)c_.vocab * c_.hidden * 2, cudaHostRegisterMapped));
    // HIVE_GLM_DRAFT_VOCAB=FILE (little-endian int32 token ids, tools/build_draft_vocab.py; unset/""/"0" = whole vocabulary): the draft
    //   head scores only these rows of lm_head, read in place (gemv_rows_bf16 — no copy, no VRAM taken from the expert cache). Drafts
    //   are proposals only: the verify step scores them against the full lm_head, so the output is unchanged; a token outside the list
    //   can only be missed as a draft. Motivation (2026-10-06 GLM service log, [step-host spec]): the draft took 4.29 ms of a 41.8 ms
    //   step, and three drafts read the whole bf16 lm_head (154,880 × 4,096 × 2 B = 1.27 GB) three times.
    if (const char* dv = getenv("HIVE_GLM_DRAFT_VOCAB"); dv && *dv && strcmp(dv, "0") != 0) {
      std::vector<int32_t> rows;
      if (FILE* f = fopen(dv, "rb")) {
        int32_t v;
        while (fread(&v, 4, 1, f) == 1)
          if (v >= 0 && v < c_.vocab) rows.push_back(v);
        fclose(f);
      }
      std::sort(rows.begin(), rows.end());
      rows.erase(std::unique(rows.begin(), rows.end()), rows.end());  // ascending rows: the head reads lm_head front to back
      if (!rows.empty() && (int)rows.size() < c_.vocab) {
        al(draft_rows_, rows.size() * 4);
        CUDA_CHECK(cudaMemcpy(draft_rows_.p, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice));
        al(draft_idx_, 16 * 4);
        draft_n_ = (int)rows.size();
        fprintf(stderr, "[glm] MTP draft head: %d of %d tokens (%s)\n", draft_n_, c_.vocab, dv);
      } else {
        fprintf(stderr, "[glm] ⚠️HIVE_GLM_DRAFT_VOCAB=%s: no usable token ids — the draft head scores the whole vocabulary\n", dv);
      }
    }
  }
  const int kv_layers = (int)std::count_if(dsa_layer_.begin(), dsa_layer_.end(), [this](int l) { return l < n_gpu_; }) + (m_.mtp() ? 1 : 0);
  const size_t row_c = dsa_latent_row_bytes(kv_fp8_);
  const size_t row_all = row_c + (size_t)c_.index_dim * 2 * 2 + (size_t)c_.index_dim * 2 / c_.index_kpool;
  const size_t saved_256k = (dsa_latent_row_bytes(false) - row_c) * kv_layers * 262144ull;
  const size_t record = ex_.record_bytes();
  fprintf(stderr, "[glm] kv_fp8=%d: latent %zu B/pos, total %zu B/pos/layer, %d GPU DSA caches (MTP %d); "
                  "saved at 256K %.3f GiB (~%zu expert slots), at 1M %.3f GiB (~%zu slots), before VMM rounding\n",
          (int)kv_fp8_, row_c, row_all, kv_layers, m_.mtp() ? 1 : 0, saved_256k / 1073741824.0, record ? saved_256k / record : 0,
          4.0 * saved_256k / 1073741824.0, record ? 4 * saved_256k / record : 0);
  fprintf(stderr, "[glm] engine: chunk %d · work buffers ready (attention workspace %.0f MiB)\n", max_chunk, ws_bytes_ / 1048576.0);
}

std::unique_ptr<GlmSeq> GlmEngine::new_seq(int64_t cap) {
  auto s = std::make_unique<GlmSeq>();
  init_seq(*s, cap);
  return s;
}

void GlmEngine::init_seq(GlmSeq& seq, int64_t cap) {
  GlmSeq* s = &seq;
  s->kv_fp8 = kv_fp8_;
  s->cap = cap; s->device_bytes = 0; s->kv_tokens = 0;
  const size_t W = (size_t)c_.kda_heads * c_.kda_dim;
  s->conv.resize(n_kda_); s->state.resize(n_kda_);
  for (int l = 0; l < n_gpu_; ++l) {  // GPU layers only (CPU-placed layers keep theirs in s->cpu)
    const int i = kda_index_[l];
    if (i < 0) continue;
    s->conv[i].alloc(3 * 3 * W * 4); s->state[i].alloc((size_t)c_.kda_heads * c_.kda_dim * c_.kda_dim * 4);
    s->device_bytes += s->conv[i].n + s->state[i].n;
  }
  if (cpu_) { s->cpu = std::make_unique<cpu::CpuSeq>(); cpu_->init_seq(*s->cpu, cap); }
  // DSA / MTP caches: addresses for cap positions, memory for the first kv_base_ positions (kv_reserve grows it)
  s->c.resize(n_dsa_); s->kI.resize(n_dsa_); s->gs.resize(n_dsa_); s->pooled.resize(n_dsa_); s->dsa.resize(n_dsa_);
  for (int i = 0; i < n_dsa_; ++i) {
    if (dsa_layer_of(i) >= n_gpu_) { s->dsa[i] = DsaSeqCache{nullptr, nullptr, nullptr, nullptr, (int)cap}; continue; }
    s->c[i].reserve((size_t)cap * dsa_latent_row_bytes(s->kv_fp8)); s->kI[i].reserve((size_t)cap * c_.index_dim * 2); s->gs[i].reserve((size_t)cap * c_.index_dim * 2);
    s->pooled[i].reserve((size_t)(cap / c_.index_kpool + 1) * c_.index_dim * 2);
    s->dsa[i] = DsaSeqCache{s->kv_fp8 ? nullptr : s->c[i].as<bf16>(), s->kI[i].as<bf16>(), s->gs[i].as<bf16>(), s->pooled[i].as<bf16>(),
                            (int)cap, s->kv_fp8 ? s->c[i].as<uint8_t>() : nullptr};
  }
  if (m_.mtp()) {
    s->mtp_c.reserve((size_t)cap * dsa_latent_row_bytes(s->kv_fp8)); s->mtp_kI.reserve((size_t)cap * c_.index_dim * 2); s->mtp_gs.reserve((size_t)cap * c_.index_dim * 2);
    s->mtp_pooled.reserve((size_t)(cap / c_.index_kpool + 1) * c_.index_dim * 2);
    s->mtp_cache = DsaSeqCache{s->kv_fp8 ? nullptr : s->mtp_c.as<bf16>(), s->mtp_kI.as<bf16>(), s->mtp_gs.as<bf16>(), s->mtp_pooled.as<bf16>(),
                                (int)cap, s->kv_fp8 ? s->mtp_c.as<uint8_t>() : nullptr};
    s->h_last.alloc((size_t)c_.hidden * 2);
    s->device_bytes += s->h_last.n;
  }
  if (dflash2_) {
    s->dflash2 = std::make_unique<DFlash2State>();
    s->dflash2->reserve(cap, dflash2_->config());
  }
  kv_reserve(*s, std::min<int64_t>(kv_base_, cap), false);
  reset_seq(*s);
}

size_t GlmEngine::kv_bytes(const GlmSeq& s, int64_t t) const {
  auto cost = [&](const GrowBuf& b, size_t bytes) { return b.grow_cost(bytes); };
  size_t n = 0;
  const size_t T = (size_t)t;
  for (size_t i = 0; i < s.c.size(); ++i)
    if (s.c[i].n) n += cost(s.c[i], T * dsa_latent_row_bytes(s.kv_fp8)) + cost(s.kI[i], T * c_.index_dim * 2) + cost(s.gs[i], T * c_.index_dim * 2) +
         cost(s.pooled[i], (T / c_.index_kpool + 1) * c_.index_dim * 2);
  if (s.h_last.p)
    n += cost(s.mtp_c, T * dsa_latent_row_bytes(s.kv_fp8)) + cost(s.mtp_kI, T * c_.index_dim * 2) + cost(s.mtp_gs, T * c_.index_dim * 2) +
         cost(s.mtp_pooled, (T / c_.index_kpool + 1) * c_.index_dim * 2);
  if (s.dflash2) n += s.dflash2->grow_cost(t);
  return n;
}

void GlmEngine::kv_reserve(GlmSeq& s, int64_t tokens, bool reclaim) {
  if (tokens <= s.kv_tokens) return;
  HIVE_CHECK(tokens <= s.cap, "GLM: sequence capacity exceeded");
  const int64_t t = std::min<int64_t>(s.cap, (tokens + kv_step_ - 1) / kv_step_ * kv_step_);
  const size_t need = kv_bytes(s, t);
  if (need > 0) {
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    // Idle sessions first, then the expert cache. Before, only the cache tail was taken and an idle session kept its lent KV until its
    //   sequence was reused: 48 GB, ctx 1M, distinct sessions 256K → 512K → 128K → 128K → 128K (2026-10-13) drained the cache 1428 → 0
    //   slots; the 128K prompts took 43 s and 117 s instead of 32 s and the third failed with no VRAM for its KV.
    //   No floor below which reclaim starts: the cache size sets short-chat speed all the way down (c1 at 96 / 72 / 48 / 32 GB, 2026-10-13:
    //   4323 slots 71.8 tok/s · 3248 64.5 · 1428 53.3 · 323 34.9), and KV takes ~20 KB per position (a 256K prompt took 375 slots), so an
    //   idle 512K conversation would hold ~750 slots for as long as it stays idle — a step down of most of one VRAM size. Evicting it costs
    //   a host image now and a restore when it returns (96 GB: a 128K conversation evicted by a 256K prompt answered its
    //   next turn after 1.97 s from the image, 131,071 of 131,110 tokens reused; the 256K prompt took 66.5 s, 69.7 s before the change).
    //   kv_reclaim_ (hived) evicts the least recently used idle session that holds KV above the base to a host image and trims it — never
    //   one that is active, prefilling or being admitted; no_regrow_ keeps the freed memory for this sequence.
    if (fr < need + kv_headroom_ && kv_reclaim_ && reclaim) {
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      no_regrow_ = true;
      int n = 0;
      while (fr < need + kv_headroom_ && kv_reclaim_()) { ++n; CUDA_CHECK(cudaMemGetInfo(&fr, &tot)); }
      no_regrow_ = false;
      // what an evicted sequence freed beyond this step stays free for the next steps (a prompt grows per prefill call): handing it back to
      //   the cache here would make each later step evict one more idle conversation
      if (n) fprintf(stderr, "[glm] KV growth to %lld positions: %d idle session(s) reclaimed (free %.0f MiB, need %.0f + headroom %.0f MiB)\n",
                     (long long)t, n, fr / 1048576.0, need / 1048576.0, kv_headroom_ / 1048576.0);
    }
    if (fr < need + kv_headroom_) {  // keep the configured headroom: take the difference from the expert cache tail
      CUDA_CHECK(cudaStreamSynchronize(stream_));  // kernels of the last step may still read tail slots
      ex_.shrink_cache(need + kv_headroom_ - fr);
    }
  }
  const size_t T = (size_t)t;
  bool ok = true;
  auto grow = [&](GrowBuf& b, size_t bytes) { ok = ok && b.ensure(bytes); };
  for (size_t i = 0; i < s.c.size(); ++i) {
    if (!s.c[i].n) continue;  // CPU-placed DSA layer
    grow(s.c[i], T * dsa_latent_row_bytes(s.kv_fp8)); grow(s.kI[i], T * c_.index_dim * 2); grow(s.gs[i], T * c_.index_dim * 2);
    grow(s.pooled[i], (T / c_.index_kpool + 1) * c_.index_dim * 2);
  }
  if (s.h_last.p) {
    grow(s.mtp_c, T * dsa_latent_row_bytes(s.kv_fp8)); grow(s.mtp_kI, T * c_.index_dim * 2); grow(s.mtp_gs, T * c_.index_dim * 2);
    grow(s.mtp_pooled, (T / c_.index_kpool + 1) * c_.index_dim * 2);
  }
  if (s.dflash2) ok = s.dflash2->ensure(t) && ok;
  if (!ok) {
    kv_trim(s, s.kv_tokens);  // give back what this call mapped before failing (kv_tokens is still the old size)
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    throw std::runtime_error("GLM: no VRAM for the KV cache of " + std::to_string((long long)tokens) + " positions (free " + std::to_string((long long)(fr >> 20)) +
                             " MiB, expert cache " + std::to_string(ex_.n_slots()) + " slots, idle sessions " +
                             (kv_reclaim_ ? (reclaim ? "reclaimed" : "not reclaimable here") : "not reclaimable") + ")");
  }
  s.kv_tokens = t;
}

void GlmEngine::apply_embed_override(bf16* x_dev, int64_t base, int rows) {
  const size_t H = c_.hidden;
  for (const EmbedOverride& o : emb_over_) {
    const int64_t a = std::max<int64_t>(o.row, base), b = std::min<int64_t>(o.row + o.n, base + rows);
    if (a >= b) continue;
    CUDA_CHECK(cudaMemcpyAsync(x_dev + (size_t)(a - base) * H, o.dev + (size_t)(a - o.row) * H, (size_t)(b - a) * H * 2,
                               cudaMemcpyDeviceToDevice, stream_));
  }
}

void GlmEngine::make_room(size_t bytes) {
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  if (fr >= bytes + kv_headroom_) return;
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  ex_.shrink_cache(bytes + kv_headroom_ - fr);
}

void GlmEngine::kv_trim(GlmSeq& s, int64_t tokens) {
  const size_t T = (size_t)std::max<int64_t>(tokens, 0);
  size_t freed = 0;
  for (size_t i = 0; i < s.c.size(); ++i)
    freed += s.c[i].trim(T * dsa_latent_row_bytes(s.kv_fp8)) + s.kI[i].trim(T * c_.index_dim * 2) + s.gs[i].trim(T * c_.index_dim * 2) +
             s.pooled[i].trim((T / c_.index_kpool + 1) * c_.index_dim * 2);
  if (s.h_last.p)
    freed += s.mtp_c.trim(T * dsa_latent_row_bytes(s.kv_fp8)) + s.mtp_kI.trim(T * c_.index_dim * 2) + s.mtp_gs.trim(T * c_.index_dim * 2) +
             s.mtp_pooled.trim((T / c_.index_kpool + 1) * c_.index_dim * 2);
  if (s.dflash2) freed += s.dflash2->trim(tokens);
  s.kv_tokens = tokens;
  if (freed && !no_regrow_) ex_.regrow_cache(kv_headroom_);
}

void GlmEngine::reset_seq(GlmSeq& s) {
  for (auto& b : s.conv) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n, stream_));
  for (auto& b : s.state) if (b.p) CUDA_CHECK(cudaMemsetAsync(b.p, 0, b.n, stream_));
  if (s.cpu) cpu_->reset_seq(*s.cpu);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  kv_trim(s, std::min<int64_t>(kv_base_, s.cap));  // a long conversation's KV goes back to the expert cache
  s.pos = 0; s.tokens.clear(); s.broken = false;
  s.h_last_valid = false; s.mtp_written = 0;
  if (s.dflash2) s.dflash2->length = 0;
}

void GlmEngine::hc_pre_norm(const HcW& w, const DevBuf& norm_w, int rows) {
  const int H = c_.hidden, HC = c_.hc * H;
  static const bool cublas_path = getenv("HIVE_GLM_HC_CUBLAS") && atoi(getenv("HIVE_GLM_HC_CUBLAS")) > 0;  // reference path for A/B
  if (cublas_path) {
    hc_flatten_f32(hb(), rows, HC, mix_f32_.as<float>(), stream_);
    blas_.gemm_f32(mix_f32_.as<float>(), w.fn.as<float>(), mixes_.as<float>(), rows, 24, HC);
    hc_row_rsqrt(hb(), rows, HC, c_.rms_eps, rsq_.as<float>(), stream_);
  } else if (rows <= 8) {
    k::hc_mix(hb(), w.fn.as<float>(), rows, HC, 24, c_.rms_eps, mixes_.as<float>(), rsq_.as<float>(), stream_);
  } else {
    k::hc_mix_rows(hb(), w.fn.as<float>(), rows, HC, 24, c_.rms_eps, mixes_.as<float>(), rsq_.as<float>(), stream_);
  }
  hc_split_sinkhorn(mixes_.as<float>(), rsq_.as<float>(), w.scale.as<float>(), w.base.as<float>(), rows, c_.hc, c_.sinkhorn_iters, c_.hc_eps,
                    pre_.as<float>(), post_.as<float>(), comb_.as<float>(), stream_);
  if (!cublas_path && rows <= 8) {
    k::hc_pre_norm(hb(), pre_.as<float>(), rows, c_.hc, H, norm_w.as<bf16>(), c_.rms_eps, x_.as<bf16>(), xn_.as<bf16>(), stream_);
  } else {
    hc_pre(hb(), pre_.as<float>(), rows, c_.hc, H, x_.as<bf16>(), stream_);
    rmsnorm(x_.as<bf16>(), norm_w.as<bf16>(), c_.rms_eps, rows, H, xn_.as<bf16>(), stream_);
  }
}

void GlmEngine::lin(const Mat& W, const bf16* A, int lda, int rows, bf16* C, int ldc) {
  if (W.mxfp8) { lin_mx(W, A, lda, rows, C, nullptr, ldc); return; }
  if (!W.fp8) { gemm_into(blas_, A, lda, W.p(), C, ldc, rows, W.out, W.in); return; }
  if (rows <= 8) { fp8b_gemv(W.f8(), A, lda, rows, C, ldc, stream_); return; }
  HIVE_CHECK(size_t(W.out) * W.in * 2 <= deq_.n, "GLM: FP8 prefill scratch too small");
  fp8b_dequant(W.f8(), deq_.as<bf16>(), stream_);
  gemm_into(blas_, A, lda, deq_.as<bf16>(), C, ldc, rows, W.out, W.in);
}

void GlmEngine::lin_mx(const Mat& W, const bf16* A, int lda, int rows, bf16* C, float* Cf, int ldc,
                       const int32_t* weight_rows, int selected) {
  static const bool native = !(getenv("HIVE_GLM_DECODE_MXTC") && strcmp(getenv("HIVE_GLM_DECODE_MXTC"), "0") == 0);
  static const int min_m = getenv("HIVE_GLM_MXTC_MIN_M") ? std::clamp(atoi(getenv("HIVE_GLM_MXTC_MIN_M")), 1, 17) : 9;
  const int N = selected > 0 ? selected : W.out, K = W.in;
  const uint8_t *q = W.f8w.as<uint8_t>(), *sc = W.f8s.as<uint8_t>();
  if (rows <= 16) {
    if (native && rows >= min_m && k::mxtc_gemv_bf16in(A, lda, q, sc, rows, N, K, C, Cf, ldc, mx_decode_ws_.p, mx_decode_ws_.n, stream_, weight_rows)) return;
    mxfp8_gemv(q, sc, N, K, A, lda, rows, C, Cf, ldc, stream_, weight_rows);
    return;
  }
  HIVE_CHECK(!weight_rows, "GLM: selected MXFP8 rows are a decode-only operation");
  // Reuse the prefill scratch one output-row tile at a time, including the much larger lm_head.
  const int tile = int(std::min<size_t>(N, deq_.n / (size_t(K) * 2)));
  HIVE_CHECK(tile > 0, "GLM: MXFP8 prefill scratch too small");
  for (int n = 0; n < N; n += tile) {
    const int count = std::min(tile, N - n);
    cudaEvent_t start = nullptr, expanded = nullptr;
    if (pf_) { start = pf_event(); CUDA_CHECK(cudaEventRecord(start, stream_)); }
    mxfp8_dequant(q + size_t(n) * K, sc + size_t(n) * (K / 32), count, K, deq_.as<bf16>(), stream_);
    if (pf_) {
      expanded = pf_event(); CUDA_CHECK(cudaEventRecord(expanded, stream_));
      pf_->mx_deq.push_back({start, expanded});
      pf_->mx_bytes += size_t(count) * K * 33 / 32;
    }
    if (Cf) blas_.gemm_bf16_f32out_ld(A, lda, deq_.as<bf16>(), K, Cf + n, ldc, rows, count, K);
    else gemm_into(blas_, A, lda, deq_.as<bf16>(), C + n, ldc, rows, count, K);
    if (pf_) {
      cudaEvent_t end = pf_event(); CUDA_CHECK(cudaEventRecord(end, stream_));
      pf_->mx_gemm.push_back({expanded, end});
    }
  }
}

void GlmEngine::lin_f32(const Mat& W, const bf16* A, int lda, int rows, float* C, int ldc) {
  if (W.mxfp8) { lin_mx(W, A, lda, rows, nullptr, C, ldc); return; }
  const bf16* weights = W.p();
  if (W.fp8) {
    HIVE_CHECK(size_t(W.out) * W.in * 2 <= deq_.n, "GLM: FP8 projection scratch too small");
    fp8b_dequant(W.f8(), deq_.as<bf16>(), stream_); weights = deq_.as<bf16>();
  }
  blas_.gemm_bf16_f32out_ld(A, lda, weights, W.in, C, ldc, rows, W.out, W.in);
}

DsaLayerW GlmEngine::dsa_weights(const DsaW& w) {
  const Mat& m = w.kv_b;
  const bf16* weights = m.p();
  if (m.mxfp8 || m.fp8) {
    HIVE_CHECK(size_t(m.out) * m.in * 2 <= deq_.n, "GLM: kv_b scratch too small");
    if (m.mxfp8) mxfp8_dequant(m.f8w.as<uint8_t>(), m.f8s.as<uint8_t>(), m.out, m.in, deq_.as<bf16>(), stream_);
    else fp8b_dequant(m.f8(), deq_.as<bf16>(), stream_);
    weights = deq_.as<bf16>();
  }
  return DsaLayerW{weights, w.idx_ape.as<bf16>()};
}

// KDA verify snapshots for `parts` parts × kmax rows (conv window + recurrent state after each row but the last) and the pointer table
//   kda_decode_rows reads through UVA ([part][kda layer][conv 8 | state 8]). The buffers never move (with HIVE_SLEEP_VMM they come back
//   at the same VA after sleep level 3). Growing keeps the existing part-0 buffers.
void GlmEngine::alloc_snapshots(int parts) {
  const int kmax = std::max(1, mtp_k_);
  HIVE_CHECK(kmax <= 8 && parts >= 1 && parts <= 8, "GLM verify snapshots: at most 8 rows and 8 parts");
  const size_t old = snap_state_.size(), want = (size_t)parts * kmax * n_kda_;
  if (want > old) {
    snap_state_.resize(want); snap_conv_.resize(want);
    for (size_t i = old; i < want; ++i) {
      if (kda_layer_of((int)(i % n_kda_)) >= n_gpu_) continue;  // CPU-placed KDA layer: its snapshots are the CPU engine's
      snap_state_[i].alloc((size_t)c_.kda_heads * c_.kda_dim * c_.kda_dim * 4);
      snap_conv_[i].alloc((size_t)3 * 3 * c_.kda_heads * c_.kda_dim * 4);
    }
  }
  if (snap_ptr_h_) CUDA_CHECK(cudaFreeHost(snap_ptr_h_));
  CUDA_CHECK(cudaMallocHost(&snap_ptr_h_, (size_t)parts * n_kda_ * 16 * sizeof(float*)));
  for (int p = 0; p < parts; ++p)
    for (int ki = 0; ki < n_kda_; ++ki)
      for (int r = 0; r < kmax; ++r) {
        snap_ptr_h_[((size_t)p * n_kda_ + ki) * 16 + r] = snap_conv_[((size_t)p * kmax + r) * n_kda_ + ki].as<float>();
        snap_ptr_h_[((size_t)p * n_kda_ + ki) * 16 + 8 + r] = snap_state_[((size_t)p * kmax + r) * n_kda_ + ki].as<float>();
      }
  snap_parts_ = parts;
  fprintf(stderr, "[glm] MTP: up to %d drafts per step · verify snapshots for %d part(s) %.0f MiB\n", mtp_k_, parts,
          (double)want * (snap_state_[0].n + snap_conv_[0].n) / 1048576.0);
}

void GlmEngine::enable_batch_verify(int parts) { if (mtp_on() && parts > snap_parts_) alloc_snapshots(parts); }

void GlmEngine::hc_post_apply(int rows) {
  hc_post(attn_.as<bf16>(), post_.as<float>(), comb_.as<float>(), rows, c_.hc, c_.hidden, hb(), stream_);
}

void GlmEngine::kda_layer(int l, GlmSeq* const* seqs, int M, int T, bool prefill) {
  const KdaW& w = m_.layer(l).kda_w;
  const int H = c_.hidden, W = c_.kda_heads * c_.kda_dim, rows = prefill ? T : M;
  bf16* xn = xn_.as<bf16>();
  bf16* qkv = qkv_.as<bf16>();
  const auto bf = [](const Mat& m) { return !m.fp8 && !m.mxfp8; };
  const bool gates_fast = dec_fast(prefill, rows) && w.f_a.out % 32 == 0 && w.g_a.out % 32 == 0 &&
      bf(w.f_a) && bf(w.f_b) && bf(w.g_a) && bf(w.g_b) && bf(w.b);
  const bool fast = gates_fast && !w.qkv.mxfp8 && bf(w.q) && bf(w.k) && bf(w.v) && bf(w.o);
  auto contiguous = [&](const Mat& m, const bf16* x, bf16* y) {
    if (bf(m)) blas_.gemm_bf16(x, m.p(), y, rows, m.out, m.in);
    else lin(m, x, m.in, rows, y, m.out);
  };
  if (fast) {  // q|k|v|f_a|g_a|b in one launch, then f_b|g_b
    GemvSeg a[6] = {{w.q.p(), xn, qkv, W, H, H, 3 * W}, {w.k.p(), xn, qkv + W, W, H, H, 3 * W}, {w.v.p(), xn, qkv + 2 * W, W, H, H, 3 * W},
                    {w.f_a.p(), xn, fa_.as<bf16>(), w.f_a.out, H, H, w.f_a.out}, {w.g_a.p(), xn, ga_.as<bf16>(), w.g_a.out, H, H, w.g_a.out},
                    {w.b.p(), xn, beta_.as<bf16>(), c_.kda_heads, H, H, c_.kda_heads}};
    glm_gemv_bf16_multi(a, 6, rows, stream_);
    GemvSeg b[2] = {{w.f_b.p(), fa_.as<bf16>(), gpre_.as<bf16>(), W, w.f_b.in, w.f_b.in, W}, {w.g_b.p(), ga_.as<bf16>(), gate_.as<bf16>(), W, w.g_b.in, w.g_b.in, W}};
    glm_gemv_bf16_multi(b, 2, rows, stream_);
  } else {
    if (w.qkv.mxfp8) lin(w.qkv, xn, H, rows, qkv, 3 * W);
    else {
      lin(w.q, xn, H, rows, qkv, 3 * W);
      lin(w.k, xn, H, rows, qkv + W, 3 * W);
      lin(w.v, xn, H, rows, qkv + 2 * W, 3 * W);
    }
    if (gates_fast) {
      GemvSeg a[3] = {{w.f_a.p(), xn, fa_.as<bf16>(), w.f_a.out, H, H, w.f_a.out},
                      {w.g_a.p(), xn, ga_.as<bf16>(), w.g_a.out, H, H, w.g_a.out},
                      {w.b.p(), xn, beta_.as<bf16>(), c_.kda_heads, H, H, c_.kda_heads}};
      glm_gemv_bf16_multi(a, 3, rows, stream_);
      GemvSeg b[2] = {{w.f_b.p(), fa_.as<bf16>(), gpre_.as<bf16>(), W, w.f_b.in, w.f_b.in, W},
                      {w.g_b.p(), ga_.as<bf16>(), gate_.as<bf16>(), W, w.g_b.in, w.g_b.in, W}};
      glm_gemv_bf16_multi(b, 2, rows, stream_);
    } else {
      contiguous(w.f_a, xn, fa_.as<bf16>()); contiguous(w.f_b, fa_.as<bf16>(), gpre_.as<bf16>());
      contiguous(w.g_a, xn, ga_.as<bf16>()); contiguous(w.g_b, ga_.as<bf16>(), gate_.as<bf16>());
      contiguous(w.b, xn, beta_.as<bf16>());
    }
  }
  prof_mark(&st_.ms_kda_proj);
  KdaParams p{w.conv_w.as<float>(), w.A_log.as<float>(), w.dt_bias.as<float>(), w.o_norm.as<bf16>()};
  const int ki = kda_index_[l];
  if (prefill) {
    kda_forward_seq(p, qkv, gpre_.as<bf16>(), beta_.as<bf16>(), gate_.as<bf16>(), T, seqs[0]->conv[ki].as<float>(), seqs[0]->state[ki].as<float>(),
                    kda_out_.as<bf16>(), ws_.p, ws_bytes_, stream_);
  } else if (verify_) {
    // verify: per part, rows are consecutive tokens of one sequence — the recurrence runs row by row; the state after each row (but the
    //   last) is kept so rollback can return to any accepted prefix
    float** dptr = kda_ptr_h_ + (size_t)ki * 16;  // row r holds its part's sequence
    const int kmax = std::max(1, mtp_k_);
    // HIVE_GLM_KDA_ROWS (default on; "0" = one launch per row + dcopy snapshots): a part's rows in one launch (kda_decode_rows, bit-identical)
    static const bool rows1 = !(getenv("HIVE_GLM_KDA_ROWS") && strcmp(getenv("HIVE_GLM_KDA_ROWS"), "0") == 0);
    for (size_t pi = 0; pi < vparts_.size(); ++pi) {
      const VPart& vp = vparts_[pi];
      HIVE_CHECK(vp.M - 1 <= kmax && (int)pi < snap_parts_, "GLM verify: more rows or parts than snapshots (HIVE_GLM_MTP_K / enable_batch_verify)");
      const int r0 = vp.r0;
      if (rows1) {
        float** sp = snap_ptr_h_ + ((size_t)pi * n_kda_ + ki) * 16;
        kda_decode_rows(p, qkv + (size_t)r0 * 3 * W, gpre_.as<bf16>() + (size_t)r0 * W, beta_.as<bf16>() + (size_t)r0 * c_.kda_heads,
                        gate_.as<bf16>() + (size_t)r0 * W, vp.M, dptr + r0, dptr + 8 + r0, sp, sp + 8, kda_out_.as<bf16>() + (size_t)r0 * W, stream_);
        continue;
      }
      GlmSeq& sq = *vp.s;
      for (int r = 0; r < vp.M; ++r) {
        const int row = r0 + r;
        kda_decode_batch(p, qkv + (size_t)row * 3 * W, gpre_.as<bf16>() + (size_t)row * W, beta_.as<bf16>() + (size_t)row * c_.kda_heads,
                         gate_.as<bf16>() + (size_t)row * W, 1, dptr + r0, dptr + 8 + r0, kda_out_.as<bf16>() + (size_t)row * W, stream_);
        if (r + 1 < vp.M) {
          dcopy(snap_state_[((size_t)pi * kmax + r) * n_kda_ + ki].p, sq.state[ki].p, sq.state[ki].n, stream_);
          dcopy(snap_conv_[((size_t)pi * kmax + r) * n_kda_ + ki].p, sq.conv[ki].p, sq.conv[ki].n, stream_);
        }
      }
    }
  } else {
    // per-step pointer table (uploaded once per decode step in forward): [ki][conv 8 | state 8]
    float** dptr = kda_ptr_h_ + (size_t)ki * 16;  // pinned host table (UVA)
    kda_decode_batch(p, qkv, gpre_.as<bf16>(), beta_.as<bf16>(), gate_.as<bf16>(), M, dptr, dptr + 8, kda_out_.as<bf16>(), stream_);
  }
  prof_mark(&st_.ms_kda_core);
  if (fast) { GemvSeg o{w.o.p(), kda_out_.as<bf16>(), attn_.as<bf16>(), H, W, W, H}; glm_gemv_bf16_multi(&o, 1, rows, stream_); }
  else contiguous(w.o, kda_out_.as<bf16>(), attn_.as<bf16>());
}

void GlmEngine::dsa_layer(int l, GlmSeq* const* seqs, int M, int T, bool prefill) {
  const DsaW& w = m_.layer(l).dsa_w;
  const int H = c_.hidden, rows = prefill ? T : M;
  bf16* xn = xn_.as<bf16>();
  lin(w.q_a, xn, H, rows, qa_.as<bf16>(), c_.q_lora);
  rmsnorm(qa_.as<bf16>(), w.q_a_norm.as<bf16>(), c_.rms_eps, rows, c_.q_lora, qres_.as<bf16>(), stream_);
  lin(w.q_b, qres_.as<bf16>(), c_.q_lora, rows, q_.as<bf16>(), w.q_b.out);
  lin(w.kv_a, xn, H, rows, ckv_.as<bf16>(), c_.kv_lora);
  rmsnorm(ckv_.as<bf16>(), w.kv_a_norm.as<bf16>(), c_.rms_eps, rows, c_.kv_lora, cn_.as<bf16>(), stream_);
  const bool fast = dec_fast(prefill, rows);
  if (fast && !w.idx_wq_b.mxfp8 && !w.idx_wk.mxfp8 && !w.idx_gate.mxfp8 &&
      !w.idx_wq_b.fp8 && !w.idx_wk.fp8 && !w.idx_gate.fp8) {  // indexer projections wq_b (from q_resid) | wk | kpool gate (from xn) in one launch
    GemvSeg sg[3] = {{w.idx_wq_b.p(), qres_.as<bf16>(), qI_.as<bf16>(), w.idx_wq_b.out, c_.q_lora, c_.q_lora, w.idx_wq_b.out},
                     {w.idx_wk.p(), xn, kI_raw_.as<bf16>(), c_.index_dim, H, H, c_.index_dim},
                     {w.idx_gate.p(), xn, gs_.as<bf16>(), c_.index_dim, H, H, c_.index_dim}};
    glm_gemv_bf16_multi(sg, 3, rows, stream_);
  } else if (!w.idx_wq_b.mxfp8 && !w.idx_wk.mxfp8 && !w.idx_gate.mxfp8 &&
             !w.idx_wq_b.fp8 && !w.idx_wk.fp8 && !w.idx_gate.fp8) {
    blas_.gemm_bf16(qres_.as<bf16>(), w.idx_wq_b.p(), qI_.as<bf16>(), rows, w.idx_wq_b.out, c_.q_lora);
    blas_.gemm_bf16(xn, w.idx_wk.p(), kI_raw_.as<bf16>(), rows, c_.index_dim, H);
    blas_.gemm_bf16(xn, w.idx_gate.p(), gs_.as<bf16>(), rows, c_.index_dim, H);
  } else {
    lin(w.idx_wq_b, qres_.as<bf16>(), c_.q_lora, rows, qI_.as<bf16>(), w.idx_wq_b.out);
    lin(w.idx_wk, xn, H, rows, kI_raw_.as<bf16>(), c_.index_dim);
    lin(w.idx_gate, xn, H, rows, gs_.as<bf16>(), c_.index_dim);
  }
  layernorm(kI_raw_.as<bf16>(), w.idx_k_norm_w.as<bf16>(), w.idx_k_norm_b.as<bf16>(), 1e-6f, rows, c_.index_dim, kI_.as<bf16>(), stream_);
  // head weights as weights_proj(x) — the DSA selection kernels apply the 32^-0.5 head scale themselves (dsa.cu score_kernel)
  lin_f32(w.idx_weights, xn, H, rows, wI_.as<float>(), c_.index_heads);
  const DsaLayerW dw = dsa_weights(w);
  const int di = dsa_index_[l];
  const int qI_w = c_.index_heads * c_.index_dim, q_w = c_.n_heads * c_.qk_head, out_w = c_.n_heads * c_.v_head, sel_w = c_.index_topk + 3;
  if (prefill) {
    GlmSeq& s = *seqs[0];
    dsa_append(dw, s.dsa[di], (int)s.pos, T, cn_.as<bf16>(), kI_.as<bf16>(), gs_.as<bf16>(), stream_);
    dsa_select(s.dsa[di], (int)s.pos, T, qI_.as<bf16>(), wI_.as<float>(), idx_.as<int32_t>(), ws_.p, ws_bytes_, stream_);
    // Projection scratch is dead here unless a legacy quantized kv_b still uses it.
    const bool scratch_free = !w.kv_b.fp8 && !w.kv_b.mxfp8;
    dsa_attention(dw, s.dsa[di], (int)s.pos, T, q_.as<bf16>(), idx_.as<int32_t>(), dsa_out_.as<bf16>(), ws_.p, ws_bytes_, stream_,
                  scratch_free ? deq_.p : nullptr, scratch_free ? deq_.n : 0);
  } else if (fast || (verify_ && kv_fp8_)) {  // FP8 verify also needs the consecutive positions when fused projections are off
    const DsaDecodeRow* dr = dsa_rows_h_ + (size_t)di * 8;  // pinned host table (UVA)
    dsa_append_decode(dw, dr, M, cn_.as<bf16>(), kI_.as<bf16>(), gs_.as<bf16>(), stream_);
    dsa_select_decode(dr, M, dsa_max_ctx_, qI_.as<bf16>(), wI_.as<float>(), idx_.as<int32_t>(), ws_.p, ws_bytes_, stream_);
    dsa_attention_decode(dw, dr, M, q_.as<bf16>(), idx_.as<int32_t>(), dsa_out_.as<bf16>(), ws_.p, ws_bytes_, stream_);
  } else {
    for (int m = 0; m < M; ++m) {
      GlmSeq& s = *seqs[m];
      const int pos = (int)s.pos + (dflash2_ && verify_ ? vrow_off_[m] : 0);
      dsa_append(dw, s.dsa[di], pos, 1, cn_.as<bf16>() + (size_t)m * c_.kv_lora, kI_.as<bf16>() + (size_t)m * c_.index_dim,
                 gs_.as<bf16>() + (size_t)m * c_.index_dim, stream_);
      dsa_select(s.dsa[di], pos, 1, qI_.as<bf16>() + (size_t)m * qI_w, wI_.as<float>() + (size_t)m * c_.index_heads,
                 idx_.as<int32_t>() + (size_t)m * sel_w, ws_.p, ws_bytes_, stream_);
      dsa_attention(dw, s.dsa[di], pos, 1, q_.as<bf16>() + (size_t)m * q_w, idx_.as<int32_t>() + (size_t)m * sel_w,
                    dsa_out_.as<bf16>() + (size_t)m * out_w, ws_.p, ws_bytes_, stream_);
    }
  }
  lin(w.o, dsa_out_.as<bf16>(), out_w, rows, attn_.as<bf16>(), H);
}

void GlmEngine::predict_eval(int l, int rows, const bf16* xn) {
  const int li = c_.moe_index[l], K = c_.n_act, E = c_.n_routed;
  // 1) score the predictions made earlier for this layer
  for (int d = 1; d <= 2; ++d) {
    std::vector<int32_t>& p = pred_[d][li];
    if ((int)p.size() != rows * K) { p.clear(); continue; }
    for (int m = 0; m < rows; ++m)
      for (int k = 0; k < K; ++k) {
        const int id = h_ids_[m * K + k];
        const bool hit = std::find(p.begin() + m * K, p.begin() + (m + 1) * K, id) != p.begin() + (m + 1) * K;
        const bool miss = ex_.slot_of(li * E + id) < 0;
        ++ps_.pairs[d]; ps_.pred[d] += hit; ps_.miss[d] += miss; ps_.miss_pred[d] += miss && hit;
      }
    // prefetch precision: distinct predicted ids that were non-resident at prediction time, and whether any row used them
    const std::vector<uint8_t>& nr = pred_nonres_[d][li];
    std::vector<int32_t> seen;
    for (size_t i = 0; i < p.size(); ++i) {
      if (i >= nr.size() || !nr[i] || std::find(seen.begin(), seen.end(), p[i]) != seen.end()) continue;
      seen.push_back(p[i]);
      ++ps_.pf_issued[d];
      ps_.pf_used[d] += std::find(h_ids_.begin(), h_ids_.begin() + rows * K, p[i]) != h_ids_.begin() + rows * K;
    }
    p.clear();
    pred_nonres_[d][li].clear();
  }
  // 2) predict the next two MoE layers from this layer's FFN input
  int found = 0;
  for (int t = l + 1; t < n_gpu_ && found < 2; ++t) {  // GPU layers only (a CPU-placed layer has no router in VRAM)
    if (!c_.is_moe[t]) continue;
    ++found;
    const MoeW& w = m_.layer(t).moe_w;
    const bf16* in = xn;
    if (pred_eval_ == 2) {
      // router input proxy: the target layer's own hc mixing (ffn side) + post_norm applied to the current streams h
      const LayerW& T = m_.layer(t);
      const int HC = c_.hc * c_.hidden;
      k::hc_mix(hb(), T.hc_ffn.fn.as<float>(), rows, HC, 24, c_.rms_eps, p_mix_.as<float>(), p_rsq_.as<float>(), stream_);
      hc_split_sinkhorn(p_mix_.as<float>(), p_rsq_.as<float>(), T.hc_ffn.scale.as<float>(), T.hc_ffn.base.as<float>(), rows, c_.hc, c_.sinkhorn_iters,
                        c_.hc_eps, p_pre_.as<float>(), p_post_.as<float>(), p_comb_.as<float>(), stream_);
      k::hc_pre_norm(hb(), p_pre_.as<float>(), rows, c_.hc, c_.hidden, T.post_norm.as<bf16>(), c_.rms_eps, p_x_.as<bf16>(), p_xn_.as<bf16>(), stream_);
      in = p_xn_.as<bf16>();
    }
    blas_.gemm_bf16_f32out(in, w.gate.p(), pred_logits_.as<float>(), rows, E, c_.hidden);
    router_topk(pred_logits_.as<float>(), w.bias.as<float>(), rows, E, K, c_.routed_scale, pred_ids_d_.as<int32_t>(), pred_w_d_.as<float>(), stream_);
    std::vector<int32_t>& p = pred_[found][c_.moe_index[t]];
    p.resize((size_t)rows * K);
    CUDA_CHECK(cudaMemcpyAsync(p.data(), pred_ids_d_.p, (size_t)rows * K * 4, cudaMemcpyDeviceToHost, stream_));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  for (int d = 1; d <= 2; ++d)
    for (int t = 0; t < c_.n_moe; ++t) {
      const std::vector<int32_t>& p = pred_[d][t];
      if (p.empty() || !pred_nonres_[d][t].empty()) continue;
      pred_nonres_[d][t].resize(p.size());
      for (size_t i = 0; i < p.size(); ++i) pred_nonres_[d][t][i] = ex_.slot_of(t * E + p[i]) < 0;
    }
}

void GlmEngine::mlp_layer(int l, int rows, bool prefill) {
  const LayerW& L = m_.layer(l);
  const int H = c_.hidden;
  bf16* xn = xn_.as<bf16>();
  if (!L.moe) {
    const int I = c_.dense_inter;
    bf16* gu = dense_gu_.as<bf16>();
    if (!L.dense.nvfp4) {
      lin(L.dense.proj[0], xn, H, rows, gu, 2 * I);
      lin(L.dense.proj[1], xn, H, rows, gu + I, 2 * I);
      swiglu_rows(gu, rows, I, c_.swiglu_limit, dense_y_.as<bf16>(), stream_);
      lin(L.dense.proj[2], dense_y_.as<bf16>(), I, rows, attn_.as<bf16>(), H);
    } else if (dec_fast(prefill, rows)) {
      glm_dense_nvfp4_decode(m_.dense_mat(l, 0), m_.dense_mat(l, 1), m_.dense_mat(l, 2), xn, H, rows, c_.swiglu_limit, dense_y_.as<bf16>(), attn_.as<bf16>(), H, stream_);
    } else if (rows <= 4) {  // (nvfp4_gemv stages rows·12288 bf16 of the down input in ≤ 96 KB shared memory)
      // NVFP4 gemv: fp32 outputs → bf16 (reuse mlp_out_f32_ as scratch)
      float* tmp = mlp_out_f32_.as<float>();
      nvfp4_gemv(m_.dense_mat(l, 0), xn, H, rows, tmp, 2 * I, stream_);
      nvfp4_gemv(m_.dense_mat(l, 1), xn, H, rows, tmp + I, 2 * I, stream_);
      f32_to_bf16(tmp, (size_t)rows * 2 * I, gu, stream_);
      swiglu_rows(gu, rows, I, c_.swiglu_limit, dense_y_.as<bf16>(), stream_);
      nvfp4_gemv(m_.dense_mat(l, 2), dense_y_.as<bf16>(), I, rows, tmp, H, stream_);
      f32_to_bf16(tmp, (size_t)rows * H, attn_.as<bf16>(), stream_);
    } else {
      bf16* dq = deq_.as<bf16>();
      nvfp4_dequant(m_.dense_mat(l, 0), dq, stream_);
      gemm_into(blas_, xn, H, dq, gu, 2 * I, rows, I, H);
      nvfp4_dequant(m_.dense_mat(l, 1), dq, stream_);
      gemm_into(blas_, xn, H, dq, gu + I, 2 * I, rows, I, H);
      swiglu_rows(gu, rows, I, c_.swiglu_limit, dense_y_.as<bf16>(), stream_);
      nvfp4_dequant(m_.dense_mat(l, 2), dq, stream_);
      blas_.gemm_bf16(dense_y_.as<bf16>(), dq, attn_.as<bf16>(), rows, H, I);
    }
    return;
  }
  const MoeW& w = L.moe_w;
  const int I = c_.moe_inter, E = c_.n_routed, K = c_.n_act;
  // Router; with prediction prefetch (HIVE_GLM_PREFETCH=N, decode) the next MoE layer's router runs in the same GEMV (gates stacked) and the
  //   same top-k launch, on this layer's FFN input — its choice is a prediction used only to copy experts ahead (outputs unchanged).
  const int li_cur = c_.moe_index[l];
  // Short chunks (rows ≤ HIVE_GLM_SHORT_PREFILL, default 64) take the decode path — resident experts on the GPU, missed ones on the
  //   CPU — instead of streaming every used expert over PCIe (a 26-token prompt streamed 3,594 records = 2.5 s on a cold cache, hived log).
  static const int short_rows = getenv("HIVE_GLM_SHORT_PREFILL") ? atoi(getenv("HIVE_GLM_SHORT_PREFILL")) : 64;
  const bool prefill_streams = prefill && rows > std::min(short_rows, 64);
  const int nxt = next_moe_[l];
  const bool pf = pf_n_ > 0 && !prefill && rows <= 8 && nxt >= 0 && (dec_fast(prefill, rows) || !pair_gate_.empty());
  const bool pf_fast = pf && dec_fast(prefill, rows);
  // HIVE_CACHE_PRIOR: this layer's residency → its mask row (written before the launch that reads it; the previous reader of the row,
  //   last step's router of this layer, finished before this step's host work on the layer)
  GlmCachePrior cprior{};
  const GlmCachePrior* cpp = nullptr;
  if (cache_prior_ > 0.f && !prefill) {
    uint8_t* mrow = cache_mask_h_ + (size_t)li_cur * E;
    for (int e = 0; e < E; ++e) mrow[e] = ex_.slot_of(li_cur * E + e) >= 0;
    cprior = GlmCachePrior{mrow, cache_prior_, prior_range_.as<float>() + li_cur, cache_prior_j_};
    cpp = &cprior;
  }
  if (pf_fast) {  // two fused router launches (this layer → mapped rids/rw, next layer → mapped prediction buffers)
    glm_router_decode(xn, H, rows, w.gate.p(), w.bias.as<float>(), E, H, K, c_.routed_scale, rlog_.as<float>(), router_ids_.as<int32_t>(),
                      router_w_.as<float>(), rids_h_, rw_h_, stream_, cpp);
    const MoeW& nw = m_.layer(nxt).moe_w;
    glm_router_decode(xn, H, rows, nw.gate.p(), nw.bias.as<float>(), E, H, K, c_.routed_scale, rlog_.as<float>(), pf_ids_d_.as<int32_t>(),
                      pf_w_d_.as<float>(), pf_ids_map_, pf_w_map_, stream_);
  } else if (pf) {
    blas_.gemm_bf16_f32out(xn, pair_gate_[li_cur].as<bf16>(), router_logits_.as<float>(), rows, 2 * E, H);
    router_topk2(router_logits_.as<float>(), 2 * E, w.bias.as<float>(), m_.layer(nxt).moe_w.bias.as<float>(), rows, E, K, c_.routed_scale,
                 router_ids_.as<int32_t>(), router_w_.as<float>(), pf_ids_d_.as<int32_t>(), pf_w_d_.as<float>(), stream_);
    pf_ids_h_.resize((size_t)rows * K); pf_w_h_.resize((size_t)rows * K);
    CUDA_CHECK(cudaMemcpyAsync(pf_ids_h_.data(), pf_ids_d_.p, (size_t)rows * K * 4, cudaMemcpyDeviceToHost, stream_));  // (slow path only)
    CUDA_CHECK(cudaMemcpyAsync(pf_w_h_.data(), pf_w_d_.p, (size_t)rows * K * 4, cudaMemcpyDeviceToHost, stream_));
  } else if (dec_fast(prefill, rows)) {
    glm_router_decode(xn, H, rows, w.gate.p(), w.bias.as<float>(), E, H, K, c_.routed_scale, rlog_.as<float>(), router_ids_.as<int32_t>(),
                      router_w_.as<float>(), rids_h_, rw_h_, stream_, cpp);
  } else {
    blas_.gemm_bf16_f32out(xn, w.gate.p(), router_logits_.as<float>(), rows, E, H);
    router_topk2(router_logits_.as<float>(), E, w.bias.as<float>(), nullptr, rows, E, K, c_.routed_scale, router_ids_.as<int32_t>(), router_w_.as<float>(),
                 nullptr, nullptr, stream_);
  }
  const bool mapped_route = dec_fast(prefill, rows) && (!pf || pf_fast);
  const bool er = early_route_ && mapped_route && !prefill_streams;
  bool er_trust = true;
  if (er) {  // CPU input rows first, then the post (after both routers in stream order — their mapped writes are done before it)
    dcopy(xin_pin_, xn, (size_t)rows * H * 2, stream_);
    er_trust = er_gate_.begin();
    k::er_route_post(router_ids_.as<int32_t>(), router_w_.as<float>(), rows * K, rids_h_, rw_h_, er_ctr_d_, er_flag_h_, stream_);
  }
  h_ids_.resize((size_t)rows * K); h_w_.resize((size_t)rows * K);
  if (!mapped_route) {
    CUDA_CHECK(cudaMemcpyAsync(h_ids_.data(), router_ids_.p, (size_t)rows * K * 4, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_w_.data(), router_w_.p, (size_t)rows * K * 4, cudaMemcpyDeviceToHost, stream_));
  }
  prof_mark(&st_.ms_router);
  // shared expert (BF16)
  bf16* sgu = sh_gu_.as<bf16>();
  if (dec_fast(prefill, rows) && w.sh_gate.fp8 && w.sh_up.fp8 && w.sh_down.fp8) {
    glm_shared_fp8_decode(w.sh_gate.f8(), w.sh_up.f8(), w.sh_down.f8(), xn, H, rows, c_.swiglu_limit, sh_y_.as<bf16>(), mlp_out_.as<bf16>(), H, stream_);
  } else {
  lin(w.sh_gate, xn, H, rows, sgu, 2 * I);
  lin(w.sh_up, xn, H, rows, sgu + I, 2 * I);
  swiglu_rows(sgu, rows, I, c_.swiglu_limit, sh_y_.as<bf16>(), stream_);
  lin(w.sh_down, sh_y_.as<bf16>(), I, rows, mlp_out_.as<bf16>(), H);
  }
  CUDA_CHECK(cudaMemsetAsync(mlp_out_f32_.p, 0, (size_t)rows * H * 4, stream_));
  if (sample_ && !prefill_streams) { CUDA_CHECK(cudaEventRecord(dh_[l].front, stream_)); dh_[l].moe = true; }
  if (!er) {
    if (!prefill_streams) dcopy(xin_pin_, xn, (size_t)rows * H * 2, stream_);  // CPU expert input: pinned host rows (UVA), ready at the sync below
    CUDA_CHECK(cudaStreamSynchronize(stream_));  // routing on the host
  } else {
    CUDA_CHECK(cudaEventRecord(er_front_, stream_));
    const int res = er_trust ? er_gate_.wait(er_flag_h_, [&] {
      const cudaError_t e = cudaEventQuery(er_front_);
      if (e != cudaErrorNotReady) CUDA_CHECK(e);
      return e == cudaSuccess;
    }) : (int)er::kMissing;
    if (sample_) {
      ++er_layers_;
      if (res == er::kOk && cudaEventQuery(er_front_) == cudaErrorNotReady) ++er_ahead_;  // the host had the routing before the front ended
      if (res != er::kOk) ++er_abs_;
    }
    if (res != er::kOk) {  // absorbed: wait for the shared expert's end (the routing and the rows are on the host by then) and take the number as is
      CUDA_CHECK(cudaEventSynchronize(er_front_));
      er_gate_.resync(er_flag_h_);
      if (er_fix_++ < 4) fprintf(stderr, "[glm] early route: layer %d post %s — waited for the front instead (absorbed)\n", l, !er_trust ? "untrusted" : "out of step");
    }
  }
  prof_mark(&st_.ms_shared);
  if (mapped_route) { std::memcpy(h_ids_.data(), rids_h_, (size_t)rows * K * 4); std::memcpy(h_w_.data(), rw_h_, (size_t)rows * K * 4); }
  if (pf) {
    if (pf_fast) { pf_ids_h_.assign(pf_ids_map_, pf_ids_map_ + rows * K); pf_w_h_.assign(pf_w_map_, pf_w_map_ + rows * K); }
    // steps with several rows (MTP verify, batches) keep the CPU busier for longer, leaving PCIe idle: their own budget (HIVE_GLM_PREFETCH_ROWS2)
    static const int pf_multi = getenv("HIVE_GLM_PREFETCH_ROWS2") ? atoi(getenv("HIVE_GLM_PREFETCH_ROWS2")) : 0;
    ex_.prefetch(c_.moe_index[nxt], pf_ids_h_.data(), pf_w_h_.data(), rows, rows >= 2 && pf_multi > 0 ? pf_multi : pf_n_, stream_);
  }
  if (pred_eval_ && !prefill) predict_eval(l, rows, xn);
  prof_mark(&st_.ms_predict);
  const int li = c_.moe_index[l];
  const double t0 = now_ms();
  if (prefill_streams) ex_.prefill_layer(li, rows, h_ids_.data(), h_w_.data(), xn, mlp_out_f32_.as<float>(), stream_);
  else {
    // expert deferral (HIVE_GLM_DEFER — GlmExperts::decode_layer): the previous MoE layer's deferred CPU experts are added to the streams
    //   now (they reach the next layers' inputs one MoE layer late — this layer's attention and FFN input did not see them); the last MoE
    //   layer is never deferred, so nothing is pending after the forward
    if (ex_.deferred_pending()) {
      ex_.deferred_wait();
      hc_inject(hb(), post_def_.as<float>(), ex_.deferred_y(), ex_.deferred_rows(), c_.hc, H, stream_);
    }
    const bool allow_defer = !prefill && ex_.defer_enabled() && next_moe_[l] >= 0;
    if (sample_) ex_.set_layer_marks(&dh_[l].x);
    ex_.decode_layer(li, rows, h_ids_.data(), h_w_.data(), xn, mlp_out_f32_.as<float>(), stream_, xin_pin_, allow_defer);
    if (sample_) ex_.set_layer_marks(nullptr);
    if (ex_.deferred_pending()) dcopy(post_def_.p, post_.p, (size_t)rows * c_.hc * 4, stream_);  // this FFN's post coefficients (post_ is reused)
  }
  f32_to_bf16(mlp_out_f32_.as<float>(), (size_t)rows * H, attn_.as<bf16>(), stream_);
  add_bf16(attn_.as<bf16>(), mlp_out_.as<bf16>(), (size_t)rows * H, attn_.as<bf16>(), stream_);
  st_.ms_moe += now_ms() - t0;
  prof_mark(&st_.ms_experts);
}

// HIVE_PROFILE sample step (glm_engine.h): called after the forward's final synchronization (prof_flush has turned the marks into times).
//   [profile]      section times of this forward (GPU time between marks; "shared" also holds the wait for the host's routing, "experts" the
//                  wait for the CPU experts — the marks sit on the stream).
//   [decode-host]  sync  = front end → GPU experts launched (routing to the host, host tables, deferral wait)
//                  cpu W vs gpu V = host time of the CPU experts vs GPU time of the GPU experts
//                  tail  = GPU experts done → CPU results added (the stream waited for the CPU); cpu-bound layers = layers with tail > 5 µs
//                  next  = layer end → next layer start (host work between layers; the head for the last one)
//                  defer wait = host time deferred_wait blocked · gpu-idle = sync + tail + next, of = first layer start → head
//   [fwd-host]     host = forward entry → now (after the final synchronization) · entry / window / head = GPU spans (glm_engine.h dh_entry_)
void GlmEngine::sample_report(int rows, const GlmForwardStats& s0, const GlmCacheStats& x0) {
  auto d = [&](double GlmForwardStats::*f) { return st_.*f - s0.*f; };
  const double sec[] = {d(&GlmForwardStats::ms_embed), d(&GlmForwardStats::ms_hc),
                        d(&GlmForwardStats::ms_kda) + d(&GlmForwardStats::ms_kda_proj) + d(&GlmForwardStats::ms_kda_core), d(&GlmForwardStats::ms_dsa),
                        d(&GlmForwardStats::ms_dense), d(&GlmForwardStats::ms_router), d(&GlmForwardStats::ms_shared), d(&GlmForwardStats::ms_predict),
                        d(&GlmForwardStats::ms_experts), d(&GlmForwardStats::ms_head)};
  double total = 0;
  for (double v : sec) total += v;
  fprintf(stderr, "[profile M=%d] total %.2f ms: embed %.2f hc %.2f kda %.2f dsa %.2f dense %.2f router %.2f shared %.2f predict %.2f experts %.2f head %.2f\n",
          rows, total, sec[0], sec[1], sec[2], sec[3], sec[4], sec[5], sec[6], sec[7], sec[8], sec[9]);
  auto el = [](cudaEvent_t a, cudaEvent_t b) { float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); return (double)std::max(0.f, ms); };
  double sync = 0, gpu = 0, tail = 0, next = 0;
  int layers = 0, cpu_layers = 0, cpu_bound = 0;
  const int nL = std::min((int)dh_.size(), n_gpu_);  // hybrid: the CPU-placed layers record no events
  if (nL == 0) return;
  for (int l = 0; l < nL; ++l) {
    const DhLayer& L = dh_[l];
    if (L.moe) {
      ++layers;
      sync += el(L.front, L.x.exp); gpu += el(L.x.exp, L.x.gend);
      if (L.x.cpu) { const double t = el(L.x.gend, L.x.acc); tail += t; ++cpu_layers; if (t > 0.005) ++cpu_bound; }
    }
    next += el(L.end, l + 1 < nL ? dh_[l + 1].start : dh_head_);
  }
  const GlmCacheStats& x = ex_.stats();
  fprintf(stderr, "[decode-host M=%d%s] sync %.2f · cpu %.2f vs gpu %.2f (cpu-bound layers %d/%d) · tail %.2f ms · next %.2f · defer wait %.2f · "
                  "gpu-idle %.2f of %.2f ms (cpu layers %d)\n",
          rows, verify_ ? " verify" : "", sync, x.ms_cpu - x0.ms_cpu, gpu, cpu_bound, layers, tail, next, x.ms_defer_wait - x0.ms_defer_wait,
          sync + tail + next, el(dh_[0].start, dh_head_), cpu_layers);
  fprintf(stderr, "[fwd-host M=%d%s] host %.2f · entry %.2f · window %.2f · head %.2f ms\n", rows, verify_ ? " verify" : "", now_ms() - fwd_t0_,
          el(dh_entry_, dh_[0].start), el(dh_[0].start, dh_head_), el(dh_head_, dh_done_));
  if (er_layers_ > 0) {  // totals since the last line, except resync / missing / untrusted (gate totals) — the DeepSeek line's meaning
    fprintf(stderr, "[early-route M=%d] layers %ld · host ahead of front end %ld · absorbed %ld (resync %ld · missing %ld · untrusted %ld)\n", rows,
            er_layers_, er_ahead_, er_abs_, er_gate_.n_resync, er_gate_.n_missing, er_gate_.n_untrusted);
    er_layers_ = er_ahead_ = er_abs_ = 0;
  }
}

void GlmEngine::forward(GlmSeq* const* seqs, int M, const int32_t* ids, int T, bool prefill, float* logits_host, bool all_logits) {
  const int H = c_.hidden, rows = prefill ? T : M;
  auto capture = dflash2_ ? dflash2_->capture(rows, [this](size_t n) { make_room(n); }) : DFlash2::CaptureLease{};
  int64_t pos_before[8] = {};
  if (prefill) pos_before[0] = seqs[0]->pos; else for (int m = 0; m < M && m < 8; ++m) pos_before[m] = seqs[m]->pos;
  const double t0 = now_ms();
  // HIVE_PROFILE sample step (glm_engine.h): the event marks of HIVE_GLM_PROF=2 for this forward only, plus the per-layer events
  sample_ = !prefill && sample_every_ > 0 && prof_ == 0 && st_.steps % sample_every_ == 0;
  struct SampleOff {  // also on an exception: no marks left armed for the next forward
    GlmEngine& e; bool on;
    ~SampleOff() { if (on) { e.prof_ = 0; e.ev_marks_.clear(); e.ex_.set_layer_marks(nullptr); e.sample_ = false; } }
  } sample_off{*this, sample_};
  const GlmForwardStats s0 = st_;
  const GlmCacheStats x0 = ex_.stats();
  if (sample_) prof_ = 2;
  prof_t_ = t0;
  if (prof_ == 2) { ev_marks_.clear(); prof_mark(nullptr); }
  if (sample_) { fwd_t0_ = t0; CUDA_CHECK(cudaEventRecord(dh_entry_, stream_)); }
  // embeddings: gather on the host (table in RAM), upload, replicate into the hc streams
  if (!prefill && rows <= 8) {
    // decode: rows gathered into a pinned buffer and expanded into the hc streams by a kernel that reads it directly (UVA) — no H2D
    //   copy on the critical path (it would queue behind promotion / prefetch copies on the copy engine)
    for (int r = 0; r < rows; ++r) std::memcpy(emb_pin_ + (size_t)r * H, m_.embed_host() + (size_t)ids[r] * H, (size_t)H * 2);
    k::embed_expand(emb_pin_, iota_.as<int32_t>(), rows, H, c_.hc, hb(), stream_);
  } else {
    static thread_local std::vector<bf16> emb;
    emb.resize((size_t)rows * H);
    for (int r = 0; r < rows; ++r) std::memcpy(emb.data() + (size_t)r * H, m_.embed_host() + (size_t)ids[r] * H, (size_t)H * 2);
    CUDA_CHECK(cudaMemcpyAsync(x_.p, emb.data(), (size_t)rows * H * 2, cudaMemcpyHostToDevice, stream_));
    if (prefill) apply_embed_override(x_.as<bf16>(), emb_base_, rows);
    for (int c = 0; c < c_.hc; ++c)
      CUDA_CHECK(cudaMemcpy2DAsync(hb() + (size_t)c * H, (size_t)c_.hc * H * 2, x_.p, (size_t)H * 2, (size_t)H * 2, rows, cudaMemcpyDeviceToDevice, stream_));
  }
  if (!prefill) {  // KDA state pointers of every KDA layer for this step: one upload (pinned host table, read by the async copy)
    HIVE_CHECK(M <= 8, "GLM decode batch > 8");
    for (int k2 = 0; k2 < n_kda_; ++k2)
      for (int m = 0; m < M; ++m) {
        kda_ptr_h_[(size_t)k2 * 16 + m] = seqs[m]->conv[k2].as<float>();
        kda_ptr_h_[(size_t)k2 * 16 + 8 + m] = seqs[m]->state[k2].as<float>();
      }
    // (the KDA / DSA tables are read by the kernels straight from pinned host memory — see emb_pin_ above for why no H2D copy)
    dsa_max_ctx_ = 0;
    for (int d2 = 0; d2 < n_dsa_; ++d2)
      for (int m = 0; m < M; ++m) {
        const DsaSeqCache& sc = seqs[m]->dsa[d2];
        dsa_rows_h_[(size_t)d2 * 8 + m] = DsaDecodeRow{sc.c, sc.kI, sc.gs, sc.pooled, (int)seqs[m]->pos + (verify_ ? vrow_off_[m] : 0), sc.c_fp8};
      }
    for (int m = 0; m < M; ++m) dsa_max_ctx_ = std::max<int>(dsa_max_ctx_, (int)seqs[m]->pos + 1 + (verify_ ? vrow_off_[m] : 0));

  }
  prof_mark(&st_.ms_embed);
  const bool fast = dec_fast(prefill, rows);
  // HIVE_GLM_LAUNCH_PROBE (see glm_engine.h): probe mode for this step — 0 normal launch, 1 held stream, -1 off
  const int probe = !prefill && probe_every_ > 0 && st_.steps % probe_every_ == 0 ? 0 : -1;
  double probe_host = 0;
  const bool stream = cpu_ && prefill && m_.streaming() && T >= stream_rows_;
  const int n_run = stream ? c_.n_layers : n_gpu_;
  for (int l = 0; l < n_run; ++l) {
    if (stream && l >= n_gpu_) stream_begin(l, *seqs[0], T);
    const LayerW& L = m_.layer(l);
    if (sample_) { CUDA_CHECK(cudaEventRecord(dh_[l].start, stream_)); dh_[l].moe = false; dh_[l].x.cpu = false; }
    cudaEvent_t pf_a0 = nullptr;
    if (prefill && pf_) { pf_a0 = pf_event(); CUDA_CHECK(cudaEventRecord(pf_a0, stream_)); }
    double ph0 = 0;
    if (probe >= 0) {
      CUDA_CHECK(cudaEventRecord(probe_ev_[2 * l], stream_));
      ph0 = now_ms();
    }
    // fast decode: hc_post of the previous sub-layer is fused into the next hc pre-stage (post/comb carry over in post_/comb_)
    if (fast) glm_hc_pre_decode(hb(), rows, H, L.hc_attn.fn.as<float>(), L.hc_attn.scale.as<float>(), L.hc_attn.base.as<float>(), L.in_norm.as<bf16>(),
                                c_.rms_eps, c_.hc_eps, c_.sinkhorn_iters, mixes_.as<float>(), rsq_.as<float>(), pre_.as<float>(), post_.as<float>(),
                                comb_.as<float>(), x_.as<bf16>(), xn_.as<bf16>(), hc_sync_.as<int>(), stream_, l == 0 ? nullptr : attn_.as<bf16>());
    else hc_pre_norm(L.hc_attn, L.in_norm, rows);
    // Fused hc_pre has just materialized the completed output of layer l - 1.
    if (capture && fast && l > 0) dflash2_->capture_layer(*capture.data, l - 1, hb(), rows);
    prof_mark(&st_.ms_hc);
    if (L.kda) { kda_layer(l, seqs, M, T, prefill); prof_mark(&st_.ms_kda); }
    else { dsa_layer(l, seqs, M, T, prefill); prof_mark(&st_.ms_dsa); }
    if (pf_a0) { cudaEvent_t a1 = pf_event(); CUDA_CHECK(cudaEventRecord(a1, stream_)); pf_->attn[L.kda ? 0 : 1].push_back({pf_a0, a1}); }
    if (fast) glm_hc_pre_decode(hb(), rows, H, L.hc_ffn.fn.as<float>(), L.hc_ffn.scale.as<float>(), L.hc_ffn.base.as<float>(), L.post_norm.as<bf16>(),
                                c_.rms_eps, c_.hc_eps, c_.sinkhorn_iters, mixes_.as<float>(), rsq_.as<float>(), pre_.as<float>(), post_.as<float>(),
                                comb_.as<float>(), x_.as<bf16>(), xn_.as<bf16>(), hc_sync_.as<int>(), stream_, attn_.as<bf16>());
    else { hc_post_apply(rows); hc_pre_norm(L.hc_ffn, L.post_norm, rows); }
    prof_mark(&st_.ms_hc);
    if (probe >= 0) {
      CUDA_CHECK(cudaEventRecord(probe_ev_[2 * l + 1], stream_));
      probe_host += now_ms() - ph0;
    }
    mlp_layer(l, rows, prefill);
    if (!L.moe) prof_mark(&st_.ms_dense);
    if (fast) { if (l + 1 == n_gpu_) glm_hc_post_decode(attn_.as<bf16>(), post_.as<float>(), comb_.as<float>(), rows, H, hb(), stream_); }
    else hc_post_apply(rows);
    prof_mark(&st_.ms_hc);
    if (sample_) CUDA_CHECK(cudaEventRecord(dh_[l].end, stream_));
    if (capture && (!fast || l + 1 == n_run)) dflash2_->capture_layer(*capture.data, l, hb(), rows);
    if (stream && l >= n_gpu_) stream_end(l, *seqs[0], T);
    if (layer_hook) { CUDA_CHECK(cudaStreamSynchronize(stream_)); layer_hook(l, hb(), rows); }
    if (prefill && layer_boundary && l + 1 < n_run) layer_boundary(l);
  }
  if (cpu_ && !stream) cpu_tail(seqs, M, T, prefill, capture.data.get());
  if (sample_) CUDA_CHECK(cudaEventRecord(dh_head_, stream_));
  // head: mean over streams → norm → lm_head (only the rows whose logits are needed)
  const int r0 = all_logits ? 0 : rows - 1, nr = all_logits ? rows : 1;
  HIVE_CHECK(nr <= 64, "logits rows");
  const bf16* head_in;
  if (nextn_on()) {  // MTP needs the final normed hidden of every row (its entries pair h_j with the next token)
    hc_stream_mean(hb(), rows, c_.hc, H, fx_.as<bf16>(), stream_);
    rmsnorm(fx_.as<bf16>(), m_.final_norm().as<bf16>(), c_.rms_eps, rows, H, fh_.as<bf16>(), stream_);
    head_in = fh_.as<bf16>() + (size_t)r0 * H;
  } else {
    hc_stream_mean(hb() + (size_t)r0 * c_.hc * H, nr, c_.hc, H, final_x_.as<bf16>(), stream_);
    rmsnorm(final_x_.as<bf16>(), m_.final_norm().as<bf16>(), c_.rms_eps, nr, H, final_xn_.as<bf16>(), stream_);
    head_in = final_xn_.as<bf16>();
  }
  head_logits(head_in, nr, logits_dev_.as<float>());
  if (logits_host) CUDA_CHECK(cudaMemcpyAsync(logits_host, logits_dev_.p, (size_t)nr * c_.vocab * 4, cudaMemcpyDeviceToHost, stream_));
  if (sample_) CUDA_CHECK(cudaEventRecord(dh_done_, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  prof_mark(&st_.ms_head);
  prof_flush();
  if (sample_) sample_report(rows, s0, x0);
  if (probe >= 0) {  // HIVE_GLM_LAUNCH_PROBE totals (the stream was synchronized above)
    double gpu = 0;
    for (int l = 0; l < c_.n_layers; ++l) { float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, probe_ev_[2 * l], probe_ev_[2 * l + 1])); gpu += ms; }
    probe_gpu_[probe] += gpu; probe_host_[probe] += probe_host; ++probe_n_[probe];
    if (++probe_steps_ % 50 == 0)
      fprintf(stderr, "[glm-probe] layer fronts per step (last %d rows): GPU span %.2f ms · host enqueue %.2f ms · %ld steps\n", rows,
              probe_gpu_[0] / probe_n_[0], probe_host_[0] / probe_n_[0], probe_n_[0]);
  }
  if (!prefill) ++st_.steps;
  if (nextn_on()) mtp_after_forward(seqs, M, ids, T, prefill, pos_before);
  if (capture) dflash2_after_forward(*capture.data, seqs, M, T, prefill);
  if (prefill) { seqs[0]->pos += T; seqs[0]->tokens.insert(seqs[0]->tokens.end(), ids, ids + T); }
  else for (int m = 0; m < M; ++m) { seqs[m]->pos += 1; seqs[m]->tokens.push_back(ids[m]); }
  st_.ms_total += now_ms() - t0;
}

// Hybrid: the CPU-placed layers on this forward's rows. The hc streams (bf16 [rows, hc, H]) go to the host once, the CPU engine runs layers
//   n_gpu_..n_layers−1 (KDA / DSA state in each sequence's CpuSeq, routed experts on the expert store's CPU pool) and the streams come back for
//   the head. Rows: prefill = T consecutive positions of seqs[0]; decode = one per sequence; verify = the parts' rows (KDA snapshots per part,
//   restored in rollback_batch).
void GlmEngine::cpu_tail(GlmSeq* const* seqs, int M, int T, bool prefill, DFlash2::Capture* capture) {
  const double t0 = now_ms();
  const int rows = prefill ? T : M;
  const size_t HC = (size_t)c_.hc * c_.hidden, n = (size_t)rows * HC;
  if ((size_t)rows > tail_rows_) {
    if (tail_pin_) CUDA_CHECK(cudaFreeHost(tail_pin_));
    CUDA_CHECK(cudaMallocHost(&tail_pin_, n * 2));
    tail_rows_ = rows;
  }
  CUDA_CHECK(cudaMemcpyAsync(tail_pin_, hb(), n * 2, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  tail_h_.resize(n);
  for (size_t i = 0; i < n; ++i) tail_h_[i] = bf2f(tail_pin_[i]);
  std::vector<cpu::CpuSeq*> cs(rows);
  std::vector<int64_t> pos(rows);
  std::vector<int> parts;
  if (prefill) {
    for (int i = 0; i < rows; ++i) { cs[i] = seqs[0]->cpu.get(); pos[i] = seqs[0]->pos + i; }
  } else {
    for (int m = 0; m < M; ++m) { cs[m] = seqs[m]->cpu.get(); pos[m] = seqs[m]->pos + (verify_ ? vrow_off_[m] : 0); }
    if (verify_) for (const VPart& vp : vparts_) parts.push_back(vp.M);
  }
  auto previous_hook = std::move(cpu_->layer_hook);
  struct RestoreHook {
    cpu::GlmCpuEngine& cpu; std::function<void(int, const float*, int)> hook;
    ~RestoreHook() { cpu.layer_hook = std::move(hook); }
  } restore{*cpu_, std::move(previous_hook)};
  if (capture) cpu_->layer_hook = [&, this](int layer, const float* h, int n) {
    dflash2_->capture_cpu(*capture, layer, h, n);
    if (restore.hook) restore.hook(layer, h, n);
  };
  else cpu_->layer_hook = restore.hook;
  cpu_->run_layers(cs.data(), pos.data(), rows, tail_h_.data(), prefill, parts.empty() ? nullptr : parts.data(), (int)parts.size());
  for (size_t i = 0; i < n; ++i) tail_pin_[i] = f2bf(tail_h_[i]);   // values are bf16 already: exact
  CUDA_CHECK(cudaMemcpyAsync(hb(), tail_pin_, n * 2, cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));  // tail_pin_ is reused by the next call
  st_.ms_cpu_layers += now_ms() - t0;
}

void GlmEngine::stream_begin(int l, GlmSeq& s, int T) {
  const double t0 = now_ms();
  m_.stream_in(l, stream_);
  cpu::CpuSeq& cs = *s.cpu;
  if (c_.is_kda[l]) {
    const int ki = kda_index_[l];
    CUDA_CHECK(cudaMemcpyAsync(s_conv_.p, cs.conv[ki].data(), s_conv_.n, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(s_state_.p, cs.state[ki].data(), s_state_.n, cudaMemcpyHostToDevice, stream_));
    std::swap(s.conv[ki], s_conv_); std::swap(s.state[ki], s_state_);
  } else {
    const int di = dsa_index_[l];
    const int64_t P0 = s.pos, P = s.pos + T;
    if (s_cap_ < s.cap) {  // address space for the longest sequence (memory is mapped on use)
      CUDA_CHECK(cudaStreamSynchronize(stream_));
      s_c_.reserve((size_t)s.cap * c_.kv_lora * 2); s_kI_.reserve((size_t)s.cap * c_.index_dim * 2); s_gs_.reserve((size_t)s.cap * c_.index_dim * 2);
      s_pool_.reserve((size_t)(s.cap / c_.index_kpool + 1) * c_.index_dim * 2);
      s_cap_ = s.cap;
    }
    const size_t need = s_c_.grow_cost((size_t)P * c_.kv_lora * 2) + s_kI_.grow_cost((size_t)P * c_.index_dim * 2) * 2 +
                        s_pool_.grow_cost((size_t)(P / c_.index_kpool + 1) * c_.index_dim * 2);
    if (need) make_room(need);
    HIVE_CHECK(s_c_.ensure((size_t)P * c_.kv_lora * 2) && s_kI_.ensure((size_t)P * c_.index_dim * 2) && s_gs_.ensure((size_t)P * c_.index_dim * 2) &&
                   s_pool_.ensure((size_t)(P / c_.index_kpool + 1) * c_.index_dim * 2), "GLM stream: no VRAM for the streamed layer's DSA rows");
    // CPU-owned caches and their transient GPU staging retain BF16, independent of kv_fp8_.
    const cpu::CpuSeq::Dsa& d = cs.dsa[di];
    auto up = [&](GrowBuf& g, const std::vector<uint16_t>& v, size_t n) {
      n = std::min(n, v.size());
      if (n) CUDA_CHECK(cudaMemcpyAsync(g.p, v.data(), n * 2, cudaMemcpyHostToDevice, stream_));
    };
    up(s_c_, d.c, (size_t)P0 * c_.kv_lora); up(s_kI_, d.kI, (size_t)P0 * c_.index_dim); up(s_gs_, d.gs, (size_t)P0 * c_.index_dim);
    up(s_pool_, d.pooled, (size_t)(P0 / c_.index_kpool) * c_.index_dim);
    s.dsa[di] = DsaSeqCache{s_c_.as<bf16>(), s_kI_.as<bf16>(), s_gs_.as<bf16>(), s_pool_.as<bf16>(), (int)s.cap};
  }
  st_.ms_stream += now_ms() - t0;
}

void GlmEngine::stream_end(int l, GlmSeq& s, int T) {
  const double t0 = now_ms();
  cpu::CpuSeq& cs = *s.cpu;
  if (c_.is_kda[l]) {
    const int ki = kda_index_[l];
    std::swap(s.conv[ki], s_conv_); std::swap(s.state[ki], s_state_);
    CUDA_CHECK(cudaMemcpyAsync(cs.conv[ki].data(), s_conv_.p, s_conv_.n, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(cs.state[ki].data(), s_state_.p, s_state_.n, cudaMemcpyDeviceToHost, stream_));
  } else {
    const int di = dsa_index_[l];
    const int64_t P0 = s.pos, P = s.pos + T, pool = c_.index_kpool;
    cpu::CpuSeq::Dsa& d = cs.dsa[di];
    if ((int64_t)d.c.size() < P * c_.kv_lora) {  // the CPU engine's row layout (its own growth follows from these sizes)
      d.c.resize((size_t)P * c_.kv_lora); d.kI.resize((size_t)P * c_.index_dim); d.gs.resize((size_t)P * c_.index_dim);
      d.pooled.resize((size_t)(P / pool + 1) * c_.index_dim);
    }
    auto down = [&](std::vector<uint16_t>& v, const GrowBuf& g, size_t a, size_t b) {
      if (b > a) CUDA_CHECK(cudaMemcpyAsync(v.data() + a, g.as<uint16_t>() + a, (b - a) * 2, cudaMemcpyDeviceToHost, stream_));
    };
    down(d.c, s_c_, (size_t)P0 * c_.kv_lora, (size_t)P * c_.kv_lora);
    down(d.kI, s_kI_, (size_t)P0 * c_.index_dim, (size_t)P * c_.index_dim);
    down(d.gs, s_gs_, (size_t)P0 * c_.index_dim, (size_t)P * c_.index_dim);
    down(d.pooled, s_pool_, (size_t)(P0 / pool) * c_.index_dim, (size_t)(P / pool) * c_.index_dim);
    s.dsa[di] = DsaSeqCache{nullptr, nullptr, nullptr, nullptr, (int)s.cap};
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  st_.ms_stream += now_ms() - t0;
}

void GlmEngine::alloc_yield_rows(int rows) {
  if (rows <= hy_rows_) return;
  hy_.alloc((size_t)rows * c_.hc * c_.hidden * 2);
  hy_rows_ = rows;
}

bool GlmEngine::yield_enter(YieldSave& sv) {
  // the paused forward's rows: hall_ (layer-major) → inner forwards take h_ · h_ (chunked) → hy_ · hy_ (a forward already inside a yield whose
  //   outer one holds h_) → none left: skip. A second level inside a layer-major prefill gets hy_ (h_ holds the first inner forward).
  if (hcur_ && hcur_ == hy_.as<bf16>()) return false;
  if (!hcur_ && !hy_.p) return false;
  sv.hcur = hcur_; sv.emb = std::move(emb_over_); sv.emb_base = emb_base_; sv.on = true;
  emb_over_.clear(); emb_base_ = 0;
  hcur_ = sv.hcur ? nullptr : hy_.as<bf16>();
  return true;
}

void GlmEngine::yield_exit(YieldSave& sv) {
  if (!sv.on) return;
  hcur_ = sv.hcur; emb_over_ = std::move(sv.emb); emb_base_ = sv.emb_base; sv.on = false;
}

cudaEvent_t GlmEngine::pf_event() {
  if (pf_ev_free_.empty()) { cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); return e; }
  cudaEvent_t e = pf_ev_free_.back();
  pf_ev_free_.pop_back();
  return e;
}

void GlmEngine::prefill(GlmSeq& s, const int32_t* ids, int T, float* logits_last) {
  if (!pf_prof_) { prefill_body(s, ids, T, logits_last); return; }
  PfFrame fr;
  struct Scope {  // also on an exception: the outer record and the events come back
    GlmEngine& e; PfFrame& fr; PfFrame* prev; GlmExperts::PfMoe* prev_moe;
    ~Scope() {
      e.pf_ = prev; e.ex_.set_prefill_moe(prev_moe);
      for (auto& v : fr.attn) for (auto& [a, b] : v) { e.pf_ev_free_.push_back(a); e.pf_ev_free_.push_back(b); }
      for (auto& [a, b] : fr.mx_deq) { e.pf_ev_free_.push_back(a); e.pf_ev_free_.push_back(b); }
      for (auto& [a, b] : fr.mx_gemm) e.pf_ev_free_.push_back(b);  // a is the matching dequant end event
    }
  } scope{*this, fr, pf_, ex_.prefill_moe()};
  pf_ = &fr; ex_.set_prefill_moe(&fr.moe);
  const int64_t pos0 = s.pos;
  const double t0 = now_ms(), y0 = pf_yield_body_ms;
  prefill_body(s, ids, T, logits_last);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  const double wall = now_ms() - t0, yield = pf_yield_body_ms - y0;
  double attn[2] = {0, 0};
  for (int k = 0; k < 2; ++k)
    for (auto& [a, b] : fr.attn[k]) { float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); attn[k] += ms; }
  const GlmExperts::PfMoe& m = fr.moe;
  const double moe = m.prep + m.gpu + m.join, gb = (double)m.streamed * ex_.record_bytes() / 1e9;
  fprintf(stderr, "[glm-prefill T=%d pos=%lld] wall %.1f · yield %.1f · moe prep %.1f gpu %.1f cpu-join %.1f · attn kda %.1f dsa %.1f · other %.1f ms · "
                  "rows hit %ld cpu %ld · streamed %ld (%.2f GB · %.1f GB/s) · moe layers %ld · layer-major %d · est copy %.2f pass %.3f ms\n",
          T, (long long)pos0, wall, yield, m.prep, m.gpu, m.join, attn[0], attn[1], wall - yield - moe - attn[0] - attn[1], m.hit, m.cpu, m.streamed, gb,
          m.gpu > 0 ? gb / (m.gpu / 1000.0) : 0.0, m.layers, (int)fr.layer_major, ex_.prefill_copy_ms(), ex_.prefill_pass_ms());
  auto elapsed = [](const auto& pairs) {
    double sum = 0;
    for (auto& [a, b] : pairs) { float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, a, b)); sum += ms; }
    return sum;
  };
  fprintf(stderr, "[glm-prefill-mx T=%d pos=%lld] span %d chunk %d tiles %zu weights %.2f GB dequant %.2f gemm %.2f ms scratch %.0f MiB kv-fp8 %d\n",
          T, (long long)pos0, fr.span, max_chunk_, fr.mx_deq.size(), fr.mx_bytes / 1e9, elapsed(fr.mx_deq), elapsed(fr.mx_gemm),
          deq_.n / 1048576.0, int(kv_fp8_));
}

void GlmEngine::prefill_body(GlmSeq& s, const int32_t* ids, int T, float* logits_last) {
  GlmSeq* sp[1] = {&s};
  HIVE_CHECK(s.pos + T <= s.cap, "GLM: sequence capacity exceeded");
  kv_reserve(s, std::min<int64_t>(s.cap, s.pos + T + kKvSlack));  // before any expert-cache slot is lent to the layer-major buffers
  const int span = tiles_ > 1 && T > max_chunk_ ? layer_major_span() : 0;
  if (pf_) pf_->span = span;
  if (tiles_ > 1 && T > max_chunk_ && span < tiles_ * max_chunk_)
    fprintf(stderr, "[glm] layer-major span %d of %d rows (expert cache %d slots, the lent buffers must stay below that)%s\n", span,
            tiles_ * max_chunk_, ex_.n_slots(), span ? "" : " — chunked prefill for this prompt");
  if (span > max_chunk_) {  // layer-major over up to `span` rows per call
    for (int off = 0; off < T; off += span) {
      const int n = std::min(span, T - off);
      emb_base_ = off;
      if (n > max_chunk_) { if (pf_) pf_->layer_major = true; prefill_layer_major(s, ids + off, n, off + n == T ? logits_last : nullptr); }
      else forward(sp, 1, ids + off, n, true, off + n == T ? logits_last : nullptr, false);
    }
    ex_.warm_quota(2048);
    return;
  }
  for (int off = 0; off < T; off += max_chunk_) {
    const int n = std::min(max_chunk_, T - off);
    HIVE_CHECK(s.pos + n <= s.cap, "GLM: sequence capacity exceeded");
    emb_base_ = off;
    forward(sp, 1, ids + off, n, true, off + n == T ? logits_last : nullptr, false);
  }
  ex_.warm_quota(2048);
}

void GlmEngine::decode(GlmSeq* const* seqs, const int32_t* ids, int M, float* logits) {
  if (lend_.on) mtp_note_steps(M);
  for (int m = 0; m < M; ++m) HIVE_CHECK(seqs[m]->pos + 1 <= seqs[m]->cap, "GLM: sequence capacity exceeded");
  for (int m = 0; m < M; ++m) kv_reserve(*seqs[m], std::min<int64_t>(seqs[m]->cap, seqs[m]->pos + 1 + kKvSlack));
  forward(seqs, M, ids, 1, false, logits, true);
  ex_.after_step();
}

}  // namespace hive::glm
