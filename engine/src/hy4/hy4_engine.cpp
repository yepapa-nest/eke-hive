// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash inference engine: prefill (text + images + 3D M-RoPE + Engram + layer yields),
// batched decode (M <= 8), DFly2 draft, verify & rollback.
#include "hive/hy4/hy4_engine.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

#include "hive/hy4/hy4_attn.h"
#include "hive/hy4/hy4_kernels.h"

namespace hive::hy4 {

namespace {
template <class T>
T* alloc_pinned(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMallocHost(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}

inline double prof_now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Hy4Prof {
  bool on = false;
  int steps = 0;
  int rows = 0;
  double engram = 0, ihc = 0, attn_proj = 0, attn_core = 0, indexer = 0;
  double router = 0, shared = 0, experts = 0, post_mlp = 0, head = 0, dfly = 0;

  void reset() {
    steps = rows = 0;
    engram = ihc = attn_proj = attn_core = indexer = 0;
    router = shared = experts = post_mlp = head = dfly = 0;
  }

  void dump(const char* tag, const Hy4Experts& ex) {
    if (!on) return;
    const auto& st = ex.stats();
    const double hit_pct = st.routed ? (100.0 * st.hit / st.routed) : 0.0;
    const double tot = engram + ihc + attn_proj + attn_core + indexer + router + shared + experts + post_mlp + head + dfly;
    fprintf(stderr,
            "[hy4-prof:%s] steps=%d rows=%d tot=%.1fms (%.2fms/step) | "
            "eng=%.1f ihc=%.1f aproj=%.1f acore=%.1f idx=%.1f rtr=%.1f sh=%.1f exp=%.1f(cpu=%.1f) pmlp=%.1f head=%.1f dfly=%.1f | "
            "cache=%d/%d hit=%.1f%% cpu=%llu stream=%llu\n",
            tag, steps, rows, tot, steps > 0 ? tot / steps : tot,
            engram, ihc, attn_proj, attn_core, indexer, router, shared, experts, st.ms_cpu, post_mlp, head, dfly,
            ex.n_resident(), ex.n_slots(), hit_pct, (unsigned long long)st.cpu, (unsigned long long)st.streamed);
  }
};

Hy4Prof& g_prof() {
  static Hy4Prof p = [] {
    Hy4Prof x;
    const char* v = getenv("HIVE_HY4_PROF");
    x.on = v && atoi(v) > 0;
    return x;
  }();
  return p;
}

Hy4KvFmt kv_fmt_from_env() {
  const char* v = getenv("HIVE_HY4_KV_COMPRESS");
  if (!v || !*v || strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "bf16") == 0) return Hy4KvFmt::BF16;
  if (strcmp(v, "fp8") == 0 || strcmp(v, "e4m3") == 0) return Hy4KvFmt::FP8;
  if (strcmp(v, "fp4") == 0 || strcmp(v, "nvfp4") == 0 || strcmp(v, "1") == 0) return Hy4KvFmt::FP4;
  HIVE_CHECK(false, "HIVE_HY4_KV_COMPRESS must be off, fp8, or fp4");
  return Hy4KvFmt::BF16;
}

bool engram_prefetch_on() {
  static const bool on = !(getenv("HIVE_HY4_ENGRAM_PREFETCH") && strcmp(getenv("HIVE_HY4_ENGRAM_PREFETCH"), "0") == 0);
  return on;
}

bool rope_cache_on() {
  static const bool on = !(getenv("HIVE_HY4_ROPE_CACHE") && strcmp(getenv("HIVE_HY4_ROPE_CACHE"), "0") == 0);
  return on;
}

float g_cache_prior() {
  static const float prior = [] {
    const char* v = getenv("HIVE_CACHE_PRIOR");
    const float f = v ? static_cast<float>(atof(v)) : 0.f;
    return f > 0.f ? f : 0.f;
  }();
  return prior;
}

struct ProfTick {
  double* dst = nullptr;
  cudaStream_t st = nullptr;
  double t0 = 0;
  ProfTick(double& d, cudaStream_t s) {
    if (g_prof().on) {
      dst = &d;
      st = s;
      CUDA_CHECK(cudaStreamSynchronize(st));
      t0 = prof_now_ms();
    }
  }
  ~ProfTick() {
    if (dst) {
      CUDA_CHECK(cudaStreamSynchronize(st));
      *dst += prof_now_ms() - t0;
    }
  }
};
}  // namespace

void Hy4Engine::WorkBufs::alloc(int max_rows, const Hy4Config& c) {
  free_host();
  cap = max_rows;
  const int H = c.hidden;
  const int max_heads = std::max(c.sparse_heads, c.swa_heads);  // 64
  const int max_inter = std::max(c.dense_inter, c.moe_inter);   // 13824
  auto up256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

  // Persistent across the whole layer/step
  ids_d.alloc((size_t)cap * sizeof(int32_t));
  pos3d_d.alloc((size_t)cap * 3 * sizeof(int32_t));
  streams_d.alloc((size_t)cap * c.hc_mult * H * 2);
  if (rope_cache_on()) {
    const size_t row_bytes = (size_t)(c.qk_rope / 2) * sizeof(float2);
    rope_swa_d.alloc((size_t)cap * row_bytes);
    rope_sparse_d.alloc((size_t)cap * row_bytes);
    rope_groups_d.alloc((size_t)(cap / c.index_kpool + kBatchMetaStride) * row_bytes);
  }
  for (int s = 0; s < 2; ++s) {
    batch_meta_h[s] = alloc_pinned<BatchMeta>(c.n_layers);
    for (int l = 0; l < c.n_layers; ++l) new (batch_meta_h[s] + l) BatchMeta{};
    CUDA_CHECK(cudaEventCreateWithFlags(&batch_meta_copied[s], cudaEventDisableTiming));
  }
  batch_meta_cur_h = batch_meta_h[0];
  batch_meta_slot = 0;
  batch_meta_d.alloc((size_t)c.n_layers * sizeof(BatchMeta));

  // Fused iHC needs no flat_f32 scratch; keep 32 rows for cuBLAS warmup & unaligned fallback only.
  hc_flat_d.alloc((size_t)std::min(cap, 32) * c.hc_mult * H * sizeof(float));
  hc_mix_d.alloc((size_t)cap * (2 * c.hc_mult) * sizeof(float));
  hc_post_d.alloc((size_t)cap * c.hc_mult * sizeof(float));

  sub_in_d.alloc((size_t)cap * H * 2);
  ln_d.alloc((size_t)cap * H * 2);
  sub_out_d.alloc((size_t)cap * H * 2);
  idx_qslots_d.alloc((size_t)cap * sizeof(int32_t));

  // Mutually-exclusive phase sizing inside one 256B-aligned `phase_arena_d`:
  //   Phase 0 (Pre-L0 embed): emb_d
  const size_t sz_emb = up256((size_t)cap * H * 2);

  //   Phase A (Engram): eng_gathered + eng_normed + eng_keys + eng_val + eng_mask
  const size_t sz_eng_g = up256((size_t)cap * c.engram_size * 2);
  const size_t sz_eng_n = up256((size_t)cap * c.engram_size * 2);
  const size_t sz_eng_k = up256((size_t)c.hc_mult * cap * H * 2);
  const size_t sz_eng_v = up256((size_t)cap * H * 2);
  const size_t sz_eng_m = up256((size_t)cap);
  const size_t phaseA_bytes = sz_eng_g + sz_eng_n + sz_eng_k + sz_eng_v + sz_eng_m;

  //   Phase B (Attention + Indexer):
  //     B1 (live through attention): attn_gate + q_abs + o_lat + q_a + kv_a + kv_c + k_pe
  //     B2 (sub-aliased): (q_nope + q_pe)  <->  (attn_out, live only in compute_o_v after attention)
  //     B3 (sub-aliased): (q_b)            <->  (idx_q + idx_hw + idx_tok_k + idx_topk + idx_cnt)
  const size_t sz_agate = up256((size_t)cap * max_heads * c.v_head * 2);
  const size_t sz_qabs  = up256((size_t)cap * max_heads * c.kv_lora * 2);
  const size_t sz_olat  = up256((size_t)cap * max_heads * c.kv_lora * 2);
  const size_t sz_qa    = up256((size_t)cap * c.q_lora * 2);
  const size_t sz_kva   = up256((size_t)cap * (c.kv_lora + c.qk_rope) * 2);
  const size_t sz_kvc   = up256((size_t)cap * c.kv_lora * 2);
  const size_t sz_kpe   = up256((size_t)cap * c.qk_rope * 2);
  const size_t b1_bytes = sz_agate + sz_qabs + sz_olat + sz_qa + sz_kva + sz_kvc + sz_kpe;

  const size_t sz_qnope = up256((size_t)cap * max_heads * c.qk_nope * 2);
  const size_t sz_qpe   = up256((size_t)cap * max_heads * c.qk_rope * 2);
  const size_t sz_aout  = up256((size_t)cap * max_heads * c.v_head * 2);
  const size_t b2_bytes = std::max(sz_qnope + sz_qpe, sz_aout);

  const size_t sz_qb    = up256((size_t)cap * max_heads * c.qk_head * 2);
  const size_t sz_iq    = up256((size_t)cap * c.index_heads * c.index_dim * 2);
  const size_t sz_ihw   = up256((size_t)cap * c.index_heads * 2);
  const size_t sz_itk   = up256((size_t)cap * c.index_dim * 2);
  const size_t sz_itopk = up256((size_t)cap * c.index_topk * sizeof(int32_t));
  const size_t sz_icnt  = up256((size_t)cap * sizeof(int32_t));
  const size_t b3_bytes = std::max(sz_qb, sz_iq + sz_ihw + sz_itk + sz_itopk + sz_icnt);
  const size_t phaseB_bytes = b1_bytes + b2_bytes + b3_bytes;

  //   Phase C (MLP / MoE): mlp_g + mlp_u + mlp_mid + router_in_f32 + router_logits + topk_ids + topk_w + moe_lat_*
  const size_t sz_mg    = up256((size_t)cap * max_inter * 2);
  const size_t sz_mu    = up256((size_t)cap * max_inter * 2);
  const size_t sz_mm    = up256((size_t)cap * max_inter * 2);
  const size_t sz_rin   = up256((size_t)cap * H * sizeof(float));
  const size_t sz_rlog  = up256((size_t)cap * c.n_routed * sizeof(float));
  const size_t sz_tids  = up256((size_t)cap * c.n_act * sizeof(int32_t));
  const size_t sz_tw    = up256((size_t)cap * c.n_act * sizeof(float));
  const size_t sz_mlin  = up256((size_t)cap * c.moe_hidden * 2);
  const size_t sz_mlf32 = up256((size_t)cap * c.moe_hidden * sizeof(float));
  const size_t sz_mlbf  = up256((size_t)cap * c.moe_hidden * 2);
  const size_t phaseC_bytes = sz_mg + sz_mu + sz_mm + sz_rin + sz_rlog + sz_tids + sz_tw + sz_mlin + sz_mlf32 + sz_mlbf;

  const size_t arena_bytes = std::max({sz_emb, phaseA_bytes, phaseB_bytes, phaseC_bytes});
  phase_arena_d.alloc(arena_bytes);
  uint8_t* base = phase_arena_d.as<uint8_t>();
  auto slice = [&](size_t& cur, size_t n) -> BufView {
    BufView v{base + cur, n};
    cur += n;
    return v;
  };

  // Phase 0
  {
    size_t o = 0;
    emb_d = slice(o, sz_emb);
  }
  // Phase A (Engram)
  {
    size_t o = 0;
    eng_gathered_d = slice(o, sz_eng_g);
    eng_normed_d = slice(o, sz_eng_n);
    eng_keys_d = slice(o, sz_eng_k);
    eng_val_d = slice(o, sz_eng_v);
    eng_mask_d = slice(o, sz_eng_m);
  }
  // Phase B (Attention + Indexer)
  {
    size_t o = 0;
    attn_gate_d = slice(o, sz_agate);
    q_abs_d = slice(o, sz_qabs);
    o_lat_d = slice(o, sz_olat);
    q_a_d = slice(o, sz_qa);
    kv_a_d = slice(o, sz_kva);
    kv_c_d = slice(o, sz_kvc);
    k_pe_d = slice(o, sz_kpe);

    const size_t b2_start = o;
    size_t o2 = b2_start;
    q_nope_d = slice(o2, sz_qnope);
    q_pe_d = slice(o2, sz_qpe);
    size_t o2b = b2_start;
    attn_out_d = slice(o2b, sz_aout);

    const size_t b3_start = b2_start + b2_bytes;
    size_t o3 = b3_start;
    q_b_d = slice(o3, sz_qb);
    size_t o3b = b3_start;
    idx_q_d = slice(o3b, sz_iq);
    idx_hw_d = slice(o3b, sz_ihw);
    idx_tok_k_d = slice(o3b, sz_itk);
    idx_topk_d = slice(o3b, sz_itopk);
    idx_cnt_d = slice(o3b, sz_icnt);
  }
  // Phase C (MLP / MoE)
  {
    size_t o = 0;
    mlp_g_d = slice(o, sz_mg);
    mlp_u_d = slice(o, sz_mu);
    mlp_mid_d = slice(o, sz_mm);
    router_in_f32_d = slice(o, sz_rin);
    router_logits_d = slice(o, sz_rlog);
    topk_ids_d = slice(o, sz_tids);
    topk_w_d = slice(o, sz_tw);
    moe_lat_in_d = slice(o, sz_mlin);
    moe_lat_out_f32_d = slice(o, sz_mlf32);
    moe_lat_out_bf16_d = slice(o, sz_mlbf);
  }

  for (auto& stage : eng_stage) {
    stage.gathered = alloc_pinned<bf16>((size_t)cap * c.engram_size);
    stage.mask = alloc_pinned<uint8_t>((size_t)cap);
    CUDA_CHECK(cudaEventCreateWithFlags(&stage.copied, cudaEventDisableTiming));
  }
  if (!c.engram_layer_ids.empty()) {
    const size_t n_eng = c.engram_layer_ids.size();
    eng_all_gathered_d.alloc(n_eng * kBatchMetaStride * c.engram_size * sizeof(bf16));
    eng_all_mask_d.alloc(n_eng * kBatchMetaStride);
    eng_all_gathered_h = alloc_pinned<bf16>(n_eng * kBatchMetaStride * c.engram_size);
    eng_all_mask_h = alloc_pinned<uint8_t>(n_eng * kBatchMetaStride);
    CUDA_CHECK(cudaEventCreateWithFlags(&eng_all_copied, cudaEventDisableTiming));
    eng_t_slab_d.alloc(3 * (size_t)kBatchMetaStride * sizeof(int32_t));
    for (int s = 0; s < 2; ++s) {
      eng_t_slab_h[s] = alloc_pinned<int32_t>(3 * (size_t)kBatchMetaStride);
      CUDA_CHECK(cudaEventCreateWithFlags(&eng_t_copied[s], cudaEventDisableTiming));
    }
    eng_t_slot = 0;
  }
  topk_ids_h = alloc_pinned<int32_t>((size_t)cap * c.n_act);
  topk_w_h = alloc_pinned<float>((size_t)cap * c.n_act);
  moe_lat_in_h = alloc_pinned<bf16>((size_t)std::min(cap, kBatchMetaStride) * c.moe_hidden);
  pos3d_h = alloc_pinned<int32_t>((size_t)cap * 3);
  ids_h = alloc_pinned<int32_t>((size_t)cap);
  idx_qslots_h = alloc_pinned<int32_t>((size_t)cap);
}

void Hy4Engine::WorkBufs::free_host() {
  if (eng_future.valid()) eng_future.wait();
  for (auto& stage : eng_stage) {
    if (stage.copied) {
      cudaEventSynchronize(stage.copied);
      cudaEventDestroy(stage.copied);
    }
    if (stage.gathered) cudaFreeHost(stage.gathered);
    if (stage.mask) cudaFreeHost(stage.mask);
    stage = {};
  }
  if (eng_all_copied) {
    cudaEventSynchronize(eng_all_copied);
    cudaEventDestroy(eng_all_copied);
    eng_all_copied = nullptr;
  }
  if (eng_all_gathered_h) cudaFreeHost(eng_all_gathered_h);
  if (eng_all_mask_h) cudaFreeHost(eng_all_mask_h);
  eng_all_gathered_h = nullptr;
  eng_all_mask_h = nullptr;
  for (int s = 0; s < 2; ++s) {
    if (eng_t_copied[s]) {
      cudaEventSynchronize(eng_t_copied[s]);
      cudaEventDestroy(eng_t_copied[s]);
      eng_t_copied[s] = nullptr;
    }
    if (eng_t_slab_h[s]) {
      cudaFreeHost(eng_t_slab_h[s]);
      eng_t_slab_h[s] = nullptr;
    }
  }
  for (int s = 0; s < 2; ++s) {
    if (batch_meta_copied[s]) {
      cudaEventSynchronize(batch_meta_copied[s]);
      cudaEventDestroy(batch_meta_copied[s]);
      batch_meta_copied[s] = nullptr;
    }
    if (batch_meta_h[s]) {
      cudaFreeHost(batch_meta_h[s]);
      batch_meta_h[s] = nullptr;
    }
  }
  batch_meta_cur_h = nullptr;
  for (void* p : {(void*)topk_ids_h, (void*)topk_w_h, (void*)moe_lat_in_h,
                  (void*)pos3d_h, (void*)ids_h, (void*)idx_qslots_h}) {
    if (p) cudaFreeHost(p);
  }
  topk_ids_h = nullptr;
  topk_w_h = nullptr;
  moe_lat_in_h = nullptr;
  pos3d_h = nullptr;
  ids_h = nullptr;
  idx_qslots_h = nullptr;
}

Hy4Engine::Hy4Engine(Hy4Model& model, Hy4Experts& experts, int max_chunk)
    : kv_fmt_(kv_fmt_from_env()), model_(model), experts_(experts), max_chunk_(std::max(max_chunk, 64)) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&eng_uva_st_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&eng_uva_start_, cudaEventDisableTiming));
  for (int i = 0; i < kMaxEngramEvents; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&eng_uva_done_[i], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&router_ready_ev_, cudaEventDisableTiming));
  blas_ = std::make_unique<Blas>(st_);
  const Hy4Config& c = model_.cfg();

  // Phase-aliased WorkBufs fit 8192 rows in ~2.1 GiB (vs ~1.85 GiB unaliased at 4096), cutting prefill PCIe chunks ~45%.
  int cap_limit = 8192;
  if (const char* wc = getenv("HIVE_HY4_WORK_CAP")) {
    const int v = atoi(wc);
    if (v >= 64) cap_limit = v;
  }
  if (const char* v = getenv("HIVE_HY4_PREFILL_TILES")) tiles_ = std::clamp(atoi(v), 1, 8);
  const int work_cap = std::min(max_chunk_, cap_limit);
  max_chunk_ = work_cap;
  main_w_.alloc(work_cap, c);
  experts_.prepare_mxfp4(work_cap, st_);

  // Largest FP8 weight matrix to dequantize during prefill: SWA linear_gate / o_proj = 16384 * 3072 * 2 = 96 MiB;
  // 136 MiB also covers native SM120 FP8 activation + group-128 scale staging for M=8192, K=16384 (132 MiB) without realloc.
  const size_t max_fp8_bf16 = (size_t)std::max(c.swa_heads * c.v_head, c.swa_heads * c.qk_head) * c.hidden * 2;
  dequant_tmp_.alloc(std::max<size_t>(max_fp8_bf16, 136ull << 20));

  layer_to_dfly_slot_.assign(c.n_layers, -1);
  sparse_layers_.clear();
  for (int l = 0; l < c.n_layers; ++l) {
    if (!model_.layer(l).attn.is_swa) sparse_layers_.push_back(l);
  }
  dec_graph_seg_stride_ = static_cast<int>(sparse_layers_.size()) + 1;
  dec_graphs_.assign(static_cast<size_t>(2 * dec_graph_seg_stride_) * (kBatchMetaStride + 1) * 2u, DecGraphEntry{});
  active_dec_graphs_.reserve(256);
  last_vb_seqs_.reserve(kBatchMetaStride);
  last_vb_row0_.reserve(kBatchMetaStride);
  last_vb_ms_.reserve(kBatchMetaStride);
  verify_h_d_.alloc((size_t)kBatchMetaStride * c.hidden * 2);
  if (model_.has_dfly()) {
    dfly_ = std::make_unique<Hy4Dfly>(model_, kv_fmt_);
    verify_topk_d_.resize(c.dfly_layers);
    for (int i = 0; i < (int)c.dfly_target_layers.size(); ++i) {
      const int tl = c.dfly_target_layers[i];
      if (tl >= 0 && tl < c.n_layers) layer_to_dfly_slot_[tl] = i;
      verify_topk_d_[i].alloc((size_t)kBatchMetaStride * c.index_topk * sizeof(int32_t));
    }
  }
  ensure_logits_buf(kBatchMetaStride);

  // Warm up cuBLAS modules once at engine startup so the first prompt never pays lazy JIT/module load latency.
  blas_->gemm_bf16(main_w_.emb_d.as<bf16>(), main_w_.ln_d.as<bf16>(), main_w_.sub_out_d.as<bf16>(), 16, 16, 16);
  blas_->gemm_bf16_acc(main_w_.emb_d.as<bf16>(), main_w_.ln_d.as<bf16>(), main_w_.sub_out_d.as<bf16>(), 16, 16, 16);
  blas_->gemm_bf16_f32out(main_w_.emb_d.as<bf16>(), main_w_.ln_d.as<bf16>(), logits_d_.as<float>(), 16, 16, 16);
  blas_->gemm_bf16_batched(main_w_.q_abs_d.as<bf16>(), 256, main_w_.q_nope_d.as<bf16>(), 256, main_w_.o_lat_d.as<bf16>(), 256, 16, 16, 16, 2);
  blas_->gemm_bf16_nn_batched(main_w_.q_nope_d.as<bf16>(), 256, main_w_.q_abs_d.as<bf16>(), 256, main_w_.o_lat_d.as<bf16>(), 256, 16, 16, 16, 2);
  blas_->gemm_f32(main_w_.router_in_f32_d.as<float>(), main_w_.hc_flat_d.as<float>(), main_w_.router_logits_d.as<float>(), 16, 16, 16);
  CUDA_CHECK(cudaStreamSynchronize(st_));
}

Hy4Engine::~Hy4Engine() {
  if (st_) cudaStreamSynchronize(st_);
  if (eng_uva_st_) cudaStreamSynchronize(eng_uva_st_);
  invalidate_dec_graphs();
  if (panel_ids_h_) cudaFreeHost(panel_ids_h_);
  if (panel_w_h_) cudaFreeHost(panel_w_h_);
  for (int i = 0; i < kMaxEngramEvents; ++i) {
    if (eng_uva_done_[i]) cudaEventDestroy(eng_uva_done_[i]);
  }
  if (eng_uva_start_) cudaEventDestroy(eng_uva_start_);
  if (eng_uva_st_) cudaStreamDestroy(eng_uva_st_);
  if (router_ready_ev_) cudaEventDestroy(router_ready_ev_);
  if (st_) cudaStreamDestroy(st_);
}

bool Hy4Engine::reclaim_vram(size_t need_bytes) {
  CUDA_CHECK(cudaStreamSynchronize(st_));
  if (kv_reclaim_ && kv_reclaim_()) return true;
  if (experts_.shrink_cache(need_bytes + (64ull << 20)) > 0) return true;
  return false;
}

void Hy4Engine::alloc_dev(DevBuf& buf, size_t bytes) {
  for (;;) {
    try {
      buf.alloc(bytes);
      return;
    } catch (const DeviceOutOfMemory&) {
      if (reclaim_vram(bytes)) continue;
      throw;
    }
  }
}

void Hy4Engine::alloc_yield_rows(int cap) {
  const int rows = std::min(std::max(cap, 16), max_chunk_);
  for (;;) {
    try {
      yield_w_.alloc(rows, model_.cfg());
      return;
    } catch (const DeviceOutOfMemory&) {
      if (reclaim_vram((128ull << 20))) continue;
      throw;
    }
  }
}

void Hy4Engine::yield_enter() {
  HIVE_CHECK(!in_yield_ && yield_w_.cap > 0, "Hy4Engine::yield_enter invalid state");
  in_yield_ = true;
}

void Hy4Engine::yield_leave() {
  HIVE_CHECK(in_yield_, "Hy4Engine::yield_leave invalid state");
  in_yield_ = false;
}

void Hy4Engine::ensure_logits_buf(int rows) {
  if ((size_t)rows <= logits_cap_rows_) return;
  alloc_dev(logits_d_, (size_t)rows * model_.cfg().vocab * sizeof(float));
  logits_cap_rows_ = (size_t)rows;
}

int Hy4Engine::ensure_idx_scores(WorkBufs& W, int M, int num_groups) {
  const int slice_m = hy4_idx_score_slice_rows(M, num_groups);
  const size_t need = (size_t)slice_m * std::max(1, num_groups) * sizeof(float);
  if (need > W.idx_scores_cap) {
    W.idx_scores_cap = 0;  // DevBuf::alloc releases the old allocation even if growth fails.
    alloc_dev(W.idx_scores_d, need);
    W.idx_scores_cap = need;
  }
  return slice_m;
}

void Hy4Engine::indexer_score_select(WorkBufs& W, const void* groups, const int32_t* slots,
                                    int row0, int M, int num_groups) {
  const Hy4Config& c = model_.cfg();
  const int slice_m = ensure_idx_scores(W, M, num_groups);
  for (int m0 = 0; m0 < M; m0 += slice_m) {
    const size_t r = (size_t)row0 + m0;
    hy4_indexer_score_select(W.idx_q_d.as<bf16>() + r * c.index_heads * c.index_dim,
                             W.idx_hw_d.as<bf16>() + r * c.index_heads, groups, slots + m0,
                             std::min(slice_m, M - m0), num_groups, c.index_group_topk, c.index_topk,
                             W.idx_scores_d.as<float>(), W.idx_topk_d.as<int32_t>() + r * c.index_topk,
                             W.idx_cnt_d.as<int32_t>() + r, st_, kv_fmt_);
  }
}

void Hy4Engine::init_seq(Hy4Seq& seq, int64_t max_ctx) {
  // Kernel token positions are int32; byte arithmetic is size_t throughout.
  HIVE_CHECK(max_ctx > 0 && max_ctx <= INT_MAX - kKvSlack, "Hy4 context exceeds int32 token positions");
  const Hy4Config& c = model_.cfg();
  HIVE_CHECK(c.kv_lora == 512 && c.qk_rope == 64 && c.index_dim == 128 && c.index_kpool == 4, "Unsupported Hy4 KV geometry");
  seq.kv_fmt = kv_fmt_;
  seq.pos = 0;
  seq.cap = max_ctx;
  seq.kv_mapped = 0;
  seq.rope_delta = 0;
  seq.tokens.clear();
  seq.pos_3d_h.clear();
  seq.h_last_valid = false;
  seq.dfly_topk_pos = -1;
  seq.mtp_written = 0;
  std::fill(std::begin(seq.dfly_last_topk_n), std::end(seq.dfly_last_topk_n), 0);

  // Reserve growable VAs for 3D positions & 12 sparse layers
  seq.pos_3d_d.reserve((size_t)max_ctx * 3 * sizeof(int32_t));
  seq.sp_kv_c.resize(c.n_sparse);
  seq.sp_k_pe.resize(c.n_sparse);
  seq.sp_idx_tok.resize(c.n_sparse);
  seq.sp_idx_grp.resize(c.n_sparse);
  seq.sp_grp_done.assign(c.n_sparse, 0);
  const int64_t max_groups = (max_ctx + c.index_kpool - 1) / c.index_kpool;
  for (int si = 0; si < c.n_sparse; ++si) {
    seq.sp_kv_c[si].reserve((size_t)max_ctx * hy4_kv_c_row_bytes(kv_fmt_));
    seq.sp_k_pe[si].reserve((size_t)max_ctx * c.qk_rope * 2);
    alloc_dev(seq.sp_idx_tok[si], (size_t)Hy4Seq::kIdxTokRing * c.index_dim * sizeof(bf16));
    seq.sp_idx_grp[si].reserve((size_t)max_groups * hy4_idx_grp_row_bytes(kv_fmt_));
  }

  // Fixed rollback-safe SWA ring buffers (528 slots x 30 layers ≈ 18.3 MiB)
  seq.swa_kv_c.resize(c.n_swa);
  seq.swa_k_pe.resize(c.n_swa);
  for (int wi = 0; wi < c.n_swa; ++wi) {
    alloc_dev(seq.swa_kv_c[wi], (size_t)Hy4Seq::kSwaRing * c.kv_lora * 2);
    alloc_dev(seq.swa_k_pe[wi], (size_t)Hy4Seq::kSwaRing * c.qk_rope * 2);
  }

  // DFly2 per-sequence buffers (tiny: 6 KiB h_last + 40 KiB topk)
  if (model_.has_dfly()) {
    alloc_dev(seq.h_last, (size_t)c.hidden * 2);
    seq.dfly_last_topk.resize(c.dfly_layers);
    for (int i = 0; i < c.dfly_layers; ++i) {
      alloc_dev(seq.dfly_last_topk[i], (size_t)c.index_topk * sizeof(int32_t));
    }
  }

  kv_reserve(seq, std::min<int64_t>(max_ctx, kKvBase));
}

void Hy4Engine::kv_reserve(Hy4Seq& seq, int64_t need_pos) {
  HIVE_CHECK(seq.kv_fmt == kv_fmt_, "Hy4 sequence KV format mismatch");
  if (need_pos <= seq.kv_mapped) return;
  HIVE_CHECK(need_pos <= seq.cap, "Hy4Engine::kv_reserve exceeds max_ctx");
  const Hy4Config& c = model_.cfg();
  int64_t target = std::min<int64_t>(seq.cap, ((need_pos + kKvStep - 1) / kKvStep) * kKvStep);
  const int64_t target_groups = (target + c.index_kpool - 1) / c.index_kpool;

  auto total_cost = [&]() -> size_t {
    size_t cost = seq.pos_3d_d.grow_cost((size_t)target * 3 * sizeof(int32_t));
    for (int si = 0; si < c.n_sparse; ++si) {
      cost += seq.sp_kv_c[si].grow_cost((size_t)target * hy4_kv_c_row_bytes(kv_fmt_));
      cost += seq.sp_k_pe[si].grow_cost((size_t)target * c.qk_rope * 2);
      cost += seq.sp_idx_grp[si].grow_cost((size_t)target_groups * hy4_idx_grp_row_bytes(kv_fmt_));
    }
    return cost;
  };
  auto try_ensure = [&]() -> bool {
    if (!seq.pos_3d_d.ensure((size_t)target * 3 * sizeof(int32_t))) return false;
    for (int si = 0; si < c.n_sparse; ++si) {
      if (!seq.sp_kv_c[si].ensure((size_t)target * hy4_kv_c_row_bytes(kv_fmt_))) return false;
      if (!seq.sp_k_pe[si].ensure((size_t)target * c.qk_rope * 2)) return false;
      if (!seq.sp_idx_grp[si].ensure((size_t)target_groups * hy4_idx_grp_row_bytes(kv_fmt_))) return false;
    }
    return true;
  };

  if (!try_ensure()) {
    CUDA_CHECK(cudaStreamSynchronize(st_));
    while (!try_ensure()) {
      if (kv_reclaim_ && kv_reclaim_()) continue;
      const size_t need_bytes = total_cost() + (64ull << 20);
      if (experts_.shrink_cache(need_bytes) > 0) continue;
      throw DeviceOutOfMemory("Hy4Engine::kv_reserve out of VRAM", cudaErrorMemoryAllocation);
    }
  }
  seq.kv_mapped = target;
}

void Hy4Engine::reset_seq(Hy4Seq& seq) {
  CUDA_CHECK(cudaStreamSynchronize(st_));
  const Hy4Config& c = model_.cfg();
  seq.pos = 0;
  seq.rope_delta = 0;
  seq.tokens.clear();
  seq.pos_3d_h.clear();
  seq.image_stamps.clear();
  std::fill(seq.sp_grp_done.begin(), seq.sp_grp_done.end(), 0);
  seq.h_last_valid = false;
  seq.dfly_topk_pos = -1;
  seq.mtp_written = 0;
  std::fill(std::begin(seq.dfly_last_topk_n), std::end(seq.dfly_last_topk_n), 0);

  if (seq.kv_mapped > kKvBase) {
    const int64_t base = std::min<int64_t>(seq.cap, kKvBase);
    const int64_t base_groups = (base + c.index_kpool - 1) / c.index_kpool;
    seq.pos_3d_d.trim((size_t)base * 3 * sizeof(int32_t));
    for (int si = 0; si < c.n_sparse; ++si) {
      seq.sp_kv_c[si].trim((size_t)base * hy4_kv_c_row_bytes(kv_fmt_));
      seq.sp_k_pe[si].trim((size_t)base * c.qk_rope * 2);
      seq.sp_idx_grp[si].trim((size_t)base_groups * hy4_idx_grp_row_bytes(kv_fmt_));
    }
    seq.kv_mapped = base;
    const size_t reserve = getenv("HIVE_CACHE_RESERVE_MB") ? (size_t)std::max(0, atoi(getenv("HIVE_CACHE_RESERVE_MB"))) << 20 : (3000ull << 20);
    experts_.regrow_cache(reserve);
  }
}

bool Hy4Engine::rewind(Hy4Seq& seq, int64_t target_pos) {
  if (target_pos < 0 || target_pos > seq.pos) return false;
  if (target_pos == seq.pos) return true;
  const Hy4Config& c = model_.cfg();
  // Text-only rewind (rope_delta == 0) when SWA ring & indexer tail still hold all history intact.
  // Note: seq.image_stamps tracks saved/loaded SeqImage stamps (not vision images); forget stamps above target_pos on rewind.
  if (seq.rope_delta != 0) return false;
  const int64_t back = seq.pos - target_pos;
  const bool swa_ok = (seq.pos <= Hy4Seq::kSwaRing) || (back <= Hy4Seq::kSwaRing - c.sliding_window);
  const bool idx_ok = (seq.pos <= Hy4Seq::kIdxTokRing) || (back <= Hy4Seq::kIdxTokRing - c.index_kpool) ||
                      (target_pos % c.index_kpool == 0);
  if (!swa_ok || !idx_ok) return false;
  CUDA_CHECK(cudaStreamSynchronize(st_));
  seq.forget_images_above(target_pos);
  seq.pos = target_pos;
  seq.tokens.resize((size_t)target_pos);
  seq.pos_3d_h.resize((size_t)target_pos);
  for (int si = 0; si < c.n_sparse; ++si) {
    seq.sp_grp_done[si] = std::min<int64_t>(seq.sp_grp_done[si], target_pos / c.index_kpool);
  }
  seq.h_last_valid = false;
  seq.dfly_topk_pos = -1;
  std::fill(std::begin(seq.dfly_last_topk_n), std::end(seq.dfly_last_topk_n), 0);
  return true;
}

size_t Hy4Engine::seq_vram_bytes(const Hy4Seq& seq) const {
  size_t b = seq.pos_3d_d.mapped;
  for (const auto& g : seq.sp_kv_c) b += g.mapped;
  for (const auto& g : seq.sp_k_pe) b += g.mapped;
  for (const auto& g : seq.sp_idx_tok) b += g.n;
  for (const auto& g : seq.sp_idx_grp) b += g.mapped;
  for (const auto& g : seq.swa_kv_c) b += g.n;
  for (const auto& g : seq.swa_k_pe) b += g.n;
  b += seq.h_last.n;
  for (const auto& g : seq.dfly_last_topk) b += g.n;
  return b;
}

void Hy4Engine::compute_q_abs(const bf16* q_b, int M, int n_heads, const bf16* w_uk,
                              bf16* q_nope, bf16* q_pe, bf16* q_abs) {
  if (M == 1) {
    hy4_q_abs_gemv(q_b, w_uk, M, n_heads, q_pe, q_abs, st_);
    return;
  }
  const Hy4Config& c = model_.cfg();
  static const bool zero_trans = !(getenv("HIVE_HY4_ZERO_TRANSPOSE") && strcmp(getenv("HIVE_HY4_ZERO_TRANSPOSE"), "0") == 0);
  if (zero_trans && c.qk_nope == 192 && c.qk_rope == 64) {
    // Zero-transpose absorbed Q projection: extract only q_pe [M, H, 64] and compute q_abs [M, H, 512]
    // directly from strided q_b [M, H, 256] (eliminates q_nope copy + q_abs hm->mh transpose!).
    hy4_extract_q_pe(q_b, M, n_heads, q_pe, st_);
    const int q_head = c.qk_nope + c.qk_rope;
    blas_->gemm_bf16_nn_batched_ld(q_b, n_heads * q_head, q_head,
                                   w_uk, c.kv_lora, (long)c.qk_nope * c.kv_lora,
                                   q_abs, n_heads * c.kv_lora, c.kv_lora,
                                   M, c.kv_lora, c.qk_nope, n_heads);
    return;
  }
  // Fallback: q_b [M, H, 256] -> q_nope_hm [H, M, 192] + q_pe_mh [M, H, 64]
  hy4_split_q_b(q_b, M, n_heads, q_nope, q_pe, st_);
  WorkBufs& W = wb();
  blas_->gemm_bf16_nn_batched(q_nope, (long)M * c.qk_nope, w_uk, (long)c.qk_nope * c.kv_lora,
                              W.o_lat_d.as<bf16>(), (long)M * c.kv_lora, M, c.kv_lora, c.qk_nope, n_heads);
  hy4_transpose_hm_to_mh(W.o_lat_d.as<bf16>(), q_abs, n_heads, M, c.kv_lora, st_);
}

void Hy4Engine::compute_o_v(const bf16* o_lat, int M, int n_heads, const bf16* w_uv, bf16* attn_out) {
  const Hy4Config& c = model_.cfg();
  // When M == 1, [1, H, D] == [H, 1, D] in memory: skip both transposes!
  if (M == 1) {
    blas_->gemm_bf16_batched(o_lat, c.kv_lora, w_uv, (long)c.v_head * c.kv_lora,
                             attn_out, c.v_head, 1, c.v_head, c.kv_lora, n_heads);
    return;
  }
  static const bool zero_trans = !(getenv("HIVE_HY4_ZERO_TRANSPOSE") && strcmp(getenv("HIVE_HY4_ZERO_TRANSPOSE"), "0") == 0);
  if (zero_trans) {
    // Zero-transpose absorbed O projection: strided batched GEMM directly [M, H, 512] -> [M, H, 256]
    // (eliminates both mh->hm and hm->mh full-tensor transposes!).
    blas_->gemm_bf16_batched_ld(o_lat, n_heads * c.kv_lora, c.kv_lora,
                                w_uv, c.kv_lora, (long)c.v_head * c.kv_lora,
                                attn_out, n_heads * c.v_head, c.v_head,
                                M, c.v_head, c.kv_lora, n_heads);
    return;
  }
  WorkBufs& W = wb();
  // o_lat [M, H, 512] -> q_abs_d [H, M, 512] -> o_v_hm [H, M, 256] (temp in q_b_d) -> attn_out [M, H, 256]
  hy4_transpose_mh_to_hm(o_lat, W.q_abs_d.as<bf16>(), M, n_heads, c.kv_lora, st_);
  blas_->gemm_bf16_batched(W.q_abs_d.as<bf16>(), (long)M * c.kv_lora, w_uv, (long)c.v_head * c.kv_lora,
                           W.q_b_d.as<bf16>(), (long)M * c.v_head, M, c.v_head, c.kv_lora, n_heads);
  hy4_transpose_hm_to_mh(W.q_b_d.as<bf16>(), attn_out, n_heads, M, c.v_head, st_);
}

void Hy4Engine::prepare_rope(WorkBufs& W, int rows, Hy4Seq* const* seqs, int n_seqs,
                              const int* pos0, const int* counts) {
  if (!rope_cache_on()) return;
  HIVE_CHECK(n_seqs >= 0 && n_seqs <= kBatchMetaStride, "Hy4Engine::prepare_rope n_seqs out of range");
  const auto& c = model_.cfg();
  const int half = c.qk_rope / 2;
  hy4_mrope_coefficients(W.pos3d_d.as<int32_t>(), rows, 3, c.swa_rope_theta,
                         c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], W.rope_swa_d.as<float2>(), st_);
  hy4_mrope_coefficients(W.pos3d_d.as<int32_t>(), rows, 3, c.sparse_rope_theta,
                         c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], W.rope_sparse_d.as<float2>(), st_);
  int off = 0;
  for (int s = 0; s < n_seqs; ++s) {
    const auto& seq = *seqs[s];
    const int g0 = (int)*std::min_element(seq.sp_grp_done.begin(), seq.sp_grp_done.end());
    const int end = (pos0[s] + counts[s]) / c.index_kpool;
    W.rope_group0[s] = g0;
    W.rope_group_off[s] = off;
    HIVE_CHECK(end >= g0 && (size_t)(off + end - g0) * half * sizeof(float2) <= W.rope_groups_d.n,
               "Hy4 pooled RoPE workspace exceeded");
    // Read the sequence history: g0*4 can precede this chunk, including an image position.
    hy4_mrope_coefficients(seq.pos_3d_d.as<int32_t>() + (size_t)g0 * c.index_kpool * 3,
                           end - g0, c.index_kpool * 3, c.sparse_rope_theta,
                           c.mrope_section[0], c.mrope_section[1], c.mrope_section[2],
                           W.rope_groups_d.as<float2>() + (size_t)off * half, st_);
    off += end - g0;
  }
}

void Hy4Engine::prepare_batch_meta(WorkBufs& W, Hy4Seq* const* rows, int n_rows, const int32_t* pos) {
  HIVE_CHECK(n_rows >= 0 && n_rows <= kBatchMetaStride, "Hy4Engine::prepare_batch_meta n_rows out of range");
  const auto& c = model_.cfg();
  const int slot = W.batch_meta_slot;
  W.batch_meta_slot ^= 1;
  CUDA_CHECK(cudaEventSynchronize(W.batch_meta_copied[slot]));
  BatchMeta* cur_h = W.batch_meta_h[slot];
  W.batch_meta_cur_h = cur_h;
  for (int l = 0; l < c.n_layers; ++l) {
    auto& meta = cur_h[l];
    const bool swa = model_.layer(l).attn.is_swa;
    if (swa) {
      const int wi = c.swa_idx[l];
      for (int r = 0; r < n_rows; ++r) {
        auto& seq = *rows[r];
        meta.kv_c[r] = seq.swa_kv_c[wi].p;
        meta.k_pe[r] = seq.swa_k_pe[wi].as<bf16>();
        meta.pos[r] = pos[r];
        meta.topk_used[r] = 0;
      }
    } else {
      const int si = c.sparse_idx[l];
      for (int r = 0; r < n_rows; ++r) {
        auto& seq = *rows[r];
        meta.kv_c[r] = seq.sp_kv_c[si].p;
        meta.k_pe[r] = seq.sp_k_pe[si].as<bf16>();
        meta.pos[r] = pos[r];
        meta.topk_used[r] = static_cast<uint8_t>(pos[r] + 1 > c.index_topk);
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(W.batch_meta_d.p, cur_h, (size_t)c.n_layers * sizeof(BatchMeta), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaEventRecord(W.batch_meta_copied[slot], st_));
}

void Hy4Engine::gather_engram(WorkBufs& W, int ei, int M, const int32_t* t0,
                                const int32_t* t1, const int32_t* t2, int slot) {
  const auto& c = model_.cfg();
  const auto& ew = model_.engram(ei);
  const int hd = ew.hash.head_dim;
  auto& stage = W.eng_stage[slot];
  auto worker = [&](int m0, int m1) {
    for (int m = m0; m < m1; ++m) {
      int64_t idx[16];
      const bool valid = compute_engram_row_indices(ew.hash, t0[m], t1[m], t2[m], idx);
      stage.mask[m] = valid ? 1 : 0;
      bf16* dst = stage.gathered + (size_t)m * c.engram_size;
      if (!valid) std::memset(dst, 0, (size_t)c.engram_size * sizeof(bf16));
      else for (int h = 0; h < 16; ++h)
        std::memcpy(dst + (size_t)h * hd, ew.host_table + (size_t)idx[h] * hd, (size_t)hd * sizeof(bf16));
    }
  };
  if (M >= 256) {
    const int nt = std::min(16, (M + 63) / 64);
    std::vector<std::thread> ths;
    ths.reserve((size_t)nt);
    for (int t = 0; t < nt; ++t) {
      const int m0 = (M * t) / nt;
      const int m1 = (M * (t + 1)) / nt;
      ths.emplace_back(worker, m0, m1);
    }
    for (auto& th : ths) th.join();
  } else {
    worker(0, M);
  }
}

void Hy4Engine::prefetch_engram(WorkBufs& W, int ei, int rows) {
  // One gather worker per active workspace, at most one Engram layer ahead.
  // Wait on the submitting thread so the worker never needs a CUDA context.
  CUDA_CHECK(cudaEventSynchronize(W.eng_stage[ei % 2].copied));
  W.eng_future = std::async(std::launch::async, [this, &W, ei, rows] {
    gather_engram(W, ei, rows, W.eng_history[0].data(), W.eng_history[1].data(), W.eng_history[2].data(), ei % 2);
  });
}

void Hy4Engine::start_engram(WorkBufs& W, int rows, const std::vector<int32_t>& t0,
                              const std::vector<int32_t>& t1, const std::vector<int32_t>& t2) {
  if (W.eng_future.valid()) W.eng_future.get();
  // Tiny decode/verify gathers cost less than waking a worker. Look ahead only
  // for prefill-sized chunks, with one worker and two protected staging slots.
  W.eng_prefetch_active = engram_prefetch_on() && rows >= 64 && !model_.cfg().engram_layer_ids.empty();
  if (!W.eng_prefetch_active) return;
  W.eng_history = {t0, t1, t2};
  prefetch_engram(W, 0, rows);
}

void Hy4Engine::run_engram_layer(int ei, int M, const int32_t* t0, const int32_t* t1, const int32_t* t2, WorkBufs& W) {
  ProfTick pt(g_prof().engram, st_);
  const Hy4Config& c = model_.cfg();
  const Hy4EngramLayerWeights& ew = model_.engram(ei);
  const int H = c.hidden;
  auto& stage = W.eng_stage[W.eng_prefetch_active ? ei % 2 : 0];
  if (W.eng_prefetch_active) W.eng_future.get();
  else {
    CUDA_CHECK(cudaEventSynchronize(stage.copied));
    gather_engram(W, ei, M, t0, t1, t2, 0);
  }
  CUDA_CHECK(cudaMemcpyAsync(W.eng_gathered_d.p, stage.gathered, (size_t)M * c.engram_size * sizeof(bf16), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.eng_mask_d.p, stage.mask, (size_t)M, cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaEventRecord(stage.copied, st_));
  if (W.eng_prefetch_active && ei + 1 < (int)c.engram_layer_ids.size()) prefetch_engram(W, ei + 1, M);

  // Per-head RMSNorm (eps = FLT_EPSILON) -> [M, 1536]
  hy4_engram_per_head_norm(W.eng_gathered_d.as<bf16>(), ew.per_head_norms.as<bf16>(), W.eng_normed_d.as<bf16>(), M, st_);

  // Fused Value + 4 Key projections (+ biases): [M, 1536] -> [M, 3072] + [4, M, 3072]
  if (c.hc_mult == 4) {
    hy4_engram_kv_proj(W.eng_normed_d.as<bf16>(), ew, W.eng_val_d.as<bf16>(), W.eng_keys_d.as<bf16>(),
                       M, H, c.engram_size, *blas_, st_);
  } else {
    hy4_bf16_gemv(W.eng_normed_d.as<bf16>(), ew.value_proj_w.as<bf16>(), W.eng_val_d.as<bf16>(), M, H, c.engram_size,
                  *blas_, st_, ew.value_proj_b.as<bf16>());
    for (int s = 0; s < c.hc_mult; ++s) {
      bf16* ks = W.eng_keys_d.as<bf16>() + (size_t)s * M * H;
      const bf16* kw = ew.key_proj_w.as<bf16>() + (size_t)s * H * c.engram_size;
      const bf16* kb = ew.key_proj_b.as<bf16>() + (size_t)s * H;
      hy4_bf16_gemv(W.eng_normed_d.as<bf16>(), kw, ks, M, H, c.engram_size, *blas_, st_, kb);
    }
  }

  // Gate + unified_rmsnorm + masked add to streams_d [M, 4, H]
  hy4_engram_gate_add(W.streams(), W.eng_keys_d.as<bf16>(), W.eng_val_d.as<bf16>(),
                      ew, W.eng_mask_d.as<uint8_t>(), M, H, st_);
}

void Hy4Engine::prepare_engram_batch(WorkBufs& W, int rows, const int32_t* t0, const int32_t* t1, const int32_t* t2) {
  const auto& c = model_.cfg();
  const int n_eng = (int)c.engram_layer_ids.size();
  if (n_eng == 0 || rows <= 0) return;
  HIVE_CHECK(rows <= kBatchMetaStride, "Hy4Engine::prepare_engram_batch rows out of range");
  static const bool uva_env = !(getenv("HIVE_HY4_ENGRAM_UVA") && strcmp(getenv("HIVE_HY4_ENGRAM_UVA"), "0") == 0);
  bool all_uva = uva_env;
  for (int ei = 0; ei < n_eng && all_uva; ++ei) {
    const auto& ew = model_.engram(ei);
    all_uva = (ew.host_table_dev != nullptr && ew.token_map_d.p != nullptr);
  }
  W.eng_uva_active = all_uva;
  if (all_uva) {
    const int slot = W.eng_t_slot;
    W.eng_t_slot ^= 1;
    CUDA_CHECK(cudaEventSynchronize(W.eng_t_copied[slot]));
    int32_t* slab_h = W.eng_t_slab_h[slot];
    std::memcpy(slab_h, t0, (size_t)rows * sizeof(int32_t));
    std::memcpy(slab_h + kBatchMetaStride, t1, (size_t)rows * sizeof(int32_t));
    std::memcpy(slab_h + 2 * kBatchMetaStride, t2, (size_t)rows * sizeof(int32_t));
    const size_t copy_ints = (size_t)(2 * kBatchMetaStride + rows);
    CUDA_CHECK(cudaMemcpyAsync(W.eng_t_slab_d.p, slab_h, copy_ints * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaEventRecord(W.eng_t_copied[slot], st_));
    return;
  }
  CUDA_CHECK(cudaEventSynchronize(W.eng_all_copied));
  for (int ei = 0; ei < n_eng; ++ei) {
    const auto& ew = model_.engram(ei);
    const int hd = ew.hash.head_dim;
    bf16* dst_base = W.eng_all_gathered_h + (size_t)ei * kBatchMetaStride * c.engram_size;
    uint8_t* mask_base = W.eng_all_mask_h + (size_t)ei * kBatchMetaStride;
    for (int m = 0; m < rows; ++m) {
      int64_t idx[16];
      const bool valid = compute_engram_row_indices(ew.hash, t0[m], t1[m], t2[m], idx);
      mask_base[m] = valid ? 1 : 0;
      bf16* dst = dst_base + (size_t)m * c.engram_size;
      if (!valid) {
        std::memset(dst, 0, (size_t)c.engram_size * sizeof(bf16));
      } else {
        for (int h = 0; h < 16; ++h) {
          std::memcpy(dst + (size_t)h * hd, ew.host_table + (size_t)idx[h] * hd, (size_t)hd * sizeof(bf16));
        }
      }
    }
  }
  const size_t span_rows = (size_t)(n_eng - 1) * kBatchMetaStride + (size_t)rows;
  CUDA_CHECK(cudaMemcpyAsync(W.eng_all_gathered_d.p, W.eng_all_gathered_h,
                             span_rows * c.engram_size * sizeof(bf16), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.eng_all_mask_d.p, W.eng_all_mask_h, span_rows, cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaEventRecord(W.eng_all_copied, st_));
}

bool Hy4Engine::launch_engram_uva_seg(int l_start, int l_end_incl, int R, WorkBufs& W) {
  static const bool async_uva = !(getenv("HIVE_HY4_ENGRAM_ASYNC_UVA") && strcmp(getenv("HIVE_HY4_ENGRAM_ASYNC_UVA"), "0") == 0);
  if (!async_uva || !W.eng_uva_active || !eng_uva_st_ || R <= 0) return false;
  const Hy4Config& c = model_.cfg();
  const int lo = std::max(0, l_start);
  const int hi = std::min(c.n_layers - 1, l_end_incl);
  if (lo > hi) return false;
  int n_found = 0;
  int eis[kMaxEngramEvents];
  for (int l = lo; l <= hi; ++l) {
    const int ei = c.engram_idx[l];
    if (ei < 0) continue;
    if (ei >= kMaxEngramEvents) return false;
    const Hy4EngramLayerWeights& ew = model_.engram(ei);
    if (ew.host_table_dev == nullptr || ew.token_map_d.p == nullptr) return false;
    eis[n_found++] = ei;
  }
  if (n_found == 0) return false;
  // Fork eng_uva_st_ from st_ (CUDA-Graph capture-safe fork-join DAG) and gather+norm into
  // the already-allocated unused W.eng_all_gathered_d / W.eng_all_mask_d slots (0 B extra VRAM).
  CUDA_CHECK(cudaEventRecord(eng_uva_start_, st_));
  CUDA_CHECK(cudaStreamWaitEvent(eng_uva_st_, eng_uva_start_, 0));
  for (int i = 0; i < n_found; ++i) {
    const int ei = eis[i];
    const Hy4EngramLayerWeights& ew = model_.engram(ei);
    bf16* dst_normed = W.eng_all_gathered_d.as<bf16>() + (size_t)ei * kBatchMetaStride * c.engram_size;
    uint8_t* dst_mask = W.eng_all_mask_d.as<uint8_t>() + (size_t)ei * kBatchMetaStride;
    hy4_engram_uva_gather_norm(ew, W.eng_t0_d(), W.eng_t1_d(), W.eng_t2_d(),
                               R, c.vocab, dst_normed, dst_mask, eng_uva_st_);
    CUDA_CHECK(cudaEventRecord(eng_uva_done_[ei], eng_uva_st_));
  }
  return true;
}

void Hy4Engine::run_engram_layer_preloaded(int ei, int R, WorkBufs& W, bool pre_normed) {
  ProfTick pt(g_prof().engram, st_);
  const Hy4Config& c = model_.cfg();
  const Hy4EngramLayerWeights& ew = model_.engram(ei);
  const int H = c.hidden;
  const bf16* normed = W.eng_normed_d.as<bf16>();
  const uint8_t* mask = nullptr;
  if (pre_normed && ei >= 0 && ei < kMaxEngramEvents) {
    CUDA_CHECK(cudaStreamWaitEvent(st_, eng_uva_done_[ei], 0));
    normed = W.eng_all_gathered_d.as<bf16>() + (size_t)ei * kBatchMetaStride * c.engram_size;
    mask = W.eng_all_mask_d.as<uint8_t>() + (size_t)ei * kBatchMetaStride;
  } else if (W.eng_uva_active && ew.host_table_dev != nullptr && ew.token_map_d.p != nullptr) {
    hy4_engram_uva_gather_norm(ew, W.eng_t0_d(), W.eng_t1_d(), W.eng_t2_d(),
                               R, c.vocab, W.eng_normed_d.as<bf16>(), W.eng_mask_d.as<uint8_t>(), st_);
    mask = W.eng_mask_d.as<uint8_t>();
  } else {
    const bf16* gathered = W.eng_all_gathered_d.as<bf16>() + (size_t)ei * kBatchMetaStride * c.engram_size;
    mask = W.eng_all_mask_d.as<uint8_t>() + (size_t)ei * kBatchMetaStride;
    hy4_engram_per_head_norm(gathered, ew.per_head_norms.as<bf16>(), W.eng_normed_d.as<bf16>(), R, st_);
  }
  if (c.hc_mult == 4) {
    hy4_engram_kv_proj(normed, ew, W.eng_val_d.as<bf16>(), W.eng_keys_d.as<bf16>(),
                       R, H, c.engram_size, *blas_, st_);
  } else {
    hy4_bf16_gemv(normed, ew.value_proj_w.as<bf16>(), W.eng_val_d.as<bf16>(), R, H, c.engram_size,
                  *blas_, st_, ew.value_proj_b.as<bf16>());
    for (int s = 0; s < c.hc_mult; ++s) {
      bf16* ks = W.eng_keys_d.as<bf16>() + (size_t)s * R * H;
      const bf16* kw = ew.key_proj_w.as<bf16>() + (size_t)s * H * c.engram_size;
      const bf16* kb = ew.key_proj_b.as<bf16>() + (size_t)s * H;
      hy4_bf16_gemv(normed, kw, ks, R, H, c.engram_size, *blas_, st_, kb);
    }
  }
  hy4_engram_gate_add(W.streams(), W.eng_keys_d.as<bf16>(), W.eng_val_d.as<bf16>(), ew, mask, R, H, st_);
}

void Hy4Engine::run_layer_single(Hy4Seq& seq, int l, int M, int pos0, bool record_dfly_topk, bool record_all_verify_topk, WorkBufs& W, const PrefillBlock* panel) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;

  // 1. Fused iHC pre-attention + input_layernorm
  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_attn, lw.in_norm.as<bf16>(), M, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                        W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  }

  // 2. Gated MLA Attention
  const int nh = lw.attn.n_heads;
  const float scale = 1.0f / std::sqrt((float)c.qk_head);
  const float theta = lw.attn.is_swa ? c.swa_rope_theta : c.sparse_rope_theta;

  {
    ProfTick pt(g_prof().attn_proj, st_);
    // Single-quantized output gate, q_a, and kv_a from shared ln_d
    hy4_linear_triple(lw.attn.linear_gate, lw.attn.q_a, lw.attn.kv_a, W.ln_d.as<bf16>(), M,
                      W.attn_gate_d.as<bf16>(), W.q_a_d.as<bf16>(), W.kv_a_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    hy4_rmsnorm(W.q_a_d.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), W.q_a_d.as<bf16>(), M, c.q_lora, c.rms_eps, st_);
    hy4_linear(lw.attn.q_b, W.q_a_d.as<bf16>(), M, W.q_b_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    hy4_split_kv_a_norm(W.kv_a_d.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(), M, c.rms_eps, st_);

    // Split q_b -> q_nope_hm & q_pe_mh, compute q_abs_mh, apply 3D M-RoPE to q_pe & k_pe
    compute_q_abs(W.q_b_d.as<bf16>(), M, nh, lw.attn.w_uk.as<bf16>(), W.q_nope_d.as<bf16>(), W.q_pe_d.as<bf16>(), W.q_abs_d.as<bf16>());
    hy4_mrope_inplace(W.q_pe_d.as<bf16>(), nh, c.qk_rope, 0, W.k_pe_d.as<bf16>(), c.qk_rope, 0,
                      W.pos3d_d.as<int32_t>(), M, theta, c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_,
                      (lw.attn.is_swa ? W.rope_swa_d : W.rope_sparse_d).as<float2>());
  }

  if (lw.attn.is_swa) {
    ProfTick pt(g_prof().attn_core, st_);
    const int wi = c.swa_idx[l];
    // Attend over existing ring [s < pos0] + current chunk W.kv_c_d/k_pe_d [s >= pos0] BEFORE updating the ring
    // so prefill chunks M > kSwaRing (528) never overwrite earlier keys in the ring before earlier queries read them.
    // 64-head MQA `mla_flash` (`HIVE_HY4_TC_SWA=0`, default) shares each KV tile across all 64 query heads (64x KV reuse);
    // keep `HIVE_HY4_TC_SWA=1` as explicit opt-in A/B path.
    static const bool tc_swa = getenv("HIVE_HY4_TC_SWA") && strcmp(getenv("HIVE_HY4_TC_SWA"), "0") != 0;
    if (tc_swa && M >= 16 && c.sliding_window == 512) {
      hy4_mla_swa_prefill_tc(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(), seq.swa_kv_c[wi].as<bf16>(), seq.swa_k_pe[wi].as<bf16>(),
                             lw.attn.sinks.as<float>(), M, pos0, Hy4Seq::kSwaRing, nh, scale,
                             W.o_lat_d.as<bf16>(), st_, W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>());
    } else {
      hy4_mla_swa_attn(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(), seq.swa_kv_c[wi].as<bf16>(), seq.swa_k_pe[wi].as<bf16>(),
                     lw.attn.sinks.as<float>(), M, pos0, Hy4Seq::kSwaRing, c.sliding_window, nh, scale,
                     W.o_lat_d.as<bf16>(), st_, W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>());
    }
    const int tail_off = std::max(0, M - Hy4Seq::kSwaRing);
    const int tail_n = M - tail_off;
    hy4_kv_write_ring(W.kv_c_d.as<bf16>() + (size_t)tail_off * c.kv_lora,
                      W.k_pe_d.as<bf16>() + (size_t)tail_off * c.qk_rope,
                      seq.swa_kv_c[wi].as<bf16>(), seq.swa_k_pe[wi].as<bf16>(),
                      tail_n, pos0 + tail_off, Hy4Seq::kSwaRing, st_);
  } else {
    const int si = c.sparse_idx[l];
    hy4_kv_write_linear(W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(), seq.sp_kv_c[si].p, seq.sp_k_pe[si].as<bf16>(), M, pos0, st_, kv_fmt_);

    const int kv_len = pos0 + M;
    const int32_t* topk_ptr = nullptr;
    {
      ProfTick pt(g_prof().indexer, st_);
      // Compressed Indexer: always update token keys and newly completed 4-token groups!
      const Hy4IndexerWeights& iw = *lw.attn.indexer;
      hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.tok_k_proj.as<bf16>(), W.idx_tok_k_d.as<bf16>(), M, c.index_dim, H, *blas_, st_);
      hy4_rmsnorm(W.idx_tok_k_d.as<bf16>(), iw.tok_k_norm.as<bf16>(),
                  W.idx_tok_k_d.as<bf16>(), M, c.index_dim, c.rms_eps, st_);
      const int64_t new_groups = (pos0 + M) / c.index_kpool;
      if (new_groups > seq.sp_grp_done[si]) {
        hy4_indexer_pool_groups(seq.sp_idx_tok[si].as<bf16>(), iw, seq.pos_3d_d.as<int32_t>(),
                                (int)seq.sp_grp_done[si], (int)new_groups, c.rms_eps, c.sparse_rope_theta,
                                c.mrope_section[0], c.mrope_section[1], c.mrope_section[2],
                                seq.sp_idx_grp[si].p, st_, W.rope_groups_d.as<float2>(),
                                rope_cache_on() ? W.rope_group0[0] : 0,
                                W.idx_tok_k_d.as<bf16>(), pos0, M, Hy4Seq::kIdxTokRing, kv_fmt_);
        seq.sp_grp_done[si] = new_groups;
      }
      // Pool first: a long current chunk must not overwrite the old unpooled tail.
      hy4_indexer_write_ring(W.idx_tok_k_d.as<bf16>(), seq.sp_idx_tok[si].as<bf16>(), M, pos0, Hy4Seq::kIdxTokRing, st_);

      if (kv_len > c.index_topk) {
        // Indexer query + head weights + trailing-64 M-RoPE
        hy4_bf16_gemv(W.q_a_d.as<bf16>(), iw.q_proj.as<bf16>(), W.idx_q_d.as<bf16>(), M, c.index_heads * c.index_dim, c.q_lora, *blas_, st_);
        hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.head_w_proj.as<bf16>(), W.idx_hw_d.as<bf16>(), M, c.index_heads, H, *blas_, st_);
        hy4_mrope_inplace(W.idx_q_d.as<bf16>(), c.index_heads, c.index_dim, c.index_dim - c.qk_rope,
                          nullptr, 0, 0, W.pos3d_d.as<int32_t>(), M, c.sparse_rope_theta,
                          c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_, W.rope_sparse_d.as<float2>());
        indexer_score_select(W, seq.sp_idx_grp[si].p, W.idx_qslots_d.as<int32_t>(), 0, M, (int)new_groups);
        topk_ptr = W.idx_topk_d.as<int32_t>();
      }

      // Record DFly2 target top-k snapshot on target layers [25, 29, 33, 37, 41]
      const int dslot = layer_to_dfly_slot_[l];
      if (record_dfly_topk && dslot >= 0 && !seq.dfly_last_topk.empty()) {
        if (record_all_verify_topk && dslot < (int)verify_topk_d_.size()) {
          if (topk_ptr != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(verify_topk_d_[dslot].p, topk_ptr,
                                       (size_t)M * c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
            for (int m = 0; m < M; ++m) verify_topk_used_[dslot][m] = 1;
          } else {
            for (int m = 0; m < M; ++m) verify_topk_used_[dslot][m] = 0;
          }
        }
        if (topk_ptr != nullptr) {
          CUDA_CHECK(cudaMemcpyAsync(seq.dfly_last_topk[dslot].p, topk_ptr + (size_t)(M - 1) * c.index_topk,
                                     (size_t)c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
          seq.dfly_last_topk_n[dslot] = c.index_topk;
        } else {
          seq.dfly_last_topk_n[dslot] = 0;  // dense
        }
        seq.dfly_topk_pos = pos0 + M - 1;
      }
    }

    {
      ProfTick pt(g_prof().attn_core, st_);
      hy4_mla_sparse_attn(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(), seq.sp_kv_c[si].p, seq.sp_k_pe[si].as<bf16>(),
                          lw.attn.sinks.as<float>(), topk_ptr, c.index_topk, M, pos0, nh, scale, W.o_lat_d.as<bf16>(), st_, kv_fmt_);
    }
  }

  // Absorbed o_lat -> attn_out -> sigmoid gate -> o_proj -> fused post_proj_norm + iHC post add
  {
    ProfTick pt(g_prof().attn_proj, st_);
    if (M <= 8) {
      hy4_o_v_gated_gemv(W.o_lat_d.as<bf16>(), lw.attn.w_uv.as<bf16>(), W.attn_gate_d.as<bf16>(),
                         M, nh, W.attn_out_d.as<bf16>(), st_);
      hy4_linear(lw.attn.o_proj, W.attn_out_d.as<bf16>(), M, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    } else {
      compute_o_v(W.o_lat_d.as<bf16>(), M, nh, lw.attn.w_uv.as<bf16>(), W.attn_out_d.as<bf16>());
      hy4_linear_gated_sigmoid(lw.attn.o_proj, W.attn_out_d.as<bf16>(), W.attn_gate_d.as<bf16>(), M,
                               W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
  }
  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_rmsnorm_ihc_post_add(W.streams(), W.hc_post_d.as<float>(), W.sub_out_d.as<bf16>(),
                             lw.attn.post_proj_norm.as<bf16>(), M, H, c.rms_eps, st_);

    // 3. Fused iHC pre-MLP + post_attention_layernorm
    hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_mlp, lw.post_attn_norm.as<bf16>(), M, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                        W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  }

  // 4. Dense MLP (layer 0) or LatentMoE (layers 1..41)
  const bf16* post_mlp_norm_w = lw.is_moe ? lw.combine_norm.as<bf16>() : lw.post_fc2_norm.as<bf16>();
  if (!lw.is_moe) {
    ProfTick pt(g_prof().shared, st_);
    hy4_fp8_gu_silu_gemv(W.ln_d.as<bf16>(), lw.dense_gate, lw.dense_up,
                         W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                         M, *blas_, dequant_tmp_, st_);
    hy4_linear(lw.dense_down, W.mlp_mid_d.as<bf16>(), M, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
  } else {
    const int moe_li = c.moe_idx[l];
    int32_t* route_ids_d = panel ? panel->ids_d : W.topk_ids_d.as<int32_t>();
    float* route_w_d = panel ? panel->w_d : W.topk_w_d.as<float>();
    int32_t* route_ids_h = panel ? panel->ids_h : W.topk_ids_h;
    float* route_w_h = panel ? panel->w_h : W.topk_w_h;
    bf16* latent_in = panel ? panel->latent_in : W.moe_lat_in_d.as<bf16>();
    bf16* shared_out = panel ? panel->sub_out : W.sub_out_d.as<bf16>();
    const float cp = (!experts_.all_resident() && M <= 16) ? g_cache_prior() : 0.f;
    static const int moe_tc_min_m = [] {
      if (const char* v = getenv("HIVE_HY4_MOE_TC_MIN_M"); v && *v) return std::max(17, atoi(v));
      return 129;
    }();
    const bool direct_gpu_dec = (!panel && M < moe_tc_min_m && M <= 128 && experts_.can_direct_gpu_decode(M));
    const bool direct_gpu_pf  = (!panel && !direct_gpu_dec && M >= moe_tc_min_m && experts_.can_direct_gpu_prefill());
    const bool direct_gpu     = direct_gpu_dec || direct_gpu_pf;
    {
      ProfTick pt(g_prof().router, st_);
      if (M <= 32) {
        hy4_router_gemv(W.ln_d.as<bf16>(), lw.router_w.as<float>(), W.router_logits_d.as<float>(), M, c.n_routed, H, st_);
      } else {
        hy4_bf16_to_f32(W.ln_d.as<bf16>(), W.router_in_f32_d.as<float>(), M * H, st_);
        blas_->gemm_f32(W.router_in_f32_d.as<float>(), lw.router_w.as<float>(), W.router_logits_d.as<float>(), M, c.n_routed, H);
      }
      const uint8_t* res_mask = (!direct_gpu && cp > 0.f) ? experts_.resident_mask_dev(moe_li, st_) : nullptr;
      hy4_router_topk(W.router_logits_d.as<float>(), lw.router_bias.as<float>(), M, c.n_routed, c.n_act, c.routed_scaling,
                      route_ids_d, route_w_d, st_, res_mask, direct_gpu ? 0.f : cp);
      if (!direct_gpu) {
        CUDA_CHECK(cudaMemcpyAsync(route_ids_h, route_ids_d, (size_t)M * c.n_act * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(route_w_h, route_w_d, (size_t)M * c.n_act * sizeof(float), cudaMemcpyDeviceToHost, st_));
        // Project into latent expert space [M, 1536] and zero accumulator
        hy4_linear(lw.routed_down, W.ln_d.as<bf16>(), M, latent_in, *blas_, dequant_tmp_, st_);
        if (M <= 16 && !panel) {
          CUDA_CHECK(cudaMemcpyAsync(W.moe_lat_in_h, latent_in, (size_t)M * c.moe_hidden * sizeof(bf16),
                                     cudaMemcpyDeviceToHost, st_));
        }
        if (!panel) CUDA_CHECK(cudaMemsetAsync(W.moe_lat_out_f32_d.p, 0, (size_t)M * c.moe_hidden * sizeof(float), st_));
        // Signal host immediately when routing + latent x D2H finish, BEFORE GPU runs Shared Expert!
        CUDA_CHECK(cudaEventRecord(router_ready_ev_, st_));
      } else if (direct_gpu_pf) {
        CUDA_CHECK(cudaMemsetAsync(W.moe_lat_out_f32_d.p, 0, (size_t)M * c.moe_hidden * sizeof(float), st_));
      }
    }

    {
      ProfTick pt(g_prof().shared, st_);
      if (direct_gpu) {
        // Share single SM120 FP8 activation quant of ln_d across routed_down, sh_gate, and sh_up!
        hy4_fp8_routed_down_and_shared_gu(lw.routed_down, lw.sh_gate, lw.sh_up, W.ln_d.as<bf16>(), M,
                                          latent_in, W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                                          *blas_, dequant_tmp_, st_);
      } else {
        // Shared expert executes on GPU concurrently while CPU wakes on router_ready_ev_ and runs routing + AVX2 misses!
        hy4_fp8_gu_silu_gemv(W.ln_d.as<bf16>(), lw.sh_gate, lw.sh_up,
                             W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                             M, *blas_, dequant_tmp_, st_);
      }
      hy4_linear(lw.sh_down, W.mlp_mid_d.as<bf16>(), M, shared_out, *blas_, dequant_tmp_, st_);
    }

    if (panel) {
      CUDA_CHECK(cudaMemcpyAsync(panel->hc_post, W.hc_post_d.p, (size_t)M * c.hc_mult * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st_));
      return;  // routed experts and post-MLP run once the panel is prepared
    }

    if (!direct_gpu) CUDA_CHECK(cudaEventSynchronize(router_ready_ev_));

    {
      ProfTick pt(g_prof().experts, st_);
      if (direct_gpu_dec) {
        Hy4DirectZeroScope zero_scope;
        experts_.decode_layer_gpu_direct(moe_li, M, route_ids_d, route_w_d, latent_in,
                                         W.moe_lat_out_f32_d.as<float>(), st_, true);
      } else if (direct_gpu_pf) {
        experts_.prefill_layer_gpu_direct(moe_li, M, route_ids_d, route_w_d, latent_in,
                                          W.moe_lat_out_f32_d.as<float>(), st_);
      } else if (M <= 16) {
        experts_.decode_layer(moe_li, M, W.topk_ids_h, W.topk_w_h, W.moe_lat_in_d.as<bf16>(),
                              W.moe_lat_out_f32_d.as<float>(), st_, W.moe_lat_in_h);
      } else {
        experts_.prefill_layer(moe_li, M, W.topk_ids_h, W.topk_w_h, W.moe_lat_in_d.as<bf16>(),
                               W.moe_lat_out_f32_d.as<float>(), *blas_, st_);
      }
    }

    // Project latent output back to [M, 3072] (reads FP32 directly when M <= 8), add shared expert output
    {
      ProfTick pt(g_prof().post_mlp, st_);
      hy4_linear_f32in_acc(lw.routed_up, W.moe_lat_out_f32_d.as<float>(), M, W.sub_out_d.as<bf16>(),
                           W.moe_lat_out_bf16_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
  }

  // Fused post-MLP norm + iHC post-MLP add
  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_rmsnorm_ihc_post_add(W.streams(), W.hc_post_d.as<float>(), W.sub_out_d.as<bf16>(), post_mlp_norm_w, M, H, c.rms_eps, st_);
  }
}

size_t Hy4Engine::layer_major_bytes(int T) const {
  const auto& c = model_.cfg();
  const size_t t = (size_t)std::max(0, T);
  auto up = [](size_t n) { return (n + 255) & ~size_t(255); };
  return up(t * c.hc_mult * c.hidden * sizeof(bf16)) + up(t * c.moe_hidden * sizeof(bf16)) +
      up(t * c.moe_hidden * sizeof(float)) + up(t * c.hidden * sizeof(bf16)) +
      up(t * c.hc_mult * sizeof(float)) + up(t * c.n_act * sizeof(int32_t)) + up(t * c.n_act * sizeof(float));
}

int Hy4Engine::layer_major_span() const {
  if (experts_.all_resident()) return 0;
  if (tiles_ < 2) return 0;
  const size_t rec = experts_.layout().total;
  // Keep at least 80% of the cache available, even on smaller cards. KV growth
  // happens before this calculation; a cache too small for two tiles falls back.
  const int lendable = std::min(experts_.active_slots() - 1, experts_.active_slots() / 5);
  if (lendable <= 0 || rec == 0) return 0;
  for (int n = tiles_; n >= 2; --n)
    if ((layer_major_bytes(n * main_w_.cap) + rec - 1) / rec <= (size_t)lendable) return n * main_w_.cap;
  return 0;
}

void Hy4Engine::prefill_layer_major(Hy4Seq& seq, const int32_t* ids_h, int T, int call_off,
                                    const std::vector<Hy4ImageSpan>* images, const std::vector<DevBuf>& encoded_imgs,
                                    bool want_logits, const std::function<void(int, int)>& on_layer) {
  const auto& c = model_.cfg();
  WorkBufs& W = wb();
  const int H = c.hidden, HC = c.hc_mult * H, C = W.cap, K = c.n_act, L = c.moe_hidden;
  const int pos0 = (int)seq.pos;
  HIVE_CHECK(!in_yield_ && T > C && T <= layer_major_span() && seq.pos + T <= seq.kv_mapped,
             "Hy4 layer-major panel exceeds available storage");
  if (T > panel_host_cap_) {
    if (panel_ids_h_) CUDA_CHECK(cudaFreeHost(panel_ids_h_));
    if (panel_w_h_) CUDA_CHECK(cudaFreeHost(panel_w_h_));
    panel_ids_h_ = nullptr; panel_w_h_ = nullptr; panel_host_cap_ = 0;
    panel_ids_h_ = alloc_pinned<int32_t>((size_t)T * K);
    panel_w_h_ = alloc_pinned<float>((size_t)T * K);
    panel_host_cap_ = T;
  }
  // Immutable host metadata survives every asynchronous copy through Lent's
  // stream barrier. Reusing W's pinned row arrays between blocks would race DMA.
  std::vector<int32_t> slots(T), t0(T), t1(T), t2(T);
  for (int r = 0; r < T; ++r) {
    const int s = pos0 + r;
    slots[r] = s;
    t0[r] = seq.tokens[s];
    t1[r] = s >= 1 ? seq.tokens[s - 1] : c.engram_pad_id;
    t2[r] = s >= 2 ? seq.tokens[s - 2] : c.engram_pad_id;
  }

  const size_t bytes = layer_major_bytes(T), rec = experts_.layout().total;
  uint8_t* arena = experts_.lend_tail_slots((int)((bytes + rec - 1) / rec));
  struct Lent {
    Hy4Experts& experts;
    WorkBufs& work;
    cudaStream_t stream;
    ~Lent() {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      work.streams_view = nullptr;
      experts.return_tail_slots();
    }
  } lent{experts_, W, st_};
  size_t offset = 0;
  auto slice = [&](size_t n) {
    uint8_t* p = arena + offset;
    offset += (n + 255) & ~size_t(255);
    return p;
  };
  bf16* streams = reinterpret_cast<bf16*>(slice((size_t)T * HC * sizeof(bf16)));
  bf16* latent_in = reinterpret_cast<bf16*>(slice((size_t)T * L * sizeof(bf16)));
  float* latent_out = reinterpret_cast<float*>(slice((size_t)T * L * sizeof(float)));
  bf16* shared = reinterpret_cast<bf16*>(slice((size_t)T * H * sizeof(bf16)));
  float* post = reinterpret_cast<float*>(slice((size_t)T * c.hc_mult * sizeof(float)));
  int32_t* route_ids = reinterpret_cast<int32_t*>(slice((size_t)T * K * sizeof(int32_t)));
  float* route_w = reinterpret_cast<float*>(slice((size_t)T * K * sizeof(float)));
  HIVE_CHECK(offset == bytes, "Hy4 panel layout size mismatch");

  if (W.eng_future.valid()) W.eng_future.get();
  W.eng_prefetch_active = false;  // the chunk-major layer lookahead does not apply to panels
  for (int r = 0; r < T; r += C) {
    const int n = std::min(C, T - r);
    CUDA_CHECK(cudaMemcpyAsync(W.ids_d.p, ids_h + r, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), n, H, st_);
    if (images) for (size_t k = 0; k < images->size(); ++k) {
      const auto& image = (*images)[k];
      const int lo = std::max(call_off + r, image.start);
      const int hi = std::min(call_off + r + n, image.start + Hy4Vision::out_tokens(image.n_vit_h, image.n_vit_w));
      if (lo < hi) CUDA_CHECK(cudaMemcpyAsync(W.emb_d.as<bf16>() + (size_t)(lo - call_off - r) * H,
          encoded_imgs[k].as<bf16>() + (size_t)(lo - image.start) * H,
          (size_t)(hi - lo) * H * sizeof(bf16), cudaMemcpyDeviceToDevice, st_));
    }
    hy4_ihc_expand(W.emb_d.as<bf16>(), streams + (size_t)r * HC, n, H, st_);
  }

  for (int l = 0; l < c.n_layers; ++l) {
    const auto& lw = model_.layer(l);
    for (int r = 0; r < T; r += C) {
      const int n = std::min(C, T - r), block_pos = pos0 + r;
      W.streams_view = streams + (size_t)r * HC;
      CUDA_CHECK(cudaMemcpyAsync(W.pos3d_d.p, seq.pos_3d_d.as<int32_t>() + (size_t)block_pos * 3,
                                 (size_t)n * 3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
      CUDA_CHECK(cudaMemcpyAsync(W.idx_qslots_d.p, slots.data() + r, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
      if (rope_cache_on()) {
        const float theta = lw.attn.is_swa ? c.swa_rope_theta : c.sparse_rope_theta;
        auto& coeff = lw.attn.is_swa ? W.rope_swa_d : W.rope_sparse_d;
        hy4_mrope_coefficients(W.pos3d_d.as<int32_t>(), n, 3, theta,
            c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], coeff.as<float2>(), st_);
        if (!lw.attn.is_swa) {
          // Each sparse layer progresses independently in layer-major order.
          // min(sp_grp_done) would include layers that have not reached this panel.
          const int g0 = (int)seq.sp_grp_done[c.sparse_idx[l]], g1 = (block_pos + n) / c.index_kpool;
          W.rope_group0[0] = g0;
          W.rope_group_off[0] = 0;
          HIVE_CHECK(g1 >= g0 && (size_t)(g1 - g0) * (c.qk_rope / 2) * sizeof(float2) <= W.rope_groups_d.n,
                     "Hy4 panel group RoPE workspace exceeded");
          hy4_mrope_coefficients(seq.pos_3d_d.as<int32_t>() + (size_t)g0 * c.index_kpool * 3,
              g1 - g0, c.index_kpool * 3, c.sparse_rope_theta, c.mrope_section[0], c.mrope_section[1], c.mrope_section[2],
              W.rope_groups_d.as<float2>(), st_);
        }
      }
      if (c.engram_idx[l] >= 0) run_engram_layer(c.engram_idx[l], n, t0.data() + r, t1.data() + r, t2.data() + r, W);
      PrefillBlock block{latent_in + (size_t)r * L, shared + (size_t)r * H, post + (size_t)r * c.hc_mult,
          route_ids + (size_t)r * K, route_w + (size_t)r * K, panel_ids_h_ + (size_t)r * K, panel_w_h_ + (size_t)r * K};
      run_layer_single(seq, l, n, block_pos, want_logits && r + n == T, false, W, lw.is_moe ? &block : nullptr);
    }
    if (lw.is_moe) {
      CUDA_CHECK(cudaMemsetAsync(latent_out, 0, (size_t)T * L * sizeof(float), st_));
      CUDA_CHECK(cudaEventSynchronize(router_ready_ev_));
      {
        ProfTick pt(g_prof().experts, st_);
        experts_.prefill_layer(c.moe_idx[l], T, panel_ids_h_, panel_w_h_, latent_in, latent_out, *blas_, st_);
      }
      ProfTick pt(g_prof().post_mlp, st_);
      for (int r = 0; r < T; r += C) {
        const int n = std::min(C, T - r);
        hy4_f32_to_bf16(latent_out + (size_t)r * L, W.moe_lat_out_bf16_d.as<bf16>(), n * L, st_);
        hy4_linear_acc(lw.routed_up, W.moe_lat_out_bf16_d.as<bf16>(), n, shared + (size_t)r * H, *blas_, dequant_tmp_, st_);
        hy4_rmsnorm_ihc_post_add(streams + (size_t)r * HC, post + (size_t)r * c.hc_mult, shared + (size_t)r * H,
                                 lw.combine_norm.as<bf16>(), n, H, c.rms_eps, st_);
      }
    }
    W.streams_view = nullptr;
    if (on_layer) on_layer(l, c.n_layers);  // Lent remains active throughout decode yields
  }
  if (want_logits) {
    hy4_ihc_head_rmsnorm(streams + (size_t)(T - 1) * HC, model_.hc_head(), model_.norm().as<bf16>(), 1, H,
                         c.rms_eps, c.hc_eps, W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
    if (seq.h_last.p) {
      CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, W.ln_d.p, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToDevice, st_));
      seq.h_last_valid = true;
    }
    ensure_logits_buf(1);
    hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), 1, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
  }
  seq.pos = pos0 + T;
}

void Hy4Engine::prefill(Hy4Seq& seq, const int32_t* ids_h, int M, const std::vector<Hy4ImageSpan>* images,
                        Hy4Vision* vision, bool want_logits, std::function<void(int, int)> on_layer) {
  if (M <= 0) return;
  const Hy4Config& c = model_.cfg();
  kv_reserve(seq, seq.pos + M);

  // Build 3D M-RoPE positions for all M tokens in this call
  const int64_t pos0_all = seq.pos;
  std::vector<std::array<int32_t, 3>> chunk_pos3d(M);
  int64_t cur_rope = seq.pos + seq.rope_delta;

  // Map start offset -> image span index
  std::vector<int> img_at(M, -1);
  if (images) {
    for (int k = 0; k < (int)images->size(); ++k) {
      const int st = (*images)[k].start;
      if (st >= 0 && st < M) img_at[st] = k;
    }
  }
  for (int i = 0; i < M;) {
    if (img_at[i] >= 0) {
      const Hy4ImageSpan& sp = (*images)[img_at[i]];
      const int mh = sp.n_vit_h / c.vit_merge;
      const int mw = sp.n_vit_w / c.vit_merge;
      const int n_tok = mh * (mw + 1);
      HIVE_CHECK(i + n_tok <= M, "Hy4 image span exceeds prefill chunk");
      const int32_t base = (int32_t)cur_rope;
      for (int r = 0; r < mh; ++r) {
        for (int col = 0; col < mw + 1; ++col) {
          chunk_pos3d[i + r * (mw + 1) + col] = {base, base + r, base + col};
        }
      }
      cur_rope += std::max(mh, mw + 1);
      i += n_tok;
    } else {
      const int32_t p = (int32_t)cur_rope;
      chunk_pos3d[i] = {p, p, p};
      cur_rope += 1;
      i += 1;
    }
  }

  // Append tokens and 3D positions to sequence history
  seq.tokens.insert(seq.tokens.end(), ids_h, ids_h + M);
  seq.pos_3d_h.insert(seq.pos_3d_h.end(), chunk_pos3d.begin(), chunk_pos3d.end());
  seq.rope_delta = cur_rope - (pos0_all + M);

  // Copy 3D positions into seq.pos_3d_d at [pos0_all .. pos0_all + M)
  CUDA_CHECK(cudaMemcpyAsync(seq.pos_3d_d.as<int32_t>() + pos0_all * 3, chunk_pos3d.data(),
                             (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));

  // Pre-encode any images into temporary device buffers (if chunk is split across sub-chunks, we slice cleanly)
  std::vector<DevBuf> encoded_imgs;
  if (images && !images->empty()) {
    HIVE_CHECK(vision != nullptr, "Hy4Engine::prefill received images without Hy4Vision");
    encoded_imgs.resize(images->size());
    for (size_t k = 0; k < images->size(); ++k) {
      const Hy4ImageSpan& sp = (*images)[k];
      const int n_tok = Hy4Vision::out_tokens(sp.n_vit_h, sp.n_vit_w);
      const size_t out_bytes = (size_t)n_tok * c.hidden * sizeof(bf16);
      alloc_dev(encoded_imgs[k], out_bytes);
      auto encode_with_reclaim = [&]() {
        for (;;) {
          try {
            vision->encode(sp.patches_dev, sp.n_vit_h, sp.n_vit_w, encoded_imgs[k].as<bf16>(), *blas_, st_);
            return;
          } catch (const DeviceOutOfMemory&) {
            if (reclaim_vram((size_t)sp.n_vit_h * (size_t)sp.n_vit_w * 32768ull)) continue;
            throw;
          }
        }
      };
      if (vis_cache_.enabled() && sp.patches_dev != nullptr) {
        const size_t patch_bytes = (size_t)sp.n_vit_h * (size_t)sp.n_vit_w * Hy4Vision::kPatchDim * sizeof(bf16);
        uint64_t dig[2]{};
        const uint64_t seed = (static_cast<uint64_t>(static_cast<uint32_t>(sp.n_vit_h)) << 32) |
                              static_cast<uint32_t>(sp.n_vit_w);
        hy4_hash128_dev(sp.patches_dev, patch_bytes, seed, dig, st_);
        const VisionCacheKey vkey{dig[0], dig[1], sp.n_vit_h, sp.n_vit_w, out_bytes};
        std::vector<uint8_t> cached;
        if (vis_cache_.lookup(vkey, cached) && cached.size() == out_bytes) {
          CUDA_CHECK(cudaMemcpyAsync(encoded_imgs[k].p, cached.data(), out_bytes, cudaMemcpyHostToDevice, st_));
          CUDA_CHECK(cudaStreamSynchronize(st_));
          continue;
        }
        encode_with_reclaim();
        cached.resize(out_bytes);
        CUDA_CHECK(cudaMemcpyAsync(cached.data(), encoded_imgs[k].p, out_bytes, cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaStreamSynchronize(st_));
        vis_cache_.insert(vkey, std::move(cached));
      } else {
        encode_with_reclaim();
      }
    }
  }

  WorkBufs& W = wb();
  // Process in sub-chunks of at most W.cap rows
  for (int off = 0; off < M;) {
    const int span = in_yield_ ? 0 : layer_major_span();
    if (M - off > W.cap && span >= 2 * W.cap) {
      const int n = std::min(span, M - off);
      prefill_layer_major(seq, ids_h + off, n, off, images, encoded_imgs,
                            want_logits && off + n == M, on_layer);
      off += n;
      continue;
    }
    const int n = std::min(W.cap, M - off);
    const int pos0 = (int)(pos0_all + off);
    const bool is_last = (off + n == M);

    std::memcpy(W.ids_h, ids_h + off, (size_t)n * sizeof(int32_t));
    std::memcpy(W.pos3d_h, chunk_pos3d.data() + off, (size_t)n * 3 * sizeof(int32_t));
    for (int m = 0; m < n; ++m) W.idx_qslots_h[m] = pos0 + m;
    CUDA_CHECK(cudaMemcpyAsync(W.ids_d.p, W.ids_h, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(W.pos3d_d.p, W.pos3d_h, (size_t)n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    CUDA_CHECK(cudaMemcpyAsync(W.idx_qslots_d.p, W.idx_qslots_h, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st_));

    Hy4Seq* one_seq = &seq;
    prepare_rope(W, n, &one_seq, 1, &pos0, &n);

    // Embed tokens & scatter any overlapping image features
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), n, c.hidden, st_);
    if (images) {
      for (size_t k = 0; k < images->size(); ++k) {
        const Hy4ImageSpan& sp = (*images)[k];
        const int n_tok = Hy4Vision::out_tokens(sp.n_vit_h, sp.n_vit_w);
        const int lo = std::max(off, sp.start);
        const int hi = std::min(off + n, sp.start + n_tok);
        if (lo < hi) {
          CUDA_CHECK(cudaMemcpyAsync(W.emb_d.as<bf16>() + (size_t)(lo - off) * c.hidden,
                                     encoded_imgs[k].as<bf16>() + (size_t)(lo - sp.start) * c.hidden,
                                     (size_t)(hi - lo) * c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
        }
      }
    }

    // Expand to 4 iHC streams
    hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), n, c.hidden, st_);

    // Prepare Engram lookback vectors for this sub-chunk
    std::vector<int32_t> t0(n), t1(n), t2(n);
    for (int m = 0; m < n; ++m) {
      const int64_t s = (int64_t)pos0 + m;
      t0[m] = seq.tokens[s];
      t1[m] = (s >= 1) ? seq.tokens[s - 1] : c.engram_pad_id;
      t2[m] = (s >= 2) ? seq.tokens[s - 2] : c.engram_pad_id;
    }

    start_engram(W, n, t0, t1, t2);

    static const bool dbg_norm = getenv("HIVE_HY4_DEBUG_NORM") && atoi(getenv("HIVE_HY4_DEBUG_NORM")) > 0;
    auto print_l2 = [&](const char* tag) {
      if (!dbg_norm || !is_last) return;
      CUDA_CHECK(cudaStreamSynchronize(st_));
      std::vector<bf16> hbuf((size_t)c.hc_mult * c.hidden);
      CUDA_CHECK(cudaMemcpy(hbuf.data(), W.streams() + (size_t)(n - 1) * c.hc_mult * c.hidden,
                            hbuf.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
      double sq = 0.0;
      for (bf16 v : hbuf) { double f = bf2f(v); sq += f * f; }
      fprintf(stderr, "[hy4-dbg] %s: last_l2=%.4f\n", tag, std::sqrt(sq));
    };

    for (int l = 0; l < c.n_layers; ++l) {
      if (c.engram_idx[l] >= 0) {
        run_engram_layer(c.engram_idx[l], n, t0.data(), t1.data(), t2.data(), W);
        if (dbg_norm) { char buf[48]; snprintf(buf, sizeof buf, "L%02d after engram", l); print_l2(buf); }
      }
      run_layer_single(seq, l, n, pos0, is_last && want_logits, false, W);
      if (dbg_norm && (l <= 3 || l == 11 || l == 21 || l == 31 || l == 41)) {
        char buf[48]; snprintf(buf, sizeof buf, "L%02d done", l); print_l2(buf);
      }
      if (on_layer) on_layer(l, c.n_layers);
    }

    // Final hc_head + norm for last row (if want_logits && is_last)
    if (is_last && want_logits) {
      const bf16* last_stream = W.streams() + (size_t)(n - 1) * c.hc_mult * c.hidden;
      hy4_ihc_head_rmsnorm(last_stream, model_.hc_head(), model_.norm().as<bf16>(), 1, c.hidden, c.rms_eps, c.hc_eps,
                           W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
      if (seq.h_last.p) {
        CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, W.ln_d.p, (size_t)c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
        seq.h_last_valid = true;
      }
      ensure_logits_buf(1);
      hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), 1, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
    }
    seq.pos = pos0 + n;
    off += n;
  }

  if (experts_.n_resident() < experts_.n_slots()) {
    experts_.warm_quota(512);
  }
  experts_.after_step(1, st_);
  if (g_prof().on && M >= 16) {
    g_prof().steps += 1;
    g_prof().rows += M;
    g_prof().dump("prefill", experts_);
    g_prof().reset();
  }
}

void Hy4Engine::capture_prefill(Hy4Seq& seq, const int32_t* ids_h, int M, std::vector<bf16>& h_out, std::vector<bf16>& kv_out) {
  const Hy4Config& c = model_.cfg();
  WorkBufs& W = wb();
  HIVE_CHECK(M > 0 && M <= W.cap, "Hy4Engine::capture_prefill M out of range");
  HIVE_CHECK(kv_fmt_ == Hy4KvFmt::BF16, "Hy4Engine::capture_prefill requires HIVE_HY4_KV_COMPRESS=none (BF16 KV)");
  reset_seq(seq);
  prefill(seq, ids_h, M, nullptr, nullptr, false);
  // Collapse 4-stream iHC + final norm for ALL M rows
  hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), M, c.hidden, c.rms_eps, c.hc_eps,
                       W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  h_out.resize((size_t)M * c.hidden);
  CUDA_CHECK(cudaMemcpyAsync(h_out.data(), W.ln_d.p, h_out.size() * sizeof(bf16), cudaMemcpyDeviceToHost, st_));
  const int n_df = c.dfly_layers;
  const int kv_dim = c.kv_lora + c.qk_rope;
  kv_out.resize((size_t)n_df * M * kv_dim);
  std::vector<bf16> kvc_tmp((size_t)M * c.kv_lora);
  std::vector<bf16> kpe_tmp((size_t)M * c.qk_rope);
  CUDA_CHECK(cudaStreamSynchronize(st_));
  for (int li = 0; li < n_df; ++li) {
    const int si = c.sparse_idx[c.dfly_target_layers[li]];
    CUDA_CHECK(cudaMemcpy(kvc_tmp.data(), seq.sp_kv_c[si].p, (size_t)M * c.kv_lora * sizeof(bf16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(kpe_tmp.data(), seq.sp_k_pe[si].p, (size_t)M * c.qk_rope * sizeof(bf16), cudaMemcpyDeviceToHost));
    bf16* dst = kv_out.data() + (size_t)li * M * kv_dim;
    for (int m = 0; m < M; ++m) {
      std::memcpy(dst + (size_t)m * kv_dim, kvc_tmp.data() + (size_t)m * c.kv_lora, (size_t)c.kv_lora * sizeof(bf16));
      std::memcpy(dst + (size_t)m * kv_dim + c.kv_lora, kpe_tmp.data() + (size_t)m * c.qk_rope, (size_t)c.qk_rope * sizeof(bf16));
    }
  }
}

void Hy4Engine::run_batch_layer_pre_attn(int l, int R, WorkBufs& W) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;

  // 1. Fused iHC pre-attention + input_layernorm
  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_attn, lw.in_norm.as<bf16>(), R, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                        W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  }

  // 2. Gated MLA projections (batched across all R rows)
  const int nh = lw.attn.n_heads;
  const float scale = 1.0f / std::sqrt((float)c.qk_head);
  const float theta = lw.attn.is_swa ? c.swa_rope_theta : c.sparse_rope_theta;

  {
    ProfTick pt(g_prof().attn_proj, st_);
    hy4_linear_triple(lw.attn.linear_gate, lw.attn.q_a, lw.attn.kv_a, W.ln_d.as<bf16>(), R,
                      W.attn_gate_d.as<bf16>(), W.q_a_d.as<bf16>(), W.kv_a_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    hy4_rmsnorm(W.q_a_d.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), W.q_a_d.as<bf16>(), R, c.q_lora, c.rms_eps, st_);
    hy4_linear(lw.attn.q_b, W.q_a_d.as<bf16>(), R, W.q_b_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    hy4_split_kv_a_norm(W.kv_a_d.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(), R, c.rms_eps, st_);

    compute_q_abs(W.q_b_d.as<bf16>(), R, nh, lw.attn.w_uk.as<bf16>(), W.q_nope_d.as<bf16>(), W.q_pe_d.as<bf16>(), W.q_abs_d.as<bf16>());
    hy4_mrope_inplace(W.q_pe_d.as<bf16>(), nh, c.qk_rope, 0, W.k_pe_d.as<bf16>(), c.qk_rope, 0,
                      W.pos3d_d.as<int32_t>(), R, theta, c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_,
                      (lw.attn.is_swa ? W.rope_swa_d : W.rope_sparse_d).as<float2>());
  }

  const BatchMeta* meta = W.batch_meta_d.as<BatchMeta>() + l;
  if (lw.attn.is_swa) {
    ProfTick pt(g_prof().attn_core, st_);
    hy4_kv_write_batch(W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(), const_cast<void* const*>(meta->kv_c),
                       const_cast<bf16* const*>(meta->k_pe), meta->pos, R, Hy4Seq::kSwaRing, st_);
    hy4_mla_swa_decode_batch(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(), meta->kv_c, meta->k_pe,
                             meta->pos, lw.attn.sinks.as<float>(), R, Hy4Seq::kSwaRing, c.sliding_window, nh, scale,
                             W.o_lat_d.as<bf16>(), st_);
  } else {
    const Hy4IndexerWeights& iw = *lw.attn.indexer;
    hy4_kv_write_batch(W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(), const_cast<void* const*>(meta->kv_c),
                       const_cast<bf16* const*>(meta->k_pe), meta->pos, R, 0, st_, kv_fmt_);
    ProfTick pt(g_prof().indexer, st_);
    hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.tok_k_proj.as<bf16>(), W.idx_tok_k_d.as<bf16>(), R, c.index_dim, H, *blas_, st_);
    hy4_rmsnorm(W.idx_tok_k_d.as<bf16>(), iw.tok_k_norm.as<bf16>(), W.idx_tok_k_d.as<bf16>(), R, c.index_dim, c.rms_eps, st_);
  }
}

void Hy4Engine::run_batch_layer_sparse_mid(int l, int R, const int32_t* row_pos,
                                           Hy4Seq* const* uniq_seqs, int n_seqs, const int* seq_row0, const int* seq_ms,
                                           bool record_verify_topk, WorkBufs& W) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;
  const int S = n_seqs;
  const int nh = lw.attn.n_heads;
  const float scale = 1.0f / std::sqrt((float)c.qk_head);
  const int si = c.sparse_idx[l];
  const Hy4IndexerWeights& iw = *lw.attn.indexer;
  const BatchMeta* meta = W.batch_meta_d.as<BatchMeta>() + l;
  const uint8_t* btu = W.batch_meta_cur_h[l].topk_used;
  bool any_sparse = false;
  for (int r = 0; r < R; ++r) any_sparse |= btu[r] != 0;

  {
    ProfTick pt(g_prof().indexer, st_);
    for (int s = 0; s < S; ++s) {
      Hy4Seq& seq = *uniq_seqs[s];
      const int r0 = seq_row0[s];
      const int ms = seq_ms[s];
      const int64_t p0 = row_pos[r0];
      const int64_t new_g = (p0 + ms) / c.index_kpool;
      if (new_g > seq.sp_grp_done[si]) {
        hy4_indexer_pool_groups(seq.sp_idx_tok[si].as<bf16>(), iw, seq.pos_3d_d.as<int32_t>(),
                                (int)seq.sp_grp_done[si], (int)new_g, c.rms_eps, c.sparse_rope_theta,
                                c.mrope_section[0], c.mrope_section[1], c.mrope_section[2],
                                seq.sp_idx_grp[si].p, st_,
                                rope_cache_on() ? W.rope_groups_d.as<float2>() + (size_t)W.rope_group_off[s] * (c.qk_rope / 2) : nullptr,
                                rope_cache_on() ? W.rope_group0[s] : 0,
                                W.idx_tok_k_d.as<bf16>() + (size_t)r0 * c.index_dim, (int)p0, ms, Hy4Seq::kIdxTokRing, kv_fmt_);
        seq.sp_grp_done[si] = new_g;
      }
      hy4_indexer_write_ring(W.idx_tok_k_d.as<bf16>() + (size_t)r0 * c.index_dim,
                             seq.sp_idx_tok[si].as<bf16>(), ms, (int)p0, Hy4Seq::kIdxTokRing, st_);
    }

    if (any_sparse) {
      hy4_bf16_gemv(W.q_a_d.as<bf16>(), iw.q_proj.as<bf16>(), W.idx_q_d.as<bf16>(), R, c.index_heads * c.index_dim, c.q_lora, *blas_, st_);
      hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.head_w_proj.as<bf16>(), W.idx_hw_d.as<bf16>(), R, c.index_heads, H, *blas_, st_);
      hy4_mrope_inplace(W.idx_q_d.as<bf16>(), c.index_heads, c.index_dim, c.index_dim - c.qk_rope,
                        nullptr, 0, 0, W.pos3d_d.as<int32_t>(), R, c.sparse_rope_theta,
                        c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_, W.rope_sparse_d.as<float2>());
      for (int s = 0; s < S; ++s) {
        const int r0 = seq_row0[s];
        const int ms = seq_ms[s];
        bool seq_sp = false;
        for (int j = 0; j < ms; ++j) seq_sp |= (btu[r0 + j] != 0);
        if (!seq_sp) continue;
        Hy4Seq& seq = *uniq_seqs[s];
        const int ng = (int)seq.sp_grp_done[si];
        indexer_score_select(W, seq.sp_idx_grp[si].p, meta->pos + r0, r0, ms, ng);
      }
    }

    const int dslot = layer_to_dfly_slot_[l];
    if (dslot >= 0) {
      if (record_verify_topk && dslot < (int)verify_topk_d_.size()) {
        for (int r = 0; r < R; ++r) verify_topk_used_[dslot][r] = btu[r];
        if (any_sparse) {
          CUDA_CHECK(cudaMemcpyAsync(verify_topk_d_[dslot].p, W.idx_topk_d.p,
                                     (size_t)R * c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
        }
      } else {
        for (int s = 0; s < S; ++s) {
          Hy4Seq& seq = *uniq_seqs[s];
          if (seq.dfly_last_topk.empty()) continue;
          const int last_r = seq_row0[s] + seq_ms[s] - 1;
          if (btu[last_r]) {
            CUDA_CHECK(cudaMemcpyAsync(seq.dfly_last_topk[dslot].p,
                                       W.idx_topk_d.as<int32_t>() + (size_t)last_r * c.index_topk,
                                       (size_t)c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
            seq.dfly_last_topk_n[dslot] = c.index_topk;
          } else {
            seq.dfly_last_topk_n[dslot] = 0;
          }
          seq.dfly_topk_pos = row_pos[last_r];
        }
      }
    }
  }

  {
    ProfTick pt(g_prof().attn_core, st_);
    hy4_mla_sparse_decode_batch(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(), meta->kv_c, meta->k_pe,
                                meta->pos, meta->topk_used, W.idx_topk_d.as<int32_t>(), c.index_topk,
                                lw.attn.sinks.as<float>(), R, nh, scale, W.o_lat_d.as<bf16>(), st_, kv_fmt_);
  }
}

void Hy4Engine::run_batch_layer_post_attn(int l, int R, WorkBufs& W, bool direct_gpu_moe, bool record_moe_stats) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;
  const int nh = lw.attn.n_heads;

  {
    ProfTick pt(g_prof().attn_proj, st_);
    if (R <= 8) {
      hy4_o_v_gated_gemv(W.o_lat_d.as<bf16>(), lw.attn.w_uv.as<bf16>(), W.attn_gate_d.as<bf16>(),
                         R, nh, W.attn_out_d.as<bf16>(), st_);
      hy4_linear(lw.attn.o_proj, W.attn_out_d.as<bf16>(), R, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    } else {
      compute_o_v(W.o_lat_d.as<bf16>(), R, nh, lw.attn.w_uv.as<bf16>(), W.attn_out_d.as<bf16>());
      hy4_linear_gated_sigmoid(lw.attn.o_proj, W.attn_out_d.as<bf16>(), W.attn_gate_d.as<bf16>(), R,
                               W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
  }
  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_rmsnorm_ihc_post_add(W.streams(), W.hc_post_d.as<float>(), W.sub_out_d.as<bf16>(),
                             lw.attn.post_proj_norm.as<bf16>(), R, H, c.rms_eps, st_);

    // 3. Fused iHC pre-MLP + post_attention_layernorm
    hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_mlp, lw.post_attn_norm.as<bf16>(), R, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                        W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  }

  // 4. Dense MLP or LatentMoE
  const bf16* post_mlp_norm_w = lw.is_moe ? lw.combine_norm.as<bf16>() : lw.post_fc2_norm.as<bf16>();
  if (!lw.is_moe) {
    ProfTick pt(g_prof().shared, st_);
    hy4_fp8_gu_silu_gemv(W.ln_d.as<bf16>(), lw.dense_gate, lw.dense_up,
                         W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                         R, *blas_, dequant_tmp_, st_);
    hy4_linear(lw.dense_down, W.mlp_mid_d.as<bf16>(), R, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
  } else {
    const int moe_li = c.moe_idx[l];
    const float cp = experts_.all_resident() ? 0.f : g_cache_prior();
    {
      ProfTick pt(g_prof().router, st_);
      if (R <= 32) {
        hy4_router_gemv(W.ln_d.as<bf16>(), lw.router_w.as<float>(), W.router_logits_d.as<float>(), R, c.n_routed, H, st_);
      } else {
        hy4_bf16_to_f32(W.ln_d.as<bf16>(), W.router_in_f32_d.as<float>(), R * H, st_);
        blas_->gemm_f32(W.router_in_f32_d.as<float>(), lw.router_w.as<float>(), W.router_logits_d.as<float>(), R, c.n_routed, H);
      }
      const uint8_t* res_mask = (!direct_gpu_moe && cp > 0.f) ? experts_.resident_mask_dev(moe_li, st_) : nullptr;
      hy4_router_topk(W.router_logits_d.as<float>(), lw.router_bias.as<float>(), R, c.n_routed, c.n_act, c.routed_scaling,
                      W.topk_ids_d.as<int32_t>(), W.topk_w_d.as<float>(), st_, res_mask, direct_gpu_moe ? 0.f : cp);
      if (!direct_gpu_moe) {
        CUDA_CHECK(cudaMemcpyAsync(W.topk_ids_h, W.topk_ids_d.p, (size_t)R * c.n_act * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(W.topk_w_h, W.topk_w_d.p, (size_t)R * c.n_act * sizeof(float), cudaMemcpyDeviceToHost, st_));
        hy4_linear(lw.routed_down, W.ln_d.as<bf16>(), R, W.moe_lat_in_d.as<bf16>(), *blas_, dequant_tmp_, st_);
        CUDA_CHECK(cudaMemcpyAsync(W.moe_lat_in_h, W.moe_lat_in_d.p, (size_t)R * c.moe_hidden * sizeof(bf16),
                                   cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemsetAsync(W.moe_lat_out_f32_d.p, 0, (size_t)R * c.moe_hidden * sizeof(float), st_));
        CUDA_CHECK(cudaEventRecord(router_ready_ev_, st_));
      }
    }

    {
      ProfTick pt(g_prof().shared, st_);
      if (direct_gpu_moe) {
        hy4_fp8_routed_down_and_shared_gu(lw.routed_down, lw.sh_gate, lw.sh_up, W.ln_d.as<bf16>(), R,
                                          W.moe_lat_in_d.as<bf16>(), W.mlp_mid_d.as<bf16>(),
                                          W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                                          *blas_, dequant_tmp_, st_);
      } else {
        hy4_fp8_gu_silu_gemv(W.ln_d.as<bf16>(), lw.sh_gate, lw.sh_up,
                             W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                             R, *blas_, dequant_tmp_, st_);
      }
      hy4_linear(lw.sh_down, W.mlp_mid_d.as<bf16>(), R, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }

    if (!direct_gpu_moe) CUDA_CHECK(cudaEventSynchronize(router_ready_ev_));

    {
      ProfTick pt(g_prof().experts, st_);
      if (direct_gpu_moe) {
        Hy4DirectZeroScope zero_scope;
        experts_.decode_layer_gpu_direct(moe_li, R, W.topk_ids_d.as<int32_t>(), W.topk_w_d.as<float>(),
                                         W.moe_lat_in_d.as<bf16>(), W.moe_lat_out_f32_d.as<float>(), st_,
                                         record_moe_stats);
      } else {
        experts_.decode_layer(moe_li, R, W.topk_ids_h, W.topk_w_h, W.moe_lat_in_d.as<bf16>(),
                              W.moe_lat_out_f32_d.as<float>(), st_, W.moe_lat_in_h);
      }
    }

    {
      ProfTick pt(g_prof().post_mlp, st_);
      hy4_linear_f32in_acc(lw.routed_up, W.moe_lat_out_f32_d.as<float>(), R, W.sub_out_d.as<bf16>(),
                           W.moe_lat_out_bf16_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
  }

  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_rmsnorm_ihc_post_add(W.streams(), W.hc_post_d.as<float>(), W.sub_out_d.as<bf16>(), post_mlp_norm_w, R, H, c.rms_eps, st_);
  }
}

void Hy4Engine::run_layer_batch(const int32_t* row_pos,
                                Hy4Seq* const* uniq_seqs, int n_seqs, const int* seq_row0, const int* seq_ms,
                                int l, int R, bool record_verify_topk, WorkBufs& W) {
  run_batch_layer_pre_attn(l, R, W);
  if (!model_.layer(l).attn.is_swa) {
    run_batch_layer_sparse_mid(l, R, row_pos, uniq_seqs, n_seqs, seq_row0, seq_ms, record_verify_topk, W);
  }
  const bool direct_gpu = experts_.can_direct_gpu_decode(R);
  run_batch_layer_post_attn(l, R, W, direct_gpu, true);
}

bool Hy4Engine::can_decode_graph(int R) const {
  static const bool enabled =
      !(getenv("HIVE_NO_GRAPH") && strcmp(getenv("HIVE_NO_GRAPH"), "0") != 0) &&
      !(getenv("HIVE_HY4_DECODE_GRAPH") && strcmp(getenv("HIVE_HY4_DECODE_GRAPH"), "0") == 0);
  if (!enabled || in_yield_ || g_prof().on || main_w_.streams_view != nullptr) return false;
  return experts_.can_direct_gpu_decode(R);
}

void Hy4Engine::invalidate_dec_graphs() {
  for (uint32_t idx : active_dec_graphs_) {
    auto& e = dec_graphs_[idx];
    if (e.exec) {
      cudaGraphExecDestroy(e.exec);
      e.exec = nullptr;
    }
    e = {};
  }
  active_dec_graphs_.clear();
}

void Hy4Engine::check_dec_graph_ptrs() {
  const void* sp = experts_.slots_dev();
  const void* dp = dequant_tmp_.p;
  const void* lp = logits_d_.p;
  if (sp != graph_slots_ptr_ || dp != graph_dequant_ptr_ || lp != graph_logits_ptr_ || kv_fmt_ != graph_kv_fmt_) {
    if (!active_dec_graphs_.empty()) {
      CUDA_CHECK(cudaStreamSynchronize(st_));
      invalidate_dec_graphs();
    }
    graph_slots_ptr_ = sp;
    graph_dequant_ptr_ = dp;
    graph_logits_ptr_ = lp;
    graph_kv_fmt_ = kv_fmt_;
  }
}

template <class Fn>
void Hy4Engine::run_dec_graph_seg(int seg, int R, bool copy_verify_h, int n_moe_layers, Fn&& body) {
  const bool is_tree = (seg >= 256);
  const int seg_local = is_tree ? (seg - 256) : seg;
  HIVE_CHECK(seg_local >= 0 && seg_local < dec_graph_seg_stride_ && R >= 0 && R <= kBatchMetaStride,
             "Hy4Engine::run_dec_graph_seg key out of range");
  const int seg_slot = (is_tree ? dec_graph_seg_stride_ : 0) + seg_local;
  const bool vh = (!is_tree && seg_local == static_cast<int>(sparse_layers_.size())) && copy_verify_h;
  const size_t idx = (static_cast<size_t>(seg_slot) * (kBatchMetaStride + 1) + static_cast<size_t>(R)) * 2u + (vh ? 1u : 0u);
  auto& g = dec_graphs_[idx];
  if (!g.seen || g.disabled) {
    if (!g.seen) {
      g.seen = true;
      active_dec_graphs_.push_back(static_cast<uint32_t>(idx));
    }
    g.n_moe_layers = n_moe_layers;
    ++dec_graph_eager_;
    body();
    experts_.record_direct_hit_stats(n_moe_layers, R);
    return;
  }
  if (!g.exec) {
    cudaGraph_t captured = nullptr;
    cudaError_t status = cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
      try {
        body();
      } catch (...) {
        cudaStreamEndCapture(st_, &captured);
        if (captured) cudaGraphDestroy(captured);
        (void)cudaGetLastError();
        throw;
      }
      status = cudaStreamEndCapture(st_, &captured);
      if (status == cudaSuccess) status = cudaGraphInstantiate(&g.exec, captured, 0);
      if (captured) CUDA_CHECK(cudaGraphDestroy(captured));
    }
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      g.disabled = true;
      ++dec_graph_eager_;
      body();
      experts_.record_direct_hit_stats(n_moe_layers, R);
      return;
    }
    g.n_moe_layers = n_moe_layers;
    ++dec_graph_captures_;
  }
  CUDA_CHECK(cudaGraphLaunch(g.exec, st_));
  ++dec_graph_replays_;
  experts_.record_direct_hit_stats(g.n_moe_layers, R);
}

void Hy4Engine::run_forward_batch_graphed(const int32_t* row_pos,
                                          Hy4Seq* const* uniq_seqs, int n_seqs, const int* seq_row0, const int* seq_ms,
                                          int R, bool record_verify_topk, bool copy_verify_h, WorkBufs& W) {
  check_dec_graph_ptrs();
  const Hy4Config& c = model_.cfg();
  const int n_sp = (int)sparse_layers_.size();

  auto run_head = [&] {
    hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), R, c.hidden, c.rms_eps, c.hc_eps,
                         W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
    if (copy_verify_h) {
      CUDA_CHECK(cudaMemcpyAsync(verify_h_d_.p, W.ln_d.p, (size_t)R * c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
    }
    hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), R, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
  };

  if (n_sp == 0) {
    int n_moe = 0;
    for (int l = 0; l < c.n_layers; ++l) if (model_.layer(l).is_moe) ++n_moe;
    run_dec_graph_seg(0, R, copy_verify_h, n_moe, [&] {
      const bool async_eng = launch_engram_uva_seg(0, c.n_layers - 1, R, W);
      hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), R, c.hidden, st_);
      hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), R, c.hidden, st_);
      for (int l = 0; l < c.n_layers; ++l) {
        if (c.engram_idx[l] >= 0) run_engram_layer_preloaded(c.engram_idx[l], R, W, async_eng);
        run_batch_layer_pre_attn(l, R, W);
        run_batch_layer_post_attn(l, R, W, true, false);
      }
      run_head();
    });
    return;
  }

  // Segment 0: embed -> [0 .. sp[0]-1] full -> sp[0] pre-attention
  {
    const int sp0 = sparse_layers_[0];
    int n_moe = 0;
    for (int l = 0; l < sp0; ++l) if (model_.layer(l).is_moe) ++n_moe;
    run_dec_graph_seg(0, R, copy_verify_h, n_moe, [&] {
      const bool async_eng = launch_engram_uva_seg(0, sp0, R, W);
      hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), R, c.hidden, st_);
      hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), R, c.hidden, st_);
      for (int l = 0; l < sp0; ++l) {
        if (c.engram_idx[l] >= 0) run_engram_layer_preloaded(c.engram_idx[l], R, W, async_eng);
        run_batch_layer_pre_attn(l, R, W);
        run_batch_layer_post_attn(l, R, W, true, false);
      }
      if (c.engram_idx[sp0] >= 0) run_engram_layer_preloaded(c.engram_idx[sp0], R, W, async_eng);
      run_batch_layer_pre_attn(sp0, R, W);
    });
  }

  // Segments 1 .. n_sp: dynamic sparse mid -> post-attention + intermediate SWA/Engram -> next sparse pre-attn or head
  for (int si = 0; si < n_sp; ++si) {
    const int cur_sp = sparse_layers_[si];
    run_batch_layer_sparse_mid(cur_sp, R, row_pos, uniq_seqs, n_seqs, seq_row0, seq_ms, record_verify_topk, W);

    const bool last_seg = (si + 1 == n_sp);
    const int next_sp = last_seg ? c.n_layers : sparse_layers_[si + 1];
    int n_moe = model_.layer(cur_sp).is_moe ? 1 : 0;
    for (int l = cur_sp + 1; l < next_sp; ++l) if (model_.layer(l).is_moe) ++n_moe;
    run_dec_graph_seg(si + 1, R, copy_verify_h, n_moe, [&] {
      const bool async_eng = launch_engram_uva_seg(cur_sp + 1, last_seg ? (c.n_layers - 1) : next_sp, R, W);
      run_batch_layer_post_attn(cur_sp, R, W, true, false);
      for (int l = cur_sp + 1; l < next_sp; ++l) {
        if (c.engram_idx[l] >= 0) run_engram_layer_preloaded(c.engram_idx[l], R, W, async_eng);
        run_batch_layer_pre_attn(l, R, W);
        run_batch_layer_post_attn(l, R, W, true, false);
      }
      if (!last_seg) {
        if (c.engram_idx[next_sp] >= 0) run_engram_layer_preloaded(c.engram_idx[next_sp], R, W, async_eng);
        run_batch_layer_pre_attn(next_sp, R, W);
      } else {
        run_head();
      }
    });
  }
}

void Hy4Engine::decode_batch(std::vector<Hy4Seq*>& seqs, const int32_t* ids_h) {
  const int B = (int)seqs.size();
  HIVE_CHECK(B >= 1 && B <= 32, "Hy4Engine::decode_batch B out of range");
  const Hy4Config& c = model_.cfg();
  WorkBufs& W = wb();

  int32_t t0[32], t1[32], t2[32], row_pos[32];
  int seq_row0[32], seq_ms[32];
  for (int m = 0; m < B; ++m) {
    Hy4Seq& s = *seqs[m];
    kv_reserve(s, s.pos + 1);
    W.ids_h[m] = ids_h[m];
    row_pos[m] = (int32_t)s.pos;
    seq_row0[m] = m;
    seq_ms[m] = 1;
    const int32_t rp = (int32_t)(s.pos + s.rope_delta);
    W.pos3d_h[3 * m + 0] = rp;
    W.pos3d_h[3 * m + 1] = rp;
    W.pos3d_h[3 * m + 2] = rp;
    s.tokens.push_back(ids_h[m]);
    s.pos_3d_h.push_back({rp, rp, rp});
    CUDA_CHECK(cudaMemcpyAsync(s.pos_3d_d.as<int32_t>() + s.pos * 3, &W.pos3d_h[3 * m], 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    const int64_t idx = s.pos;
    t0[m] = s.tokens[idx];
    t1[m] = (idx >= 1) ? s.tokens[idx - 1] : c.engram_pad_id;
    t2[m] = (idx >= 2) ? s.tokens[idx - 2] : c.engram_pad_id;
  }

  CUDA_CHECK(cudaMemcpyAsync(W.ids_d.p, W.ids_h, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.pos3d_d.p, W.pos3d_h, (size_t)B * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));

  prepare_rope(W, B, seqs.data(), B, row_pos, seq_ms);
  prepare_batch_meta(W, seqs.data(), B, row_pos);
  if (can_decode_graph(B)) {
    prepare_engram_batch(W, B, t0, t1, t2);
    ensure_logits_buf(B);
    run_forward_batch_graphed(row_pos, seqs.data(), B, seq_row0, seq_ms, B, false, false, W);
    for (int m = 0; m < B; ++m) {
      Hy4Seq& s = *seqs[m];
      if (s.h_last.p) {
        CUDA_CHECK(cudaMemcpyAsync(s.h_last.p, W.ln_d.as<bf16>() + (size_t)m * c.hidden, (size_t)c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
        s.h_last_valid = true;
      }
      s.pos += 1;
    }
  } else {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), B, c.hidden, st_);
    hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), B, c.hidden, st_);
    prepare_engram_batch(W, B, t0, t1, t2);
    const bool async_eng = launch_engram_uva_seg(0, c.n_layers - 1, B, W);

    for (int l = 0; l < c.n_layers; ++l) {
      if (c.engram_idx[l] >= 0) {
        run_engram_layer_preloaded(c.engram_idx[l], B, W, async_eng);
      }
      run_layer_batch(row_pos, seqs.data(), B, seq_row0, seq_ms, l, B, false, W);
    }

    // Final hc_head + norm + lm_head for all B rows
    {
      ProfTick pt(g_prof().head, st_);
      hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), B, c.hidden, c.rms_eps, c.hc_eps,
                           W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
      for (int m = 0; m < B; ++m) {
        Hy4Seq& s = *seqs[m];
        if (s.h_last.p) {
          CUDA_CHECK(cudaMemcpyAsync(s.h_last.p, W.ln_d.as<bf16>() + (size_t)m * c.hidden, (size_t)c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
          s.h_last_valid = true;
        }
        s.pos += 1;
      }
      ensure_logits_buf(B);
      hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), B, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
    }
  }
  experts_.after_step(B, st_);
  if (g_prof().on) {
    g_prof().steps += 1;
    g_prof().rows += B;
    if (g_prof().steps >= 20) {
      g_prof().dump("decode", experts_);
      g_prof().reset();
    }
  }
}

void Hy4Engine::verify(Hy4Seq& seq, const int32_t* ids_h, int M) {
  HIVE_CHECK(M >= 1 && M <= 8, "Hy4Engine::verify M out of range");
  const Hy4Config& c = model_.cfg();
  kv_reserve(seq, seq.pos + M);
  WorkBufs& W = wb();

  seq.pre_verify_pos = seq.pos;
  seq.pre_verify_rope_delta = seq.rope_delta;
  const int pos0 = (int)seq.pos;

  int32_t t0[8], t1[8], t2[8], row_pos[8];
  Hy4Seq* row_seqs[8];
  for (int m = 0; m < M; ++m) {
    W.ids_h[m] = ids_h[m];
    W.idx_qslots_h[m] = pos0 + m;
    row_pos[m] = pos0 + m;
    row_seqs[m] = &seq;
    const int32_t rp = (int32_t)(seq.pos + m + seq.rope_delta);
    W.pos3d_h[3 * m + 0] = rp;
    W.pos3d_h[3 * m + 1] = rp;
    W.pos3d_h[3 * m + 2] = rp;
    seq.tokens.push_back(ids_h[m]);
    seq.pos_3d_h.push_back({rp, rp, rp});
  }
  for (int m = 0; m < M; ++m) {
    const int64_t s = (int64_t)pos0 + m;
    t0[m] = seq.tokens[s];
    t1[m] = (s >= 1) ? seq.tokens[s - 1] : c.engram_pad_id;
    t2[m] = (s >= 2) ? seq.tokens[s - 2] : c.engram_pad_id;
  }

  CUDA_CHECK(cudaMemcpyAsync(seq.pos_3d_d.as<int32_t>() + (size_t)pos0 * 3, W.pos3d_h, (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.ids_d.p, W.ids_h, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.pos3d_d.p, W.pos3d_h, (size_t)M * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.idx_qslots_d.p, W.idx_qslots_h, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, st_));

  Hy4Seq* one_seq = &seq;
  prepare_rope(W, M, &one_seq, 1, &pos0, &M);
  if (can_decode_graph(M)) {
    const int seq_row0 = 0;
    const int seq_ms = M;
    prepare_batch_meta(W, row_seqs, M, row_pos);
    prepare_engram_batch(W, M, t0, t1, t2);
    ensure_logits_buf(M);
    run_forward_batch_graphed(row_pos, &one_seq, 1, &seq_row0, &seq_ms, M, true, true, W);
  } else {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), M, c.hidden, st_);
    hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), M, c.hidden, st_);
    prepare_engram_batch(W, M, t0, t1, t2);
    const bool async_eng = launch_engram_uva_seg(0, c.n_layers - 1, M, W);

    for (int l = 0; l < c.n_layers; ++l) {
      if (c.engram_idx[l] >= 0) {
        run_engram_layer_preloaded(c.engram_idx[l], M, W, async_eng);
      }
      run_layer_single(seq, l, M, pos0, true, true, W);
    }

    // Final hc_head + norm + lm_head for all M verify rows
    {
      ProfTick pt(g_prof().head, st_);
      hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), M, c.hidden, c.rms_eps, c.hc_eps,
                           W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
      CUDA_CHECK(cudaMemcpyAsync(verify_h_d_.p, W.ln_d.p, (size_t)M * c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
      ensure_logits_buf(M);
      hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), M, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
    }
  }
  seq.pos = pos0 + M;
  experts_.after_step(M, st_);
  if (g_prof().on) {
    g_prof().steps += 1;
    g_prof().rows += M;
    if (g_prof().steps >= 20) {
      g_prof().dump("verify", experts_);
      g_prof().reset();
    }
  }
}

void Hy4Engine::rollback(Hy4Seq& seq, int n_keep) {
  const Hy4Config& c = model_.cfg();
  HIVE_CHECK(n_keep >= 1 && seq.pre_verify_pos + n_keep <= seq.pos, "Hy4Engine::rollback invalid n_keep");
  if (seq.h_last.p) {
    CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, verify_h_d_.as<bf16>() + (size_t)(n_keep - 1) * c.hidden,
                               (size_t)c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
    seq.h_last_valid = true;
  }
  seq.pos = seq.pre_verify_pos + n_keep;
  seq.rope_delta = seq.pre_verify_rope_delta;
  seq.tokens.resize((size_t)seq.pos);
  seq.pos_3d_h.resize((size_t)seq.pos);
  seq.forget_images_above(seq.pos);
  // Zero-copy rollback: 32 slots retain the old partial group plus <=8
  // speculative rows. Rejected complete groups are simply pooled again.
  for (int si = 0; si < c.n_sparse; ++si) {
    seq.sp_grp_done[si] = std::min<int64_t>(seq.sp_grp_done[si], seq.pos / c.index_kpool);
  }
  for (int dslot = 0; dslot < (int)seq.dfly_last_topk.size() && dslot < (int)verify_topk_d_.size(); ++dslot) {
    if (seq.pos <= c.index_topk || verify_topk_used_[dslot][n_keep - 1] == 0) {
      seq.dfly_last_topk_n[dslot] = 0;
    } else {
      CUDA_CHECK(cudaMemcpyAsync(seq.dfly_last_topk[dslot].p,
                                 verify_topk_d_[dslot].as<int32_t>() + (size_t)(n_keep - 1) * c.index_topk,
                                 (size_t)c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
      seq.dfly_last_topk_n[dslot] = c.index_topk;
    }
  }
  seq.dfly_topk_pos = seq.pos - 1;
}

void Hy4Engine::verify_batch(const std::vector<VerifySeqPart>& parts) {
  const int S = (int)parts.size();
  HIVE_CHECK(S >= 1, "Hy4Engine::verify_batch empty parts");
  int R = 0;
  for (const auto& p : parts) {
    HIVE_CHECK(p.seq != nullptr && p.ids != nullptr && p.M >= 1 && p.M <= 8, "Hy4Engine::verify_batch invalid part");
    R += p.M;
  }
  HIVE_CHECK(R >= 1 && R <= kBatchMetaStride, "Hy4Engine::verify_batch total rows exceeds kBatchMetaStride");

  const Hy4Config& c = model_.cfg();
  WorkBufs& W = wb();

  last_vb_seqs_.resize(S);
  last_vb_row0_.resize(S);
  last_vb_ms_.resize(S);
  Hy4Seq* row_seqs[kBatchMetaStride];
  int32_t row_pos[kBatchMetaStride], t0[kBatchMetaStride], t1[kBatchMetaStride], t2[kBatchMetaStride];
  int seq_pos0[kBatchMetaStride];

  int r = 0;
  for (int s = 0; s < S; ++s) {
    Hy4Seq& seq = *parts[s].seq;
    const int ms = parts[s].M;
    kv_reserve(seq, seq.pos + ms);
    seq.pre_verify_pos = seq.pos;
    seq.pre_verify_rope_delta = seq.rope_delta;

    last_vb_seqs_[s] = &seq;
    last_vb_row0_[s] = r;
    last_vb_ms_[s] = ms;
    const int64_t pos0 = seq.pos;
    seq_pos0[s] = (int)pos0;

    for (int j = 0; j < ms; ++j) {
      const int row = r + j;
      W.ids_h[row] = parts[s].ids[j];
      row_seqs[row] = &seq;
      row_pos[row] = (int32_t)(pos0 + j);
      const int32_t rp = (int32_t)(pos0 + j + seq.rope_delta);
      W.pos3d_h[3 * row + 0] = rp;
      W.pos3d_h[3 * row + 1] = rp;
      W.pos3d_h[3 * row + 2] = rp;
      seq.tokens.push_back(parts[s].ids[j]);
      seq.pos_3d_h.push_back({rp, rp, rp});
    }
    for (int j = 0; j < ms; ++j) {
      const int row = r + j;
      const int64_t idx = pos0 + j;
      t0[row] = seq.tokens[idx];
      t1[row] = (idx >= 1) ? seq.tokens[idx - 1] : c.engram_pad_id;
      t2[row] = (idx >= 2) ? seq.tokens[idx - 2] : c.engram_pad_id;
    }
    CUDA_CHECK(cudaMemcpyAsync(seq.pos_3d_d.as<int32_t>() + (size_t)pos0 * 3,
                               W.pos3d_h + (size_t)r * 3, (size_t)ms * 3 * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st_));
    r += ms;
  }

  CUDA_CHECK(cudaMemcpyAsync(W.ids_d.p, W.ids_h, (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.pos3d_d.p, W.pos3d_h, (size_t)R * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));

  prepare_rope(W, R, last_vb_seqs_.data(), S, seq_pos0, last_vb_ms_.data());
  prepare_batch_meta(W, row_seqs, R, row_pos);
  if (can_decode_graph(R)) {
    prepare_engram_batch(W, R, t0, t1, t2);
    ensure_logits_buf(R);
    run_forward_batch_graphed(row_pos, last_vb_seqs_.data(), S, last_vb_row0_.data(), last_vb_ms_.data(), R, true, true, W);
  } else {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), R, c.hidden, st_);
    hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), R, c.hidden, st_);
    prepare_engram_batch(W, R, t0, t1, t2);
    const bool async_eng = launch_engram_uva_seg(0, c.n_layers - 1, R, W);

    for (int l = 0; l < c.n_layers; ++l) {
      if (c.engram_idx[l] >= 0) {
        run_engram_layer_preloaded(c.engram_idx[l], R, W, async_eng);
      }
      run_layer_batch(row_pos, last_vb_seqs_.data(), S, last_vb_row0_.data(), last_vb_ms_.data(), l, R, true, W);
    }

    {
      ProfTick pt(g_prof().head, st_);
      hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), R, c.hidden, c.rms_eps, c.hc_eps,
                           W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
      CUDA_CHECK(cudaMemcpyAsync(verify_h_d_.p, W.ln_d.p, (size_t)R * c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
      ensure_logits_buf(R);
      hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), R, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
    }
  }

  for (int s = 0; s < S; ++s) {
    last_vb_seqs_[s]->pos = last_vb_seqs_[s]->pre_verify_pos + last_vb_ms_[s];
  }

  experts_.after_step(R, st_);
  if (g_prof().on) {
    g_prof().steps += 1;
    g_prof().rows += R;
    if (g_prof().steps >= 20) {
      g_prof().dump("vbatch", experts_);
      g_prof().reset();
    }
  }
}

void Hy4Engine::rollback_batch(const std::vector<int>& n_keep) {
  const Hy4Config& c = model_.cfg();
  const int S = (int)last_vb_seqs_.size();
  HIVE_CHECK((int)n_keep.size() == S, "Hy4Engine::rollback_batch size mismatch");
  for (int s = 0; s < S; ++s) {
    Hy4Seq& seq = *last_vb_seqs_[s];
    const int keep = n_keep[s];
    HIVE_CHECK(keep >= 1 && keep <= last_vb_ms_[s] && seq.pre_verify_pos + keep <= seq.pos,
               "Hy4Engine::rollback_batch invalid n_keep");
    const int keep_row = last_vb_row0_[s] + keep - 1;
    if (seq.h_last.p) {
      CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, verify_h_d_.as<bf16>() + (size_t)keep_row * c.hidden,
                                 (size_t)c.hidden * 2, cudaMemcpyDeviceToDevice, st_));
      seq.h_last_valid = true;
    }
    seq.pos = seq.pre_verify_pos + keep;
    seq.rope_delta = seq.pre_verify_rope_delta;
    seq.tokens.resize((size_t)seq.pos);
    seq.pos_3d_h.resize((size_t)seq.pos);
    seq.forget_images_above(seq.pos);
    for (int si = 0; si < c.n_sparse; ++si) {
      seq.sp_grp_done[si] = std::min<int64_t>(seq.sp_grp_done[si], seq.pos / c.index_kpool);
    }
    for (int dslot = 0; dslot < (int)seq.dfly_last_topk.size() && dslot < (int)verify_topk_d_.size(); ++dslot) {
      if (seq.pos <= c.index_topk || verify_topk_used_[dslot][keep_row] == 0) {
        seq.dfly_last_topk_n[dslot] = 0;
      } else {
        CUDA_CHECK(cudaMemcpyAsync(seq.dfly_last_topk[dslot].p,
                                   verify_topk_d_[dslot].as<int32_t>() + (size_t)keep_row * c.index_topk,
                                   (size_t)c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
        seq.dfly_last_topk_n[dslot] = c.index_topk;
      }
    }
    seq.dfly_topk_pos = seq.pos - 1;
  }
}

void Hy4Engine::dfly_draft(const Hy4Seq& seq, int32_t anchor_tok, int n_drafts,
                           std::vector<int32_t>& out_tokens, std::vector<float>& out_conf,
                           const Hy4DraftSampling* sd, std::vector<hive::spec::Dist>* out_qd) {
  if (!dfly_ || !dfly_->enabled()) {
    out_tokens.clear();
    out_conf.clear();
    if (out_qd) out_qd->clear();
    return;
  }
  ProfTick pt(g_prof().dfly, st_);
  dfly_->draft(seq, anchor_tok, n_drafts, out_tokens, out_conf, *blas_, dequant_tmp_, st_, sd, out_qd);
}

int Hy4Engine::dfly_draft_stage(const Hy4Seq& seq, int32_t anchor_tok, int k0, int k1, int total_steps,
                                std::vector<int32_t>& out_tokens, std::vector<float>& out_conf,
                                const Hy4DraftSampling* sd, std::vector<hive::spec::Dist>* out_qd) {
  if (!dfly_ || !dfly_->enabled()) return 0;
  ProfTick pt(g_prof().dfly, st_);
  return dfly_->draft_stage(seq, anchor_tok, k0, k1, total_steps, out_tokens, out_conf, *blas_, dequant_tmp_, st_, sd, out_qd);
}

void Hy4Engine::dfly_draft_batch(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                                 std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf) {
  if (!dfly_ || !dfly_->enabled()) {
    out_tokens.assign(seqs.size(), {});
    out_conf.assign(seqs.size(), {});
    return;
  }
  ProfTick pt(g_prof().dfly, st_);
  dfly_->draft_batch(seqs, anchor_toks, n_drafts, out_tokens, out_conf, *blas_, dequant_tmp_, st_);
}

void Hy4Engine::dfly_draft_batch_sampled(const std::vector<const Hy4Seq*>& seqs, const std::vector<int32_t>& anchor_toks, int n_drafts,
                                         const std::vector<Hy4DraftSampling>& sd,
                                         std::vector<std::vector<int32_t>>& out_tokens, std::vector<std::vector<float>>& out_conf,
                                         std::vector<std::vector<hive::spec::Dist>>& out_qd) {
  if (!dfly_ || !dfly_->enabled()) {
    out_tokens.assign(seqs.size(), {});
    out_conf.assign(seqs.size(), {});
    out_qd.assign(seqs.size(), {});
    return;
  }
  ProfTick pt(g_prof().dfly, st_);
  dfly_->draft_batch_sampled(seqs, anchor_toks, n_drafts, sd, out_tokens, out_conf, out_qd, *blas_, dequant_tmp_, st_);
}

bool Hy4Engine::dfly_draft_tree(const Hy4Seq& seq, int32_t anchor_tok, const std::vector<int32_t>* sfx,
                                int budget, int max_depth, float sample_temp, std::mt19937_64* sample_rng,
                                hive::tree::DraftTree& out_tree, const hive::tree::TreeBuildOpts* opts) {
  if (!dfly_ || !dfly_->enabled()) {
    out_tree.reset(anchor_tok);
    if (sfx && !sfx->empty()) hive::tree::merge_suffix_branch(out_tree, *sfx, budget);
    return out_tree.size() >= 2;
  }
  ProfTick pt(g_prof().dfly, st_);
  return dfly_->propose_tree(seq, anchor_tok, sfx, budget, max_depth, sample_temp, sample_rng,
                             out_tree, *blas_, dequant_tmp_, st_, opts);
}

void Hy4Engine::ensure_tree_bufs() {
  if (tree_bufs_ready_) return;
  const Hy4Config& c = model_.cfg();
  constexpr size_t cap = static_cast<size_t>(hive::tree::kMaxTreeNodes);
  tree_swa_kvc_d_.resize(c.n_swa);
  tree_swa_kpe_d_.resize(c.n_swa);
  for (int wi = 0; wi < c.n_swa; ++wi) {
    alloc_dev(tree_swa_kvc_d_[wi], cap * c.kv_lora * sizeof(bf16));
    alloc_dev(tree_swa_kpe_d_[wi], cap * c.qk_rope * sizeof(bf16));
  }
  tree_sp_kvc_d_.resize(c.n_sparse);
  tree_sp_kpe_d_.resize(c.n_sparse);
  tree_sp_idx_tok_d_.resize(c.n_sparse);
  for (int si = 0; si < c.n_sparse; ++si) {
    alloc_dev(tree_sp_kvc_d_[si], cap * c.kv_lora * sizeof(bf16));
    alloc_dev(tree_sp_kpe_d_[si], cap * c.qk_rope * sizeof(bf16));
    alloc_dev(tree_sp_idx_tok_d_[si], cap * c.index_dim * sizeof(bf16));
  }
  alloc_dev(tree_depth_d_, cap * sizeof(int16_t));
  alloc_dev(tree_anc_mask_d_, cap * sizeof(uint64_t));
  alloc_dev(tree_acc_d_, cap * sizeof(int16_t));
  // Pre-allocate Split-K attention scratch outside CUDA Graph capture.
  (void)hy4_dfly_mla_splits(1, 1, 64, 2048);
  tree_bufs_ready_ = true;
}

void Hy4Engine::run_tree_layer_pre_attn(int l, int B, WorkBufs& W) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;
  const int nh = lw.attn.n_heads;
  const float scale = 1.0f / std::sqrt((float)c.qk_head);
  const float theta = lw.attn.is_swa ? c.swa_rope_theta : c.sparse_rope_theta;

  hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_attn, lw.in_norm.as<bf16>(), B, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                      W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  hy4_linear_triple(lw.attn.linear_gate, lw.attn.q_a, lw.attn.kv_a, W.ln_d.as<bf16>(), B,
                    W.attn_gate_d.as<bf16>(), W.q_a_d.as<bf16>(), W.kv_a_d.as<bf16>(), *blas_, dequant_tmp_, st_);
  hy4_rmsnorm(W.q_a_d.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), W.q_a_d.as<bf16>(), B, c.q_lora, c.rms_eps, st_);
  hy4_linear(lw.attn.q_b, W.q_a_d.as<bf16>(), B, W.q_b_d.as<bf16>(), *blas_, dequant_tmp_, st_);

  bf16* dst_kvc = lw.attn.is_swa ? tree_swa_kvc_d_[c.swa_idx[l]].as<bf16>() : tree_sp_kvc_d_[c.sparse_idx[l]].as<bf16>();
  bf16* dst_kpe = lw.attn.is_swa ? tree_swa_kpe_d_[c.swa_idx[l]].as<bf16>() : tree_sp_kpe_d_[c.sparse_idx[l]].as<bf16>();
  hy4_split_kv_a_norm(W.kv_a_d.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), dst_kvc, dst_kpe, B, c.rms_eps, st_);
  compute_q_abs(W.q_b_d.as<bf16>(), B, nh, lw.attn.w_uk.as<bf16>(), W.q_nope_d.as<bf16>(), W.q_pe_d.as<bf16>(), W.q_abs_d.as<bf16>());
  hy4_mrope_inplace(W.q_pe_d.as<bf16>(), nh, c.qk_rope, 0, dst_kpe, c.qk_rope, 0,
                    W.pos3d_d.as<int32_t>(), B, theta, c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_,
                    rope_cache_on() ? (lw.attn.is_swa ? W.rope_swa_d : W.rope_sparse_d).as<float2>() : nullptr);

  if (lw.attn.is_swa) {
    const BatchMeta* meta = W.batch_meta_d.as<BatchMeta>() + l;
    hy4_mla_swa_tree_attn_graphed(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(),
                                  meta->kv_c, meta->k_pe, dst_kvc, dst_kpe,
                                  W.idx_qslots_d.as<int32_t>(),
                                  tree_depth_d_.as<int16_t>(), tree_anc_mask_d_.as<uint64_t>(),
                                  lw.attn.sinks.as<float>(), B, Hy4Seq::kSwaRing, c.sliding_window,
                                  nh, scale, W.o_lat_d.as<bf16>(), st_);
  }
}

void Hy4Engine::run_tree_layer_sparse_mid(Hy4Seq& seq, int l, int B, int pos0, int max_depth, WorkBufs& W) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;
  const int nh = lw.attn.n_heads;
  const float scale = 1.0f / std::sqrt((float)c.qk_head);
  const int si = c.sparse_idx[l];

  const int g_hist = static_cast<int>(seq.sp_grp_done[si]);
  const int hist_grouped_end = g_hist * c.index_kpool;
  const int max_kv_len = pos0 + max_depth + 1;
  const int32_t* topk_ptr = nullptr;
  {
    ProfTick pt(g_prof().indexer, st_);
    const Hy4IndexerWeights& iw = *lw.attn.indexer;
    bf16* dst_idx_tok = tree_sp_idx_tok_d_[si].as<bf16>();
    hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.tok_k_proj.as<bf16>(), dst_idx_tok, B, c.index_dim, H, *blas_, st_);
    hy4_rmsnorm(dst_idx_tok, iw.tok_k_norm.as<bf16>(), dst_idx_tok, B, c.index_dim, c.rms_eps, st_);

    if (max_kv_len > c.index_topk && g_hist > 0) {
      hy4_bf16_gemv(W.q_a_d.as<bf16>(), iw.q_proj.as<bf16>(), W.idx_q_d.as<bf16>(), B, c.index_heads * c.index_dim, c.q_lora, *blas_, st_);
      hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.head_w_proj.as<bf16>(), W.idx_hw_d.as<bf16>(), B, c.index_heads, H, *blas_, st_);
      hy4_mrope_inplace(W.idx_q_d.as<bf16>(), c.index_heads, c.index_dim, c.index_dim - c.qk_rope,
                        nullptr, 0, 0, W.pos3d_d.as<int32_t>(), B, c.sparse_rope_theta,
                        c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_,
                        rope_cache_on() ? W.rope_sparse_d.as<float2>() : nullptr);
      indexer_score_select(W, seq.sp_idx_grp[si].p, W.idx_qslots_d.as<int32_t>(), 0, B, g_hist);
      topk_ptr = W.idx_topk_d.as<int32_t>();
    }

    const int dslot = layer_to_dfly_slot_[l];
    if (dslot >= 0 && dslot < (int)verify_topk_d_.size()) {
      if (topk_ptr != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(verify_topk_d_[dslot].p, topk_ptr,
                                   (size_t)B * c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
        for (int m = 0; m < B; ++m) verify_topk_used_[dslot][m] = 1;
      } else {
        for (int m = 0; m < B; ++m) verify_topk_used_[dslot][m] = 0;
      }
    }
  }

  {
    ProfTick pt(g_prof().attn_core, st_);
    hy4_mla_sparse_tree_attn(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(),
                             seq.sp_kv_c[si].p, seq.sp_k_pe[si].as<bf16>(),
                             tree_sp_kvc_d_[si].as<bf16>(), tree_sp_kpe_d_[si].as<bf16>(),
                             tree_depth_d_.as<int16_t>(), tree_anc_mask_d_.as<uint64_t>(),
                             lw.attn.sinks.as<float>(), topk_ptr, c.index_topk,
                             hist_grouped_end, B, pos0, nh, scale, W.o_lat_d.as<bf16>(), st_, kv_fmt_);
  }
}

void Hy4Engine::run_verify_tree_graphed(Hy4Seq& seq, int B, int pos0, int max_depth, WorkBufs& W) {
  check_dec_graph_ptrs();
  const Hy4Config& c = model_.cfg();
  const int n_sp = static_cast<int>(sparse_layers_.size());
  constexpr int kTreeSegBase = 256;  // disjoint segment namespace in `dec_graphs_`

  auto run_head = [&] {
    hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), B, c.hidden, c.rms_eps, c.hc_eps,
                         W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
    CUDA_CHECK(cudaMemcpyAsync(verify_h_d_.p, W.ln_d.p, (size_t)B * c.hidden * sizeof(bf16), cudaMemcpyDeviceToDevice, st_));
    hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), B, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
  };

  if (n_sp == 0) {
    int n_moe = 0;
    for (int l = 0; l < c.n_layers; ++l) if (model_.layer(l).is_moe) ++n_moe;
    run_dec_graph_seg(kTreeSegBase, B, false, n_moe, [&] {
      const bool async_eng = launch_engram_uva_seg(0, c.n_layers - 1, B, W);
      hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), B, c.hidden, st_);
      hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), B, c.hidden, st_);
      for (int l = 0; l < c.n_layers; ++l) {
        if (c.engram_idx[l] >= 0) run_engram_layer_preloaded(c.engram_idx[l], B, W, async_eng);
        run_tree_layer_pre_attn(l, B, W);
        run_batch_layer_post_attn(l, B, W, true, false);
      }
      run_head();
    });
    return;
  }

  {
    const int sp0 = sparse_layers_[0];
    int n_moe = 0;
    for (int l = 0; l < sp0; ++l) if (model_.layer(l).is_moe) ++n_moe;
    run_dec_graph_seg(kTreeSegBase, B, false, n_moe, [&] {
      const bool async_eng = launch_engram_uva_seg(0, sp0, B, W);
      hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), B, c.hidden, st_);
      hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), B, c.hidden, st_);
      for (int l = 0; l < sp0; ++l) {
        if (c.engram_idx[l] >= 0) run_engram_layer_preloaded(c.engram_idx[l], B, W, async_eng);
        run_tree_layer_pre_attn(l, B, W);
        run_batch_layer_post_attn(l, B, W, true, false);
      }
      if (c.engram_idx[sp0] >= 0) run_engram_layer_preloaded(c.engram_idx[sp0], B, W, async_eng);
      run_tree_layer_pre_attn(sp0, B, W);
    });
  }

  for (int si = 0; si < n_sp; ++si) {
    const int cur_sp = sparse_layers_[si];
    run_tree_layer_sparse_mid(seq, cur_sp, B, pos0, max_depth, W);

    const bool last_seg = (si + 1 == n_sp);
    const int next_sp = last_seg ? c.n_layers : sparse_layers_[si + 1];
    int n_moe = model_.layer(cur_sp).is_moe ? 1 : 0;
    for (int l = cur_sp + 1; l < next_sp; ++l) if (model_.layer(l).is_moe) ++n_moe;
    run_dec_graph_seg(kTreeSegBase + si + 1, B, false, n_moe, [&] {
      const bool async_eng = launch_engram_uva_seg(cur_sp + 1, last_seg ? (c.n_layers - 1) : next_sp, B, W);
      run_batch_layer_post_attn(cur_sp, B, W, true, false);
      for (int l = cur_sp + 1; l < next_sp; ++l) {
        if (c.engram_idx[l] >= 0) run_engram_layer_preloaded(c.engram_idx[l], B, W, async_eng);
        run_tree_layer_pre_attn(l, B, W);
        run_batch_layer_post_attn(l, B, W, true, false);
      }
      if (!last_seg) {
        if (c.engram_idx[next_sp] >= 0) run_engram_layer_preloaded(c.engram_idx[next_sp], B, W, async_eng);
        run_tree_layer_pre_attn(next_sp, B, W);
      } else {
        run_head();
      }
    });
  }
}

void Hy4Engine::run_layer_tree(Hy4Seq& seq, int l, int B, int pos0, int max_depth, WorkBufs& W) {
  const Hy4Config& c = model_.cfg();
  const Hy4LayerWeights& lw = model_.layer(l);
  const int H = c.hidden;

  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_attn, lw.in_norm.as<bf16>(), B, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                        W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  }

  const int nh = lw.attn.n_heads;
  const float scale = 1.0f / std::sqrt((float)c.qk_head);
  const float theta = lw.attn.is_swa ? c.swa_rope_theta : c.sparse_rope_theta;

  bf16* dst_kvc = lw.attn.is_swa ? tree_swa_kvc_d_[c.swa_idx[l]].as<bf16>() : tree_sp_kvc_d_[c.sparse_idx[l]].as<bf16>();
  bf16* dst_kpe = lw.attn.is_swa ? tree_swa_kpe_d_[c.swa_idx[l]].as<bf16>() : tree_sp_kpe_d_[c.sparse_idx[l]].as<bf16>();
  {
    ProfTick pt(g_prof().attn_proj, st_);
    hy4_linear_triple(lw.attn.linear_gate, lw.attn.q_a, lw.attn.kv_a, W.ln_d.as<bf16>(), B,
                      W.attn_gate_d.as<bf16>(), W.q_a_d.as<bf16>(), W.kv_a_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    hy4_rmsnorm(W.q_a_d.as<bf16>(), lw.attn.q_a_norm.as<bf16>(), W.q_a_d.as<bf16>(), B, c.q_lora, c.rms_eps, st_);
    hy4_linear(lw.attn.q_b, W.q_a_d.as<bf16>(), B, W.q_b_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    hy4_split_kv_a_norm(W.kv_a_d.as<bf16>(), lw.attn.kv_a_norm.as<bf16>(), dst_kvc, dst_kpe, B, c.rms_eps, st_);
    compute_q_abs(W.q_b_d.as<bf16>(), B, nh, lw.attn.w_uk.as<bf16>(), W.q_nope_d.as<bf16>(), W.q_pe_d.as<bf16>(), W.q_abs_d.as<bf16>());
    hy4_mrope_inplace(W.q_pe_d.as<bf16>(), nh, c.qk_rope, 0, dst_kpe, c.qk_rope, 0,
                      W.pos3d_d.as<int32_t>(), B, theta, c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_,
                      rope_cache_on() ? (lw.attn.is_swa ? W.rope_swa_d : W.rope_sparse_d).as<float2>() : nullptr);
  }

  if (lw.attn.is_swa) {
    ProfTick pt(g_prof().attn_core, st_);
    const int wi = c.swa_idx[l];
    hy4_mla_swa_tree_attn(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(),
                          seq.swa_kv_c[wi].as<bf16>(), seq.swa_k_pe[wi].as<bf16>(),
                          dst_kvc, dst_kpe,
                          tree_depth_d_.as<int16_t>(), tree_anc_mask_d_.as<uint64_t>(),
                          lw.attn.sinks.as<float>(), B, pos0, Hy4Seq::kSwaRing, c.sliding_window,
                          nh, scale, W.o_lat_d.as<bf16>(), st_);
  } else {
    const int si = c.sparse_idx[l];

    const int g_hist = static_cast<int>(seq.sp_grp_done[si]);
    const int hist_grouped_end = g_hist * c.index_kpool;
    const int max_kv_len = pos0 + max_depth + 1;
    const int32_t* topk_ptr = nullptr;
    {
      ProfTick pt(g_prof().indexer, st_);
      const Hy4IndexerWeights& iw = *lw.attn.indexer;
      bf16* dst_idx_tok = tree_sp_idx_tok_d_[si].as<bf16>();
      hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.tok_k_proj.as<bf16>(), dst_idx_tok, B, c.index_dim, H, *blas_, st_);
      hy4_rmsnorm(dst_idx_tok, iw.tok_k_norm.as<bf16>(), dst_idx_tok, B, c.index_dim, c.rms_eps, st_);

      if (max_kv_len > c.index_topk && g_hist > 0) {
        hy4_bf16_gemv(W.q_a_d.as<bf16>(), iw.q_proj.as<bf16>(), W.idx_q_d.as<bf16>(), B, c.index_heads * c.index_dim, c.q_lora, *blas_, st_);
        hy4_bf16_gemv(W.ln_d.as<bf16>(), iw.head_w_proj.as<bf16>(), W.idx_hw_d.as<bf16>(), B, c.index_heads, H, *blas_, st_);
        hy4_mrope_inplace(W.idx_q_d.as<bf16>(), c.index_heads, c.index_dim, c.index_dim - c.qk_rope,
                          nullptr, 0, 0, W.pos3d_d.as<int32_t>(), B, c.sparse_rope_theta,
                          c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], st_,
                          rope_cache_on() ? W.rope_sparse_d.as<float2>() : nullptr);
        indexer_score_select(W, seq.sp_idx_grp[si].p, W.idx_qslots_d.as<int32_t>(), 0, B, g_hist);
        topk_ptr = W.idx_topk_d.as<int32_t>();
      }

      const int dslot = layer_to_dfly_slot_[l];
      if (dslot >= 0 && dslot < (int)verify_topk_d_.size()) {
        if (topk_ptr != nullptr) {
          CUDA_CHECK(cudaMemcpyAsync(verify_topk_d_[dslot].p, topk_ptr,
                                     (size_t)B * c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
          for (int m = 0; m < B; ++m) verify_topk_used_[dslot][m] = 1;
        } else {
          for (int m = 0; m < B; ++m) verify_topk_used_[dslot][m] = 0;
        }
      }
    }

    {
      ProfTick pt(g_prof().attn_core, st_);
      hy4_mla_sparse_tree_attn(W.q_abs_d.as<bf16>(), W.q_pe_d.as<bf16>(),
                               seq.sp_kv_c[si].p, seq.sp_k_pe[si].as<bf16>(),
                               tree_sp_kvc_d_[si].as<bf16>(), tree_sp_kpe_d_[si].as<bf16>(),
                               tree_depth_d_.as<int16_t>(), tree_anc_mask_d_.as<uint64_t>(),
                               lw.attn.sinks.as<float>(), topk_ptr, c.index_topk,
                               hist_grouped_end, B, pos0, nh, scale, W.o_lat_d.as<bf16>(), st_, kv_fmt_);
    }
  }

  {
    ProfTick pt(g_prof().attn_proj, st_);
    if (B <= 8) {
      hy4_o_v_gated_gemv(W.o_lat_d.as<bf16>(), lw.attn.w_uv.as<bf16>(), W.attn_gate_d.as<bf16>(),
                         B, nh, W.attn_out_d.as<bf16>(), st_);
      hy4_linear(lw.attn.o_proj, W.attn_out_d.as<bf16>(), B, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    } else {
      compute_o_v(W.o_lat_d.as<bf16>(), B, nh, lw.attn.w_uv.as<bf16>(), W.attn_out_d.as<bf16>());
      hy4_linear_gated_sigmoid(lw.attn.o_proj, W.attn_out_d.as<bf16>(), W.attn_gate_d.as<bf16>(), B,
                               W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
  }
  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_rmsnorm_ihc_post_add(W.streams(), W.hc_post_d.as<float>(), W.sub_out_d.as<bf16>(),
                             lw.attn.post_proj_norm.as<bf16>(), B, H, c.rms_eps, st_);
    hy4_ihc_pre_rmsnorm(W.streams(), lw.hc_mlp, lw.post_attn_norm.as<bf16>(), B, H, c.rms_eps, c.hc_eps, c.hc_magnitude,
                        W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.hc_post_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
  }

  const bf16* post_mlp_norm_w = lw.is_moe ? lw.combine_norm.as<bf16>() : lw.post_fc2_norm.as<bf16>();
  if (!lw.is_moe) {
    ProfTick pt(g_prof().shared, st_);
    hy4_fp8_gu_silu_gemv(W.ln_d.as<bf16>(), lw.dense_gate, lw.dense_up,
                         W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                         B, *blas_, dequant_tmp_, st_);
    hy4_linear(lw.dense_down, W.mlp_mid_d.as<bf16>(), B, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
  } else {
    const int moe_li = c.moe_idx[l];
    int32_t* route_ids_d = W.topk_ids_d.as<int32_t>();
    float* route_w_d = W.topk_w_d.as<float>();
    bf16* latent_in = W.moe_lat_in_d.as<bf16>();
    const float cp = (!experts_.all_resident() && B <= 16) ? g_cache_prior() : 0.f;
    const bool direct_gpu_dec = (B <= 128 && experts_.can_direct_gpu_decode(B));
    {
      ProfTick pt(g_prof().router, st_);
      if (B <= 32) {
        hy4_router_gemv(W.ln_d.as<bf16>(), lw.router_w.as<float>(), W.router_logits_d.as<float>(), B, c.n_routed, H, st_);
      } else {
        hy4_bf16_to_f32(W.ln_d.as<bf16>(), W.router_in_f32_d.as<float>(), B * H, st_);
        blas_->gemm_f32(W.router_in_f32_d.as<float>(), lw.router_w.as<float>(), W.router_logits_d.as<float>(), B, c.n_routed, H);
      }
      const uint8_t* res_mask = (!direct_gpu_dec && cp > 0.f) ? experts_.resident_mask_dev(moe_li, st_) : nullptr;
      hy4_router_topk(W.router_logits_d.as<float>(), lw.router_bias.as<float>(), B, c.n_routed, c.n_act, c.routed_scaling,
                      route_ids_d, route_w_d, st_, res_mask, direct_gpu_dec ? 0.f : cp);
      if (!direct_gpu_dec) {
        CUDA_CHECK(cudaMemcpyAsync(W.topk_ids_h, route_ids_d, (size_t)B * c.n_act * sizeof(int32_t), cudaMemcpyDeviceToHost, st_));
        CUDA_CHECK(cudaMemcpyAsync(W.topk_w_h, route_w_d, (size_t)B * c.n_act * sizeof(float), cudaMemcpyDeviceToHost, st_));
        hy4_linear(lw.routed_down, W.ln_d.as<bf16>(), B, latent_in, *blas_, dequant_tmp_, st_);
        if (B <= 16) {
          CUDA_CHECK(cudaMemcpyAsync(W.moe_lat_in_h, latent_in, (size_t)B * c.moe_hidden * sizeof(bf16), cudaMemcpyDeviceToHost, st_));
        }
        CUDA_CHECK(cudaMemsetAsync(W.moe_lat_out_f32_d.p, 0, (size_t)B * c.moe_hidden * sizeof(float), st_));
        CUDA_CHECK(cudaEventRecord(router_ready_ev_, st_));
      }
    }
    {
      ProfTick pt(g_prof().shared, st_);
      if (direct_gpu_dec) {
        hy4_fp8_routed_down_and_shared_gu(lw.routed_down, lw.sh_gate, lw.sh_up, W.ln_d.as<bf16>(), B,
                                          latent_in, W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                                          *blas_, dequant_tmp_, st_);
      } else {
        hy4_fp8_gu_silu_gemv(W.ln_d.as<bf16>(), lw.sh_gate, lw.sh_up,
                             W.mlp_mid_d.as<bf16>(), W.mlp_g_d.as<bf16>(), W.mlp_u_d.as<bf16>(),
                             B, *blas_, dequant_tmp_, st_);
      }
      hy4_linear(lw.sh_down, W.mlp_mid_d.as<bf16>(), B, W.sub_out_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
    if (!direct_gpu_dec) CUDA_CHECK(cudaEventSynchronize(router_ready_ev_));
    {
      ProfTick pt(g_prof().experts, st_);
      if (direct_gpu_dec) {
        Hy4DirectZeroScope zero_scope;
        experts_.decode_layer_gpu_direct(moe_li, B, route_ids_d, route_w_d, latent_in,
                                         W.moe_lat_out_f32_d.as<float>(), st_, true);
      } else if (B <= 16) {
        experts_.decode_layer(moe_li, B, W.topk_ids_h, W.topk_w_h, W.moe_lat_in_d.as<bf16>(),
                              W.moe_lat_out_f32_d.as<float>(), st_, W.moe_lat_in_h);
      } else {
        experts_.prefill_layer(moe_li, B, W.topk_ids_h, W.topk_w_h, W.moe_lat_in_d.as<bf16>(),
                               W.moe_lat_out_f32_d.as<float>(), *blas_, st_);
      }
    }
    {
      ProfTick pt(g_prof().post_mlp, st_);
      hy4_linear_f32in_acc(lw.routed_up, W.moe_lat_out_f32_d.as<float>(), B, W.sub_out_d.as<bf16>(),
                           W.moe_lat_out_bf16_d.as<bf16>(), *blas_, dequant_tmp_, st_);
    }
  }

  {
    ProfTick pt(g_prof().ihc, st_);
    hy4_rmsnorm_ihc_post_add(W.streams(), W.hc_post_d.as<float>(), W.sub_out_d.as<bf16>(), post_mlp_norm_w, B, H, c.rms_eps, st_);
  }
}

void Hy4Engine::verify_tree(Hy4Seq& seq, const hive::tree::DraftTree& tree) {
  const int B = tree.size();
  HIVE_CHECK(B >= 2 && B <= hive::tree::kMaxTreeNodes && B <= kBatchMetaStride,
             "Hy4Engine::verify_tree tree size out of range");
  const Hy4Config& c = model_.cfg();
  ensure_tree_bufs();
  kv_reserve(seq, seq.pos + B);
  WorkBufs& W = wb();

  seq.pre_verify_pos = seq.pos;
  seq.pre_verify_rope_delta = seq.rope_delta;
  const int pos0 = static_cast<int>(seq.pos);
  const int max_d = tree.max_depth();

  int32_t t0[kBatchMetaStride], t1[kBatchMetaStride], t2[kBatchMetaStride];
  for (int q = 0; q < B; ++q) {
    const int d = static_cast<int>(tree.depth[q]);
    W.ids_h[q] = tree.tok[q];
    W.idx_qslots_h[q] = pos0 + d;
    const int32_t rp = static_cast<int32_t>(seq.pos + d + seq.rope_delta);
    W.pos3d_h[3 * q + 0] = rp;
    W.pos3d_h[3 * q + 1] = rp;
    W.pos3d_h[3 * q + 2] = rp;

    t0[q] = tree.tok[q];
    const int p1 = tree.parent[q];
    if (p1 >= 0) {
      t1[q] = tree.tok[p1];
      const int p2 = tree.parent[p1];
      if (p2 >= 0) {
        t2[q] = tree.tok[p2];
      } else {
        t2[q] = (pos0 >= 1) ? seq.tokens[pos0 - 1] : c.engram_pad_id;
      }
    } else {
      t1[q] = (pos0 >= 1) ? seq.tokens[pos0 - 1] : c.engram_pad_id;
      t2[q] = (pos0 >= 2) ? seq.tokens[pos0 - 2] : c.engram_pad_id;
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(W.ids_d.p, W.ids_h, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.pos3d_d.p, W.pos3d_h, (size_t)B * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(W.idx_qslots_d.p, W.idx_qslots_h, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(tree_depth_d_.p, tree.depth.data(), (size_t)B * sizeof(int16_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(tree_anc_mask_d_.p, tree.anc_mask.data(), (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, st_));

  if (rope_cache_on()) {
    hy4_mrope_coefficients(W.pos3d_d.as<int32_t>(), B, 3, c.swa_rope_theta,
                           c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], W.rope_swa_d.as<float2>(), st_);
    hy4_mrope_coefficients(W.pos3d_d.as<int32_t>(), B, 3, c.sparse_rope_theta,
                           c.mrope_section[0], c.mrope_section[1], c.mrope_section[2], W.rope_sparse_d.as<float2>(), st_);
  }

  if (can_decode_graph(B)) {
    Hy4Seq* one_seq = &seq;
    const int32_t one_pos = pos0;
    prepare_batch_meta(W, &one_seq, 1, &one_pos);
    prepare_engram_batch(W, B, t0, t1, t2);
    ensure_logits_buf(B);
    run_verify_tree_graphed(seq, B, pos0, max_d, W);
  } else {
    hy4_embed_lookup(model_.embed_tokens().as<bf16>(), W.ids_d.as<int32_t>(), W.emb_d.as<bf16>(), B, c.hidden, st_);
    hy4_ihc_expand(W.emb_d.as<bf16>(), W.streams(), B, c.hidden, st_);
    prepare_engram_batch(W, B, t0, t1, t2);
    const bool async_eng = launch_engram_uva_seg(0, c.n_layers - 1, B, W);

    for (int l = 0; l < c.n_layers; ++l) {
      if (c.engram_idx[l] >= 0) {
        run_engram_layer_preloaded(c.engram_idx[l], B, W, async_eng);
      }
      run_layer_tree(seq, l, B, pos0, max_d, W);
    }

    {
      ProfTick pt(g_prof().head, st_);
      hy4_ihc_head_rmsnorm(W.streams(), model_.hc_head(), model_.norm().as<bf16>(), B, c.hidden, c.rms_eps, c.hc_eps,
                           W.hc_flat_d.as<float>(), W.hc_mix_d.as<float>(), W.ln_d.as<bf16>(), *blas_, st_);
      CUDA_CHECK(cudaMemcpyAsync(verify_h_d_.p, W.ln_d.p, (size_t)B * c.hidden * sizeof(bf16), cudaMemcpyDeviceToDevice, st_));
      ensure_logits_buf(B);
      hy4_linear_f32out(model_.lm_head(), W.ln_d.as<bf16>(), B, logits_d_.as<float>(), *blas_, dequant_tmp_, st_);
    }
  }

  experts_.after_step(B, st_);
  if (g_prof().on) {
    g_prof().steps += 1;
    g_prof().rows += B;
    if (g_prof().steps >= 20) {
      g_prof().dump("verify_tree", experts_);
      g_prof().reset();
    }
  }
}

void Hy4Engine::commit_tree(Hy4Seq& seq, const hive::tree::DraftTree& tree, const std::vector<int16_t>& acc_nodes) {
  const int K = static_cast<int>(acc_nodes.size());
  HIVE_CHECK(K >= 1 && K <= tree.size(), "Hy4Engine::commit_tree invalid acc_nodes");
  const Hy4Config& c = model_.cfg();
  WorkBufs& W = wb();

  const int pos0 = static_cast<int>(seq.pre_verify_pos);
  seq.rope_delta = seq.pre_verify_rope_delta;
  seq.tokens.resize((size_t)pos0);
  seq.pos_3d_h.resize((size_t)pos0);

  for (int k = 0; k < K; ++k) {
    const int ni = acc_nodes[k];
    HIVE_CHECK(ni >= 0 && ni < tree.size(), "Hy4Engine::commit_tree node index out of bounds");
    const int32_t rp = static_cast<int32_t>(pos0 + k + seq.rope_delta);
    W.pos3d_h[3 * k + 0] = rp;
    W.pos3d_h[3 * k + 1] = rp;
    W.pos3d_h[3 * k + 2] = rp;
    seq.tokens.push_back(tree.tok[ni]);
    seq.pos_3d_h.push_back({rp, rp, rp});
  }

  CUDA_CHECK(cudaMemcpyAsync(seq.pos_3d_d.as<int32_t>() + (size_t)pos0 * 3, W.pos3d_h,
                             (size_t)K * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
  CUDA_CHECK(cudaMemcpyAsync(tree_acc_d_.p, acc_nodes.data(), (size_t)K * sizeof(int16_t), cudaMemcpyHostToDevice, st_));

  for (int wi = 0; wi < c.n_swa; ++wi) {
    hy4_tree_gather_bf16(tree_swa_kvc_d_[wi].as<bf16>(), tree_acc_d_.as<int16_t>(), K, c.kv_lora, W.kv_c_d.as<bf16>(), st_);
    hy4_tree_gather_bf16(tree_swa_kpe_d_[wi].as<bf16>(), tree_acc_d_.as<int16_t>(), K, c.qk_rope, W.k_pe_d.as<bf16>(), st_);
    hy4_kv_write_ring(W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(),
                      seq.swa_kv_c[wi].as<bf16>(), seq.swa_k_pe[wi].as<bf16>(),
                      K, pos0, Hy4Seq::kSwaRing, st_);
  }

  for (int l : sparse_layers_) {
    const int si = c.sparse_idx[l];
    hy4_tree_gather_bf16(tree_sp_kvc_d_[si].as<bf16>(), tree_acc_d_.as<int16_t>(), K, c.kv_lora, W.kv_c_d.as<bf16>(), st_);
    hy4_tree_gather_bf16(tree_sp_kpe_d_[si].as<bf16>(), tree_acc_d_.as<int16_t>(), K, c.qk_rope, W.k_pe_d.as<bf16>(), st_);
    hy4_kv_write_linear(W.kv_c_d.as<bf16>(), W.k_pe_d.as<bf16>(), seq.sp_kv_c[si].p, seq.sp_k_pe[si].as<bf16>(),
                        K, pos0, st_, kv_fmt_);

    hy4_tree_gather_bf16(tree_sp_idx_tok_d_[si].as<bf16>(), tree_acc_d_.as<int16_t>(), K, c.index_dim, W.idx_tok_k_d.as<bf16>(), st_);
    const int64_t new_groups = (pos0 + K) / c.index_kpool;
    if (new_groups > seq.sp_grp_done[si]) {
      const Hy4IndexerWeights& iw = *model_.layer(l).attn.indexer;
      hy4_indexer_pool_groups(seq.sp_idx_tok[si].as<bf16>(), iw, seq.pos_3d_d.as<int32_t>(),
                              static_cast<int>(seq.sp_grp_done[si]), static_cast<int>(new_groups),
                              c.rms_eps, c.sparse_rope_theta,
                              c.mrope_section[0], c.mrope_section[1], c.mrope_section[2],
                              seq.sp_idx_grp[si].p, st_, nullptr, 0,
                              W.idx_tok_k_d.as<bf16>(), pos0, K, Hy4Seq::kIdxTokRing, kv_fmt_);
      seq.sp_grp_done[si] = new_groups;
    }
    hy4_indexer_write_ring(W.idx_tok_k_d.as<bf16>(), seq.sp_idx_tok[si].as<bf16>(), K, pos0, Hy4Seq::kIdxTokRing, st_);
  }

  seq.pos = pos0 + K;
  seq.forget_images_above(seq.pos);
  const int bni = acc_nodes.back();
  if (seq.h_last.p) {
    CUDA_CHECK(cudaMemcpyAsync(seq.h_last.p, verify_h_d_.as<bf16>() + (size_t)bni * c.hidden,
                               (size_t)c.hidden * sizeof(bf16), cudaMemcpyDeviceToDevice, st_));
    seq.h_last_valid = true;
  }
  for (int dslot = 0; dslot < (int)seq.dfly_last_topk.size() && dslot < (int)verify_topk_d_.size(); ++dslot) {
    if (seq.pos <= c.index_topk || verify_topk_used_[dslot][bni] == 0) {
      seq.dfly_last_topk_n[dslot] = 0;
    } else {
      CUDA_CHECK(cudaMemcpyAsync(seq.dfly_last_topk[dslot].p,
                                 verify_topk_d_[dslot].as<int32_t>() + (size_t)bni * c.index_topk,
                                 (size_t)c.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, st_));
      seq.dfly_last_topk_n[dslot] = c.index_topk;
    }
  }
  seq.dfly_topk_pos = seq.pos - 1;
}

}  // namespace hive::hy4
