// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Hy4 Flash LatentMoE routed experts store, VMM VRAM slot cache, AVX2 FP8 CPU worker pool,
// concurrent GPU+CPU decode path, and staging-ring prefill path.
#include "hive/hy4/hy4_experts.h"

#include <immintrin.h>
#include <numa.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "hive/devmem.h"
#include "hive/glm/glm_moe.h"
#include "hive/hy4/hy4_kernels.h"
#include "hive/hy4/hy4_mxfp4.h"
#include "hive/kernels.h"
#include "hive/moe_grouped_plan.h"

namespace hive::hy4 {

namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Exact IEEE-style FP8 E4M3FN lookup table (NaN codes 0x7f / 0xff map to 0.0f).
alignas(64) const std::array<float, 256> kE4M3Lut = [] {
  std::array<float, 256> t{};
  for (int b = 0; b < 256; ++b) {
    const int sign = b >> 7;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    float v = 0.f;
    if (exp == 0) {
      v = std::ldexp(static_cast<float>(mant), -9);  // (mant / 8) * 2^-6
    } else if (exp == 15 && mant == 7) {
      v = 0.f;
    } else {
      v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
    t[b] = sign ? -v : v;
  }
  return t;
}();

// Vectorized AVX2 E4M3FN -> FP32 conversion for 8 bytes (bit-exact with kE4M3Lut).
inline __m256 cvt_e4m3x8_avx2(const uint8_t* p) {
  const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
  const __m256i u = _mm256_cvtepu8_epi32(b8);
  const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x80)), 24);
  const __m256i abs7 = _mm256_and_si256(u, _mm256_set1_epi32(0x7F));

  // Normal path: ((abs7 << 20) + (120 << 23)) | sign
  const __m256i norm_bits =
      _mm256_or_si256(sign, _mm256_add_epi32(_mm256_slli_epi32(abs7, 20), _mm256_set1_epi32(120 << 23)));
  const __m256 norm_f = _mm256_castsi256_ps(norm_bits);

  // Subnormal & zero path (abs7 < 8): sign | (float(abs7) * 2^-9)
  const __m256 sub_f = _mm256_or_ps(
      _mm256_castsi256_ps(sign),
      _mm256_mul_ps(_mm256_cvtepi32_ps(abs7), _mm256_set1_ps(1.0f / 512.0f)));
  const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), abs7));
  const __m256 res = _mm256_blendv_ps(norm_f, sub_f, is_sub);

  // NaN (abs7 == 0x7F) -> 0.0f
  const __m256 is_nan = _mm256_castsi256_ps(_mm256_cmpeq_epi32(abs7, _mm256_set1_epi32(0x7F)));
  return _mm256_andnot_ps(is_nan, res);
}

inline float hsum256_ps(__m256 v) {
  const __m128 lo = _mm256_castps256_ps128(v);
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// Vectorized AVX2 BF16 -> FP32 conversion (8 elements per iteration).
inline void bf16_to_f32_avx2(const bf16* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
  }
  for (; i < n; ++i) dst[i] = bf2f(src[i]);
}

// Compute dot(w_row[0..K-1] * block128_scale, x_ptrs[r][0..K-1]) for rb in [1..4] rows.
inline void fp8_row_dots_avx2(const uint8_t* w_row, const float* s_row, int K, int sb_k,
                              const float* const* x_ptrs, int rb, float* out_vals) {
  if (rb == 1) {
    const float* x0 = x_ptrs[0];
    float total = 0.f;
    for (int b = 0; b < sb_k; ++b) {
      const int k0 = b * 128;
      const int k1 = std::min(K, k0 + 128);
      if (k0 + 128 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(w_row + k0 + 128), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(w_row + k0 + 192), _MM_HINT_T0);
      }
      __m256 a0 = _mm256_setzero_ps();
      __m256 a1 = _mm256_setzero_ps();
      __m256 a2 = _mm256_setzero_ps();
      __m256 a3 = _mm256_setzero_ps();
      int k = k0;
      for (; k + 32 <= k1; k += 32) {
        a0 = _mm256_fmadd_ps(cvt_e4m3x8_avx2(w_row + k +  0), _mm256_loadu_ps(x0 + k +  0), a0);
        a1 = _mm256_fmadd_ps(cvt_e4m3x8_avx2(w_row + k +  8), _mm256_loadu_ps(x0 + k +  8), a1);
        a2 = _mm256_fmadd_ps(cvt_e4m3x8_avx2(w_row + k + 16), _mm256_loadu_ps(x0 + k + 16), a2);
        a3 = _mm256_fmadd_ps(cvt_e4m3x8_avx2(w_row + k + 24), _mm256_loadu_ps(x0 + k + 24), a3);
      }
      for (; k + 8 <= k1; k += 8) {
        a0 = _mm256_fmadd_ps(cvt_e4m3x8_avx2(w_row + k), _mm256_loadu_ps(x0 + k), a0);
      }
      float blk = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
      for (; k < k1; ++k) blk += kE4M3Lut[w_row[k]] * x0[k];
      total += blk * s_row[b];
    }
    out_vals[0] = total;
    return;
  }

  float totals[4] = {0.f, 0.f, 0.f, 0.f};
  for (int b = 0; b < sb_k; ++b) {
    const int k0 = b * 128;
    const int k1 = std::min(K, k0 + 128);
    __m256 acc[4];
    for (int r = 0; r < rb; ++r) acc[r] = _mm256_setzero_ps();
    int k = k0;
    for (; k + 16 <= k1; k += 16) {
      const __m256 w0 = cvt_e4m3x8_avx2(w_row + k);
      const __m256 w1 = cvt_e4m3x8_avx2(w_row + k + 8);
      for (int r = 0; r < rb; ++r) {
        acc[r] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[r] + k), acc[r]);
        acc[r] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptrs[r] + k + 8), acc[r]);
      }
    }
    for (; k + 8 <= k1; k += 8) {
      const __m256 w0 = cvt_e4m3x8_avx2(w_row + k);
      for (int r = 0; r < rb; ++r) {
        acc[r] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[r] + k), acc[r]);
      }
    }
    const float sc = s_row[b];
    for (int r = 0; r < rb; ++r) {
      float blk = hsum256_ps(acc[r]);
      for (int kt = k; kt < k1; ++kt) blk += kE4M3Lut[w_row[kt]] * x_ptrs[r][kt];
      totals[r] += blk * sc;
    }
  }
  for (int r = 0; r < rb; ++r) out_vals[r] = totals[r];
}

inline float host_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.f) {
    g = std::min(g, limit);
    u = std::min(std::max(u, -limit), limit);
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

void copy_scales_to_f32(const TensorInfo& ts, size_t elem_off, size_t count, float* dst) {
  if (ts.dtype == "BF16") {
    for (size_t i = 0; i < count; ++i) {
      bf16 v;
      std::memcpy(&v, ts.data + (elem_off + i) * sizeof(bf16), sizeof(bf16));
      dst[i] = bf2f(v);
    }
  } else if (ts.dtype == "F32") {
    std::memcpy(dst, ts.data + elem_off * sizeof(float), count * sizeof(float));
  } else {
    throw std::runtime_error("hy4 experts: scale tensor expected BF16 or F32: " + ts.name + " (" + ts.dtype + ")");
  }
}

// Each slot owns every pinned address read asynchronously by a prefill layer.
struct PrefillSlot {
  size_t pf_pair_cap = 0, pf_c_cap = 0;
  void* pairs_h = nullptr;
  int32_t* rows_h = nullptr;
  float* weights_h = nullptr;
  DevBuf rows_d, weights_d;
  int32_t* pf_crow_h = nullptr;
  bf16* pf_cx_h = nullptr;
  float* pf_cy_h = nullptr;
  DevBuf pf_crow_d, pf_cx_d;
  std::vector<float> pf_cxf;
  cudaEvent_t done = nullptr, compact_ready = nullptr;
  cudaEvent_t pf_copy_start = nullptr, pf_copy_end = nullptr;
  cudaEvent_t pf_res_start = nullptr, pf_res_end = nullptr;
  bool copy_sample = false;
  int res_count = 0;
  void* batch_h = nullptr;
  DevBuf batch_d;
  size_t batch_cap = 0;
  ~PrefillSlot() {
    if (done) cudaEventSynchronize(done);
    for (cudaEvent_t ev : {done, compact_ready, pf_copy_start, pf_copy_end, pf_res_start, pf_res_end})
      if (ev) cudaEventDestroy(ev);
    for (void* p : {pairs_h, batch_h, (void*)pf_crow_h, (void*)pf_cx_h, (void*)pf_cy_h})
      if (p) cudaFreeHost(p);
  }
};

// Per-instance auxiliary state kept out of the public header.
struct ExpertsAux {
  // Allocated only in MXFP4 mode, before cache sizing. Decode and prefill
  // serialize on the engine stream and share the bounded intermediate rows.
  std::unique_ptr<k::GroupedMoe> mx_grouped;
  DevBuf mx_gate, mx_up, mx_y, mx_eout, mx_yq, mx_ys, mx_gxq, mx_gxs;
  DevBuf mx_dir_desc_d, mx_dir_rows_d, mx_dir_rw_d, mx_dir_cnt_d;
  DevBuf int4_dir_grp_d, int4_dir_rows_d, int4_dir_rw_d, int4_dir_cnt_d;
  DevBuf int4_pf_tiles_d, int4_pf_rows_d, int4_pf_rw_d, int4_pf_ntiles_d;
  DevBuf int4_pf_xq_d, int4_pf_xs_d;
  std::vector<cudaStream_t> mx_preloaded;
  k::GroupedBufs mx_bufs() const {
    return {mx_gate.as<bf16>(), mx_up.as<bf16>(), mx_y.as<bf16>(), mx_eout.as<bf16>(),
            mx_yq.as<uint8_t>(), mx_ys.as<uint8_t>(), mx_gxq.as<uint8_t>(), mx_gxs.as<uint8_t>()};
  }
  DevBuf mask_d;
  uint8_t* mask_h = nullptr;
  int mask_cap = 0;
  cudaEvent_t step_done_ev = nullptr;

  // Double-buffered single-slab packed grouped decode metadata + UVA pinned CPU output
  // Packs (grp_rec, grp_off, grp_cnt, pair_row, pair_w) into 1 contiguous H2D copy per layer.
  uint8_t* dec_meta_h[2]{nullptr, nullptr};
  DevBuf dec_meta_d;
  cudaEvent_t dec_h2d_ev[2]{nullptr, nullptr};
  bool dec_h2d_used[2]{false, false};
  int dec_h2d_idx = 0;

  float* dec_y_h[2]{nullptr, nullptr};
  cudaEvent_t dec_y_ev[2]{nullptr, nullptr};
  bool dec_y_used[2]{false, false};
  int dec_y_idx = 0;

  PrefillSlot pf[2];
  cudaEvent_t batch_copied[2]{};
  int pf_next = 0;
  double pf_copy_ms = 0.34;
  double pf_pass_ms = 0.08;
  double pf_res_ms = 0.06;

  // Hybrid spin-then-sleep lock-free barrier state (eliminates ~82 OS futex wakeups/step during decode!)
  std::atomic<uint64_t> cpu_gen{0};
  std::atomic<int> cpu_rem{0};
  std::atomic<int> cpu_sleeping{0};
  std::atomic<bool> cpu_stop{false};

  // CPU worker state (lock-free per-(job,row) output buffer, works for arbitrary M!)
  int cpu_phase = 0;  // 0 = whole-job single pass, 1 = sharded gate+up, 2 = sharded down
  int cpu_chunk = 64;
  int cpu_n_chunks = 0;
  size_t cpu_n_tasks = 0;
  std::vector<size_t> job_row_off;
  std::vector<float> sharded_mid;
  std::vector<float> cpu_out_buf;

  // Reusable host scratch
  std::vector<float> dec_x_f32;
  std::vector<int> vic_tmp;

  ~ExpertsAux() {
    for (auto ev : batch_copied) if (ev) cudaEventDestroy(ev);
    for (int b = 0; b < 2; ++b) {
      if (dec_h2d_used[b] && dec_h2d_ev[b]) (void)cudaEventSynchronize(dec_h2d_ev[b]);
      if (dec_y_used[b] && dec_y_ev[b]) (void)cudaEventSynchronize(dec_y_ev[b]);
      if (dec_h2d_ev[b]) cudaEventDestroy(dec_h2d_ev[b]);
      if (dec_y_ev[b]) cudaEventDestroy(dec_y_ev[b]);
      if (dec_meta_h[b]) cudaFreeHost(dec_meta_h[b]);
      if (dec_y_h[b]) cudaFreeHost(dec_y_h[b]);
    }
    if (mask_h) cudaFreeHost(mask_h);
    if (step_done_ev) cudaEventDestroy(step_done_ev);
  }
};

std::mutex g_aux_mu;
std::unordered_map<const Hy4Experts*, std::unique_ptr<ExpertsAux>> g_aux_map;

ExpertsAux* get_aux(const Hy4Experts* self) {
  std::lock_guard<std::mutex> lk(g_aux_mu);
  auto it = g_aux_map.find(self);
  HIVE_CHECK(it != g_aux_map.end(), "hy4 experts: missing aux state");
  return it->second.get();
}

}  // namespace

Hy4Experts::Hy4Experts(Hy4Model& model, size_t cache_bytes, int cpu_threads, int staging_slots)
    : Hy4Experts(model.cfg(), cache_bytes, cpu_threads, staging_slots) {
  model_ = &model;
}

Hy4Experts::Hy4Experts(const Hy4Config& c, size_t cache_bytes, int cpu_threads, int staging_slots) {
  H_ = c.moe_hidden;
  I_ = c.moe_inter;
  E_ = c.n_routed;
  K_ = c.n_act;
  limit_ = c.swiglu_limit;
  moe_layer_ids_.clear();
  for (int l = 0; l < c.n_layers; ++l) {
    if (c.is_moe[l]) moe_layer_ids_.push_back(l);
  }
  n_moe_ = static_cast<int>(moe_layer_ids_.size());
  HIVE_CHECK(H_ > 0 && I_ > 0 && H_ % 16 == 0 && I_ % 16 == 0 && E_ > 0 && K_ > 0 && n_moe_ > 0,
             "hy4 experts: invalid MoE dimensions");

  int4_ = c.experts_is_int4;
  mxfp4_ = !int4_ && getenv("HIVE_HY4_EXPERTS_MXFP4") && strcmp(getenv("HIVE_HY4_EXPERTS_MXFP4"), "1") == 0;
  mx_mse_ = !(getenv("HIVE_HY4_MXFP4_MSE") && strcmp(getenv("HIVE_HY4_MXFP4_MSE"), "0") == 0);
  if (int4_) {
    // Release the 71.35 GiB host mirror after 100%-resident VRAM bulk upload by default so pinned Engram has full RAM headroom.
    mx_free_host_ = !(getenv("HIVE_HY4_INT4_FREE_HOST") && strcmp(getenv("HIVE_HY4_INT4_FREE_HOST"), "0") == 0);
  } else {
    mx_free_host_ = getenv("HIVE_HY4_MXFP4_FREE_HOST") && strcmp(getenv("HIVE_HY4_MXFP4_FREE_HOST"), "1") == 0;
  }
  L_ = int4_ ? Hy4ExpertLayout::make_int4(H_, I_) : (mxfp4_ ? Hy4ExpertLayout::make_mxfp4(H_, I_) : Hy4ExpertLayout::make(H_, I_));
  if (mxfp4_) HIVE_CHECK(k::GroupedMoe::supported(H_, I_, true), "Hy4 native MXFP4 requires H and I divisible by 64");
  if (const char* v = getenv("HIVE_HY4_PREFILL_CPU")) {
    prefill_cpu_max_rows_ = (strcmp(v, "0") == 0) ? 0 : INT_MAX;
  } else if (const char* mv = getenv("HIVE_HY4_PREFILL_CPU_MAX_T")) {
    prefill_cpu_max_rows_ = std::max(0, atoi(mv));
  } else {
    // Auto threshold: short prefills (T <= 1024) have tiny per-expert row counts where AVX2 CPU
    // beats 6.75 MiB PCIe transfers (c1 TTFT 0.24s vs 0.71s); long prefills (T > 1024) run pure GPU.
    prefill_cpu_max_rows_ = 1024;
  }
  // Opt-in batched cuBLAS executor (default ON for native INT4; opt-in for FP8).
  batch_prefill_ = int4_ || (getenv("HIVE_HY4_BATCH_PREFILL") && strcmp(getenv("HIVE_HY4_BATCH_PREFILL"), "0") != 0);
  if (const char* v = getenv("HIVE_HY4_BATCH_EXPERTS")) batch_experts_ = std::clamp(atoi(v), 1, 32);
  // At production geometry: 8192 activation rows = 96 MiB, B=16 weights =
  // 216 MiB. Larger requested batches split at the 347 MiB workspace budget.
  const size_t activation_row_bytes = (size_t)(2 * H_ + 2 * I_) * sizeof(bf16);
  batch_rows_cap_ = (int)std::min<size_t>(8192, (96ull << 20) / activation_row_bytes);
  HIVE_CHECK(batch_rows_cap_ > 0, "Hy4 batch activation row exceeds workspace budget");
  const size_t weight_bytes = (size_t)3 * H_ * I_ * sizeof(bf16);
  const size_t max_weights = ((347ull << 20) - batch_rows_cap_ * activation_row_bytes) / weight_bytes;
  HIVE_CHECK(max_weights > 0, "Hy4 expert exceeds batch workspace budget");
  batch_experts_ = std::min(batch_experts_, (int)max_weights);
  const size_t n_keys = static_cast<size_t>(n_moe_) * E_;
  host_bytes_ = n_keys * L_.total;

  slot_of_.assign(n_keys, -1);
  score_.assign(n_keys, 0.f);
  promote_per_step_ = 8;
  if (const char* pr = getenv("HIVE_HY4_PROMOTE")) {
    const int v = atoi(pr);
    if (v >= 0) promote_per_step_ = v;
  }

  auto aux = std::make_unique<ExpertsAux>();
  constexpr int kMaxDecM = 128;
  const int max_pairs = kMaxDecM * K_;
  const size_t meta_bytes = static_cast<size_t>(max_pairs) * (mxfp4_ ? sizeof(k::GroupDesc) + 8 :
      sizeof(const uint8_t*) + sizeof(int32_t) + sizeof(int32_t) + sizeof(int32_t) + sizeof(float)) + 64;
  for (int b = 0; b < 2; ++b) {
    CUDA_CHECK(cudaEventCreateWithFlags(&aux->dec_h2d_ev[b], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&aux->dec_y_ev[b], cudaEventDisableTiming));
    CUDA_CHECK(cudaMallocHost(&aux->dec_meta_h[b], meta_bytes));
    CUDA_CHECK(cudaMallocHost(&aux->dec_y_h[b], static_cast<size_t>(kMaxDecM) * H_ * sizeof(float)));
  }
  aux->dec_meta_d.alloc(meta_bytes);
  for (auto& pf : aux->pf) {
    CUDA_CHECK(cudaEventCreateWithFlags(&pf.done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pf.compact_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&pf.pf_copy_start));
    CUDA_CHECK(cudaEventCreate(&pf.pf_copy_end));
    CUDA_CHECK(cudaEventCreate(&pf.pf_res_start));
    CUDA_CHECK(cudaEventCreate(&pf.pf_res_end));
  }
  for (auto& ev : aux->batch_copied) CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&aux->step_done_ev, cudaEventDisableTiming));
  {
    std::lock_guard<std::mutex> lk(g_aux_mu);
    g_aux_map.emplace(this, std::move(aux));
  }

  CUDA_CHECK(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));

  // Staging ring for prefill streaming (HIVE_STAGING overrides default)
  if (const char* stg = getenv("HIVE_STAGING")) {
    const int sv = atoi(stg);
    if (sv >= 2) staging_slots = sv;
  }
  n_staging_ = std::max(!mxfp4_ && batch_prefill_ ? std::max(16, batch_experts_) : 2, staging_slots);
  CUDA_CHECK(cudaMalloc(&staging_, static_cast<size_t>(n_staging_) * L_.total));
  stage_ev_.resize(n_staging_);
  copy_ev_.resize(n_staging_);
  for (int i = 0; i < n_staging_; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(stage_ev_[i], side_));
    CUDA_CHECK(cudaEventCreateWithFlags(&copy_ev_[i], cudaEventDisableTiming));
  }

  // Decode pinned + device buffers (M <= 32, MK <= 32 * K_)
  CUDA_CHECK(cudaMallocHost(&dec_row_h_, static_cast<size_t>(max_pairs) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&dec_slot_h_, static_cast<size_t>(max_pairs) * sizeof(int32_t)));
  CUDA_CHECK(cudaMallocHost(&dec_w_h_, static_cast<size_t>(max_pairs) * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&dec_x_h_, static_cast<size_t>(kMaxDecM) * H_ * sizeof(bf16)));
  CUDA_CHECK(cudaMallocHost(&dec_y_h_, static_cast<size_t>(kMaxDecM) * H_ * sizeof(float)));

  dec_row_d_.alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t));
  dec_slot_d_.alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t));
  dec_w_d_.alloc(static_cast<size_t>(max_pairs) * sizeof(float));
  dec_mid_d_.alloc(static_cast<size_t>(max_pairs) * I_ * sizeof(bf16));
  dec_y_d_.alloc(static_cast<size_t>(kMaxDecM) * H_ * sizeof(float));

  // Reserve bounded scratch before the expert cache consumes free VRAM.
  if (int4_) {
    auto* a = get_aux(this);
    a->int4_dir_grp_d.alloc(static_cast<size_t>(E_) * sizeof(Hy4Int4Group));
    a->int4_dir_rows_d.alloc(static_cast<size_t>(max_pairs) * sizeof(int32_t));
    a->int4_dir_rw_d.alloc(static_cast<size_t>(max_pairs) * sizeof(float));
    a->int4_dir_cnt_d.alloc(4 * sizeof(int32_t));
    static const bool tc_prefill = !(getenv("HIVE_HY4_INT4_TC_PREFILL") && strcmp(getenv("HIVE_HY4_INT4_TC_PREFILL"), "0") == 0);
    const size_t weight_count = static_cast<size_t>(batch_experts_) * I_ * H_;
    if (tc_prefill) {
      // Consolidate the 3x72 MiB dequant weight budget into one 216 MiB intermediate buffer (0 extra VRAM),
      // fitting up to 4,608 tokens x 16 experts in a single zero-sync GPU-direct prefill wave!
      size_t mid_bytes = 3 * weight_count * sizeof(bf16);
      if (const char* v = getenv("HIVE_HY4_PF_MID_MB"); v && *v) {
        mid_bytes = std::max<size_t>(mid_bytes, static_cast<size_t>(std::max(72, atoi(v))) << 20);
      }
      pf_gw_d_.alloc(mid_bytes);
      const size_t row_bytes_fp8 = static_cast<size_t>(I_) + static_cast<size_t>(I_ / 64) * sizeof(float);
      const size_t cap_pairs = std::max<size_t>(1024, (mid_bytes - 256u) / row_bytes_fp8);
      const size_t cap_tiles = static_cast<size_t>(E_) + cap_pairs / 64 + 4;
      a->int4_pf_tiles_d.alloc(cap_tiles * sizeof(Hy4Int4Tile));
      a->int4_pf_rows_d.alloc(cap_pairs * sizeof(int32_t));
      a->int4_pf_rw_d.alloc(cap_pairs * sizeof(float));
      a->int4_pf_ntiles_d.alloc(4 * sizeof(int32_t));
      a->int4_pf_xq_d.alloc(8192ull * static_cast<size_t>(H_));
      a->int4_pf_xs_d.alloc(8192ull * static_cast<size_t>(L_.sb_h) * sizeof(float));
    } else {
      pf_gw_d_.alloc(weight_count * sizeof(bf16));
      pf_uw_d_.alloc(weight_count * sizeof(bf16));
      pf_dw_d_.alloc(weight_count * sizeof(bf16));
    }
    ensure_prefill_scratch(batch_rows_cap_);
  } else if (mxfp4_) {
    auto* a = get_aux(this);
    // 16K rows at H=I=1536: 241.5 MiB intermediates plus 5.3 MiB tables.
    const size_t row_bytes = (size_t)(3 * I_ + H_) * sizeof(bf16) + I_ + H_ + (I_ + H_) / 32;
    const int rows = (int)std::min<size_t>(16384, (242ull << 20) / row_bytes);
    HIVE_CHECK(rows >= max_pairs, "Hy4 MXFP4 intermediate workspace too small");
    a->mx_gate.alloc((size_t)rows * I_ * sizeof(bf16));
    a->mx_up.alloc(a->mx_gate.n); a->mx_y.alloc(a->mx_gate.n);
    a->mx_eout.alloc((size_t)rows * H_ * sizeof(bf16));
    a->mx_yq.alloc((size_t)rows * I_); a->mx_ys.alloc((size_t)rows * (I_ / 32));
    a->mx_gxq.alloc((size_t)rows * H_); a->mx_gxs.alloc((size_t)rows * (H_ / 32));
    a->mx_grouped = std::make_unique<k::GroupedMoe>(rows, 1, true);
    a->mx_dir_desc_d.alloc(128 * sizeof(k::GroupDesc));
    a->mx_dir_rows_d.alloc(128 * sizeof(int32_t));
    a->mx_dir_rw_d.alloc(128 * sizeof(float));
    a->mx_dir_cnt_d.alloc(4 * sizeof(int32_t));
    dec_xq_d_.alloc((size_t)kMaxDecM * H_); dec_xs_d_.alloc((size_t)kMaxDecM * (H_ / 32));
    mx_input_cap_ = 8192;
    mx_xq_d_.alloc((size_t)mx_input_cap_ * H_); mx_xs_d_.alloc((size_t)mx_input_cap_ * (H_ / 32));
  } else {
    const size_t weight_count = (size_t)(batch_prefill_ ? batch_experts_ : 1) * I_ * H_;
    pf_gw_d_.alloc(weight_count * sizeof(bf16));
    pf_uw_d_.alloc(weight_count * sizeof(bf16));
    pf_dw_d_.alloc(weight_count * sizeof(bf16));
    if (batch_prefill_) ensure_prefill_scratch(batch_rows_cap_);
  }

  if (cache_bytes > 0) alloc_cache(cache_bytes);

  // CPU AVX2 FP8 worker pool
  n_workers_ = (mxfp4_ || int4_) ? 0 : std::max(1, cpu_threads);
  cpu_tls_y_.assign(static_cast<size_t>(n_workers_) * 32 * H_, 0.f);
  workers_.reserve(n_workers_);
  for (int tid = 0; tid < n_workers_; ++tid) {
    workers_.emplace_back(&Hy4Experts::cpu_worker_loop, this, tid);
  }
}

Hy4Experts::~Hy4Experts() {
  // 1. Stop CPU worker pool
  {
    ExpertsAux* aux = get_aux(this);
    aux->cpu_stop.store(true, std::memory_order_seq_cst);
    std::lock_guard<std::mutex> lk(cpu_mu_);
    cpu_stop_ = true;
    ++cpu_gen_;
  }
  cpu_cv_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }

  // 2. Synchronize and destroy CUDA events & stream
  // The engine may already have destroyed its stream after quiescing it.
  // Do not dereference that handle during store teardown.
  (void)cudaDeviceSynchronize();
  if (side_) (void)cudaStreamSynchronize(side_);
  for (auto& p : promos_) {
    if (p.ev) cudaEventDestroy(p.ev);
  }
  promos_.clear();
  for (auto ev : ev_pool_) {
    if (ev) cudaEventDestroy(ev);
  }
  ev_pool_.clear();
  for (auto ev : stage_ev_) {
    if (ev) cudaEventDestroy(ev);
  }
  for (auto ev : copy_ev_) {
    if (ev) cudaEventDestroy(ev);
  }
  if (side_) {
    cudaStreamDestroy(side_);
    side_ = nullptr;
  }

  // 3. Free VRAM cache & staging ring
  if (slots_vmm_) {
    slot_buf_.free();
    slots_vmm_ = false;
  } else if (slots_) {
    cudaFree(slots_);
  }
  slots_ = nullptr;
  if (staging_) {
    cudaFree(staging_);
    staging_ = nullptr;
  }

  // 4. Free pinned host buffers
  for (void* p : {static_cast<void*>(dec_row_h_), static_cast<void*>(dec_slot_h_), static_cast<void*>(dec_w_h_),
                  static_cast<void*>(dec_x_h_), static_cast<void*>(dec_y_h_)}) {
    if (p) cudaFreeHost(p);
  }

  // 5. Free host expert storage
  if (host_) {
    if (numa_interleaved_) {
      (void)cudaHostUnregister(host_);
      (void)cudaGetLastError();
      numa_free(host_, host_bytes_);
    } else {
      cudaFreeHost(host_);
    }
    host_ = nullptr;
  }

  // 6. Erase auxiliary state
  {
    std::lock_guard<std::mutex> lk(g_aux_mu);
    g_aux_map.erase(this);
  }
}

void Hy4Experts::load_all(int threads) {
  if (int4_) { load_all_int4(threads); return; }
  if (mxfp4_) { load_all_mxfp4(threads); return; }
  if (host_) return;
  const double t0 = now_ms();

  // Allocate host expert arena (NUMA-interleaved + cudaHostRegister, fallback cudaMallocHost)
  const char* numa_env = getenv("HIVE_HY4_NUMA");
  numa_interleaved_ = !(numa_env && std::string(numa_env) == "local") && numa_available() >= 0;
  if (numa_interleaved_) {
    host_ = static_cast<uint8_t*>(numa_alloc_interleaved(host_bytes_));
    if (!host_) numa_interleaved_ = false;
  }
  if (!host_) {
    CUDA_CHECK(cudaMallocHost(&host_, host_bytes_));
  }
  HIVE_CHECK(host_ != nullptr, "hy4 experts: host arena allocation failed");

  HIVE_CHECK(model_ != nullptr, "Hy4 experts: load_all requires a checkpoint model");
  Checkpoint& ck = model_->ckpt();
  const int n_thr = std::max(1, threads);
  const size_t n_sgu = static_cast<size_t>(L_.sb_i) * L_.sb_h;
  const size_t n_sdn = static_cast<size_t>(L_.sb_h) * L_.sb_i;

  struct LayerSrc {
    int li = 0;
    std::string gu_name;
    std::string dn_name;
    const TensorInfo* gu_w = nullptr;
    const TensorInfo* gu_s = nullptr;
    const TensorInfo* dn_w = nullptr;
    const TensorInfo* dn_s = nullptr;
  };

  // Load in batches of 4 MoE layers so we keep all worker threads saturated while dropping finished
  // expert shards from OS page cache immediately after each batch.
  constexpr int kLayerBatch = 4;
  for (int li0 = 0; li0 < n_moe_; li0 += kLayerBatch) {
    const int li1 = std::min(n_moe_, li0 + kLayerBatch);
    std::vector<LayerSrc> batch;
    batch.reserve(static_cast<size_t>(li1 - li0));
    for (int li = li0; li < li1; ++li) {
      const int l = moe_layer_ids_[li];
      const std::string p = "model.layers." + std::to_string(l) + ".mlp.experts.";
      LayerSrc ls;
      ls.li = li;
      ls.gu_name = p + "gate_up_proj";
      ls.dn_name = p + "down_proj";
      ck.shard_for(ls.gu_name).advise_sequential();
      ck.shard_for(ls.dn_name).advise_sequential();
      ls.gu_w = &ck.get(ls.gu_name);
      ls.gu_s = &ck.get(ls.gu_name + "_scale_inv");
      ls.dn_w = &ck.get(ls.dn_name);
      ls.dn_s = &ck.get(ls.dn_name + "_scale_inv");

      HIVE_CHECK(ls.gu_w->dtype == "F8_E4M3" &&
                     ls.gu_w->shape == std::vector<int64_t>({E_, 2 * I_, H_}),
                 "hy4 experts: gate_up_proj shape/dtype mismatch: " + ls.gu_name);
      HIVE_CHECK(ls.gu_s->shape == std::vector<int64_t>({E_, 2 * L_.sb_i, L_.sb_h}),
                 "hy4 experts: gate_up_proj_scale_inv shape mismatch: " + ls.gu_name);
      HIVE_CHECK(ls.dn_w->dtype == "F8_E4M3" && ls.dn_w->shape == std::vector<int64_t>({E_, H_, I_}),
                 "hy4 experts: down_proj shape/dtype mismatch: " + ls.dn_name);
      HIVE_CHECK(ls.dn_s->shape == std::vector<int64_t>({E_, L_.sb_h, L_.sb_i}),
                 "hy4 experts: down_proj_scale_inv shape mismatch: " + ls.dn_name);
      batch.push_back(std::move(ls));
    }

    const int total_items = static_cast<int>(batch.size()) * E_;
    std::atomic<int> next_item{0};
    std::vector<std::thread> th;
    th.reserve(n_thr);
    for (int t = 0; t < n_thr; ++t) {
      th.emplace_back([&] {
        for (;;) {
          const int idx = next_item.fetch_add(1, std::memory_order_relaxed);
          if (idx >= total_items) break;
          const LayerSrc& ls = batch[idx / E_];
          const int e = idx % E_;
          const int key = ls.li * E_ + e;
          uint8_t* rec = host_ + static_cast<size_t>(key) * L_.total;

          // Weights (F8_E4M3): split gate_up_proj[e, 0..I-1] and [e, I..2I-1], copy down_proj[e]
          const uint8_t* gu_base = ls.gu_w->data + static_cast<size_t>(e) * 2 * L_.w_gu_bytes;
          std::memcpy(rec + L_.off_gw, gu_base, L_.w_gu_bytes);
          std::memcpy(rec + L_.off_uw, gu_base + L_.w_gu_bytes, L_.w_gu_bytes);
          std::memcpy(rec + L_.off_dw, ls.dn_w->data + static_cast<size_t>(e) * L_.w_dn_bytes, L_.w_dn_bytes);

          // Scales (BF16 or F32 -> FP32)
          copy_scales_to_f32(*ls.gu_s, static_cast<size_t>(e) * 2 * n_sgu, n_sgu,
                             reinterpret_cast<float*>(rec + L_.off_gs));
          copy_scales_to_f32(*ls.gu_s, static_cast<size_t>(e) * 2 * n_sgu + n_sgu, n_sgu,
                             reinterpret_cast<float*>(rec + L_.off_us));
          copy_scales_to_f32(*ls.dn_s, static_cast<size_t>(e) * n_sdn, n_sdn,
                             reinterpret_cast<float*>(rec + L_.off_ds));
        }
      });
    }
    for (auto& w : th) w.join();

    // Evict finished expert shards from page cache and close mmaps
    for (const auto& ls : batch) {
      ck.shard_for(ls.gu_name).drop_cache();
      ck.close_shard(ls.gu_name);
      ck.shard_for(ls.dn_name).drop_cache();
      ck.close_shard(ls.dn_name);
    }
  }

  const double t1 = now_ms();
  if (numa_interleaved_) {
    CUDA_CHECK(cudaHostRegister(host_, host_bytes_, cudaHostRegisterDefault));
  }
  const int n_keys = n_moe_ * E_;
  fprintf(stderr, "[hy4] experts: %d records x %.2f MiB = %.1f GiB loaded in %.1f s (pinned in %.1f s, %s)\n",
          n_keys, L_.total / 1048576.0, host_bytes_ / 1073741824.0, (t1 - t0) / 1000.0,
          (now_ms() - t1) / 1000.0, numa_interleaved_ ? "NUMA-interleaved" : "cudaMallocHost");
}

void Hy4Experts::allocate_mxfp4_host() {
  HIVE_CHECK(!host_, "Hy4 MXFP4: host arena already allocated");
  const char* numa_env = getenv("HIVE_HY4_NUMA");
  numa_interleaved_ = !(numa_env && strcmp(numa_env, "local") == 0) && numa_available() >= 0;
  if (numa_interleaved_) {
    host_ = static_cast<uint8_t*>(numa_alloc_interleaved(host_bytes_));
    if (!host_) numa_interleaved_ = false;
  }
  if (!host_) CUDA_CHECK(cudaMallocHost(&host_, host_bytes_));
}

void Hy4Experts::load_all_mxfp4(int threads) {
  if (mx_loaded_) return;
  HIVE_CHECK(model_, "Hy4 MXFP4: load_all requires a checkpoint model");
  const double started = now_ms();
  const int n_thr = std::clamp(threads, 1, 32);
  Checkpoint& ck = model_->ckpt();
  const char* cache_env = getenv("HIVE_HY4_MXFP4_CACHE");
  const std::string cache = cache_env ? cache_env : "";
  const mxfp4::CacheKey cache_key{(uint32_t)n_moe_, (uint32_t)E_, (uint32_t)H_, (uint32_t)I_, L_.total,
      cache.empty() ? mxfp4::Fingerprint{} : mxfp4::fingerprint(ck.dir()), mx_mse_};
  allocate_mxfp4_host();
  bool from_cache = false;
  try {
    from_cache = mxfp4::load_or_build(cache, cache_key, host_, host_bytes_, n_thr, [&] {
      const size_t matrix_bytes = (size_t)I_ * H_;
      const size_t ns = (size_t)L_.sb_i * L_.sb_h;
      struct Source { int li; std::string gu, dn; const TensorInfo *gw, *gs, *dw, *ds; };
      // Only checkpoint mmaps and a few scale rows per worker are temporary.
      // Workers write directly to their final compressed expert records.
      for (int li0 = 0; li0 < n_moe_; li0 += 4) {
        std::vector<Source> sources;
        for (int li = li0; li < std::min(n_moe_, li0 + 4); ++li) {
          const std::string p = "model.layers." + std::to_string(moe_layer_ids_[li]) + ".mlp.experts.";
          Source s{li, p + "gate_up_proj", p + "down_proj", nullptr, nullptr, nullptr, nullptr};
          ck.shard_for(s.gu).advise_sequential(); ck.shard_for(s.dn).advise_sequential();
          s.gw = &ck.get(s.gu); s.gs = &ck.get(s.gu + "_scale_inv");
          s.dw = &ck.get(s.dn); s.ds = &ck.get(s.dn + "_scale_inv");
          HIVE_CHECK(s.gw->dtype == "F8_E4M3" && s.gw->shape == std::vector<int64_t>({E_, 2 * I_, H_}) &&
                     s.dw->dtype == "F8_E4M3" && s.dw->shape == std::vector<int64_t>({E_, H_, I_}),
                     "Hy4 MXFP4: expert weight shape/dtype mismatch");
          HIVE_CHECK(s.gs->shape == std::vector<int64_t>({E_, 2 * L_.sb_i, L_.sb_h}) &&
                     s.ds->shape == std::vector<int64_t>({E_, L_.sb_h, L_.sb_i}),
                     "Hy4 MXFP4: checkpoint block-128 scale shape mismatch");
          sources.push_back(std::move(s));
        }
        std::atomic<int> next{0};
        std::atomic<bool> failed{false};
        std::mutex failure_mu;
        std::exception_ptr failure;
        {
          std::vector<std::jthread> workers;
          for (int t = 0; t < n_thr; ++t) workers.emplace_back([&] {
            try {
              std::vector<float> gs(ns), us(ns), ds(ns);
              while (!failed.load(std::memory_order_relaxed)) {
                const int idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= (int)sources.size() * E_) break;
                const auto& s = sources[idx / E_];
                const int e = idx % E_;
                uint8_t* rec = host_ + ((size_t)s.li * E_ + e) * L_.total;
                std::memset(rec, 0, L_.total);  // includes alignment padding in non-production test shapes
                copy_scales_to_f32(*s.gs, (size_t)e * 2 * ns, ns, gs.data());
                copy_scales_to_f32(*s.gs, ((size_t)e * 2 + 1) * ns, ns, us.data());
                copy_scales_to_f32(*s.ds, (size_t)e * ns, ns, ds.data());
                const uint8_t* gu = s.gw->data + (size_t)e * 2 * matrix_bytes;
                mxfp4::quantize(gu, gs.data(), I_, H_, rec + L_.off_gw, rec + L_.off_gs, mx_mse_);
                mxfp4::quantize(gu + matrix_bytes, us.data(), I_, H_, rec + L_.off_uw, rec + L_.off_us, mx_mse_);
                mxfp4::quantize(s.dw->data + (size_t)e * matrix_bytes, ds.data(), H_, I_, rec + L_.off_dw, rec + L_.off_ds, mx_mse_);
              }
            } catch (...) {
              std::lock_guard<std::mutex> lock(failure_mu);
              if (!failure) failure = std::current_exception();
              failed.store(true, std::memory_order_relaxed);
            }
          });
        }
        if (failure) std::rethrow_exception(failure);
        // Every worker has joined before any backing mmap can disappear.
        for (const auto& s : sources) {
          for (const auto& name : {s.gu, s.gu + "_scale_inv", s.dn, s.dn + "_scale_inv"}) {
            ck.shard_for(name).drop_cache(); ck.close_shard(name);
          }
        }
      }
    });
  } catch (...) {
    // NUMA memory is not registered until all I/O/conversion succeeds.
    if (numa_interleaved_) numa_free(host_, host_bytes_);
    else cudaFreeHost(host_);
    host_ = nullptr;
    throw;
  }
  if (numa_interleaved_) CUDA_CHECK(cudaHostRegister(host_, host_bytes_, cudaHostRegisterDefault));
  mx_loaded_ = true;
  fprintf(stderr, "[hy4] MXFP4 host experts: %d x %.4f MiB = %.3f GiB, %s in %.1fs (%d threads, MSE=%d)\n",
      n_moe_ * E_, L_.total / 1048576.0, host_bytes_ / 1073741824.0,
      from_cache ? "cache loaded" : "quantized", (now_ms() - started) / 1000., n_thr, (int)mx_mse_);
  prewarm_mxfp4();  // alloc_cache also calls this when slots are deferred by HIVE_CACHE_FIT
}

void Hy4Experts::prewarm_mxfp4() {
  const int n_keys = n_moe_ * E_;
  if (!mx_loaded_ || all_resident_ || asleep_ || active_slots_ < n_keys) return;
  HIVE_CHECK(host_ && slots_ && !lent_slots_, "Hy4 MXFP4: invalid bulk prewarm storage");
  const double started = now_ms();
  CUDA_CHECK(cudaStreamSynchronize(compute_st_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  commit_ready();
  CUDA_CHECK(cudaMemcpyAsync(slots_, host_, host_bytes_, cudaMemcpyHostToDevice, side_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  for (int k = 0; k < n_keys; ++k) { slot_of_[k] = k; key_of_slot_[k] = k; pending_[k] = 0; }
  all_resident_ = true;
  step_used_.clear();
  fprintf(stderr, "[hy4] MXFP4 experts: %d/%d resident in VRAM (%.1f GiB, 100.0%%!) loaded in %.1fs\n",
      n_keys, n_keys, host_bytes_ / 1073741824.0, (now_ms() - started) / 1000.);
  if (mx_free_host_) {
    if (numa_interleaved_) { CUDA_CHECK(cudaHostUnregister(host_)); numa_free(host_, host_bytes_); }
    else CUDA_CHECK(cudaFreeHost(host_));
    host_ = nullptr;
    fprintf(stderr, "[hy4] MXFP4 host arena released; sleep or cache shrink will restore it from VRAM\n");
  }
}

void Hy4Experts::restore_mxfp4_host() {
  if (host_ || !mx_loaded_) return;
  HIVE_CHECK(all_resident_ && slots_ && !asleep_, "Hy4 MXFP4: cannot restore host arena without full residency");
  // FREE_HOST is only applied after the identity-mapped bulk upload. Rebuild
  // that arena before any eviction, so sleep, smaller wake budgets and KV
  // pressure cannot lose the only copy of an expert.
  for (int k = 0; k < n_moe_ * E_; ++k) HIVE_CHECK(slot_of_[k] == k, "Hy4 MXFP4: bulk residency mapping changed");
  allocate_mxfp4_host();
  if (numa_interleaved_) CUDA_CHECK(cudaHostRegister(host_, host_bytes_, cudaHostRegisterDefault));
  CUDA_CHECK(cudaStreamSynchronize(compute_st_));
  CUDA_CHECK(cudaMemcpyAsync(host_, slots_, host_bytes_, cudaMemcpyDeviceToHost, side_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  fprintf(stderr, "[hy4] MXFP4 host arena restored from VRAM (%.3f GiB)\n", host_bytes_ / 1073741824.0);
}

void Hy4Experts::load_all_int4(int threads) {
  if (mx_loaded_) return;
  HIVE_CHECK(model_, "Hy4 INT4: load_all requires a checkpoint model");
  const double started = now_ms();
  const int n_thr = std::clamp(threads, 1, 32);
  Checkpoint& ck = model_->ckpt();
  allocate_mxfp4_host();

  struct Source {
    int li = 0;
    std::string gu_p, gu_s, dn_p, dn_s;
    const TensorInfo *t_gu_p = nullptr, *t_gu_s = nullptr, *t_dn_p = nullptr, *t_dn_s = nullptr;
  };
  try {
    for (int li0 = 0; li0 < n_moe_; li0 += 4) {
      std::vector<Source> sources;
      for (int li = li0; li < std::min(n_moe_, li0 + 4); ++li) {
        const std::string p = "model.layers." + std::to_string(moe_layer_ids_[li]) + ".mlp.experts.";
        Source s;
        s.li = li;
        s.gu_p = p + "gate_up_proj_packed";
        s.gu_s = p + "gate_up_proj_scale";
        s.dn_p = p + "down_proj_packed";
        s.dn_s = p + "down_proj_scale";
        ck.shard_for(s.gu_p).advise_sequential();
        ck.shard_for(s.dn_p).advise_sequential();
        s.t_gu_p = &ck.get(s.gu_p);
        s.t_gu_s = &ck.get(s.gu_s);
        s.t_dn_p = &ck.get(s.dn_p);
        s.t_dn_s = &ck.get(s.dn_s);
        HIVE_CHECK(s.t_gu_p->dtype == "I32" && s.t_gu_p->shape == std::vector<int64_t>({E_, 2 * I_, H_ / 8}),
                   "Hy4 INT4: gate_up_proj_packed shape/dtype mismatch: " + s.gu_p);
        HIVE_CHECK(s.t_gu_s->dtype == "BF16" && s.t_gu_s->shape == std::vector<int64_t>({E_, 2 * I_, L_.sb_h}),
                   "Hy4 INT4: gate_up_proj_scale shape/dtype mismatch: " + s.gu_s);
        HIVE_CHECK(s.t_dn_p->dtype == "I32" && s.t_dn_p->shape == std::vector<int64_t>({E_, H_, I_ / 8}),
                   "Hy4 INT4: down_proj_packed shape/dtype mismatch: " + s.dn_p);
        HIVE_CHECK(s.t_dn_s->dtype == "BF16" && s.t_dn_s->shape == std::vector<int64_t>({E_, H_, L_.sb_i}),
                   "Hy4 INT4: down_proj_scale shape/dtype mismatch: " + s.dn_s);
        sources.push_back(std::move(s));
      }

      const int total_items = static_cast<int>(sources.size()) * E_;
      std::atomic<int> next{0};
      std::vector<std::thread> workers;
      workers.reserve(n_thr);
      for (int t = 0; t < n_thr; ++t) {
        workers.emplace_back([&] {
          for (;;) {
            const int idx = next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total_items) break;
            const auto& s = sources[idx / E_];
            const int e = idx % E_;
            uint8_t* rec = host_ + (static_cast<size_t>(s.li) * E_ + e) * L_.total;
            const uint8_t* gu_w = s.t_gu_p->data + static_cast<size_t>(e) * 2 * L_.w_gu_bytes;
            const uint8_t* gu_sc = s.t_gu_s->data + static_cast<size_t>(e) * 2 * L_.s_gu_bytes;
            const uint8_t* dn_w = s.t_dn_p->data + static_cast<size_t>(e) * L_.w_dn_bytes;
            const uint8_t* dn_sc = s.t_dn_s->data + static_cast<size_t>(e) * L_.s_dn_bytes;
            std::memcpy(rec + L_.off_gw, gu_w, L_.w_gu_bytes);
            std::memcpy(rec + L_.off_uw, gu_w + L_.w_gu_bytes, L_.w_gu_bytes);
            std::memcpy(rec + L_.off_dw, dn_w, L_.w_dn_bytes);
            std::memcpy(rec + L_.off_gs, gu_sc, L_.s_gu_bytes);
            std::memcpy(rec + L_.off_us, gu_sc + L_.s_gu_bytes, L_.s_gu_bytes);
            std::memcpy(rec + L_.off_ds, dn_sc, L_.s_dn_bytes);
          }
        });
      }
      for (auto& w : workers) w.join();

      for (const auto& s : sources) {
        for (const auto& name : {s.gu_p, s.gu_s, s.dn_p, s.dn_s}) {
          ck.shard_for(name).drop_cache();
          ck.close_shard(name);
        }
      }
    }
  } catch (...) {
    if (numa_interleaved_) numa_free(host_, host_bytes_);
    else cudaFreeHost(host_);
    host_ = nullptr;
    throw;
  }

  const double t1 = now_ms();
  if (numa_interleaved_) {
    const cudaError_t err = cudaHostRegister(host_, host_bytes_, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
      fprintf(stderr, "[hy4] warning: cudaHostRegister(%.2f GiB) for INT4 host experts failed (%s); continuing unpinned\n",
              host_bytes_ / 1073741824.0, cudaGetErrorString(err));
      (void)cudaGetLastError();
    }
  }
  mx_loaded_ = true;
  fprintf(stderr, "[hy4] INT4 host experts: %d x %.3f MiB = %.2f GiB loaded in %.1f s (reg %.1f s, %d threads)\n",
          n_moe_ * E_, L_.total / 1048576.0, host_bytes_ / 1073741824.0,
          (t1 - started) / 1000.0, (now_ms() - t1) / 1000.0, n_thr);
  prewarm_int4();
}

void Hy4Experts::prewarm_int4() {
  const int n_keys = n_moe_ * E_;
  if (!int4_ || !mx_loaded_ || all_resident_ || asleep_ || active_slots_ < n_keys) return;
  HIVE_CHECK(host_ && slots_ && !lent_slots_, "Hy4 INT4: invalid bulk prewarm storage");
  const double started = now_ms();
  if (compute_st_) CUDA_CHECK(cudaStreamSynchronize(compute_st_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  commit_ready();
  CUDA_CHECK(cudaMemcpyAsync(slots_, host_, host_bytes_, cudaMemcpyHostToDevice, side_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  for (int k = 0; k < n_keys; ++k) {
    slot_of_[k] = k;
    key_of_slot_[k] = k;
    pending_[k] = 0;
  }
  all_resident_ = true;
  step_used_.clear();
  fprintf(stderr, "[hy4] INT4 experts: %d/%d resident in VRAM (%.2f GiB, 100.0%%!) uploaded in %.1f s\n",
          n_keys, n_keys, host_bytes_ / 1073741824.0, (now_ms() - started) / 1000.0);
  if (mx_free_host_) {
    if (numa_interleaved_) {
      (void)cudaHostUnregister(host_);
      (void)cudaGetLastError();
      numa_free(host_, host_bytes_);
    } else {
      CUDA_CHECK(cudaFreeHost(host_));
    }
    host_ = nullptr;
    fprintf(stderr, "[hy4] INT4 host mirror released (%.2f GiB RAM freed; VRAM holds canonical copy)\n",
            host_bytes_ / 1073741824.0);
  }
}

void Hy4Experts::prepare_mxfp4(int input_rows, cudaStream_t st) {
  if (!mxfp4_) return;
  HIVE_CHECK(input_rows > 0 && input_rows < (1 << 24), "Hy4 MXFP4: input row count out of range");
  auto* a = get_aux(this);
  if (input_rows > mx_input_cap_) {
    // A partial-cache layer-major panel may be wider than the normal chunk.
    // All earlier readers of these reusable input buffers must finish first.
    CUDA_CHECK(cudaStreamSynchronize(st));
    mx_xq_d_.alloc((size_t)input_rows * H_); mx_xs_d_.alloc((size_t)input_rows * (H_ / 32));
    mx_input_cap_ = input_rows;
  }
  if (std::find(a->mx_preloaded.begin(), a->mx_preloaded.end(), st) == a->mx_preloaded.end()) {
    k::moe_decode_fused_preload(st);
    a->mx_preloaded.push_back(st);
  }
}

// ---- VRAM slot cache ------------------------------------------------------------------------------------

int Hy4Experts::alloc_cache(size_t bytes) {
  if (slots_) return n_slots_;
  const int n_keys = n_moe_ * E_;
  int n = static_cast<int>(std::min<size_t>(bytes / L_.total, n_keys));
  devmem::Backend* be =
      (getenv("HIVE_HY4_SLOTS_VMM") && std::strcmp(getenv("HIVE_HY4_SLOTS_VMM"), "0") == 0) ? nullptr : grow_backend();
  if (be && n > 0) {
    slot_step_ = devmem::round_up(4 * L_.total, be->gran);
    slot_buf_.reserve(static_cast<size_t>(n) * L_.total);
    slots_ = slot_buf_.as<uint8_t>();
    slots_vmm_ = true;
    max_slots_ = n;
    for (size_t b = slot_step_;; b += slot_step_) {
      const size_t want = std::min(b, slot_buf_.n);
      if (!slot_buf_.ensure(want) || want >= static_cast<size_t>(n) * L_.total) break;
    }
    n = std::min(n, static_cast<int>(slot_buf_.mapped / L_.total));
  } else if (n > 0) {
    while (n > 0 && cudaMalloc(&slots_, static_cast<size_t>(n) * L_.total) != cudaSuccess) {
      (void)cudaGetLastError();
      n -= std::max(1, n / 64);
    }
    max_slots_ = n;
    slots_vmm_ = false;
  }
  n_slots_ = active_slots_ = n;
  key_of_slot_.assign(max_slots_, -1);
  pending_.assign(max_slots_, 0);
  fprintf(stderr, "[hy4] expert cache: %d slots (%.1f GiB, %.1f%% of %d experts)%s\n", n_slots_,
          static_cast<double>(n_slots_) * L_.total / 1073741824.0, 100.0 * n_slots_ / n_keys, n_keys,
          slots_vmm_ ? (" · VMM " + std::to_string(slot_step_ >> 20) + " MiB steps").c_str() : "");
  if (int4_ && mx_loaded_) prewarm_int4();
  else if (mxfp4_ && mx_loaded_) prewarm_mxfp4();
  return n_slots_;
}

size_t Hy4Experts::shrink_cache(size_t bytes) {
  if (lent_slots_ || !slots_vmm_ || asleep_ || bytes == 0 || n_slots_ == 0) return 0;
  if (mxfp4_ || int4_) restore_mxfp4_host();
  CUDA_CHECK(cudaStreamSynchronize(compute_st_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  commit_ready();
  const int before = n_slots_;
  const size_t have = slot_buf_.mapped;
  auto kept = [&](int n) -> size_t {
    if (n <= 0) return 0;
    const size_t need = static_cast<size_t>(n) * L_.total;
    const size_t rounded = ((need + slot_step_ - 1) / slot_step_) * slot_step_;
    return std::min(rounded, have);
  };
  int n2 = n_slots_;
  while (n2 > 0 && have - kept(n2) < bytes) --n2;
  for (int s2 = n2; s2 < n_slots_; ++s2) {
    if (key_of_slot_[s2] >= 0) {
      slot_of_[key_of_slot_[s2]] = -1;
      key_of_slot_[s2] = -1;
      ++stats_.evicted;
    }
    pending_[s2] = 0;
  }
  n_slots_ = active_slots_ = n2;
  if (n2 < before) all_resident_ = false;
  const size_t freed = slot_buf_.trim(static_cast<size_t>(n2) * L_.total);
  if (n_slots_ != before) {
    fprintf(stderr, "[hy4] expert cache %d -> %d slots (%.0f MiB freed)\n", before, n_slots_, freed / 1048576.0);
  }
  return freed;
}

int Hy4Experts::regrow_cache(size_t reserve) {
  if (lent_slots_ || !slots_vmm_ || asleep_ || n_slots_ >= max_slots_) return 0;
  const int before = n_slots_;
  while (n_slots_ < max_slots_) {
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    const size_t next = std::min(slot_buf_.mapped + slot_step_, slot_buf_.n);
    if (next <= slot_buf_.mapped || fr < reserve + (next - slot_buf_.mapped) || !slot_buf_.ensure(next)) break;
    const int n2 = std::min(max_slots_, static_cast<int>(slot_buf_.mapped / L_.total));
    for (int s2 = n_slots_; s2 < n2; ++s2) {
      key_of_slot_[s2] = -1;
      pending_[s2] = 0;
    }
    n_slots_ = active_slots_ = n2;
  }
  if (n_slots_ > before) {
    fprintf(stderr, "[hy4] expert cache %d -> %d slots (regrown)\n", before, n_slots_);
  }
  if (int4_ && mx_loaded_) prewarm_int4();
  else if (mxfp4_ && mx_loaded_) prewarm_mxfp4();
  return n_slots_ - before;
}

size_t Hy4Experts::sleep_release() {
  HIVE_CHECK(lent_slots_ == 0, "Hy4 sleep: cache tail is borrowed");
  if (asleep_) return 0;
  if (mxfp4_ || int4_) restore_mxfp4_host();
  CUDA_CHECK(cudaDeviceSynchronize());
  commit_ready();
  HIVE_CHECK(promos_.empty(), "hy4 sleep: promotion did not complete");
  const size_t freed = (static_cast<size_t>(n_slots_) + static_cast<size_t>(n_staging_)) * L_.total;
  for (int k : key_of_slot_) {
    if (k >= 0) slot_of_[k] = -1;
  }
  key_of_slot_.clear();
  pending_.clear();
  step_used_.clear();
  warm_left_ = 0;
  if (slots_vmm_) {
    slot_buf_.free();
    slots_vmm_ = false;
  } else if (slots_) {
    CUDA_CHECK(cudaFree(slots_));
  }
  if (staging_) CUDA_CHECK(cudaFree(staging_));
  slots_ = nullptr;
  staging_ = nullptr;
  slots_before_sleep_ = n_slots_;
  n_slots_ = active_slots_ = 0;
  max_slots_ = 0;
  asleep_ = true;
  all_resident_ = false;
  return freed;
}

int Hy4Experts::wake_alloc(int slots, size_t reserve) {
  if (!asleep_) return n_slots_;
  if (cudaMalloc(&staging_, static_cast<size_t>(n_staging_) * L_.total) != cudaSuccess) {
    (void)cudaGetLastError();
    staging_ = nullptr;
    return -1;
  }
  for (auto& e : stage_ev_) CUDA_CHECK(cudaEventRecord(e, side_));
  size_t bytes = static_cast<size_t>(std::max(0, slots)) * L_.total;
  if (slots < 0) {
    size_t fr = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
    bytes = fr > reserve ? fr - reserve : 0;
  }
  asleep_ = false;
  return alloc_cache(bytes);
}

uint8_t* Hy4Experts::lend_tail_slots(int n) {
  HIVE_CHECK(n > 0 && n < n_slots_ && lent_slots_ == 0 && !asleep_, "Hy4 experts: invalid tail loan");
  HIVE_CHECK(!all_resident_, "Hy4 experts: cannot borrow fully resident MXFP4 slots");
  CUDA_CHECK(cudaStreamSynchronize(compute_st_));
  CUDA_CHECK(cudaStreamSynchronize(side_));
  commit_ready();
  HIVE_CHECK(promos_.empty(), "Hy4 experts: pending promotion after synchronization");
  const int first = n_slots_ - n;
  for (int s = first; s < n_slots_; ++s) {
    const int key = key_of_slot_[s];
    if (key >= 0) { slot_of_[key] = -1; ++stats_.evicted; }
    key_of_slot_[s] = -1;
    pending_[s] = 0;
  }
  active_slots_ = first;
  lent_slots_ = n;
  return slots_ + (size_t)active_slots_ * L_.total;
}

void Hy4Experts::return_tail_slots() {
  // The caller has synchronized every user of the loan. Returned slots remain
  // empty until normal cache warming; no stale key can become resident again.
  active_slots_ = n_slots_;
  lent_slots_ = 0;
}

int Hy4Experts::n_resident() const {
  int n = 0;
  for (int s = 0; s < active_slots_; ++s) {
    if (key_of_slot_[s] >= 0) ++n;
  }
  return n;
}

std::vector<int32_t> Hy4Experts::resident_keys_by_score() const {
  std::vector<int32_t> keys;
  keys.reserve(active_slots_);
  for (int s = 0; s < active_slots_; ++s) {
    if (key_of_slot_[s] >= 0) keys.push_back(key_of_slot_[s]);
  }
  std::stable_sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) { return score_[a] > score_[b]; });
  return keys;
}

int Hy4Experts::warm_from_keys(const std::vector<int32_t>& keys) {
  if (!host_ || active_slots_ == 0) return 0;
  const int n_keys = n_moe_ * E_;
  auto in_flight = [&](int32_t k) {
    for (const Promo& p : promos_) {
      if (p.key == k) return true;
    }
    return false;
  };
  int s = 0, n = 0;
  for (int32_t k : keys) {
    if (k < 0 || k >= n_keys || slot_of_[k] >= 0) continue;
    if (!promos_.empty() && in_flight(k)) continue;
    while (s < active_slots_ && (key_of_slot_[s] >= 0 || pending_[s])) ++s;
    if (s >= active_slots_) break;
    CUDA_CHECK(cudaMemcpyAsync(slots_ + static_cast<size_t>(s) * L_.total, host_ + static_cast<size_t>(k) * L_.total,
                               L_.total, cudaMemcpyHostToDevice, side_));
    slot_of_[k] = s;
    key_of_slot_[s] = k;
    score_[k] = std::max(score_[k], 1.f);
    ++n;
  }
  CUDA_CHECK(cudaStreamSynchronize(side_));
  commit_ready();
  return n;
}

const uint8_t* Hy4Experts::resident_mask_dev(int moe_li, cudaStream_t st) {
  HIVE_CHECK(moe_li >= 0 && moe_li < n_moe_, "hy4 resident_mask_dev: layer index out of range");
  ExpertsAux* aux = get_aux(this);
  const int total_keys = n_moe_ * E_;
  if (aux->mask_cap < total_keys) {
    if (aux->mask_h) cudaFreeHost(aux->mask_h);
    CUDA_CHECK(cudaMallocHost(&aux->mask_h, static_cast<size_t>(total_keys)));
    aux->mask_d.alloc(static_cast<size_t>(total_keys));
    aux->mask_cap = total_keys;
  }
  // Upload the full 21 KiB residency bitmap ONCE at the first MoE layer of each step!
  // (Slot assignments only change during after_step() between steps.)
  if (moe_li == 0) {
    commit_ready();
    for (int k = 0; k < total_keys; ++k) {
      aux->mask_h[k] = (slot_of_[k] >= 0) ? 1 : 0;
    }
    CUDA_CHECK(cudaMemcpyAsync(aux->mask_d.p, aux->mask_h, static_cast<size_t>(total_keys), cudaMemcpyHostToDevice, st));
  }
  return aux->mask_d.as<uint8_t>() + static_cast<size_t>(moe_li) * E_;
}

void Hy4Experts::commit_ready() {
  while (!promos_.empty()) {
    Promo& p = promos_.front();
    const cudaError_t q = cudaEventQuery(p.ev);
    if (q == cudaErrorNotReady) break;
    CUDA_CHECK(q);
    HIVE_CHECK(p.slot >= 0 && p.slot < active_slots_, "Hy4 promotion targets a borrowed cache slot");
    pending_[p.slot] = 0;
    slot_of_[p.key] = p.slot;
    key_of_slot_[p.slot] = p.key;
    ev_pool_.push_back(p.ev);
    promos_.pop_front();
  }
}

void Hy4Experts::promote_key(int key, const std::vector<int>& victims, size_t& next) {
  if (!host_ || slot_of_[key] >= 0 || active_slots_ == 0) return;
  for (const auto& p : promos_) {
    if (p.key == key) return;
  }
  if (next >= victims.size()) return;
  const int victim = victims[next];
  HIVE_CHECK(victim >= 0 && victim < active_slots_, "Hy4 promotion victim outside active cache");
  const float vs = key_of_slot_[victim] < 0 ? -1.f : score_[key_of_slot_[victim]];
  if (vs >= score_[key]) return;
  ++next;

  if (key_of_slot_[victim] >= 0) {
    slot_of_[key_of_slot_[victim]] = -1;
    ++stats_.evicted;
  }
  key_of_slot_[victim] = -1;
  pending_[victim] = 1;
  CUDA_CHECK(cudaMemcpyAsync(slots_ + static_cast<size_t>(victim) * L_.total,
                             host_ + static_cast<size_t>(key) * L_.total, L_.total, cudaMemcpyHostToDevice, side_));
  cudaEvent_t ev = nullptr;
  if (ev_pool_.empty()) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  } else {
    ev = ev_pool_.back();
    ev_pool_.pop_back();
  }
  CUDA_CHECK(cudaEventRecord(ev, side_));
  promos_.push_back({victim, key, ev});
  ++stats_.promoted;
}

void Hy4Experts::after_step(int tokens, cudaStream_t compute_st) {
  if (compute_st) compute_st_ = compute_st;
  if (all_resident_) { step_used_.clear(); return; }
  (void)tokens;
  for (float& s : score_) s *= 0.99f;
  commit_ready();
  ExpertsAux* aux = get_aux(this);
  if (compute_st) {
    CUDA_CHECK(cudaEventRecord(aux->step_done_ev, compute_st));
    CUDA_CHECK(cudaStreamWaitEvent(side_, aux->step_done_ev, 0));
  }

  std::sort(step_used_.begin(), step_used_.end());
  step_used_.erase(std::unique(step_used_.begin(), step_used_.end()), step_used_.end());
  std::sort(step_used_.begin(), step_used_.end(), [&](int a, int b) { return score_[a] > score_[b]; });

  int empty_slots = 0;
  for (int s2 = 0; s2 < active_slots_; ++s2) {
    if (key_of_slot_[s2] < 0 && !pending_[s2]) ++empty_slots;
  }
  static const int fill_per_step = [] {
    const char* v = getenv("HIVE_HY4_FILL_PER_STEP");
    const int n = v ? atoi(v) : 64;
    return n > 0 ? n : 64;
  }();
  // Steady-state cap: never flood PCIe or thrash the full 11.8K cache during speculative verify (M=6).
  const int base_budget = promote_per_step_ + (warm_left_ > 0 ? std::min(warm_left_, warm_per_step_) : 0);
  const int budget = (empty_slots > 0) ? std::max(base_budget, std::min(empty_slots, fill_per_step)) : base_budget;

  auto& vic = aux->vic_tmp;
  vic.clear();
  bool vic_built = false;
  auto need_vic = [&] {
    if (vic_built) return;
    vic_built = true;
    for (int s2 = 0; s2 < active_slots_; ++s2) {
      if (!pending_[s2]) vic.push_back(s2);
    }
    auto vsc = [&](int s2) {
      const int k2 = key_of_slot_[s2];
      return k2 < 0 ? -1.f : score_[k2];
    };
    const size_t vk = std::min<size_t>(vic.size(), static_cast<size_t>(std::max(0, budget)));
    std::partial_sort(vic.begin(), vic.begin() + vk, vic.end(), [&](int a, int b) {
      const float x = vsc(a), y = vsc(b);
      return x < y || (x == y && a < b);
    });
    vic.resize(vk);
  };

  size_t vp = 0;
  int issued = 0;
  for (int k : step_used_) {
    if (issued >= budget) break;
    need_vic();
    const uint64_t before = stats_.promoted;
    promote_key(k, vic, vp);
    if (stats_.promoted > before) ++issued;
  }

  if (warm_left_ > 0 && issued < budget) {
    const int n_keys = n_moe_ * E_;
    std::vector<int> cand;
    for (int k = 0; k < n_keys; ++k) {
      if (slot_of_[k] < 0 && score_[k] >= 1.f) cand.push_back(k);
    }
    const int need = budget - issued;
    if (static_cast<int>(cand.size()) > need) {
      std::partial_sort(cand.begin(), cand.begin() + need, cand.end(),
                        [&](int a, int b) { return score_[a] > score_[b]; });
    }
    int n = 0;
    for (int k : cand) {
      if (n >= need) break;
      need_vic();
      const uint64_t before = stats_.promoted;
      promote_key(k, vic, vp);
      if (stats_.promoted > before) ++n;
    }
    warm_left_ = (n == 0) ? 0 : std::max(0, warm_left_ - n);
  }
  step_used_.clear();
}

// ---- CPU AVX2 FP8 worker pool ---------------------------------------------------------------------------

void Hy4Experts::cpu_worker_loop(int tid) {
  (void)tid;
  ExpertsAux* aux = get_aux(this);
  std::vector<float> local_mid;
  uint64_t seen = 0;

  for (;;) {
    // Hybrid spin-then-sleep barrier: spins up to ~3 ms between layers (0.5 us wakeup, 0 futexes during decode)
    // and sleeps on cpu_cv_ when idle (0% idle CPU). Uses seq_cst Dekker ordering to prevent lost wakeups.
    if (aux->cpu_gen.load(std::memory_order_acquire) == seen && !aux->cpu_stop.load(std::memory_order_acquire)) {
      const double t_spin = now_ms();
      while (aux->cpu_gen.load(std::memory_order_acquire) == seen && !aux->cpu_stop.load(std::memory_order_acquire)) {
        for (int k = 0; k < 256; ++k) _mm_pause();
        if (now_ms() - t_spin > 3.0) {
          aux->cpu_sleeping.fetch_add(1, std::memory_order_seq_cst);
          std::unique_lock<std::mutex> lk(cpu_mu_);
          cpu_cv_.wait(lk, [&] {
            return aux->cpu_stop.load(std::memory_order_seq_cst) ||
                   aux->cpu_gen.load(std::memory_order_seq_cst) != seen;
          });
          aux->cpu_sleeping.fetch_sub(1, std::memory_order_seq_cst);
          break;
        }
      }
    }
    if (aux->cpu_stop.load(std::memory_order_acquire)) return;
    seen = aux->cpu_gen.load(std::memory_order_acquire);

    const int phase = aux->cpu_phase;
    const auto& jobs = *cpu_jobs_;
    const float* x_f32 = cpu_x_;
    float* out_buf = aux->cpu_out_buf.data();

    if (phase == 0) {
      // Whole-job single-pass mode (jobs.size() >= n_workers_): each expert's mid stays in private L2 cache
      // and writes lock-free into out_buf[(job_row_off[j] + r) * H_].
      for (;;) {
        const size_t j = cpu_next_job_.fetch_add(1, std::memory_order_relaxed);
        if (j >= jobs.size()) break;
        const CpuJob& job = jobs[j];
        const int R = static_cast<int>(job.rows.size());
        const size_t roff = aux->job_row_off[j];
        const uint8_t* rec = host_ + static_cast<size_t>(job.key) * L_.total;
        const uint8_t* gw = rec + L_.off_gw;
        const uint8_t* uw = rec + L_.off_uw;
        const uint8_t* dw = rec + L_.off_dw;
        const float* gs = reinterpret_cast<const float*>(rec + L_.off_gs);
        const float* us = reinterpret_cast<const float*>(rec + L_.off_us);
        const float* ds = reinterpret_cast<const float*>(rec + L_.off_ds);

        if (local_mid.size() < static_cast<size_t>(R) * I_) {
          local_mid.resize(static_cast<size_t>(R) * I_);
        }

        // Gate + Up + Clamped SwiGLU -> local_mid [R, I]
        for (int r0 = 0; r0 < R; r0 += 4) {
          const int rb = std::min(4, R - r0);
          const float* xp[4];
          for (int r = 0; r < rb; ++r) xp[r] = x_f32 + static_cast<size_t>(job.rows[r0 + r].first) * H_;
          for (int i = 0; i < I_; ++i) {
            const int sr = (i / 128) * L_.sb_h;
            float gv[4], uv[4];
            fp8_row_dots_avx2(gw + static_cast<size_t>(i) * H_, gs + sr, H_, L_.sb_h, xp, rb, gv);
            fp8_row_dots_avx2(uw + static_cast<size_t>(i) * H_, us + sr, H_, L_.sb_h, xp, rb, uv);
            for (int r = 0; r < rb; ++r) {
              local_mid[static_cast<size_t>(r0 + r) * I_ + i] =
                  bf2f(f2bf(host_clamped_swiglu(gv[r], uv[r], limit_)));
            }
          }
        }

        // Down GEMV -> out_buf[(roff + r0 + r) * H_ + h] (unweighted; reduced in job order)
        for (int r0 = 0; r0 < R; r0 += 4) {
          const int rb = std::min(4, R - r0);
          const float* mp[4];
          float* op[4];
          for (int r = 0; r < rb; ++r) {
            mp[r] = local_mid.data() + static_cast<size_t>(r0 + r) * I_;
            op[r] = out_buf + (roff + static_cast<size_t>(r0 + r)) * H_;
          }
          for (int h = 0; h < H_; ++h) {
            const int sr = (h / 128) * L_.sb_i;
            float yv[4];
            fp8_row_dots_avx2(dw + static_cast<size_t>(h) * I_, ds + sr, I_, L_.sb_i, mp, rb, yv);
            for (int r = 0; r < rb; ++r) {
              op[r][h] = yv[r];
            }
          }
        }
      }
    } else if (phase == 1) {
      // Sharded Phase 1: gate + up + clamped SwiGLU across chunks of I.
      const int CH = aux->cpu_chunk;
      const int nc = aux->cpu_n_chunks;
      const size_t n_tasks = aux->cpu_n_tasks;
      for (;;) {
        const size_t t = cpu_next_job_.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tasks) break;
        const size_t j = t / static_cast<size_t>(nc);
        const int ci = static_cast<int>(t % static_cast<size_t>(nc));
        const int i0 = ci * CH;
        const int i1 = std::min(I_, i0 + CH);

        const CpuJob& job = jobs[j];
        const int R = static_cast<int>(job.rows.size());
        const size_t roff = aux->job_row_off[j];
        const uint8_t* rec = host_ + static_cast<size_t>(job.key) * L_.total;
        const uint8_t* gw = rec + L_.off_gw;
        const uint8_t* uw = rec + L_.off_uw;
        const float* gs = reinterpret_cast<const float*>(rec + L_.off_gs);
        const float* us = reinterpret_cast<const float*>(rec + L_.off_us);

        for (int r0 = 0; r0 < R; r0 += 4) {
          const int rb = std::min(4, R - r0);
          const float* xp[4];
          for (int r = 0; r < rb; ++r) xp[r] = x_f32 + static_cast<size_t>(job.rows[r0 + r].first) * H_;
          for (int i = i0; i < i1; ++i) {
            const int sr = (i / 128) * L_.sb_h;
            float gv[4], uv[4];
            fp8_row_dots_avx2(gw + static_cast<size_t>(i) * H_, gs + sr, H_, L_.sb_h, xp, rb, gv);
            fp8_row_dots_avx2(uw + static_cast<size_t>(i) * H_, us + sr, H_, L_.sb_h, xp, rb, uv);
            for (int r = 0; r < rb; ++r) {
              aux->sharded_mid[(roff + static_cast<size_t>(r0 + r)) * I_ + i] =
                  bf2f(f2bf(host_clamped_swiglu(gv[r], uv[r], limit_)));
            }
          }
        }
      }
    } else if (phase == 2) {
      // Sharded Phase 2: down GEMV across chunks of H -> out_buf[(roff + r0 + r) * H_ + h].
      const int CH = aux->cpu_chunk;
      const int nc = aux->cpu_n_chunks;
      const size_t n_tasks = aux->cpu_n_tasks;
      for (;;) {
        const size_t t = cpu_next_job_.fetch_add(1, std::memory_order_relaxed);
        if (t >= n_tasks) break;
        const size_t j = t / static_cast<size_t>(nc);
        const int ch = static_cast<int>(t % static_cast<size_t>(nc));
        const int h0 = ch * CH;
        const int h1 = std::min(H_, h0 + CH);

        const CpuJob& job = jobs[j];
        const int R = static_cast<int>(job.rows.size());
        const size_t roff = aux->job_row_off[j];
        const uint8_t* rec = host_ + static_cast<size_t>(job.key) * L_.total;
        const uint8_t* dw = rec + L_.off_dw;
        const float* ds = reinterpret_cast<const float*>(rec + L_.off_ds);

        for (int r0 = 0; r0 < R; r0 += 4) {
          const int rb = std::min(4, R - r0);
          const float* mp[4];
          float* op[4];
          for (int r = 0; r < rb; ++r) {
            mp[r] = aux->sharded_mid.data() + (roff + static_cast<size_t>(r0 + r)) * I_;
            op[r] = out_buf + (roff + static_cast<size_t>(r0 + r)) * H_;
          }
          for (int h = h0; h < h1; ++h) {
            const int sr = (h / 128) * L_.sb_i;
            float yv[4];
            fp8_row_dots_avx2(dw + static_cast<size_t>(h) * I_, ds + sr, I_, L_.sb_i, mp, rb, yv);
            for (int r = 0; r < rb; ++r) {
              op[r][h] = yv[r];
            }
          }
        }
      }
    }

    aux->cpu_rem.fetch_sub(1, std::memory_order_release);
  }
}

void Hy4Experts::cpu_run_jobs(const std::vector<CpuJob>& jobs, const float* x_f32, int M, float* y_f32) {
  if (jobs.empty()) return;
  HIVE_CHECK(host_ != nullptr, "hy4 cpu_run_jobs: host expert weights not loaded");
  HIVE_CHECK(M >= 1, "hy4 cpu_run_jobs: M out of range");

  ExpertsAux* aux = get_aux(this);
  aux->job_row_off.resize(jobs.size() + 1);
  aux->job_row_off[0] = 0;
  for (size_t j = 0; j < jobs.size(); ++j) {
    aux->job_row_off[j + 1] = aux->job_row_off[j] + jobs[j].rows.size();
  }
  const size_t total_rows = aux->job_row_off.back();
  if (aux->cpu_out_buf.size() < total_rows * H_) {
    aux->cpu_out_buf.resize(total_rows * H_);
  }

  auto run_wave = [&](int phase, int chunk, int n_chunks, size_t n_tasks) {
    cpu_jobs_ = &jobs;
    cpu_x_ = x_f32;
    cpu_M_ = M;
    aux->cpu_phase = phase;
    aux->cpu_chunk = chunk;
    aux->cpu_n_chunks = n_chunks;
    aux->cpu_n_tasks = n_tasks;
    cpu_next_job_.store(0, std::memory_order_relaxed);
    aux->cpu_rem.store(n_workers_, std::memory_order_release);
    const uint64_t next_gen = aux->cpu_gen.load(std::memory_order_relaxed) + 1;
    aux->cpu_gen.store(next_gen, std::memory_order_seq_cst);
    if (aux->cpu_sleeping.load(std::memory_order_seq_cst) > 0) {
      {
        std::lock_guard<std::mutex> lk(cpu_mu_);
        cpu_gen_ = next_gen;
      }
      cpu_cv_.notify_all();
    }
    while (aux->cpu_rem.load(std::memory_order_acquire) > 0) {
      _mm_pause();
    }
  };

  if (n_workers_ == 1 || jobs.size() >= static_cast<size_t>(n_workers_)) {
    run_wave(0, 0, 0, jobs.size());
  } else {
    if (aux->sharded_mid.size() < total_rows * I_) {
      aux->sharded_mid.resize(total_rows * I_);
    }

    int ch_i = 64;
    while (ch_i > 16 && static_cast<int>(jobs.size()) * ((I_ + ch_i - 1) / ch_i) < n_workers_ * 2) {
      ch_i /= 2;
    }
    const int nc_i = (I_ + ch_i - 1) / ch_i;
    run_wave(1, ch_i, nc_i, jobs.size() * static_cast<size_t>(nc_i));

    int ch_h = 64;
    while (ch_h > 16 && static_cast<int>(jobs.size()) * ((H_ + ch_h - 1) / ch_h) < n_workers_ * 2) {
      ch_h /= 2;
    }
    const int nc_h = (H_ + ch_h - 1) / ch_h;
    run_wave(2, ch_h, nc_h, jobs.size() * static_cast<size_t>(nc_h));
  }

  // Deterministic weighted AVX2 reduction across jobs into y_f32
  for (size_t j = 0; j < jobs.size(); ++j) {
    const size_t roff = aux->job_row_off[j];
    const auto& rows = jobs[j].rows;
    for (size_t r = 0; r < rows.size(); ++r) {
      float* dst = y_f32 + static_cast<size_t>(rows[r].first) * H_;
      const float* src = aux->cpu_out_buf.data() + (roff + r) * H_;
      const float wt = rows[r].second;
      const __m256 wv = _mm256_set1_ps(wt);
      int h = 0;
      for (; h + 8 <= H_; h += 8) {
        const __m256 a = _mm256_loadu_ps(dst + h);
        const __m256 b = _mm256_loadu_ps(src + h);
        _mm256_storeu_ps(dst + h, _mm256_fmadd_ps(b, wv, a));
      }
      for (; h < H_; ++h) dst[h] += src[h] * wt;
    }
  }
}

// ---- Decode & Prefill entry points ----------------------------------------------------------------------

void Hy4Experts::run_mxfp4_layer(int moe_li, int M, const int32_t* ids_h, const float* w_h,
                                const bf16* x_dev, float* out_f32_dev, cudaStream_t st, bool decode) {
  HIVE_CHECK(!asleep_ && (host_ || all_resident_), "Hy4 MXFP4: experts unavailable");
  HIVE_CHECK(ids_h && w_h && x_dev && out_f32_dev && M > 0 && M < (1 << 24), "Hy4 MXFP4: invalid layer arguments");
  compute_st_ = st;
  const double started = now_ms();
  prepare_mxfp4(M, st);
  commit_ready();
  auto* a = get_aux(this);
  const int cap = a->mx_grouped->max_rows();
  const k::GroupedBufs bufs = a->mx_bufs();
  uint8_t* xq = decode ? dec_xq_d_.as<uint8_t>() : mx_xq_d_.as<uint8_t>();
  uint8_t* xs = decode ? dec_xs_d_.as<uint8_t>() : mx_xs_d_.as<uint8_t>();
  k::act_quant_fp8(x_dev, M, H_, xq, xs, st);

  std::vector<std::vector<k::GroupedRef>> per(E_);
  for (int m = 0; m < M; ++m) for (int j = 0; j < K_; ++j) {
    const int e = ids_h[(size_t)m * K_ + j];
    if (e >= 0 && e < E_) per[e].push_back({0, m, w_h[(size_t)m * K_ + j]});
  }
  std::vector<gp::Expert> experts;
  std::vector<int> expert_ids, seg_rows, seg_first;
  // Expert order, hence FP32 addition order, is independent of residency and
  // staging-ring wrap. Split even a single hot expert at the row capacity.
  for (int e = 0; e < E_; ++e) {
    const int n = (int)per[e].size(), key = moe_li * E_ + e;
    if (!n) continue;
    const bool resident = slot_of_[key] >= 0;
    if (resident) HIVE_CHECK(slot_of_[key] < active_slots_, "Hy4 MXFP4: resident slot outside active cache");
    else { HIVE_CHECK(host_ && staging_, "Hy4 MXFP4: missing expert has no host backing"); step_used_.push_back(key); }
    stats_.routed += n;
    if (resident) stats_.hit += n;
    score_[key] += n;
    if (decode && resident) for (const auto& r : per[e]) ++row_hit_[r.m];
    gp::Expert ex{resident ? gp::kResident : gp::kStream, -1, (int)seg_rows.size(), 0};
    for (int first = 0; first < n; first += cap) {
      seg_first.push_back(first); seg_rows.push_back(std::min(cap, n - first));
    }
    ex.seg_end = (int)seg_rows.size();
    experts.push_back(ex); expert_ids.push_back(e);
  }
  std::vector<gp::Action> actions;
  uint32_t next_stage = 0;
  gp::plan_batches(experts, seg_rows, cap, std::max(1, n_staging_ / 2), n_staging_, next_stage, actions);
  const uint8_t* xq_sub[] = {xq};
  const uint8_t* xs_sub[] = {xs};
  float* acc_sub[] = {out_f32_dev};
  std::vector<k::GroupedSeg> segs;
  std::vector<k::GroupedRef> refs;
  std::vector<int> wait_si, free_si, stage_of(experts.size(), -1);
  auto flush = [&] {
    if (segs.empty()) return;
    const int ng = (int)segs.size(), nr = (int)refs.size();
    bool fused = decode && ng <= 128 && k::moe_decode_fused_ok(H_, I_, M, ng);
    for (const auto& s : segs) {
      const k::GroupDesc d{s.w1, s.s1, s.w3, s.s3, s.w2, s.s2, s.i0, s.n};
      fused = fused && k::moe_decode_desc_aligned(d);
    }
    std::function<void()> before_late;
    if (!wait_si.empty()) before_late = [&] {
      for (int si : wait_si) CUDA_CHECK(cudaStreamWaitEvent(st, copy_ev_[si], 0));
    };
    if (fused) {
      const int hb = a->dec_h2d_idx;
      if (a->dec_h2d_used[hb]) CUDA_CHECK(cudaEventSynchronize(a->dec_h2d_ev[hb]));
      const size_t off_rows = (size_t)ng * sizeof(k::GroupDesc);
      const size_t off_rw = off_rows + (size_t)nr * sizeof(int32_t);
      const size_t bytes = off_rw + (size_t)nr * sizeof(float);
      HIVE_CHECK(bytes <= a->dec_meta_d.n, "Hy4 MXFP4: decode metadata capacity");
      auto* h = a->dec_meta_h[hb];
      auto* desc = reinterpret_cast<k::GroupDesc*>(h);
      auto* rows = reinterpret_cast<int32_t*>(h + off_rows);
      auto* rw = reinterpret_cast<float*>(h + off_rw);
      for (int g = 0; g < ng; ++g) {
        const auto& s = segs[g];
        desc[g] = {s.w1, s.s1, s.w3, s.s3, s.w2, s.s2, s.i0, s.n};
      }
      for (int r = 0; r < nr; ++r) { rows[r] = refs[r].m; rw[r] = refs[r].rw; }
      CUDA_CHECK(cudaMemcpyAsync(a->dec_meta_d.p, h, bytes, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaEventRecord(a->dec_h2d_ev[hb], st));
      a->dec_h2d_used[hb] = true; a->dec_h2d_idx ^= 1;
      if (before_late) before_late();
      const auto* d = a->dec_meta_d.as<uint8_t>();
      // The caller owns initialization of acc; fused decode ADDS every
      // contribution in descriptor/row order, including across miss batches.
      k::moe_decode_fused(reinterpret_cast<const k::GroupDesc*>(d), ng, xq, xs,
          reinterpret_cast<const int32_t*>(d + off_rows), reinterpret_cast<const float*>(d + off_rw),
          0, nr, M, H_, I_, limit_, bufs.y, bufs.yq, bufs.ys, bufs.eout, out_f32_dev, st);
    } else {
      // Covers M=9..32 verify, n>8, large group counts and unaligned fused
      // descriptors; the native grouped executor has no small-M restriction.
      a->mx_grouped->run(segs.data(), ng, refs.data(), xq_sub, xs_sub, acc_sub, 1, &M,
                          H_, I_, limit_, bufs, st, before_late);
    }
    // Both w13 and w2 read compressed records: release only after all their
    // kernels are queued, and only after the last piece of a split expert.
    for (int si : free_si) CUDA_CHECK(cudaEventRecord(stage_ev_[si], st));
    segs.clear(); refs.clear(); wait_si.clear(); free_si.clear();
  };
  for (const auto& action : actions) {
    if (action.type == gp::kFlush) { flush(); continue; }
    const int e = expert_ids[action.x], key = moe_li * E_ + e;
    if (action.type == gp::kCopy) {
      const int si = action.si;
      CUDA_CHECK(cudaStreamWaitEvent(side_, stage_ev_[si], 0));
      CUDA_CHECK(cudaMemcpyAsync(staging_ + (size_t)si * L_.total, host_ + (size_t)key * L_.total,
                                 L_.total, cudaMemcpyHostToDevice, side_));
      CUDA_CHECK(cudaEventRecord(copy_ev_[si], side_));
      stage_of[action.x] = si;
      ++stats_.streamed;
    } else {
      const bool late = experts[action.x].kind != gp::kResident;
      const int si = stage_of[action.x];
      const uint8_t* rec = late ? staging_ + (size_t)si * L_.total : slots_ + (size_t)slot_of_[key] * L_.total;
      const int first = seg_first[action.seg], n = seg_rows[action.seg];
      segs.push_back({rec + L_.off_gw, rec + L_.off_gs, rec + L_.off_uw, rec + L_.off_us,
                      rec + L_.off_dw, rec + L_.off_ds, (int)refs.size(), n, late});
      refs.insert(refs.end(), per[e].begin() + first, per[e].begin() + first + n);
      if (late) { wait_si.push_back(si); if (action.last) free_si.push_back(si); }
    }
  }
  stats_.ms_layer += now_ms() - started;
}

bool Hy4Experts::can_direct_gpu_decode(int M) const {
  if (int4_) {
    static const bool enabled = !(getenv("HIVE_HY4_INT4_DIRECT") && strcmp(getenv("HIVE_HY4_INT4_DIRECT"), "0") == 0);
    if (!enabled || !all_resident_ || asleep_ || !slots_ || lent_slots_ > 0) return false;
    if (M < 1 || M > 128 || E_ < 1 || E_ > 512 || M * K_ > 2048) return false;
    return (((uintptr_t)slots_ & 15u) == 0) && ((L_.total & 15u) == 0);
  }
  static const bool enabled = !(getenv("HIVE_HY4_MX_DIRECT") && strcmp(getenv("HIVE_HY4_MX_DIRECT"), "0") == 0);
  if (!enabled || !mxfp4_ || !all_resident_ || asleep_ || !slots_ || lent_slots_ > 0) return false;
  if (M < 1 || M > 8 || E_ < 1 || E_ > 1024 || M * K_ > 128) return false;
  if (((uintptr_t)slots_ & 15u) != 0 || (L_.total & 15u) != 0) return false;
  return k::moe_decode_fused_ok(H_, I_, M, M * K_);
}

void Hy4Experts::record_direct_hit_stats(int n_moe_layers, int M) {
  if (n_moe_layers <= 0 || M <= 0) return;
  const uint64_t pairs = static_cast<uint64_t>(n_moe_layers) * static_cast<uint64_t>(M) * static_cast<uint64_t>(K_);
  stats_.routed += pairs;
  stats_.hit += pairs;
  for (int m = 0; m < M && m < 128; ++m) row_hit_[m] += n_moe_layers * K_;
}

namespace {
thread_local bool g_hy4_direct_zero_out = false;
}  // namespace

void hy4_int4_direct_group_zero(const int32_t* ids_d, const float* w_d,
                                const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                                int M, int K, int E,
                                Hy4Int4Group* groups_out, int32_t* pair_row_out, float* pair_w_out,
                                int32_t* counts_out, float* zero_out_d, int zero_elems, cudaStream_t st);
void hy4_mx_direct_group_zero(const int32_t* ids_d, const float* w_d,
                              const uint8_t* layer_slots_base, const Hy4ExpertLayout& L,
                              int M, int K, int E,
                              k::GroupDesc* desc_out, int32_t* rows_out, float* rw_out,
                              int32_t* counts_out, float* zero_out_d, int zero_elems, cudaStream_t st);

Hy4DirectZeroScope::Hy4DirectZeroScope(bool enable) noexcept : prev(g_hy4_direct_zero_out) {
  g_hy4_direct_zero_out = enable;
}
Hy4DirectZeroScope::~Hy4DirectZeroScope() noexcept {
  g_hy4_direct_zero_out = prev;
}
bool hy4_direct_zero_active() noexcept {
  return g_hy4_direct_zero_out;
}

void Hy4Experts::decode_layer_gpu_direct(int moe_li, int M, const int32_t* ids_d, const float* w_d,
                                         const bf16* x_dev, float* out_f32_dev, cudaStream_t st,
                                         bool record_stats) {
  HIVE_CHECK(moe_li >= 0 && moe_li < n_moe_ && can_direct_gpu_decode(M), "hy4 decode_layer_gpu_direct: invalid state");
  compute_st_ = st;
  auto* a = get_aux(this);
  const uint8_t* layer_base = slots_ + static_cast<size_t>(moe_li) * static_cast<size_t>(E_) * L_.total;
  float* zero_ptr = g_hy4_direct_zero_out ? out_f32_dev : nullptr;
  const int zero_n = g_hy4_direct_zero_out ? (M * L_.H) : 0;
  if (int4_) {
    const int max_groups = std::min(E_, M * K_);
    hy4_int4_direct_group_zero(ids_d, w_d, layer_base, L_, M, K_, E_,
                               a->int4_dir_grp_d.as<Hy4Int4Group>(),
                               a->int4_dir_rows_d.as<int32_t>(),
                               a->int4_dir_rw_d.as<float>(),
                               a->int4_dir_cnt_d.as<int32_t>(), zero_ptr, zero_n, st);
    hy4_moe_int4_decode_direct(a->int4_dir_grp_d.as<Hy4Int4Group>(),
                               a->int4_dir_cnt_d.as<int32_t>(),
                               max_groups, M, L_,
                               a->int4_dir_rows_d.as<int32_t>(),
                               a->int4_dir_rw_d.as<float>(),
                               x_dev, limit_, dec_mid_d_.as<bf16>(), out_f32_dev, st);
    if (record_stats) record_direct_hit_stats(1, M);
    return;
  }
  const auto bufs = a->mx_bufs();
  const int max_groups = M * K_;
  hy4_mx_direct_group_zero(ids_d, w_d, layer_base, L_, M, K_, E_,
                           a->mx_dir_desc_d.as<k::GroupDesc>(), a->mx_dir_rows_d.as<int32_t>(),
                           a->mx_dir_rw_d.as<float>(), a->mx_dir_cnt_d.as<int32_t>(),
                           zero_ptr, zero_n, st);
  k::act_quant_fp8(x_dev, M, H_, dec_xq_d_.as<uint8_t>(), dec_xs_d_.as<uint8_t>(), st);
  k::moe_decode_fused_dev(a->mx_dir_desc_d.as<k::GroupDesc>(), max_groups,
                          k::DfDevCount{a->mx_dir_cnt_d.as<int32_t>(), 0, -1, 1},
                          dec_xq_d_.as<uint8_t>(), dec_xs_d_.as<uint8_t>(),
                          a->mx_dir_rows_d.as<int32_t>(), a->mx_dir_rw_d.as<float>(),
                          M, H_, I_, limit_, bufs.y, bufs.yq, bufs.ys, bufs.eout, out_f32_dev, st);
  if (record_stats) record_direct_hit_stats(1, M);
}

bool Hy4Experts::can_direct_gpu_prefill() const {
  if (!int4_) return false;
  static const bool tc_prefill = !(getenv("HIVE_HY4_INT4_TC_PREFILL") && strcmp(getenv("HIVE_HY4_INT4_TC_PREFILL"), "0") == 0);
  static const bool gpu_direct = !(getenv("HIVE_HY4_MOE_GPU_DIRECT_PREFILL") && strcmp(getenv("HIVE_HY4_MOE_GPU_DIRECT_PREFILL"), "0") == 0);
  if (!tc_prefill || !gpu_direct || !all_resident_ || asleep_ || !slots_ || lent_slots_ > 0) return false;
  if (E_ < 1 || E_ > 512 || (L_.H % 128 != 0) || (L_.I % 128 != 0)) return false;
  return (((uintptr_t)slots_ & 15u) == 0) && ((L_.total & 15u) == 0);
}

void Hy4Experts::prefill_layer_gpu_direct(int moe_li, int T, const int32_t* ids_d, const float* w_d,
                                          const bf16* x_dev, float* out_f32_dev, cudaStream_t st) {
  HIVE_CHECK(moe_li >= 0 && moe_li < n_moe_ && T > 0 && can_direct_gpu_prefill(),
             "hy4 prefill_layer_gpu_direct: invalid state");
  compute_st_ = st;
  auto* a = get_aux(this);
  const uint8_t* layer_base = slots_ + static_cast<size_t>(moe_li) * static_cast<size_t>(E_) * L_.total;
  static const bool sm120_moe = !(getenv("HIVE_HY4_SM120_MOE") && strcmp(getenv("HIVE_HY4_SM120_MOE"), "0") == 0);
  static const bool fp8_mid   = sm120_moe && !(getenv("HIVE_HY4_MOE_FP8_MID") && strcmp(getenv("HIVE_HY4_MOE_FP8_MID"), "0") == 0);
  const size_t row_bytes = fp8_mid
      ? (static_cast<size_t>(I_) + static_cast<size_t>(I_ / 64) * sizeof(float))
      : (static_cast<size_t>(I_) * sizeof(bf16));
  const size_t max_slice_pairs = std::max<size_t>(1024, (pf_gw_d_.n - 256u) / row_bytes);
  const int max_wave_T = std::max<int>(1, static_cast<int>(max_slice_pairs / static_cast<size_t>(K_)));
  if (fp8_mid) {
    const size_t need_xq = static_cast<size_t>(T) * static_cast<size_t>(H_);
    const size_t need_xs = static_cast<size_t>(T) * static_cast<size_t>(L_.sb_h) * sizeof(float);
    if (a->int4_pf_xq_d.n < need_xq) a->int4_pf_xq_d.alloc(need_xq);
    if (a->int4_pf_xs_d.n < need_xs) a->int4_pf_xs_d.alloc(need_xs);
  }
  for (int t0 = 0; t0 < T; t0 += max_wave_T) {
    const int sub_T = std::min(max_wave_T, T - t0);
    const int np = sub_T * K_;
    const int max_tiles = (np <= E_) ? np : (E_ + (np - E_) / 64 + 1);
    if (a->int4_pf_tiles_d.n < static_cast<size_t>(max_tiles) * sizeof(Hy4Int4Tile)) {
      a->int4_pf_tiles_d.alloc(static_cast<size_t>(max_tiles) * sizeof(Hy4Int4Tile));
    }
    if (a->int4_pf_rows_d.n < static_cast<size_t>(np) * sizeof(int32_t)) {
      a->int4_pf_rows_d.alloc(static_cast<size_t>(np) * sizeof(int32_t));
    }
    if (a->int4_pf_rw_d.n < static_cast<size_t>(np) * sizeof(float)) {
      a->int4_pf_rw_d.alloc(static_cast<size_t>(np) * sizeof(float));
    }
    if (a->int4_pf_ntiles_d.n < 4 * sizeof(int32_t)) {
      a->int4_pf_ntiles_d.alloc(4 * sizeof(int32_t));
    }
    hy4_int4_prefill_group(ids_d + static_cast<size_t>(t0) * K_,
                           w_d + static_cast<size_t>(t0) * K_,
                           layer_base, L_, sub_T, t0, K_, E_,
                           a->int4_pf_tiles_d.as<Hy4Int4Tile>(),
                           a->int4_pf_ntiles_d.as<int32_t>(),
                           a->int4_pf_rows_d.as<int32_t>(),
                           a->int4_pf_rw_d.as<float>(), st);
    if (fp8_mid) {
      uint8_t* mid_q_d = pf_gw_d_.as<uint8_t>();
      const size_t q_bytes = (static_cast<size_t>(np) * static_cast<size_t>(I_) + 255u) & ~size_t(255u);
      float* mid_s_d = reinterpret_cast<float*>(mid_q_d + q_bytes);
      hy4_moe_int4_tc_prefill_fp8mid(a->int4_pf_tiles_d.as<Hy4Int4Tile>(),
                                     a->int4_pf_ntiles_d.as<int32_t>(),
                                     max_tiles, L_, T,
                                     a->int4_pf_rows_d.as<int32_t>(),
                                     a->int4_pf_rw_d.as<float>(),
                                     x_dev, a->int4_pf_xq_d.as<uint8_t>(), a->int4_pf_xs_d.as<float>(),
                                     limit_, mid_q_d, mid_s_d, out_f32_dev, st);
    } else {
      hy4_moe_int4_tc_prefill_indirect(a->int4_pf_tiles_d.as<Hy4Int4Tile>(),
                                       a->int4_pf_ntiles_d.as<int32_t>(),
                                       max_tiles, L_,
                                       a->int4_pf_rows_d.as<int32_t>(),
                                       a->int4_pf_rw_d.as<float>(),
                                       x_dev, limit_, pf_gw_d_.as<bf16>(), out_f32_dev, st);
    }
  }
  record_direct_hit_stats(1, T);
}

void Hy4Experts::decode_layer(int moe_li, int M, const int32_t* ids_h, const float* w_h, const bf16* x_dev,
                              float* out_f32_dev, cudaStream_t st, const bf16* x_host) {
  HIVE_CHECK(moe_li >= 0 && moe_li < n_moe_ && M >= 1 && M <= 128, "hy4 decode_layer: invalid args");
  if (int4_) {
    if (all_resident_ && slots_ && !asleep_) {
      CUDA_CHECK(cudaMemcpyAsync(dec_row_d_.p, ids_h, static_cast<size_t>(M) * K_ * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(dec_w_d_.p, w_h, static_cast<size_t>(M) * K_ * sizeof(float), cudaMemcpyHostToDevice, st));
      decode_layer_gpu_direct(moe_li, M, dec_row_d_.as<int32_t>(), dec_w_d_.as<float>(), x_dev, out_f32_dev, st, true);
      return;
    }
    compute_st_ = st;
    commit_ready();
    std::vector<std::vector<std::pair<int32_t, float>>> per(E_);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K_; ++k) {
        const int e = ids_h[static_cast<size_t>(m) * K_ + k];
        if (e >= 0 && e < E_) per[e].push_back({m, w_h[static_cast<size_t>(m) * K_ + k]});
      }
    }
    int si_next = 0;
    for (int e = 0; e < E_; ++e) {
      if (per[e].empty()) continue;
      const int key = moe_li * E_ + e;
      const int R = static_cast<int>(per[e].size());
      score_[key] += R;
      stats_.routed += R;
      const int slot = slot_of_[key];
      const uint8_t* rec = nullptr;
      int si = -1;
      if (slot >= 0 && slot < active_slots_) {
        stats_.hit += R;
        rec = slots_ + static_cast<size_t>(slot) * L_.total;
      } else {
        HIVE_CHECK(host_ && staging_, "hy4 INT4 decode_layer: missing host backing");
        step_used_.push_back(key);
        ++stats_.streamed;
        si = si_next++ % n_staging_;
        CUDA_CHECK(cudaStreamWaitEvent(side_, stage_ev_[si], 0));
        CUDA_CHECK(cudaMemcpyAsync(staging_ + static_cast<size_t>(si) * L_.total,
                                   host_ + static_cast<size_t>(key) * L_.total, L_.total, cudaMemcpyHostToDevice, side_));
        CUDA_CHECK(cudaEventRecord(copy_ev_[si], side_));
        CUDA_CHECK(cudaStreamWaitEvent(st, copy_ev_[si], 0));
        rec = staging_ + static_cast<size_t>(si) * L_.total;
      }
      for (int r0 = 0; r0 < R; r0 += 8) {
        const int rb = std::min(8, R - r0);
        for (int r = 0; r < rb; ++r) {
          dec_row_h_[r] = per[e][r0 + r].first;
          dec_w_h_[r] = per[e][r0 + r].second;
        }
        CUDA_CHECK(cudaMemcpyAsync(dec_row_d_.p, dec_row_h_, static_cast<size_t>(rb) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dec_w_d_.p, dec_w_h_, static_cast<size_t>(rb) * sizeof(float), cudaMemcpyHostToDevice, st));
        hy4_moe_int4_single_small(rec, L_, dec_row_d_.as<int32_t>(), dec_w_d_.as<float>(), rb, x_dev, limit_,
                                  dec_mid_d_.as<bf16>(), out_f32_dev, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
      }
      if (si >= 0) CUDA_CHECK(cudaEventRecord(stage_ev_[si], st));
    }
    return;
  }
  if (mxfp4_) { run_mxfp4_layer(moe_li, M, ids_h, w_h, x_dev, out_f32_dev, st, true); return; }
  compute_st_ = st;
  const double t0 = now_ms();
  ExpertsAux* aux = get_aux(this);

  commit_ready();

  // Group resident hits by unique expert slot (each 6.75 MiB expert streams ONCE across all M rows!)
  struct GpuGroup {
    int slot = 0;
    int cnt = 0;
    int32_t rows[16]{};
    float wts[16]{};
  };
  std::vector<GpuGroup> gpu_groups;
  gpu_groups.reserve(static_cast<size_t>(M) * K_);
  std::vector<CpuJob> cpu_jobs;

  int np = 0;
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K_; ++k) {
      const int e = ids_h[static_cast<size_t>(m) * K_ + k];
      if (e < 0 || e >= E_) continue;
      const float wt = w_h[static_cast<size_t>(m) * K_ + k];
      const int key = moe_li * E_ + e;
      score_[key] += 1.f;
      ++stats_.routed;
      const int s = slot_of_[key];
      if (s >= 0 && s < active_slots_) {
        ++np;
        ++stats_.hit;
        ++row_hit_[m];
        auto it = std::find_if(gpu_groups.begin(), gpu_groups.end(), [&](const GpuGroup& g) { return g.slot == s && g.cnt < 8; });
        if (it == gpu_groups.end()) {
          GpuGroup g;
          g.slot = s;
          g.cnt = 1;
          g.rows[0] = m;
          g.wts[0] = wt;
          gpu_groups.push_back(g);
        } else {
          it->rows[it->cnt] = m;
          it->wts[it->cnt] = wt;
          ++it->cnt;
        }
      } else {
        ++stats_.cpu;
        ++row_cpu_[m];
        step_used_.push_back(key);
        auto it = std::find_if(cpu_jobs.begin(), cpu_jobs.end(), [&](const CpuJob& j) { return j.key == key; });
        if (it == cpu_jobs.end()) {
          CpuJob job;
          job.key = key;
          job.rows.push_back({m, wt});
          cpu_jobs.push_back(std::move(job));
        } else {
          it->rows.push_back({m, wt});
        }
      }
    }
  }

  // If CPU misses exist and caller did not supply x_host, fetch x_dev -> dec_x_h_ BEFORE launching
  // GPU hits so GPU hit execution and CPU miss execution overlap concurrently!
  const bf16* x_src_h = x_host;
  if (!cpu_jobs.empty() && !x_src_h) {
    CUDA_CHECK(cudaMemcpyAsync(dec_x_h_, x_dev, static_cast<size_t>(M) * H_ * sizeof(bf16), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    x_src_h = dec_x_h_;
  }

  // Launch grouped GPU hits asynchronously on stream `st` using a single packed double-buffered H2D slab
  if (!gpu_groups.empty()) {
    const int hb = aux->dec_h2d_idx;
    if (aux->dec_h2d_used[hb]) {
      CUDA_CHECK(cudaEventSynchronize(aux->dec_h2d_ev[hb]));
      aux->dec_h2d_used[hb] = false;
    }

    const int n_groups = static_cast<int>(gpu_groups.size());
    const size_t off_rec = 0;
    const size_t off_off = off_rec + static_cast<size_t>(n_groups) * sizeof(const uint8_t*);
    const size_t off_cnt = off_off + static_cast<size_t>(n_groups) * sizeof(int32_t);
    const size_t off_row = off_cnt + static_cast<size_t>(n_groups) * sizeof(int32_t);
    const size_t off_w   = off_row + static_cast<size_t>(np) * sizeof(int32_t);
    const size_t meta_total = off_w + static_cast<size_t>(np) * sizeof(float);

    uint8_t* mh = aux->dec_meta_h[hb];
    const uint8_t** grp_rec_h = reinterpret_cast<const uint8_t**>(mh + off_rec);
    int32_t* grp_off_h = reinterpret_cast<int32_t*>(mh + off_off);
    int32_t* grp_cnt_h = reinterpret_cast<int32_t*>(mh + off_cnt);
    int32_t* pair_row_h = reinterpret_cast<int32_t*>(mh + off_row);
    float* pair_w_h = reinterpret_cast<float*>(mh + off_w);

    int off = 0;
    int max_cnt = 1;
    for (int g = 0; g < n_groups; ++g) {
      const GpuGroup& gg = gpu_groups[g];
      grp_rec_h[g] = slots_ + static_cast<size_t>(gg.slot) * L_.total;
      grp_off_h[g] = off;
      grp_cnt_h[g] = gg.cnt;
      if (gg.cnt > max_cnt) max_cnt = gg.cnt;
      for (int r = 0; r < gg.cnt; ++r) {
        pair_row_h[off + r] = gg.rows[r];
        pair_w_h[off + r] = gg.wts[r];
      }
      off += gg.cnt;
    }

    CUDA_CHECK(cudaMemcpyAsync(aux->dec_meta_d.p, mh, meta_total, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaEventRecord(aux->dec_h2d_ev[hb], st));
    aux->dec_h2d_used[hb] = true;
    aux->dec_h2d_idx ^= 1;

    uint8_t* md = aux->dec_meta_d.as<uint8_t>();
    hy4_moe_fp8_decode_grouped(reinterpret_cast<const uint8_t* const*>(md + off_rec),
                               reinterpret_cast<const int32_t*>(md + off_off),
                               reinterpret_cast<const int32_t*>(md + off_cnt),
                               n_groups, max_cnt, L_,
                               reinterpret_cast<const int32_t*>(md + off_row),
                               reinterpret_cast<const float*>(md + off_w),
                               x_dev, limit_, dec_mid_d_.as<bf16>(), out_f32_dev, st);
  }

  // Run CPU misses concurrently with GPU hits, then accumulate directly from UVA double-buffered pinned host RAM
  // (avoids H2D DMA queueing behind side_ promotions AND eliminates trailing cudaStreamSynchronize!)
  if (!cpu_jobs.empty()) {
    const size_t n_elems = static_cast<size_t>(M) * H_;
    aux->dec_x_f32.resize(n_elems);
    bf16_to_f32_avx2(x_src_h, aux->dec_x_f32.data(), n_elems);

    const int yb = aux->dec_y_idx;
    if (aux->dec_y_used[yb]) {
      CUDA_CHECK(cudaEventSynchronize(aux->dec_y_ev[yb]));
      aux->dec_y_used[yb] = false;
    }
    float* yh = aux->dec_y_h[yb];
    std::memset(yh, 0, n_elems * sizeof(float));

    const double tc0 = now_ms();
    cpu_run_jobs(cpu_jobs, aux->dec_x_f32.data(), M, yh);
    stats_.ms_cpu += now_ms() - tc0;

    hive::glm::add_f32(out_f32_dev, yh, n_elems, st);
    CUDA_CHECK(cudaEventRecord(aux->dec_y_ev[yb], st));
    aux->dec_y_used[yb] = true;
    aux->dec_y_idx ^= 1;
  }

  stats_.ms_layer += now_ms() - t0;
}

void Hy4Experts::ensure_prefill_scratch(int max_rows) {
  if (max_rows > pf_row_cap_) {
    const int cap = std::max(max_rows, 256);
    pf_x_d_.alloc(static_cast<size_t>(cap) * H_ * sizeof(bf16));
    pf_g_d_.alloc(static_cast<size_t>(cap) * I_ * sizeof(bf16));
    pf_u_d_.alloc(static_cast<size_t>(cap) * I_ * sizeof(bf16));
    pf_y_d_.alloc(static_cast<size_t>(cap) * H_ * sizeof(bf16));
    pf_row_cap_ = cap;
  }
}

void Hy4Experts::prefill_layer_batched(int moe_li, int T, const int32_t* ids_h, const float* w_h,
                                      const bf16* x_dev, float* out_f32_dev, Blas& blas, cudaStream_t st) {
  const double started = now_ms();
  commit_ready();
  blas.set_stream(st);
  auto* aux = get_aux(this);
  auto& pf = aux->pf[aux->pf_next];
  aux->pf_next ^= 1;
  CUDA_CHECK(cudaEventSynchronize(pf.done));
  struct Completion {
    cudaEvent_t event;
    cudaStream_t stream, side;
    int exceptions = std::uncaught_exceptions();
    ~Completion() {
      if (std::uncaught_exceptions() > exceptions) CUDA_CHECK(cudaStreamSynchronize(side));
      CUDA_CHECK(cudaEventRecord(event, stream));
    }
  } completion{pf.done, st, side_};

  std::vector<std::vector<std::pair<int32_t, float>>> per(E_);
  for (int t = 0; t < T; ++t) for (int k = 0; k < K_; ++k) {
    const int e = ids_h[(size_t)t * K_ + k];
    if (e >= 0 && e < E_) per[e].push_back({t, w_h[(size_t)t * K_ + k]});
  }
  struct Record {
    const uint8_t* ptr = nullptr;
    int slot = -1, stage = -1, last_batch = -1;
    bool miss = false, issued = false;
  };
  struct Piece { int expert, first, rows; };
  struct Batch {
    std::vector<Piece> pieces;
    int rows = 0, n_dest = 0;
    size_t host_off = 0, row_off = 0, dest_off = 0, idx_off = 0, wt_off = 0, bytes = 0;
    std::array<int, 64> counts{};
  };
  struct Pointers {
    const uint8_t* recs[32];
    const void* gu_a[64]; const void* gu_b[64]; void* gu_c[64];
    const void* dn_a[32]; const void* dn_b[32]; void* dn_c[32];
  };
  std::vector<Record> records(E_);
  std::vector<Batch> batches;
  Batch current;
  int free_cursor = 0, next_stage = 0;
  auto flush = [&] {
    if (current.pieces.empty()) return;
    for (const auto& p : current.pieces) records[p.expert].last_batch = (int)batches.size();
    batches.push_back(std::move(current));
    current = Batch{};
  };
  // Preserve ascending expert order across batches, including a split expert.
  // Each expert appears at most once per batch and every piece has <=4096 rows.
  for (int e = 0; e < E_; ++e) {
    const int rows = (int)per[e].size(), key = moe_li * E_ + e;
    if (!rows) continue;
    stats_.routed += rows;
    score_[key] += rows;
    auto& rec = records[e];
    rec.slot = slot_of_[key];
    if (rec.slot >= 0) {
      HIVE_CHECK(rec.slot < active_slots_, "Hy4 batch: resident slot outside active cache");
      stats_.hit += rows;
    } else {
      HIVE_CHECK(host_ && staging_ && !asleep_, "Hy4 batch: expert storage unavailable");
      rec.miss = true;
      bool pending_key = false;
      for (const auto& p : promos_) if (p.key == key) { pending_key = true; break; }
      while (free_cursor < active_slots_ && (key_of_slot_[free_cursor] >= 0 || pending_[free_cursor])) ++free_cursor;
      // Reserve by cursor only. Publish residency after this copy is submitted,
      // so an exception during planning cannot leave an uninitialized cache hit.
      if (!pending_key && free_cursor < active_slots_) rec.slot = free_cursor++;
      else rec.stage = next_stage++ % n_staging_;
    }
    rec.ptr = rec.slot >= 0 ? slots_ + (size_t)rec.slot * L_.total : staging_ + (size_t)rec.stage * L_.total;
    for (int first = 0; first < rows;) {
      if ((int)current.pieces.size() == batch_experts_ || current.rows == batch_rows_cap_) flush();
      const int n = std::min({4096, rows - first, batch_rows_cap_ - current.rows});
      current.pieces.push_back({e, first, n});
      current.rows += n;
      first += n;
      if (first < rows) flush();
    }
  }
  flush();
  if (batches.empty()) return;

  auto align = [](size_t n) { return (n + 255) & ~size_t(255); };
  size_t host_bytes = 0, device_bytes = 0;
  for (auto& b : batches) {
    b.host_off = host_bytes;
    b.row_off = align(sizeof(Pointers));
    b.dest_off = align(b.row_off + (size_t)b.rows * sizeof(int32_t));
    b.idx_off = align(b.dest_off + (size_t)b.rows * sizeof(Hy4MoeDest));
    b.wt_off = align(b.idx_off + (size_t)b.rows * sizeof(int32_t));
    b.bytes = align(b.wt_off + (size_t)b.rows * sizeof(float));
    host_bytes += b.bytes;
    device_bytes = std::max(device_bytes, b.bytes);
  }
  if (host_bytes > pf.batch_cap) {
    if (pf.batch_h) CUDA_CHECK(cudaFreeHost(pf.batch_h));
    pf.batch_h = nullptr;
    pf.batch_cap = 0;
    CUDA_CHECK(cudaMallocHost(&pf.batch_h, host_bytes));
    pf.batch_cap = host_bytes;
  }
  // Only one batch of metadata lives on device, reused in stream order.
  // Pinned metadata for the whole layer is immutable until pf.done completes.
  if (device_bytes > pf.batch_d.n) pf.batch_d.alloc(device_bytes);
  const size_t need_w = static_cast<size_t>(batch_experts_) * I_ * H_ * sizeof(bf16);
  if (pf_uw_d_.n < need_w) pf_uw_d_.alloc(need_w);
  if (pf_dw_d_.n < need_w) pf_dw_d_.alloc(need_w);
  std::vector<int> dest_index(T, -1);
  for (auto& b : batches) {
    auto* base = static_cast<uint8_t*>(pf.batch_h) + b.host_off;
    auto* p = new (base) Pointers{};
    auto* rows = reinterpret_cast<int32_t*>(base + b.row_off);
    auto* dests = reinterpret_cast<Hy4MoeDest*>(base + b.dest_off);
    auto* idx = reinterpret_cast<int32_t*>(base + b.idx_off);
    auto* wt = reinterpret_cast<float*>(base + b.wt_off);
    const int B = (int)b.pieces.size();
    std::vector<float> row_weights(b.rows);
    int off = 0;
    for (int g = 0; g < B; ++g) {
      const Piece piece = b.pieces[g];
      p->recs[g] = records[piece.expert].ptr;
      b.counts[g] = b.counts[B + g] = piece.rows;
      p->gu_a[g] = p->gu_a[B + g] = pf_x_d_.as<bf16>() + (size_t)off * H_;
      p->gu_b[g] = pf_gw_d_.as<bf16>() + (size_t)g * I_ * H_;
      p->gu_b[B + g] = pf_uw_d_.as<bf16>() + (size_t)g * I_ * H_;
      p->gu_c[g] = pf_g_d_.as<bf16>() + (size_t)off * I_;
      p->gu_c[B + g] = pf_u_d_.as<bf16>() + (size_t)off * I_;
      p->dn_a[g] = p->gu_c[g];
      p->dn_b[g] = pf_dw_d_.as<bf16>() + (size_t)g * H_ * I_;
      p->dn_c[g] = pf_y_d_.as<bf16>() + (size_t)off * H_;
      for (int r = 0; r < piece.rows; ++r) {
        const auto [row, weight] = per[piece.expert][piece.first + r];
        rows[off] = row; row_weights[off] = weight; ++off;
      }
    }
    // Linear-time compact adjacency lists. Walking source rows in their packed
    // expert order fixes contribution order without sorting every routed pair.
    for (int i = 0; i < b.rows; ++i) {
      int& di = dest_index[rows[i]];
      if (di < 0) { di = b.n_dest++; dests[di] = {rows[i], 0, 0}; }
      ++dests[di].count;
    }
    int next = 0;
    std::vector<int> cursor(b.n_dest);
    for (int i = 0; i < b.n_dest; ++i) {
      dests[i].off = cursor[i] = next;
      next += dests[i].count;
    }
    for (int i = 0; i < b.rows; ++i) {
      const int j = cursor[dest_index[rows[i]]]++;
      idx[j] = i; wt[j] = row_weights[i];
    }
    for (int i = 0; i < b.n_dest; ++i) dest_index[dests[i].row] = -1;
  }

  auto issue = [&](int bi) {
    for (const auto& p : batches[bi].pieces) {
      auto& rec = records[p.expert];
      if (!rec.miss || rec.issued) continue;
      const int key = moe_li * E_ + p.expert;
      if (rec.stage >= 0) CUDA_CHECK(cudaStreamWaitEvent(side_, stage_ev_[rec.stage], 0));
      CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(rec.ptr), host_ + (size_t)key * L_.total,
                                 L_.total, cudaMemcpyHostToDevice, side_));
      rec.issued = true;
      ++stats_.streamed;
      if (rec.slot >= 0) {
        // Free-slot DMA goes straight to cache: no staging slot or D2D copy.
        slot_of_[key] = rec.slot; key_of_slot_[rec.slot] = key; ++stats_.promoted;
      }
    }
    CUDA_CHECK(cudaEventRecord(aux->batch_copied[bi & 1], side_));
  };
  issue(0);
  for (int bi = 0; bi < (int)batches.size(); ++bi) {
    const auto& b = batches[bi];
    const int B = (int)b.pieces.size();
    auto* d = pf.batch_d.as<uint8_t>();
    auto* ptrs = reinterpret_cast<Pointers*>(d);
    CUDA_CHECK(cudaMemcpyAsync(d, static_cast<uint8_t*>(pf.batch_h) + b.host_off, b.bytes, cudaMemcpyHostToDevice, st));
    hy4_moe_gather_rows(x_dev, reinterpret_cast<int32_t*>(d + b.row_off), b.rows, H_, pf_x_d_.as<bf16>(), st);
    CUDA_CHECK(cudaStreamWaitEvent(st, aux->batch_copied[bi & 1], 0));
    if (int4_) hy4_moe_int4_dequant_batch(ptrs->recs, B, L_, pf_gw_d_.as<bf16>(), pf_uw_d_.as<bf16>(), pf_dw_d_.as<bf16>(), st);
    else hy4_moe_fp8_dequant_batch(ptrs->recs, B, L_, pf_gw_d_.as<bf16>(), pf_uw_d_.as<bf16>(), pf_dw_d_.as<bf16>(), st);
    for (const auto& p : b.pieces) {
      const auto& rec = records[p.expert];
      if (rec.stage >= 0 && rec.last_batch == bi) CUDA_CHECK(cudaEventRecord(stage_ev_[rec.stage], st));
    }
    // The next batch can overwrite released FP8 staging while this batch uses
    // its BF16 scratch for grouped GEMMs. A split expert retains its record.
    if (bi + 1 < (int)batches.size()) issue(bi + 1);
    blas.gemm_bf16_grouped(ptrs->gu_a, ptrs->gu_b, ptrs->gu_c, b.counts.data(), I_, H_, 2 * B);
    hy4_moe_swiglu_clamped(pf_g_d_.as<bf16>(), pf_u_d_.as<bf16>(), pf_g_d_.as<bf16>(), b.rows, I_, limit_, st);
    blas.gemm_bf16_grouped(ptrs->dn_a, ptrs->dn_b, ptrs->dn_c, b.counts.data(), H_, I_, B);
    hy4_moe_scatter_add_ordered(pf_y_d_.as<bf16>(), reinterpret_cast<Hy4MoeDest*>(d + b.dest_off), b.n_dest,
        reinterpret_cast<int32_t*>(d + b.idx_off), reinterpret_cast<float*>(d + b.wt_off), H_, out_f32_dev, st);
  }
  if (getenv("HIVE_HY4_PREFILL_ASYNC") && strcmp(getenv("HIVE_HY4_PREFILL_ASYNC"), "0") == 0)
    CUDA_CHECK(cudaStreamSynchronize(st));
  stats_.ms_layer += now_ms() - started;
}

void Hy4Experts::prefill_layer_int4_tc(int moe_li, int T, const int32_t* ids_h, const float* w_h,
                                       const bf16* x_dev, float* out_f32_dev, cudaStream_t st) {
  const double started = now_ms();
  auto* aux = get_aux(this);
  auto& pf = aux->pf[aux->pf_next];
  aux->pf_next ^= 1;
  CUDA_CHECK(cudaEventSynchronize(pf.done));

  // Flat 2-pass counting sort (zero heap vectors per expert!)
  std::vector<int32_t> cnt(E_, 0), off(E_, 0);
  size_t total_pairs = 0;
  const size_t n_in = static_cast<size_t>(T) * K_;
  for (size_t p = 0; p < n_in; ++p) {
    const int e = ids_h[p];
    if (e >= 0 && e < E_) {
      ++cnt[e];
      ++total_pairs;
    }
  }
  if (total_pairs == 0) {
    CUDA_CHECK(cudaEventRecord(pf.done, st));
    return;
  }

  int32_t running = 0;
  for (int e = 0; e < E_; ++e) {
    off[e] = running;
    running += cnt[e];
  }
  std::vector<int32_t> flat_rows(total_pairs);
  std::vector<float> flat_wts(total_pairs);
  std::vector<int32_t> cur = off;
  for (int t = 0; t < T; ++t) {
    const size_t base = static_cast<size_t>(t) * K_;
    for (int k = 0; k < K_; ++k) {
      const int e = ids_h[base + k];
      if (e >= 0 && e < E_) {
        const int dst = cur[e]++;
        flat_rows[dst] = t;
        flat_wts[dst] = w_h[base + k];
      }
    }
  }

  // Reuse pf_gw_d_ (72 MiB = 24,576 intermediate BF16 rows) as mid_buf_d with zero extra VRAM allocation.
  const size_t max_slice_pairs = std::max<size_t>(1024, pf_gw_d_.n / (static_cast<size_t>(I_) * sizeof(bf16)));
  constexpr int kTileM = 64;
  const uint8_t* layer_base = slots_ + static_cast<size_t>(moe_li) * static_cast<size_t>(E_) * L_.total;

  struct Slice {
    std::vector<Hy4Int4Tile> tiles;
    int32_t pair_start = 0;
    int32_t pair_count = 0;
    size_t host_off = 0, row_off = 0, wt_off = 0, bytes = 0;
  };
  std::vector<Slice> slices;
  Slice cur_sl;
  cur_sl.pair_start = 0;
  auto flush = [&] {
    if (!cur_sl.tiles.empty()) {
      slices.push_back(std::move(cur_sl));
      cur_sl = Slice{};
    }
  };
  for (int e = 0; e < E_; ++e) {
    const int n = cnt[e];
    if (n == 0) continue;
    stats_.routed += n;
    stats_.hit += n;
    score_[moe_li * E_ + e] += n;
    const uint8_t* rec = layer_base + static_cast<size_t>(e) * L_.total;
    for (int first = 0; first < n; first += kTileM) {
      const int tc = std::min(kTileM, n - first);
      if (cur_sl.pair_count + tc > static_cast<int>(max_slice_pairs)) {
        flush();
        cur_sl.pair_start = off[e] + first;
      }
      if (cur_sl.tiles.empty()) cur_sl.pair_start = off[e] + first;
      cur_sl.tiles.push_back({rec, cur_sl.pair_count, tc});
      cur_sl.pair_count += tc;
    }
  }
  flush();

  auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
  size_t host_bytes = 0, dev_bytes = 0;
  for (auto& sl : slices) {
    sl.host_off = host_bytes;
    sl.row_off = align256(sl.tiles.size() * sizeof(Hy4Int4Tile));
    sl.wt_off = align256(sl.row_off + static_cast<size_t>(sl.pair_count) * sizeof(int32_t));
    sl.bytes = align256(sl.wt_off + static_cast<size_t>(sl.pair_count) * sizeof(float));
    host_bytes += sl.bytes;
    dev_bytes = std::max(dev_bytes, sl.bytes);
  }
  if (host_bytes > pf.batch_cap) {
    if (pf.batch_h) CUDA_CHECK(cudaFreeHost(pf.batch_h));
    pf.batch_h = nullptr;
    pf.batch_cap = 0;
    CUDA_CHECK(cudaMallocHost(&pf.batch_h, host_bytes));
    pf.batch_cap = host_bytes;
  }
  if (dev_bytes > pf.batch_d.n) pf.batch_d.alloc(dev_bytes);

  for (const auto& sl : slices) {
    uint8_t* hb = static_cast<uint8_t*>(pf.batch_h) + sl.host_off;
    std::memcpy(hb, sl.tiles.data(), sl.tiles.size() * sizeof(Hy4Int4Tile));
    std::memcpy(hb + sl.row_off, flat_rows.data() + sl.pair_start, static_cast<size_t>(sl.pair_count) * sizeof(int32_t));
    std::memcpy(hb + sl.wt_off, flat_wts.data() + sl.pair_start, static_cast<size_t>(sl.pair_count) * sizeof(float));

    uint8_t* db = pf.batch_d.as<uint8_t>();
    CUDA_CHECK(cudaMemcpyAsync(db, hb, sl.bytes, cudaMemcpyHostToDevice, st));
    hy4_moe_int4_tc_prefill(reinterpret_cast<const Hy4Int4Tile*>(db), static_cast<int>(sl.tiles.size()), L_,
                            reinterpret_cast<const int32_t*>(db + sl.row_off),
                            reinterpret_cast<const float*>(db + sl.wt_off),
                            x_dev, limit_, pf_gw_d_.as<bf16>(), out_f32_dev, st);
  }
  CUDA_CHECK(cudaEventRecord(pf.done, st));
  stats_.ms_layer += now_ms() - started;
}

void Hy4Experts::prefill_layer(int moe_li, int T, const int32_t* ids_h, const float* w_h, const bf16* x_dev,
                               float* out_f32_dev, Blas& blas, cudaStream_t st) {
  HIVE_CHECK(moe_li >= 0 && moe_li < n_moe_ && T >= 0, "hy4 prefill_layer: invalid args");
  if (T == 0) return;
  if (int4_) {
    if (T <= 128 && all_resident_ && slots_ && !asleep_) {
      decode_layer(moe_li, T, ids_h, w_h, x_dev, out_f32_dev, st, nullptr);
      return;
    }
    compute_st_ = st;
    static const bool tc_prefill = !(getenv("HIVE_HY4_INT4_TC_PREFILL") && strcmp(getenv("HIVE_HY4_INT4_TC_PREFILL"), "0") == 0);
    if (tc_prefill && all_resident_ && slots_ && !asleep_) {
      prefill_layer_int4_tc(moe_li, T, ids_h, w_h, x_dev, out_f32_dev, st);
      return;
    }
    prefill_layer_batched(moe_li, T, ids_h, w_h, x_dev, out_f32_dev, blas, st);
    return;
  }
  if (mxfp4_) { run_mxfp4_layer(moe_li, T, ids_h, w_h, x_dev, out_f32_dev, st, false); return; }
  compute_st_ = st;
  if (batch_prefill_ && T > prefill_cpu_max_rows_) {
    prefill_layer_batched(moe_li, T, ids_h, w_h, x_dev, out_f32_dev, blas, st);
    return;
  }
  const double t0 = now_ms();
  commit_ready();
  blas.set_stream(st);
  static const bool async_prefill = !(getenv("HIVE_HY4_PREFILL_ASYNC") && strcmp(getenv("HIVE_HY4_PREFILL_ASYNC"), "0") == 0);
  ExpertsAux* aux = get_aux(this);
  auto collect = [&](PrefillSlot& slot) {
    if (slot.copy_sample) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, slot.pf_copy_start, slot.pf_copy_end));
      aux->pf_copy_ms = 0.8 * aux->pf_copy_ms + 0.2 * std::clamp((double)ms, 0.15, 2.5);
      slot.copy_sample = false;
    }
    if (slot.res_count) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, slot.pf_res_start, slot.pf_res_end));
      aux->pf_res_ms = 0.8 * aux->pf_res_ms + 0.2 * std::clamp((double)ms / slot.res_count, 0.01, 0.5);
      slot.res_count = 0;
    }
  };
  // Consume completed timing samples without a layer-end stream barrier.
  auto& previous = aux->pf[(aux->pf_next + 1) % 2];
  const cudaError_t ready = cudaEventQuery(previous.done);
  if (ready == cudaSuccess) collect(previous);
  else if (ready != cudaErrorNotReady) CUDA_CHECK(ready);
  auto& pf = aux->pf[aux->pf_next];
  aux->pf_next = (aux->pf_next + 1) % 2;
  CUDA_CHECK(cudaEventSynchronize(pf.done));
  collect(pf);
  struct Completion {
    cudaEvent_t event;
    cudaStream_t stream, side;
    int exceptions = std::uncaught_exceptions();
    ~Completion() {
      // An early host failure can precede the main stream's copy-event waits.
      if (std::uncaught_exceptions() > exceptions) CUDA_CHECK(cudaStreamSynchronize(side));
      CUDA_CHECK(cudaEventRecord(event, stream));
    }
  } completion{pf.done, st, side_};

  // Group routed tokens by expert
  std::vector<std::vector<std::pair<int32_t, float>>> per(E_);
  size_t total_pairs = 0;
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < K_; ++k) {
      const int e = ids_h[static_cast<size_t>(t) * K_ + k];
      if (e < 0 || e >= E_) continue;
      per[e].push_back({t, w_h[static_cast<size_t>(t) * K_ + k]});
      score_[moe_li * E_ + e] += 1.f;
      ++total_pairs;
    }
  }
  if (total_pairs == 0) return;

  // Balanced CPU+GPU split for non-resident experts: auto-enabled for short prefills (T <= 1024)
  // where per-expert row counts are small, and disabled for long prefills (T > 1024) to avoid
  // host DRAM contention with PCIe DMA. HIVE_HY4_PREFILL_CPU=0/1 overrides globally.
  const bool pf_cpu = (T <= prefill_cpu_max_rows_);
  static const bool pf_balance = !(getenv("HIVE_HY4_PREFILL_BALANCE") && std::strcmp(getenv("HIVE_HY4_PREFILL_BALANCE"), "0") == 0);
  std::vector<char> on_cpu(E_, 0);
  std::vector<CpuJob> cjobs;
  std::vector<int32_t> crow;
  if (pf_cpu && host_ != nullptr) {
    std::vector<int> miss;
    miss.reserve(E_);
    int n_res = 0;
    for (int e = 0; e < E_; ++e) {
      if (!per[e].empty()) {
        if (slot_of_[moe_li * E_ + e] < 0) {
          miss.push_back(e);
        } else {
          ++n_res;
        }
      }
    }
    std::stable_sort(miss.begin(), miss.end(), [&](int a, int b) { return per[a].size() < per[b].size(); });
    const double kPcieMs = aux->pf_copy_ms;
    const double kCpuPassMs = aux->pf_pass_ms;
    // Account for resident GPU compute overlapping with CPU misses so CPU absorbs more PCIe traffic for free!
    double gpu_t = static_cast<double>(n_res) * aux->pf_res_ms + static_cast<double>(miss.size()) * kPcieMs;
    double cpu_t = 0.0;
    for (int e : miss) {
      const size_t R = per[e].size();
      const double cc = static_cast<double>((R + 3) / 4) * kCpuPassMs;
      if (!pf_balance && cc >= kPcieMs) break;
      if (cpu_t + cc > gpu_t - kPcieMs) break;
      on_cpu[e] = 1;
      cpu_t += cc;
      gpu_t -= kPcieMs;
    }
    std::vector<int32_t> cmap(T, -1);
    for (int e = 0; e < E_; ++e) {
      if (!on_cpu[e]) continue;
      std::vector<std::pair<int, float>> rows;
      for (const auto& [r, wt] : per[e]) {
        if (cmap[r] < 0) {
          cmap[r] = static_cast<int32_t>(crow.size());
          crow.push_back(r);
        }
        rows.push_back({cmap[r], wt});
        if (rows.size() == 64) {
          cjobs.push_back({moe_li * E_ + e, std::move(rows)});
          rows.clear();
        }
      }
      if (!rows.empty()) cjobs.push_back({moe_li * E_ + e, std::move(rows)});
    }
  }

  // Split GPU experts into resident (run immediately) and non-resident (pre-kick H2D on side_ BEFORE resident compute!)
  std::vector<int> res_list;
  std::vector<int> miss_list;
  res_list.reserve(E_);
  miss_list.reserve(E_);
  int max_rows = 0;
  size_t gpu_pairs = 0;
  for (int e = 0; e < E_; ++e) {
    if (!per[e].empty() && !on_cpu[e]) {
      max_rows = std::max(max_rows, static_cast<int>(per[e].size()));
      gpu_pairs += per[e].size();
      if (slot_of_[moe_li * E_ + e] >= 0) {
        res_list.push_back(e);
      } else {
        miss_list.push_back(e);
      }
    }
  }

  // Reserve free cache slots before DMA; occupied slots are never overwritten here.
  int free_cursor = 0;
  auto take_free_slot = [&](int key) -> int {
    if (active_slots_ <= 0) return -1;
    for (const Promo& p : promos_) {
      if (p.key == key) return -1;
    }
    while (free_cursor < active_slots_ && (key_of_slot_[free_cursor] >= 0 || pending_[free_cursor])) ++free_cursor;
    return (free_cursor < active_slots_) ? free_cursor++ : -1;
  };

  std::vector<int> miss_slots(miss_list.size(), -1);
  bool copy_sample = false;
  auto issue_miss_h2d = [&](int miss_idx) {
    const int e = miss_list[miss_idx];
    const int key = moe_li * E_ + e;
    const int si = miss_idx % n_staging_;
    const int slot = take_free_slot(key);
    miss_slots[miss_idx] = slot;
    uint8_t* dst = slot >= 0 ? slots_ + (size_t)slot * L_.total : staging_ + (size_t)si * L_.total;
    if (slot < 0) CUDA_CHECK(cudaStreamWaitEvent(side_, stage_ev_[si], 0));
    const bool sample = !copy_sample;
    if (sample) CUDA_CHECK(cudaEventRecord(pf.pf_copy_start, side_));
    CUDA_CHECK(cudaMemcpyAsync(dst, host_ + static_cast<size_t>(key) * L_.total, L_.total,
                               cudaMemcpyHostToDevice, side_));
    if (sample) {
      CUDA_CHECK(cudaEventRecord(pf.pf_copy_end, side_));
      copy_sample = true;
    }
    CUDA_CHECK(cudaEventRecord(copy_ev_[si], side_));
    if (slot >= 0) {
      slot_of_[key] = slot; key_of_slot_[slot] = key; ++stats_.promoted;
    }
  };

  // Pre-kick up to `n_staging_` non-resident H2D copies on `side_` BEFORE queuing resident experts
  // so PCIe fills the full staging ring concurrently with resident GPU compute!
  const int n_miss = static_cast<int>(miss_list.size());
  const int n_prekick = std::min(n_staging_, n_miss);
  auto prekick = [&] {
    if (n_prekick == 0) return;
    HIVE_CHECK(host_ != nullptr && staging_ != nullptr && !asleep_,
               "hy4 prefill_layer: cannot stream non-resident expert while asleep or unloaded");
    for (int i = 0; i < n_prekick; ++i) issue_miss_h2d(i);
  };
  if (async_prefill) prekick();

  // Launch concurrent CPU prefill thread on compacted rows
  const int nc = static_cast<int>(crow.size());
  size_t pf_passes = 0;
  double pf_cpu_ms = 0.0;
  std::future<void> cpu_thread;
  if (nc > 0) {
    if (static_cast<size_t>(nc) > pf.pf_c_cap) {
      if (pf.pf_crow_h) cudaFreeHost(pf.pf_crow_h);
      if (pf.pf_cx_h) cudaFreeHost(pf.pf_cx_h);
      if (pf.pf_cy_h) cudaFreeHost(pf.pf_cy_h);
      const size_t cap = std::max<size_t>(static_cast<size_t>(nc), 1024);
      CUDA_CHECK(cudaMallocHost(&pf.pf_crow_h, cap * sizeof(int32_t)));
      CUDA_CHECK(cudaMallocHost(&pf.pf_cx_h, cap * H_ * sizeof(bf16)));
      CUDA_CHECK(cudaMallocHost(&pf.pf_cy_h, cap * H_ * sizeof(float)));
      pf.pf_crow_d.alloc(cap * sizeof(int32_t));
      pf.pf_cx_d.alloc(cap * H_ * sizeof(bf16));
      pf.pf_c_cap = cap;
    }
    std::memcpy(pf.pf_crow_h, crow.data(), static_cast<size_t>(nc) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(pf.pf_crow_d.p, pf.pf_crow_h, static_cast<size_t>(nc) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
    hy4_moe_gather_rows(x_dev, pf.pf_crow_d.as<int32_t>(), nc, H_, pf.pf_cx_d.as<bf16>(), st);
    CUDA_CHECK(cudaMemcpyAsync(pf.pf_cx_h, pf.pf_cx_d.p, static_cast<size_t>(nc) * H_ * sizeof(bf16),
                               cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaEventRecord(pf.compact_ready, st));
    CUDA_CHECK(cudaEventSynchronize(pf.compact_ready));

    for (const auto& j : cjobs) pf_passes += (j.rows.size() + 3) / 4;
    cpu_thread = std::async(std::launch::async, [this, &pf, nc, &cjobs, &pf_cpu_ms] {
      const double tc0 = now_ms();
      const size_t ne = static_cast<size_t>(nc) * H_;
      pf.pf_cxf.resize(ne);
      bf16_to_f32_avx2(pf.pf_cx_h, pf.pf_cxf.data(), ne);
      std::memset(pf.pf_cy_h, 0, ne * sizeof(float));
      cpu_run_jobs(cjobs, pf.pf_cxf.data(), nc, pf.pf_cy_h);
      pf_cpu_ms = now_ms() - tc0;
    });
    for (const auto& j : cjobs) {
      stats_.routed += j.rows.size();
      stats_.cpu += j.rows.size();
      step_used_.push_back(j.key);
    }
  }

  constexpr int kRowBlock = 4096;
  if (!res_list.empty() || !miss_list.empty()) {
    ensure_prefill_scratch(std::min(max_rows, kRowBlock));
    if (gpu_pairs > pf.pf_pair_cap) {
      if (pf.pairs_h) cudaFreeHost(pf.pairs_h);
      const size_t cap = std::max<size_t>(gpu_pairs, 16384);
      CUDA_CHECK(cudaMallocHost(&pf.pairs_h, cap * (sizeof(int32_t) + sizeof(float))));
      pf.rows_h = static_cast<int32_t*>(pf.pairs_h);
      pf.weights_h = reinterpret_cast<float*>(pf.rows_h + cap);
      pf.rows_d.alloc(cap * sizeof(int32_t));
      pf.weights_d.alloc(cap * sizeof(float));
      pf.pf_pair_cap = cap;
    }

    // Pack all GPU experts' (row, weight) pairs into one contiguous table and upload once
    std::vector<size_t> off(E_, 0);
    {
      size_t o = 0;
      for (int e : res_list) {
        off[e] = o;
        for (const auto& [r, wt] : per[e]) {
          pf.rows_h[o] = r;
          pf.weights_h[o] = wt;
          ++o;
        }
      }
      for (int e : miss_list) {
        off[e] = o;
        for (const auto& [r, wt] : per[e]) {
          pf.rows_h[o] = r;
          pf.weights_h[o] = wt;
          ++o;
        }
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(pf.rows_d.p, pf.rows_h, gpu_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(pf.weights_d.p, pf.weights_h, gpu_pairs * sizeof(float), cudaMemcpyHostToDevice, st));

    static const bool grouped_prefill = (getenv("HIVE_HY4_GROUPED_PREFILL") && strcmp(getenv("HIVE_HY4_GROUPED_PREFILL"), "0") != 0);
    auto run_expert_compute = [&](int e, const uint8_t* rec_d, int release_si) {
      const int R = static_cast<int>(per[e].size());
      const int32_t* ri_base = pf.rows_d.as<int32_t>() + off[e];
      const float* rw_base = pf.weights_d.as<float>() + off[e];
      if (R <= 8) {
        hy4_moe_fp8_single_small(rec_d, L_, ri_base, rw_base, R, x_dev, limit_, dec_mid_d_.as<bf16>(), out_f32_dev, st);
        if (release_si >= 0) CUDA_CHECK(cudaEventRecord(stage_ev_[release_si], st));
      } else if (grouped_prefill && L_.H % 16 == 0 && L_.I % 16 == 0) {
        for (int b0 = 0; b0 < R; b0 += kRowBlock) {
          const int rb = std::min(kRowBlock, R - b0);
          hy4_moe_fp8_prefill_fused(rec_d, L_, ri_base + b0, rw_base + b0, rb,
                                   x_dev, limit_, pf_g_d_.as<bf16>(), out_f32_dev, st);
        }
        // On-chip conversion reads the FP8 record until the down kernel finishes.
        if (release_si >= 0) CUDA_CHECK(cudaEventRecord(stage_ev_[release_si], st));
      } else {
        hy4_moe_fp8_dequant_rec(rec_d, L_, pf_gw_d_.as<bf16>(), pf_uw_d_.as<bf16>(), pf_dw_d_.as<bf16>(), st);
        if (release_si >= 0) {
          CUDA_CHECK(cudaEventRecord(stage_ev_[release_si], st));
        }
        for (int b0 = 0; b0 < R; b0 += kRowBlock) {
          const int rb = std::min(kRowBlock, R - b0);
          const int32_t* ri = ri_base + b0;
          const float* rw = rw_base + b0;
          hy4_moe_gather_rows(x_dev, ri, rb, H_, pf_x_d_.as<bf16>(), st);
          blas.gemm_bf16(pf_x_d_.as<bf16>(), pf_gw_d_.as<bf16>(), pf_g_d_.as<bf16>(), rb, I_, H_);
          blas.gemm_bf16(pf_x_d_.as<bf16>(), pf_uw_d_.as<bf16>(), pf_u_d_.as<bf16>(), rb, I_, H_);
          hy4_moe_swiglu_clamped(pf_g_d_.as<bf16>(), pf_u_d_.as<bf16>(), pf_g_d_.as<bf16>(), rb, I_, limit_, st);
          blas.gemm_bf16(pf_g_d_.as<bf16>(), pf_dw_d_.as<bf16>(), pf_y_d_.as<bf16>(), rb, H_, I_);
          hy4_moe_scatter_add(pf_y_d_.as<bf16>(), ri, rw, rb, H_, out_f32_dev, st);
        }
      }
    };

    if (!async_prefill) prekick();

    // 1. Resident GPU experts run on `st` while `side_` fills the staging ring in parallel
    const bool sample_res = !res_list.empty();
    if (sample_res) CUDA_CHECK(cudaEventRecord(pf.pf_res_start, st));
    for (int e : res_list) {
      const int R = static_cast<int>(per[e].size());
      const int key = moe_li * E_ + e;
      const int slot = slot_of_[key];
      stats_.routed += static_cast<uint64_t>(R);
      stats_.hit += static_cast<uint64_t>(R);
      run_expert_compute(e, slots_ + static_cast<size_t>(slot) * L_.total, -1);
    }
    if (sample_res) CUDA_CHECK(cudaEventRecord(pf.pf_res_end, st));

    // 2. Consume pre-kicked non-resident experts with a sliding window of `n_staging_` H2D copies ahead
    for (int i = 0; i < n_miss; ++i) {
      const int e = miss_list[i];
      const int R = static_cast<int>(per[e].size());
      const int key = moe_li * E_ + e;
      const int si = i % n_staging_;
      uint8_t* dst = staging_ + static_cast<size_t>(si) * L_.total;
      stats_.routed += static_cast<uint64_t>(R);
      ++stats_.streamed;

      CUDA_CHECK(cudaStreamWaitEvent(st, copy_ev_[si], 0));
      const int cache_slot = miss_slots[i];
      const uint8_t* rec_d = cache_slot >= 0 ? slots_ + (size_t)cache_slot * L_.total : dst;
      const int release_si = cache_slot >= 0 ? -1 : si;

      run_expert_compute(e, rec_d, release_si);

      if (i + n_staging_ < n_miss) {
        issue_miss_h2d(i + n_staging_);
      }
    }
  }

  if (cpu_thread.valid()) {
    cpu_thread.get();
    stats_.ms_cpu += pf_cpu_ms;
    hy4_moe_scatter_add_f32(pf.pf_cy_h, pf.pf_crow_d.as<int32_t>(), nc, H_, out_f32_dev, st);
  }

  // The UVA CPU output and pinned metadata belong to this slot until all consumers finish.
  pf.copy_sample = copy_sample;
  pf.res_count = (int)res_list.size();
  if (!async_prefill) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    collect(pf);
  }
  if (pf_passes >= 16) {
    aux->pf_pass_ms = 0.8 * aux->pf_pass_ms + 0.2 * std::clamp(pf_cpu_ms / static_cast<double>(pf_passes), 0.02, 1.5);
  }
  stats_.ms_layer += now_ms() - t0;
}

}  // namespace hive::hy4
