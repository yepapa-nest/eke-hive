// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Gemma 4 NVFP4 System One decision engine (hive/decision/decision_engine.h):
//   - Compressed-tensors nvfp4-pack-quantized Gemma 4 31B text backbone (60 layers), 27-layer BF16 Gemma4Vision tower,
//     and float32 readout head (readout.safetensors).
//   - Optimized prefill-only block/branch forward pass:
//       * Native SM120 cuBLASLt NVFP4 W4A4 GEMM (VEC16_UE4M3)
//       * Zero-copy branched K/V via indirect k_gather inside FlashAttention v2 + flat tile worklists
//       * Fused add_postnorm + next-layer rmsnorm + NVFP4 quantization across all 60 layers
//       * Fused Q/K/V head_norm_rope (single-read k_eq_v)
//       * Zero per-request cudaMalloc/cudaFree in hot path + startup warmup
#include "hive/decision/decision_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "hive/common.h"
#include "hive/cublas_ops.h"
#include "hive/decision/decision_kernels.h"
#include "hive/devbuf.h"
#include "hive/safetensors.h"
#include "nlohmann/json.hpp"

namespace hive::decision {

using json = nlohmann::json;

namespace {

DevBuf upload_tensor(const TensorInfo* t) {
  HIVE_CHECK(t != nullptr, "decision: required tensor missing from checkpoint");
  DevBuf b(t->nbytes);
  CUDA_CHECK(cudaMemcpy(b.p, t->data, t->nbytes, cudaMemcpyHostToDevice));
  return b;
}

float read_scalar_f32(const TensorInfo* t, const char* name) {
  HIVE_CHECK(t != nullptr && t->dtype == "F32" && t->numel() == 1, std::string("decision: missing F32 scalar ") + name);
  float v = 1.f;
  memcpy(&v, t->data, sizeof(float));
  return v;
}

struct Nvfp4Weight {
  DevBuf packed;          // U8 [N, K/2]
  DevBuf scales_swizzled; // E4M3 swizzled for cublasLt VEC16_UE4M3
  int N = 0;
  int K = 0;
  float weight_global_scale = 1.f;
  float input_global_scale = 1.f;
};

struct TextLayerW {
  Nvfp4Weight q, k, v, o, gate, up, down;
  bool has_v = false;
  DevBuf in_ln, post_attn, pre_ff, post_ff, q_norm, k_norm, scalar;
};

struct VisionLayerW {
  DevBuf q, k, v, o, gate, up, down;
  DevBuf in_ln, post_attn, pre_ff, post_ff, q_norm, k_norm;
};

struct BlockPlanHost {
  std::vector<k::VSeq> g_seqs;
  std::vector<k::VSeq> s_seqs;
  std::vector<k::VSeq> m_seqs;
  std::vector<k::FaTile> g_tiles;
  std::vector<k::FaTile> s_tiles;
  std::vector<k::FaTile> m_tiles;
  std::vector<int32_t> g_k_gather;
  std::vector<int32_t> s_k_gather;
  std::vector<int32_t> qlim;
  bool branched = false;
};

static void append_tiles(const std::vector<k::VSeq>& seqs, int ratio, int tile_m, std::vector<k::FaTile>& out) {
  out.clear();
  for (int s = 0; s < (int)seqs.size(); ++s) {
    const int rows = seqs[s].q_len * ratio;
    const int n_mt = (rows + tile_m - 1) / tile_m;
    for (int mt = 0; mt < n_mt; ++mt) out.push_back({s, mt});
  }
}

BlockPlanHost build_block_plan(const int16_t* segments, int n_tokens, const int32_t* markers, int n_markers,
                               const hive_decision_image* images, int n_images,
                               int window, bool bidirectional, int heads, int kv_heads, int g_kv_heads,
                               int head_dim, int g_head_dim) {
  HIVE_CHECK(n_tokens > 0 && n_markers > 0, "decision: empty tokens or markers");
  BlockPlanHost plan;

  std::vector<int> starts = {0}, ends;
  for (int i = 1; i < n_tokens; ++i) {
    if (segments[i] != segments[i - 1]) {
      ends.push_back(i);
      starts.push_back(i);
    }
  }
  ends.push_back(n_tokens);
  const int n_segs = (int)starts.size();
  HIVE_CHECK(segments[starts[0]] == 0, "decision: first segment must be 0 (shared block)");
  for (int s = 1; s < n_segs; ++s) {
    HIVE_CHECK(segments[starts[s]] == s, "decision: segments must be 0 followed by 1, 2, ...");
  }

  const int shared_len = ends[0];
  plan.branched = (n_segs > 1);

  plan.g_seqs.push_back({0, shared_len, 0, shared_len, bidirectional ? 0 : 1, 0});
  plan.s_seqs.push_back({0, shared_len, 0, shared_len, 1, window});

  if (plan.branched) {
    for (int i = 0; i < shared_len; ++i) {
      plan.g_k_gather.push_back(i);
      plan.s_k_gather.push_back(i);
    }
    const int tail_start = std::max(0, shared_len - (window - 1));
    const int tail_len = shared_len - tail_start;
    for (int s = 1; s < n_segs; ++s) {
      const int b_start = starts[s];
      const int b_len = ends[s] - starts[s];

      const int gk_start = (int)plan.g_k_gather.size();
      for (int i = 0; i < shared_len; ++i) plan.g_k_gather.push_back(i);
      for (int i = b_start; i < ends[s]; ++i) plan.g_k_gather.push_back(i);
      plan.g_seqs.push_back({b_start, b_len, gk_start, shared_len + b_len, bidirectional ? 0 : 1, 0});

      const int sk_start = (int)plan.s_k_gather.size();
      for (int i = tail_start; i < shared_len; ++i) plan.s_k_gather.push_back(i);
      for (int i = b_start; i < ends[s]; ++i) plan.s_k_gather.push_back(i);
      plan.s_seqs.push_back({b_start, b_len, sk_start, tail_len + b_len, 1, window});
    }
  }

  if (bidirectional) {
    int m_idx = 0;
    for (int s = 0; s < n_segs; ++s) {
      const int m_start = m_idx;
      while (m_idx < n_markers && markers[m_idx] < ends[s]) {
        HIVE_CHECK(markers[m_idx] == ends[s] - 1, "decision: readout marker must be the last token of its block");
        ++m_idx;
      }
      const int m_cnt = m_idx - m_start;
      HIVE_CHECK(m_cnt <= 1, "decision: at most one readout marker per block");
      if (m_cnt == 1) {
        const auto& gs = plan.g_seqs[s];
        plan.m_seqs.push_back({m_start, 1, gs.k_start, gs.k_len, 0, 0});
      }
    }
    HIVE_CHECK(m_idx == n_markers, "decision: marker index out of range");
  }

  append_tiles(plan.s_seqs, heads / kv_heads, k::flash_attn_tile_m(head_dim), plan.s_tiles);
  append_tiles(plan.g_seqs, heads / g_kv_heads, k::flash_attn_tile_m(g_head_dim), plan.g_tiles);
  if (bidirectional) {
    append_tiles(plan.m_seqs, heads / g_kv_heads, k::flash_attn_tile_m(g_head_dim), plan.m_tiles);
  }

  if (n_images > 0 && images != nullptr) {
    plan.qlim.resize(n_tokens);
    for (const auto& ss : plan.s_seqs) {
      const int offset = ss.k_len - ss.q_len;
      for (int qi = 0; qi < ss.q_len; ++qi) plan.qlim[ss.q_start + qi] = offset + qi;
    }
    for (int i = 0; i < n_images; ++i) {
      const int r0 = images[i].token_row;
      const int len = images[i].soft_tokens;
      HIVE_CHECK(r0 >= 0 && len > 0 && r0 + len <= n_tokens, "decision: image token span out of range");
      HIVE_CHECK(len <= window, "decision: image soft tokens exceed sliding window");
      const int seg = segments[r0];
      HIVE_CHECK(segments[r0 + len - 1] == seg, "decision: image span crosses segment boundary");
      const int lim_end = plan.qlim[r0 + len - 1];
      for (int r = r0; r < r0 + len; ++r) plan.qlim[r] = lim_end;
    }
  }

  return plan;
}

}  // namespace

// ---- DecisionConfig --------------------------------------------------------------------------------------------------------------

DecisionConfig DecisionConfig::load(const std::string& dir) {
  DecisionConfig c;
  {
    std::ifstream f(dir + "/config.json");
    HIVE_CHECK(f.good(), "decision: config.json not found in " + dir);
    json j = json::parse(f);
    const json& t = j.contains("text_config") ? j["text_config"] : j;
    c.n_layers = t.at("num_hidden_layers");
    c.hidden = t.at("hidden_size");
    c.inter = t.at("intermediate_size");
    c.heads = t.at("num_attention_heads");
    c.vocab = t.at("vocab_size");
    c.kv_heads = t.at("num_key_value_heads");
    c.head_dim = t.at("head_dim");
    c.k_eq_v = t.value("attention_k_eq_v", false);
    c.g_head_dim = t.value("global_head_dim", c.head_dim);
    c.g_kv_heads = c.k_eq_v ? t.value("num_global_key_value_heads", c.kv_heads) : c.kv_heads;

    if (t.contains("per_layer_config") && t["per_layer_config"].is_object()) {
      for (auto& [k, v] : t["per_layer_config"].items()) {
        if (v.is_object()) {
          if (v.contains("head_dim")) c.g_head_dim = v["head_dim"].get<int>();
          if (v.contains("num_key_value_heads")) c.g_kv_heads = v["num_key_value_heads"].get<int>();
          break;
        }
      }
    }

    c.window = t.value("sliding_window", 1024);
    c.eps = t.value("rms_norm_eps", 1e-6);
    c.softcap = (t.contains("final_logit_softcapping") && !t["final_logit_softcapping"].is_null())
                    ? t["final_logit_softcapping"].get<float>()
                    : 0.f;
    c.embed_scale = __bfloat162float(__float2bfloat16(std::sqrt((float)c.hidden)));
    const json& rp = t.at("rope_parameters");
    c.theta_s = rp.at("sliding_attention").value("rope_theta", 1e4);
    c.theta_f = rp.at("full_attention").value("rope_theta", 1e6);
    c.partial_f = rp.at("full_attention").value("partial_rotary_factor", 1.0);
    for (const auto& lt : t.at("layer_types")) {
      c.sliding.push_back(lt.get<std::string>() == "sliding_attention");
    }
    HIVE_CHECK((int)c.sliding.size() == c.n_layers, "decision: layer_types length mismatch");
    HIVE_CHECK(t.value("num_kv_shared_layers", 0) == 0 && t.value("hidden_size_per_layer_input", 0) == 0,
               "decision: KV-shared / PLE Gemma 4 checkpoints are not supported");

    c.image_token_id = j.value("image_token_id", 258880);
    if (j.contains("vision_config") && j["vision_config"].is_object()) {
      const json& v = j["vision_config"];
      if (v.value("model_type", std::string("")) == "gemma4_vision") {
        c.has_vision = true;
        c.v_layers = v.at("num_hidden_layers");
        c.v_hidden = v.at("hidden_size");
        c.v_inter = v.at("intermediate_size");
        c.v_heads = v.at("num_attention_heads");
        c.v_head_dim = v.value("head_dim", c.v_hidden / c.v_heads);
        c.v_patch_size = v.value("patch_size", 16);
        c.v_pool_k = v.value("pooling_kernel_size", 3);
        c.v_pos_size = v.value("position_embedding_size", 10240);
        c.v_eps = v.value("rms_norm_eps", 1e-6);
        if (v.contains("rope_parameters") && v["rope_parameters"].is_object()) {
          c.v_theta = v["rope_parameters"].value("rope_theta", 100.0);
        }
        c.v_standardize = v.value("standardize", true);
      }
    }
  }
  {
    std::ifstream f(dir + "/decision_config.json");
    HIVE_CHECK(f.good(), "decision: decision_config.json not found in " + dir);
    json j = json::parse(f);
    c.template_id = j.value("template", std::string("karpo-blocks-v1"));
    c.attention = j.value("attention", std::string("bidirectional"));
    c.bidirectional = (c.attention == "bidirectional");
    if (j.contains("codes") && j["codes"].is_array()) {
      c.num_codes = (int)j["codes"].size();
    }
  }
  return c;
}

// ---- Engine::Impl ----------------------------------------------------------------------------------------------------------------

struct Engine::Impl {
  DecisionConfig c;
  EngineInfo inf;
  cudaStream_t st = nullptr;
  std::unique_ptr<Blas> blas;
  cublasLtHandle_t lt = nullptr;
  DevBuf lt_ws;
  size_t lt_ws_bytes = 64ull << 20;
  bool native_fp4 = false;

  // Text weights
  DevBuf embed;
  bf16* embed_host = nullptr;
  DevBuf final_norm;
  DevBuf readout_w;
  std::vector<TextLayerW> L;
  DevBuf inv_s, inv_f;

  // Vision weights
  DevBuf v_input_proj, v_pos_table, v_std_bias, v_std_scale, v_mm_proj;
  std::vector<VisionLayerW> VL;

  // Persistent work buffers (zero cudaMalloc in forward hot path)
  DevBuf arena;
  size_t arena_bytes = 0;
  DevBuf h_buf, y_buf, act_packed, act_scales;
  DevBuf ids_d, pos_d, markers_d, m_pos_d, qlim_d, gather_d;
  DevBuf seqs_d, tiles_d;
  DevBuf marker_h_d, marker_h_f32_d, logits_d;

  // Vision scratch (pre-allocated up to 5040 patches)
  int v_max_patches = 0;
  DevBuf v_pv_f32, v_pv_bf16, v_pos_xy, v_h, v_hn, v_q, v_k, v_v, v_qn, v_kn, v_vn, v_o, v_y, v_g, v_u, v_act, v_pool;
  DevBuf v_seq_d, v_tiles_d;

  struct LtPlanKey {
    int M, N, K;
    bool operator<(const LtPlanKey& o) const {
      if (M != o.M) return M < o.M;
      if (N != o.N) return N < o.N;
      return K < o.K;
    }
  };
  struct LtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t A = nullptr, B = nullptr, C = nullptr;
    cublasLtMatmulAlgo_t algo{};
  };
  std::map<LtPlanKey, LtPlan> lt_cache;

  const bf16* E() const { return embed_host ? embed_host : embed.as<bf16>(); }

  ~Impl() {
    for (auto& [k, p] : lt_cache) {
      if (p.op) cublasLtMatmulDescDestroy(p.op);
      if (p.A) cublasLtMatrixLayoutDestroy(p.A);
      if (p.B) cublasLtMatrixLayoutDestroy(p.B);
      if (p.C) cublasLtMatrixLayoutDestroy(p.C);
    }
    if (embed_host) cudaFreeHost(embed_host);
    if (lt) cublasLtDestroy(lt);
    blas.reset();
    if (st) cudaStreamDestroy(st);
  }

  void nvfp4_gemm(const Nvfp4Weight& W, const uint8_t* act_p, const uint8_t* act_s, float act_global_scale,
                  int M_real, bf16* out) {
    const int M_pad = k::nvfp4_padded_rows(M_real);
    const int N = W.N, K = W.K;
    LtPlanKey key{M_pad, N, K};
    auto it = lt_cache.find(key);
    if (it == lt_cache.end()) {
      LtPlan p;
      CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
      const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_4F_E2M1, K, N, K));
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_4F_E2M1, K, M_pad, K));
      CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF, N, M_pad, N));

      cublasLtMatmulPreference_t pref = nullptr;
      CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
      CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &lt_ws_bytes, sizeof(lt_ws_bytes)));
      cublasLtMatmulHeuristicResult_t heur{};
      int returned = 0;
      const void* dummy_a = W.scales_swizzled.p;
      const void* dummy_b = act_s;
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_a, sizeof(dummy_a)));
      CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_b, sizeof(dummy_b)));
      CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.A, p.B, p.C, p.C, pref, 1, &heur, &returned));
      cublasLtMatmulPreferenceDestroy(pref);
      HIVE_CHECK(returned > 0, "decision: cublasLt found no NVFP4 algorithm for shape");
      p.algo = heur.algo;
      it = lt_cache.emplace(key, p).first;
    }
    LtPlan& p = it->second;
    const void* sa_ptr = W.scales_swizzled.p;
    const void* sb_ptr = act_s;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr)));
    const float alpha = 1.0f / (act_global_scale * W.weight_global_scale);
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(lt, p.op, &alpha, W.packed.p, p.A, act_p, p.B, &beta, out, p.C, out, p.C,
                                &p.algo, lt_ws.p, lt_ws_bytes, st));
  }

  void ensure_vision_scratch(int num_patches, int soft_tokens) {
    if (num_patches <= v_max_patches) return;
    const int P = std::max(num_patches, 5040);
    const int S = std::max(soft_tokens, 560);
    const int Hv = c.v_hidden, Iv = c.v_inter, PD = 3 * c.v_patch_size * c.v_patch_size;
    v_pv_f32.alloc((size_t)P * PD * sizeof(float));
    v_pv_bf16.alloc((size_t)P * PD * 2);
    v_pos_xy.alloc((size_t)P * 2 * sizeof(int32_t));
    v_h.alloc((size_t)P * Hv * 2);
    v_hn.alloc((size_t)P * Hv * 2);
    v_q.alloc((size_t)P * Hv * 2);
    v_k.alloc((size_t)P * Hv * 2);
    v_v.alloc((size_t)P * Hv * 2);
    v_qn.alloc((size_t)P * Hv * 2);
    v_kn.alloc((size_t)P * Hv * 2);
    v_vn.alloc((size_t)P * Hv * 2);
    v_o.alloc((size_t)P * Hv * 2);
    v_y.alloc((size_t)P * Hv * 2);
    v_g.alloc((size_t)P * Iv * 2);
    v_u.alloc((size_t)P * Iv * 2);
    v_act.alloc((size_t)P * Iv * 2);
    v_pool.alloc((size_t)S * Hv * 2);
    v_seq_d.alloc(sizeof(k::VSeq));
    const int max_vtiles = (P + 63) / 64 + 1;
    v_tiles_d.alloc((size_t)max_vtiles * sizeof(k::FaTile));
    v_max_patches = P;
  }

  void run_vision_image(const hive_decision_image& im, bf16* dst) {
    HIVE_CHECK(c.has_vision && !VL.empty(), "decision: image provided but checkpoint has no vision tower");
    const int P = im.num_patches;
    const int S = im.soft_tokens;
    const int Hv = c.v_hidden, Iv = c.v_inter, PD = 3 * c.v_patch_size * c.v_patch_size;
    HIVE_CHECK(P > 0 && S > 0 && P == S * c.v_pool_k * c.v_pool_k, "decision: invalid image patch/soft_token count");
    ensure_vision_scratch(P, S);

    CUDA_CHECK(cudaMemcpyAsync(v_pv_f32.p, im.pixel_values, (size_t)P * PD * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(v_pos_xy.p, im.pos_xy, (size_t)P * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    const k::VSeq vseq{0, P, 0, P, 0, 0};
    const int n_vt = (P + k::flash_attn_tile_m(c.v_head_dim) - 1) / k::flash_attn_tile_m(c.v_head_dim);
    std::vector<k::FaTile> vtiles(n_vt);
    for (int i = 0; i < n_vt; ++i) vtiles[i] = {0, i};
    CUDA_CHECK(cudaMemcpyAsync(v_seq_d.p, &vseq, sizeof(vseq), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(v_tiles_d.p, vtiles.data(), (size_t)n_vt * sizeof(k::FaTile), cudaMemcpyHostToDevice, st));

    k::vision_scale_pixels(v_pv_f32.as<float>(), P, PD, v_pv_bf16.as<bf16>(), st);
    blas->gemm_bf16(v_pv_bf16.as<bf16>(), v_input_proj.as<bf16>(), v_h.as<bf16>(), P, Hv, PD);
    k::vision_add_pos_emb(v_h.as<bf16>(), v_pos_table.as<bf16>(), c.v_pos_size, v_pos_xy.as<int32_t>(), P, Hv, st);

    for (int l = 0; l < c.v_layers; ++l) {
      const VisionLayerW& w = VL[l];
      k::rmsnorm(v_h.as<bf16>(), w.in_ln.as<bf16>(), P, Hv, c.v_eps, v_hn.as<bf16>(), st);
      blas->gemm_bf16(v_hn.as<bf16>(), w.q.as<bf16>(), v_q.as<bf16>(), P, Hv, Hv);
      blas->gemm_bf16(v_hn.as<bf16>(), w.k.as<bf16>(), v_k.as<bf16>(), P, Hv, Hv);
      blas->gemm_bf16(v_hn.as<bf16>(), w.v.as<bf16>(), v_v.as<bf16>(), P, Hv, Hv);
      k::vision_head_norm_rope_2d(v_q.as<bf16>(), v_k.as<bf16>(), v_v.as<bf16>(),
                                  w.q_norm.as<bf16>(), w.k_norm.as<bf16>(), v_pos_xy.as<int32_t>(),
                                  P, c.v_heads, c.v_head_dim, c.v_eps, c.v_theta,
                                  v_qn.as<bf16>(), v_kn.as<bf16>(), v_vn.as<bf16>(), st);
      k::vision_flash_attn_bf16(v_qn.as<bf16>(), v_kn.as<bf16>(), v_vn.as<bf16>(), v_o.as<bf16>(),
                                v_seq_d.as<k::VSeq>(), v_tiles_d.as<k::FaTile>(), n_vt,
                                c.v_heads, c.v_head_dim, st);
      blas->gemm_bf16(v_o.as<bf16>(), w.o.as<bf16>(), v_y.as<bf16>(), P, Hv, Hv);
      k::add_postnorm(v_h.as<bf16>(), v_y.as<bf16>(), w.post_attn.as<bf16>(), P, Hv, c.v_eps, nullptr, st);

      k::rmsnorm(v_h.as<bf16>(), w.pre_ff.as<bf16>(), P, Hv, c.v_eps, v_hn.as<bf16>(), st);
      blas->gemm_bf16(v_hn.as<bf16>(), w.gate.as<bf16>(), v_g.as<bf16>(), P, Iv, Hv);
      blas->gemm_bf16(v_hn.as<bf16>(), w.up.as<bf16>(), v_u.as<bf16>(), P, Iv, Hv);
      k::gelu_mul(v_g.as<bf16>(), v_u.as<bf16>(), P, Iv, v_act.as<bf16>(), st);
      blas->gemm_bf16(v_act.as<bf16>(), w.down.as<bf16>(), v_y.as<bf16>(), P, Hv, Iv);
      k::add_postnorm(v_h.as<bf16>(), v_y.as<bf16>(), w.post_ff.as<bf16>(), P, Hv, c.v_eps, nullptr, st);
    }

    k::vision_pool_standardize_norm(v_h.as<bf16>(), v_pos_xy.as<int32_t>(), P, im.grid_w, c.v_pool_k, S, Hv,
                                    c.v_standardize ? v_std_bias.as<bf16>() : nullptr,
                                    c.v_standardize ? v_std_scale.as<bf16>() : nullptr,
                                    c.v_eps, v_pool.as<bf16>(), st);
    blas->gemm_bf16(v_pool.as<bf16>(), v_mm_proj.as<bf16>(), dst, S, c.hidden, Hv);
  }
};

// ---- Engine constructor / forward ------------------------------------------------------------------------------------------------

Engine::Engine(const std::string& model_dir, const EngineOptions& opt) : p_(std::make_unique<Impl>()) {
  Impl& I = *p_;
  CUDA_CHECK(cudaSetDevice(opt.device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opt.device));
  I.native_fp4 = (prop.major == 10 || prop.major == 12);
  HIVE_CHECK(I.native_fp4, "decision: Blackwell SM100/SM120 GPU required for native NVFP4 execution");

  I.c = DecisionConfig::load(model_dir);
  const int max_tokens = opt.max_tokens > 0 ? opt.max_tokens : 16384;
  I.inf.max_tokens = max_tokens;
  I.inf.num_codes = I.c.num_codes;
  I.inf.native_fp4 = I.native_fp4;
  I.inf.has_vision = I.c.has_vision;
  I.inf.attention = I.c.attention;
  I.inf.limit_bytes = opt.vram_limit_mb * (1024ull * 1024ull);

  CUDA_CHECK(cudaStreamCreateWithFlags(&I.st, cudaStreamNonBlocking));
  I.blas = std::make_unique<Blas>(I.st);
  CUBLAS_CHECK(cublasLtCreate(&I.lt));
  I.lt_ws.alloc(I.lt_ws_bytes);
  I.inf.cublas_ws_bytes = I.lt_ws_bytes + (64ull << 20);

  std::vector<std::unique_ptr<SafetensorsFile>> files;
  {
    std::ifstream idx(model_dir + "/model.safetensors.index.json");
    if (idx.good()) {
      json j = json::parse(idx);
      std::set<std::string> names;
      for (auto& [k, v] : j["weight_map"].items()) names.insert(v.get<std::string>());
      for (const auto& n : names) files.push_back(std::make_unique<SafetensorsFile>(model_dir + "/" + n));
    } else {
      files.push_back(std::make_unique<SafetensorsFile>(model_dir + "/model.safetensors"));
    }
  }
  auto find = [&](const std::string& name) -> const TensorInfo* {
    for (const auto& f : files) if (const auto* t = f->find(name)) return t;
    return nullptr;
  };
  auto vec = [&](const std::string& name, size_t& counter) -> DevBuf {
    DevBuf b = upload_tensor(find(name));
    counter += b.n;
    return b;
  };
  auto load_nvfp4 = [&](const std::string& prefix) -> Nvfp4Weight {
    const TensorInfo* pk = find(prefix + ".weight_packed");
    const TensorInfo* sc = find(prefix + ".weight_scale");
    const TensorInfo* wg = find(prefix + ".weight_global_scale");
    const TensorInfo* ig = find(prefix + ".input_global_scale");
    HIVE_CHECK(pk && sc && pk->dtype == "U8" && sc->dtype == "F8_E4M3" && pk->shape.size() == 2 && sc->shape.size() == 2,
               "decision: missing or invalid NVFP4 weight " + prefix);
    Nvfp4Weight w;
    w.N = (int)pk->shape[0];
    w.K = (int)pk->shape[1] * 2;
    HIVE_CHECK(sc->shape[0] == w.N && sc->shape[1] * 16 == w.K, "decision: NVFP4 scale shape mismatch at " + prefix);
    w.weight_global_scale = read_scalar_f32(wg, (prefix + ".weight_global_scale").c_str());
    w.input_global_scale = read_scalar_f32(ig, (prefix + ".input_global_scale").c_str());
    w.packed = upload_tensor(pk);
    DevBuf raw_sc = upload_tensor(sc);
    w.scales_swizzled.alloc(k::nvfp4_swizzled_scale_bytes(w.N, w.K));
    k::nvfp4_swizzle_scales(raw_sc.as<uint8_t>(), w.N, w.K, w.scales_swizzled.as<uint8_t>(), I.st);
    CUDA_CHECK(cudaStreamSynchronize(I.st));
    I.inf.weight_bytes += w.packed.n + w.scales_swizzled.n;
    return w;
  };

  const std::string P = find("language_model.norm.weight") ? "language_model." : "model.language_model.";
  const char* eh = getenv("HIVE_DECISION_EMBED_HOST");
  if (eh && strcmp(eh, "0") != 0 && eh[0] != '\0') {
    const TensorInfo* et = find(P + "embed_tokens.weight");
    HIVE_CHECK(et != nullptr, "decision: embed_tokens.weight missing");
    void* hp = nullptr;
    CUDA_CHECK(cudaHostAlloc(&hp, et->nbytes, cudaHostAllocMapped));
    memcpy(hp, et->data, et->nbytes);
    I.embed_host = reinterpret_cast<bf16*>(hp);
  } else {
    I.embed = vec(P + "embed_tokens.weight", I.inf.weight_bytes);
  }
  I.final_norm = vec(P + "norm.weight", I.inf.weight_bytes);

  I.L.resize(I.c.n_layers);
  for (int l = 0; l < I.c.n_layers; ++l) {
    const std::string lp = P + "layers." + std::to_string(l) + ".";
    TextLayerW& w = I.L[l];
    w.q = load_nvfp4(lp + "self_attn.q_proj");
    w.k = load_nvfp4(lp + "self_attn.k_proj");
    w.has_v = find(lp + "self_attn.v_proj.weight_packed") != nullptr;
    if (w.has_v) w.v = load_nvfp4(lp + "self_attn.v_proj");
    w.o = load_nvfp4(lp + "self_attn.o_proj");
    w.gate = load_nvfp4(lp + "mlp.gate_proj");
    w.up = load_nvfp4(lp + "mlp.up_proj");
    w.down = load_nvfp4(lp + "mlp.down_proj");
    w.in_ln = vec(lp + "input_layernorm.weight", I.inf.weight_bytes);
    w.post_attn = vec(lp + "post_attention_layernorm.weight", I.inf.weight_bytes);
    w.pre_ff = vec(lp + "pre_feedforward_layernorm.weight", I.inf.weight_bytes);
    w.post_ff = vec(lp + "post_feedforward_layernorm.weight", I.inf.weight_bytes);
    w.q_norm = vec(lp + "self_attn.q_norm.weight", I.inf.weight_bytes);
    w.k_norm = vec(lp + "self_attn.k_norm.weight", I.inf.weight_bytes);
    w.scalar = vec(lp + "layer_scalar", I.inf.weight_bytes);
  }

  const char* ve = getenv("HIVE_DECISION_VISION");
  const bool load_vis = I.c.has_vision && !(ve && strcmp(ve, "0") == 0);
  if (load_vis && find("vision_tower.patch_embedder.input_proj.weight")) {
    const std::string VP = "vision_tower.";
    I.v_input_proj = vec(VP + "patch_embedder.input_proj.weight", I.inf.vision_weight_bytes);
    I.v_pos_table = vec(VP + "patch_embedder.position_embedding_table", I.inf.vision_weight_bytes);
    if (I.c.v_standardize) {
      I.v_std_bias = vec(VP + "std_bias", I.inf.vision_weight_bytes);
      I.v_std_scale = vec(VP + "std_scale", I.inf.vision_weight_bytes);
    }
    I.v_mm_proj = vec("embed_vision.embedding_projection.weight", I.inf.vision_weight_bytes);
    I.VL.resize(I.c.v_layers);
    for (int l = 0; l < I.c.v_layers; ++l) {
      const std::string lp = VP + "encoder.layers." + std::to_string(l) + ".";
      VisionLayerW& w = I.VL[l];
      auto vlin = [&](const std::string& sub) {
        const std::string a = lp + sub + ".linear.weight";
        const std::string b = lp + sub + ".weight";
        return vec(find(a) ? a : b, I.inf.vision_weight_bytes);
      };
      w.q = vlin("self_attn.q_proj");
      w.k = vlin("self_attn.k_proj");
      w.v = vlin("self_attn.v_proj");
      w.o = vlin("self_attn.o_proj");
      w.gate = vlin("mlp.gate_proj");
      w.up = vlin("mlp.up_proj");
      w.down = vlin("mlp.down_proj");
      w.in_ln = vec(lp + "input_layernorm.weight", I.inf.vision_weight_bytes);
      w.post_attn = vec(lp + "post_attention_layernorm.weight", I.inf.vision_weight_bytes);
      w.pre_ff = vec(lp + "pre_feedforward_layernorm.weight", I.inf.vision_weight_bytes);
      w.post_ff = vec(lp + "post_feedforward_layernorm.weight", I.inf.vision_weight_bytes);
      w.q_norm = vec(lp + "self_attn.q_norm.weight", I.inf.vision_weight_bytes);
      w.k_norm = vec(lp + "self_attn.k_norm.weight", I.inf.vision_weight_bytes);
    }
    I.inf.weight_bytes += I.inf.vision_weight_bytes;
  } else {
    I.c.has_vision = false;
    I.inf.has_vision = false;
  }
  files.clear();

  {
    SafetensorsFile rf(model_dir + "/readout.safetensors");
    const TensorInfo* rw = rf.find("weight");
    HIVE_CHECK(rw && rw->dtype == "F32" && rw->shape.size() == 2 && (int)rw->shape[1] == I.c.hidden,
               "decision: invalid readout.safetensors weight");
    I.c.num_codes = (int)rw->shape[0];
    I.inf.num_codes = I.c.num_codes;
    I.readout_w = upload_tensor(rw);
    I.inf.weight_bytes += I.readout_w.n;
  }

  {
    std::vector<float> a(I.c.head_dim / 2);
    for (int i = 0; i < I.c.head_dim / 2; ++i) a[i] = 1.0f / std::pow(I.c.theta_s, (2.0f * i) / (float)I.c.head_dim);
    std::vector<float> b(I.c.g_head_dim / 2, 0.f);
    const int rope_angles = (int)(I.c.partial_f * (float)I.c.g_head_dim / 2.0f);
    for (int i = 0; i < rope_angles; ++i) b[i] = 1.0f / std::pow(I.c.theta_f, (2.0f * i) / (float)I.c.g_head_dim);
    I.inv_s.alloc(a.size() * sizeof(float));
    I.inv_f.alloc(b.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(I.inv_s.p, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(I.inv_f.p, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));
  }

  const int R = k::nvfp4_padded_rows(max_tokens);
  const int H = I.c.hidden;
  const int Inter = I.c.inter;
  const int max_q_dim = std::max(I.c.heads * I.c.head_dim, I.c.heads * I.c.g_head_dim);
  const int max_kv_dim = std::max(I.c.kv_heads * I.c.head_dim, I.c.g_kv_heads * I.c.g_head_dim);
  const int max_K = std::max({H, Inter, max_q_dim});

  auto alloc_work = [&](DevBuf& b, size_t n) {
    b.alloc(n);
    I.inf.work_bytes += n;
  };
  alloc_work(I.h_buf, (size_t)R * H * 2);
  alloc_work(I.y_buf, (size_t)R * H * 2);
  alloc_work(I.act_packed, (size_t)R * (max_K / 2));
  alloc_work(I.act_scales, k::nvfp4_swizzled_scale_bytes(R, max_K));
  alloc_work(I.ids_d, (size_t)max_tokens * sizeof(int32_t));
  alloc_work(I.pos_d, (size_t)max_tokens * sizeof(int32_t));
  alloc_work(I.markers_d, (size_t)max_tokens * sizeof(int32_t));
  alloc_work(I.m_pos_d, (size_t)1024 * sizeof(int32_t));
  alloc_work(I.qlim_d, (size_t)max_tokens * sizeof(int32_t));
  alloc_work(I.seqs_d, (size_t)4096 * sizeof(k::VSeq));
  alloc_work(I.tiles_d, (size_t)32768 * sizeof(k::FaTile));
  alloc_work(I.gather_d, (size_t)max_tokens * 8 * sizeof(int32_t));
  alloc_work(I.marker_h_d, (size_t)1024 * H * 2);
  alloc_work(I.marker_h_f32_d, (size_t)1024 * H * sizeof(float));
  alloc_work(I.logits_d, (size_t)1024 * I.c.num_codes * sizeof(float));

  const size_t attn_arena = ((size_t)R * max_q_dim * 2) * 2 + ((size_t)R * max_kv_dim * 2) * 2;
  const size_t mlp_arena = ((size_t)R * Inter * 2) * 2;
  I.arena_bytes = std::max(attn_arena, mlp_arena);
  alloc_work(I.arena, I.arena_bytes);

  if (I.c.has_vision) {
    I.ensure_vision_scratch(5040, 560);
  }

  I.inf.process_bytes = I.inf.weight_bytes + I.inf.work_bytes + I.inf.cublas_ws_bytes;
  if (I.inf.limit_bytes > 0 && I.inf.process_bytes > I.inf.limit_bytes) {
    throw std::runtime_error("decision: startup VRAM " + std::to_string(I.inf.process_bytes / 1048576) +
                             " MiB exceeds limit " + std::to_string(I.inf.limit_bytes / 1048576) + " MiB");
  }

  // Startup warmup: prime cuBLASLt NVFP4 & cuBLAS BF16 (vision) so the very first live request has zero cold-start stall.
  const char* nowarm = getenv("HIVE_DECISION_NO_WARMUP");
  if (!(nowarm && strcmp(nowarm, "1") == 0)) {
    std::vector<int32_t> w_ids(16, 2), w_pos(16);
    for (int i = 0; i < 16; ++i) w_pos[i] = i;
    std::vector<int16_t> w_seg(16, 0);
    int32_t w_mrk = 15;
    std::vector<float> w_out(I.c.num_codes);
    if (I.c.has_vision) {
      std::vector<float> w_pv(9 * 768, 0.5f);
      std::vector<int32_t> w_xy(18);
      for (int y = 0; y < 3; ++y) for (int x = 0; x < 3; ++x) { w_xy[2 * (y * 3 + x)] = x; w_xy[2 * (y * 3 + x) + 1] = y; }
      hive_decision_image w_im{1, 1, 9, 3, w_pv.data(), w_xy.data()};
      forward(w_ids.data(), w_pos.data(), w_seg.data(), 16, &w_mrk, 1, &w_im, 1, w_out.data());
    } else {
      forward(w_ids.data(), w_pos.data(), w_seg.data(), 16, &w_mrk, 1, nullptr, 0, w_out.data());
    }
  }
}

Engine::~Engine() = default;
const DecisionConfig& Engine::config() const { return p_->c; }
const EngineInfo& Engine::info() const { return p_->inf; }

void Engine::forward(const int32_t* ids, const int32_t* positions, const int16_t* segments, int32_t n_tokens,
                     const int32_t* markers, int32_t n_markers,
                     const hive_decision_image* images, int32_t n_images,
                     float* logits_out) {
  Impl& I = *p_;
  HIVE_CHECK(n_tokens > 0 && n_tokens <= I.inf.max_tokens, "decision: n_tokens out of range");
  HIVE_CHECK(n_markers > 0 && n_markers <= 1024, "decision: n_markers out of range (1..1024)");
  HIVE_CHECK(ids && positions && segments && markers && logits_out, "decision: null pointer argument");

  const BlockPlanHost plan = build_block_plan(segments, n_tokens, markers, n_markers, images, n_images,
                                              I.c.window, I.c.bidirectional,
                                              I.c.heads, I.c.kv_heads, I.c.g_kv_heads, I.c.head_dim, I.c.g_head_dim);

  const bool prof = getenv("HIVE_DECISION_PROFILE") && strcmp(getenv("HIVE_DECISION_PROFILE"), "0") != 0;
  double t_vis = 0, t_qkv = 0, t_hnr = 0, t_fa_s = 0, t_fa_g = 0, t_o = 0, t_mlp = 0;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  auto mark0 = [&]() { if (prof) CUDA_CHECK(cudaEventRecord(ev0, I.st)); };
  auto mark1 = [&](double& acc) {
    if (prof) {
      CUDA_CHECK(cudaEventRecord(ev1, I.st));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      acc += ms;
    }
  };
  if (prof) { CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1)); }

  CUDA_CHECK(cudaMemcpyAsync(I.ids_d.p, ids, (size_t)n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
  CUDA_CHECK(cudaMemcpyAsync(I.pos_d.p, positions, (size_t)n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
  CUDA_CHECK(cudaMemcpyAsync(I.markers_d.p, markers, (size_t)n_markers * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
  const int32_t* qlim_ptr = nullptr;
  if (!plan.qlim.empty()) {
    CUDA_CHECK(cudaMemcpyAsync(I.qlim_d.p, plan.qlim.data(), (size_t)n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
    qlim_ptr = I.qlim_d.as<int32_t>();
  }

  // Upload VSeqs and flat FaTile worklists (zero cudaMalloc when within pre-allocated caps)
  const size_t total_seqs = plan.g_seqs.size() + plan.s_seqs.size() + plan.m_seqs.size();
  if (I.seqs_d.n < total_seqs * sizeof(k::VSeq)) I.seqs_d.alloc(total_seqs * sizeof(k::VSeq));
  std::vector<k::VSeq> all_seqs;
  all_seqs.reserve(total_seqs);
  all_seqs.insert(all_seqs.end(), plan.g_seqs.begin(), plan.g_seqs.end());
  all_seqs.insert(all_seqs.end(), plan.s_seqs.begin(), plan.s_seqs.end());
  all_seqs.insert(all_seqs.end(), plan.m_seqs.begin(), plan.m_seqs.end());
  CUDA_CHECK(cudaMemcpyAsync(I.seqs_d.p, all_seqs.data(), total_seqs * sizeof(k::VSeq), cudaMemcpyHostToDevice, I.st));
  const k::VSeq* g_seqs_d = I.seqs_d.as<k::VSeq>();
  const k::VSeq* s_seqs_d = g_seqs_d + plan.g_seqs.size();
  const k::VSeq* m_seqs_d = s_seqs_d + plan.s_seqs.size();

  const size_t total_tiles = plan.g_tiles.size() + plan.s_tiles.size() + plan.m_tiles.size();
  if (I.tiles_d.n < total_tiles * sizeof(k::FaTile)) I.tiles_d.alloc(total_tiles * sizeof(k::FaTile));
  std::vector<k::FaTile> all_tiles;
  all_tiles.reserve(total_tiles);
  all_tiles.insert(all_tiles.end(), plan.g_tiles.begin(), plan.g_tiles.end());
  all_tiles.insert(all_tiles.end(), plan.s_tiles.begin(), plan.s_tiles.end());
  all_tiles.insert(all_tiles.end(), plan.m_tiles.begin(), plan.m_tiles.end());
  CUDA_CHECK(cudaMemcpyAsync(I.tiles_d.p, all_tiles.data(), total_tiles * sizeof(k::FaTile), cudaMemcpyHostToDevice, I.st));
  const k::FaTile* g_tiles_d = I.tiles_d.as<k::FaTile>();
  const k::FaTile* s_tiles_d = g_tiles_d + plan.g_tiles.size();
  const k::FaTile* m_tiles_d = s_tiles_d + plan.s_tiles.size();

  const int32_t* g_gather_d = nullptr;
  const int32_t* s_gather_d = nullptr;
  if (plan.branched) {
    const size_t need = (plan.g_k_gather.size() + plan.s_k_gather.size()) * sizeof(int32_t);
    if (I.gather_d.n < need) I.gather_d.alloc(need);
    CUDA_CHECK(cudaMemcpyAsync(I.gather_d.p, plan.g_k_gather.data(), plan.g_k_gather.size() * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
    CUDA_CHECK(cudaMemcpyAsync(I.gather_d.as<int32_t>() + plan.g_k_gather.size(), plan.s_k_gather.data(),
                               plan.s_k_gather.size() * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));
    g_gather_d = I.gather_d.as<int32_t>();
    s_gather_d = g_gather_d + plan.g_k_gather.size();
  }

  const int H = I.c.hidden, Inter = I.c.inter;
  const int T = n_tokens;
  const int R = k::nvfp4_padded_rows(T);
  const int max_q_dim = std::max(I.c.heads * I.c.head_dim, I.c.heads * I.c.g_head_dim);
  const int max_kv_dim = std::max(I.c.kv_heads * I.c.head_dim, I.c.g_kv_heads * I.c.g_head_dim);

  bf16* q_buf = I.arena.as<bf16>();
  bf16* o_buf = q_buf + (size_t)R * max_q_dim;
  bf16* k_buf = o_buf + (size_t)R * max_q_dim;
  bf16* v_buf = k_buf + (size_t)R * max_kv_dim;
  bf16* gate_buf = I.arena.as<bf16>();
  bf16* up_buf = gate_buf + (size_t)R * Inter;

  // 1. Token embeddings
  k::embed(I.E(), I.ids_d.as<int32_t>(), T, H, I.c.embed_scale, I.h_buf.as<bf16>(), I.st);

  // 2. Vision tower
  if (n_images > 0 && images != nullptr) {
    mark0();
    for (int i = 0; i < n_images; ++i) {
      I.run_vision_image(images[i], I.h_buf.as<bf16>() + (size_t)images[i].token_row * H);
    }
    mark1(t_vis);
  }

  float last_act_scale = -1.f;
  auto ensure_norm_quant = [&](const bf16* src, const bf16* ln_w, int rows, float scale) {
    if (scale != last_act_scale) {
      k::nvfp4_rmsnorm_quantize(src, ln_w, rows, H, I.c.eps, scale,
                                I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
      last_act_scale = scale;
    }
  };

  // Pre-quantize Layer 0 input_layernorm (subsequent layers are fused into the previous MLP's add_postnorm_rmsnorm_nvfp4!)
  const bool prune_last = I.c.bidirectional;
  const int body_layers = prune_last ? (I.c.n_layers - 1) : I.c.n_layers;
  if (body_layers > 0) {
    ensure_norm_quant(I.h_buf.as<bf16>(), I.L[0].in_ln.as<bf16>(), T, I.L[0].q.input_global_scale);
  }

  for (int l = 0; l < body_layers; ++l) {
    const TextLayerW& w = I.L[l];
    const bool sl = I.c.sliding[l];
    const int D = sl ? I.c.head_dim : I.c.g_head_dim;
    const int Hkv = sl ? I.c.kv_heads : I.c.g_kv_heads;
    const float* inv = sl ? I.inv_s.as<float>() : I.inv_f.as<float>();

    // Self-attention Q, K, (V) — act_packed already holds in_ln(h) for w.q!
    mark0();
    ensure_norm_quant(I.h_buf.as<bf16>(), w.in_ln.as<bf16>(), T, w.q.input_global_scale);
    I.nvfp4_gemm(w.q, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.q.input_global_scale, T, q_buf);
    ensure_norm_quant(I.h_buf.as<bf16>(), w.in_ln.as<bf16>(), T, w.k.input_global_scale);
    I.nvfp4_gemm(w.k, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.k.input_global_scale, T, k_buf);
    if (w.has_v) {
      ensure_norm_quant(I.h_buf.as<bf16>(), w.in_ln.as<bf16>(), T, w.v.input_global_scale);
      I.nvfp4_gemm(w.v, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.v.input_global_scale, T, v_buf);
    }
    mark1(t_qkv);

    // Fused Q/K/V head_norm_rope in 1 launch (reads k_buf once for both K and V when !has_v)
    mark0();
    k::head_norm_rope_qkv(q_buf, k_buf, w.has_v ? v_buf : nullptr, v_buf,
                          T, I.c.heads, Hkv, D, w.q_norm.as<bf16>(), w.k_norm.as<bf16>(),
                          I.c.eps, inv, I.pos_d.as<int32_t>(), I.st);
    mark1(t_hnr);

    // Zero-copy FlashAttention v2 with flat tile worklist & indirect k_gather
    mark0();
    k::flash_attn_bf16(q_buf, k_buf, v_buf, o_buf,
                       sl ? s_seqs_d : g_seqs_d,
                       sl ? s_tiles_d : g_tiles_d,
                       (int)(sl ? plan.s_tiles.size() : plan.g_tiles.size()),
                       I.c.heads, Hkv, D,
                       plan.branched ? (sl ? s_gather_d : g_gather_d) : nullptr,
                       sl ? qlim_ptr : nullptr, I.st);
    mark1(sl ? t_fa_s : t_fa_g);

    // o_proj + fused (add_postnorm + pre_ff rmsnorm + NVFP4 quantize for gate_proj!)
    mark0();
    k::nvfp4_quantize(o_buf, T, I.c.heads * D, w.o.input_global_scale,
                      I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    I.nvfp4_gemm(w.o, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.o.input_global_scale, T, I.y_buf.as<bf16>());
    k::add_postnorm_rmsnorm_nvfp4(I.h_buf.as<bf16>(), I.y_buf.as<bf16>(), w.post_attn.as<bf16>(), nullptr,
                                  w.pre_ff.as<bf16>(), T, H, I.c.eps, w.gate.input_global_scale,
                                  I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    last_act_scale = w.gate.input_global_scale;
    mark1(t_o);

    // MLP: gate & up -> gelu_tanh*up -> down -> fused (add_postnorm + scalar + next layer in_ln + NVFP4 quantize!)
    mark0();
    I.nvfp4_gemm(w.gate, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.gate.input_global_scale, T, gate_buf);
    ensure_norm_quant(I.h_buf.as<bf16>(), w.pre_ff.as<bf16>(), T, w.up.input_global_scale);
    I.nvfp4_gemm(w.up, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.up.input_global_scale, T, up_buf);
    k::nvfp4_gelu_mul_quantize(gate_buf, up_buf, T, Inter, w.down.input_global_scale,
                               I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    I.nvfp4_gemm(w.down, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.down.input_global_scale, T, I.y_buf.as<bf16>());

    if (l + 1 < body_layers) {
      const TextLayerW& nw = I.L[l + 1];
      k::add_postnorm_rmsnorm_nvfp4(I.h_buf.as<bf16>(), I.y_buf.as<bf16>(), w.post_ff.as<bf16>(), w.scalar.as<bf16>(),
                                    nw.in_ln.as<bf16>(), T, H, I.c.eps, nw.q.input_global_scale,
                                    I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
      last_act_scale = nw.q.input_global_scale;
    } else if (prune_last) {
      const TextLayerW& nw = I.L[l + 1];
      k::add_postnorm_rmsnorm_nvfp4(I.h_buf.as<bf16>(), I.y_buf.as<bf16>(), w.post_ff.as<bf16>(), w.scalar.as<bf16>(),
                                    nw.in_ln.as<bf16>(), T, H, I.c.eps, nw.k.input_global_scale,
                                    I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
      last_act_scale = nw.k.input_global_scale;
    } else {
      k::add_postnorm(I.h_buf.as<bf16>(), I.y_buf.as<bf16>(), w.post_ff.as<bf16>(), T, H, I.c.eps, w.scalar.as<bf16>(), I.st);
      last_act_scale = -1.f;
    }
    mark1(t_mlp);
  }

  // 4. Pruned last layer (global, bidirectional): K/V already pre-quantized by layer N-2!
  if (prune_last) {
    const int l = I.c.n_layers - 1;
    HIVE_CHECK(!I.c.sliding[l], "decision: last layer must be full_attention when bidirectional");
    const TextLayerW& w = I.L[l];
    const int D = I.c.g_head_dim;
    const int Hkv = I.c.g_kv_heads;
    const float* inv = I.inv_f.as<float>();

    // K / V for all T rows first (reusing act_packed from layer N-2)
    ensure_norm_quant(I.h_buf.as<bf16>(), w.in_ln.as<bf16>(), T, w.k.input_global_scale);
    I.nvfp4_gemm(w.k, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.k.input_global_scale, T, k_buf);
    if (w.has_v) {
      ensure_norm_quant(I.h_buf.as<bf16>(), w.in_ln.as<bf16>(), T, w.v.input_global_scale);
      I.nvfp4_gemm(w.v, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.v.input_global_scale, T, v_buf);
    }
    k::head_norm_rope(w.has_v ? v_buf : k_buf, T, Hkv, D, nullptr, I.c.eps, nullptr, nullptr, v_buf, I.st);
    k::head_norm_rope(k_buf, T, Hkv, D, w.k_norm.as<bf16>(), I.c.eps, inv, I.pos_d.as<int32_t>(), k_buf, I.st);

    // Marker hidden states & marker positions (using pre-allocated m_pos_d)
    k::gather_rows(I.h_buf.as<bf16>(), I.markers_d.as<int32_t>(), n_markers, H, I.marker_h_d.as<bf16>(), I.st);
    std::vector<int32_t> m_pos(n_markers);
    for (int i = 0; i < n_markers; ++i) m_pos[i] = positions[markers[i]];
    CUDA_CHECK(cudaMemcpyAsync(I.m_pos_d.p, m_pos.data(), (size_t)n_markers * sizeof(int32_t), cudaMemcpyHostToDevice, I.st));

    // Q for markers only
    k::nvfp4_rmsnorm_quantize(I.marker_h_d.as<bf16>(), w.in_ln.as<bf16>(), n_markers, H, I.c.eps, w.q.input_global_scale,
                              I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    I.nvfp4_gemm(w.q, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.q.input_global_scale, n_markers, q_buf);
    k::head_norm_rope(q_buf, n_markers, I.c.heads, D, w.q_norm.as<bf16>(), I.c.eps, inv, I.m_pos_d.as<int32_t>(), q_buf, I.st);

    k::flash_attn_bf16(q_buf, k_buf, v_buf, o_buf,
                       m_seqs_d, m_tiles_d, (int)plan.m_tiles.size(),
                       I.c.heads, Hkv, D,
                       plan.branched ? g_gather_d : nullptr, nullptr, I.st);

    // o_proj + fused residual/pre_ff + MLP for marker rows only
    k::nvfp4_quantize(o_buf, n_markers, I.c.heads * D, w.o.input_global_scale,
                      I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    I.nvfp4_gemm(w.o, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.o.input_global_scale, n_markers, I.y_buf.as<bf16>());
    k::add_postnorm_rmsnorm_nvfp4(I.marker_h_d.as<bf16>(), I.y_buf.as<bf16>(), w.post_attn.as<bf16>(), nullptr,
                                  w.pre_ff.as<bf16>(), n_markers, H, I.c.eps, w.gate.input_global_scale,
                                  I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    last_act_scale = w.gate.input_global_scale;
    I.nvfp4_gemm(w.gate, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.gate.input_global_scale, n_markers, gate_buf);
    ensure_norm_quant(I.marker_h_d.as<bf16>(), w.pre_ff.as<bf16>(), n_markers, w.up.input_global_scale);
    I.nvfp4_gemm(w.up, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.up.input_global_scale, n_markers, up_buf);
    k::nvfp4_gelu_mul_quantize(gate_buf, up_buf, n_markers, Inter, w.down.input_global_scale,
                               I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), I.st);
    I.nvfp4_gemm(w.down, I.act_packed.as<uint8_t>(), I.act_scales.as<uint8_t>(), w.down.input_global_scale, n_markers, I.y_buf.as<bf16>());
    k::add_postnorm(I.marker_h_d.as<bf16>(), I.y_buf.as<bf16>(), w.post_ff.as<bf16>(), n_markers, H, I.c.eps, w.scalar.as<bf16>(), I.st);
  } else {
    k::gather_rows(I.h_buf.as<bf16>(), I.markers_d.as<int32_t>(), n_markers, H, I.marker_h_d.as<bf16>(), I.st);
  }

  // 5. Final RMSNorm -> float32 readout GEMM -> softcap -> host copy
  k::rmsnorm(I.marker_h_d.as<bf16>(), I.final_norm.as<bf16>(), n_markers, H, I.c.eps, I.marker_h_d.as<bf16>(), I.st);
  k::bf16_to_f32(I.marker_h_d.as<bf16>(), (size_t)n_markers * H, I.marker_h_f32_d.as<float>(), I.st);
  I.blas->gemm_f32(I.marker_h_f32_d.as<float>(), I.readout_w.as<float>(), I.logits_d.as<float>(),
                   n_markers, I.c.num_codes, H);
  if (I.c.softcap > 0.f) {
    k::softcap_f32(I.logits_d.as<float>(), (size_t)n_markers * I.c.num_codes, I.c.softcap, I.st);
  }

  CUDA_CHECK(cudaMemcpyAsync(logits_out, I.logits_d.p, (size_t)n_markers * I.c.num_codes * sizeof(float),
                             cudaMemcpyDeviceToHost, I.st));
  CUDA_CHECK(cudaStreamSynchronize(I.st));
  if (prof) {
    fprintf(stderr,
            "[decision-prof] T=%d M=%d imgs=%d | vis=%.2f qkv=%.2f hnr=%.2f fa_s=%.2f fa_g=%.2f o=%.2f mlp=%.2f (sum=%.2f ms)\n",
            T, n_markers, n_images, t_vis, t_qkv, t_hnr, t_fa_s, t_fa_g, t_o, t_mlp,
            t_vis + t_qkv + t_hnr + t_fa_s + t_fa_g + t_o + t_mlp);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
  }
}

}  // namespace hive::decision
