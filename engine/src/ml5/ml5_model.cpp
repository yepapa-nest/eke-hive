// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
#include "hive/ml5/ml5_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "hive/ckpt_quant.h"
#include "hive/ml5/ml5_kernels.h"
#include "hive/qwen/fn_gemv.h"
#include "nlohmann/json.hpp"

namespace hive::ml5 {

using json = nlohmann::json;

namespace {

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i <= s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    std::string tok = s.substr(i, j - i);
    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
    out.push_back(std::move(tok));
    if (j == s.size()) break;
    i = j + 1;
  }
  return out;
}

uint8_t f32_pow2_to_e8m0(float s) {
  uint32_t bits = 0;
  std::memcpy(&bits, &s, 4);
  const int exp = (int)((bits >> 23) & 0xFF);
  return (uint8_t)std::clamp(exp, 0, 254);
}

// Convert BF16 [N, K] + FP32 [N, K/32] (or U8 E8M0 [N, K/32]) into MXFP8 E4M3 [N, K] + UE8M0 [N, K/32].
void quantize_bf16_to_mxfp8(const uint16_t* bf16_w, const TensorInfo& scale_t,
                            int N, int K, uint8_t* q_out, uint8_t* s_out) {
  HIVE_CHECK(K % 32 == 0, "MXFP8 weight K must be divisible by 32");
  const int nb = K / 32;
  HIVE_CHECK(scale_t.shape.size() == 2 && scale_t.shape[0] == N && scale_t.shape[1] == nb,
             "MXFP8 qscale_weight shape mismatch");
  const bool scale_u8 = (scale_t.dtype == "U8" || scale_t.dtype == "F8_E8M0");
  const bool scale_f32 = (scale_t.dtype == "F32");
  HIVE_CHECK(scale_u8 || scale_f32, "Unsupported qscale_weight dtype: " + scale_t.dtype);

  const int nthreads = std::min(16, std::max(1, N / 64));
  auto worker = [&](int t) {
    const int r0 = (int)((int64_t)N * t / nthreads);
    const int r1 = (int)((int64_t)N * (t + 1) / nthreads);
    for (int r = r0; r < r1; ++r) {
      const uint16_t* row_w = bf16_w + (size_t)r * K;
      uint8_t* row_q = q_out + (size_t)r * K;
      uint8_t* row_s = s_out + (size_t)r * nb;
      for (int b = 0; b < nb; ++b) {
        uint8_t e8 = 0;
        float sc = 1.0f;
        if (scale_u8) {
          e8 = scale_t.data[(size_t)r * nb + b];
          sc = e8m0_to_f32(e8);
        } else {
          float sf = 0.f;
          std::memcpy(&sf, scale_t.data + ((size_t)r * nb + b) * 4, 4);
          e8 = f32_pow2_to_e8m0(sf);
          sc = e8m0_to_f32(e8);
        }
        row_s[b] = e8;
        const float inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        for (int j = 0; j < 32; ++j) {
          uint32_t u = (uint32_t)row_w[b * 32 + j] << 16;
          float fv = 0.f;
          std::memcpy(&fv, &u, 4);
          row_q[b * 32 + j] = f32_to_e4m3_host(fv * inv);
        }
      }
    }
  };
  if (nthreads <= 1) {
    worker(0);
  } else {
    std::vector<std::thread> th;
    th.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) th.emplace_back(worker, t);
    for (auto& x : th) x.join();
  }
}

void quantize_bf16_dynamic_mxfp8(const uint16_t* bf16_w, int N, int K,
                                 uint8_t* q_out, uint8_t* s_out) {
  HIVE_CHECK(K % 32 == 0, "Dynamic MXFP8 requires K divisible by 32");
  const int nb = K / 32;
  const int nthreads = std::min(16, std::max(1, N / 64));
  auto worker = [&](int t) {
    const int r0 = (int)((int64_t)N * t / nthreads);
    const int r1 = (int)((int64_t)N * (t + 1) / nthreads);
    for (int r = r0; r < r1; ++r) {
      const uint16_t* row_w = bf16_w + (size_t)r * K;
      uint8_t* row_q = q_out + (size_t)r * K;
      uint8_t* row_s = s_out + (size_t)r * nb;
      for (int b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) {
          uint32_t u = (uint32_t)row_w[b * 32 + j] << 16;
          std::memcpy(&vals[j], &u, 4);
          const float a = std::fabs(vals[j]);
          if (a > amax) amax = a;
        }
        uint8_t e8 = 0;
        float inv = 0.f;
        if (amax > 0.f) {
          const float raw = amax * (1.0f / 448.0f);
          uint32_t bits = 0;
          std::memcpy(&bits, &raw, 4);
          bits = (bits + 0x007FFFFFu) & 0x7F800000u;
          int exp_b = (int)((bits >> 23) & 0xFFu);
          if (exp_b > 254) exp_b = 254;
          e8 = (uint8_t)exp_b;
          const float sc = e8m0_to_f32(e8);
          inv = (sc > 0.f) ? (1.0f / sc) : 0.f;
        }
        row_s[b] = e8;
        for (int j = 0; j < 32; ++j) row_q[b * 32 + j] = f32_to_e4m3_host(vals[j] * inv);
      }
    }
  };
  if (nthreads <= 1) {
    worker(0);
  } else {
    std::vector<std::thread> th;
    th.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) th.emplace_back(worker, t);
    for (auto& x : th) x.join();
  }
}

inline void swizzle_mxfp8_scales_host(const uint8_t* src_lin, int rows, int nb, std::vector<uint8_t>& dst_swz) {
  const int n_ktiles = (nb + 3) / 4;
  const int rows_pad = ((rows + 127) / 128) * 128;
  dst_swz.assign((size_t)rows_pad * (size_t)(n_ktiles * 4), 127u);
  for (int r = 0; r < rows; ++r) {
    const size_t tr = (size_t)(r >> 7);
    const size_t rin = (size_t)(r & 127);
    const size_t rsub = rin & 31u;
    const size_t rgrp = rin >> 5;
    const uint8_t* srow = src_lin + (size_t)r * (size_t)nb;
    for (int kb = 0; kb < nb; ++kb) {
      const size_t tk = (size_t)(kb >> 2);
      const size_t kin = (size_t)(kb & 3);
      const size_t idx = (((tr * (size_t)n_ktiles + tk) * 32u + rsub) * 4u + rgrp) * 4u + kin;
      dst_swz[idx] = srow[kb];
    }
  }
}

int trunk_mxfp8_mode() {
  const char* v = getenv("HIVE_ML5_TRUNK_MXFP8");
  return (v && *v) ? atoi(v) : 0;
}

bool lm_head_int8_enabled() {
  const char* v = getenv("HIVE_ML5_LM_HEAD_INT8");
  return v && *v && atoi(v) != 0;
}

bool draft_head_q4_enabled() {
  const char* v = getenv("HIVE_ML5_DRAFT_HEAD_Q4");
  return v && *v && atoi(v) != 0;
}

void tensor_to_bf16_host(const TensorInfo& t, std::vector<bf16>& out) {
  const size_t n = (size_t)t.numel();
  out.resize(n);
  if (t.dtype == "BF16") {
    std::memcpy(out.data(), t.data, n * 2);
  } else if (t.dtype == "F32") {
    const float* src = reinterpret_cast<const float*>(t.data);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < n; ++i) dst[i] = ckq::f32_bf16(src[i]);
  } else {
    throw std::runtime_error("Unsupported dtype for BF16 conversion: " + t.dtype + " (" + t.name + ")");
  }
}

void tensor_to_f32_host(const TensorInfo& t, std::vector<float>& out) {
  const size_t n = (size_t)t.numel();
  out.resize(n);
  if (t.dtype == "F32") {
    std::memcpy(out.data(), t.data, n * 4);
  } else if (t.dtype == "BF16") {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
    for (size_t i = 0; i < n; ++i) {
      uint32_t u = (uint32_t)src[i] << 16;
      std::memcpy(&out[i], &u, 4);
    }
  } else {
    throw std::runtime_error("Unsupported dtype for F32 conversion: " + t.dtype + " (" + t.name + ")");
  }
}

}  // namespace

Ml5Config Ml5Config::parse_params_json(const std::string& json_text) {
  json j = json::parse(json_text);
  Ml5Config c;
  c.dim = j.value("dim", 3072);
  c.n_sublayers = j.value("n_layers", 72);
  c.head_dim = j.value("head_dim", 256);
  c.hidden_dim = j.value("hidden_dim", 12288);
  c.n_heads = j.value("n_heads", 16);
  c.n_kv_heads = j.value("n_kv_heads", 1);
  c.norm_eps = j.value("norm_eps", 1e-5f);
  c.vocab_size = j.value("vocab_size", 262144);
  c.tied_embeddings = j.value("tied_embeddings", false);
  c.max_position_embeddings = j.value("max_position_embeddings", (int64_t)1048576);
  c.clamp_scale = j.value("squared_relu_tanh_clamp_scale", 16.0f);
  c.hybrid_layer_pattern = j.at("hybrid_layer_pattern").get<std::string>();

  if (j.contains("residual") && j["residual"].is_object() &&
      j["residual"].contains("wide_residual") && j["residual"]["wide_residual"].is_object()) {
    const auto& wr = j["residual"]["wide_residual"];
    c.num_residuals = wr.value("num_residuals", 3);
    if (wr.contains("retention") && wr["retention"].is_object()) {
      c.max_forget = wr["retention"].value("max_forget", 0.1f);
    }
  }

  if (j.contains("gdp") && j["gdp"].is_object()) {
    const auto& g = j["gdp"];
    c.gdp_n_qk_heads = g.value("n_qk_heads", 24);
    c.gdp_n_v_heads = g.value("n_v_heads", 24);
    c.gdp_qk_head_dim = g.value("qk_head_dim", 128);
    c.gdp_v_head_dim = g.value("v_head_dim", 64);
    c.gdp_conv_kernel = g.value("conv_kernel_size", 4);
    c.gdp_num_householder = g.value("num_householder", 3);
    if (g.contains("decay") && g["decay"].is_object() &&
        g["decay"].contains("lower_bound") && !g["decay"]["lower_bound"].is_null()) {
      c.gdp_has_decay_lower_bound = true;
      c.gdp_decay_lower_bound = g["decay"]["lower_bound"].get<float>();
    }
  }

  std::vector<std::string> dsa_sharing;
  if (j.contains("dsa") && j["dsa"].is_object()) {
    const auto& d = j["dsa"];
    c.dsa_topk = d.value("topk", 2048);
    c.dsa_n_heads = d.value("n_heads", 4);
    c.dsa_head_dim = d.value("head_dim", 128);
    c.dsa_norm_eps = d.value("norm_eps", 1e-6f);
    c.dsa_fp8_indexer = d.value("fp8_indexer", true);
    c.dsa_fp8_kv_cache = d.value("fp8_kv_cache", true);
    if (d.contains("sharing") && d["sharing"].is_string()) {
      dsa_sharing = split_csv(d["sharing"].get<std::string>());
    }
  }

  if (j.contains("moe") && j["moe"].is_object()) {
    const auto& m = j["moe"];
    c.num_experts = m.value("num_experts", 512);
    c.top_k = m.value("num_experts_per_tok", 10);
    c.routed_scale = m.value("routed_scale", 3.16f);
    c.expert_hidden_dim = m.value("expert_hidden_dim", 4096);
    c.num_shared_experts = m.value("num_shared_experts", 1);
    c.expert_latent_dim = m.value("expert_latent_dim", 768);
    c.shortcut_moe_pos1 = m.value("shortcut_moe_pos1", true);
    c.use_load_balancing_bias = m.value("use_load_balancing_bias", true);
    const std::string space = m.value("router_bias_space", "logit");
    c.bias_on_logits = (space == "logit");
  }

  if (j.contains("mtp") && j["mtp"].is_object()) {
    const auto& mt = j["mtp"];
    c.has_mtp = true;
    c.mtp_n_layers = mt.value("n_layers", 1);
    c.mtp_depth = mt.value("depth", 3);
    c.mtp_is_moe = mt.value("is_moe", true);
    c.mtp_shortcut_moe = mt.value("shortcut_moe", false);
    if (mt.contains("dsa") && mt["dsa"].is_object()) {
      const auto& md = mt["dsa"];
      c.mtp_dsa_topk = md.value("topk", c.dsa_topk);
      c.mtp_dsa_n_heads = md.value("n_heads", c.dsa_n_heads);
      c.mtp_dsa_head_dim = md.value("head_dim", c.dsa_head_dim);
      c.mtp_dsa_norm_eps = md.value("norm_eps", c.dsa_norm_eps);
    }
  }

  if (j.contains("vision_encoder") && j["vision_encoder"].is_object()) {
    const auto& v = j["vision_encoder"];
    c.has_vision = true;
    c.vis_image_token_id = v.value("image_token_id", 10);
    c.vis_image_break_token_id = v.value("image_break_token_id", 12);
    c.vis_image_end_token_id = v.value("image_end_token_id", 13);
    c.vis_hidden_size = v.value("hidden_size", 2048);
    c.vis_intermediate_size = v.value("intermediate_size", 6144);
    c.vis_num_layers = v.value("num_hidden_layers", 30);
    c.vis_num_heads = v.value("num_attention_heads", 16);
    c.vis_patch_size = v.value("patch_size", 14);
    c.vis_spatial_merge_size = v.value("spatial_merge_size", 2);
    c.vis_max_image_size = v.value("max_image_size", v.value("image_size", 1540));
    c.vis_rope_theta = v.value("rope_theta", 10000.0f);
    c.vis_pre_norm = v.value("add_pre_mm_projector_layer_norm", true);
    c.vis_gelu_tanh = v.value("projector_gelu_tanh_approximate", true);
  }

  // Parse hybrid_layer_pattern into fused decoder blocks (mixer + optional FFN).
  c.blocks.clear();
  c.n_gdp = c.n_dsa = c.n_moe = 0;
  int last_full_dsa = -1;
  for (int i = 0; i < (int)c.hybrid_layer_pattern.size(); ++i) {
    const char sym = c.hybrid_layer_pattern[i];
    if (sym == 'M' || sym == '*') {
      Ml5BlockSpec b;
      b.block_idx = (int)c.blocks.size();
      b.attn_sublayer = i;
      b.mixer = (sym == 'M') ? MixerKind::GDP : MixerKind::DSA;
      b.ffn = FfnKind::None;
      if (sym == 'M') {
        b.gdp_idx = c.n_gdp++;
      } else {
        b.dsa_idx = c.n_dsa++;
        std::string mode = (i < (int)dsa_sharing.size()) ? dsa_sharing[i] : "full";
        b.use_sparse = (mode == "full" || mode == "shared");
        b.has_indexer = (mode == "full");
        if (mode == "full") {
          last_full_dsa = b.dsa_idx;
        } else if (mode == "shared") {
          b.kv_share_src = last_full_dsa;
        }
      }
      c.blocks.push_back(b);
    } else if (sym == '-' || sym == 'E') {
      HIVE_CHECK(!c.blocks.empty() && c.blocks.back().ffn == FfnKind::None,
                 "Invalid hybrid_layer_pattern: FFN without preceding mixer");
      auto& b = c.blocks.back();
      b.ffn_sublayer = i;
      b.ffn = (sym == '-') ? FfnKind::Dense : FfnKind::MoE;
      if (sym == 'E') b.moe_idx = c.n_moe++;
    } else {
      throw std::runtime_error(std::string("Unknown hybrid_layer_pattern symbol: ") + sym);
    }
  }
  return c;
}

Ml5Config Ml5Config::load_params_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open params.json: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return parse_params_json(ss.str());
}

// ---- Ml5Model ----

void* Ml5Model::alloc_dev(size_t bytes) {
  const size_t aligned = (bytes + 255u) & ~size_t(255u);
  constexpr size_t kSlab = 512ull << 20;
  if (slabs_.empty() || slab_pos_ + aligned > slabs_.back().n) {
    const size_t sz = std::max(kSlab, aligned);
    slabs_.emplace_back();
    slabs_.back().alloc(sz);
    slab_pos_ = 0;
  }
  uint8_t* p = static_cast<uint8_t*>(slabs_.back().p) + slab_pos_;
  slab_pos_ += aligned;
  vram_bytes_ += aligned;
  return p;
}

bf16* Ml5Model::upload_bf16_tensor(const std::string& name) {
  const TensorInfo& t = ckpt_.get(name);
  std::vector<bf16> host;
  tensor_to_bf16_host(t, host);
  bf16* d = static_cast<bf16*>(alloc_dev(host.size() * 2));
  CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
  return d;
}

float* Ml5Model::upload_f32_tensor(const std::string& name) {
  const TensorInfo& t = ckpt_.get(name);
  std::vector<float> host;
  tensor_to_f32_host(t, host);
  float* d = static_cast<float*>(alloc_dev(host.size() * 4));
  CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
  return d;
}

LinearW Ml5Model::upload_linear(const std::string& prefix, bool allow_mxfp8) {
  const std::string wname = prefix + ".weight";
  const std::string qname = prefix + ".qscale_weight";
  const std::string sname = prefix + ".weight_scale";
  const TensorInfo& wt = ckpt_.get(wname);
  HIVE_CHECK(wt.shape.size() == 2, "Expected 2D weight for " + wname);
  LinearW L;
  L.N = (int)wt.shape[0];
  L.K = (int)wt.shape[1];

  const bool has_qs = ckpt_.has(qname);
  const bool has_ws = ckpt_.has(sname);
  const bool force_mxfp8 = allow_mxfp8 && (trunk_mxfp8_mode() != 0) && (L.K % 32 == 0) && (L.N >= 256);
  if ((allow_mxfp8 && (has_qs || has_ws) && (L.K % 32 == 0)) || force_mxfp8) {
    L.is_mxfp8 = true;
    const size_t q_bytes = (size_t)L.N * L.K;
    const size_t s_bytes = (size_t)L.N * (L.K / 32);
    std::vector<uint8_t> q_host(q_bytes), s_host(s_bytes);
    if (has_qs || has_ws) {
      const TensorInfo& st = ckpt_.get(has_qs ? qname : sname);
      if (wt.dtype == "F8_E4M3") {
        std::memcpy(q_host.data(), wt.data, q_bytes);
        if (st.dtype == "U8" || st.dtype == "F8_E8M0") {
          std::memcpy(s_host.data(), st.data, s_bytes);
        } else {
          const float* sf = reinterpret_cast<const float*>(st.data);
          for (size_t i = 0; i < s_bytes; ++i) s_host[i] = f32_pow2_to_e8m0(sf[i]);
        }
      } else {
        std::vector<bf16> bf_host;
        tensor_to_bf16_host(wt, bf_host);
        quantize_bf16_to_mxfp8(reinterpret_cast<const uint16_t*>(bf_host.data()),
                               st, L.N, L.K, q_host.data(), s_host.data());
      }
    } else {
      std::vector<bf16> bf_host;
      tensor_to_bf16_host(wt, bf_host);
      quantize_bf16_dynamic_mxfp8(reinterpret_cast<const uint16_t*>(bf_host.data()),
                                  L.N, L.K, q_host.data(), s_host.data());
    }
    L.q = static_cast<uint8_t*>(alloc_dev(q_bytes));
    L.s = static_cast<uint8_t*>(alloc_dev(s_bytes));
    CUDA_CHECK(cudaMemcpy(L.q, q_host.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L.s, s_host.data(), s_bytes, cudaMemcpyHostToDevice));
    if ((L.K % 128) == 0 && (L.N % 16) == 0) {
      std::vector<uint8_t> swz_host;
      swizzle_mxfp8_scales_host(s_host.data(), L.N, L.K / 32, swz_host);
      L.s_swz = static_cast<uint8_t*>(alloc_dev(swz_host.size()));
      CUDA_CHECK(cudaMemcpy(L.s_swz, swz_host.data(), swz_host.size(), cudaMemcpyHostToDevice));
    }
  } else {
    L.is_mxfp8 = false;
    std::vector<bf16> host;
    tensor_to_bf16_host(wt, host);
    L.w = static_cast<bf16*>(alloc_dev(host.size() * 2));
    CUDA_CHECK(cudaMemcpy(L.w, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
  }
  return L;
}

LinearW Ml5Model::upload_stacked_linear(const std::vector<std::string>& prefixes, bool allow_mxfp8) {
  HIVE_CHECK(!prefixes.empty(), "upload_stacked_linear: empty prefixes");
  int total_N = 0;
  int K = -1;
  bool all_mxfp8 = allow_mxfp8;
  for (const auto& p : prefixes) {
    const TensorInfo& wt = ckpt_.get(p + ".weight");
    HIVE_CHECK(wt.shape.size() == 2, "Expected 2D weight for " + p);
    if (K < 0) K = (int)wt.shape[1];
    HIVE_CHECK(wt.shape[1] == K, "K mismatch in stacked linear " + p);
    total_N += (int)wt.shape[0];
    if (!(ckpt_.has(p + ".qscale_weight") || ckpt_.has(p + ".weight_scale")) || (K % 32 != 0)) {
      all_mxfp8 = false;
    }
  }
  const bool force_mxfp8 = allow_mxfp8 && (trunk_mxfp8_mode() != 0) && (K % 32 == 0) && (total_N >= 256);
  LinearW L;
  L.N = total_N;
  L.K = K;
  L.is_mxfp8 = all_mxfp8 || force_mxfp8;
  if (L.is_mxfp8) {
    const size_t q_bytes = (size_t)total_N * K;
    const size_t s_bytes = (size_t)total_N * (K / 32);
    std::vector<uint8_t> q_host(q_bytes), s_host(s_bytes);
    size_t row_off = 0;
    for (const auto& p : prefixes) {
      const TensorInfo& wt = ckpt_.get(p + ".weight");
      const bool has_qs = ckpt_.has(p + ".qscale_weight");
      const bool has_ws = ckpt_.has(p + ".weight_scale");
      const int n = (int)wt.shape[0];
      uint8_t* qd = q_host.data() + row_off * K;
      uint8_t* sd = s_host.data() + row_off * (K / 32);
      if (has_qs || has_ws) {
        const TensorInfo& st = ckpt_.get(has_qs ? (p + ".qscale_weight") : (p + ".weight_scale"));
        if (wt.dtype == "F8_E4M3") {
          std::memcpy(qd, wt.data, (size_t)n * K);
          if (st.dtype == "U8" || st.dtype == "F8_E8M0") {
            std::memcpy(sd, st.data, (size_t)n * (K / 32));
          } else {
            const float* sf = reinterpret_cast<const float*>(st.data);
            for (size_t i = 0; i < (size_t)n * (K / 32); ++i) sd[i] = f32_pow2_to_e8m0(sf[i]);
          }
        } else {
          std::vector<bf16> bf_host;
          tensor_to_bf16_host(wt, bf_host);
          quantize_bf16_to_mxfp8(reinterpret_cast<const uint16_t*>(bf_host.data()), st, n, K, qd, sd);
        }
      } else {
        std::vector<bf16> bf_host;
        tensor_to_bf16_host(wt, bf_host);
        quantize_bf16_dynamic_mxfp8(reinterpret_cast<const uint16_t*>(bf_host.data()), n, K, qd, sd);
      }
      row_off += n;
    }
    L.q = static_cast<uint8_t*>(alloc_dev(q_bytes));
    L.s = static_cast<uint8_t*>(alloc_dev(s_bytes));
    CUDA_CHECK(cudaMemcpy(L.q, q_host.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(L.s, s_host.data(), s_bytes, cudaMemcpyHostToDevice));
    if ((L.K % 128) == 0 && (L.N % 16) == 0) {
      std::vector<uint8_t> swz_host;
      swizzle_mxfp8_scales_host(s_host.data(), L.N, L.K / 32, swz_host);
      L.s_swz = static_cast<uint8_t*>(alloc_dev(swz_host.size()));
      CUDA_CHECK(cudaMemcpy(L.s_swz, swz_host.data(), swz_host.size(), cudaMemcpyHostToDevice));
    }
  } else {
    std::vector<bf16> w_host((size_t)total_N * K);
    size_t row_off = 0;
    for (const auto& p : prefixes) {
      const TensorInfo& wt = ckpt_.get(p + ".weight");
      const int n = (int)wt.shape[0];
      std::vector<bf16> part;
      tensor_to_bf16_host(wt, part);
      std::memcpy(w_host.data() + row_off * K, part.data(), part.size() * 2);
      row_off += n;
    }
    L.w = static_cast<bf16*>(alloc_dev(w_host.size() * 2));
    CUDA_CHECK(cudaMemcpy(L.w, w_host.data(), w_host.size() * 2, cudaMemcpyHostToDevice));
  }
  return L;
}

void Ml5Model::load_dsa(const std::string& pfx, bool has_indexer, DsaLayerW& out) {
  const bool keep_sensitive = trunk_mxfp8_mode() >= 2;
  const bool dsa_wo_bf16 = getenv("HIVE_ML5_DSA_WO_BF16") && atoi(getenv("HIVE_ML5_DSA_WO_BF16")) != 0;
  const bool dsa_wo_has_ckpt_scale = ckpt_.has(pfx + ".attention.wo.qscale_weight") ||
                                     ckpt_.has(pfx + ".attention.wo.weight_scale");
  out.qkv = upload_stacked_linear({pfx + ".attention.wq", pfx + ".attention.wk", pfx + ".attention.wv"});
  // Preserve checkpoint-native FP8 on DSA wo (when checkpoint carries official qscale_weight) unless forced BF16.
  out.wo = upload_linear(pfx + ".attention.wo", (!keep_sensitive) || (dsa_wo_has_ckpt_scale && !dsa_wo_bf16));
  out.has_indexer = has_indexer;
  if (has_indexer) {
    const std::string ip = pfx + ".attention.indexer";
    out.idx.q_in_norm_w = upload_bf16_tensor(ip + ".q_input_norm.weight");
    out.idx.q_in_norm_b = upload_bf16_tensor(ip + ".q_input_norm.bias");
    out.idx.wq_b = upload_linear(ip + ".wq_b");
    const TensorInfo& wkt = ckpt_.get(ip + ".wk.weight");
    const TensorInfo& wpt = ckpt_.get(ip + ".weights_proj.weight");
    const bool wk_has_qs = ckpt_.has(ip + ".wk.qscale_weight") || ckpt_.has(ip + ".wk.weight_scale");
    const bool wp_has_qs = ckpt_.has(ip + ".weights_proj.qscale_weight") || ckpt_.has(ip + ".weights_proj.weight_scale");
    if (!wk_has_qs && !wp_has_qs && wkt.shape.size() == 2 && wpt.shape.size() == 2 &&
        wkt.shape[0] == 128 && wkt.shape[1] == wpt.shape[1] && (128 + (int)wpt.shape[0]) <= 256) {
      std::vector<bf16> h_wk, h_wp;
      tensor_to_bf16_host(wkt, h_wk);
      tensor_to_bf16_host(wpt, h_wp);
      const int K_idx = (int)wkt.shape[1];
      const int N_stack = (128 + (int)wpt.shape[0] + 7) & ~7;  // 16-byte row alignment for cuBLAS BF16 TC
      const size_t stack_elems = (size_t)N_stack * (size_t)K_idx;
      bf16* base = static_cast<bf16*>(alloc_dev(stack_elems * sizeof(bf16)));
      CUDA_CHECK(cudaMemset(base, 0, stack_elems * sizeof(bf16)));
      CUDA_CHECK(cudaMemcpy(base, h_wk.data(), h_wk.size() * sizeof(bf16), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(base + h_wk.size(), h_wp.data(), h_wp.size() * sizeof(bf16), cudaMemcpyHostToDevice));
      out.idx.wk = {128, K_idx, false, base, nullptr, nullptr, nullptr};
      out.idx.weights_proj = {(int)wpt.shape[0], K_idx, false, base + h_wk.size(), nullptr, nullptr, nullptr};
      out.idx.wk_wproj = {N_stack, K_idx, false, base, nullptr, nullptr, nullptr};
    } else {
      out.idx.wk = upload_linear(ip + ".wk");
      out.idx.weights_proj = upload_linear(ip + ".weights_proj");
    }
    out.idx.k_norm_w = upload_bf16_tensor(ip + ".k_norm.weight");
    out.idx.k_norm_b = upload_bf16_tensor(ip + ".k_norm.bias");
  }
}

void Ml5Model::load_moe_dense(const std::string& pfx, bool has_wide_shortcut, bool has_shortcut_norm, MoeDenseW& out) {
  if (has_wide_shortcut) {
    out.shortcut_read_logit = upload_f32_tensor(pfx + ".shortcut_moe_reader.read_logit");
  }
  if (has_shortcut_norm && ckpt_.has(pfx + ".shortcut_moe_pre_norm.weight")) {
    out.shortcut_pre_norm = upload_bf16_tensor(pfx + ".shortcut_moe_pre_norm.weight");
  }
  const TensorInfo& gt = ckpt_.get(pfx + ".gate.weight");
  if (ckpt_.has(pfx + ".router_biases")) {
    out.router_biases = upload_f32_tensor(pfx + ".router_biases");
  }
  const int mx_mode = trunk_mxfp8_mode();
  const bool keep_latent = mx_mode >= 2;
  const bool keep_shared = mx_mode >= 3;
  const std::string dp_pfx = pfx + ".routed_expert_down_proj";
  const TensorInfo& dpt = ckpt_.get(dp_pfx + ".weight");
  HIVE_CHECK(dpt.shape.size() == 2 && gt.shape.size() == 2, "Expected 2D MoE gate and down_proj at " + pfx);
  const bool dp_has_scale = ckpt_.has(dp_pfx + ".qscale_weight") || ckpt_.has(dp_pfx + ".weight_scale");
  const bool dp_will_mxfp8 = (!keep_latent) && ((int)dpt.shape[1] % 32 == 0) &&
                             (dp_has_scale || (mx_mode != 0 && (int)dpt.shape[0] >= 256));
  if (gt.dtype == "BF16" && !dp_will_mxfp8 && gt.shape[1] == dpt.shape[1]) {
    std::vector<bf16> g_host, d_host;
    tensor_to_bf16_host(gt, g_host);
    tensor_to_bf16_host(dpt, d_host);
    bf16* base = static_cast<bf16*>(alloc_dev((g_host.size() + d_host.size()) * sizeof(bf16)));
    CUDA_CHECK(cudaMemcpy(base, g_host.data(), g_host.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(base + g_host.size(), d_host.data(), d_host.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    out.gate_w_bf16 = base;
    out.down_proj.N = (int)dpt.shape[0];
    out.down_proj.K = (int)dpt.shape[1];
    out.down_proj.is_mxfp8 = false;
    out.down_proj.w = base + g_host.size();
    out.gate_down_stacked = true;
  } else {
    if (gt.dtype == "BF16") {
      out.gate_w_bf16 = upload_bf16_tensor(pfx + ".gate.weight");
    } else {
      out.gate_w = upload_f32_tensor(pfx + ".gate.weight");
    }
    out.down_proj = upload_linear(dp_pfx, !keep_latent);
    out.gate_down_stacked = false;
  }
  out.latent_norm = upload_bf16_tensor(pfx + ".routed_expert_norm.weight");
  out.up_proj = upload_linear(pfx + ".routed_expert_up_proj", !keep_latent);
  out.shared_w1 = upload_linear(pfx + ".shared_experts.w1", !keep_shared);
  out.shared_w2 = upload_linear(pfx + ".shared_experts.w2", !keep_shared);
}

Ml5Model::Ml5Model(const std::string& ckpt_dir, int max_blocks)
    : ckpt_dir_(ckpt_dir), cfg_(Ml5Config::load_params_json(ckpt_dir + "/params.json")), ckpt_(ckpt_dir) {
  const std::string emb_name = ckpt_.has("tok_embeddings.weight")
                                   ? "tok_embeddings.weight"
                                   : "mm_embeddings.tok_embeddings.weight";
  tensor_to_bf16_host(ckpt_.get(emb_name), tok_emb_host_);
  // Keep tok_embeddings in VRAM when dim <= 4096 (Nano: 1.5 GiB) or always if free VRAM allows.
  size_t free_b = 0, tot_b = 0;
  if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess &&
      free_b > tok_emb_host_.size() * 2 + (8ull << 30) && cfg_.dim <= 4096) {
    tok_emb_dev_ = static_cast<bf16*>(alloc_dev(tok_emb_host_.size() * 2));
    CUDA_CHECK(cudaMemcpy(tok_emb_dev_, tok_emb_host_.data(), tok_emb_host_.size() * 2, cudaMemcpyHostToDevice));
  }

  final_norm_ = upload_bf16_tensor("norm.weight");
  readout_logit_ = upload_f32_tensor("wide_residual_readout.read_logit");
  const std::string lm_name = cfg_.tied_embeddings ? emb_name : "output.weight";
  if (lm_head_int8_enabled() && hive::qwen::fn_gemv8_ok(cfg_.vocab_size, cfg_.dim, 128, 1)) {
    std::vector<bf16> host_lm;
    tensor_to_bf16_host(ckpt_.get(lm_name), host_lm);
    DevBuf tmp_lm;
    tmp_lm.alloc(host_lm.size() * 2);
    CUDA_CHECK(cudaMemcpy(tmp_lm.p, host_lm.data(), host_lm.size() * 2, cudaMemcpyHostToDevice));
    const int V = cfg_.vocab_size, D = cfg_.dim, ng = (D + 127) / 128;
    const size_t q_bytes = (size_t)V * D;
    const size_t s_bytes = (size_t)V * ng * sizeof(float);
    lm_head_q_ = static_cast<uint8_t*>(alloc_dev(q_bytes));
    lm_head_s_ = static_cast<float*>(alloc_dev(s_bytes));
    hive::qwen::fn_quant8(tmp_lm.as<bf16>(), V, D, 2, 128, lm_head_q_, lm_head_s_, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    lm_head_ = nullptr;
    fprintf(stderr, "[ml5] quantized lm_head to INT8 (gs=128): %.1f MiB (saved %.1f MiB vs BF16)\n",
            (double)(q_bytes + s_bytes) / (1024.0 * 1024.0),
            (double)(host_lm.size() * 2 - (q_bytes + s_bytes)) / (1024.0 * 1024.0));
  } else {
    lm_head_ = upload_bf16_tensor(lm_name);
  }

  const int nb = (max_blocks > 0 && max_blocks < (int)cfg_.blocks.size())
                     ? max_blocks
                     : (int)cfg_.blocks.size();
  blocks_.resize(nb);
  for (int i = 0; i < nb; ++i) {
    auto& bw = blocks_[i];
    bw.spec = cfg_.blocks[i];
    const std::string apfx = "layers." + std::to_string(bw.spec.attn_sublayer);
    bw.attn_conn.read_logit = upload_f32_tensor(apfx + ".attention_connection.reader.read_logit");
    bw.attn_conn.write_logit = upload_f32_tensor(apfx + ".attention_connection.writer.write_logit");
    bw.attn_conn.retention_logit = upload_f32_tensor(apfx + ".attention_connection.writer.discount.retention_logit");
    bw.attn_norm = upload_bf16_tensor(apfx + ".attention_norm.weight");

    if (bw.spec.mixer == MixerKind::GDP) {
      bw.gdp.wqkv_gate = upload_stacked_linear({
          apfx + ".attention.wq",
          apfx + ".attention.wk",
          apfx + ".attention.wv",
          apfx + ".attention.wo_gate",
      });
      bw.gdp.w_decay_beta = upload_stacked_linear({
          apfx + ".attention.w_decay",
          apfx + ".attention.w_beta",
      });
      bw.gdp.wo = upload_linear(apfx + ".attention.wo", trunk_mxfp8_mode() < 2);
      // Stack q_conv1d, k_conv1d, v_conv1d -> [conv_dim, conv_kernel]
      std::vector<bf16> qc, kc, vc;
      tensor_to_bf16_host(ckpt_.get(apfx + ".attention.q_conv1d.weight"), qc);
      tensor_to_bf16_host(ckpt_.get(apfx + ".attention.k_conv1d.weight"), kc);
      tensor_to_bf16_host(ckpt_.get(apfx + ".attention.v_conv1d.weight"), vc);
      std::vector<bf16> conv_all;
      conv_all.reserve(qc.size() + kc.size() + vc.size());
      conv_all.insert(conv_all.end(), qc.begin(), qc.end());
      conv_all.insert(conv_all.end(), kc.begin(), kc.end());
      conv_all.insert(conv_all.end(), vc.begin(), vc.end());
      bw.gdp.conv1d = static_cast<bf16*>(alloc_dev(conv_all.size() * 2));
      CUDA_CHECK(cudaMemcpy(bw.gdp.conv1d, conv_all.data(), conv_all.size() * 2, cudaMemcpyHostToDevice));
      bw.gdp.A_log = upload_f32_tensor(apfx + ".attention.decay.A_log");
      bw.gdp.dt_bias = upload_f32_tensor(apfx + ".attention.decay.dt_bias");
      bw.gdp.o_norm = upload_bf16_tensor(apfx + ".attention.o_norm.weight");
    } else {
      load_dsa(apfx, bw.spec.has_indexer, bw.dsa);
    }

    if (bw.spec.ffn == FfnKind::Dense) {
      // Dense FFN sublayers reside at layers.<ffn_sublayer>.* (fallback to attn_sublayer if merged)
      const std::string fpfx = ckpt_.has("layers." + std::to_string(bw.spec.ffn_sublayer) + ".ffn_norm.weight")
                                   ? ("layers." + std::to_string(bw.spec.ffn_sublayer))
                                   : apfx;
      bw.ffn_conn.read_logit = upload_f32_tensor(fpfx + ".ffn_connection.reader.read_logit");
      bw.ffn_conn.write_logit = upload_f32_tensor(fpfx + ".ffn_connection.writer.write_logit");
      bw.ffn_conn.retention_logit = upload_f32_tensor(fpfx + ".ffn_connection.writer.discount.retention_logit");
      bw.ffn_norm = upload_bf16_tensor(fpfx + ".ffn_norm.weight");
      const std::string mlp_pfx = ckpt_.has(fpfx + ".ffn.ffn.w1.weight") ? (fpfx + ".ffn.ffn") : (fpfx + ".feed_forward");
      bw.dense_ffn.w1 = upload_linear(mlp_pfx + ".w1");
      bw.dense_ffn.w2 = upload_linear(mlp_pfx + ".w2");
    } else if (bw.spec.ffn == FfnKind::MoE) {
      // Consolidated checkpoints merge shortcut MoE into the preceding mixer sublayer index.
      const std::string mpfx = ckpt_.has(apfx + ".gate.weight")
                                   ? apfx
                                   : ("layers." + std::to_string(bw.spec.ffn_sublayer));
      bw.ffn_conn.read_logit = upload_f32_tensor(mpfx + ".ffn_connection.reader.read_logit");
      bw.ffn_conn.write_logit = upload_f32_tensor(mpfx + ".ffn_connection.writer.write_logit");
      bw.ffn_conn.retention_logit = upload_f32_tensor(mpfx + ".ffn_connection.writer.discount.retention_logit");
      bw.ffn_norm = upload_bf16_tensor(mpfx + ".ffn_norm.weight");
      load_moe_dense(mpfx, true, true, bw.moe);
    }
  }
  fprintf(stderr, "[ml5] loaded %d blocks (%d GDP, %d DSA, %d MoE), trunk_mxfp8=%d, dense VRAM %.2f GiB\n",
          nb, cfg_.n_gdp, cfg_.n_dsa, cfg_.n_moe, trunk_mxfp8_mode(),
          (double)vram_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

Ml5Model::~Ml5Model() = default;

void Ml5Model::load_mtp() {
  if (mtp_.loaded || !cfg_.has_mtp || !ckpt_.has("mtp_linear.weight")) return;
  mtp_.norm_e = upload_bf16_tensor("mtp_norm_e.weight");
  mtp_.norm_h = upload_bf16_tensor("mtp_norm_h.weight");
  mtp_.linear = upload_linear("mtp_linear");
  mtp_.final_norm = upload_bf16_tensor("mtp_norm.weight");
  const std::string pfx = "mtp_layers.0";
  mtp_.attn_norm = upload_bf16_tensor(pfx + ".attention_norm.weight");
  load_dsa(pfx, ckpt_.has(pfx + ".attention.indexer.wq_b.weight"), mtp_.dsa);
  mtp_.ffn_norm = upload_bf16_tensor(pfx + ".ffn_norm.weight");
  mtp_.is_moe = cfg_.mtp_is_moe && ckpt_.has(pfx + ".gate.weight");
  mtp_.has_shortcut = cfg_.mtp_shortcut_moe && ckpt_.has(pfx + ".shortcut_moe_pre_norm.weight");
  if (mtp_.is_moe) {
    load_moe_dense(pfx, false, mtp_.has_shortcut, mtp_.moe);
  } else {
    const std::string mlp_pfx = ckpt_.has(pfx + ".ffn.ffn.w1.weight") ? (pfx + ".ffn.ffn") : (pfx + ".feed_forward");
    mtp_.dense_ffn.w1 = upload_linear(mlp_pfx + ".w1");
    mtp_.dense_ffn.w2 = upload_linear(mlp_pfx + ".w2");
  }
  mtp_.loaded = true;
  fprintf(stderr, "[ml5] loaded sequential MTP layer (depth=%d, moe=%d, shortcut=%d)\n",
          cfg_.mtp_depth, (int)mtp_.is_moe, (int)mtp_.has_shortcut);
  build_draft_head();
}

void Ml5Model::build_draft_head() {
  if (draft_head_q_ || draft_head_q4_ || (!lm_head_ && !lm_head_q_)) return;
  if (getenv("HIVE_ML5_DRAFT_HEAD") && strcmp(getenv("HIVE_ML5_DRAFT_HEAD"), "0") == 0) return;
  const int V = cfg_.vocab_size;
  const int D = cfg_.dim;
  const bool use_q4 = draft_head_q4_enabled() && (D % 32 == 0);
  if (!use_q4 && !hive::qwen::fn_gemv8_ok(V, D, 128, 1)) return;

  int req_vocab = 65536;
  const char* dv = getenv("HIVE_ML5_DRAFT_VOCAB");
  if (dv && *dv) req_vocab = atoi(dv);

  std::vector<int32_t> ids;
  if (req_vocab > 0 && req_vocab < V) {
    ids.reserve((size_t)req_vocab + 5120);
    for (int i = 0; i < req_vocab; ++i) ids.push_back(i);

    // Scan tekken.json for all Hangul tokens (syllables U+AC00..D7A3 & Jamo U+1100..11FF, U+3130..318F)
    // beyond req_vocab so Korean drafting has ~100% Hangul vocabulary coverage at ~26% head size.
    std::ifstream tf(ckpt_dir_ + "/tekken.json");
    if (tf) {
      try {
        json tj = json::parse(tf);
        const int nspec = tj.contains("config") && tj["config"].is_object()
                              ? tj["config"].value("default_num_special_tokens", 1000)
                              : 1000;
        if (tj.contains("vocab") && tj["vocab"].is_array()) {
          for (const auto& item : tj["vocab"]) {
            const int rank = item.value("rank", -1);
            const int id = rank + nspec;
            if (rank < 0 || id < req_vocab || id >= V) continue;
            auto it = item.find("token_str");
            if (it == item.end() || !it->is_string()) continue;
            const std::string& s = it->get_ref<const std::string&>();
            bool has_hangul = false;
            for (size_t i = 0; i + 2 < s.size(); ++i) {
              const uint8_t b0 = static_cast<uint8_t>(s[i]);
              if ((b0 & 0xF0u) == 0xE0u) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                  const uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                                      ((uint32_t)(b1 & 0x3Fu) << 6) |
                                      (uint32_t)(b2 & 0x3Fu);
                  if ((cp >= 0xAC00u && cp <= 0xD7A3u) ||
                      (cp >= 0x1100u && cp <= 0x11FFu) ||
                      (cp >= 0x3130u && cp <= 0x318Fu)) {
                    has_hangul = true;
                    break;
                  }
                  i += 2;
                }
              }
            }
            if (has_hangul) ids.push_back(id);
          }
        }
      } catch (...) {
        // Fallback cleanly to [0..req_vocab) if tekken.json is unavailable or malformed.
      }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    // Pad to a multiple of 16 rows for optimal SM120 16-row Tensor Core tiling.
    int pad_id = req_vocab;
    while ((ids.size() & 15u) != 0 && (int)ids.size() < V) {
      while (pad_id < V && std::binary_search(ids.begin(), ids.end(), pad_id)) ++pad_id;
      if (pad_id >= V) break;
      ids.push_back(pad_id++);
      std::sort(ids.begin(), ids.end());
    }
  }

  const bool compact = !ids.empty() && (int)ids.size() < V;
  const int Vd = compact ? (int)ids.size() : V;
  const int ng = (D + 127) / 128;

  if (use_q4) {
    const int ng32 = D / 32;
    const size_t q4_bytes = (size_t)Vd * (size_t)(D / 2);
    const size_t s4_bytes = (size_t)Vd * (size_t)ng32 * sizeof(bf16);
    draft_head_q4_ = static_cast<uint8_t*>(alloc_dev(q4_bytes));
    draft_head_s4_ = static_cast<bf16*>(alloc_dev(s4_bytes));
    draft_vocab_n_ = Vd;
    DevBuf tmp_bf;
    const bf16* src_bf = nullptr;
    if (compact) {
      draft_vocab_ids_d_ = static_cast<int32_t*>(alloc_dev((size_t)Vd * sizeof(int32_t)));
      CUDA_CHECK(cudaMemcpy(draft_vocab_ids_d_, ids.data(), (size_t)Vd * sizeof(int32_t), cudaMemcpyHostToDevice));
      tmp_bf.alloc((size_t)Vd * D * sizeof(bf16));
      if (lm_head_q_) {
        DevBuf tmp_q, tmp_s;
        tmp_q.alloc((size_t)Vd * D);
        tmp_s.alloc((size_t)Vd * ng * sizeof(float));
        ml5_gather_rows_u8(lm_head_q_, draft_vocab_ids_d_, Vd, D, tmp_q.as<uint8_t>(), nullptr);
        ml5_gather_rows_f32(lm_head_s_, draft_vocab_ids_d_, Vd, ng, tmp_s.as<float>(), nullptr);
        hive::qwen::fn_dequant8(tmp_q.as<uint8_t>(), tmp_s.as<float>(), 2, 128, Vd, D, tmp_bf.as<bf16>(), nullptr);
      } else {
        ml5_gather_rows_bf16(lm_head_, draft_vocab_ids_d_, Vd, D, tmp_bf.as<bf16>(), nullptr);
      }
      src_bf = tmp_bf.as<bf16>();
    } else {
      draft_vocab_ids_d_ = nullptr;
      if (lm_head_q_) {
        tmp_bf.alloc((size_t)Vd * D * sizeof(bf16));
        hive::qwen::fn_dequant8(lm_head_q_, lm_head_s_, 2, 128, Vd, D, tmp_bf.as<bf16>(), nullptr);
        src_bf = tmp_bf.as<bf16>();
      } else {
        src_bf = lm_head_;
      }
    }
    ml5_quant_fp4_head(src_bf, Vd, D, draft_head_q4_, draft_head_s4_, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    fprintf(stderr, "[ml5] built 4-bit E2M1 draft head (gs=32): %d / %d tokens (%.1f MiB, verify head: %s)\n",
            Vd, V, (double)(q4_bytes + s4_bytes) / (1024.0 * 1024.0),
            lm_head_q_ ? "INT8 gs=128" : "full BF16");
    return;
  }

  const size_t q_bytes = (size_t)Vd * D;
  const size_t s_bytes = (size_t)Vd * ng * sizeof(float);

  if (!compact && lm_head_q_) {
    draft_head_q_ = lm_head_q_;
    draft_head_s_ = lm_head_s_;
    draft_vocab_ids_d_ = nullptr;
    draft_vocab_n_ = V;
    fprintf(stderr, "[ml5] draft head aliases full INT8 lm_head: %d tokens (0 extra MiB)\n", V);
    return;
  }

  draft_head_q_ = static_cast<uint8_t*>(alloc_dev(q_bytes));
  draft_head_s_ = static_cast<float*>(alloc_dev(s_bytes));
  draft_vocab_n_ = Vd;

  if (compact) {
    draft_vocab_ids_d_ = static_cast<int32_t*>(alloc_dev((size_t)Vd * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(draft_vocab_ids_d_, ids.data(), (size_t)Vd * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (lm_head_q_) {
      ml5_gather_rows_u8(lm_head_q_, draft_vocab_ids_d_, Vd, D, draft_head_q_, nullptr);
      ml5_gather_rows_f32(lm_head_s_, draft_vocab_ids_d_, Vd, ng, draft_head_s_, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
    } else {
      DevBuf tmp;
      tmp.alloc((size_t)Vd * D * sizeof(bf16));
      ml5_gather_rows_bf16(lm_head_, draft_vocab_ids_d_, Vd, D, tmp.as<bf16>(), nullptr);
      hive::qwen::fn_quant8(tmp.as<bf16>(), Vd, D, 2, 128, draft_head_q_, draft_head_s_, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  } else {
    draft_vocab_ids_d_ = nullptr;
    hive::qwen::fn_quant8(lm_head_, Vd, D, 2, 128, draft_head_q_, draft_head_s_, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  fprintf(stderr, "[ml5] built INT8 draft head: %d / %d tokens (%.1f MiB, verify head: %s)\n",
          Vd, V, (double)(q_bytes + s_bytes) / (1024.0 * 1024.0),
          lm_head_q_ ? "INT8 gs=128" : "full BF16");
}

}  // namespace hive::ml5
