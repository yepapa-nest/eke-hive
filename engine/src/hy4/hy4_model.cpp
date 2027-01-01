// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Tencent Hy4 Flash (`hy_v4_flash`) configuration parser and dense/engram/dfly weight loader.
#include "hive/hy4/hy4_model.h"
#include "hive/hy4/hy4_kernels.h"

#include <numa.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "nlohmann/json.hpp"

namespace hive::hy4 {

using json = nlohmann::json;

namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void append_tensor_bf16(const TensorInfo& t, std::vector<bf16>& dst) {
  const size_t n = static_cast<size_t>(t.numel());
  const size_t base = dst.size();
  dst.resize(base + n);
  if (t.dtype == "BF16") {
    std::memcpy(dst.data() + base, t.data, t.nbytes);
  } else if (t.dtype == "F32") {
    for (size_t i = 0; i < n; ++i) {
      float v = 0.f;
      std::memcpy(&v, t.data + i * sizeof(float), sizeof(float));
      dst[base + i] = f2bf(v);
    }
  } else {
    throw std::runtime_error("hy4: expected BF16 or F32 tensor: " + t.name + " (" + t.dtype + ")");
  }
}

DevBuf upload_bf16_vec(const std::vector<bf16>& v) {
  DevBuf b(v.size() * sizeof(bf16));
  if (!v.empty()) {
    CUDA_CHECK(cudaMemcpy(b.p, v.data(), b.n, cudaMemcpyHostToDevice));
  }
  return b;
}

}  // namespace

Hy4Config Hy4Config::load(const std::string& ckpt_dir) {
  std::ifstream f(ckpt_dir + "/config.json");
  if (!f) throw std::runtime_error("hy4: cannot open config.json in " + ckpt_dir);
  const json all = json::parse(f);
  const json& t = all.contains("text_config") && all["text_config"].is_object() ? all["text_config"] : all;

  Hy4Config c;
  auto gi = [](const json& obj, const char* k, int& v) {
    if (obj.contains(k) && obj[k].is_number()) v = obj[k].get<int>();
  };
  auto gi64 = [](const json& obj, const char* k, int64_t& v) {
    if (obj.contains(k) && obj[k].is_number()) v = obj[k].get<int64_t>();
  };
  auto gf = [](const json& obj, const char* k, float& v) {
    if (obj.contains(k) && obj[k].is_number()) v = obj[k].get<float>();
  };
  auto gb = [](const json& obj, const char* k, bool& v) {
    if (obj.contains(k) && obj[k].is_boolean()) v = obj[k].get<bool>();
  };

  // Core text configuration
  gi(t, "vocab_size", c.vocab);
  gi(t, "hidden_size", c.hidden);
  gi(t, "num_hidden_layers", c.n_layers);
  gi(t, "hc_mult", c.hc_mult);
  gf(t, "hc_eps", c.hc_eps);
  gf(t, "hc_magnitude", c.hc_magnitude);
  gf(t, "rms_norm_eps", c.rms_eps);

  // Attention (Gated MLA: sparse + SWA)
  gi(t, "q_lora_rank", c.q_lora);
  gi(t, "kv_lora_rank", c.kv_lora);
  gi(t, "qk_nope_head_dim", c.qk_nope);
  gi(t, "qk_rope_head_dim", c.qk_rope);
  gi(t, "qk_head_dim", c.qk_head);
  gi(t, "v_head_dim", c.v_head);
  gi(t, "num_attention_heads", c.sparse_heads);
  gi(t, "swa_num_attention_heads", c.swa_heads);
  gi(t, "sliding_window", c.sliding_window);

  if (t.contains("rope_parameters") && t["rope_parameters"].is_object()) {
    const json& rp = t["rope_parameters"];
    if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
      const json& sa = rp["sliding_attention"];
      gf(sa, "rope_theta", c.swa_rope_theta);
      if (sa.contains("mrope_section") && sa["mrope_section"].is_array() && sa["mrope_section"].size() == 3) {
        for (int i = 0; i < 3; ++i) c.mrope_section[i] = sa["mrope_section"][i].get<int>();
      }
    }
    const char* sparse_key = rp.contains("deepseek_sparse_attention") ? "deepseek_sparse_attention"
                             : rp.contains("indexed_attention")       ? "indexed_attention"
                                                                      : nullptr;
    if (sparse_key && rp[sparse_key].is_object()) {
      const json& ds = rp[sparse_key];
      gf(ds, "rope_theta", c.sparse_rope_theta);
      if (ds.contains("mrope_section") && ds["mrope_section"].is_array() && ds["mrope_section"].size() == 3) {
        for (int i = 0; i < 3; ++i) c.mrope_section[i] = ds["mrope_section"][i].get<int>();
      }
    }
  }

  // Compressed Indexer
  gi(t, "compressed_indexer_compress_ratio", c.index_kpool);
  gi(t, "index_n_heads", c.index_heads);
  gi(t, "compressed_indexer_num_attention_heads", c.index_heads);
  gi(t, "index_head_dim", c.index_dim);
  gi(t, "compressed_indexer_head_dim", c.index_dim);
  gi(t, "index_topk", c.index_topk);
  gi(t, "compressed_indexer_candidate_topk", c.index_topk);
  gi(t, "compressed_indexer_group_topk", c.index_group_topk);

  // MLP / LatentMoE
  gi(t, "intermediate_size", c.dense_inter);
  gi(t, "routed_expert_hidden_size", c.moe_hidden);
  gi(t, "moe_intermediate_size", c.moe_inter);
  gi(t, "num_local_experts", c.n_routed);
  gi(t, "n_routed_experts", c.n_routed);
  gi(t, "num_experts_per_tok", c.n_act);
  gf(t, "routed_scaling_factor", c.routed_scaling);
  gf(t, "swiglu_limit", c.swiglu_limit);

  // Engram
  gi(t, "engram_max_ngram_size", c.engram_max_ngram);
  gi(t, "engram_n_head_per_ngram", c.engram_n_head_per_ngram);
  gi(t, "engram_n_embed_per_ngram", c.engram_n_embed_per_ngram);
  c.engram_head_dim = c.engram_n_embed_per_ngram / std::max(1, c.engram_n_head_per_ngram);
  c.engram_size = (c.engram_max_ngram - 1) * c.engram_n_embed_per_ngram;
  gi(t, "pad_token_id", c.engram_pad_id);
  gi(t, "engram_pad_id", c.engram_pad_id);
  gi64(t, "engram_seed", c.engram_seed);
  gb(t, "engram_fp8_embedding", c.engram_fp8_embedding);

  // Detect native compressed-tensors INT4 MoE (Hy4.1-flash-INT4)
  if (all.contains("quantization_config") && all["quantization_config"].is_object()) {
    const json& qc = all["quantization_config"];
    if (qc.contains("config_groups") && qc["config_groups"].is_object()) {
      const json& cg = qc["config_groups"];
      if (cg.contains("moe_int4") && cg["moe_int4"].is_object()) {
        c.experts_is_int4 = true;
      } else {
        for (auto it = cg.begin(); it != cg.end(); ++it) {
          if (!it.value().is_object()) continue;
          const json& w = it.value().contains("weights") ? it.value()["weights"] : json();
          if (w.is_object() && w.value("num_bits", 0) == 4 && w.value("type", "") == "int" &&
              it.value().contains("targets") && it.value()["targets"].is_array()) {
            for (const auto& tg : it.value()["targets"]) {
              if (tg.is_string() && tg.get<std::string>().find("experts") != std::string::npos) {
                c.experts_is_int4 = true;
              }
            }
          }
        }
      }
    }
  }

  if (t.contains("engram_layer_ids") && t["engram_layer_ids"].is_array()) {
    c.engram_layer_ids = t["engram_layer_ids"].get<std::vector<int>>();
  }
  if (!c.engram_layer_ids.empty()) {
    HIVE_CHECK(t.contains("engram_layer_head_vocab_sizes") && t["engram_layer_head_vocab_sizes"].is_object(),
               "hy4: engram_layer_head_vocab_sizes missing");
    const json& vs = t["engram_layer_head_vocab_sizes"];
    c.engram_primes.resize(c.engram_layer_ids.size());
    for (size_t ei = 0; ei < c.engram_layer_ids.size(); ++ei) {
      const std::string key = std::to_string(c.engram_layer_ids[ei]);
      HIVE_CHECK(vs.contains(key) && vs[key].is_array(), "hy4: missing engram primes for layer " + key);
      int idx = 0;
      for (const auto& order : vs[key]) {
        HIVE_CHECK(order.is_array(), "hy4: expected 2D engram prime array for layer " + key);
        for (const auto& p : order) {
          HIVE_CHECK(idx < 16, "hy4: too many engram primes for layer " + key);
          c.engram_primes[ei][idx++] = p.get<int64_t>();
        }
      }
      HIVE_CHECK(idx == 16, "hy4: expected 16 engram primes for layer " + key);
    }
  }

  // Multimodal token IDs (top-level)
  gi(all, "image_start_token_id", c.image_start_id);
  gi(all, "image_end_token_id", c.image_end_id);
  gi(all, "image_token_id", c.image_token_id);
  gi(all, "image_newline_token_id", c.image_newline_id);
  gi(all, "video_token_id", c.video_token_id);

  // Vision encoder config
  if (all.contains("vision_config") && all["vision_config"].is_object()) {
    const json& v = all["vision_config"];
    gi(v, "num_hidden_layers", c.vit_layers);
    gi(v, "hidden_size", c.vit_hidden);
    gi(v, "num_attention_heads", c.vit_heads);
    gi(v, "intermediate_size", c.vit_inter);
    gi(v, "patch_size", c.vit_patch);
    gi(v, "spatial_merge_size", c.vit_merge);
    gi(v, "max_image_size", c.vit_max_image_size);
    gf(v, "rope_2d_theta", c.vit_rope_theta);
    gf(v, "rms_norm_eps", c.vit_eps);
  }

  // DFly2 / DFly2.1 speculative drafter config (top-level, fallback text_config)
  auto gi_top = [&](const char* k, int& v) {
    gi(t, k, v);
    gi(all, k, v);
  };
  auto gb_top = [&](const char* k, bool& v) {
    gb(t, k, v);
    gb(all, k, v);
  };
  gi_top("dfly_num_hidden_layers", c.dfly_layers);
  gi_top("dfly_block_size", c.dfly_block_size);
  gi_top("dfly_mask_token_id", c.dfly_mask_token_id);
  gi_top("dfly_intermediate_size", c.dfly_inter);
  gi_top("hidden_correction_intermediate_size", c.dfly_hc_inter);
  gi_top("dfly_hidden_correction_intermediate_size", c.dfly_hc_inter);
  gi_top("dfly_target_index_topk", c.dfly_target_topk);
  gb_top("dfly_use_mtp_fuse012", c.dfly_fuse012);
  if (all.contains("dfly_mtp_fusion") && all["dfly_mtp_fusion"].is_string()) {
    c.dfly_fuse012 = (all["dfly_mtp_fusion"].get<std::string>() == "fuse012");
  }
  gb_top("dfly_sample_from_anchor", c.dfly_sample_from_anchor);
  gb_top("dfly_has_own_lm_head", c.dfly_has_own_lm_head);
  gb_top("dfly_enable_logit_correction", c.dfly_enable_logit_correction);
  c.dfly_enable_hidden_correction = !c.dfly_enable_logit_correction;
  gb_top("dfly_enable_hidden_correction", c.dfly_enable_hidden_correction);
  gi_top("dfly_logit_correction_intermediate_size", c.dfly_lc_inter);
  gi_top("dfly_logit_correction_rank", c.dfly_lc_rank);
  gi_top("dfly_logit_correction_num_slots", c.dfly_lc_num_slots);
  gb_top("dfly_enable_confidence_head", c.dfly_enable_confidence_head);
  gb_top("dfly_confidence_head_with_lc", c.dfly_confidence_head_with_lc);
  if (all.contains("dfly_target_kv_layers") && all["dfly_target_kv_layers"].is_array()) {
    c.dfly_target_layers = all["dfly_target_kv_layers"].get<std::vector<int>>();
  } else if (all.contains("dfly_target_index_layer") && all["dfly_target_index_layer"].is_array()) {
    c.dfly_target_layers = all["dfly_target_index_layer"].get<std::vector<int>>();
  }

  // Per-layer maps
  c.is_swa.assign(c.n_layers, 0);
  if (t.contains("layer_types") && t["layer_types"].is_array() && (int)t["layer_types"].size() >= c.n_layers) {
    for (int l = 0; l < c.n_layers; ++l) {
      const std::string lt = t["layer_types"][l].get<std::string>();
      if (lt == "sliding_attention") {
        c.is_swa[l] = 1;
      } else if (lt == "deepseek_sparse_attention" || lt == "indexed_attention" || lt == "full_attention") {
        c.is_swa[l] = 0;
      } else {
        throw std::runtime_error("hy4: unknown layer_type at layer " + std::to_string(l) + ": " + lt);
      }
    }
  } else if (t.contains("swa_pattern") && t["swa_pattern"].is_array() && (int)t["swa_pattern"].size() >= c.n_layers) {
    for (int l = 0; l < c.n_layers; ++l) c.is_swa[l] = t["swa_pattern"][l].get<int>() ? 1 : 0;
  }

  c.is_moe.assign(c.n_layers, 0);
  if (t.contains("mlp_layer_types") && t["mlp_layer_types"].is_array() && (int)t["mlp_layer_types"].size() >= c.n_layers) {
    for (int l = 0; l < c.n_layers; ++l) {
      const std::string mt = t["mlp_layer_types"][l].get<std::string>();
      c.is_moe[l] = (mt == "sparse") ? 1 : 0;
    }
  } else {
    int first_dense = 1;
    gi(t, "first_k_dense_replace", first_dense);
    for (int l = first_dense; l < c.n_layers; ++l) c.is_moe[l] = 1;
  }

  c.sparse_idx.assign(c.n_layers, -1);
  c.swa_idx.assign(c.n_layers, -1);
  c.moe_idx.assign(c.n_layers, -1);
  c.engram_idx.assign(c.n_layers, -1);
  c.n_sparse = 0;
  c.n_swa = 0;
  c.n_moe = 0;
  for (int l = 0; l < c.n_layers; ++l) {
    if (c.is_swa[l]) {
      c.swa_idx[l] = c.n_swa++;
    } else {
      c.sparse_idx[l] = c.n_sparse++;
    }
    if (c.is_moe[l]) {
      c.moe_idx[l] = c.n_moe++;
    }
  }
  for (size_t ei = 0; ei < c.engram_layer_ids.size(); ++ei) {
    const int l = c.engram_layer_ids[ei] - 1;  // 1-based -> 0-based
    HIVE_CHECK(l >= 0 && l < c.n_layers, "hy4: engram_layer_id out of range");
    c.engram_idx[l] = static_cast<int>(ei);
  }

  HIVE_CHECK(c.hc_mult == 4, "hy4: hc_mult must be 4");
  HIVE_CHECK(c.qk_head == c.qk_nope + c.qk_rope, "hy4: qk_head must equal qk_nope + qk_rope");
  return c;
}

// ---- Hy4EngramLayerWeights lifecycle --------------------------------------------------------------------

Hy4EngramLayerWeights::~Hy4EngramLayerWeights() {
  if (host_table) {
    if (host_pinned) {
      (void)cudaHostUnregister(host_table);
      host_pinned = false;
      host_table_dev = nullptr;
    }
    if (numa_interleaved) {
      numa_free(host_table, host_bytes);
    } else {
      std::free(host_table);
    }
    host_table = nullptr;
    host_bytes = 0;
    total_rows = 0;
    numa_interleaved = false;
  }
}

Hy4EngramLayerWeights::Hy4EngramLayerWeights(Hy4EngramLayerWeights&& o) noexcept
    : layer_idx(o.layer_idx),
      hash(std::move(o.hash)),
      host_table(o.host_table),
      host_table_dev(o.host_table_dev),
      host_bytes(o.host_bytes),
      total_rows(o.total_rows),
      numa_interleaved(o.numa_interleaved),
      host_pinned(o.host_pinned),
      token_map_d(std::move(o.token_map_d)),
      primes_d(std::move(o.primes_d)),
      offsets_d(std::move(o.offsets_d)),
      mults_d(std::move(o.mults_d)),
      per_head_norms(std::move(o.per_head_norms)),
      value_proj_w(std::move(o.value_proj_w)),
      value_proj_b(std::move(o.value_proj_b)),
      key_proj_w(std::move(o.key_proj_w)),
      key_proj_b(std::move(o.key_proj_b)),
      norm_key(std::move(o.norm_key)),
      norm_query(std::move(o.norm_query)),
      pre_gamma(std::move(o.pre_gamma)),
      hc_scales(std::move(o.hc_scales)) {
  o.layer_idx = -1;
  o.host_table = nullptr;
  o.host_table_dev = nullptr;
  o.host_bytes = 0;
  o.total_rows = 0;
  o.numa_interleaved = false;
  o.host_pinned = false;
}

Hy4EngramLayerWeights& Hy4EngramLayerWeights::operator=(Hy4EngramLayerWeights&& o) noexcept {
  if (this == &o) return *this;
  if (host_table) {
    if (host_pinned) {
      (void)cudaHostUnregister(host_table);
    }
    if (numa_interleaved) {
      numa_free(host_table, host_bytes);
    } else {
      std::free(host_table);
    }
  }
  layer_idx = o.layer_idx;
  hash = std::move(o.hash);
  host_table = o.host_table;
  host_table_dev = o.host_table_dev;
  host_bytes = o.host_bytes;
  total_rows = o.total_rows;
  numa_interleaved = o.numa_interleaved;
  host_pinned = o.host_pinned;
  token_map_d = std::move(o.token_map_d);
  primes_d = std::move(o.primes_d);
  offsets_d = std::move(o.offsets_d);
  mults_d = std::move(o.mults_d);
  per_head_norms = std::move(o.per_head_norms);
  value_proj_w = std::move(o.value_proj_w);
  value_proj_b = std::move(o.value_proj_b);
  key_proj_w = std::move(o.key_proj_w);
  key_proj_b = std::move(o.key_proj_b);
  norm_key = std::move(o.norm_key);
  norm_query = std::move(o.norm_query);
  pre_gamma = std::move(o.pre_gamma);
  hc_scales = std::move(o.hc_scales);
  o.layer_idx = -1;
  o.host_table = nullptr;
  o.host_table_dev = nullptr;
  o.host_bytes = 0;
  o.total_rows = 0;
  o.numa_interleaved = false;
  o.host_pinned = false;
  return *this;
}

// ---- Hy4Model loaders -----------------------------------------------------------------------------------

DevBuf Hy4Model::load_bf16_dev(const std::string& name) {
  const TensorInfo& t = ckpt_->get(name);
  if (t.dtype == "BF16") {
    DevBuf b(t.nbytes);
    CUDA_CHECK(cudaMemcpy(b.p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    return b;
  }
  if (t.dtype == "F32") {
    const size_t n = static_cast<size_t>(t.numel());
    std::vector<bf16> h(n);
    for (size_t i = 0; i < n; ++i) {
      float v = 0.f;
      std::memcpy(&v, t.data + i * sizeof(float), sizeof(float));
      h[i] = f2bf(v);
    }
    DevBuf b(n * sizeof(bf16));
    CUDA_CHECK(cudaMemcpy(b.p, h.data(), b.n, cudaMemcpyHostToDevice));
    return b;
  }
  throw std::runtime_error("hy4: load_bf16_dev expected BF16 or F32 for " + name + " (" + t.dtype + ")");
}

DevBuf Hy4Model::load_f32_dev(const std::string& name) {
  const TensorInfo& t = ckpt_->get(name);
  if (t.dtype == "F32") {
    DevBuf b(t.nbytes);
    CUDA_CHECK(cudaMemcpy(b.p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    return b;
  }
  if (t.dtype == "BF16") {
    const size_t n = static_cast<size_t>(t.numel());
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) {
      bf16 v;
      std::memcpy(&v, t.data + i * sizeof(bf16), sizeof(bf16));
      h[i] = bf2f(v);
    }
    DevBuf b(n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(b.p, h.data(), b.n, cudaMemcpyHostToDevice));
    return b;
  }
  throw std::runtime_error("hy4: load_f32_dev expected F32 or BF16 for " + name + " (" + t.dtype + ")");
}

Hy4Linear Hy4Model::load_linear_dev(const std::string& weight_name, bool quant_fp8) {
  const TensorInfo& t = ckpt_->get(weight_name);
  HIVE_CHECK(t.shape.size() == 2, "hy4: load_linear_dev expected 2D matrix: " + weight_name);
  Hy4Linear lin;
  lin.N = static_cast<int>(t.shape[0]);
  lin.K = static_cast<int>(t.shape[1]);
  if (t.dtype == "F8_E4M3") {
    lin.is_fp8 = true;
    lin.w_buf.alloc(t.nbytes);
    CUDA_CHECK(cudaMemcpy(lin.w_buf.p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    std::string sc_name = weight_name + "_scale_inv";
    if (!ckpt_->has(sc_name)) sc_name = weight_name + "_scale";
    const TensorInfo& ts = ckpt_->get(sc_name);
    HIVE_CHECK(ts.shape.size() == 2 && ts.shape[0] == (lin.N + 127) / 128 && ts.shape[1] == (lin.K + 127) / 128,
               "hy4: FP8 scale shape mismatch for " + sc_name);
    lin.s_buf = load_f32_dev(sc_name);
  } else if (quant_fp8 && (lin.K % 16 == 0)) {
    DevBuf tmp = load_bf16_dev(weight_name);
    const size_t nb = static_cast<size_t>((lin.N + 127) / 128);
    const size_t kb = static_cast<size_t>((lin.K + 127) / 128);
    lin.is_fp8 = true;
    lin.w_buf.alloc(static_cast<size_t>(lin.N) * static_cast<size_t>(lin.K));
    lin.s_buf.alloc(nb * kb * sizeof(float));
    hy4_quant_bf16_to_fp8_b128(tmp.as<bf16>(), lin.N, lin.K, lin.w_buf.as<uint8_t>(), lin.s_buf.as<float>(), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    lin.is_fp8 = false;
    lin.w_buf = load_bf16_dev(weight_name);
  }
  return lin;
}

Hy4Int4Linear Hy4Model::load_int4_linear_dev(const std::string& prefix) {
  const TensorInfo& tq = ckpt_->get(prefix + ".weight_packed");
  const TensorInfo& ts = ckpt_->get(prefix + ".weight_scale");
  HIVE_CHECK(tq.dtype == "I32" && tq.shape.size() == 2, "hy4: INT4 weight_packed expected 2D I32: " + prefix);
  Hy4Int4Linear lin;
  lin.N = static_cast<int>(tq.shape[0]);
  lin.K = static_cast<int>(tq.shape[1]) * 8;
  HIVE_CHECK(lin.K % 128 == 0 && ts.shape.size() == 2 && ts.shape[0] == lin.N && ts.shape[1] == lin.K / 128,
             "hy4: INT4 weight_scale shape mismatch for " + prefix);
  lin.q_buf.alloc(tq.nbytes);
  CUDA_CHECK(cudaMemcpy(lin.q_buf.p, tq.data, tq.nbytes, cudaMemcpyHostToDevice));
  lin.s_buf = load_bf16_dev(prefix + ".weight_scale");
  return lin;
}

void Hy4Model::load_attn(const std::string& prefix, bool is_swa, int n_heads, bool has_indexer, Hy4AttnWeights& dst, bool quant_fp8) {
  dst.is_swa = is_swa;
  dst.n_heads = n_heads;
  dst.q_a = load_linear_dev(prefix + ".q_a_proj.weight", quant_fp8);
  dst.q_a_norm = load_bf16_dev(prefix + ".q_a_layernorm.weight");
  dst.q_b = load_linear_dev(prefix + ".q_b_proj.weight");
  dst.kv_a = load_linear_dev(prefix + ".kv_a_proj_with_mqa.weight", quant_fp8);
  dst.kv_a_norm = load_bf16_dev(prefix + ".kv_a_layernorm.weight");

  // Split kv_b_proj.weight [n_heads * (qk_nope + v_head), kv_lora] on host into:
  //   w_uk [n_heads, qk_nope, kv_lora] and w_uv [n_heads, v_head, kv_lora].
  {
    const std::string kvb_name = prefix + ".kv_b_proj.weight";
    const TensorInfo& kvb = ckpt_->get(kvb_name);
    const int nope = cfg_.qk_nope;
    const int vd = cfg_.v_head;
    const int kvl = cfg_.kv_lora;
    HIVE_CHECK(kvb.shape.size() == 2 && kvb.shape[0] == static_cast<int64_t>(n_heads) * (nope + vd) &&
                   kvb.shape[1] == kvl,
               "hy4: kv_b_proj shape mismatch: " + kvb_name);
    std::vector<bf16> full_bf16;
    const bf16* src = nullptr;
    if (kvb.dtype == "BF16") {
      src = reinterpret_cast<const bf16*>(kvb.data);
    } else if (kvb.dtype == "F32") {
      append_tensor_bf16(kvb, full_bf16);
      src = full_bf16.data();
    } else {
      throw std::runtime_error("hy4: kv_b_proj expected BF16 or F32: " + kvb_name + " (" + kvb.dtype + ")");
    }
    std::vector<bf16> h_uk(static_cast<size_t>(n_heads) * nope * kvl);
    std::vector<bf16> h_uv(static_cast<size_t>(n_heads) * vd * kvl);
    const size_t head_stride = static_cast<size_t>(nope + vd) * kvl;
    const size_t uk_elems = static_cast<size_t>(nope) * kvl;
    const size_t uv_elems = static_cast<size_t>(vd) * kvl;
    for (int h = 0; h < n_heads; ++h) {
      const bf16* hs = src + static_cast<size_t>(h) * head_stride;
      std::memcpy(h_uk.data() + static_cast<size_t>(h) * uk_elems, hs, uk_elems * sizeof(bf16));
      std::memcpy(h_uv.data() + static_cast<size_t>(h) * uv_elems, hs + uk_elems, uv_elems * sizeof(bf16));
    }
    dst.w_uk = upload_bf16_vec(h_uk);
    dst.w_uv = upload_bf16_vec(h_uv);
  }

  dst.linear_gate = load_linear_dev(prefix + ".linear_gate.weight");
  dst.o_proj = load_linear_dev(prefix + ".o_proj.weight");
  if (ckpt_->has(prefix + ".post_proj_norm.weight")) {
    dst.post_proj_norm = load_bf16_dev(prefix + ".post_proj_norm.weight");
  }
  dst.sinks = load_f32_dev(prefix + ".learnable_sink_param");

  if (has_indexer) {
    dst.indexer = std::make_unique<Hy4IndexerWeights>();
    const std::string ip = prefix + ".compressed_indexer.";
    dst.indexer->q_proj = load_bf16_dev(ip + "query_projection.weight");
    dst.indexer->head_w_proj = load_bf16_dev(ip + "head_weight_projection.weight");
    dst.indexer->tok_k_proj = load_bf16_dev(ip + "token_key_projection.weight");
    dst.indexer->tok_k_norm = load_bf16_dev(ip + "token_key_norm.weight");
    dst.indexer->kv_proj = load_f32_dev(ip + "key_value_projection.weight");
    dst.indexer->kg_proj = load_f32_dev(ip + "key_gate_projection.weight");
    dst.indexer->ape = load_f32_dev(ip + "intra_group_ape");
    dst.indexer->key_norm = load_f32_dev(ip + "key_norm.weight");
  }
}

void Hy4Model::load_engrams(int load_threads) {
  engrams_.clear();
  engrams_.resize(cfg_.engram_layer_ids.size());
  const int n_thr = std::max(1, load_threads);
  const char* numa_env = getenv("HIVE_HY4_NUMA");
  const bool use_numa = !(numa_env && std::string(numa_env) == "local") && numa_available() >= 0;

  const char* pin_env = getenv("HIVE_HY4_ENGRAM_PIN");
  const bool want_pin = !(pin_env && std::strcmp(pin_env, "0") == 0);
  const char* pin_par_env = getenv("HIVE_HY4_ENGRAM_PIN_PAR");
  const bool want_pin_par = want_pin && !(pin_par_env && std::strcmp(pin_par_env, "0") == 0);
  int cur_dev = 0;
  if (want_pin_par) CUDA_CHECK(cudaGetDevice(&cur_dev));
  std::thread pin_thr;
  struct PinJoinGuard {
    std::thread& t;
    ~PinJoinGuard() {
      if (t.joinable()) t.join();
    }
  } pin_guard{pin_thr};
  int prev_pin_ei = -1;
  cudaError_t prev_pin_err = cudaSuccess;
  auto finish_prev_pin = [&]() {
    if (pin_thr.joinable()) pin_thr.join();
    if (prev_pin_ei < 0) return;
    Hy4EngramLayerWeights& pew = engrams_[prev_pin_ei];
    const int pl = pew.layer_idx;
    if (prev_pin_err == cudaSuccess) {
      void* dev_p = nullptr;
      if (cudaHostGetDevicePointer(&dev_p, pew.host_table, 0) == cudaSuccess && dev_p) {
        pew.host_pinned = true;
        pew.host_table_dev = static_cast<const bf16*>(dev_p);
      } else {
        (void)cudaHostUnregister(pew.host_table);
        (void)cudaGetLastError();
      }
    } else {
      fprintf(stderr, "[hy4] warning: cudaHostRegister(%.2f GiB) for engram layer %d failed (%s); falling back to host gather\n",
              pew.host_bytes / 1073741824.0, pl, cudaGetErrorString(prev_pin_err));
      (void)cudaGetLastError();
    }
    prev_pin_ei = -1;
    prev_pin_err = cudaSuccess;
  };

  for (size_t ei = 0; ei < cfg_.engram_layer_ids.size(); ++ei) {
    const double t0 = now_ms();
    const int layer_id = cfg_.engram_layer_ids[ei];  // 1-based: 2, 12, 22, 32
    const int l = layer_id - 1;                      // 0-based: 1, 11, 21, 31
    const std::string ep = "model.layers." + std::to_string(l) + ".engram_layer";
    Hy4EngramLayerWeights& ew = engrams_[ei];
    ew.layer_idx = l;

    // 1. Hash spec + frozen lookup table
    ew.hash.layer_id = layer_id;
    ew.hash.pad_id = cfg_.engram_pad_id;
    ew.hash.image_token_id = cfg_.image_token_id;
    ew.hash.video_token_id = cfg_.video_token_id;
    ew.hash.n_head_per_ngram = cfg_.engram_n_head_per_ngram;
    ew.hash.head_dim = cfg_.engram_head_dim;
    ew.hash.primes = cfg_.engram_primes[ei];
    ew.hash.offsets[0] = 0;
    for (int i = 1; i < 16; ++i) {
      ew.hash.offsets[i] = ew.hash.offsets[i - 1] + ew.hash.primes[i - 1];
    }

    const TensorInfo& lt = ckpt_->get(ep + ".lookup_table");
    HIVE_CHECK(lt.shape.size() == 1 && lt.numel() > 0 && lt.numel() <= cfg_.vocab,
               "hy4: invalid engram lookup_table shape for layer " + std::to_string(l));
    const size_t lt_n = static_cast<size_t>(lt.numel());
    ew.hash.token_map.resize(static_cast<size_t>(cfg_.vocab));
    int64_t max_id = 0;
    if (lt.dtype == "I32") {
      for (size_t i = 0; i < lt_n; ++i) {
        int32_t v = 0;
        std::memcpy(&v, lt.data + i * sizeof(int32_t), sizeof(int32_t));
        ew.hash.token_map[i] = v;
        if (v > max_id) max_id = v;
      }
    } else if (lt.dtype == "I64") {
      for (size_t i = 0; i < lt_n; ++i) {
        int64_t v = 0;
        std::memcpy(&v, lt.data + i * sizeof(int64_t), sizeof(int64_t));
        ew.hash.token_map[i] = static_cast<int32_t>(v);
        if (v > max_id) max_id = v;
      }
    } else {
      throw std::runtime_error("hy4: lookup_table expected I32 or I64 (got " + lt.dtype + ")");
    }
    HIVE_CHECK(cfg_.engram_pad_id >= 0 && static_cast<size_t>(cfg_.engram_pad_id) < lt_n,
               "hy4: engram_pad_id out of lookup_table range");
    const int32_t pad_mapped = ew.hash.token_map[cfg_.engram_pad_id];
    for (size_t i = lt_n; i < static_cast<size_t>(cfg_.vocab); ++i) {
      ew.hash.token_map[i] = pad_mapped;
    }
    const int64_t compressed_vocab_size = max_id + 1;
    ew.hash.multipliers = draw_engram_multipliers(cfg_.engram_seed, layer_id, compressed_vocab_size);

    // 2. Host embedding table (NUMA-interleaved; pinned & UVA-mapped by default when HIVE_HY4_ENGRAM_PIN != 0)
    const std::string emb_name = ep + ".multi_head_embedding.embedding.weight";
    SafetensorsFile& sf = ckpt_->shard_for(emb_name);
    sf.advise_sequential();
    const TensorInfo& emb = ckpt_->get(emb_name);
    HIVE_CHECK(emb.dtype == "BF16" && emb.shape.size() == 2 && emb.shape[1] == cfg_.engram_head_dim,
               "hy4: engram embedding shape/dtype mismatch: " + emb_name);
    const int64_t min_rows = ew.hash.offsets[15] + ew.hash.primes[15];
    HIVE_CHECK(emb.shape[0] >= min_rows, "hy4: engram embedding fewer rows than sum of primes");
    ew.total_rows = emb.shape[0];
    ew.host_bytes = emb.nbytes;

    if (use_numa) {
      ew.host_table = static_cast<bf16*>(numa_alloc_interleaved(ew.host_bytes));
      ew.numa_interleaved = (ew.host_table != nullptr);
    }
    if (!ew.host_table) {
      const size_t alloc_sz = align_up(ew.host_bytes, 4096);
      ew.host_table = static_cast<bf16*>(std::aligned_alloc(4096, alloc_sz));
      ew.numa_interleaved = false;
    }
    HIVE_CHECK(ew.host_table != nullptr, "hy4: engram host RAM allocation failed");

#if defined(__linux__)
    {
      const char* thp_env = getenv("HIVE_HY4_ENGRAM_THP");
      if (!(thp_env && std::strcmp(thp_env, "0") == 0)) {
        (void)madvise(ew.host_table, ew.host_bytes, MADV_HUGEPAGE);
      }
    }
#endif

    // Parallel memcpy across load_threads threads
    uint8_t* dst_bytes = reinterpret_cast<uint8_t*>(ew.host_table);
    const uint8_t* src_bytes = emb.data;
    const size_t total_b = ew.host_bytes;
    const size_t chunk = align_up((total_b + static_cast<size_t>(n_thr) - 1) / static_cast<size_t>(n_thr), 4096);
    std::vector<std::thread> workers;
    workers.reserve(n_thr);
    for (int tid = 0; tid < n_thr; ++tid) {
      const size_t off = static_cast<size_t>(tid) * chunk;
      if (off >= total_b) break;
      const size_t len = std::min(chunk, total_b - off);
      workers.emplace_back([dst_bytes, src_bytes, off, len] { std::memcpy(dst_bytes + off, src_bytes + off, len); });
    }
    for (auto& w : workers) w.join();

    // Immediately drop page cache and unmap the ~29.5 GiB shard before pinning
    sf.drop_cache();
    ckpt_->close_shard(emb_name);

    // Pin host table into CUDA UVA mapped memory for zero-sync GPU decode gather + fast DMA.
    // With HIVE_HY4_ENGRAM_PIN_PAR != 0 (default), overlap cudaHostRegister(29.5 GiB) of layer ei
    // with tiny device weight uploads and NVMe read+memcpy of layer ei+1 (0 extra peak RAM).
    if (want_pin_par) {
      finish_prev_pin();
      prev_pin_ei = static_cast<int>(ei);
      prev_pin_err = cudaSuccess;
      pin_thr = std::thread([cur_dev, ptr = ew.host_table, bytes = ew.host_bytes, &prev_pin_err] {
        (void)cudaSetDevice(cur_dev);
        prev_pin_err = cudaHostRegister(ptr, bytes, cudaHostRegisterMapped);
      });
    } else if (want_pin) {
      const cudaError_t reg_err = cudaHostRegister(ew.host_table, ew.host_bytes, cudaHostRegisterMapped);
      if (reg_err == cudaSuccess) {
        void* dev_p = nullptr;
        if (cudaHostGetDevicePointer(&dev_p, ew.host_table, 0) == cudaSuccess && dev_p) {
          ew.host_pinned = true;
          ew.host_table_dev = static_cast<const bf16*>(dev_p);
        } else {
          (void)cudaHostUnregister(ew.host_table);
          (void)cudaGetLastError();
        }
      } else {
        fprintf(stderr, "[hy4] warning: cudaHostRegister(%.2f GiB) for engram layer %d failed (%s); falling back to host gather\n",
                ew.host_bytes / 1073741824.0, l, cudaGetErrorString(reg_err));
        (void)cudaGetLastError();
      }
    }

    // Upload tiny device hash tables (~472 KiB) for GPU UVA decode gather
    ew.token_map_d.alloc(ew.hash.token_map.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(ew.token_map_d.p, ew.hash.token_map.data(), ew.token_map_d.n, cudaMemcpyHostToDevice));
    ew.primes_d.alloc(sizeof(ew.hash.primes));
    CUDA_CHECK(cudaMemcpy(ew.primes_d.p, ew.hash.primes.data(), ew.primes_d.n, cudaMemcpyHostToDevice));
    ew.offsets_d.alloc(sizeof(ew.hash.offsets));
    CUDA_CHECK(cudaMemcpy(ew.offsets_d.p, ew.hash.offsets.data(), ew.offsets_d.n, cudaMemcpyHostToDevice));
    ew.mults_d.alloc(sizeof(ew.hash.multipliers));
    CUDA_CHECK(cudaMemcpy(ew.mults_d.p, ew.hash.multipliers.data(), ew.mults_d.n, cudaMemcpyHostToDevice));

    // 3. Pack tiny device weights
    {
      std::vector<bf16> phn;
      phn.reserve(static_cast<size_t>(16) * cfg_.engram_head_dim);
      for (int h = 0; h < 16; ++h) {
        append_tensor_bf16(ckpt_->get(ep + ".lookup_per_head_norms." + std::to_string(h) + ".weight"), phn);
      }
      ew.per_head_norms = upload_bf16_vec(phn);
    }
    ew.value_proj_w = load_bf16_dev(ep + ".value_proj.weight");
    ew.value_proj_b = load_bf16_dev(ep + ".value_proj.bias");
    {
      std::vector<bf16> kw, kb, nk, nq, sc;
      for (int c = 0; c < cfg_.hc_mult; ++c) {
        const std::string cs = std::to_string(c);
        append_tensor_bf16(ckpt_->get(ep + ".key_projs." + cs + ".weight"), kw);
        append_tensor_bf16(ckpt_->get(ep + ".key_projs." + cs + ".bias"), kb);
        append_tensor_bf16(ckpt_->get(ep + ".norm_key." + cs + ".weight"), nk);
        append_tensor_bf16(ckpt_->get(ep + ".norm_query." + cs + ".weight"), nq);
        append_tensor_bf16(ckpt_->get(ep + ".unified_per_hc_scales." + cs), sc);
      }
      ew.key_proj_w = upload_bf16_vec(kw);
      ew.key_proj_b = upload_bf16_vec(kb);
      ew.norm_key = upload_bf16_vec(nk);
      ew.norm_query = upload_bf16_vec(nq);
      ew.hc_scales = upload_bf16_vec(sc);
    }
    ew.pre_gamma = load_bf16_dev(ep + ".unified_pre_gamma");

    fprintf(stderr, "[hy4] engram layer %d (id=%d): %lld rows (%.2f GiB %s%s) loaded in %.2f s\n", l, layer_id,
            static_cast<long long>(ew.total_rows), ew.host_bytes / 1073741824.0,
            ew.numa_interleaved ? "NUMA-interleaved" : "host",
            ew.host_pinned ? "+pinned-UVA" : (want_pin_par ? "+pin-pipelined" : ""), (now_ms() - t0) / 1000.0);
  }
  if (want_pin_par) {
    const double t_fin = now_ms();
    finish_prev_pin();
    int n_pinned = 0;
    for (const auto& ew : engrams_) if (ew.host_pinned) ++n_pinned;
    fprintf(stderr, "[hy4] engram pipelined UVA pin finalized: %d/%zu layers ready (tail %.2f s)\n",
            n_pinned, engrams_.size(), (now_ms() - t_fin) / 1000.0);
  }
}

void Hy4Model::load_dfly(bool quant_fp8) {
  const double t0 = now_ms();
  const std::string p0 = "model.dfly_layers.0.mlp.gate_proj.weight";
  if (ckpt_->has(p0)) {
    const TensorInfo& t = ckpt_->get(p0);
    HIVE_CHECK(t.shape.size() == 2, "hy4: dfly gate_proj expected 2D");
    cfg_.dfly_inter = static_cast<int>(t.shape[0]);
  }
  const std::string hcg = "model.dfly_layers.hidden_correction.gate_proj.weight";
  if (ckpt_->has(hcg)) {
    const TensorInfo& t = ckpt_->get(hcg);
    HIVE_CHECK(t.shape.size() == 2, "hy4: dfly hidden_correction.gate_proj expected 2D");
    cfg_.dfly_hc_inter = static_cast<int>(t.shape[0]);
  }

  dfly_.layers.resize(cfg_.dfly_layers);
  for (int i = 0; i < cfg_.dfly_layers; ++i) {
    const std::string p = "model.dfly_layers." + std::to_string(i);
    Hy4DflyLayerWeights& lw = dfly_.layers[i];
    lw.in_norm = load_bf16_dev(p + ".input_layernorm.weight");
    lw.post_attn_norm = load_bf16_dev(p + ".post_attention_layernorm.weight");
    load_attn(p + ".self_attn", false, cfg_.sparse_heads, false, lw.attn, quant_fp8);
    lw.mlp_gate = load_linear_dev(p + ".mlp.gate_proj.weight");
    lw.mlp_up = load_linear_dev(p + ".mlp.up_proj.weight");
    lw.mlp_down = load_linear_dev(p + ".mlp.down_proj.weight");
  }

  dfly_.final_norm = load_bf16_dev("model.dfly_layers.final_norm.weight");

  // mtp_fusion (slot0 or fuse012)
  dfly_.fusion_enorm = load_bf16_dev("model.dfly_layers.mtp_fusion.enorm.weight");
  dfly_.fusion_hnorm = load_bf16_dev("model.dfly_layers.mtp_fusion.hnorm.weight");
  dfly_.fusion_eh_proj = load_bf16_dev("model.dfly_layers.mtp_fusion.eh_proj.weight");
  dfly_.fusion_gate = load_bf16_dev("model.dfly_layers.mtp_fusion.gate");
  if (cfg_.dfly_fuse012 || ckpt_->has("model.dfly_layers.mtp_fusion.gate1")) {
    cfg_.dfly_fuse012 = true;
    dfly_.fusion_gate1 = load_bf16_dev("model.dfly_layers.mtp_fusion.gate1");
    dfly_.fusion_gate2 = load_bf16_dev("model.dfly_layers.mtp_fusion.gate2");
  }

  // Private FP8 lm_head (DFly2.1)
  if (cfg_.dfly_has_own_lm_head || ckpt_->has("model.dfly_layers.lm_head.weight")) {
    cfg_.dfly_has_own_lm_head = true;
    dfly_.own_lm_head = load_linear_dev("model.dfly_layers.lm_head.weight");
  }

  // logit_correction (DFly2.1) vs hidden_correction (DFly2)
  if (cfg_.dfly_enable_logit_correction || ckpt_->has("model.dfly_layers.logit_correction.hidden_norm.weight")) {
    cfg_.dfly_enable_logit_correction = true;
    cfg_.dfly_enable_hidden_correction = false;
    dfly_.lc_hidden_norm = load_bf16_dev("model.dfly_layers.logit_correction.hidden_norm.weight");
    dfly_.lc_embed_norm = load_bf16_dev("model.dfly_layers.logit_correction.embed_norm.weight");
    dfly_.lc_gate_proj = load_int4_linear_dev("model.dfly_layers.logit_correction.gate_proj");
    dfly_.lc_up_proj = load_int4_linear_dev("model.dfly_layers.logit_correction.up_proj");
    dfly_.lc_down_proj = load_int4_linear_dev("model.dfly_layers.logit_correction.down_proj");
    dfly_.lc_out_proj = load_int4_linear_dev("model.dfly_layers.logit_correction.out_proj");
    cfg_.dfly_lc_inter = dfly_.lc_gate_proj.N;
    cfg_.dfly_lc_rank = dfly_.lc_down_proj.N;
    if (ckpt_->has("model.dfly_layers.logit_correction.slot_scale")) {
      dfly_.lc_slot_scale = load_f32_dev("model.dfly_layers.logit_correction.slot_scale");
      cfg_.dfly_lc_num_slots = static_cast<int>(ckpt_->get("model.dfly_layers.logit_correction.slot_scale").numel());
    }
  } else if (ckpt_->has("model.dfly_layers.hidden_correction.hidden_norm.weight")) {
    cfg_.dfly_enable_hidden_correction = true;
    dfly_.hc_hidden_norm = load_bf16_dev("model.dfly_layers.hidden_correction.hidden_norm.weight");
    dfly_.hc_embed_norm = load_bf16_dev("model.dfly_layers.hidden_correction.embed_norm.weight");
    dfly_.hc_gate_proj = load_bf16_dev("model.dfly_layers.hidden_correction.gate_proj.weight");
    dfly_.hc_up_proj = load_bf16_dev("model.dfly_layers.hidden_correction.up_proj.weight");
    dfly_.hc_down_proj = load_bf16_dev("model.dfly_layers.hidden_correction.down_proj.weight");
  }

  // confidence_head ([1, 3072] or [1, 3072+lc_rank])
  if (ckpt_->has("model.dfly_layers.confidence_head.proj.weight")) {
    const TensorInfo& cw = ckpt_->get("model.dfly_layers.confidence_head.proj.weight");
    dfly_.conf_w = load_bf16_dev("model.dfly_layers.confidence_head.proj.weight");
    dfly_.conf_b = load_bf16_dev("model.dfly_layers.confidence_head.proj.bias");
    dfly_.conf_with_lc = (cw.shape.size() == 2 && cw.shape[1] == cfg_.hidden + cfg_.dfly_lc_rank);
    cfg_.dfly_confidence_head_with_lc = dfly_.conf_with_lc;
  }

  dfly_.loaded = true;
  fprintf(stderr,
          "[hy4] DFly%s drafter loaded: %d layers (inter=%d, block=%d, fusion=%s, %s, own_lm_head=%s, conf=%s) in %.2f s\n",
          cfg_.dfly_enable_logit_correction ? "2.1" : "2",
          cfg_.dfly_layers, cfg_.dfly_inter, cfg_.dfly_block_size,
          cfg_.dfly_fuse012 ? "fuse012" : "slot0",
          cfg_.dfly_enable_logit_correction ? "logit_corr(INT4)" : "hidden_corr",
          cfg_.dfly_has_own_lm_head ? (dfly_.own_lm_head.is_fp8 ? "fp8" : "bf16") : "shared",
          dfly_.conf_w.p ? (dfly_.conf_with_lc ? "lc" : "h") : "off",
          (now_ms() - t0) / 1000.0);
}

Hy4Model::Hy4Model(const std::string& ckpt_dir, bool load_dfly_flag, int load_threads)
    : cfg_(Hy4Config::load(ckpt_dir)), ckpt_(std::make_unique<Checkpoint>(ckpt_dir)) {
  const double t0 = now_ms();
  if (!cfg_.experts_is_int4 && ckpt_->has("model.layers.1.mlp.experts.gate_up_proj_packed")) {
    cfg_.experts_is_int4 = true;
  }

  // 1-step BF16 -> FP8 block-128 quantization for dense/shared/routed_proj/lm_head matrices
  // (default ON for INT4 single-GPU residency; override with HIVE_HY4_DENSE_FP8=0 / HIVE_HY4_LM_HEAD_FP8=0).
  const bool dense_fp8 = [&] {
    if (const char* e = getenv("HIVE_HY4_DENSE_FP8"); e && *e) return strcmp(e, "0") != 0;
    return cfg_.experts_is_int4;
  }();
  const bool lm_head_fp8 = [&] {
    if (const char* e = getenv("HIVE_HY4_LM_HEAD_FP8"); e && *e) return strcmp(e, "0") != 0;
    return dense_fp8;
  }();

  // Top-level tensors
  embed_tokens_ = load_bf16_dev("model.embed_tokens.weight");
  norm_ = load_bf16_dev("model.norm.weight");
  lm_head_ = load_linear_dev("lm_head.weight", lm_head_fp8);
  hc_head_.fn = load_f32_dev("model.hc_head.hc_head_fn");
  hc_head_.base = load_f32_dev("model.hc_head.hc_head_base");
  hc_head_.scale = load_f32_dev("model.hc_head.hc_head_scale");

  // Backbone layers
  layers_.resize(cfg_.n_layers);
  for (int l = 0; l < cfg_.n_layers; ++l) {
    Hy4LayerWeights& L = layers_[l];
    L.layer_idx = l;
    L.is_moe = cfg_.is_moe[l] != 0;
    const std::string p = "model.layers." + std::to_string(l);

    L.hc_attn.fn = load_f32_dev(p + ".hc_attn_layer.hc_pre.hc_fn");
    L.hc_attn.base = load_f32_dev(p + ".hc_attn_layer.hc_pre.hc_base");
    L.hc_attn.scale = load_f32_dev(p + ".hc_attn_layer.hc_pre.hc_scale");
    L.hc_mlp.fn = load_f32_dev(p + ".hc_mlp_layer.hc_pre.hc_fn");
    L.hc_mlp.base = load_f32_dev(p + ".hc_mlp_layer.hc_pre.hc_base");
    L.hc_mlp.scale = load_f32_dev(p + ".hc_mlp_layer.hc_pre.hc_scale");

    L.in_norm = load_bf16_dev(p + ".input_layernorm.weight");
    L.post_attn_norm = load_bf16_dev(p + ".post_attention_layernorm.weight");

    const bool is_swa = cfg_.is_swa[l] != 0;
    const int n_heads = is_swa ? cfg_.swa_heads : cfg_.sparse_heads;
    load_attn(p + ".self_attn", is_swa, n_heads, !is_swa, L.attn, dense_fp8);

    if (!L.is_moe) {
      L.dense_gate = load_linear_dev(p + ".mlp.gate_proj.weight", dense_fp8);
      L.dense_up = load_linear_dev(p + ".mlp.up_proj.weight", dense_fp8);
      L.dense_down = load_linear_dev(p + ".mlp.down_proj.weight", dense_fp8);
      if (ckpt_->has(p + ".mlp.post_fc2_norm.weight")) {
        L.post_fc2_norm = load_bf16_dev(p + ".mlp.post_fc2_norm.weight");
      }
    } else {
      L.router_w = load_f32_dev(p + ".mlp.gate.weight");
      L.router_bias = load_f32_dev(p + ".mlp.gate.e_score_correction_bias");
      L.routed_down = load_linear_dev(p + ".mlp.routed_expert_down_proj.weight", dense_fp8);
      L.routed_up = load_linear_dev(p + ".mlp.routed_expert_up_proj.weight", dense_fp8);
      L.sh_gate = load_linear_dev(p + ".mlp.shared_experts.gate_proj.weight", dense_fp8);
      L.sh_up = load_linear_dev(p + ".mlp.shared_experts.up_proj.weight", dense_fp8);
      L.sh_down = load_linear_dev(p + ".mlp.shared_experts.down_proj.weight", dense_fp8);
      if (ckpt_->has(p + ".mlp.combine_output_norm.weight")) {
        L.combine_norm = load_bf16_dev(p + ".mlp.combine_output_norm.weight");
      }
    }
  }

  // Engram tables and device projections
  load_engrams(load_threads);

  // Optional DFly2 drafter
  if (load_dfly_flag && ckpt_->has("model.dfly_layers.final_norm.weight")) {
    load_dfly(dense_fp8);
  }

  fprintf(stderr,
          "[hy4] model loaded: %d layers (%d sparse, %d SWA, %d MoE, %zu engram) · dense=%s lm_head=%s · engram RAM %.1f GiB · DFly2 %s · %.2f s\n",
          cfg_.n_layers, cfg_.n_sparse, cfg_.n_swa, cfg_.n_moe, engrams_.size(),
          dense_fp8 ? "fp8" : "bf16", lm_head_.is_fp8 ? "fp8" : "bf16",
          engram_host_bytes() / 1073741824.0, dfly_.loaded ? "on" : "off", (now_ms() - t0) / 1000.0);
}

}  // namespace hive::hy4
