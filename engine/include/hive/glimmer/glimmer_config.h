// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Configuration loader for the Muse Glimmer 1.5 dense multimodal family (text, ViT-G/14 vision, DFlash-2 drafter).
#pragma once
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "hive/common.h"
#include "nlohmann/json.hpp"

namespace hive::glimmer {

struct GlimmerConfig {
  // Language backbone (Muse Glimmer 1.5 30B defaults)
  int n_layers = 52;
  int hidden = 6656;
  int inter = 19968;
  int heads = 32;
  int kv_heads = 2;
  int head_dim = 128;
  int vocab = 202048;
  int window = 2048;
  int max_pos = 1048576;
  float eps = 1e-5f;
  float post_eps = 1e-8f;
  float rope_theta = 500000.f;
  float qk_scale_factor = 3.87f;
  float output_multiplier = 0.19611613513818404f;
  float softcap = 20.0f;
  bool normalize_tok_embeddings = true;
  bool use_qk_norm = true;
  bool use_attn_output_gate = true;
  bool rope_is_neox_style = true;   // HF checkpoints use NeoX split-half (d, d + head_dim/2)
  int bos_id = 200000;
  std::vector<int> eos_ids = {200001, 200008};
  int image_token_id = 200092;
  int video_token_id = 200091;

  // Per-layer schedule
  std::vector<bool> sliding;      // true = sliding_attention (SWA-2048), false = full_attention
  std::vector<bool> use_rope;     // true = RoPE active (local layers), false = NoPE (global layers)
  std::vector<int> type_index;    // index within sliding or full layers
  int n_sliding = 0;
  int n_full = 0;

  // Vision tower (ViT-G/14 perception encoder)
  bool has_vision = false;
  int v_layers = 50;
  int v_hidden = 1536;
  int v_inter = 8960;
  int v_heads = 16;
  int v_head_dim = 96;
  int v_patch_size = 14;
  int v_patch_temporal = 2;
  int v_merge_size = 2;
  int v_pos_h = 32;
  int v_pos_w = 32;
  int v_max_tokens = 4096;
  float v_eps = 1e-5f;
  float v_rope_theta = 10000.f;
  bool v_use_ij_pos = true;
  int v_out_hidden = 6144;
  int v_proj_hidden = 4096;
  std::vector<bool> v_window_attn;  // true = window_attention, false = full_attention

  int v_patch_dim() const { return v_patch_temporal * 3 * v_patch_size * v_patch_size; }  // 1176
  int q_dim() const { return heads * head_dim; }       // 4096
  int kv_dim() const { return kv_heads * head_dim; }   // 256
  float attn_scale() const { return qk_scale_factor / std::sqrt((float)head_dim); }

  static GlimmerConfig load(const std::string& ckpt_dir) {
    using json = nlohmann::json;
    std::ifstream f(ckpt_dir + "/config.json");
    HIVE_CHECK(f.good(), "glimmer: config.json not found in " + ckpt_dir);
    json j = json::parse(f);
    const json& t = j.contains("text_config") && j["text_config"].is_object() ? j["text_config"] : j;

    GlimmerConfig c;
    c.n_layers = t.value("num_hidden_layers", c.n_layers);
    c.hidden = t.value("hidden_size", c.hidden);
    c.inter = t.value("intermediate_size", c.inter);
    c.heads = t.value("num_attention_heads", c.heads);
    c.kv_heads = t.value("num_key_value_heads", c.kv_heads);
    c.head_dim = t.value("head_dim", c.head_dim);
    c.vocab = t.value("vocab_size", c.vocab);
    c.window = t.value("sliding_window", c.window);
    c.max_pos = t.value("max_position_embeddings", c.max_pos);
    c.eps = t.value("rms_norm_eps", c.eps);
    c.post_eps = t.value("post_norm_eps", c.post_eps);
    if (t.contains("rope_parameters") && t["rope_parameters"].is_object()) {
      c.rope_theta = t["rope_parameters"].value("rope_theta", c.rope_theta);
    } else {
      c.rope_theta = t.value("rope_theta", c.rope_theta);
    }
    c.qk_scale_factor = t.value("qk_scale_factor", c.qk_scale_factor);
    c.output_multiplier = t.value("output_multiplier", c.output_multiplier);
    if (t.contains("final_logit_softcapping") && !t["final_logit_softcapping"].is_null()) {
      c.softcap = t["final_logit_softcapping"].get<float>();
    } else if (t.contains("output_soft_cap_temp") && !t["output_soft_cap_temp"].is_null()) {
      c.softcap = t["output_soft_cap_temp"].get<float>();
    }
    c.normalize_tok_embeddings = t.value("normalize_tok_embeddings", true);
    c.use_qk_norm = t.value("use_qk_norm", true);
    c.use_attn_output_gate = t.value("use_attn_output_gate", true);
    c.rope_is_neox_style = t.value("rope_is_neox_style", true);
    c.bos_id = t.value("bos_token_id", c.bos_id);
    if (t.contains("eos_token_id")) {
      c.eos_ids.clear();
      if (t["eos_token_id"].is_array()) {
        for (const auto& v : t["eos_token_id"]) c.eos_ids.push_back(v.get<int>());
      } else if (t["eos_token_id"].is_number_integer()) {
        c.eos_ids.push_back(t["eos_token_id"].get<int>());
      }
    }
    // Also check generation_config.json for full eos_token_id list (e.g. [200001, 200008])
    {
      std::ifstream gf(ckpt_dir + "/generation_config.json");
      if (gf.good()) {
        json gj = json::parse(gf);
        if (gj.contains("eos_token_id")) {
          c.eos_ids.clear();
          if (gj["eos_token_id"].is_array()) {
            for (const auto& v : gj["eos_token_id"]) c.eos_ids.push_back(v.get<int>());
          } else if (gj["eos_token_id"].is_number_integer()) {
            c.eos_ids.push_back(gj["eos_token_id"].get<int>());
          }
        }
      }
    }

    c.image_token_id = j.value("image_token_id", c.image_token_id);
    c.video_token_id = j.value("video_token_id", c.video_token_id);
    c.v_out_hidden = j.value("out_hidden_size", c.v_out_hidden);
    c.v_proj_hidden = j.value("projector_hidden_size", c.v_proj_hidden);

    c.sliding.resize(c.n_layers, false);
    c.use_rope.resize(c.n_layers, false);
    c.type_index.resize(c.n_layers, 0);
    if (t.contains("layer_types") && t["layer_types"].is_array()) {
      HIVE_CHECK((int)t["layer_types"].size() == c.n_layers, "glimmer: layer_types size mismatch");
      for (int i = 0; i < c.n_layers; ++i) {
        c.sliding[i] = (t["layer_types"][i].get<std::string>() == "sliding_attention");
      }
    } else {
      for (int i = 0; i < c.n_layers; ++i) c.sliding[i] = ((i % 4) != 3);
    }
    if (t.contains("layer_rope_theta") && t["layer_rope_theta"].is_array()) {
      HIVE_CHECK((int)t["layer_rope_theta"].size() == c.n_layers, "glimmer: layer_rope_theta size mismatch");
      for (int i = 0; i < c.n_layers; ++i) {
        const float th = t["layer_rope_theta"][i].get<float>();
        c.use_rope[i] = (th > 0.f);
        if (th > 0.f) c.rope_theta = th;
      }
    } else if (t.contains("no_rope_layers") && t["no_rope_layers"].is_array()) {
      for (int i = 0; i < c.n_layers; ++i) c.use_rope[i] = (t["no_rope_layers"][i].get<int>() != 0);
    } else {
      for (int i = 0; i < c.n_layers; ++i) c.use_rope[i] = c.sliding[i];
    }
    c.n_sliding = 0;
    c.n_full = 0;
    for (int i = 0; i < c.n_layers; ++i) {
      c.type_index[i] = c.sliding[i] ? c.n_sliding++ : c.n_full++;
    }

    if (j.contains("vision_config") && j["vision_config"].is_object()) {
      const json& v = j["vision_config"];
      c.has_vision = true;
      c.v_layers = v.value("num_hidden_layers", c.v_layers);
      c.v_hidden = v.value("hidden_size", c.v_hidden);
      c.v_inter = v.value("intermediate_size", c.v_inter);
      c.v_heads = v.value("num_attention_heads", c.v_heads);
      c.v_head_dim = v.value("head_dim", c.v_hidden / c.v_heads);
      c.v_patch_size = v.value("patch_size", c.v_patch_size);
      c.v_patch_temporal = v.value("patch_temporal", c.v_patch_temporal);
      c.v_merge_size = v.value("merge_size", c.v_merge_size);
      c.v_pos_h = v.value("pos_emb_height", c.v_pos_h);
      c.v_pos_w = v.value("pos_emb_width", c.v_pos_w);
      c.v_eps = v.value("layer_norm_eps", c.v_eps);
      if (v.contains("rope_parameters") && v["rope_parameters"].is_object()) {
        c.v_rope_theta = v["rope_parameters"].value("rope_theta", c.v_rope_theta);
      } else {
        c.v_rope_theta = v.value("rope_theta", c.v_rope_theta);
      }
      c.v_use_ij_pos = v.value("use_ij_pos_encoding", true);
      c.v_window_attn.resize(c.v_layers, false);
      const char* lkey = v.contains("layer_types") ? "layer_types" : (v.contains("attention_types") ? "attention_types" : nullptr);
      if (lkey && v[lkey].is_array()) {
        for (int i = 0; i < c.v_layers && i < (int)v[lkey].size(); ++i) {
          c.v_window_attn[i] = (v[lkey][i].get<std::string>() == "window_attention");
        }
      } else {
        for (int i = 0; i < c.v_layers; ++i) c.v_window_attn[i] = ((i % 4) != 3);
      }
    }
    return c;
  }
};

struct GlimmerDFlash2Config {
  int hidden = 6656;
  int inter = 19968;
  int n_layers = 5;
  int heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int vocab = 202048;
  int window = 2048;
  float eps = 1e-5f;
  float rope_theta = 500000.f;
  int block_size = 16;
  int mask_token_id = 201818;
  int conv_taps = 2;
  int conv_group_size = 16;
  int selector_rank = 256;
  int selector_top_k = 16;
  float output_multiplier = 1.0f;
  float softcap = 0.0f;
  std::vector<int> target_layers = {1, 13, 25, 37, 49};

  int q_dim() const { return heads * head_dim; }          // 4096
  int kv_dim() const { return kv_heads * head_dim; }      // 1024
  int conv_groups() const { return hidden / conv_group_size; }  // 416
  int conv_proj_dim() const { return 2 * conv_taps * conv_groups(); }  // 1664

  static GlimmerDFlash2Config load(const std::string& dir) {
    using json = nlohmann::json;
    std::ifstream f(dir + "/config.json");
    HIVE_CHECK(f.good(), "glimmer-dflash2: config.json not found in " + dir);
    json j = json::parse(f);
    GlimmerDFlash2Config c;
    c.hidden = j.value("hidden_size", c.hidden);
    c.inter = j.value("intermediate_size", c.inter);
    c.n_layers = j.value("num_hidden_layers", c.n_layers);
    c.heads = j.value("num_attention_heads", c.heads);
    c.kv_heads = j.value("num_key_value_heads", c.kv_heads);
    c.head_dim = j.value("head_dim", c.head_dim);
    c.vocab = j.value("vocab_size", c.vocab);
    c.window = j.value("sliding_window", c.window);
    c.eps = j.value("rms_norm_eps", c.eps);
    if (j.contains("rope_parameters") && j["rope_parameters"].is_object()) {
      c.rope_theta = j["rope_parameters"].value("rope_theta", c.rope_theta);
    } else {
      c.rope_theta = j.value("rope_theta", c.rope_theta);
    }
    if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
      const json& d = j["dflash_config"];
      c.block_size = d.value("block_size", c.block_size);
      c.mask_token_id = d.value("mask_token_id", c.mask_token_id);
      c.conv_taps = d.value("conv_kernel_size", c.conv_taps);
      c.conv_group_size = d.value("conv_group_size", c.conv_group_size);
      c.selector_rank = d.value("selector_rank", c.selector_rank);
      c.selector_top_k = d.value("selector_top_k", c.selector_top_k);
      c.output_multiplier = d.value("output_multiplier", c.output_multiplier);
      if (d.contains("final_logit_softcapping") && !d["final_logit_softcapping"].is_null()) {
        c.softcap = d["final_logit_softcapping"].get<float>();
      }
      if (d.contains("target_layer_ids") && d["target_layer_ids"].is_array()) {
        c.target_layers.clear();
        for (const auto& v : d["target_layer_ids"]) c.target_layers.push_back(v.get<int>());
      }
    }
    return c;
  }
};

}  // namespace hive::glimmer
