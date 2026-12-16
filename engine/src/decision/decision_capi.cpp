// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// libhive_decision C ABI wrapper (hive/decision/decision_capi.h) over hive::decision::Engine.
#include "hive/decision/decision_capi.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "hive/decision/decision_engine.h"
#include "nlohmann/json.hpp"

struct hive_decision_engine {
  std::unique_ptr<hive::decision::Engine> eng;
  std::string err;
};

namespace {

template <class F>
int32_t guard(hive_decision_engine* e, F&& f) {
  if (!e || !e->eng) return -1;
  try {
    return f();
  } catch (const std::exception& x) {
    e->err = x.what();
  } catch (...) {
    e->err = "unknown error";
  }
  return -1;
}

}  // namespace

extern "C" {

hive_decision_engine* hive_decision_create(const char* model_dir, int32_t max_tokens, int32_t vram_limit_mb, int32_t device,
                                           char* err, int32_t err_len) {
  try {
    hive::decision::EngineOptions o;
    if (max_tokens > 0) o.max_tokens = max_tokens;
    o.vram_limit_mb = vram_limit_mb > 0 ? (size_t)vram_limit_mb : 0;
    o.device = device >= 0 ? device : 0;
    auto* e = new hive_decision_engine;
    try {
      e->eng = std::make_unique<hive::decision::Engine>(model_dir ? model_dir : "", o);
    } catch (...) {
      delete e;
      throw;
    }
    return e;
  } catch (const std::exception& x) {
    if (err && err_len > 0) {
      strncpy(err, x.what(), (size_t)err_len - 1);
      err[err_len - 1] = 0;
    }
  }
  return nullptr;
}

void hive_decision_destroy(hive_decision_engine* e) { delete e; }

const char* hive_decision_error(hive_decision_engine* e) { return e ? e->err.c_str() : "null engine"; }

int32_t hive_decision_info(hive_decision_engine* e, char* buf, int32_t len) {
  return guard(e, [&]() -> int32_t {
    const auto& c = e->eng->config();
    const auto& i = e->eng->info();
    nlohmann::json j;
    j["template"] = c.template_id;
    j["attention"] = c.attention;
    j["num_codes"] = i.num_codes;
    j["max_tokens"] = i.max_tokens;
    j["n_layers"] = c.n_layers;
    j["hidden"] = c.hidden;
    j["sliding_window"] = c.window;
    j["softcap"] = c.softcap;
    j["has_vision"] = i.has_vision;
    j["native_fp4"] = i.native_fp4;
    j["weight_mb"] = i.weight_bytes / 1048576.0;
    j["vision_weight_mb"] = i.vision_weight_bytes / 1048576.0;
    j["work_mb"] = i.work_bytes / 1048576.0;
    j["cublas_ws_mb"] = i.cublas_ws_bytes / 1048576.0;
    j["process_mb"] = i.process_bytes / 1048576.0;
    j["limit_mb"] = i.limit_bytes / 1048576.0;
    const std::string s = j.dump();
    if (!buf || len <= 0) return (int32_t)s.size();
    const size_t n = std::min(s.size(), (size_t)len - 1);
    memcpy(buf, s.data(), n);
    buf[n] = 0;
    return (int32_t)n;
  });
}

int32_t hive_decision_forward(hive_decision_engine* e,
                              const int32_t* ids, const int32_t* positions, const int16_t* segments, int32_t n_tokens,
                              const int32_t* markers, int32_t n_markers,
                              const hive_decision_image* images, int32_t n_images,
                              float* logits_out) {
  return guard(e, [&]() -> int32_t {
    e->eng->forward(ids, positions, segments, n_tokens, markers, n_markers, images, n_images, logits_out);
    return n_markers;
  });
}

}  // extern "C"
