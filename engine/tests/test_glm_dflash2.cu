// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Fixture runner for tools/test_glm_dflash2_ref.py. Run only on the CUDA validation host.
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "hive/ckpt_quant.h"
#include "hive/glm/glm_dflash2.h"
#include "hive/safetensors.h"
#include "nlohmann/json.hpp"

using namespace hive;
using namespace hive::glm;
namespace {
const TensorInfo& tensor(SafetensorsFile& f, const char* name, const char* dtype) {
  const auto* t = f.find(name);
  if (!t || t->dtype != dtype) throw std::runtime_error(std::string("invalid fixture tensor: ") + name);
  return *t;
}
void write_bytes(const std::string& path, const void* data, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(data), (std::streamsize)bytes);
  if (!f) throw std::runtime_error("cannot write " + path);
}
void roundtrip(DFlash2State& state, int64_t cap, const DFlash2Config& config) {
  // The Runtime image uses this exact physical-ring layout. Exercise eviction, zero-length trim, and restoration.
  const auto length = state.length;
  const size_t bytes = state.bytes_at(length);
  std::vector<std::vector<uint8_t>> saved;
  for (int l = 0; l < 5; ++l)
    for (const auto* b : {&state.key[l], &state.value[l]}) {
      saved.emplace_back(bytes);
      if (bytes) CUDA_CHECK(cudaMemcpy(saved.back().data(), b->p, bytes, cudaMemcpyDeviceToHost));
    }
  state.trim(0);
  state.reserve(cap, config);
  HIVE_CHECK(state.ensure(length), "DFlash2 test restore allocation");
  int i = 0;
  for (int l = 0; l < 5; ++l)
    for (auto* b : {&state.key[l], &state.value[l]}) {
      if (bytes) CUDA_CHECK(cudaMemcpy(b->p, saved[i].data(), bytes, cudaMemcpyHostToDevice));
      ++i;
    }
  state.length = length;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: test_glm_dflash2 DRAFT_DIR TARGET_DIR FIXTURE.safetensors OUTPUT_DIR\n";
    return 2;
  }
  try {
    constexpr int H = 4096;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
      DFlash2 draft(argv[1], stream, 2048);
      Checkpoint target(argv[2]);
      auto head_host = ckq::expand_bf16(target, "lm_head.");
      HIVE_CHECK(head_host.size() == (size_t)draft.config().vocab * H, "target head shape");
      DevBuf head(head_host.size() * 2);
      CUDA_CHECK(cudaMemcpy(head.p, head_host.data(), head.n, cudaMemcpyHostToDevice));
      head_host.clear(); head_host.shrink_to_fit();
      Blas blas(stream);
      auto project = [&](const bf16* h, int rows, float* logits) { blas.gemm_bf16_f32out(h, head.as<bf16>(), logits, rows, draft.config().vocab, H); };
      SafetensorsFile fixture(argv[3]);
      const auto& features = tensor(fixture, "features", "BF16");
      const auto& embeddings = tensor(fixture, "embeddings", "BF16");
      const auto& cases = tensor(fixture, "cases", "I64");
      const auto& anchor = tensor(fixture, "anchor", "I32");
      HIVE_CHECK(features.shape.size() == 2 && features.shape[1] == 5 * H && features.shape[0] > 8, "fixture feature shape");
      HIVE_CHECK((embeddings.shape == std::vector<int64_t>{8, H}) && cases.shape.size() == 2 && cases.shape[1] == 2 && anchor.numel() == 1,
                 "fixture block shape");
      {
        // Validate the mHC contraction and capture layout before testing the draft model.
        const auto* source = reinterpret_cast<const bf16*>(features.data);
        DevBuf streams(2 * 4 * H * 2);
        CUDA_CHECK(cudaMemcpy(streams.p, source, streams.n, cudaMemcpyHostToDevice));
        auto capture = draft.capture(2, [](size_t) {});
        for (int layer : draft.config().target_layers) draft.capture_layer(*capture.data, layer, streams.as<bf16>(), 2);
        std::vector<bf16> captured(2 * 5 * H);
        CUDA_CHECK(cudaMemcpyAsync(captured.data(), capture.data->hidden.p, captured.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int r = 0; r < 2; ++r)
          for (int d = 0; d < H; ++d) {
            float sum = 0;
            for (int h = 0; h < 4; ++h) sum += bf2f(source[(r * 4 + h) * H + d]);
            const bf16 expected = f2bf(sum * .25f);
            for (int l = 0; l < 5; ++l)
              HIVE_CHECK(std::memcmp(&expected, &captured[(r * 5 + l) * H + d], 2) == 0, "mHC capture mismatch");
          }
        auto nested = draft.capture(2, [](size_t) {});
        HIVE_CHECK(nested.data->hidden.p != capture.data->hidden.p, "nested capture overwrites outer forward");
        std::vector<float> cpu_streams(2 * 4 * H);
        for (size_t j = 0; j < cpu_streams.size(); ++j) cpu_streams[j] = bf2f(source[j]);
        for (int layer : draft.config().target_layers) draft.capture_cpu(*nested.data, layer, cpu_streams.data(), 2);
        std::vector<bf16> cpu_captured(captured.size());
        CUDA_CHECK(cudaMemcpy(cpu_captured.data(), nested.data->hidden.p, cpu_captured.size() * 2, cudaMemcpyDeviceToHost));
        HIVE_CHECK(std::memcmp(captured.data(), cpu_captured.data(), captured.size() * 2) == 0, "CPU/GPU capture mismatch");
      }
      const int64_t cap = features.shape[0];
      const int32_t anchor_id = *reinterpret_cast<const int32_t*>(anchor.data);
      DevBuf embed(embeddings.nbytes), input((size_t)(draft.config().window + 8) * 5 * H * 2);
      CUDA_CHECK(cudaMemcpy(embed.p, embeddings.data, embeddings.nbytes, cudaMemcpyHostToDevice));
      const std::string out = argv[4];
      std::filesystem::create_directories(out);
      nlohmann::json report = nlohmann::json::array();
      const auto* c = reinterpret_cast<const int64_t*>(cases.data);
      for (int ci = 0; ci < cases.shape[0]; ++ci) {
        const int64_t context = c[2 * ci]; const int k = (int)c[2 * ci + 1], rows = k + 1;
        HIVE_CHECK(context >= 1 && context + rows <= cap && k >= 1 && k <= 7, "fixture case range");
        DFlash2State state;
        state.reserve(cap, draft.config());
        HIVE_CHECK(state.ensure(context + rows), "DFlash2 test cache allocation");
        auto append = [&](int64_t pos, int n) {
          CUDA_CHECK(cudaMemcpyAsync(input.p, features.data + (size_t)pos * 5 * H * 2, (size_t)n * 5 * H * 2, cudaMemcpyHostToDevice, stream));
          draft.append(state, pos, input.as<bf16>(), n);
        };
        // Uneven chunks exercise cache continuation independently of the reference's single forward.
        for (int64_t pos = 0; pos < context;) { const int n = (int)std::min<int64_t>(std::min(777, draft.config().window + 8), context - pos); append(pos, n); pos += n; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int keep = 0; keep <= rows; ++keep) {
          if (keep > 0) {
            state.truncate(context);
            append(context, rows);  // all speculative target rows
            state.truncate(context + keep);  // discard a rejected suffix, retaining rollback-safe context
          }
          CUDA_CHECK(cudaStreamSynchronize(stream));
          roundtrip(state, cap, draft.config());
          // A restore can have fewer mapped rows than the next verification writes.
          HIVE_CHECK(state.ensure(context + rows), "DFlash2 test cache regrowth");
          const bf16* h = draft.forward(state, embed.as<bf16>(), rows);
          std::vector<bf16> hidden((size_t)rows * H);
          CUDA_CHECK(cudaMemcpyAsync(hidden.data(), h, hidden.size() * 2, cudaMemcpyDeviceToHost, stream));
          int32_t selected[7]{}, raw[7]{}, skipped[7]{}; float confidence[7]{}, raw_confidence[7]{};
          draft.propose(h + H, k, anchor_id, project, false, selected, confidence, raw);
          draft.propose(h + H, k, anchor_id, project, true, skipped, raw_confidence);
          HIVE_CHECK(std::equal(raw, raw + k, skipped), "selector bypass must match raw argmax");
          for (int j = 0; j < k; ++j) HIVE_CHECK(confidence[j] > 0 && confidence[j] <= 1 && raw_confidence[j] > 0 && raw_confidence[j] <= 1,
                                                "invalid draft confidence");
          const std::string name = "case_" + std::to_string(ci) + "_keep_" + std::to_string(keep);
          write_bytes(out + "/" + name + ".bf16", hidden.data(), hidden.size() * 2);
          report.push_back({{"name", name}, {"context", context + keep}, {"k", k},
                            {"selected", std::vector<int32_t>(selected, selected + k)}, {"raw", std::vector<int32_t>(raw, raw + k)}});
        }
      }
      std::ofstream f(out + "/results.json"); f << report.dump(2) << '\n';
      HIVE_CHECK(bool(f), "cannot write DFlash2 results");
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
