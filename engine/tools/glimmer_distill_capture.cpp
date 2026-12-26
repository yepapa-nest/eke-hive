// SPDX-License-Identifier: MIT
// Copyright (c) 2026 The Eke Hive Authors
// Offline teacher feature capture utility for Muse Glimmer 1.5 DFlash-2 distillation.
//
// Input binary format (--in):
//   int32 n_seqs
//   for each seq:
//     int32 len
//     int32 prompt_len
//     int32 ids[len]
//
// Outputs (--out-dir):
//   meta.bin    : int32 n_seqs, int32 hidden, int32 n_taps(=5), int64 total_tokens,
//                 followed by n_seqs records of (int64 offset, int32 len, int32 prompt_len)
//   ids.bin     : int32[total_tokens]
//   taps.bin    : bf16(uint16)[total_tokens, 5 * hidden]
//   final_h.bin : bf16(uint16)[total_tokens, hidden]
//   probe.json  : exact C++ DFlash-2 greedy draft parity probe on sequence 0 (ctx_len=min(64, len-16))
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "hive/glimmer/glimmer_engine.h"

namespace {

struct SeqIn {
  int32_t prompt_len = 0;
  std::vector<int32_t> ids;
};

struct SeqMeta {
  int64_t offset = 0;
  int32_t len = 0;
  int32_t prompt_len = 0;
};

bool read_exact(FILE* f, void* dst, size_t n) {
  return fread(dst, 1, n, f) == n;
}

bool write_exact(FILE* f, const void* src, size_t n) {
  return fwrite(src, 1, n, f) == n;
}

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt_dir, assistant_dir, in_path, out_dir;
  int max_ctx = 2048;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt_dir = argv[++i];
    else if (std::strcmp(argv[i], "--assistant") == 0 && i + 1 < argc) assistant_dir = argv[++i];
    else if (std::strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
    else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
    else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
  }
  if (ckpt_dir.empty() || assistant_dir.empty() || in_path.empty() || out_dir.empty()) {
    fprintf(stderr, "Usage: %s --ckpt DIR --assistant DIR --in seqs.bin --out-dir DIR [--max-ctx 2048]\n", argv[0]);
    return 2;
  }

  FILE* fin = fopen(in_path.c_str(), "rb");
  if (!fin) {
    fprintf(stderr, "Failed to open input: %s\n", in_path.c_str());
    return 1;
  }
  int32_t n_seqs = 0;
  if (!read_exact(fin, &n_seqs, sizeof(n_seqs)) || n_seqs <= 0) {
    fprintf(stderr, "Invalid input header in %s\n", in_path.c_str());
    fclose(fin);
    return 1;
  }
  std::vector<SeqIn> seqs((size_t)n_seqs);
  int64_t total_tokens = 0;
  int max_len = 0;
  for (int i = 0; i < n_seqs; ++i) {
    int32_t len = 0, plen = 0;
    if (!read_exact(fin, &len, 4) || !read_exact(fin, &plen, 4) || len <= 0) {
      fprintf(stderr, "Truncated sequence %d\n", i);
      fclose(fin);
      return 1;
    }
    seqs[i].prompt_len = plen;
    seqs[i].ids.resize((size_t)len);
    if (!read_exact(fin, seqs[i].ids.data(), (size_t)len * 4)) {
      fprintf(stderr, "Truncated token ids for seq %d\n", i);
      fclose(fin);
      return 1;
    }
    total_tokens += len;
    max_len = std::max(max_len, len);
  }
  fclose(fin);

  fprintf(stderr, "glimmer_distill_capture: %d seqs, %lld total tokens, max_len=%d\n",
          n_seqs, (long long)total_tokens, max_len);

  std::filesystem::create_directories(out_dir);
  hive::glimmer::GlimmerEngine eng(ckpt_dir, assistant_dir, std::max(max_ctx, max_len + 64), 1, 1024);
  const int H = eng.cfg().hidden;

  hive::glimmer::GlimmerSeq seq;
  eng.init_seq(seq, std::max(max_ctx, max_len + 64));

  FILE* f_ids = fopen((out_dir + "/ids.bin").c_str(), "wb");
  FILE* f_taps = fopen((out_dir + "/taps.bin").c_str(), "wb");
  FILE* f_fh = fopen((out_dir + "/final_h.bin").c_str(), "wb");
  if (!f_ids || !f_taps || !f_fh) {
    fprintf(stderr, "Failed to open output files in %s\n", out_dir.c_str());
    return 1;
  }

  std::vector<SeqMeta> metas((size_t)n_seqs);
  std::vector<uint16_t> taps_buf((size_t)max_len * 5 * H);
  std::vector<uint16_t> fh_buf((size_t)max_len * H);

  // 1. Emit exact C++ DFlash-2 parity probe on sequence 0 before full sweep.
  if (seqs[0].ids.size() >= 32) {
    const int ctx_len = std::min<int>(64, (int)seqs[0].ids.size() - 16);
    eng.reset_seq(seq);
    eng.capture_distill_features(seq, seqs[0].ids.data(), ctx_len, taps_buf.data(), fh_buf.data());
    std::vector<int32_t> drafts;
    std::vector<float> conf;
    const int32_t anchor = seqs[0].ids[ctx_len];
    eng.mtp_draft(seq, anchor, 15, drafts, conf);
    FILE* fp = fopen((out_dir + "/probe.json").c_str(), "w");
    if (fp) {
      fprintf(fp, "{\n  \"seq_idx\": 0,\n  \"ctx_len\": %d,\n  \"anchor\": %d,\n  \"drafts\": [", ctx_len, anchor);
      for (size_t j = 0; j < drafts.size(); ++j) fprintf(fp, "%s%d", j ? ", " : "", drafts[j]);
      fprintf(fp, "],\n  \"conf\": [");
      for (size_t j = 0; j < conf.size(); ++j) fprintf(fp, "%s%.6f", j ? ", " : "", conf[j]);
      fprintf(fp, "]\n}\n");
      fclose(fp);
    }
    fprintf(stderr, "glimmer_distill_capture: wrote C++ parity probe (ctx_len=%d, anchor=%d, n_drafts=%zu)\n",
            ctx_len, anchor, drafts.size());
  }

  // 2. Capture all sequences
  const auto t0 = std::chrono::steady_clock::now();
  int64_t offset = 0;
  for (int i = 0; i < n_seqs; ++i) {
    const int len = (int)seqs[i].ids.size();
    eng.reset_seq(seq);
    eng.capture_distill_features(seq, seqs[i].ids.data(), len, taps_buf.data(), fh_buf.data());
    if (!write_exact(f_ids, seqs[i].ids.data(), (size_t)len * sizeof(int32_t)) ||
        !write_exact(f_taps, taps_buf.data(), (size_t)len * 5 * H * sizeof(uint16_t)) ||
        !write_exact(f_fh, fh_buf.data(), (size_t)len * H * sizeof(uint16_t))) {
      fprintf(stderr, "Write error at seq %d\n", i);
      return 1;
    }
    metas[i] = {offset, len, seqs[i].prompt_len};
    offset += len;
    if ((i + 1) % 50 == 0 || i + 1 == n_seqs) {
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      fprintf(stderr, "  captured %d/%d seqs (%lld tok, %.0f tok/s, %.1fs)\n",
              i + 1, n_seqs, (long long)offset, offset / std::max(dt, 1e-6), dt);
    }
  }
  fclose(f_ids);
  fclose(f_taps);
  fclose(f_fh);

  FILE* fm = fopen((out_dir + "/meta.bin").c_str(), "wb");
  int32_t hdr[3] = {n_seqs, H, 5};
  write_exact(fm, hdr, sizeof(hdr));
  write_exact(fm, &total_tokens, sizeof(total_tokens));
  write_exact(fm, metas.data(), metas.size() * sizeof(SeqMeta));
  fclose(fm);

  fprintf(stderr, "glimmer_distill_capture: DONE (%lld tokens -> %s)\n", (long long)total_tokens, out_dir.c_str());
  return 0;
}
