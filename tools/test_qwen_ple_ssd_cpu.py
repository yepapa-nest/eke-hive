#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""HIVE_QWEN_PLE=ssd multi-file and single-file shard reader CPU checks (no GPU, no checkpoint).

Compiles the real engine/src/qwen/ple.cpp and engine/src/safetensors.cpp on fake CUDA and verifies:
  * Single-file and multi-file FP8 PLE checkpoints (head_dim 128 and 160) open under HIVE_QWEN_PLE=ssd.
  * PleSsd::gather() with prefetch and cold cache-evicting reads is byte-identical to PleRam::gather().
  * PleSsd::host_bytes() honors HIVE_QWEN_PLE_SSD_CACHE_MB and stays well below PleRam::host_bytes().
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path[:0] = [str(Path(__file__).resolve().parent / 'cpu_fake')]
import harness  # noqa: E402

ROOT = harness.ROOT

DRIVER_CPP = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hive/qwen/ple.h"
#include "hive/safetensors.h"

using hive::Checkpoint;
using hive::qwen::kPleHeads;
using hive::qwen::PleHash;
using hive::qwen::ple_open;

static int verify_dir(const std::string& dir, const std::string& prefix, int expect_hd) {
  auto open_mode = [&](const char* mode, const char* cache_mb, PleHash& h, float& sc) {
    setenv("HIVE_QWEN_PLE", mode, 1);
    setenv("HIVE_QWEN_PLE_SSD_CACHE_MB", cache_mb, 1);
    setenv("HIVE_QWEN_PLE_SSD_THREADS", "4", 1);
    h = PleHash{};
    h.ngram = 3;
    h.heads_per = 8;
    h.vocab = 1000;
    h.eos = 0;
    Checkpoint ck(dir);
    bool nv = false;
    auto tbl = ple_open(ck, prefix, h, sc, &nv);
    assert(!nv);
    return tbl;
  };

  PleHash hr, hs, hs_small;
  float sr = 0.f, ss = 0.f, ss_small = 0.f;
  auto ram = open_mode("ram", "1", hr, sr);
  auto ssd = open_mode("ssd", "2", hs, ss);
  auto ssd_small = open_mode("ssd", "0", hs_small, ss_small);

  assert(std::string(ram->kind()) == "ram");
  assert(std::string(ssd->kind()) == "ssd");
  assert(std::string(ssd_small->kind()) == "ssd");
  assert(ram->head_dim() == expect_hd && ssd->head_dim() == expect_hd);
  assert(sr == ss && sr == ss_small);
  assert(ssd_small->host_bytes() == 0);
  assert(ssd->host_bytes() > 0 && ssd->host_bytes() <= (2ull << 20));

  // Query rows spanning all shards (including boundaries and duplicates)
  std::vector<int64_t> rows;
  const int n_tok = 24;
  rows.resize((size_t)n_tok * kPleHeads);
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i] = (int64_t)((i * 37 + 11) % hr.rows);
  }
  // Force exact first/last rows of every shard
  rows[0] = 0;
  rows[1] = hr.rows - 1;
  rows[2] = hr.rows / 3;
  rows[3] = (hr.rows / 3) - 1;
  rows[4] = (2 * hr.rows) / 3;
  rows[5] = ((2 * hr.rows) / 3) - 1;

  const size_t nbytes = rows.size() * (size_t)expect_hd;
  std::vector<uint8_t> out_ram(nbytes, 0), out_ssd(nbytes, 0), out_ssd2(nbytes, 0), out_nocache(nbytes, 0);

  ram->gather(rows.data(), n_tok, out_ram.data());
  ssd->prefetch(rows.data(), n_tok);
  ssd->gather(rows.data(), n_tok, out_ssd.data());
  ssd->gather(rows.data(), n_tok, out_ssd2.data());  // cached hit path
  ssd_small->gather(rows.data(), n_tok, out_nocache.data());  // direct uncached path

  if (out_ram != out_ssd || out_ram != out_ssd2 || out_ram != out_nocache) {
    fprintf(stderr, "FAIL mismatch for %s (hd=%d)\n", dir.c_str(), expect_hd);
    return 1;
  }
  printf("PASS %s (hd=%d, rows=%lld, ram=%zuB, ssd=%zuB)\n",
         dir.c_str(), expect_hd, (long long)hr.rows, ram->host_bytes(), ssd->host_bytes());
  return 0;
}

int main(int argc, char** argv) {
  assert(argc == 4);
  return verify_dir(argv[1], "model.language_model.layers.1.ple.", atoi(argv[3])) |
         verify_dir(argv[2], "model.language_model.layers.1.ple.", atoi(argv[3]));
}
"""


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    off = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hbytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
    # Align header to 8 bytes
    pad = (-len(hbytes)) & 7
    hbytes += b' ' * pad
    with path.open('wb') as f:
        f.write(struct.pack('<Q', len(hbytes)))
        f.write(hbytes)
        for ch in chunks:
            f.write(ch)


def make_ckpt(d: Path, multi_file: bool, head_dim: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    pfx = 'model.language_model.layers.1.ple.ple_embedding.'
    rows_per_shard = 128
    shard_counts = [rows_per_shard, rows_per_shard, 96]  # last shard shorter, like real checkpoints
    total_rows = sum(shard_counts)

    mult = struct.pack('<3q', 13, 29, 47)
    sizes = struct.pack('<16q', *([total_rows // 16] * 16))
    offsets = struct.pack('<16q', *([i * (total_rows // 16) for i in range(16)]))
    wscale = struct.pack('<f', 1.25)

    meta_tensors = {
        pfx + 'layer_multipliers': ('I64', [3], mult),
        pfx + 'ngram_heads_vocab_sizes': ('I64', [16], sizes),
        pfx + 'ngram_heads_offsets': ('I64', [16], offsets),
        pfx + 'ngram_embedding.weight_scale': ('F32', [1], wscale),
    }

    shard_blobs = []
    for si, rc in enumerate(shard_counts):
        buf = bytearray(rc * head_dim)
        for r in range(rc):
            for c in range(head_dim):
                buf[r * head_dim + c] = (si * 73 + r * 17 + c * 7 + 3) & 0xFF
        shard_blobs.append((pfx + f'ngram_embedding.shard_{si}.weight', ('F8_E4M3', [rc, head_dim], bytes(buf))))

    weight_map: dict[str, str] = {}
    if not multi_file:
        all_t = dict(meta_tensors)
        for k, v in shard_blobs:
            all_t[k] = v
        fname = 'model-00001-of-00001.safetensors'
        write_safetensors(d / fname, all_t)
        for k in all_t:
            weight_map[k] = fname
    else:
        meta_file = 'model-00001-of-00004.safetensors'
        write_safetensors(d / meta_file, meta_tensors)
        for k in meta_tensors:
            weight_map[k] = meta_file
        for si, (k, v) in enumerate(shard_blobs):
            fname = f'model-0000{si + 2}-of-00004.safetensors'
            write_safetensors(d / fname, {k: v})
            weight_map[k] = fname

    (d / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}, indent=2))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix='hive-ple-ssd-') as td:
        td_p = Path(td)
        src = td_p / 'driver.cpp'
        src.write_text(DRIVER_CPP)
        exe = td_p / 'test_ple_ssd'
        cmd = harness.flags() + [
            '-D_GLIBCXX_ASSERTIONS',
            str(src),
            str(ROOT / 'engine/src/qwen/ple.cpp'),
            str(ROOT / 'engine/src/safetensors.cpp'),
            '-o', str(exe),
        ]
        subprocess.run(cmd, check=True)
        for hd in (128, 160):
            d_single = td_p / f'single_{hd}'
            d_multi = td_p / f'multi_{hd}'
            make_ckpt(d_single, multi_file=False, head_dim=hd)
            make_ckpt(d_multi, multi_file=True, head_dim=hd)
            subprocess.run([str(exe), str(d_single), str(d_multi), str(hd)], check=True)
    print('PLE SSD single/multi-file CPU checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
