#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""HIVE_QWEN_PLE_SHARED=1 multi-process shared RAM PLE table CPU checks (no GPU, no checkpoint).

Compiles the real engine/src/qwen/ple.cpp and engine/src/safetensors.cpp on fake CUDA and verifies:
  * First process with HIVE_QWEN_PLE_SHARED=1 publishes the PLE table to shared memory.
  * Second process attaches to the same segment with 0 s copy and gathers byte-identical rows vs private RAM.
  * Works for both FP8 and NVFP4 PLE tables (head_dim 128).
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

int main(int argc, char** argv) {
  assert(argc == 4);  // dir prefix out_file
  PleHash h{};
  h.ngram = 3;
  h.heads_per = 8;
  h.vocab = 1000;
  h.eos = 0;
  Checkpoint ck(argv[1]);
  float sc = 0.f;
  bool nv = false;
  auto tbl = ple_open(ck, argv[2], h, sc, &nv);
  assert(std::string(tbl->kind()) == "ram");
  const int n_tok = 16;
  std::vector<int64_t> rows((size_t)n_tok * kPleHeads);
  for (size_t i = 0; i < rows.size(); ++i) rows[i] = (int64_t)((i * 29 + 7) % h.rows);
  std::vector<uint8_t> out((size_t)n_tok * kPleHeads * tbl->head_dim(), 0);
  tbl->gather(rows.data(), n_tok, out.data());
  FILE* f = std::fopen(argv[3], "wb");
  assert(f != nullptr);
  assert(std::fwrite(out.data(), 1, out.size(), f) == out.size());
  std::fclose(f);
  return 0;
}
"""


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]):
    header = {}
    off = 0
    chunks = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        chunks.append(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def make_fp8_ckpt(d: Path, prefix: str, rows_per_shard: int = 32, hd: int = 128):
    e = prefix + "ple_embedding."
    t = {
        e + "layer_multipliers": ("I64", [3], struct.pack("<3q", 131, 257, 521)),
        e + "ngram_heads_vocab_sizes": ("I64", [16], struct.pack("<16q", *([4] * 16))),
        e + "ngram_heads_offsets": ("I64", [16], struct.pack("<16q", *[i * 4 for i in range(16)])),
        e + "ngram_embedding.weight_scale": ("F32", [1], struct.pack("<f", 0.125)),
    }
    for si in range(2):
        raw = bytes(((si * 73 + r * 17 + c * 3) & 0xFF) for r in range(rows_per_shard) for c in range(hd))
        t[f"{e}ngram_embedding.shard_{si}.weight"] = ("F8_E4M3", [rows_per_shard, hd], raw)
    write_safetensors(d / "model.safetensors", t)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in t}}))


def make_nvfp4_ckpt(d: Path, prefix: str, rows_per_shard: int = 32, hd: int = 128):
    e = prefix + "ple_embedding."
    t = {
        e + "layer_multipliers": ("I64", [3], struct.pack("<3q", 131, 257, 521)),
        e + "ngram_heads_vocab_sizes": ("I64", [16], struct.pack("<16q", *([4] * 16))),
        e + "ngram_heads_offsets": ("I64", [16], struct.pack("<16q", *[i * 4 for i in range(16)])),
        e + "ngram_embedding.weight_scale_2": ("F32", [1], struct.pack("<f", 0.25)),
    }
    for si in range(2):
        raw = bytes(((si * 41 + r * 13 + c * 5) & 0xFF) for r in range(rows_per_shard) for c in range(hd // 2))
        sc = bytes(((si * 19 + r * 7 + c * 11) & 0xFF) for r in range(rows_per_shard) for c in range(hd // 16))
        t[f"{e}ngram_embedding.shard_{si}.weight"] = ("U8", [rows_per_shard, hd // 2], raw)
        t[f"{e}ngram_embedding.shard_{si}.weight_scale"] = ("F8_E4M3", [rows_per_shard, hd // 16], sc)
    write_safetensors(d / "model.safetensors", t)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in t}}))


def main():
    with tempfile.TemporaryDirectory(prefix="hive-ple-shm-") as td:
        tdp = Path(td)
        drv = tdp / "drv.cpp"
        exe = tdp / "drv"
        drv.write_text(DRIVER_CPP)
        subprocess.run(
            [
                "g++", "-std=c++20", "-O1", "-pthread",
                f"-I{ROOT}/tools/cpu_fake/include",
                f"-I{ROOT}/engine/include",
                f"-I{ROOT}/engine/third_party",
                str(drv),
                str(ROOT / "engine/src/qwen/ple.cpp"),
                str(ROOT / "engine/src/safetensors.cpp"),
                "-o", str(exe),
            ],
            check=True,
        )
        prefix = "model.language_model.layers.0.ple."
        for kind, mk in (("fp8", make_fp8_ckpt), ("nvfp4", make_nvfp4_ckpt)):
            ck = tdp / f"ckpt_{kind}"
            shm = tdp / f"shm_{kind}"
            ck.mkdir()
            shm.mkdir()
            mk(ck, prefix)
            out_priv = tdp / f"{kind}_priv.bin"
            out_p1 = tdp / f"{kind}_p1.bin"
            out_p2 = tdp / f"{kind}_p2.bin"

            env_priv = dict(os.environ, HIVE_QWEN_PLE="ram", HIVE_QWEN_PLE_SHARED="0")
            subprocess.run([str(exe), str(ck), prefix, str(out_priv)], env=env_priv, check=True, capture_output=True, text=True)

            env_shm = dict(os.environ, HIVE_QWEN_PLE="ram", HIVE_QWEN_PLE_SHARED="1", HIVE_QWEN_PLE_SHARED_DIR=str(shm))
            r1 = subprocess.run([str(exe), str(ck), prefix, str(out_p1)], env=env_shm, check=True, capture_output=True, text=True)
            assert "published to shared RAM" in r1.stderr, f"Expected publish log, got: {r1.stderr}"

            r2 = subprocess.run([str(exe), str(ck), prefix, str(out_p2)], env=env_shm, check=True, capture_output=True, text=True)
            assert "attached to shared RAM" in r2.stderr and "0 s copy" in r2.stderr, f"Expected attach log, got: {r2.stderr}"

            b_priv = out_priv.read_bytes()
            assert b_priv == out_p1.read_bytes(), f"{kind}: publisher bytes mismatch"
            assert b_priv == out_p2.read_bytes(), f"{kind}: attacher bytes mismatch"

    print("test_qwen_ple_shared_cpu: PASS (fp8 + nvfp4 publish/attach byte-identical)")


if __name__ == "__main__":
    main()
