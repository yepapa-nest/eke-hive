#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Offline GPMI v1 builder and self-test for DForkTree (arXiv:2611.12356) PMI rescoring.

Binary layout matches engine/include/hive/dfork_pmi.h:
  Header (64 bytes, little-endian):
    0..3   : b"GPMI"
    4..7   : version = 1 (u32)
    8..11  : vocab V (u32)
    12..15 : cap2 (u32, power of two)
    16..19 : cap_ab (u32, power of two)
    20..23 : cap3 (u32, power of two)
    24..31 : expected_storage (u64) = 2*V + 2*cap2 + 2*cap_ab + 2*cap3
    32..63 : reserved zero
  Payload (expected_storage * u64):
    log_p1[V] (f64 bitcast to u64), prev_cnt[V], keys2/vals2, keys_ab/vals_ab, keys3/vals3.
"""

import argparse
import array
import json
import math
import os
import struct
import sys
import tempfile
from collections import Counter

MAGIC = b"GPMI"
VERSION = 1
EMPTY_KEY = 0xFFFFFFFFFFFFFFFF
MASK64 = (1 << 64) - 1
LOAD_FACTOR = 0.70


def splitmix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def hash_pair(a: int, b: int) -> int:
    return splitmix64(((a & 0xFFFFFFFF) << 32) | (b & 0xFFFFFFFF))


def hash_triple(a: int, b: int, c: int) -> int:
    z = splitmix64((a + 0x9E3779B97F4A7C15) & MASK64)
    z = splitmix64((z ^ ((b + 0x9E3779B97F4A7C15) & MASK64)) & MASK64)
    z = splitmix64((z + c + 0x9E3779B97F4A7C15) & MASK64)
    return z


def next_pow2(n: int) -> int:
    if n <= 0:
        return 0
    cap = 16
    while cap * LOAD_FACTOR < n:
        cap <<= 1
    return cap


def pack_table(items: dict[int, int]) -> tuple[int, array.array, array.array]:
    cap = next_pow2(len(items))
    keys = array.array("Q", [EMPTY_KEY] * cap)
    vals = array.array("Q", [0] * cap)
    if cap == 0:
        return 0, keys, vals
    mask = cap - 1
    for k, v in items.items():
        if k == EMPTY_KEY:
            continue
        idx = k & mask
        while keys[idx] != EMPTY_KEY and keys[idx] != k:
            idx = (idx + 1) & mask
        keys[idx] = k
        vals[idx] += v
    return cap, keys, vals


def build_gpmi(sequences, vocab_size: int, out_path: str, min_count2: int = 2, min_count3: int = 3) -> dict:
    unigram = [0] * vocab_size
    prev_cnt = [0] * vocab_size
    c2: Counter[int] = Counter()
    cab: Counter[int] = Counter()
    c3: Counter[int] = Counter()
    total_toks = 0

    for seq in sequences:
        n = len(seq)
        for i in range(n):
            t = seq[i]
            if 0 <= t < vocab_size:
                unigram[t] += 1
                total_toks += 1
            if i >= 1:
                b = seq[i - 1]
                if 0 <= b < vocab_size and 0 <= t < vocab_size:
                    prev_cnt[b] += 1
                    c2[hash_pair(b, t)] += 1
            if i >= 2:
                a, b = seq[i - 2], seq[i - 1]
                if 0 <= a < vocab_size and 0 <= b < vocab_size and 0 <= t < vocab_size:
                    cab[hash_pair(a, b)] += 1
                    c3[hash_triple(a, b, t)] += 1

    f2 = {k: v for k, v in c2.items() if v >= min_count2}
    f3 = {k: v for k, v in c3.items() if v >= min_count3}
    fab = {k: v for k, v in cab.items() if v >= min_count3}

    cap2, k2, v2 = pack_table(f2)
    cap_ab, kab, vab = pack_table(fab)
    cap3, k3, v3 = pack_table(f3)

    denom = float(total_toks + vocab_size)
    log_p1 = array.array("Q", [0] * vocab_size)
    for t in range(vocab_size):
        lp = math.log((unigram[t] + 1.0) / denom)
        log_p1[t] = struct.unpack("<Q", struct.pack("<d", lp))[0]

    prev_arr = array.array("Q", prev_cnt)
    exp_storage = 2 * vocab_size + 2 * cap2 + 2 * cap_ab + 2 * cap3
    hdr = struct.pack("<4sIIIIIQ32s", MAGIC, VERSION, vocab_size, cap2, cap_ab, cap3, exp_storage, b"\x00" * 32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        log_p1.tofile(f)
        prev_arr.tofile(f)
        k2.tofile(f)
        v2.tofile(f)
        kab.tofile(f)
        vab.tofile(f)
        k3.tofile(f)
        v3.tofile(f)

    return {
        "total_tokens": total_toks,
        "vocab": vocab_size,
        "bigrams": len(f2),
        "trigrams": len(f3),
        "cap2": cap2,
        "cap_ab": cap_ab,
        "cap3": cap3,
        "bytes": 64 + exp_storage * 8,
    }


def iter_sequences(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s[0] in "[{":
                obj = json.loads(s)
                if isinstance(obj, list):
                    yield [int(x) for x in obj]
                elif isinstance(obj, dict):
                    for key in ("tokens", "ids", "token_ids", "input_ids"):
                        if key in obj and isinstance(obj[key], list):
                            yield [int(x) for x in obj[key]]
                            break
            else:
                yield [int(x) for x in s.replace(",", " ").split()]


def self_test() -> None:
    seqs = [[10, 20, 30, 40, 10, 20, 30, 50] * 10, [10, 20, 30, 40] * 15]
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "test.gpmi")
        info = build_gpmi(seqs, vocab_size=64, out_path=out, min_count2=2, min_count3=2)
        assert os.path.getsize(out) == info["bytes"]
        assert info["bigrams"] > 0 and info["trigrams"] > 0
        with open(out, "rb") as f:
            hdr = f.read(64)
        magic, ver, vocab, cap2, cap_ab, cap3, exp_st, _ = struct.unpack("<4sIIIIIQ32s", hdr)
        assert magic == MAGIC and ver == VERSION and vocab == 64
        assert exp_st == 2 * vocab + 2 * cap2 + 2 * cap_ab + 2 * cap3
    print("build_glimmer_pmi self-test PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build GPMI v1 table for DForkTree PMI rescoring")
    ap.add_argument("input", nargs="?", help="JSONL or whitespace-separated token-id sequences")
    ap.add_argument("--out", help="Output .gpmi path")
    ap.add_argument("--vocab-size", type=int, default=202048)
    ap.add_argument("--min-count2", type=int, default=2)
    ap.add_argument("--min-count3", type=int, default=3)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.input or not args.out:
        ap.error("input and --out are required unless --self-test is passed")
    info = build_gpmi(iter_sequences(args.input), args.vocab_size, args.out, args.min_count2, args.min_count3)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
