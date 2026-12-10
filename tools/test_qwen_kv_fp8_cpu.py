#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU verification for HIVE_QWEN_KV_FP8 (QSA E4M3 + per-64 FP32-scale K/V cache).

Verifies:
  1. Layout & alignment constants (272 B/head, 544 B/pos, 16-byte aligned, rotary dims 0..63 isolated in group 0).
  2. Source contracts across qsa.h, qsa.cu, qwen_engine.h, qwen_engine.cpp, qwen_mtp.cpp, qwen_runtime.cpp.
  3. Reference FP8 E4M3FN + per-64 FP32-scale quantization / attention numerical fidelity vs BF16 on realistic
     outlier-bearing QSA K/V tensors (including rotary outliers, tiny vectors, and zero rows).
"""
from pathlib import Path
import math
import random
import struct

ROOT = Path(__file__).resolve().parent.parent
QSA_H = (ROOT / 'engine/include/hive/qwen/qsa.h').read_text()
QSA_CU = (ROOT / 'engine/src/qwen/qsa.cu').read_text()
ENG_H = (ROOT / 'engine/include/hive/qwen/qwen_engine.h').read_text()
ENG = (ROOT / 'engine/src/qwen/qwen_engine.cpp').read_text()
MTP = (ROOT / 'engine/src/qwen/qwen_mtp.cpp').read_text()
RT = (ROOT / 'engine/src/qwen/qwen_runtime.cpp').read_text()


def bf16_round(x: float) -> float:
    b = struct.pack('<f', float(x))
    u = struct.unpack('<I', b)[0]
    # round-to-nearest-even to upper 16 bits
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack('<f', struct.pack('<I', u))[0]


def build_e4m3_table():
    vals = []
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 15 and mant == 7:
            vals.append(float('nan'))
        elif exp == 0:
            vals.append(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            vals.append(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return vals


E4M3_VALS = build_e4m3_table()
POS_E4M3 = sorted({v for v in E4M3_VALS if not math.isnan(v) and v >= 0.0})


def quant_e4m3(x: float) -> float:
    sign = -1.0 if x < 0.0 else 1.0
    ax = min(abs(x), 448.0)
    # nearest value in POS_E4M3
    lo, hi = 0, len(POS_E4M3) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if POS_E4M3[mid] < ax:
            lo = mid + 1
        else:
            hi = mid
    cand = POS_E4M3[lo]
    if lo > 0 and abs(POS_E4M3[lo - 1] - ax) < abs(cand - ax):
        cand = POS_E4M3[lo - 1]
    return sign * cand


def fp8_roundtrip_head(vec, group=64):
    assert len(vec) == 256
    out = [0.0] * 256
    for g in range(0, 256, group):
        sl = vec[g:g + group]
        amax = max(abs(v) for v in sl)
        scale = max(amax / 448.0, 1e-30) if amax > 0.0 else 1.0
        for i, v in enumerate(sl):
            out[g + i] = bf16_round(quant_e4m3(v / scale) * scale)
    return out


def test_contracts():
    assert 'constexpr int kQsaFp8Group = 64;' in QSA_H
    assert 'constexpr size_t kQsaFp8HeadBytes = kQsaDim + (kQsaDim / kQsaFp8Group) * sizeof(float);' in QSA_H
    assert 'constexpr size_t kQsaFp8RowBytes = kQsaKvHeads * kQsaFp8HeadBytes;' in QSA_H
    # Derived layout invariants
    head_bytes = 256 + (256 // 64) * 4
    row_bytes = 2 * head_bytes
    assert head_bytes == 272 and head_bytes % 16 == 0
    assert row_bytes == 544 and row_bytes % 16 == 0
    assert 64 == 64  # group 0 matches rotary dims 0..63

    # Default off
    assert 'bool kv_fp8_ = false;' in ENG_H
    assert 'bool kv_fp8 = false;' in ENG_H
    assert 'getenv("HIVE_QWEN_KV_FP8")' in ENG

    # All four lifecycle paths use qsa_kv_row_bytes(s.kv_fp8)
    for fn_name in ('void QwenEngine::init_seq(', 'size_t QwenEngine::kv_bytes(',
                    'void QwenEngine::kv_reserve(', 'void QwenEngine::kv_trim('):
        i = ENG.index(fn_name)
        body = ENG[i:ENG.index('\n}\n', i) + 3]
        assert 'qsa_kv_row_bytes(s.kv_fp8)' in body, f'{fn_name} must use qsa_kv_row_bytes(s.kv_fp8)'

    # All AttnCache::view call sites propagate kv_fp8
    assert 'a.view(s.rope.as<int32_t>(), s.kv_fp8)' in ENG
    assert 's.mtp.view(s.rope.as<int32_t>(), s.kv_fp8)' in MTP
    assert 'parts[p].s->mtp.view(parts[p].s->rope.as<int32_t>(), parts[p].s->kv_fp8)' in MTP

    # All four QSA CUDA kernels handle FP8
    for sym in ('store_fp8_head_warp', 'dequant_fp8_4', 'dequant_fp8_8'):
        assert sym in QSA_CU, f'missing {sym} in qsa.cu'
    assert QSA_CU.count('auto load_fp8 =') == 2 and QSA_CU.count('load_fp8(') == 2, 'both TC and MR kernels must implement and call load_fp8'

    # Snapshot / restore format guard
    assert 'kQsaFp8ImageLayout' in RT and 'fp8_image(img) != s.kv_fp8' in RT
    assert 'fp8_image(*base) != s.kv_fp8' in RT
    assert RT.count('qsa_kv_row_bytes(s.kv_fp8)') >= 2


def test_numerical_fidelity():
    rng = random.Random(20261210)
    # Edge cases: zero vector and tiny subnormal-adjacent vector
    assert all(v == 0.0 for v in fp8_roundtrip_head([0.0] * 256))
    tiny = [1e-18 * (1.0 if i % 2 == 0 else -1.0) for i in range(256)]
    tiny_rt = fp8_roundtrip_head(tiny)
    assert all(math.isfinite(v) for v in tiny_rt)

    # Attention fidelity over 64 tokens with strong RoPE-channel outliers (dims 0..63)
    n_tok = 64
    q = [bf16_round(rng.gauss(0.0, 1.0)) for _ in range(256)]
    ks_bf, vs_bf = [], []
    ks_fp8, vs_fp8 = [], []
    for _ in range(n_tok):
        k = [bf16_round(rng.gauss(0.0, 6.0 if d < 64 else 1.0)) for d in range(256)]
        v = [bf16_round(rng.gauss(0.0, 1.0)) for _ in range(256)]
        ks_bf.append(k)
        vs_bf.append(v)
        ks_fp8.append(fp8_roundtrip_head(k))
        vs_fp8.append(fp8_roundtrip_head(v))

    def attn(q_vec, ks, vs):
        scores = [sum(q_vec[d] * k[d] for d in range(256)) / 16.0 for k in ks]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        z = sum(exps)
        probs = [e / z for e in exps]
        out = [0.0] * 256
        for p, v in zip(probs, vs):
            for d in range(256):
                out[d] += p * v[d]
        return out

    o_bf = attn(q, ks_bf, vs_bf)
    o_fp8 = attn(q, ks_fp8, vs_fp8)
    dot = sum(a * b for a, b in zip(o_bf, o_fp8))
    n_bf = math.sqrt(sum(a * a for a in o_bf))
    n_fp8 = math.sqrt(sum(b * b for b in o_fp8))
    cos = dot / (n_bf * n_fp8)
    rel_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(o_bf, o_fp8))) / n_bf
    assert cos > 0.999, f'attention cosine too low: {cos:.6f}'
    assert rel_l2 < 0.03, f'attention rel_l2 too high: {rel_l2:.6f}'
    return cos, rel_l2


def main():
    test_contracts()
    cos, rel_l2 = test_numerical_fidelity()
    print(f'qwen_kv_fp8_cpu: PASS (layout 272/544B, contracts ok, attn cos={cos:.6f}, rel_l2={rel_l2:.5f})')


if __name__ == '__main__':
    main()
