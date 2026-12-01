#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Check the exact two-term E4M3 representation used by W8A16 decode, without CUDA or compilation.

This validates the numerical construction and fallback predicate; the CUDA implementation and MMA register layout are tested by
engine/tests/test_glm_mxfp8.cu on SM120. No throughput or GPU parity claim follows from this CPU check.
"""
import numpy as np

codes = np.arange(127, dtype=np.int32)
e, m = codes >> 3, codes & 7
values = np.where(e == 0, m * 2.**-9, (1 + m/8) * np.exp2(e-7)).astype(np.float32)


def fp8(x):
    a = np.abs(x)
    right = np.minimum(np.searchsorted(values, a), 126)
    left = np.maximum(right - 1, 0)
    dl, dr = a-values[left], values[right]-a
    choose_left = (dl < dr) | ((dl == dr) & ((left & 1) == 0))
    v = values[np.where(choose_left, left, right)]
    return np.copysign(v, x)


def split(x):
    exp = ((x.view(np.uint32) >> 23) & 255).max(axis=1).astype(np.int32)
    sh = np.clip(exp - 7, 4, 254)[:, None]
    with np.errstate(over='ignore', invalid='ignore'):
        hi = np.ldexp(fp8(np.ldexp(x, 127-sh)), sh-127)
        lo = np.ldexp(fp8(np.ldexp(x-hi, 131-sh)), sh-131)
        exact = np.isfinite(x).all(axis=1) & (x == hi+lo).all(axis=1)
    # Check equality over exact dyadic rationals (float64 covers the <= 8 significant bits of these sums), not just rounded FP32.
    np.testing.assert_array_equal(x[exact].astype(np.float64), hi[exact].astype(np.float64)+lo[exact].astype(np.float64))
    return exact


def main():
    rng = np.random.default_rng(20261201)
    # Every finite BF16 code at every position in its 32-element block, plus special-value fallback coverage.
    bits = np.arange(65536, dtype=np.uint32) << 16
    raw = bits.view(np.float32)
    totals = [0, 0]
    for shift in range(32):
        ok = split(np.roll(raw, shift).reshape(-1, 32))
        totals[0] += int(ok.sum()); totals[1] += int((~ok).sum())
    normal = rng.normal(size=(32768, 32)).astype(np.float32)
    normal = (normal.view(np.uint32) & np.uint32(0xffff0000)).view(np.float32)
    ok = split(normal)
    assert ok.mean() > .99, f'unexpected native coverage: {ok.mean()}'
    extreme = normal[:1024].copy()
    extreme[:, 0] = np.float32(2.**30); extreme[:, 1] = np.float32(2.**-40)
    assert not split(extreme).any(), 'wide exponent range must use the BF16 fallback'
    # Every finite E4M3 code at each native-eligible UE8M0 scale remains an exact normal BF16 weight (or zero).
    weights = np.ldexp(values[None, :], np.arange(10, 247, dtype=np.int32)[:, None]-127)
    assert np.isfinite(weights).all()
    assert not (weights.view(np.uint32) & 0xffff).any()
    print(f'MXFP8 split: PASS; all 65536 BF16 codes at 32 block offsets, {totals[0]} exact / {totals[1]} fallback blocks; '
          f'{ok.mean():.2%} native-eligible normal blocks; wide-range fallback and exact weight scaling verified')


if __name__ == '__main__': main()
