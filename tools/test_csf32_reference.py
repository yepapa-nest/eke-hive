#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Generate CSF32 fixtures against a supplied official decoder, optionally run a prebuilt CPU test. Never compiles anything."""
import argparse
import ast
import functools
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import numpy as np


class Tensor:
    """The decoder's CPU tensor surface; avoids importing torch/vllm for numpy-only reference operations."""
    def __init__(self, data): self.data = np.asarray(data)
    @property
    def dtype(self): return self.data.dtype
    def numel(self): return self.data.size
    def reshape(self, *shape): return Tensor(self.data.reshape(*shape))
    def numpy(self): return self.data


def reference(path):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("_csf32_blocks", "_decode_csf_32x2")]
    if len(nodes) != 2: raise ValueError("reference must contain _csf32_blocks and _decode_csf_32x2")
    ns = {"np": np, "functools": functools, "torch": SimpleNamespace(Tensor=Tensor, uint8=np.dtype('u1'), uint16=np.dtype('<u2'), uint32=np.dtype('<u4'))}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns['_decode_csf_32x2']


def encode(rows, cols, mode, rng):
    bases = rng.integers(0, 241, rows, dtype=np.uint8)
    expected = np.empty((rows, cols), dtype=np.uint8)
    nibbles, pages, offsets, words = [], [], [], []
    tile = 0
    for tr in range(0, rows, 128):
        for tc in range(0, cols, 4):
            if tile % 32 == 0:
                origin = len(words)
                pages.append(2 * origin)
                offsets.append(0)
            for pair in (0, 2):
                c0 = tc + pair
                if c0 >= cols: continue
                width = min(2, cols - c0)
                for r0 in range(tr, min(rows, tr + 128), 32):
                    codes = rng.integers(0, 16, (32, width), dtype=np.uint8)
                    expected[r0:r0+32, c0:c0+width] = bases[r0:r0+32, None] + codes
                    nibbles.extend(codes.ravel().tolist())
                    cells = [2*r+c for r in range(32) for c in range(width)]
                    chosen = cells if mode == 'all' else ([p for p in cells if rng.random() < .15] if mode == 'some' else [])
                    for pos in chosen:
                        value = int(rng.integers(0, 256))
                        words.append((value << 8) | pos)
                        expected[r0 + pos//2, c0 + pos%2] = value
                    offsets.append(len(words) - origin)
            tile += 1
    n = np.asarray(nibbles, dtype=np.uint8)
    return [bases, n[::2] | (n[1::2] << 4), np.asarray(pages, dtype='<u4'), np.asarray(offsets, dtype='<u2'), np.asarray(words, dtype='<u2')], expected


def generate(ref, dest):
    rng = np.random.default_rng(20261201)
    hdr, data = {}, bytearray()
    def add(name, array, dtype):
        raw = array.tobytes()
        hdr[name] = {'dtype': dtype, 'shape': list(array.shape), 'data_offsets': [len(data), len(data)+len(raw)]}
        data.extend(raw)
    count = 0
    for rows, cols in ((32, 1), (96, 3), (128, 4), (160, 133), (4160, 5), (2048, 256), (4096, 128)):
        for mode in ('none', 'some', 'all'):
            streams, expected = encode(rows, cols, mode, rng)
            got = ref(*(Tensor(a) for a in streams))
            np.testing.assert_array_equal(got, expected)
            # The reference rejects these malformed streams; the C++ test has the matching negative checks.
            for which, at, value in ((0, 0, 241), (2, 0, 1), (3, 0, 1)):
                bad = [a.copy() for a in streams]; bad[which][at] = value
                try: ref(*(Tensor(a) for a in bad))
                except ValueError: pass
                else: raise AssertionError('reference accepted malformed stream')
            base = f'case{count}.'
            for name, arr, dtype in zip(('bases','codes','page_bases','offsets','exceptions'), streams, ('U8','U8','U32','U16','U16')):
                add(base+'weight_scale.csf32_'+name, arr, dtype)
            add(base+'weight', np.zeros((rows, cols*8), dtype=np.uint8), 'U8')
            add(base+'weight_scale_2', np.array(1., dtype='<f4'), 'F32')
            add(base+'expected', expected, 'U8')
            count += 1
    header = json.dumps(hdr, separators=(',', ':')).encode()
    # safetensors accepts arbitrary header lengths. Force the data start off both U16 and U32 alignment.
    header += b' ' * ((1 - (8 + len(header))) % 4)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'fixtures.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + data)
    (dest/'model.safetensors.index.json').write_text(json.dumps({'weight_map': dict.fromkeys(hdr, 'fixtures.safetensors')}))
    print(f'CSF32 reference: {count} byte-exact fixtures and {count*3} rejection checks passed', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference', required=True, type=Path)
    ap.add_argument('--binary', type=Path, help='prebuilt test_csf32_cpu; omitted = reference/fixture checks only')
    ap.add_argument('--fixtures', type=Path, help='retain generated fixture checkpoint here')
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix='csf32-ref-') as tmp:
        dest = args.fixtures or Path(tmp)
        generate(reference(args.reference), dest)
        if args.binary: subprocess.run([str(args.binary.resolve()), str(dest.resolve())], check=True)
        else: print('C++ comparison not run: supply --binary after building on the test host.')


if __name__ == '__main__': main()
