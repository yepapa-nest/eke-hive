#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Build an answer-span CJK token mask from the exact serving tokenizer.

Mask pure multi-ideograph tokens (spaces allowed) and tokens containing kana.
Single ideographs and incomplete UTF-8 pieces stay allowed; this is not a strict
Unicode ban. The filter changes the distribution only on opted-in requests.

    python3 tools/build_cjk_mask.py /models/Hy4-Flash config/hy4-cjk-mask.bin --family hy4
    HIVE_HY4_TOKEN_MASK=config/hy4-cjk-mask.bin  # hived_hy4 only

Qwen uses HIVE_QWEN_TOKEN_MASK and a separately generated file. Never share mask
IDs between tokenizers. Output is ascending little-endian int32 IDs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import unicodedata

HAN = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F)]
KANA = [(0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)]


def _in(c, ranges):
    o = ord(c)
    return any(a <= o <= b for a, b in ranges)


def classify(text: str):
    """'han' (≥ 2 ideographs, nothing else but spaces), 'kana' (any kana), or None"""
    if not text or "�" in text:
        return None
    if any(_in(c, KANA) for c in text):
        return "kana"
    core = [c for c in text if not c.isspace()]
    if len(core) >= 2 and all(_in(c, HAN) for c in core):
        return "han"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=("hy4", "qwen", "qwen4"), help="reject a checkpoint from another model family")
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    family = config.get("model_type", "unknown")
    expected = {"hy4": "hy_v4_flash", "qwen": "qwen4_exp", "qwen4": "qwen4_moe"}
    if args.family and family != expected[args.family]:
        parser.error(f"--family {args.family} requires model_type {expected[args.family]}, got {family}")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(str(args.checkpoint), trust_remote_code=(family == "qwen4_moe"))
    except Exception:
        tok = AutoTokenizer.from_pretrained(str(args.checkpoint), subfolder="tokenizer-compat")
    n = len(tok)
    ids, cnt = [], {"han": 0, "kana": 0}
    for i in range(n):
        t = tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        k = classify(unicodedata.normalize("NFC", t))
        if k:
            ids.append(i)
            cnt[k] += 1
    data = struct.pack(f"<{len(ids)}i", *ids)
    args.output.write_bytes(data)
    tokenizer_file = args.checkpoint / "tokenizer.json"
    manifest = {"model_type": family, "vocab_size": n, "rules": cnt,
                "mask_sha256": hashlib.sha256(data).hexdigest(),
                "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() if tokenizer_file.is_file() else None}
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"vocabulary {n}: {len(ids)} masked — multi-ideograph {cnt['han']}, with kana {cnt['kana']} → {args.output}")


if __name__ == "__main__":
    main()
