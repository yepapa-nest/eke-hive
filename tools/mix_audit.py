#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Language-mixing filter, audit: count the mixing spots of saved answers (per 1,000 characters) and replay the engine's filter state
(engine/include/hive/token_mask.h State::feed) over each answer's tokens, so that every spot is either "shifted — the model still wrote
it" or "not shifted" with the reason (a token on no list, a context the rules leave open). Gaps in the rules show up as the second kind.

    python3 tools/mix_audit.py --ckpt <checkpoint> --mask config/fn-cjk-mask.bin --context config/qwen-mix [--no-eng] result.json ...

result.json: {"5_rows": [{"content": ...}, ...]} — tools/hanja_eval.py, tools/mix_multiturn.py, tools/mix_tech.py, tools/mix_legit.py.
Spots: an ideograph or a letter of another script that begins inside a Korean sentence · a Latin word glued to Hangul (with or without
- . _ / , ~ · between) · a lowercase English word after Hangul and a space. Code spans are left out."""
import argparse, collections, json, re, struct, sys


def load(prefix, base, eng=True):
    ld = lambda f: set(struct.unpack("<%di" % (len(open(f, "rb").read()) // 4), open(f, "rb").read()))
    return dict(A=ld(base), K=ld(prefix + ".kor.bin"), G=ld(prefix + ".glue.bin"), E=ld(prefix + ".eng.bin") if eng else set(), C=open(prefix + ".ctx.bin", "rb").read())


def replay(L, ids, foreign0=False, kor_prompt=False):
    A, K, G, E, C = L["A"], L["K"], L["G"], L["E"], L["C"]
    kor = ke = kseen = lkor = peng = pkor = in_code = in_quote = qeng = False
    aeng = kor_prompt and not foreign0
    fo = foreign0; depth = 0; saved = (False, False, False); kor_u8 = 0; tags = []
    for t in ids:
        if t in A: tag = "A" if not fo else "a:foreign-passage"
        elif t in K:
            is_other = ((C[t] & 3) == 3) and not (C[t] & 32)
            if kor or pkor or (is_other and kor_prompt and kseen and not fo and not in_code and depth == 0):
                tag = "O" if is_other else "K"
            else:
                tag = "k:not-korean-context"
        elif t in E: tag = "E" if (ke or peng or qeng or aeng) else "e:after-letter-or-digit"
        elif t in G: tag = "G" if (ke or peng) else "g:after-letter-or-digit"
        else: tag = "-:unlisted"
        tags.append(tag)
        aeng = False; qeng = False
        c = C[t]; e = c & 3
        if e == 0 and (c & 4):
            if c & 16:
                kor_u8 = 1 if (c & 8) else 2
            elif kor_u8 > 0:
                step = 2 if (c & 8) else 1
                kor_u8 = 0 if kor_u8 <= step else kor_u8 - step
                if kor_u8 == 0:
                    kor = kseen = lkor = ke = True; fo = peng = pkor = False
            continue
        kor_u8 = 0
        is_pipe = (e == 2) and bool(c & 4) and bool(c & 8)
        is_fence = (e == 2) and bool(c & 8) and not bool(c & 4)
        is_quote = (e == 2) and bool(c & 4) and not bool(c & 8)
        was_kor = kor or pkor
        if c & 128: depth = 0; in_quote = False
        if c & 64 and depth > 0:
            depth -= 1
            if depth == 0: kor, ke, fo = saved; peng = pkor = False
        if c & 32:
            if depth == 0: saved = (kor, ke, fo)
            depth += 1
        if is_fence:
            in_code = not in_code; kor = ke = peng = pkor = lkor = in_quote = False
        elif e == 1:
            if c & 8: in_quote = not in_quote
            kor = True; kseen = True; lkor = True; fo = False; peng = pkor = False; ke = not (c & 16)
        elif is_quote:
            if c & 16:
                ke = peng = False
                if in_quote and kor_prompt and kseen and not fo and not in_code: qeng = True
            elif not in_quote:
                in_quote = True; ke = False
                if kor_prompt and kseen and not fo and not in_code: qeng = True
            else:
                in_quote = False
        else:
            if e == 2:
                kor = ke = False
                if c & 128:
                    was_prose = was_kor or lkor
                    lkor = False
                    if kor_prompt and kseen and was_prose and not fo and not in_code and depth == 0:
                        peng = pkor = True
                    else:
                        peng = pkor = False
                else:
                    if not is_pipe: lkor = False
                    peng = pkor = False
            elif e == 3:
                kor = ke = peng = pkor = lkor = False; fo = True
            elif (c & 8) and not kor and not pkor:
                fo = True
            if c & 16: ke = peng = False
    return tags


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt", required=True); ap.add_argument("--mask", required=True); ap.add_argument("--context", required=True)
ap.add_argument("--no-eng", action="store_true"); ap.add_argument("files", nargs="+")
args = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402
try:
    tok = AutoTokenizer.from_pretrained(args.ckpt)
except Exception:
    tok = AutoTokenizer.from_pretrained(args.ckpt, subfolder="tokenizer-compat")
L = load(args.context, args.mask, eng=not args.no_eng)
sim_replay = replay
isH = lambda c: 0xAC00 <= ord(c) <= 0xD7A3; isC = lambda c: 0x3400 <= ord(c) <= 0x9FFF or 0xF900 <= ord(c) <= 0xFAFF; isK = lambda c: 0x3040 <= ord(c) <= 0x30FF
def isX(c):
    o = ord(c); return c.isalpha() and o >= 0x0400 and not (isC(c) or isK(c) or isH(c) or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0x1E00 <= o <= 0x1EFF or 0xFF00 <= o <= 0xFFEF or 0x1D00 <= o <= 0x1DBF or 0x2070 <= o <= 0x214F or 0x1D400 <= o <= 0x1D7FF)
RESET = set("\n\r([{<「『“‘\"':=：|（【《〈［〔→⇒➜➔►▶`")
EXT = set("pdf txt doc docx xls xlsx ppt pptx hwp hwpx jpg jpeg png gif svg bmp webp heic mov avi mkv wav zip rar tar csv tsv json xml html htm css jsx tsx yaml yml toml ini log exe apk ipa dmg iso com net org dev app edu gov".split())
code = re.compile(r"```.*?```|`[^`]*`", re.S)
def spots(t):
    """(char index, kind) of mixing spots — the same definitions as the report"""
    out = []; kor = False; prev = ""; depth = 0
    for i, c in enumerate(t):
        if isC(c) and not (prev and isC(prev)) and kor: out.append((i, "han"))
        if isX(c) and not (prev and isX(prev)) and kor: out.append((i, "other"))
        if isH(c): kor = True
        elif c in RESET or isK(c) or isX(c): kor = False
        prev = c
    out += [(m.start(1), "glue") for m in re.finditer(r"[가-힣]([a-z]{2,}|[A-Z][a-z]{2,})", t)]
    out += [(m.start(1), "pglue") for m in re.finditer(r"[가-힣][-._/,~·]([a-z]{3,})", t) if m.group(1) not in EXT]
    out += [(m.start(1), "eng") for m in re.finditer(r"[가-힣][,.]? ([a-z]{3,})(?![A-Za-z0-9_\-./(])", t)]
    return out
def replay_text(t):
    enc = tok(t, add_special_tokens=False, return_offsets_mapping=True); ids = enc["input_ids"]
    return ids, enc["offset_mapping"], sim_replay(L, ids)
for f in args.files:
    d = json.load(open(f)); rows = d.get("5_rows") or d.get("off_rows") or d; cnt = collections.Counter(); ex = collections.defaultdict(list); n = 0
    for r in rows:
        t = code.sub(lambda m: " " * len(m.group(0)), r.get("content") or r.get("final") or ""); n += len(t)
        sp = spots(t)
        if not sp: continue
        ids, off, tags = replay_text(t)
        for i, kind in sp:
            j = next((k for k, (a, b) in enumerate(off) if a <= i < b), None)
            if j is None: j = next((k for k, (a, b) in enumerate(off) if b > i), len(ids) - 1)
            tag = tags[j]; key = (kind, "shifted" if tag in ("A", "K", "O", "E", "G") else tag)
            cnt[key] += 1
            if len(ex[key]) < 6: ex[key].append(t[max(0, i - 12):i + 10].replace("\n", "⏎") + " «" + tok.decode([ids[j]]).replace("\n", "⏎") + "»")
    print("==", f.split("/")[-1], "chars", n, "spots", sum(cnt.values()), "(%.3f per 1,000)" % (1000 * sum(cnt.values()) / max(n, 1)))
    for key, v in sorted(cnt.items(), key=lambda x: -x[1]): print("   %-6s %-24s %4d  %s" % (key[0], key[1], v, ex[key][:5]))
