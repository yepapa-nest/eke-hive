#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Build the token lists of the answer-span language-mixing filter from the exact serving tokenizer.

Unconditional list (the output file): pure multi-ideograph tokens (spaces allowed) and tokens containing kana. Single ideographs and
incomplete UTF-8 pieces stay off it; this is not a strict Unicode ban. The filter changes the distribution only on requests it is on for.

    python3 tools/build_cjk_mask.py /models/Hy4-Flash config/hy4-cjk-mask.bin --family hy4
    HIVE_HY4_TOKEN_MASK=config/hy4-cjk-mask.bin  # hived_hy4 only

Context lists (--context PREFIX; engine/include/hive/token_mask.h — the Qwen runtime): single ideographs and other scripts, Latin word
pieces, English words, and one class byte per token for the state the engine follows over the output.

    python3 tools/build_cjk_mask.py /models/Qwen4-35B-A3B config/fn-cjk-mask.bin --family qwen4 --context config/qwen-mix
    HIVE_QWEN_TOKEN_MASK=config/fn-cjk-mask.bin  HIVE_QWEN_TOKEN_CTX=config/qwen-mix.ctx.bin
    HIVE_QWEN_TOKEN_MASK_KOR=config/qwen-mix.kor.bin  HIVE_QWEN_TOKEN_MASK_GLUE=config/qwen-mix.glue.bin  HIVE_QWEN_TOKEN_MASK_ENG=config/qwen-mix.eng.bin

    python3 tools/build_cjk_mask.py /models/NemoChonk-Nano-95B-A7B-Preview config/ml5-cjk-mask.bin --family ml5 --context config/ml5-mix
    HIVE_ML5_TOKEN_MASK=config/ml5-cjk-mask.bin  HIVE_ML5_TOKEN_CTX=config/ml5-mix.ctx.bin
    HIVE_ML5_TOKEN_MASK_KOR=config/ml5-mix.kor.bin  HIVE_ML5_TOKEN_MASK_GLUE=config/ml5-mix.glue.bin  HIVE_ML5_TOKEN_MASK_ENG=config/ml5-mix.eng.bin

Qwen3.8-Flash-Next and Qwen4-35B-A3B share one vocabulary (the shipped config/fn-cjk-mask.bin and config/qwen-mix.* serve both). Never
share lists between different tokenizers. Output is ascending little-endian int32 IDs.
"""
import argparse
import base64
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


def classify(text: str, single: bool = False):
    """'han' (≥ 2 ideographs, nothing else but spaces), 'kana' (any kana), or None; with single also 'han1' — any other token that
    holds an ideograph (a single ideograph, or ideographs beside punctuation / letters)"""
    if not text or "�" in text:
        return None
    if any(_in(c, KANA) for c in text):
        return "kana"
    core = [c for c in text if not c.isspace()]
    if len(core) >= 2 and all(_in(c, HAN) for c in core):
        return "han"
    if single and any(_in(c, HAN) for c in core):
        return "han1"
    return None


HANGUL = (0xAC00, 0xD7A3)
# characters that end the Korean context: a line break, an opening bracket or quote, a colon / equals sign, a table bar, an arrow (a
# reading, a table cell, a quoted or translated passage may follow). Kana and letters of other scripts end it as well (a foreign word that
# has begun goes on). Everything else keeps it: spaces, punctuation, sentence ends, Latin letters, digits, symbols — and ideographs, so
# that a run of single ideographs that broke through in a Korean sentence stays penalized. Measured 2026-12-04: with Latin letters and
# sentence ends ending the context, "손놀림을 continued而而而…" (one answer, 298 × 而) and "선포되었다.崔泓熙" passed unpenalized.
RESET = set("\n\r([{<「『“‘\"':=：|（【《〈［〔→⇒➜➔►▶`")   # (a backtick: a code span is not Korean prose)


def is_hangul(c):
    return HANGUL[0] <= ord(c) <= HANGUL[1]


def is_latin(c):
    """a Latin letter: ASCII, Latin-1 / Extended-A / -B (período, política) or the Vietnamese range (nguyên, chuyện)"""
    o = ord(c)
    return c.isalpha() and (o < 0x80 or 0xC0 <= o <= 0x24F or 0x1E00 <= o <= 0x1EFF)


# letters a Korean sentence does mix in although they are neither Hangul, Han, kana nor Latin: Greek, Hangul jamo, Vietnamese-range Latin,
# full-width forms, and the letters of formulas and units (ℝ ℓ · aₙ xⁿ · 𝑥 · phonetic extensions)
_NOT_OTHER = ((0x0370, 0x03FF), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF), (0x1E00, 0x1EFF), (0xFF00, 0xFFEF),
              (0x1D00, 0x1DBF), (0x2070, 0x209F), (0x2100, 0x214F), (0x1D400, 0x1D7FF))


def other_script(c):
    """a letter of a script a Korean sentence does not mix in (Cyrillic, Thai, Arabic, Devanagari, Hebrew, …)"""
    o = ord(c)
    if not c.isalpha() or o < 0x0370 or _in(c, HAN) or _in(c, KANA) or is_hangul(c):
        return False
    return not any(a <= o <= b for a, b in _NOT_OTHER)


LEAD_HAN = (0xE4, 0xE9)   # UTF-8 lead bytes of U+4000–9FFF: an incomplete piece ending in one begins an ideograph the vocabulary has no token for


OPENERS = "([{（［【《〈「『〔“"   # (‘ ’ are left out: ’ is the apostrophe of English text)
CLOSERS = ")]}）］】》〉」』〕”"


def context_class(text: str, han_lead: bool = False) -> int:
    """hive/token_mask.h class byte of a token (han_lead: the token ends in the lead byte of an ideograph — text is its complete part).
    bits 0–1: 1 the token leaves the output in Korean context (a Hangul syllable, and nothing after it that ends the context) · 2 it
    ends the context (RESET) · 3 it ends the context and begins a foreign passage (kana, a letter of another script, an ideograph after a
    RESET) · 0 it keeps the state; bit 2 (4): its last character is a Hangul syllable (when st==1), or straight double-quote end (when st==2);
    bit 3 (8): it holds an ideograph and nothing else that decides (when st==0), or toggles a ``` code fence (when st==2); bits 2+3 (12)
    with st==2: markdown table bar '|' (keeps line_kor across the bar so a Korean table row restores para_* after a newline); bit 4 (16): a
    Latin letter or a digit after its last Hangul; bit 5 (32): it opens a bracket that it does not close; bit 6 (64): it closes a bracket
    it did not open — the engine then restores the context the bracket was opened in, so only the characters after the closing bracket count;
    bit 7 (128): it holds a line break."""
    st, han, latin, depth, close, line = 0, False, False, 0, False, False
    fence = "```" in text
    quote_only = False
    pipe_only = False
    for c in list(text) + (["\u4e00"] if han_lead else []):
        if c == "\ufffd":
            continue
        if c in "\n\r":
            line = True
        if c in CLOSERS:
            if depth > 0:
                depth -= 1   # a pair inside the token: what it held stays decided as scanned (rare; "(a)" style pieces)
            else:
                close, st, han, latin, quote_only, pipe_only = True, 0, False, False, False, False
            continue
        if c in OPENERS:
            depth += 1
        if is_hangul(c):
            st, latin, quote_only, pipe_only = 1, False, False, False
        elif _in(c, KANA) or other_script(c):
            st, quote_only, pipe_only = 3, False, False
        elif _in(c, HAN):
            if st == 2:
                st, quote_only, pipe_only = 3, False, False
            elif st == 0:
                han = True
        elif c in RESET:
            if st != 3:
                if c == '"' and not line:
                    st, quote_only, pipe_only = 2, True, False
                elif c == "|" and not line and st != 2:
                    st, quote_only, pipe_only = 2, False, True
                elif c in "\n\r" and pipe_only:
                    st = 2
                else:
                    st, quote_only, pipe_only = 2, False, False
        elif is_latin(c) or (c.isascii() and c.isdigit()):
            latin = True
    if fence:
        return (2 | 8 | (16 if latin else 0) | (128 if line else 0))
    odd_q = not line and ((text.count('"') & 1) == 1)
    is_q = (st == 2 and quote_only and not line and '"' in text)
    odd_kor_quote = (st == 1 and odd_q)
    b2 = 4 if ((st == 1 and text and is_hangul(text[-1]) and not han_lead) or is_q or (st == 2 and pipe_only)) else 0
    b3 = 8 if ((st == 0 and han) or (st == 2 and pipe_only) or odd_kor_quote) else 0
    b4 = (0 if odd_q else 16) if is_q else (16 if latin else 0)
    return (st | b2 | b3 | b4 | (32 if depth > 0 else 0) | (64 if close else 0) | (128 if line else 0))


# file extensions and domain suffixes written right after a name ("보고서.pdf", "naver.com"): not English words glued into a sentence
EXT_KEEP = {"pdf", "txt", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "hwp", "hwpx", "jpg", "jpeg", "png", "gif", "svg", "bmp", "webp", "heic", "mp", "mov",
            "avi", "mkv", "wav", "zip", "rar", "tar", "gz", "csv", "tsv", "json", "xml", "html", "htm", "css", "js", "ts", "jsx", "tsx", "py", "md", "sh",
            "sql", "yaml", "yml", "toml", "ini", "log", "exe", "apk", "ipa", "dmg", "iso", "com", "net", "org", "kr", "co", "io", "ai", "dev", "app", "edu", "gov",
            "go", "rs", "rb", "cc", "hs", "kt", "pl", "db", "so", "id", "tv", "us", "uk", "jp", "cn", "de", "fr"}
GLUE_PUNCT = "-._/,~·"


def _latin_text(text):
    return bool(text) and all(c.isascii() or is_latin(c) for c in text)


def glue_piece(text: str) -> bool:
    """a Latin word piece with no leading space: two lowercase letters first ("staging", "tokenId"), or a capital and two lowercase
    ("Within"), or a 5+ char CamelCase identifier ("InBackground", "ToString"), or one of - . _ / , ~ · and two lowercase letters
    ("-simple", ".help", "_special", "/weather", "/qu" — 생각보다-simple한, 아마.help가). Single letters, capitals and 4-char brands
    ("C", "SE", "S24", "WiFi", "eSIM") are left alone — 비타민C, 아이폰SE, 제n항 — and so are file extensions and domain suffixes ("pdf", ".txt", "com")."""
    if len(text) < 2 or not _latin_text(text):
        return False
    if text[0] in GLUE_PUNCT:
        w = text[1:]
        return len(w) >= 2 and w.isalpha() and w.islower() and w not in EXT_KEEP
    if text in EXT_KEEP and text not in ENG_FUNC_2:
        return False
    a, b = text[0], text[1]
    if is_latin(a) and is_latin(b) and a.islower() and b.islower():
        return True
    if len(text) >= 3 and is_latin(a) and a.isupper() and is_latin(b) and b.islower():
        if is_latin(text[2]) and text[2].islower():
            return True
        if len(text) >= 5 and is_latin(text[2]) and text[2].isupper() and is_latin(text[3]) and text[3].islower():
            return True
    return False


# lowercase units written after a number and a space ("300 kcal"): not English words in a Korean sentence
ENG_KEEP = {"kcal", "cal", "kwh", "ppm", "ppb", "rpm", "fps", "mph", "kph", "bps", "kbps", "mbps", "gbps", "dpi", "ppi", "lux", "mol"}
# closed-class English words: with a capital they are still not names ("전문가도 Nobody 모른다", "했습니다. However 이것은")
ENG_FUNC = set("""the and but for nor yet not with from into onto upon over under about above below after before between among through during
without within against across along around behind beside beyond despite except inside outside toward towards until unless since because although
though whereas while when whenever where wherever whether which whoever whom whose what whatever why how however therefore thus hence moreover
furthermore nevertheless nonetheless otherwise meanwhile instead indeed anyway besides also just only even still already always never often
sometimes usually perhaps maybe probably really very quite rather too much many more most less least few several some any every each both either
neither none all such same other another this that these those there here then than now soon later again once twice ever almost enough
you your yours yourself they them their theirs themselves she her hers herself his him himself its itself our ours ourselves myself
who are was were been being have has had having does did doing done should would could might must shall cannot
someone somebody something anyone anybody anything everyone everybody everything nobody nothing nowhere somewhere anywhere everywhere
basically actually especially generally typically simply certainly definitely obviously clearly exactly really finally recently
currently eventually suddenly quickly slowly easily hardly nearly mostly mainly partly fully highly deeply truly totally completely
lots yes yeah okay sure""".split())
ENG_SUFFIX_ADV = ("ally", "ably", "ibly", "ously", "ively", "ently", "antly", "ingly", "edly")
ENG_SUFFIX = ("tion", "sion", "ment", "ness", "ful", "less", "ous", "ive", "able", "ible", "ity", "ance", "ence", "ing")
ENG_NAMES = {"beijing", "nanjing", "chongqing", "sterling", "fleming", "browning", "hawking", "darjeeling", "kipling", "pershing", "spalding",
             "wyoming", "reading", "manning", "harding", "downing", "keating", "activision", "progressive", "renaissance", "perseverance",
             "jinping", "lansing", "rowling"}


# Pure 2-letter lowercase English function words that leak into Korean prose (e.g. "메모에 so 있어요")
# while keeping short units/abbreviations (" kg", " cm", " ms", " ls", " am", " pm", " ok", " vs", " ai", " db", " vm") untouched.
ENG_FUNC_2 = frozenset({
    "so", "is", "to", "in", "on", "of", "at", "by", "as", "or", "if", "it",
    "be", "do", "up", "we", "he", "my", "an", "me", "us", "go",
})
# Non-Western-European Latin letters (Vietnamese, Turkish, East European): short 1-2 char lowercase tokens holding one (e.g. " dữ", " lạ",
# " eğ") are foreign leaks inside Korean prose, while Western European accents (" à", " é", " ü") stay outside the short-token rule.
_RARE_LATIN = frozenset("đơưăğışčřłőűćńśźżěůďťňșțţąę")


def is_rare_latin(c: str) -> bool:
    o = ord(c)
    return (0x1E00 <= o <= 0x1EFF) or (c in _RARE_LATIN)


def eng_word(text: str) -> bool:
    """an English word (or its first piece) with a leading space, three letters or more — plus pure 2-letter English function words
    (" so", " is", " to", " in", ...) and 1-2 char lowercase tokens carrying a Vietnamese / Turkish / East-European letter
    (" dữ", " lạ", " eğ"). Lowercase: " basically", " later", " yester", " período". With a capital only what is not a name: a
    closed-class word (" However", " Nobody") or a word with a derivational suffix (" Basically", " Interesting", " Information",
    " Sitting"); " Python", " Galaxy", " Apple", " I", " API" are left alone. Two-letter units and commands (" kg", " cm", " ls"),
    units and pieces with digits or symbols are left alone as well."""
    w = text[1:]
    if text[:1] != " " or not w or not w.isalpha() or not all(is_latin(c) for c in w):
        return False
    if w.islower():
        if len(w) >= 3:
            return w not in ENG_KEEP
        if w in ENG_FUNC_2:
            return True
        return any(is_rare_latin(c) for c in w)
    if len(w) >= 3 and w[0].isupper() and w[1:].islower() and w.isascii():
        lw = w.lower()
        if lw in ENG_NAMES:
            return False
        return lw in ENG_FUNC or (len(w) >= 7 and (lw.endswith(ENG_SUFFIX_ADV) or lw.endswith("ing"))) or (len(w) >= 8 and lw.endswith(ENG_SUFFIX))
    return False


def byte_table():
    """the byte-level BPE alphabet (GPT-2): vocabulary character → byte"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def han_lead_at(raw: bytes) -> int:
    """index of the trailing incomplete UTF-8 sequence when it begins an ideograph of U+4000–9FFF (its lead byte is E4–E9), else −1"""
    for k in range(1, min(3, len(raw)) + 1):
        b = raw[-k]
        if b < 0x80:
            return -1
        if b >= 0xC0:
            need = 2 if b < 0xE0 else 3 if b < 0xF0 else 4
            return len(raw) - k if k < need and LEAD_HAN[0] <= b <= LEAD_HAN[1] else -1
    return -1


def kor_u8_frag_class(raw: bytes) -> int:
    """Class byte for incomplete UTF-8 Hangul byte fragments (U+AC00..U+D7A3 = EA B0 80 .. ED 9E A3) using the unused e==0 & kCtxGlue(4) space:
      0x04 = pure 1-byte continuation (80..BF) · 0x0C = pure 2-byte continuation ·
      0x14 = trailing 1-byte Hangul lead (EA..ED, 2 bytes left) · 0x1C = trailing 2-byte Hangul lead (1 byte left); else 0."""
    if not raw:
        return 0
    if len(raw) in (1, 2) and all(0x80 <= b <= 0xBF for b in raw):
        return 4 if len(raw) == 1 else (4 | 8)
    if len(raw) >= 1 and 0xEA <= raw[-1] <= 0xED:
        return 4 | 16
    if len(raw) >= 2 and 0xEA <= raw[-2] <= 0xED and 0x80 <= raw[-1] <= 0xBF:
        b0, b1 = raw[-2], raw[-1]
        if (b0 == 0xEA and b1 >= 0xB0) or (b0 in (0xEB, 0xEC)) or (b0 == 0xED and b1 <= 0x9E):
            return 4 | 8 | 16
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=("hy4", "qwen", "qwen4", "ml5", "glimmer"), help="reject a checkpoint from another model family")
    parser.add_argument("--context", type=Path, metavar="PREFIX",
                        help="also write the context lists of hive/token_mask.h: PREFIX.kor.bin (single ideographs, ideograph lead bytes "
                             "and other scripts — penalized in Korean context), PREFIX.glue.bin (Latin word pieces without a leading space "
                             "— right after a Hangul syllable), PREFIX.eng.bin (lowercase English words with a leading space — the first "
                             "one after Korean text), PREFIX.ctx.bin (one class byte per token) and PREFIX.json (sizes and hashes)")
    parser.add_argument("--single", action="store_true",
                        help="also list every other token that holds an ideograph (single ideographs included): intended Chinese / Japanese "
                             "answers then have to beat the penalty at every character — measure tools/hanja_intent.py before serving it")
    args = parser.parse_args()
    tekken_path = args.checkpoint / "tekken.json"
    is_ml5 = args.family == "ml5" or (args.family is None and tekken_path.is_file() and not (args.checkpoint / "config.json").is_file())
    if is_ml5:
        if not tekken_path.is_file():
            parser.error(f"--family ml5 requires tekken.json under {args.checkpoint}")
        family = "ml5"
        td = json.loads(tekken_path.read_text())
        cfg = td.get("config", {})
        n_spec = int(cfg.get("default_num_special_tokens", 1000))
        n = int(cfg.get("default_vocab_size", n_spec + len(td.get("vocab", []))))
        tok = None
        tekken_raw = {}
        for item in td.get("vocab", []):
            tid = int(item["rank"]) + n_spec
            if 0 <= tid < n:
                tekken_raw[tid] = base64.b64decode(item["token_bytes"])
        tokenizer_file = tekken_path
    else:
        config = json.loads((args.checkpoint / "config.json").read_text())
        family = config.get("model_type", "unknown")
        expected = {"hy4": "hy_v4_flash", "qwen": "qwen4_exp", "qwen4": "qwen4_moe", "glimmer": "muse_glimmer"}
        if args.family and family != expected[args.family]:
            parser.error(f"--family {args.family} requires model_type {expected[args.family]}, got {family}")
        from transformers import AutoTokenizer
        try:
            tok = AutoTokenizer.from_pretrained(str(args.checkpoint), trust_remote_code=(family == "qwen4_moe"))
        except Exception:
            tok = AutoTokenizer.from_pretrained(str(args.checkpoint), subfolder="tokenizer-compat")
        n = len(tok)
        tekken_raw = None
        tokenizer_file = next((f for f in (args.checkpoint / "tokenizer.json", args.checkpoint / "tokenizer-compat" / "tokenizer.json") if f.is_file()), args.checkpoint / "tokenizer.json")
    ids, cnt = [], {"han": 0, "kana": 0, "han1": 0}
    kor, glue, eng, ctx, leads = [], [], [], bytearray(n), 0
    table = byte_table() if (args.context and not is_ml5) else None
    for i in range(n):
        if is_ml5:
            raw = tekken_raw.get(i)
            if raw is None:
                continue
            t0 = raw.decode("utf-8", "replace")
        else:
            raw = None
            t0 = tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        t = unicodedata.normalize("NFC", t0)
        k = classify(t, args.single)
        if k:
            ids.append(i)
            cnt[k] += 1
        if args.context:
            lead = -1
            if "\ufffd" in t0:   # an incomplete UTF-8 piece: ideograph lead or split Hangul byte fragment
                if is_ml5:
                    lead = han_lead_at(raw)
                else:
                    try:
                        raw = bytes(table[ch] for ch in tok.convert_ids_to_tokens(i))
                        if raw.decode("utf-8", "replace") == t0:
                            lead = han_lead_at(raw)
                        else:
                            raw = None
                    except (KeyError, TypeError):
                        raw = None
            if lead >= 0:
                ctx[i] = context_class(unicodedata.normalize("NFC", raw[:lead].decode("utf-8", "ignore")), han_lead=True)
                kor.append(i)
                leads += 1
                continue
            if raw is not None and "\ufffd" in t0:
                fc = kor_u8_frag_class(raw)
                if fc:
                    ctx[i] = fc
                    continue
            ctx[i] = context_class(t)
            if not k and t and "\ufffd" not in t:
                if classify(t, True) == "han1" or any(other_script(c) for c in t):
                    kor.append(i)
                elif eng_word(t):
                    eng.append(i)
                elif glue_piece(t):
                    glue.append(i)
    if args.context:
        files = {}
        for name, v in (("kor", kor), ("glue", glue), ("eng", eng)):
            files[name] = struct.pack(f"<{len(v)}i", *v)
            Path(f"{args.context}.{name}.bin").write_bytes(files[name])
        files["ctx"] = bytes(ctx)
        Path(f"{args.context}.ctx.bin").write_bytes(files["ctx"])
        Path(f"{args.context}.json").write_text(json.dumps({
            "model_type": family, "vocab_size": n, "tokens": {"kor": len(kor), "kor_lead_bytes": leads, "glue": len(glue), "eng": len(eng)},
            "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
            "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() if tokenizer_file.is_file() else None}, indent=2) + "\n")
        print(f"context lists: {len(kor)} tokens in Korean context ({leads} ideograph lead bytes), {len(glue)} Latin pieces right after "
              f"Hangul, {len(eng)} English words after Korean text · class table: {sum(1 for b in ctx if b & 3 == 1)} leave Korean context, "
              f"{sum(1 for b in ctx if b & 3 == 2)} end it, {sum(1 for b in ctx if b & 3 == 3)} begin a foreign passage, "
              f"{sum(1 for b in ctx if b & 8)} ideograph tokens, {sum(1 for b in ctx if b & 4)} end in Hangul → {args.context}.*.bin")
    data = struct.pack(f"<{len(ids)}i", *ids)
    args.output.write_bytes(data)
    manifest = {"model_type": family, "vocab_size": n, "rules": cnt,
                "mask_sha256": hashlib.sha256(data).hexdigest(),
                "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() if tokenizer_file.is_file() else None}
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"vocabulary {n}: {len(ids)} masked — multi-ideograph {cnt['han']}, with kana {cnt['kana']}, other ideograph tokens {cnt['han1']} → {args.output}")


if __name__ == "__main__":
    main()
