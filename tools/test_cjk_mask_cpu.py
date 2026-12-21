#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""tools/build_cjk_mask.py token classes (no tokenizer, no GPU): the unconditional list, the two context lists and the class byte the
engine follows (engine/include/hive/token_mask.h). Walks sample sentences piece by piece the way the engine does."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_cjk_mask import byte_table, classify, context_class, eng_word, glue_piece, han_lead_at, kor_u8_frag_class, other_script  # noqa: E402

fails = 0


def expect(ok, what):
    global fails
    if not ok:
        fails += 1
        print("FAIL:", what)


def kor_listed(t):   # the "kor" list: single-ideograph tokens (not on the unconditional list)
    return classify(t, single=True) == "han1"


def other_listed(t):   # non-CJK foreign scripts (Cyrillic, Thai, Arabic, ...): stored in kor.bin and split into slot 3 via ctx
    return classify(t, single=True) is None and any(other_script(c) for c in t)


def walk(pieces, foreign0=False, kor_prompt=False):
    """the engine's state (hive/token_mask.h State::feed and the row shifts), piece by piece: which pieces would be shifted —
    'A' unconditional list, 'K' Korean context, 'O' other-script context, 'G' right after Hangul, 'E' English word after Korean text, '.' none"""
    kor = kor_eng = kor_seen = line_kor = para_eng = para_kor = in_code = in_quote = quote_eng = False
    ans_eng = kor_prompt and not foreign0
    foreign, depth, saved = foreign0, 0, (False, False, False)
    out = []
    for p in pieces:
        if classify(p):
            tag = "." if foreign else "A"
        elif (kor or para_kor) and kor_listed(p):
            tag = "K"
        elif other_listed(p) and (kor or para_kor or (kor_prompt and kor_seen and not foreign and not in_code and depth == 0)):
            tag = "K"
        elif (kor_eng or para_eng or quote_eng or ans_eng) and eng_word(p):
            tag = "E"
        elif (kor_eng or para_eng) and glue_piece(p):
            tag = "G"
        else:
            tag = "."
        out.append(tag)
        ans_eng = quote_eng = False
        c = context_class(p)
        e = c & 3
        is_pipe = (e == 2) and bool(c & 4) and bool(c & 8)
        is_fence = (e == 2) and bool(c & 8) and not bool(c & 4)
        is_quote = (e == 2) and bool(c & 4) and not bool(c & 8)
        was_kor = kor or para_kor
        if c & 128:
            depth = 0
            in_quote = False
        if c & 64 and depth > 0:
            depth -= 1
            if depth == 0:
                kor, kor_eng, foreign = saved
                para_eng = para_kor = False
        if c & 32:
            if depth == 0:
                saved = (kor, kor_eng, foreign)
            depth += 1
        if is_fence:
            in_code = not in_code
            kor = kor_eng = para_eng = para_kor = line_kor = in_quote = False
        elif e == 1:
            if c & 8:
                in_quote = not in_quote
            kor, kor_seen, line_kor, foreign, para_eng, para_kor = True, True, True, False, False, False
            kor_eng = not (c & 16)
        elif is_quote:
            if c & 16:
                kor_eng = para_eng = False
                if in_quote and kor_prompt and kor_seen and not foreign and not in_code:
                    quote_eng = True
            elif not in_quote:
                in_quote = True
                kor_eng = False
                if kor_prompt and kor_seen and not foreign and not in_code:
                    quote_eng = True
            else:
                in_quote = False
        else:
            if e == 2:
                kor = kor_eng = False
                if c & 128:
                    was_prose = was_kor or line_kor
                    line_kor = False
                    if kor_prompt and kor_seen and was_prose and not foreign and not in_code and depth == 0:
                        para_eng = para_kor = True
                    else:
                        para_eng = para_kor = False
                else:
                    if not is_pipe:
                        line_kor = False
                    para_eng = para_kor = False
            elif e == 3:
                kor = kor_eng = para_eng = para_kor = line_kor = False
                foreign = True
            elif (c & 8) and not kor and not para_kor:
                foreign = True
            if c & 16:
                kor_eng = para_eng = False
    return "".join(out)


# class byte
for t, want in (("한글", 5), ("한 ", 1), (" ", 0), (",", 0), (".", 0), ("abc", 16), ("123", 16), ("而", 8), ("漢字", 8), ("(", 34), ("\n", 130), (":", 2),
                ("|", 14), (" |", 14), (" |\n", 142), ("→", 2), ("`", 2), ("```", 10), ("```python", 26), ("5", 16), ("한5", 17), ("é", 16), ("に", 3), ("при", 3), ("ทำ", 3), ("다(", 34), ("(가", 37), ("(漢", 35), ("한a", 17), ("a한", 5), ("\ufffd", 0),
                ("", 0), ("ℝ", 0), ("α", 0), ("ₙ", 0), (")", 64), (")의", 69), ("字)", 64), ("학)", 64), ("()", 2), (")(", 98), ("”", 64), ("“", 34),
                ("'", 2), ('"', 6), ("’", 0), ("한\n", 130)):
    expect(context_class(t) == want, f"context_class({t!r}) = {context_class(t)}, want {want}")
expect(context_class("", han_lead=True) == 8 and context_class("다", han_lead=True) == 1 and context_class("(", han_lead=True) == 35, "context_class: ideograph lead byte")
# incomplete pieces: E4–E9 lead bytes begin an ideograph; Hangul lead bytes, complete characters and continuation bytes do not
expect(han_lead_at("漢".encode()[:1]) == 0 and han_lead_at("漢".encode()[:2]) == 0 and han_lead_at("다".encode() + "漢".encode()[:1]) == 3, "han_lead_at: ideograph lead")
expect(han_lead_at("한".encode()[:2]) == -1 and han_lead_at("漢".encode()) == -1 and han_lead_at("漢".encode()[1:]) == -1 and han_lead_at(b"a") == -1 and han_lead_at("あ".encode()[:1]) == -1, "han_lead_at: others")
# Hangul UTF-8 byte fragments (U+AC00..U+D7A3 = EA B0 80 .. ED 9E A3)
ton = "톤".encode("utf-8")  # ed 86 a4
expect(kor_u8_frag_class(b" " + ton[:1]) == (4 | 16), "kor_u8_frag_class: 1B Hangul lead")
expect(kor_u8_frag_class(b" " + ton[:2]) == (4 | 8 | 16), "kor_u8_frag_class: 2B Hangul lead")
expect(kor_u8_frag_class(ton[1:2]) == 4 and kor_u8_frag_class(ton[1:]) == (4 | 8), "kor_u8_frag_class: 1B/2B cont")
expect(kor_u8_frag_class("漢".encode()[:1]) == 0 and kor_u8_frag_class("漢".encode()[:2]) == 0 and kor_u8_frag_class("あ".encode()[:2]) == 0, "kor_u8_frag_class: non-Hangul leads stay 0")
tb = byte_table()
expect(len(tb) == 256 and tb["a"] == 0x61 and tb["Ġ"] == 0x20 and sorted(tb.values()) == list(range(256)), "byte_table: the byte-level BPE alphabet")
# letters of formulas, units, Greek, jamo, full-width forms are not another script; Cyrillic, Thai, Arabic, Devanagari, Hebrew are
expect(not any(other_script(c) for c in "ℝℕℤℚℂℓₙᵢⁿ𝑥αβπΩㄱㅏＡa1é한漢あ"), "other_script: formula / Greek / jamo / Latin letters")
expect(all(other_script(c) for c in "пЖทअعש"), "other_script: Cyrillic, Thai, Devanagari, Arabic, Hebrew")
# glue pieces: Latin word pieces; single letters, capitals, digits, pieces with a leading space are not
expect(all(glue_piece(t) for t in ("staging", "didn", "report", "Within", "InBackground", "ToString", "OnClickListener", "https", "-simple", ".help", ".me", "_special", "/weather", ",museum", "/qu", "_ne", "período")), "glue_piece: word pieces")
expect(not any(glue_piece(t) for t in ("C", "SE", "S24", "WiFi", "ToDo", "eSIM", "n", "k", " staging", "i", "GB", "24", "한", "é", "pdf", "txt", "com", ".pdf", ".com", ".kr", ".py", "-x", ".Help", "..help", "- simple", "한글", "漢字")), "glue_piece: left alone")
# English words after Korean text: lowercase, leading space, three letters or more (plus 2-letter function words and 1-2 char rare non-Western Latin)
expect(all(eng_word(t) for t in (" basically", " later", " yesterday", " while", " git", " yester", " período", " política", " nguyên", " café", " dữ", " lạ", " eğ", " để", " so", " is", " in", " to", " of", " on", " by", " if", " it")), "eng_word: words")
expect(all(eng_word(t) for t in (" However", " Nobody", " Perhaps", " Basically", " Interesting", " Information", " Beautiful", " Technically", " Movement", " Sitting", " Running", " Waiting")), "eng_word: capitals that are not names")
expect(not any(eng_word(t) for t in ("later", " Python", " Galaxy", " Apple", " Google", " Samsung", " Tesla", " Korea", " Montesquieu", " Beijing", " Hawking", " Jinping", " Rowling", " Will", " May",
                                     " I", " API", " iPhone", " kg", " cm", " ls", " ms", " ok", " vs", " am", " pm", " db", " vm", " à", " é", " ü", " ö", " kcal", " rpm", " v2", " e-mail", " 한", " ", " Dream", " Music")), "eng_word: left alone")
# sentences, piece by piece
for pieces, want in ((["체", "계를", "习", "得", "하기"], "..KK."),                       # an ideograph inside a Korean word, and the one after it
                     (["손", "놀림을", " continued", "而", "而", "而"], "..EKKK"),          # an English word, then a run of ideographs: all shifted
                     (["선포", "되었다", ".", "崔", "泓"], "...KK"),                        # a sentence end keeps the context
                     (["무명", "(", "無", "名", ")", "으로"], "......"),                   # a reading in parentheses: single ideographs
                     (["유교", "(", "儒敎", ")", "의", " 儒敎"], "..A..A"),                 # a reading pays where it begins; back in Korean text again
                     (["노비", "(", "贱民", ")", "制度", "的", " 유지"], "..A.AK."),          # after the closing bracket: the Korean sentence again
                     (["學", "(", "배울", " 학", ")", " 校", "(", "학교", ")"], "........."),  # … or the passage the bracket was opened in
                     (["선조", "(", "宣祖", ")", "**", ":", "战时"], "..A...A"),             # a colon after the reading: outside the Korean context
                     (["조운", "(", "\n", "漕", ")", "制"], "......"),                    # a line break drops the bracket
                     (["번역", ":", "\n", "我是", "韩国", "人", "。"], "...A..."),          # a translated passage pays once
                     (["답", ":", " ", "こんにちは", "、", "元気", "ですか"], "...A..."),      # a Japanese answer pays once
                     (["こんにちは", "、", "元気", "ですか", "\n", "はい"], "A....."),        # … from its first token
                     (["엔지니어", "として", "勤", "めて"], ".A.."),                         # kana after Hangul: pays, then the passage goes on
                     (["|", " 정말", " |", " 本", " |"], "....."),                        # a table cell
                     (["좋네요", " →", " 今", "日"], "...."),                              # after an arrow
                     (["시간", "staging", "이"], ".G."),                                  # a Latin word glued to Hangul
                     (["생각보다", "-simple", "한"], ".G."),                               # … with a hyphen, a period, an underscore, a slash between
                     (["아마", ".", "help", "가"], "..G."),
                     (["왜", "_", "special", "한지"], "..G."),
                     (["제주도는", "/weather", "가"], ".G."),
                     (["보고서", ".pdf", " 파일"], "..."),                                 # a file extension
                     (["보고서", ".", "pdf", " 파일"], "...."),
                     (["무게는", " 5", "kg", ",", " 길이", " 30", "cm"], "......."),        # a unit after a number
                     (["전문가도", " Nobody", " 모른다"], ".E."),                           # a capital that is not a name
                     (["했습니다", ".", " However", " 이것은"], "..E."),
                     (["저는", " Python", " 과", " Galaxy", " 를"], "....."),              # names
                     (["준항성", "/qu", "asar", "의"], ".G.."),
                     (["표현한", " nguyên", "형"], ".E."),
                     (["총", " 3", " items"], "..."),                                     # (a number ends the context: the word after it is not shifted)
                     (["명령은", " `", "git", " status", "`", " 입니다"], "......"),        # a code span is not Korean prose
                     (["핵심은", " **", "attention", "**", " 입니다"], "..G.."),            # emphasis marks keep the context
                     (["남아", " didn", "'t", " 네요"], ".E.."),                          # an English word after Korean text
                     (["정책이", " later", " 부동산"], ".E."),
                     (["명령은", " git", " status", " 입니다"], ".E.."),                   # the first word pays, the words after it do not
                     (["영어로", " I", " am", " a", " student"], "....."),                # a capital begins the passage: nothing pays
                     (["무게는", " 300", " kcal", ",", " 5", " kg"], "......"),            # units
                     (["비타민", "C", "와", " 갤럭시", "S", "24"], "......"),               # product names
                     (["러시아어로", " ", "При", "вет"], "..K."),                          # a foreign word: its first piece only
                     (["실수", " ", "ℝ", "에서"], "....")):                               # a formula letter
    got = walk(pieces)
    expect(got == want, f"walk({''.join(pieces)!r}) = {got}, want {want}")
# a request that begins in a foreign passage ("mask_foreign_start"): nothing pays until the first Hangul syllable
expect(walk(["我是", "韩国", "人", "。", "\n", "你好"], foreign0=True) == "......", "walk: a Chinese answer from its first token")
expect(walk(["こんにちは", "、", "元気", "ですか"], foreign0=True) == "....", "walk: a Japanese answer from its first token")
expect(walk(["我是", "\n", "번역", ":", " 我是"], foreign0=True) == "....A", "walk: Hangul ends the passage the answer began in")
# Korean prompt paragraph-start continuation, dialogue quotes, and fenced code blocks (2026-12-05)
expect(walk(["## 1화. 제목", "\n\n", "The", " sky", " split"], kor_prompt=True) == "..G..", "walk: paragraph start after Korean heading shifts first English word only")
expect(walk(["이야기를 들었다.", "\n\n", "_that", "_", " 부임한"], kor_prompt=True) == "..G..", "walk: _that_ after newline shifted in Korean answer")
expect(walk(['"', "악마들이야.", '"', "\n\n", '"', "....", "啥", "?", '"'], kor_prompt=True) == "......K..", "walk: single ideograph inside Korean dialogue quotes shifted")
expect(walk(["한국어로", " ", '"', "hello", '"', "라고"], kor_prompt=True) == "......", "walk: quoted English mid-sentence stays unshifted")
expect(walk(["번역", ":", "\n", "我是", "韩国", "人"], kor_prompt=True) == "...A..", "walk: colon before newline still allows foreign translation")
expect(walk(["코드입니다.", "\n", "```python", "\n", "for", " i", " in", " range", "\n", "```", "\n", "설명입니다."], kor_prompt=True) == "............", "walk: fenced code block stays unshifted")
expect(walk(["The", " sky", " split", "\n\n", "And", " then"], kor_prompt=True) == "......", "walk: pure English answer (no Hangul seen) stays unshifted")
# Table bars, other-script cells, short rare-Latin leaks, CamelCase glue, and .me (2026-12-17)
expect(walk(["|", " 구분", " |", " 모델", " |", " бесплат", " 핵심", " |"], kor_prompt=True) == ".....K..", "walk: Cyrillic inside a Korean markdown table cell is shifted")
expect(walk(["|", " 정말", " |", " 本", " |"], kor_prompt=True) == ".....", "walk: single ideograph inside a table cell stays unshifted")
expect(walk(["|", " 미확인", " |", "\n\n", "**", " licensed", " 유념"], kor_prompt=True) == ".....E.", "walk: Korean table row restores para_eng after trailing bar + newline")
expect(walk(["|", " 한글", "\n", "|", " Name", " |", " Value", " |", "\n\n", "Note", " here"], kor_prompt=True) == "...........", "walk: pure English table row does not trigger para_eng after newline")
expect(walk(["어제자", " dữ", " liệu", "라"], kor_prompt=True) == ".E..", "walk: 2-char Vietnamese leak shifted")
expect(walk(["데이터로", " eğ", "it", "한"], kor_prompt=True) == ".E..", "walk: 2-char Turkish leak shifted")
expect(walk(["파리", " à", " la", " carte"], kor_prompt=True) == "....", "walk: Western European 1-char accent stays unshifted")
expect(walk(["위해", "InBackground", " 브라우저"], kor_prompt=True) == ".G.", "walk: 5+ char CamelCase glued to Hangul shifted")
expect(walk(["공공", "WiFi", " 및", " 도시락", "eSIM"], kor_prompt=True) == ".....", "walk: WiFi and eSIM glued to Hangul stay unshifted")
expect(walk(["가족", ".me", "ins", " 목록"], kor_prompt=True) == ".G..", "walk: .me glued to Hangul shifted")
expect(walk(["링크", " t", ".me", "/abc"], kor_prompt=True) == "....", "walk: ASCII domain t.me stays unshifted")
expect(walk(["При", "вет", "!", "\n", "Как"], foreign0=True, kor_prompt=False) == ".....", "walk: Russian prompt starts in foreign passage (unshifted)")
expect(walk(["한국어", " ", "(", "При", "вет", ")", "입니다"], kor_prompt=True) == ".......", "walk: parenthesized Russian gloss stays unshifted")
# ML5 European Latin & glued leaks + Tekken builder (--family ml5) & shipped artifacts
expect(walk(["개학은", " vergröß", "되지", " 않습니다"], kor_prompt=True) == ".E..", "walk: German vergröß after Korean shifted")
expect(walk(["해당 모델의", " portée", "는"], kor_prompt=True) == ".E.", "walk: French portée after Korean shifted")
expect(walk(["정리했습니다.", " técnico", "로는"], kor_prompt=True) == ".E.", "walk: Spanish técnico after Korean shifted")
expect(walk(["12일(화)입니다", ".photos", "\n\n", "다만"], kor_prompt=True) == ".G..", "walk: .photos glued to Hangul shifted")
expect(walk(["같은", " jev", " 계열", " предел", "에서도"], kor_prompt=True) == ".E.K.", "walk: Cyrillic предел after Korean shifted")
# 2-letter English function-word leaks in Korean prose ("메모에 so 있어요") while preserving .so and multi-word English
expect(walk(["메모에", " so", " 있어요"], kor_prompt=True) == ".E.", "walk: 2-letter ' so' after Korean shifted")
expect(walk(["따로", " so", " 있어"], kor_prompt=True) == ".E.", "walk: 2-letter ' so' before Korean shifted")
expect(walk(["메모에", "so", "있어요"], kor_prompt=True) == ".G.", "walk: bare glued 'so' after Hangul shifted")
expect(walk(["라이브러리", ".so", " 파일"], kor_prompt=True) == "...", "walk: .so extension stays unshifted")
expect(walk(["영어로", " I", " am", " in", " Seoul"], kor_prompt=True) == ".....", "walk: ' in' inside English phrase stays unshifted")
# Closing inline double-quotes after Hangul, Title-case EXT_KEEP glue ("Doc"), and leading-space English after opening JSON quote (2026-12-21)
expect(walk(["|", " 그걸", ' "', "제미나이", " 앱에서", '"', " remotely", "?"], kor_prompt=True) == "......E.", "walk: English adverb after closing Korean double-quote shifted")
expect(walk(["|", " 그걸", ' "제미나이', " 앱에서", '"', " remotely", "?"], kor_prompt=True) == ".....E.", "walk: odd quote inside Hangul token toggles quote parity")
expect(walk(["일정", " 정리해서", "Doc", "으로"], kor_prompt=True) == "..G.", "walk: Title-case 'Doc' glued to Hangul shifted")
expect(walk(["보고서", ".doc", " 파일"], kor_prompt=True) == "...", "walk: lowercase .doc extension stays unshifted")
expect(walk(["{", '"', "reason", '": "', "광고", '", "', "next", '": "', " masses", " 캠페인", '"}'], kor_prompt=True) == "........E..", "walk: leading-space English word after JSON opening quote shifted")
expect(walk([" recent", " 게이트가", " 268"], kor_prompt=True) == "E..", "walk: leading-space lowercase English at Korean answer start shifted")

import base64, hashlib, json, struct, subprocess, tempfile
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
with tempfile.TemporaryDirectory() as td:
    tdp = Path(td)
    vocab_pieces = [
        ("報告", 0), (" vergröß", 1), (".photos", 2), (" предел", 3), ("한글", 4), ("壳", 5),
    ]
    tek = {
        "config": {"default_num_special_tokens": 10, "default_vocab_size": 16},
        "special_tokens": [{"rank": i, "token_str": f"<S{i}>", "is_control": True} for i in range(10)],
        "vocab": [{"rank": r, "token_bytes": base64.b64encode(s.encode("utf-8")).decode("ascii")} for s, r in vocab_pieces],
    }
    (tdp / "tekken.json").write_text(json.dumps(tek))
    out_bin = tdp / "m.bin"
    ctx_pfx = tdp / "m-mix"
    subprocess.run([sys.executable, str(_ROOT / "tools" / "build_cjk_mask.py"), str(tdp), str(out_bin), "--family", "ml5", "--context", str(ctx_pfx)], check=True, capture_output=True)
    def read_ids(p):
        b = p.read_bytes()
        return set(struct.unpack(f"<{len(b)//4}i", b))
    expect(read_ids(out_bin) == {10}, "ml5 builder: unconditional multi-ideograph")
    expect(read_ids(Path(f"{ctx_pfx}.eng.bin")) == {11}, "ml5 builder: German vergröß in eng")
    expect(read_ids(Path(f"{ctx_pfx}.glue.bin")) == {12}, "ml5 builder: .photos in glue")
    expect(read_ids(Path(f"{ctx_pfx}.kor.bin")) == {13, 15}, "ml5 builder: Cyrillic + single Han in kor")
    ctx_b = Path(f"{ctx_pfx}.ctx.bin").read_bytes()
    expect(len(ctx_b) == 16 and (ctx_b[14] & 3) == 1 and (ctx_b[13] & 3) == 3, "ml5 builder: ctx class bytes")

ml5_man = _ROOT / "config" / "ml5-mix.json"
ml5_mask_man = _ROOT / "config" / "ml5-cjk-mask.bin.json"
if ml5_man.is_file() and ml5_mask_man.is_file():
    mm = json.loads(ml5_man.read_text())
    expect(mm["model_type"] == "ml5" and mm["vocab_size"] == 262144, "shipped ml5-mix.json metadata")
    for k, h in mm["sha256"].items():
        got_h = hashlib.sha256((_ROOT / "config" / f"ml5-mix.{k}.bin").read_bytes()).hexdigest()
        expect(got_h == h, f"shipped ml5-mix.{k}.bin sha256")
    bm = json.loads(ml5_mask_man.read_text())
    got_mh = hashlib.sha256((_ROOT / "config" / "ml5-cjk-mask.bin").read_bytes()).hexdigest()
    expect(got_mh == bm["mask_sha256"], "shipped ml5-cjk-mask.bin sha256")

qwen_man = _ROOT / "config" / "qwen-mix.json"
if qwen_man.is_file():
    qm = json.loads(qwen_man.read_text())
    expect(qm["model_type"] == "qwen4_moe" and qm["vocab_size"] == 248077, "shipped qwen-mix.json metadata")
    for k, h in qm["sha256"].items():
        got_h = hashlib.sha256((_ROOT / "config" / f"qwen-mix.{k}.bin").read_bytes()).hexdigest()
        expect(got_h == h, f"shipped qwen-mix.{k}.bin sha256")

glim_man = _ROOT / "config" / "glimmer-mix.json"
glim_mask_man = _ROOT / "config" / "glimmer-cjk-mask.bin.json"
if glim_man.is_file() and glim_mask_man.is_file():
    gm = json.loads(glim_man.read_text())
    expect(gm["model_type"] == "muse_glimmer" and gm["vocab_size"] == 202048, "shipped glimmer-mix.json metadata")
    for k, h in gm["sha256"].items():
        got_h = hashlib.sha256((_ROOT / "config" / f"glimmer-mix.{k}.bin").read_bytes()).hexdigest()
        expect(got_h == h, f"shipped glimmer-mix.{k}.bin sha256")
    gbm = json.loads(glim_mask_man.read_text())
    got_gmh = hashlib.sha256((_ROOT / "config" / "glimmer-cjk-mask.bin").read_bytes()).hexdigest()
    expect(got_gmh == gbm["mask_sha256"], "shipped glimmer-cjk-mask.bin sha256")
if fails:
    print(f"test_cjk_mask_cpu: {fails} failure(s)")
    sys.exit(1)
print("test_cjk_mask_cpu: passed")
