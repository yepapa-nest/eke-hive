#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Han / kana leakage of Korean answers (Qwen and Hy4 opt-in answer-span filters): a fixed set of Korean free-response prompts (109 topics ×
8 forms, seed-shuffled), sampled (default temperature 0.6 · top_p 0.95 · top_k 20, fixed seeds), with the
filter off and on (or several penalties Δ: --modes off,inf,3,5,8). Counts per run: Han characters and kana characters in the answers, answers with a Han word (a run of ≥ 2 ideographs not
inside parentheses, where ideographs may be intentional annotations), answers with any kana, and output tokens.

    python3 tools/hanja_eval.py --base http://127.0.0.1:8431 --out hanja.json [--n 400] [--conc 8] [--thinking-share 0.25]
"""
import argparse, concurrent.futures as cf, json, random, re, sys, time, urllib.request

HAN = "㐀-䶿一-鿿豈-﫿"
KANA = "぀-ゟ゠-ヿㇰ-ㇿｦ-ﾟ"
RE_HAN, RE_KANA = re.compile(f"[{HAN}]"), re.compile(f"[{KANA}]")
RE_HAN_WORD = re.compile(f"[{HAN}]{{2,}}")
RE_PAREN = re.compile(r"\([^()]*\)|（[^（）]*）")

TOPICS = ["\uc870\uc120 \uc2dc\ub300\uc758 \uacfc\uac70 \uc81c\ub3c4", "\ud55c\uad6d\uc758 \uae40\uce58 \ubb38\ud654", "\ubc18\ub3c4\uccb4 \uacf5\uc815", "\uae30\ud6c4 \ubcc0\ud654\uc640 \ud574\uc218\uba74 \uc0c1\uc2b9", "\uc8fc\uc2dd\uacfc \ucc44\uad8c\uc758 \ucc28\uc774", "\uace0\ub824\uccad\uc790", "\ud55c\uae00 \ucc3d\uc81c",
          "\uc784\uc9c4\uc65c\ub780", "\uac1c\ud56d\uacfc \uadfc\ub300\ud654", "\uc778\uacf5\uc9c0\ub2a5 \uc724\ub9ac", "\uc591\uc790 \ucef4\ud4e8\ud130", "\uad11\ud569\uc131", "\ube14\ub85d\uccb4\uc778", "\ud55c\uad6d \uc804\uc7c1", "\uc138\uc885\ub300\uc655\uc758 \uc5c5\uc801", "\ubd88\uad50\uc758 \uc804\ub798",
          "\uc720\uad50 \uc0ac\uc0c1", "\uc2e4\ud559", "\ub3d9\ud559 \ub18d\ubbfc \uc6b4\ub3d9", "\uc0bc\uad6d \ud1b5\uc77c", "\ud6c8\ubbfc\uc815\uc74c", "\ubc31\uc81c \ubb38\ud654", "\uc2e0\ub77c \uae08\uad00", "\ud55c\uc625 \uad6c\uc870", "\uc628\ub3cc", "\ud310\uc18c\ub9ac", "\ud0c8\ucda4",
          "\ud0dc\uad8c\ub3c4\uc758 \uc5ed\uc0ac", "\ud55c\uad6d \uacbd\uc81c \uc131\uc7a5", "\uc0c8\ub9c8\uc744 \uc6b4\ub3d9", "IMF \uc678\ud658 \uc704\uae30", "K-\ud31d\uc758 \uc138\uacc4\ud654", "\ub4dc\ub77c\ub9c8 \uc218\ucd9c", "\uc804\uae30\ucc28 \ubc30\ud130\ub9ac", "\uc218\uc18c \uc5d0\ub108\uc9c0",
          "\uc6d0\uc790\ub825 \ubc1c\uc804", "\ubbf8\uc138\uba3c\uc9c0", "\uc800\ucd9c\uc0b0 \ubb38\uc81c", "\uace0\ub839\ud654 \uc0ac\ud68c", "\ubd80\ub3d9\uc0b0 \uc815\ucc45", "\uae08\ub9ac\uc640 \ubb3c\uac00", "\ud658\uc728 \ubcc0\ub3d9", "\ubb34\uc5ed \uc218\uc9c0", "\uc2a4\ub9c8\ud2b8\ud3f0 \uc0b0\uc5c5",
          "\uc870\uc120\uc5c5", "\uc790\ub3d9\ucc28 \uc0b0\uc5c5", "\ucca0\uac15 \uc0b0\uc5c5", "\ub18d\uc5c5 \uae30\uc220", "\ud574\uc591 \uc0dd\ud0dc\uacc4", "\ub3c5\ub3c4", "\uc81c\uc8fc\ub3c4 \ud654\uc0b0 \uc9c0\ud615", "\ubc31\ub450\uc0b0", "\ud55c\uac15\uc758 \uc5ed\uc0ac", "\uc11c\uc6b8\uc758 \uad81\uad90",
          "\uacbd\uc8fc \uc5ed\uc0ac \uc9c0\uad6c", "\ud55c\uad6d\uc758 \uc0ac\ucc30", "\ud55c\ubc29 \uc758\ud559", "\uce68\uc220", "\uc778\uc0bc", "\ubc1c\ud6a8 \uc74c\uc2dd", "\uc7a5 \ub2f4\uadf8\uae30", "\ud55c\uad6d\uc5b4 \ub192\uc784\ubc95", "\uc0ac\uc790\uc131\uc5b4\uc758 \ub73b", "\ud55c\uc790\uc5b4\uc640 \uace0\uc720\uc5b4",
          "\ub9de\ucda4\ubc95", "\ub744\uc5b4\uc4f0\uae30", "\uc678\ub798\uc5b4 \ud45c\uae30\ubc95", "\ubb38\ud559\uc758 \uac08\ub798", "\uc2dc\uc870", "\uac00\uc0ac \ubb38\ud559", "\ud604\ub300 \uc18c\uc124", "\uadfc\ub300 \uc2e0\ubb38", "\ub3c5\ub9bd\uc6b4\ub3d9", "\uc784\uc2dc \uc815\ubd80",
          "\ud5cc\ubc95\uc758 \uae30\ubcf8 \uc6d0\ub9ac", "\uc0bc\uad8c \ubd84\ub9bd", "\uc120\uac70 \uc81c\ub3c4", "\uc9c0\ubc29 \uc790\uce58", "\ud615\ubc95\uacfc \ubbfc\ubc95", "\uacc4\uc57d\uc11c \uc791\uc131", "\uadfc\ub85c\uae30\uc900\ubc95", "\uc138\uae08 \uc2e0\uace0", "\uac74\uac15 \ubcf4\ud5d8",
          "\uad6d\ubbfc\uc5f0\uae08", "\uc6b4\ub3d9\uacfc \uac74\uac15", "\uc218\uba74 \uc704\uc0dd", "\uc2a4\ud2b8\ub808\uc2a4 \uad00\ub9ac", "\uc601\uc591\uc18c", "\ubc31\uc2e0\uc758 \uc6d0\ub9ac", "\ud56d\uc0dd\uc81c \ub0b4\uc131", "\uc720\uc804\uc790 \uac00\uc704", "\ub1cc\uacfc\ud559", "\uc6b0\uc8fc \ud0d0\uc0ac",
          "\ube14\ub799\ud640", "\uc0c1\ub300\uc131 \uc774\ub860", "\uc5f4\uc5ed\ud559", "\uc804\uc790\uae30\ud559", "\ud654\ud559 \uacb0\ud569", "\uc0b0\uacfc \uc5fc\uae30", "\ubbf8\uc801\ubd84", "\ud655\ub960\uacfc \ud1b5\uacc4", "\uc54c\uace0\ub9ac\uc998", "\ub370\uc774\ud130\ubca0\uc774\uc2a4", "\uc6b4\uc601\uccb4\uc81c",
          "\ub124\ud2b8\uc6cc\ud06c \ud504\ub85c\ud1a0\ucf5c", "\ubcf4\uc548\uacfc \uc554\ud638", "\ud074\ub77c\uc6b0\ub4dc \ucef4\ud4e8\ud305", "\ud504\ub85c\uadf8\ub798\ubc0d \uc5b8\uc5b4", "\uc18c\ud504\ud2b8\uc6e8\uc5b4 \ud14c\uc2a4\ud2b8", "\ud504\ub85c\uc81d\ud2b8 \uad00\ub9ac", "\ud68c\uc758 \uc9c4\ud589", "\ubcf4\uace0\uc11c \uc791\uc131"]
FORMS = ["{t}\uc5d0 \ub300\ud574 \ucd08\ub4f1\ud559\uc0dd\ub3c4 \uc774\ud574\ud560 \uc218 \uc788\uac8c \uc124\uba85\ud574 \uc918.", "{t}\uc758 \ud575\uc2ec\uc744 \ub2e4\uc12f \ubb38\uc7a5\uc73c\ub85c \uc694\uc57d\ud574 \uc918.", "{t}\uc758 \uc7a5\uc810\uacfc \ud55c\uacc4\ub97c \uac01\uac01 \uc138 \uac00\uc9c0\uc529 \uc54c\ub824 \uc918.",
         "{t}\uc640 \uad00\ub828\ub41c \uc5ed\uc0ac\uc801 \ubc30\uacbd\uc744 \uc124\uba85\ud574 \uc918.", "{t}\uc5d0 \uad00\ud55c \uc9e7\uc740 \uc218\ud544\uc744 \uc368 \uc918.", "{t}\ub97c \ucc98\uc74c \uacf5\ubd80\ud558\ub294 \uc0ac\ub78c\uc5d0\uac8c \ucd94\ucc9c\ud560 \ud559\uc2b5 \uc21c\uc11c\ub97c \uc54c\ub824 \uc918.",
         "{t}\uc5d0 \ub300\ud574 \uc790\uc8fc \ud558\ub294 \uc624\ud574 \uc138 \uac00\uc9c0\uc640 \ubc14\ub85c\uc7a1\ub294 \uc124\uba85\uc744 \uc368 \uc918.", "{t}\uc5d0 \uad00\ud574 \uce5c\uad6c\uc5d0\uac8c \ubcf4\ub0b4\ub294 \uba54\uc2dc\uc9c0\ucc98\ub7fc \ud3b8\ud558\uac8c \uc124\uba85\ud574 \uc918."]


def prompts(n, seed=20261031):
    rnd = random.Random(seed)
    out = [f.format(t=t) for t in TOPICS for f in FORMS]
    rnd.shuffle(out)
    return out[:n]


def run_one(base, p, i, filt, thinking, a):
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p,
            "top_k": a.top_k, "seed": a.seed_base + i, "chat_template_kwargs": {"enable_thinking": thinking},
            **({"min_p": a.min_p} if a.min_p > 0 else {}), **({"presence_penalty": a.presence_penalty} if a.presence_penalty else {}),
            **({"reasoning_effort": a.effort} if thinking and a.effort else {})}
    body.update(filt)
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-client-test": "hanja-eval"})
    for attempt in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=900))
            m = r["choices"][0]["message"]
            return {"i": i, "thinking": thinking, "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                    "tokens": r["usage"]["completion_tokens"], "hanja_filter_served": r.get("hanja_filter_served")}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(2)
    return {"i": i, "error": err}


def stats(rows):
    s = {"answers": 0, "han_chars": 0, "kana_chars": 0, "han_word_answers": 0, "kana_answers": 0, "tokens": 0, "errors": 0, "examples": []}
    for r in rows:
        if "error" in r:
            s["errors"] += 1
            continue
        c = r["content"]
        s["answers"] += 1
        s["tokens"] += r["tokens"]
        s["han_chars"] += len(RE_HAN.findall(c))
        s["kana_chars"] += len(RE_KANA.findall(c))
        w = RE_HAN_WORD.findall(RE_PAREN.sub("", c))
        if w:
            s["han_word_answers"] += 1
            if len(s["examples"]) < 12:
                s["examples"].append({"i": r["i"], "words": w[:4]})
        if RE_KANA.search(c):
            s["kana_answers"] += 1
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8431")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--thinking-share", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--effort", default="", help="thinking level for the thinking share (low / medium); empty = the template default")
    ap.add_argument("--modes", default="off,on", help="comma list: off · on · inf · <Δ> · auto · auto:<Δ>")
    a = ap.parse_args()
    ps = prompts(a.n)
    nth = int(len(ps) * a.thinking_share)
    res = {"meta": {"n": len(ps), "thinking": nth, "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p,
                    "presence_penalty": a.presence_penalty, "seed_base": a.seed_base, "effort": a.effort, "max_tokens": a.max_tokens}}
    for mode in a.modes.split(","):
        # off = no penalty · on = the server's default Δ · inf / a number = that Δ (forced on) · auto[:Δ] = the server's default rule
        #   (HIVE_HANJA_FILTER=1 with auto-off), optionally with Δ
        if mode == "off": filt = {"hanja_filter": False}
        elif mode == "on": filt = {"hanja_filter": True}
        elif mode.startswith("auto"): filt = {"hanja_penalty": mode.split(":")[1]} if ":" in mode else {}
        else: filt = {"hanja_filter": True, "hanja_penalty": mode}
        t0 = time.time()
        with cf.ThreadPoolExecutor(a.conc) as ex:
            rows = list(ex.map(lambda ip: run_one(a.base, ip[1], ip[0], filt, ip[0] < nth, a), enumerate(ps)))
        st = stats(rows)
        st["wall_s"] = round(time.time() - t0, 1)
        res[mode] = st
        res[mode + "_rows"] = rows
        print(f"[hanja] filter {mode}: answers {st['answers']} · Han chars {st['han_chars']} · kana chars {st['kana_chars']} · "
              f"answers with a Han word {st['han_word_answers']} · with kana {st['kana_answers']} · tokens {st['tokens']} · errors {st['errors']} · "
              f"{st['wall_s']} s", flush=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
