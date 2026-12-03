#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Functional check of prefix reuse in conversations with pictures (HIVE_IMAGE_CKPT) over the OpenAI endpoint.

Every turn appends a new synthetic picture — four coloured quadrants — and asks for the four colours in reading order, so a
turn is right only if the picture was encoded at the right place with the right 2D positions. Turn 1 of a conversation is a
full read; every later turn continues the saved state (reasoning off: the live state; reasoning on: the prompt-end checkpoint,
because the previous answer's reasoning is not in the history). A last text-only turn asks for the top-left colour of every
screen (recall across the reused prefix). The same pictures are also asked one by one in fresh single-turn requests: the
control for "can the model read this picture at all".

Greedy text is not compared with a run without reuse: chunk boundaries and the online draft-depth gate move logits by rounding,
and a fresh read of the same prompt already diverges after a few dozen tokens (measured 2026-12-03, Hy4 Flash).

  python3 tools/image_reuse_check.py --base http://127.0.0.1:8430/v1 --out check.json

Exit status 1 if the reused turns score more than --margin below the fresh controls, or recall falls below --min-recall.
Pure standard library.
"""
import argparse, base64, json, random, re, struct, sys, time, urllib.request, zlib

PALETTE = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 60, 220), "yellow": (240, 220, 40),
           "black": (0, 0, 0), "white": (255, 255, 255)}
ASK = ("Screen {n}. Name the colours of its four quadrants in this order: top-left, top-right, bottom-left, bottom-right. "
       "Answer with exactly four colour words separated by commas.")


def png(quads: list[str], size: int = 448) -> str:
    half = size // 2
    top = bytes(PALETTE[quads[0]]) * half + bytes(PALETTE[quads[1]]) * half
    bottom = bytes(PALETTE[quads[2]]) * half + bytes(PALETTE[quads[3]]) * half
    raw = zlib.compress((b"\x00" + top) * half + (b"\x00" + bottom) * half, 9)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def filler(n: int, salt: str) -> str:
    out = [f"Reference notes ({salt})."]
    for i in range(n):
        out.append(f"Note {i}: the warehouse in sector {i % 17} stores {100 + i * 3} crates of item {chr(65 + i % 26)}{i}, "
                   f"checked on day {1 + i % 28} by inspector number {i * 7 % 53}; the aisle code is {i * 31 % 997:03d}.")
    return "\n".join(out)


def call(base: str, body: dict) -> tuple[str, float, int]:
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req) as r:
        resp = json.loads(r.read())
    return resp["choices"][0]["message"].get("content") or "", time.time() - t0, (resp.get("usage") or {}).get("prompt_tokens", 0)


def colours(text: str) -> list[str]:
    """One entry per comma-separated item: its palette word or "" — a word outside the palette costs only its own slot."""
    out = []
    for item in text.lower().replace("\n", ",").split(","):
        if item.strip():
            m = re.search("|".join(PALETTE), item)
            out.append(m.group(0) if m else "")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="hive")
    ap.add_argument("--salt", default=f"image-reuse-{int(time.time())}")
    ap.add_argument("--chat", type=int, default=6, help="conversations with reasoning off")
    ap.add_argument("--think", type=int, default=4, help="conversations with reasoning on")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--paragraphs", type=int, default=260)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--min-recall", type=float, default=0.9)
    a = ap.parse_args()
    rng = random.Random(20261203)
    names = list(PALETTE)
    score = {k: [0, 0] for k in ("first", "reused", "control", "recall")}
    walls = {"first": [], "reused": []}
    log = []
    plans = [("chat", "none", a.turns)] * a.chat + [("think", "high", max(2, a.turns * 5 // 8))] * a.think
    for ci, (kind, effort, turns) in enumerate(plans):
        sid = f"{a.salt}-{kind}-{ci}"
        common = {"model": a.model, "temperature": 0, "seed": 1, "stream": False, "reasoning_effort": effort, "hanja_filter": False}
        messages = [{"role": "system", "content": "You are a careful assistant.\n" + filler(a.paragraphs, sid)}]
        screens = []
        for t in range(turns):
            quads = [rng.choice(names) for _ in range(4)]
            screens.append(quads)
            user = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(quads)}},
                                                {"type": "text", "text": ASK.format(n=t + 1)}]}
            messages.append(user)
            text, wall, ptoks = call(a.base, {**common, "messages": messages, "max_tokens": 600 if kind == "think" else 40, "hive_session_id": sid})
            got = colours(text)[:4]
            hit = sum(x == y for x, y in zip(got, quads))
            key = "first" if t == 0 else "reused"
            score[key][0] += hit; score[key][1] += 4
            walls[key].append(wall)
            messages.append({"role": "assistant", "content": text})
            ctext, _, _ = call(a.base, {**common, "reasoning_effort": "none", "max_tokens": 40, "hive_session_id": f"{sid}-control-{t}",
                                        "messages": [{"role": "system", "content": f"You are a careful assistant ({sid}-control-{t})."},
                                                     {"role": "user", "content": [user["content"][0], {"type": "text", "text": ASK.format(n=1)}]}]})
            chit = sum(x == y for x, y in zip(colours(ctext)[:4], quads))
            score["control"][0] += chit; score["control"][1] += 4
            log.append({"conv": sid, "turn": t + 1, "want": quads, "got": text, "hit": hit, "control": ctext, "control_hit": chit,
                        "wall_s": round(wall, 3), "prompt_tokens": ptoks})
            print(f"{sid} turn {t + 1}: {hit}/4 (control {chit}/4) {wall:5.2f}s prompt {ptoks}", flush=True)
        messages.append({"role": "user", "content": "List the top-left colour of every screen so far, in order, as comma-separated colour words only."})
        text, wall, ptoks = call(a.base, {**common, "messages": messages, "max_tokens": 800 if kind == "think" else 60, "hive_session_id": sid})
        got = colours(text)[:turns]
        hit = sum(x == y[0] for x, y in zip(got, screens))
        score["recall"][0] += hit; score["recall"][1] += turns
        log.append({"conv": sid, "turn": "recall", "want": [s[0] for s in screens], "got": text, "hit": hit, "wall_s": round(wall, 3)})
        print(f"{sid} recall: {hit}/{turns} {wall:5.2f}s", flush=True)
    rate = {k: (v[0] / v[1] if v[1] else 0.0) for k, v in score.items()}
    med = {k: sorted(v)[len(v) // 2] if v else 0.0 for k, v in walls.items()}
    ok = rate["reused"] >= rate["control"] - a.margin and rate["recall"] >= a.min_recall
    summary = {"score": score, "rate": rate, "median_wall_s": med, "ok": ok}
    json.dump({"summary": summary, "turns": log}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"quadrants: first turn {score['first'][0]}/{score['first'][1]} · reused turns {score['reused'][0]}/{score['reused'][1]} "
          f"({rate['reused']:.1%}) · fresh control {score['control'][0]}/{score['control'][1]} ({rate['control']:.1%}) · "
          f"recall {score['recall'][0]}/{score['recall'][1]} ({rate['recall']:.1%})")
    print(f"median wall: first turn {med['first']:.2f}s · reused turn {med['reused']:.2f}s")
    print("IMAGE REUSE CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
