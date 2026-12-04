#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Language mixing over a conversation.

    python3 tools/mix_multiturn.py <base> <out.json> [seed0=7000]

 10 Korean conversations × 10 turns (the model's own answers stay in the history), half without
thinking (temperature 0.7, presence 1.5) and half with thinking low (temperature 1.0): does mixing build up over the turns?"""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
base, out = sys.argv[1], sys.argv[2]; seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 7000
OPEN = ["다음 주에 3박 4일로 제주도 가족 여행을 가려고 해. 일정 좀 짜 줘.", "초등 6학년 딸이 과학 탐구 대회에 나가는데 주제를 뭘로 하면 좋을까?", "집에서 쓸 NAS를 사려는데 뭘 봐야 해?",
        "요즘 잠을 잘 못 자. 생활 습관을 어떻게 바꾸면 좋을까?", "중국 역사에서 한나라와 당나라는 뭐가 달랐어?", "아이랑 같이 볼 만한 일본 애니메이션 추천해 줘.",
        "퇴직연금이랑 연금저축 차이를 쉽게 설명해 줘.", "김장할 때 배추 절이는 방법 알려 줘.", "파이썬으로 가계부 프로그램을 만들고 싶은데 어디서부터 시작해?", "삼국지에서 제갈량이 유명한 이유가 뭐야?"]
FOLLOW = ["좀 더 자세히 알려 줘.", "그중에서 제일 중요한 걸 하나만 꼽는다면?", "초보자가 흔히 하는 실수는 뭐야?", "비용이나 시간은 얼마나 들어?", "표로 정리해 줄 수 있어?",
          "반대 의견도 있을 것 같은데?", "관련해서 알아 두면 좋은 용어를 설명해 줘.", "지금까지 내용을 세 줄로 요약해 줘.", "마지막으로 내가 오늘 당장 할 일을 알려 줘."]
def conv(k):
    think = k % 2 == 1
    kw = dict(reasoning_effort="low", temperature=1.0, top_p=0.95, top_k=20) if think else dict(reasoning_effort="none", temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
    msgs = [{"role": "system", "content": "너는 가족의 일을 돕는 한국어 비서다. 친근하고 간결하게 답한다."}]; turns = []
    for t in range(10):
        msgs.append({"role": "user", "content": OPEN[k] if t == 0 else FOLLOW[t - 1]})
        body = {"model": "hive", "max_tokens": 1200, "messages": msgs, "seed": seed0 + k * 100 + t, **kw}
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r: d = json.load(r)
        c = d["choices"][0]["message"].get("content") or ""
        msgs.append({"role": "assistant", "content": c}); turns.append({"conv": k, "turn": t, "think": think, "content": c, "finish": d["choices"][0].get("finish_reason")})
    return turns
with ThreadPoolExecutor(5) as ex: rows = [x for ts in ex.map(conv, range(10)) for x in ts]
json.dump({"5_rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
print("multiturn: %d turns · %d chars" % (len(rows), sum(len(r["content"]) for r in rows)))
