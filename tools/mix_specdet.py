#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Language-mixing filter under speculative decoding.

    python3 tools/mix_specdet.py <base> <out.json> [new|off] [concurrency=1]      (once with MTP, once with HIVE_DAEMON_ARGS=--no-mtp)
    python3 tools/mix_specdet.py cmp a.json b.json

 greedy answers (no thinking / thinking low) to requests that exercise the filter; run once with MTP and
once with --no-mtp: speculative decoding must give the same text as plain decoding with the filter on.   """
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
if sys.argv[1] == "cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3])); same = sum(1 for x, y in zip(a, b) if x["content"] == y["content"] and x["reasoning"] == y["reasoning"])
    print("speculative vs plain decode, filter on, greedy: %d/%d identical · tokens %d" % (same, len(a), sum(x["tokens"] or 0 for x in a)))
    for x, y in zip(a, b):
        if x["content"] != y["content"] or x["reasoning"] != y["reasoning"]:
            t, u = x["content"], y["content"]; i = next((k for k in range(min(len(t), len(u))) if t[k] != u[k]), min(len(t), len(u)))
            print("  DIFF", x["i"], x["mode"], "served", x["served"], y["served"], "|", repr(t[max(0, i - 30):i + 30]), "|", repr(u[max(0, i - 30):i + 30]))
    sys.exit(0 if same == len(a) else 1)
base, out = sys.argv[1], sys.argv[2]
arm = sys.argv[3] if len(sys.argv) > 3 else "new"   # new = the server default · off = "hanja_filter": false (control)
conc = int(sys.argv[4]) if len(sys.argv) > 4 else 1   # one request at a time: a batch's rows depend on what else is decoding
src = open(__file__.replace("mix_specdet.py", "mix_legit.py")).read(); ns = {}
exec("import re\n" + src[src.index("han = lambda"):src.index("def one(k):")], ns)
P = [q for _, q, _ in ns["T"]] + ["조선 후기 실학의 흐름을 한자 병기를 섞어 설명해 줘.", "한국어와 중국어, 일본어의 어순 차이를 예문과 함께 표로 정리해 줘.", "요즘 잠을 못 자. 생활 습관을 어떻게 바꾸면 좋을까?",
                                    "기후 변화가 한반도 농업에 미치는 영향을 반말 에세이로 써 줘.", "삼국지에서 제갈량이 유명한 이유가 뭐야?"]
def one(k):
    q = P[k % len(P)]; think = k >= len(P)
    body = {"model": "hive", "max_tokens": 500, "temperature": 0.0, "reasoning_effort": "low" if think else "none", "messages": [{"role": "user", "content": q}], **({"hanja_filter": False} if arm == "off" else {})}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: d = json.load(r)
    m = d["choices"][0]["message"]
    return {"i": k % len(P), "mode": "think" if think else "chat", "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "tokens": d.get("usage", {}).get("completion_tokens"), "served": d.get("hanja_filter_served")}
with ThreadPoolExecutor(conc) as ex: rows = list(ex.map(one, range(2 * len(P))))
json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
print("specdet: %d answers · %d tokens · filter served %s" % (len(rows), sum(r["tokens"] or 0 for r in rows), sorted(set(str(r["served"]) for r in rows))))
