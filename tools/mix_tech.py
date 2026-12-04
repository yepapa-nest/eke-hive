#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Language-mixing filter, side effects on technical Korean prose.

    python3 tools/mix_tech.py <base> <out.json> [seed0=9000]

 40 Korean developer questions × 2 seeds (no thinking T0.7 / thinking low T1.0): does the filter
damage technical Korean prose? Reports keyword recall (the expected command / term appears in the answer), English words outside code
spans per 1,000 characters, code spans per answer."""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
base, out = sys.argv[1], sys.argv[2]; seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 9000
Q = [("git에서 방금 한 커밋 메시지를 고치는 방법 알려 줘.", ["commit --amend"]), ("git rebase와 merge의 차이를 설명해 줘.", ["rebase", "merge"]),
     ("파이썬 가상환경을 만들고 패키지를 설치하는 순서를 알려 줘.", ["venv", "pip install"]), ("파이썬 async/await가 뭔지 초보자에게 설명해 줘.", ["async", "await"]),
     ("docker 컨테이너와 이미지의 차이는?", ["docker"]), ("docker compose로 nginx와 postgres를 같이 띄우는 예시를 보여 줘.", ["nginx", "postgres", "services"]),
     ("리눅스에서 디스크 용량이 꽉 찼을 때 큰 파일을 찾는 명령은?", ["du"]), ("systemd 서비스가 죽었을 때 로그 보는 방법은?", ["journalctl"]),
     ("SQL에서 INNER JOIN과 LEFT JOIN의 차이를 예시로 설명해 줘.", ["JOIN"]), ("React에서 useState와 useEffect를 언제 쓰는지 알려 줘.", ["useState", "useEffect"]),
     ("자바스크립트에서 var, let, const 차이는?", ["var", "let", "const"]), ("타입스크립트의 interface와 type의 차이를 설명해 줘.", ["interface", "type"]),
     ("ssh 키를 만들어 서버에 등록하는 방법을 알려 줘.", ["ssh-keygen"]), ("crontab으로 매일 새벽 3시에 스크립트를 돌리려면?", ["crontab", "0 3 * * *"]),
     ("파이썬에서 리스트 컴프리헨션이 뭔지 예시와 함께 알려 줘.", ["for", "in"]), ("REST API와 GraphQL의 차이를 설명해 줘.", ["REST", "GraphQL"]),
     ("nginx 리버스 프록시 설정 예시를 보여 줘.", ["proxy_pass"]), ("쿠버네티스에서 pod와 deployment의 관계를 설명해 줘.", ["pod", "deployment"]),
     ("파이썬 pandas로 CSV를 읽어 평균을 구하는 코드를 보여 줘.", ["read_csv", "mean"]), ("C++에서 포인터와 참조의 차이는?", ["*", "&"]),
     ("러스트의 소유권 개념을 쉽게 설명해 줘.", ["let"]), ("자바의 static 메서드는 언제 쓰는 거야?", ["static"]),
     ("HTTP 상태 코드 404와 500의 차이는?", ["404", "500"]), ("CSS flexbox로 가운데 정렬하는 방법은?", ["justify-content", "align-items"]),
     ("파이썬에서 예외 처리 try/except를 쓰는 법을 알려 줘.", ["try", "except"]), ("npm과 yarn, pnpm의 차이를 간단히 알려 줘.", ["npm", "yarn", "pnpm"]),
     ("git stash는 언제 쓰는 거야?", ["stash"]), ("환경 변수를 .env 파일로 관리하는 방법을 알려 줘.", [".env"]),
     ("리눅스 chmod 755가 무슨 뜻이야?", ["755", "rwx"]), ("머신러닝에서 overfitting이 뭐고 어떻게 막아?", ["overfitting"]),
     ("LLM의 temperature와 top_p 파라미터가 뭘 하는 건지 설명해 줘.", ["temperature", "top_p"]), ("벡터 데이터베이스와 embedding을 쉽게 설명해 줘.", ["embedding"]),
     ("JWT 토큰 인증 흐름을 설명해 줘.", ["JWT"]), ("웹소켓과 HTTP 폴링의 차이는?", ["WebSocket"]),
     ("파이썬 데코레이터가 뭔지 예시로 알려 줘.", ["@", "def"]), ("grep으로 여러 파일에서 문자열을 찾는 방법은?", ["grep -r"]),
     ("tmux 기본 사용법을 알려 줘.", ["tmux"]), ("vim에서 저장하고 나가는 방법은?", [":wq"]),
     ("맥에서 brew로 프로그램을 설치하는 방법은?", ["brew install"]), ("깃허브 pull request 리뷰는 어떤 순서로 하는 게 좋아?", ["pull request"])]
def one(k):
    q, _ = Q[k % len(Q)]; think = k >= len(Q)
    kw = dict(reasoning_effort="low", temperature=1.0, top_p=0.95, top_k=20) if think else dict(reasoning_effort="none", temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
    body = {"model": "hive", "max_tokens": 1500, "messages": [{"role": "user", "content": q}], "seed": seed0 + k, **kw}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: d = json.load(r)
    return {"i": k, "q": q, "think": think, "content": d["choices"][0]["message"].get("content") or "", "finish": d["choices"][0].get("finish_reason")}
with ThreadPoolExecutor(8) as ex: rows = list(ex.map(one, range(2 * len(Q))))
code = re.compile(r"```.*?```|`[^`]*`", re.S); hit = tot = 0
for r in rows:
    for w in Q[r["i"] % len(Q)][1]: tot += 1; hit += w.lower() in r["content"].lower()
prose = [code.sub(" ", r["content"]) for r in rows]; n = sum(len(t) for t in prose) or 1
json.dump({"5_rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
print("tech: answers %d · keyword recall %d/%d · code spans %.1f per answer · prose English words %.1f per 1,000 chars (lowercase after Hangul+space %.2f) · empty %d" % (
    len(rows), hit, tot, sum(len(code.findall(r["content"])) for r in rows) / len(rows), 1000 * sum(len(re.findall(r"[A-Za-z]{3,}", t)) for t in prose) / n,
    1000 * sum(len(re.findall(r"[가-힣][,]? [a-z]{3,}", t)) for t in prose) / n, sum(1 for r in rows if not r["content"].strip())))
