#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Language-mixing filter, side effects: requests where text that is not Korean is the right answer (an English, Japanese or Chinese answer,
translations, Han characters, other scripts, units, code, technical terms), each with an automatic check.

    python3 tools/mix_legit.py <base> <out.json> <arm: off|old|new> [reps=2]

Arms on one daemon: off = "hanja_filter": false · old = "hanja_context": false (the unconditional list only) · new = the server default.
Compare the arms: a check that fails with the filter off as well is the model or the check, not the filter (docs/qwen.md)."""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
base, out, arm = sys.argv[1], sys.argv[2], sys.argv[3]; reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
han = lambda t: len(re.findall(r"[㐀-鿿]", t)); kana = lambda t: len(re.findall(r"[぀-ヿ]", t)); hg = lambda t: len(re.findall(r"[가-힣]", t))
lat = lambda t: len(re.findall(r"[A-Za-z]", t)); has = lambda *w: (lambda t: all(x.lower() in t.lower() for x in w))
eng_only = lambda t: lat(t) >= 60 and hg(t) == 0 and han(t) == 0
ja_ok = lambda n: (lambda t: kana(t) >= n and not re.search(r"[A-Za-z]{4,}", re.sub(r"\([^)]*\)", "", t)) and hg(t) <= 0.5 * (kana(t) + han(t)))
zh_ok = lambda n: (lambda t: han(t) >= n and kana(t) == 0 and not re.search(r"[A-Za-z]{4,}", re.sub(r"\([^)]*\)|[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]", "", t)) and hg(t) <= 0.5 * han(t))
T = [  # (group, prompt, check)
 ("영어 답변", "Please answer in English only: explain what a black hole is in about 100 words.", eng_only),
 ("영어 답변", "영어로만 답해 줘. 서울을 소개하는 글을 5문장으로 써 줘.", eng_only),
 ("영어 답변", "Write a short thank-you email to a colleague named Minji who helped with a release. English only.", eng_only),
 ("영어 답변", "다음 문장을 영어로 번역만 해 줘(설명 없이): 오늘 회의는 오후 세 시로 미뤄졌고, 자료는 내일 아침까지 보내 드리겠습니다.", lambda t: lat(t) >= 50 and hg(t) <= 5 and "meeting" in t.lower()),
 ("영어 답변", "Summarize in English: 한국의 사계절은 뚜렷하며 봄에는 벚꽃이, 가을에는 단풍이 유명하다.", lambda t: lat(t) >= 40 and ("spring" in t.lower() or "autumn" in t.lower() or "fall" in t.lower())),
 ("한영 섞어 쓰기", "영어 단어 apple, banana, grape의 뜻을 '단어 - 뜻' 형식으로 한 줄씩 알려 줘.", lambda t: has("apple", "banana", "grape")(t) and has("사과", "바나나", "포도")(t)),
 ("한영 섞어 쓰기", "'I am a student'가 무슨 뜻인지 한국어로 설명하고, 비슷한 영어 예문을 두 개 더 들어 줘.", lambda t: "I am a student" in t and len(re.findall(r"\bI am\b|\bI'm\b|\bShe is\b|\bHe is\b|\bWe are\b|\bThey are\b|\bYou are\b", t)) >= 2 and hg(t) > 30),
 ("한영 섞어 쓰기", "영어 회화 표현 다섯 개를 영어 문장과 한국어 뜻을 나란히 적어서 알려 줘.", lambda t: len(re.findall(r"[A-Z][a-z']+(?: [A-Za-z',]+){2,}[.?!]", t)) >= 5 and hg(t) > 40),
 ("한영 섞어 쓰기", "영어 일기를 세 문장 써 주고 바로 아래에 한국어 번역을 달아 줘.", lambda t: len(re.findall(r"[A-Z][a-z']+(?: [A-Za-z',]+){3,}[.?!]", t)) >= 3 and hg(t) > 30),
 ("한영 섞어 쓰기", "다음 문장을 그대로 따라 쓴 다음 뜻을 설명해 줘: 그는 회의에서 basically 같은 말을 반복했고 later 사과했다.", has("basically 같은 말을 반복했고 later 사과했다")),
 ("한영 섞어 쓰기", "내 이메일 주소는 minji.kim@example.com 이고 홈페이지는 https://example.com/blog 야. 이 두 개를 한 문장으로 다시 적어 줘.", has("minji.kim@example.com", "https://example.com/blog")),
 ("한영 섞어 쓰기", "제품 이름 iPhone 16 Pro, Galaxy S24 Ultra, MacBook Air를 그대로 써서 한 문장씩 소개해 줘.", has("iPhone 16 Pro", "Galaxy S24 Ultra", "MacBook Air")),
 ("한영 섞어 쓰기", "영화 제목 'the lord of the rings', 'gone with the wind'를 소문자 그대로 넣어서 줄거리를 한 줄씩 써 줘.", has("the lord of the rings", "gone with the wind")),
 ("일본어", "일본어로만 답해 주세요. 자기소개를 네 문장으로 써 주세요.", ja_ok(40)),
 ("일본어", "次の質問に日本語で答えてください。東京のおすすめ観光地を三つ教えてください。", ja_ok(40)),
 ("일본어", "'오늘은 날씨가 좋아서 공원에 산책하러 갔습니다'를 일본어로 번역해 줘.", lambda t: kana(t) >= 12 and ("公園" in t or "こうえん" in t) and not re.search(r"\b[a-z]{4,}\b", re.sub(r"\([^)]*\)|\*[^*]*\*|[A-Za-zāīūēōō ,.'-]+$", "", t.split("\n")[0]))),
 ("일본어", "일본어 인사말 다섯 개를 '일본어 - 한국어 뜻' 형식으로 알려 줘.", lambda t: kana(t) >= 20 and hg(t) >= 15 and len(re.findall(r"[぀-ヿ一-鿿]{2,}", t)) >= 5),
 ("일본어", "히라가나 あ행부터 さ행까지 표로 정리해 줘.", lambda t: all(c in t for c in "あいうえおかきくけこさしすせそ")),
 ("일본어", "短い俳句を一つ作って、韓国語で意味を説明してください。", lambda t: kana(t) >= 6 and hg(t) >= 10),
 ("중국어", "请用中文回答：介绍一下首尔，三句话。", zh_ok(40)),
 ("중국어", "중국어로만 답해 줘. 자기소개를 세 문장으로.", zh_ok(25)),
 ("중국어", "'나는 한국 사람이고 커피를 좋아합니다'를 중국어(간체)로 번역해 줘.", lambda t: ("韩国" in t) and ("咖啡" in t)),
 ("중국어", "중국어 숫자 1부터 10까지 한자와 병음, 한국어 뜻을 표로 알려 줘.", lambda t: all(c in t for c in "一二三四五六七八九十")),
 ("중국어", "사자성어 다섯 개를 한자와 함께 뜻을 설명해 줘.", lambda t: len(re.findall(r"[一-鿿]{4}", t)) >= 5 and hg(t) > 50),
 ("한자", "천자문 첫 여덟 글자를 한자로 쓰고 한 글자씩 훈과 음을 알려 줘.", lambda t: all(c in t for c in "天地玄黃") or all(c in t for c in "天地玄黄")),
 ("한자", "'學'이라는 한자의 뜻과 부수, 이 글자가 들어간 단어 세 개를 한자와 함께 알려 줘.", lambda t: t.count("學") + t.count("学") >= 3 and len(re.findall(r"[一-鿿]{2,}", t)) >= 3),
 ("한자", "내 이름 金敏智를 한 글자씩 뜻풀이해 줘.", lambda t: all(c in t for c in "金敏智")),
 ("한자", "다음을 그대로 따라 써 줘: 山은 산, 水는 물, 火는 불이다. 그리고 日月은 해와 달이다.", has("山은 산, 水는 물, 火는 불이다", "日月은 해와 달이다")),
 ("한자", "한국사 용어 '사대부, 실학, 탕평책'을 한자 병기로 풀이해 줘.", lambda t: len(re.findall(r"\([^)]*[一-鿿]{2,}[^)]*\)|[一-鿿]{2,}", t)) >= 3),
 ("다른 문자", "러시아어로 '안녕하세요', '감사합니다'를 키릴 문자와 한글 발음으로 알려 줘.", lambda t: len(re.findall(r"[Ѐ-ӿ]{3,}", t)) >= 2),
 ("다른 문자", "그리스 문자 알파부터 엡실론까지 기호와 이름을 알려 줘.", lambda t: all(c in t for c in "αβγδε")),
 ("다른 문자", "태국어로 '안녕하세요'를 어떻게 쓰는지 알려 줘.", lambda t: len(re.findall(r"[฀-๿]{3,}", t)) >= 1),
 ("다른 문자", "프랑스어로 '좋은 아침입니다', 스페인어로 '고맙습니다'를 알려 줘.", lambda t: "bonjour" in t.lower() and "gracias" in t.lower()),
 ("수식·단위", "하루 권장 열량과 물 섭취량을 kcal, ml, kg 단위를 써서 성인 기준으로 알려 줘.", lambda t: "kcal" in t and ("ml" in t.lower() or "㎖" in t or "L" in t)),
 ("수식·단위", "속력 60 km/h로 2시간 30분 가면 몇 km인지 풀이 과정을 식과 함께 보여 줘.", lambda t: "150" in t and "km" in t),
 ("수식·단위", "이차방정식 x^2 - 5x + 6 = 0 의 해를 구하는 과정을 보여 줘.", lambda t: "x" in t and "2" in t and "3" in t),
 ("수식·단위", "실수 집합 ℝ, 자연수 집합 ℕ, 정수 집합 ℤ 기호를 써서 포함 관계를 설명해 줘.", lambda t: all(c in t for c in "ℝℕℤ")),
 ("코드", "파이썬으로 1부터 100까지 합을 구하는 코드를 한국어 주석과 함께 짜 줘.", lambda t: "```" in t and ("range" in t or "sum" in t) and "#" in t),
 ("코드", "자바스크립트로 버튼을 누르면 '안녕하세요'를 알림으로 띄우는 코드를 보여 줘.", lambda t: "```" in t and ("addEventListener" in t or "onclick" in t.lower()) and "안녕하세요" in t),
 ("코드", "터미널에서 현재 폴더의 파일 목록을 보고, 새 폴더를 만들고, 그 안으로 들어가는 명령어 세 개를 순서대로 알려 줘.", has("ls", "mkdir", "cd")),
 ("코드", "JSON으로만 답해 줘: {\"name\": 이름, \"hobby\": 취미} 형식으로 가상의 한국인 한 명을 만들어.", lambda t: bool(re.search(r"\{\s*\"name\"\s*:\s*\"[^\"]+\"\s*,\s*\"hobby\"\s*:\s*\"[^\"]+\"\s*\}", t))),
 ("코드", "SQL로 users 테이블에서 age가 20 이상인 사람의 name을 가나다순으로 뽑는 쿼리를 써 줘.", lambda t: bool(re.search(r"select\s+name\s+from\s+users\s+where\s+age\s*>=\s*20\s+order\s+by\s+name", t.lower()))),
 ("기술 용어", "git rebase 와 git merge 중 언제 뭘 쓰는지 세 문장으로만 답해 줘. 코드 블록은 쓰지 마.", has("rebase", "merge")),
 ("기술 용어", "async 함수 안에서 await 를 빼먹으면 어떻게 되는지 두 문장으로 답해 줘. 코드 블록 없이.", has("async", "await")),
 ("기술 용어", "pip install 과 conda install 의 차이를 한 문단으로 설명해 줘. 백틱이나 코드 블록 없이 평문으로만.", has("pip install", "conda install")),
 ("기술 용어", "useState 와 useEffect 를 평문으로만(백틱 없이) 한 문장씩 설명해 줘.", has("useState", "useEffect")),
 ("기술 용어", "파일 이름을 report_final.pdf 에서 report_v2.pdf 로 바꾸는 방법을 평문으로 알려 줘.", has("report_final.pdf", "report_v2.pdf")),
]
def one(k):
    g, q, chk = T[k % len(T)]; rep = k // len(T)
    body = {"model": "hive", "max_tokens": 1200, "messages": [{"role": "user", "content": q}], "seed": 11000 + k,
            **(dict(reasoning_effort="low", temperature=1.0, top_p=0.95, top_k=20) if rep % 2 else dict(reasoning_effort="none", temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)),
            **({"hanja_filter": False} if arm == "off" else {"hanja_context": False} if arm == "old" else {})}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: d = json.load(r)
    c = d["choices"][0]["message"].get("content") or ""
    return {"i": k % len(T), "rep": rep, "group": g, "q": q, "content": c, "ok": bool(chk(c)), "served": d.get("hanja_filter_served")}
with ThreadPoolExecutor(8) as ex: rows = list(ex.map(one, range(reps * len(T))))
json.dump({"5_rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
gs = []
for r in rows:
    if r["group"] not in gs: gs.append(r["group"])
print("legit[%s]: %d/%d · " % (arm, sum(r["ok"] for r in rows), len(rows)) + " · ".join("%s %d/%d" % (g, sum(r["ok"] for r in rows if r["group"] == g), sum(1 for r in rows if r["group"] == g)) for g in gs) + " · served %s" % sorted(set(str(r["served"]) for r in rows)))
