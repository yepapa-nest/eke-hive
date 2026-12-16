#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""CPU unit tests for server/decision/decision_protocol.py (validation, wire gzip/multipart, answers, softmax)."""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server" / "decision"))

import decision_protocol as dp  # noqa: E402


def test_validation() -> None:
    req = {
        "state": {"order": 1182, "days": 45},
        "questions": {
            "eligible": {"type": "noul", "instructions": "Eligible?"},
            "action": {"type": "choice", "criteria": {"refund": "Refund", "decline": "Decline"}},
            "risk": {"type": "score", "criteria": ["low", "medium", "high"]},
        },
    }
    dp.validate_request(req)
    for bad in [
        {},
        {"state": "x", "questions": {}},
        {"state": "x", "questions": {"q": {"type": "unknown"}}},
        {"state": "x", "questions": {"q": {"type": "score", "criteria": ["only-one"]}}},
    ]:
        try:
            dp.validate_request(bad)
            raise AssertionError(f"expected RequestError for {bad}")
        except dp.RequestError:
            pass


def test_wire_gzip_and_multipart() -> None:
    payload = json.dumps({"state": "hello", "questions": {"q": {"type": "noul"}}}).encode()
    gz = gzip.compress(payload)
    assert dp.inflate_body(gz, "gzip", 1024) == payload
    assert dp.inflate_body(payload, None, 1024) == payload

    boundary = "----TestBoundary123"
    req_json = json.dumps({
        "state": "Look at IMG_1",
        "questions": {"q": {"type": "noul"}},
        "assets": {"IMG_1": {"type": "image", "part": "img1"}},
    }).encode()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="request"\r\n\r\n'
    ).encode() + req_json + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="img1"\r\n\r\n'
        f"FAKEPNGDATA"
        f"\r\n--{boundary}--\r\n"
    ).encode()
    raw_req, parts = dp.parse_multipart(body, f"multipart/form-data; boundary={boundary}")
    assert parts == {"img1": b"FAKEPNGDATA"}
    claimed = dp.claim_multipart(json.loads(raw_req), parts)
    assert claimed["assets"]["IMG_1"]["data"] == b"FAKEPNGDATA"


def test_answers() -> None:
    probs = dp.softmax_probs(np.array([0.0, 2.0], dtype=np.float32), temp=1.0)
    assert abs(sum(probs) - 1.0) < 1e-6 and probs[1] > probs[0]

    noul = dp.format_answer({"type": "noul"}, [0.1, 0.9])
    assert noul["type"] == "noul" and abs(noul["noul"] - 0.9) < 1e-6

    choice = dp.format_answer({"type": "choice", "criteria": {"a": "A", "b": "B"}}, [0.25, 0.75])
    assert choice["choice"] == "b" and abs(choice["confidence"] - 0.5) < 1e-6

    score = dp.format_answer({"type": "score", "criteria": ["low", "mid", "high"]}, [0.0, 0.0, 1.0])
    assert abs(score["score"] - 2.0) < 1e-6 and abs(score["confidence"] - 1.0) < 1e-6
    assert math.isfinite(score["score"])


def main() -> None:
    test_validation()
    test_wire_gzip_and_multipart()
    test_answers()
    print("test_decision_cpu passed")


if __name__ == "__main__":
    main()
