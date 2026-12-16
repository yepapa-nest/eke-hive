#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Eke Hive System One decision server: Gemma 4 NVFP4 (libhive_decision.so) behind a /v1/systemone HTTP API.

Endpoints
  POST /v1/systemone  System One request (JSON, optional gzip/zstd Content-Encoding, or multipart/form-data)
                      -> {"id": "decision-...", "model": ..., "answers": {...}, "usage": {"input_tokens": N, "output_tokens": 0}}
  GET  /health, /healthz -> 200 {"ok": true, "status": "ok", "model": ..., ...engine_info}
  GET  /v1/models        -> OpenAI-compatible model list
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import asyncio
import json
import logging
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_engine import DecisionEngine  # noqa: E402
from decision_protocol import (  # noqa: E402
    DecisionEncoder,
    ImageError,
    LengthError,
    RequestError,
    TooLargeError,
    UnsupportedEncodingError,
    claim_multipart,
    format_answer,
    inflate_body,
    parse_multipart,
    scrub_surrogates,
    softmax_probs,
)

log = logging.getLogger("decision_server")
MAX_BODY_BYTES = 64 * 1024 * 1024


class Service:
    def __init__(self, args: argparse.Namespace):
        self.ckpt = args.ckpt
        self.name = args.served_model_name
        t0 = time.perf_counter()
        self.engine = DecisionEngine(
            args.ckpt,
            lib_path=args.lib,
            max_tokens=args.max_tokens,
            vram_limit_mb=args.vram_limit_mb or 0,
            device=args.device,
        )
        self.encoder = DecisionEncoder(args.ckpt, max_tokens=self.engine.max_tokens, has_vision=bool(self.engine.info.get("has_vision")))
        self.gpu_lock = threading.Lock()
        self.encode_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dec-enc")
        self.gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dec-gpu")
        self._log_lock = threading.Lock()
        self._req_log_dir = self._resolve_log_dir(getattr(args, "log_dir", None))
        i = self.engine.info
        log.info(
            "decision engine ready in %.1fs: model=%s weights=%.0f MiB (vision=%.0f MiB) work=%.0f MiB total=%.0f MiB max_tokens=%d",
            time.perf_counter() - t0,
            self.name,
            i.get("weight_mb", 0.0),
            i.get("vision_weight_mb", 0.0),
            i.get("work_mb", 0.0),
            i.get("process_mb", 0.0),
            self.engine.max_tokens,
        )

    def run_passes(self, req: dict, passes: list) -> tuple[dict, int]:
        answers: dict = {}
        total_tokens = 0
        with self.gpu_lock:
            for p in passes:
                logits = self.engine.forward(p.ids, p.positions, p.segments, p.markers, p.images)
                total_tokens += int(p.ids.shape[0])
                for row_i, (qkey, cnt) in enumerate(zip(p.keys, p.counts, strict=True)):
                    q = req["questions"][qkey]
                    temp = self.encoder.temperatures.get(q["type"], 1.0)
                    probs = softmax_probs(logits[row_i, :cnt], temp=temp)
                    answers[qkey] = format_answer(q, probs)
        return answers, total_tokens

    @staticmethod
    def _resolve_log_dir(explicit: str | None) -> Path | None:
        raw = (explicit or os.environ.get("HIVE_DECISION_LOG_DIR", "")).strip()
        if raw:
            return Path(raw) / "requests"
        default_dir = Path("/out/logs")
        if default_dir.is_dir() and os.access(default_dir, os.W_OK):
            return default_dir / "requests"
        return None

    def record_request(
        self,
        *,
        status: int,
        input_tokens: int,
        questions: int,
        passes: int,
        images: int,
        encode_ms: float,
        model_ms: float,
        latency_ms: float,
    ) -> None:
        if self._req_log_dir is None:
            return
        now = datetime.now().astimezone()
        entry = {
            "schema": 1,
            "end_ts": round(now.timestamp(), 3),
            "end": now.isoformat(timespec="milliseconds"),
            "model": self.name,
            "status": status,
            "input_tokens": int(input_tokens),
            "output_tokens": 0,
            "cached_prefix_tokens": 0,
            "questions": int(questions),
            "passes": int(passes),
            "images": int(images),
            "encode_ms": round(encode_ms, 2),
            "model_ms": round(model_ms, 2),
            "latency_ms": round(latency_ms, 2),
        }
        line = json.dumps(entry, separators=(",", ":"), ensure_ascii=False) + "\n"
        try:
            with self._log_lock:
                self._req_log_dir.mkdir(parents=True, exist_ok=True)
                path = self._req_log_dir / f"{now.strftime('%Y-%m-%d')}.jsonl"
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError:
            pass


def build_app(svc: Service) -> FastAPI:
    app = FastAPI(title="Eke Hive Decision")

    def err(status: int, msg: str) -> JSONResponse:
        return JSONResponse({"error": {"message": msg}}, status_code=status)

    @app.get("/health")
    @app.get("/healthz")
    async def health():
        return {"ok": True, "status": "ok", "model": svc.name, **svc.engine.info}

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": svc.name, "object": "model", "owned_by": "eke-hive"}],
        }

    @app.post("/v1/systemone")
    async def systemone(request: Request):
        t_start = time.perf_counter()
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return err(413, f"body exceeds {MAX_BODY_BYTES} bytes")
        try:
            body_bytes = inflate_body(raw, request.headers.get("Content-Encoding"), MAX_BODY_BYTES)
            ctype = request.headers.get("Content-Type", "")
            parts: dict[str, bytes] = {}
            if ctype.split(";")[0].strip().lower() == "multipart/form-data":
                body_bytes, parts = parse_multipart(body_bytes, ctype)
            parsed = scrub_surrogates(json.loads(body_bytes))
            if not isinstance(parsed, dict):
                raise RequestError("body must be a JSON object")
            parsed = claim_multipart(parsed, parts)
            req_obj = {"state": parsed.get("state", ""), "questions": parsed.get("questions")}
            if parsed.get("images"):
                req_obj["images"] = parsed["images"]
            if parsed.get("assets") is not None:
                req_obj["assets"] = parsed["assets"]
        except TooLargeError as e:
            return err(413, str(e))
        except UnsupportedEncodingError as e:
            return err(415, str(e))
        except RequestError as e:
            return err(422, str(e))
        except (ValueError, json.JSONDecodeError) as e:
            return err(400, str(e))

        loop = asyncio.get_running_loop()
        t_enc = time.perf_counter()
        try:
            passes = await loop.run_in_executor(svc.encode_pool, svc.encoder.encode, req_obj)
        except (RequestError, LengthError) as e:
            return err(422, str(e))
        except ImageError as e:
            return err(400, str(e))
        except Exception as e:
            log.exception("encode error")
            return err(500, f"encode failed: {type(e).__name__}: {e}")

        t_run = time.perf_counter()
        try:
            answers, total_tokens = await loop.run_in_executor(svc.gpu_pool, svc.run_passes, req_obj, passes)
        except Exception as e:
            log.exception("inference error")
            return err(500, f"inference failed: {type(e).__name__}: {e}")

        t_done = time.perf_counter()
        enc_ms = (t_run - t_enc) * 1000.0
        model_ms = (t_done - t_run) * 1000.0
        tot_ms = (t_done - t_start) * 1000.0
        n_imgs = sum(len(p.images) for p in passes)
        log.info(
            "systemone 200 questions=%d tokens=%d passes=%d images=%d encode=%.1fms model=%.1fms total=%.1fms",
            len(answers), total_tokens, len(passes), n_imgs, enc_ms, model_ms, tot_ms,
        )
        svc.record_request(
            status=200,
            input_tokens=total_tokens,
            questions=len(answers),
            passes=len(passes),
            images=n_imgs,
            encode_ms=enc_ms,
            model_ms=model_ms,
            latency_ms=tot_ms,
        )
        resp = {
            "id": f"decision-{uuid.uuid4().hex}",
            "model": svc.name,
            "answers": answers,
            "usage": {"input_tokens": total_tokens, "output_tokens": 0},
        }
        headers = {"Server-Timing": f"encode;dur={enc_ms:.1f}, model;dur={model_ms:.1f}"}
        return JSONResponse(resp, status_code=200, headers=headers)

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Eke Hive System One decision server")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8442)
    p.add_argument("--served-model-name", default="karpo-decision-31b")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--vram-limit-mb", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--log-dir", default="")
    args = p.parse_args()

    svc = Service(args)
    app = build_app(svc)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
