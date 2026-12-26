#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Zero-VRAM CPU OpenAI-compatible /v1/embeddings server for local Hybrid RAG reranking.

Defaults to `intfloat/multilingual-e5-small` (FP32 CPU, ~40 ms per query+candidates batch, 0 B VRAM)
with an in-memory SHA-1 LRU cache so repeated candidates incur near-zero overhead.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import threading
import time
from collections import OrderedDict
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer


class EmbedReq(BaseModel):
    model: str = "embed"
    input: str | list[str]


def create_app(model_id: str, cache_dir: str | None, threads: int, max_length: int, lru_cap: int = 16384) -> FastAPI:
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    kw: dict[str, Any] = {}
    if cache_dir:
        kw["cache_dir"] = cache_dir
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True, **kw)
        mod = AutoModel.from_pretrained(model_id, dtype=torch.float32, local_files_only=True, **kw).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id, **kw)
        mod = AutoModel.from_pretrained(model_id, dtype=torch.float32, **kw).eval()
    is_e5 = "e5" in model_id.lower()

    def _encode_uncached(texts: list[str]) -> list[list[float]]:
        with torch.inference_mode():
            inp = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            out = mod(**inp).last_hidden_state
            if is_e5:
                mask = inp["attention_mask"].unsqueeze(-1).float()
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            else:
                emb = out[:, 0].float()
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            return emb.tolist()

    _ = _encode_uncached(["query: warmup", "passage: warmup document"])
    print(
        f"[hive-rag-embed] ready {model_id} in {time.perf_counter() - t0:.1f}s "
        f"(cpu threads={threads} max_len={max_length})",
        flush=True,
    )

    app = FastAPI()
    lock = threading.Lock()
    lru: OrderedDict[str, list[float]] = OrderedDict()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "model": model_id, "device": "cpu", "threads": threads, "cache_size": len(lru)}

    @app.post("/v1/embeddings")
    def embeddings(req: EmbedReq) -> dict[str, Any]:
        raw_items = [req.input] if isinstance(req.input, str) else list(req.input)
        # For E5 models, rag_server sends [query, cand_1, ..., cand_k]
        if is_e5:
            items = [
                (t if t.startswith(("query: ", "passage: ")) else (("query: " if i == 0 else "passage: ") + t))
                for i, t in enumerate(raw_items)
            ]
        else:
            items = raw_items
        keys = [hashlib.sha1(t.encode("utf-8", errors="ignore")).hexdigest()[:20] for t in items]
        result: list[list[float] | None] = [None] * len(items)
        miss_idx: list[int] = []
        miss_txt: list[str] = []
        with lock:
            for i, k in enumerate(keys):
                v = lru.get(k)
                if v is not None:
                    lru.move_to_end(k)
                    result[i] = v
                else:
                    miss_idx.append(i)
                    miss_txt.append(items[i])
        if miss_txt:
            vecs = _encode_uncached(miss_txt)
            with lock:
                for i, v in zip(miss_idx, vecs):
                    result[i] = v
                    k = keys[i]
                    lru[k] = v
                    lru.move_to_end(k)
                while len(lru) > lru_cap:
                    lru.popitem(last=False)
        return {
            "object": "list",
            "model": req.model or model_id,
            "data": [{"object": "embedding", "index": i, "embedding": vec} for i, vec in enumerate(result)],
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-VRAM CPU semantic reranker (/v1/embeddings) for Eke Hive RAG.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("HIVE_EMBED_PORT", "8013")))
    ap.add_argument("--model", default=os.environ.get("HIVE_EMBED_MODEL", "intfloat/multilingual-e5-small"))
    ap.add_argument("--cache-dir", default=os.environ.get("HIVE_EMBED_CACHE_DIR", ""))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HIVE_EMBED_THREADS", "16")))
    ap.add_argument("--max-length", type=int, default=int(os.environ.get("HIVE_EMBED_MAX_LENGTH", "72")))
    args = ap.parse_args()
    app = create_app(args.model, args.cache_dir or None, args.threads, args.max_length)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
