#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Compare the production CUDA DFlash2 class with the supplied PyTorch implementation.

This runs on the GPU validation host, never as part of a local build. Real draft weights
and the target's real embeddings/head are required. Context features are reproducible
synthetic inputs unless --features supplies captured target features [positions, 20480].
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft-dir", type=Path, required=True)
    p.add_argument("--target-dir", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True, help="Path to the supplied dflash_model.py")
    p.add_argument("--runner", type=Path, required=True, help="Built engine test_glm_dflash2 executable")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="PyTorch reference device; the C++ runner always uses CUDA")
    p.add_argument("--contexts", default="31,2054,4099")
    p.add_argument("--ks", default="1,3,4,5,7")
    p.add_argument("--anchor", type=int, default=1000)
    p.add_argument("--features", type=Path, help="Safetensors with a BF16 features tensor from target capture")
    p.add_argument("--seed", type=int, default=36708)
    return p.parse_args()


def main():
    args = arguments()
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config

    # Explicitly avoid TF32 and reduced-precision GEMM accumulation in the oracle.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(args.seed)
    contexts = [int(x) for x in args.contexts.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    if not contexts or min(contexts) < 1 or not ks or min(ks) < 1 or max(ks) > 7:
        raise ValueError("contexts must be positive and k must be in 1..7")
    args.out.mkdir(parents=True, exist_ok=True)

    class Checkpoint:
        def __init__(self, root):
            self.root = root
            index = root / "model.safetensors.index.json"
            self.index = json.loads(index.read_text())["weight_map"] if index.exists() else None

        def get(self, key):
            path = self.root / (self.index[key] if self.index else "model.safetensors")
            with safe_open(path, framework="pt", device="cpu") as f:
                return f.get_tensor(key)

        def rows(self, key, ids):
            path = self.root / (self.index[key] if self.index else "model.safetensors")
            with safe_open(path, framework="pt", device="cpu") as f:
                t = f.get_slice(key)
                return torch.cat([t[i:i + 1] for i in ids])

        def all(self):
            if self.index is None:
                return load_file(str(self.root / "model.safetensors"))
            result = {}
            for name in sorted(set(self.index.values())):
                result.update(load_file(str(self.root / name)))
            return result

    target = Checkpoint(args.target_dir)
    config = Qwen3Config.from_json_file(str(args.draft_dir / "config.json"))
    mask = config.dflash_config["mask_token_id"]
    if not 0 <= args.anchor < config.vocab_size:
        raise ValueError("anchor outside vocabulary")
    embeddings = target.rows("model.language_model.embed_tokens.weight", [args.anchor] + [mask] * 7).to(torch.bfloat16)
    count = max(contexts) + 8
    if args.features:
        features = load_file(str(args.features))["features"]
        if features.dtype != torch.bfloat16 or features.ndim != 2 or features.shape[1] != 20480 or features.shape[0] < count:
            raise ValueError(f"features must be BF16 [at least {count}, 20480]")
        features = features[:count].contiguous()
    else:
        features = torch.randn(count, 20480, dtype=torch.float32).to(torch.bfloat16)
    fixture = args.out / "input.safetensors"
    save_file({"features": features, "embeddings": embeddings,
               "anchor": torch.tensor([args.anchor], dtype=torch.int32),
               "cases": torch.tensor([(n, k) for n in contexts for k in ks], dtype=torch.int64)}, str(fixture))
    subprocess.run([str(args.runner.resolve()), str(args.draft_dir.resolve()), str(args.target_dir.resolve()),
                    str(fixture.resolve()), str((args.out / "cuda").resolve())], check=True)

    spec = importlib.util.spec_from_file_location("dflash_parity_reference", args.reference)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = module.DFlash2DraftModel(config)
    finally:
        torch.set_default_dtype(old_dtype)
    weights = Checkpoint(args.draft_dir).all()
    for name in ("predecessor_codebook", "successor_codebook"):
        key = f"candidate_selector.{name}"
        if key in weights:
            weights[key + ".weight"] = weights.pop(key)
    model.load_state_dict(weights, strict=True)
    del weights
    model = model.to(args.device).eval()
    head = target.get("lm_head.weight")
    if head.dtype != torch.bfloat16:
        if head.dtype != torch.float8_e4m3fn:
            raise ValueError(f"unsupported target head dtype: {head.dtype}")
        scales = target.get("lm_head.weight_scale").view(torch.uint8)
        if tuple(scales.shape) != (config.vocab_size, 4096 // 32):
            raise ValueError("expected per-row MXFP8 UE8M0 scales")
        expanded = torch.empty(head.shape, dtype=torch.bfloat16)
        for row in range(0, head.shape[0], 1024):
            scale = torch.exp2(scales[row:row + 1024].float() - 127).repeat_interleave(32, dim=-1)
            expanded[row:row + 1024] = (head[row:row + 1024].float() * scale).to(torch.bfloat16)
        head = expanded
    head = head.to(args.device)
    embeddings = embeddings.to(args.device)
    features = features.to(args.device)
    anchor = torch.tensor([args.anchor], device=args.device)
    cases = json.loads((args.out / "cuda/results.json").read_text())
    failures = []
    minimum_cosine = 1.0
    with torch.inference_mode():
        for case in cases:
            n, k = case["context"], case["k"]
            # Recompute all context from scratch. No cache implementation is shared with C++.
            hidden = model(target_hidden=features[None, :n], noise_embedding=embeddings[None, :k + 1] *
                           float(module._draft_value(config, "input_embedding_scale", 1.0)),
                           position_ids=torch.arange(n + k + 1, device=args.device)[None], use_cache=False)
            logits = model.compute_logits(hidden[:, 1:], lambda h: F.linear(h, head))
            selected, _, _ = model.candidate_selector.select(hidden[:, 1:], logits, anchor, 0.0)
            raw = logits.argmax(-1)[0].tolist()
            selected = selected[0].tolist()
            data = bytearray((args.out / "cuda" / (case["name"] + ".bf16")).read_bytes())
            actual = torch.frombuffer(data, dtype=torch.bfloat16).reshape(k + 1, 4096).float()
            cosine = F.cosine_similarity(actual, hidden[0].float().cpu(), dim=-1)
            cos = float(cosine.min())
            minimum_cosine = min(minimum_cosine, cos)
            ok = cos > 0.999 and raw == case["raw"] and selected == case["selected"]
            print(f"{case['name']}: context={n} k={k} cosine={cos:.8f} raw={raw == case['raw']} selector={selected == case['selected']}", flush=True)
            if not ok:
                failures.append({**case, "cosine": cos, "reference_raw": raw, "reference_selected": selected})
    result = {"cases": len(cases), "minimum_cosine": minimum_cosine, "failures": failures,
              "reference": str(args.reference.resolve()), "device": args.device,
              "features": str(args.features) if args.features else "seeded synthetic context; real checkpoint weights and target embeddings/head"}
    (args.out / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    if failures:
        raise SystemExit(f"DFlash2 parity FAILED: {len(failures)} cases; see {args.out / 'parity.json'}")
    print(f"DFlash2 parity passed: {len(cases)} cases; minimum cosine {minimum_cosine:.8f}")


if __name__ == "__main__":
    main()
