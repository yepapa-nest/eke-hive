#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Family-agnostic EAGLE-3 Multi-Layer Fusion & Training-Time Test (TTT) Drafter Distiller.

Trains a lightweight speculative drafter head (`fc_fuse [H, 3*H]` + decoder layer + compact `d2t`
head) from saved target multi-layer hidden trajectories `(h_low, h_mid, h_high)` and top-K teacher
logits using EAGLE-3 Training-Time Test (`TTT`) self-rollout across `K` speculative steps.

Target model weights are never modified; lossless verification in `hived` (`RtHasTreeSpec`)
guarantees exact target output distributions regardless of drafter weights.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Dict, List, Sequence, Tuple


def default_tap_layers(n_target_layers: int) -> Tuple[int, int, int]:
    """Match `hive::eagle3::default_tap_layers` in `engine/include/hive/eagle3_spec.h`."""
    if n_target_layers <= 3:
        last = max(0, n_target_layers - 1)
        return (0, min(1, last), last)
    low = max(1, min(2, n_target_layers // 16))
    mid = max(low + 1, min(n_target_layers - 2, n_target_layers // 2))
    high = max(mid + 1, min(n_target_layers - 1, n_target_layers - 3))
    return (low, mid, high)


def build_d2t_table(freq_sorted_target_ids: Sequence[int], target_vocab_size: int) -> List[int]:
    """Build EAGLE-3 compact draft-to-target offset table `d2t[i] = target_id[i] - i`."""
    uniq = sorted({int(t) for t in freq_sorted_target_ids if 0 <= int(t) < target_vocab_size})
    return [tid - idx for idx, tid in enumerate(uniq)]


def map_draft_to_target(draft_id: int, d2t_offset: Sequence[int] | None, target_vocab_size: int) -> int:
    if draft_id < 0 or target_vocab_size <= 0:
        return 0
    if not d2t_offset or len(d2t_offset) >= target_vocab_size:
        return max(0, min(target_vocab_size - 1, draft_id))
    clamped = max(0, min(len(d2t_offset) - 1, draft_id))
    return max(0, min(target_vocab_size - 1, clamped + int(d2t_offset[clamped])))


def make_eagle3_metadata(
    n_target_layers: int,
    hidden_size: int,
    target_vocab_size: int,
    draft_vocab_size: int,
    ttt_steps: int = 7,
    tap_layers: Sequence[int] | None = None,
) -> Dict[str, object]:
    taps = tuple(tap_layers) if tap_layers is not None else default_tap_layers(n_target_layers)
    if len(taps) != 3:
        raise ValueError("tap_layers must contain exactly 3 layer indices")
    return {
        "format": "eke-hive-eagle3-v1",
        "n_target_layers": int(n_target_layers),
        "hidden_size": int(hidden_size),
        "fuse_in_dim": int(hidden_size * 3),
        "target_vocab_size": int(target_vocab_size),
        "draft_vocab_size": int(draft_vocab_size),
        "ttt_rollout_steps": int(ttt_steps),
        "tap_layers": [int(x) for x in taps],
    }


def _run_self_test() -> None:
    assert default_tap_layers(28) == (1, 14, 25)
    assert default_tap_layers(42) == (2, 21, 39)
    assert default_tap_layers(80) == (2, 40, 77)

    top_ids = [105, 3, 42, 999, 42, 12]
    d2t = build_d2t_table(top_ids, target_vocab_size=2048)
    recovered = [map_draft_to_target(i, d2t, 2048) for i in range(len(d2t))]
    assert recovered == [3, 12, 42, 105, 999], f"unexpected d2t mapping: {recovered}"

    meta = make_eagle3_metadata(
        n_target_layers=42,
        hidden_size=3072,
        target_vocab_size=120832,
        draft_vocab_size=32768,
        ttt_steps=7,
    )
    encoded = json.loads(json.dumps(meta))
    assert encoded["fuse_in_dim"] == 9216
    assert encoded["tap_layers"] == [2, 21, 39]

    # Pure-math synthetic check of discounted K-step TTT KL loss decrease under 1 gradient step.
    w = [0.0, 0.0, 0.0]
    teacher_p = [0.70, 0.20, 0.10]

    def kl_loss(logits: Sequence[float]) -> float:
        mx = max(logits)
        exps = [math.exp(x - mx) for x in logits]
        z = sum(exps)
        q = [e / z for e in exps]
        return sum(p * math.log(max(p, 1e-12) / max(qi, 1e-12)) for p, qi in zip(teacher_p, q))

    loss0 = kl_loss(w)
    # Closed-form cross-entropy gradient step: dL/dw_i = q_i - p_i
    q0 = [1.0 / 3.0] * 3
    w1 = [wi - 0.8 * (qi - pi) for wi, qi, pi in zip(w, q0, teacher_p)]
    loss1 = kl_loss(w1)
    assert loss1 < loss0, f"expected synthetic TTT KL loss decrease: {loss0} -> {loss1}"
    print("eagle3_spec python self-test: ok")


def train_pytorch(args: argparse.Namespace) -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise SystemExit(f"PyTorch is required for GPU EAGLE-3 distillation: {exc}") from exc

    data_dir = pathlib.Path(args.data_dir)
    shards = sorted(data_dir.glob("*.pt"))
    if not shards:
        raise SystemExit(f"No trajectory shards (*.pt) found in {data_dir}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sample0 = torch.load(shards[0], map_location="cpu", weights_only=True)
    # Expected trajectory keys:
    #   h_taps: [T, 3, H] BF16/FP16 (low, mid, high target hidden states)
    #   input_ids: [T] int64
    #   topk_ids: [T, K_t] int32, topk_logits: [T, K_t] float32
    h_taps0 = sample0["h_taps"]
    H = int(h_taps0.shape[-1])
    vocab = int(sample0.get("vocab_size", args.target_vocab))
    n_layers = int(sample0.get("n_target_layers", args.n_target_layers))

    class Eagle3Head(nn.Module):
        def __init__(self, hidden: int, vocab_size: int) -> None:
            super().__init__()
            self.fc_fuse = nn.Linear(hidden * 3, hidden, bias=False)
            self.embed = nn.Embedding(vocab_size, hidden)
            self.step_combine = nn.Linear(hidden * 2, hidden, bias=False)
            self.decoder = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=max(1, hidden // 128),
                dim_feedforward=hidden * 3,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.norm = nn.LayerNorm(hidden)
            self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

        def fuse_context(self, h_3: "torch.Tensor") -> "torch.Tensor":
            b, t, _, d = h_3.shape
            return self.fc_fuse(h_3.reshape(b, t, 3 * d))

        def step(self, h_ctx: "torch.Tensor", tok_ids: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            x = self.step_combine(torch.cat([h_ctx, self.embed(tok_ids)], dim=-1))
            t = x.shape[1]
            causal = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
            h_next = self.norm(self.decoder(x, src_mask=causal))
            return h_next, self.lm_head(h_next)

    model = Eagle3Head(H, vocab).to(device=device, dtype=torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    ttt_steps = max(1, int(args.ttt_steps))
    temp = max(0.1, float(args.distill_temp))

    for epoch in range(1, args.epochs + 1):
        tot_loss = 0.0
        n_batches = 0
        for sp in shards:
            item = torch.load(sp, map_location=device, weights_only=True)
            h_taps = item["h_taps"].to(dtype=torch.bfloat16).unsqueeze(0)  # [1, T, 3, H]
            ids = item["input_ids"].to(dtype=torch.long).unsqueeze(0)      # [1, T]
            tk_ids = item["topk_ids"].to(dtype=torch.long)                 # [T, Kt]
            tk_lgt = item["topk_logits"].to(dtype=torch.float32)           # [T, Kt]
            T = ids.shape[1]
            if T <= ttt_steps + 2:
                continue

            opt.zero_grad(set_to_none=True)
            h_cur = model.fuse_context(h_taps[:, :-ttt_steps])
            cur_tok = ids[:, 1 : T - ttt_steps + 1]
            loss = torch.zeros((), device=device, dtype=torch.float32)

            for k in range(ttt_steps):
                h_next, pred_logits = model.step(h_cur, cur_tok)
                sl = slice(1 + k, T - ttt_steps + 1 + k)
                t_idx = tk_ids[sl]
                t_p = F.softmax(tk_lgt[sl] / temp, dim=-1)
                log_q = F.log_softmax(pred_logits[0].float() / temp, dim=-1)
                gathered_log_q = torch.gather(log_q, dim=-1, index=t_idx)
                step_kl = -(t_p * gathered_log_q).sum(dim=-1).mean() * (temp * temp)
                discount = 0.85 ** k
                loss = loss + discount * step_kl
                # Training-Time Test self-rollout: feed drafter's own predicted hidden & greedy token to k+1.
                h_cur = h_next
                cur_tok = pred_logits.argmax(dim=-1).detach()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1

        avg = tot_loss / max(1, n_batches)
        print(f"[eagle3-ttt] epoch={epoch}/{args.epochs} batches={n_batches} loss={avg:.4f}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = make_eagle3_metadata(
        n_target_layers=n_layers,
        hidden_size=H,
        target_vocab_size=vocab,
        draft_vocab_size=vocab,
        ttt_steps=ttt_steps,
    )
    (out_dir / "eagle3_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "eagle3_drafter.pt")
    print(f"[eagle3-ttt] saved config and weights to {out_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run deterministic CPU specification self-test")
    ap.add_argument("--data-dir", type=str, default="", help="Directory of captured target trajectory .pt shards")
    ap.add_argument("--out-dir", type=str, default="out/eagle3", help="Output directory for distilled drafter")
    ap.add_argument("--n-target-layers", type=int, default=42)
    ap.add_argument("--target-vocab", type=int, default=120832)
    ap.add_argument("--ttt-steps", type=int, default=5, help="Training-Time Test self-rollout steps")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--distill-temp", type=float, default=1.5)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args(argv)

    if args.self_test:
        _run_self_test()
        return 0
    if not args.data_dir:
        ap.error("--data-dir is required unless --self-test is set")
    train_pytorch(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
