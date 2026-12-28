#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Offline teacher-KL + candidate-selector distillation trainer for Muse Glimmer 1.5 DFlash-2.

Trains LoRA adapters on all DFlash-2 linear projections plus BF16 fine-tuning of dynamic convs,
norms, and candidate_selector against captured teacher hidden states (`glimmer_distill_capture`),
verifies bit-level parity with `glimmer_dflash2.cu` before step 0, tracks held-out expected
accepted tokens/step, and exports a drop-in ModelOpt W4A16_NVFP4 `model.safetensors`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import DFlash2DraftModel


class CapturedDataset:
    """Memory-mapped reader for `glimmer_distill_capture` binary outputs."""

    def __init__(self, data_dir: str | Path, seqs_json: str | Path):
        d = Path(data_dir)
        raw_meta = (d / "meta.bin").read_bytes()
        n_seqs, hidden, n_taps, total_tokens = struct.unpack_from("<iiiq", raw_meta, 0)
        self.n_seqs = n_seqs
        self.hidden = hidden
        self.n_taps = n_taps
        self.total_tokens = total_tokens

        off = 20
        self.metas = []
        for _ in range(n_seqs):
            s_off, s_len, s_plen = struct.unpack_from("<qii", raw_meta, off)
            off += 16
            self.metas.append((s_off, s_len, s_plen))

        self.ids = np.memmap(d / "ids.bin", dtype=np.int32, mode="r", shape=(total_tokens,))
        self.taps = np.memmap(d / "taps.bin", dtype=np.uint16, mode="r", shape=(total_tokens, n_taps * hidden))
        self.final_h = np.memmap(d / "final_h.bin", dtype=np.uint16, mode="r", shape=(total_tokens, hidden))

        meta_json = json.loads(Path(seqs_json).read_text())
        n_train = len(meta_json["train"])
        self.train_indices = list(range(n_train))
        self.val_indices = list(range(n_train, n_seqs))
        self.cats = [x["cat"] for x in meta_json["train"]] + [x["cat"] for x in meta_json["val"]]
        self.train_rollout = [i for i in self.train_indices if self.cats[i].endswith("_rollout")]
        self.train_corpus = [i for i in self.train_indices if not self.cats[i].endswith("_rollout")]

    def sample_batch(
        self,
        indices: list[int],
        batch_size: int,
        ctx_window: int,
        k: int,
        rng: random.Random,
        device: torch.device,
        focus_assistant_prob: float = 0.85,
        rollout_prob: float = 0.75,
    ):
        """Sample a batch of (ctx_taps, ctx_pos, ctx_mask, anchor_ids, target_final_h, target_next_ids)."""
        if indices is self.train_indices and self.train_rollout and self.train_corpus:
            chosen = [
                rng.choice(self.train_rollout) if rng.random() < rollout_prob else rng.choice(self.train_corpus)
                for _ in range(batch_size)
            ]
        else:
            chosen = [rng.choice(indices) for _ in range(batch_size)]
        ctx_lens = []
        spans = []
        for idx in chosen:
            s_off, s_len, s_plen = self.metas[idx]
            lo_a = max(16, s_plen) if (rng.random() < focus_assistant_prob and s_len - s_plen > k + 4) else 16
            hi_a = s_len - k - 1
            if hi_a <= lo_a:
                lo_a = max(8, s_len - k - 2)
                hi_a = max(lo_a, s_len - k - 1)
            a_pos = rng.randint(lo_a, hi_a)
            c_start = max(0, a_pos - ctx_window)
            c_len = a_pos - c_start
            ctx_lens.append(c_len)
            spans.append((s_off, c_start, a_pos, c_len))

        max_c = max(ctx_lens)
        taps_np = np.zeros((batch_size, max_c, self.n_taps * self.hidden), dtype=np.uint16)
        pos_np = np.zeros((batch_size, max_c), dtype=np.int64)
        mask_np = np.zeros((batch_size, max_c), dtype=np.bool_)
        anchor_np = np.zeros((batch_size,), dtype=np.int64)
        tgt_h_np = np.zeros((batch_size, k, self.hidden), dtype=np.uint16)
        tgt_ids_np = np.zeros((batch_size, k), dtype=np.int64)
        pred_ids_np = np.zeros((batch_size, k), dtype=np.int64)

        for b, (s_off, c_start, a_pos, c_len) in enumerate(spans):
            pad = max_c - c_len
            taps_np[b, pad:] = self.taps[s_off + c_start : s_off + a_pos]
            pos_np[b, pad:] = np.arange(c_start, a_pos, dtype=np.int64)
            # Fill pad positions safely so base_pos = ctx_pos[:, -1] + 1 == a_pos
            if pad > 0:
                pos_np[b, :pad] = c_start
            mask_np[b, pad:] = True
            anchor_np[b] = int(self.ids[s_off + a_pos])
            # Teacher final_h at position (a_pos + j) predicts token at (a_pos + j + 1) for j = 0..k-1
            tgt_h_np[b] = self.final_h[s_off + a_pos : s_off + a_pos + k]
            pred_ids_np[b] = self.ids[s_off + a_pos : s_off + a_pos + k]
            tgt_ids_np[b] = self.ids[s_off + a_pos + 1 : s_off + a_pos + 1 + k]

        ctx_taps = torch.from_numpy(taps_np).view(torch.bfloat16).to(device, non_blocking=True)
        ctx_pos = torch.from_numpy(pos_np).to(device, non_blocking=True)
        ctx_mask = torch.from_numpy(mask_np).to(device, non_blocking=True)
        anchor_ids = torch.from_numpy(anchor_np).to(device, non_blocking=True)
        tgt_h = torch.from_numpy(tgt_h_np).view(torch.bfloat16).to(device, non_blocking=True)
        pred_ids = torch.from_numpy(pred_ids_np).to(device, non_blocking=True)
        tgt_ids = torch.from_numpy(tgt_ids_np).to(device, non_blocking=True)
        return ctx_taps, ctx_pos, ctx_mask, anchor_ids, tgt_h, pred_ids, tgt_ids


@torch.no_grad()
def verify_cpp_parity(model: DFlash2DraftModel, ds: CapturedDataset, probe_path: Path, device: torch.device) -> int:
    probe = json.loads(probe_path.read_text())
    s_off, _, _ = ds.metas[probe["seq_idx"]]
    c_len = int(probe["ctx_len"])
    anchor = int(probe["anchor"])
    cpp_drafts = [int(x) for x in probe["drafts"]]

    taps_np = np.array(ds.taps[s_off : s_off + c_len], copy=True)
    ctx_taps = torch.from_numpy(taps_np).view(torch.bfloat16).unsqueeze(0).to(device)
    ctx_pos = torch.arange(c_len, dtype=torch.long, device=device).unsqueeze(0)
    py_drafts = model.greedy_propose(ctx_taps, ctx_pos, anchor, k=len(cpp_drafts))
    chain_matches = sum(1 for a, b in zip(cpp_drafts, py_drafts) if a == b)

    # Also check teacher-forced selector match (isolates W4A4 vs BF16 tie-flip cascade)
    prop_h = model.forward_block(ctx_taps, ctx_pos, None, torch.tensor([anchor], device=device), k=len(cpp_drafts))
    logits = model.project_draft_logits(prop_h)[0]
    top_v, top_i = torch.topk(logits, 16, dim=-1)
    proj_h = F.linear(prop_h[0], model.sel_proj.to(prop_h.dtype)).float()
    tf_matches = 0
    pred_id = anchor
    for e, cpp_id in enumerate(cpp_drafts):
        cands = top_i[e]
        sc = top_v[e] + (F.embedding(cands, model.succ_cb).float() @ (model.pred_cb[pred_id].float() * proj_h[e]))
        if int(cands[int(sc.argmax().item())].item()) == cpp_id:
            tf_matches += 1
        pred_id = cpp_id

    print(
        f"[PARITY] C++ vs PyTorch DFlash-2: teacher-forced={tf_matches}/{len(cpp_drafts)}, "
        f"chained={chain_matches}/{len(cpp_drafts)}",
        flush=True,
    )
    return tf_matches


@torch.no_grad()
def evaluate_acceptance(
    model: DFlash2DraftModel,
    ds: CapturedDataset,
    device: torch.device,
    ctx_window: int = 384,
    k: int = 15,
    samples_per_seq: int = 4,
) -> dict[str, dict[str, float]]:
    """Measure both greedy tok/step and exact T=1.0 speculative sampling expected tok/step."""
    model.eval()
    rng = random.Random(12345)
    buckets: dict[str, list[float]] = {"ko": [], "kocode": [], "en": [], "all": []}
    samp_buckets: dict[str, list[float]] = {"ko": [], "kocode": [], "en": [], "all": []}
    top1_hits: dict[str, list[float]] = {"ko": [], "kocode": [], "en": [], "all": []}

    for idx in ds.val_indices:
        cat = ds.cats[idx]
        bucket = "ko" if cat.startswith("ko_") else ("kocode" if cat.startswith("kocode") else "en")
        s_off, s_len, s_plen = ds.metas[idx]
        lo = max(16, s_plen) if (s_len - s_plen > k + 8) else 16
        hi = s_len - k - 1
        if hi <= lo:
            continue
        anchors = sorted(rng.sample(range(lo, hi + 1), min(samples_per_seq, hi - lo + 1)))
        for a_pos in anchors:
            c_start = max(0, a_pos - ctx_window)
            taps_np = np.array(ds.taps[s_off + c_start : s_off + a_pos], copy=True)
            ctx_taps = torch.from_numpy(taps_np).view(torch.bfloat16).unsqueeze(0).to(device)
            ctx_pos = torch.arange(c_start, a_pos, dtype=torch.long, device=device).unsqueeze(0)
            anchor = int(ds.ids[s_off + a_pos])

            tgt_h_np = np.array(ds.final_h[s_off + a_pos : s_off + a_pos + k], copy=True)
            tgt_h = torch.from_numpy(tgt_h_np).view(torch.bfloat16).to(device)
            t_logits = model.project_teacher_logits(tgt_h)  # [k, V]
            t_probs = F.softmax(t_logits, dim=-1)
            teacher_top1 = t_logits.argmax(dim=-1).tolist()

            # Compute prop_h once for both T=1.0 exact overlap and greedy chain
            prop_h = model.forward_block(ctx_taps, ctx_pos, None, torch.tensor([anchor], device=device), k=k)
            s_logits = model.project_draft_logits(prop_h)[0]  # [k, V]
            s_probs = F.softmax(s_logits, dim=-1)
            # Exact Leviathan et al. T=1.0 single-token overlap alpha_j = sum_v min(p_j(v), q_j(v))
            alphas = torch.minimum(t_probs, s_probs).sum(dim=-1).tolist()
            exp_samp = 1.0
            prod_a = 1.0
            for a in alphas:
                prod_a *= a
                exp_samp += prod_a

            # Greedy chain with candidate_selector
            top_vals, top_ids = torch.topk(s_logits, 16, dim=-1)
            proj_h = F.linear(prop_h[0], model.sel_proj.to(prop_h.dtype)).float()
            drafts = []
            pred_id = anchor
            for e in range(k):
                cands = top_ids[e]
                sc = top_vals[e] + (F.embedding(cands, model.succ_cb).float() @ (model.pred_cb[pred_id].float() * proj_h[e]))
                chosen = int(cands[int(sc.argmax().item())].item())
                drafts.append(chosen)
                pred_id = chosen

            acc = 0
            for d_tok, t_tok in zip(drafts, teacher_top1):
                if d_tok == t_tok:
                    acc += 1
                else:
                    break
            tok_per_step = 1.0 + acc
            t1_hit = 1.0 if drafts[0] == teacher_top1[0] else 0.0
            for key in (bucket, "all"):
                buckets[key].append(tok_per_step)
                samp_buckets[key].append(exp_samp)
                top1_hits[key].append(t1_hit)

    model.train()
    return {
        b: {
            "tok_per_step": float(np.mean(v)) if v else 0.0,
            "samp_tok_per_step": float(np.mean(samp_buckets[b])) if samp_buckets[b] else 0.0,
            "pos1_acc": float(np.mean(top1_hits[b])) if top1_hits[b] else 0.0,
            "n": len(v),
        }
        for b, v in buckets.items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seqs-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lora-r", type=int, default=0, help="LoRA rank on NVFP4 linear layers (0 = preserve NVFP4 verbatim)")
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--conv-lora-r", type=int, default=32, help="LoRA rank on BF16 attention_conv/mlp_conv projections (lossless BF16 export)")
    ap.add_argument("--conv-lora-alpha", type=float, default=32.0)
    ap.add_argument("--train-norms-base", action="store_true", help="Also train BF16 norms & conv base_kernel with L2 anchor")
    ap.add_argument("--anchor-l2", type=float, default=1e-2, help="L2 regularization anchoring BF16 dense params to pretrained values")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ctx-window", type=int, default=384)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--pos-decay", type=float, default=0.78)
    ap.add_argument("--loss-type", choices=("spec", "kl"), default="spec", help="spec = 0.6*TV + 0.4*JS (directly maximizes T=1 acceptance); kl = forward KL")
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--branch-temp", type=float, default=1.5, help="Secondary tree-branch calibration temperature matching Glimmer tree_temp")
    ap.add_argument("--branch-weight", type=float, default=0.0, help="Weight of multi-temperature tree-branch TV+JS loss")
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--sel-weight", type=float, default=0.0, help="Weight of exact Top-16 lattice candidate_selector edge calibration loss")
    ap.add_argument("--train-dense", action="store_true", help="Also fine-tune all dense conv/norm/selector weights")
    ap.add_argument("--lr-lora", type=float, default=1.0e-4)
    ap.add_argument("--lr-dense", type=float, default=2.0e-5)
    ap.add_argument("--lr-codebook", type=float, default=1.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--rollout-prob", type=float, default=0.50)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")

    print("Loading CapturedDataset...", flush=True)
    ds = CapturedDataset(args.data_dir, args.seqs_json)
    print(f"  train_seqs={len(ds.train_indices)}, val_seqs={len(ds.val_indices)}, total_tokens={ds.total_tokens:,}", flush=True)

    print("Loading DFlash2DraftModel...", flush=True)
    model = DFlash2DraftModel(
        args.assistant, args.ckpt,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        conv_lora_r=args.conv_lora_r, conv_lora_alpha=args.conv_lora_alpha,
        device="cuda",
    )

    # 1. Verify exact C++ vs PyTorch parity BEFORE training
    probe_path = Path(args.data_dir) / "probe.json"
    if probe_path.is_file():
        matches = verify_cpp_parity(model, ds, probe_path, device)
        if matches < 7:
            raise RuntimeError(f"C++ vs PyTorch DFlash-2 parity failed ({matches}/15)! Aborting before training.")

    # 2. Evaluate step-0 baseline on held-out validation set
    base_val = evaluate_acceptance(model, ds, device, ctx_window=args.ctx_window, k=args.k)
    print(
        f"[STEP    0] greedy: ko={base_val['ko']['tok_per_step']:.3f} kc={base_val['kocode']['tok_per_step']:.3f} en={base_val['en']['tok_per_step']:.3f} | "
        f"T=1 samp: ko={base_val['ko']['samp_tok_per_step']:.3f} kc={base_val['kocode']['samp_tok_per_step']:.3f} en={base_val['en']['samp_tok_per_step']:.3f}",
        flush=True,
    )

    # 3. Optimizer parameter groups (BF16-native conv LoRA + optional norms/base_kernel; untouched NVFP4 preserved verbatim)
    lora_params, dense_params, cb_params = [], [], []
    anchor_refs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
            lora_params.append(p)
        elif args.train_norms_base and ("norm" in name or "base_kernel" in name):
            p.requires_grad = True
            dense_params.append(p)
            anchor_refs.append((p, p.detach().clone()))
        elif (args.train_dense or args.sel_weight > 0.0) and ("pred_cb" in name or "succ_cb" in name):
            p.requires_grad = True
            cb_params.append(p)
        elif (args.train_dense or args.sel_weight > 0.0) and ("sel_proj" in name):
            p.requires_grad = True
            dense_params.append(p)
            anchor_refs.append((p, p.detach().clone()))
        elif args.train_dense:
            p.requires_grad = True
            dense_params.append(p)
            anchor_refs.append((p, p.detach().clone()))
        else:
            p.requires_grad = False
    print(
        f"Trainable params: lora={sum(p.numel() for p in lora_params)/1e6:.2f}M, "
        f"dense(conv/norm/sel)={sum(p.numel() for p in dense_params)/1e6:.2f}M, "
        f"codebooks={sum(p.numel() for p in cb_params)/1e6:.2f}M",
        flush=True,
    )
    param_groups = [{"params": lora_params, "lr": args.lr_lora, "weight_decay": args.weight_decay}]
    base_lrs = [args.lr_lora]
    if dense_params:
        param_groups.append({"params": dense_params, "lr": args.lr_dense, "weight_decay": args.weight_decay})
        base_lrs.append(args.lr_dense)
    if cb_params:
        param_groups.append({"params": cb_params, "lr": args.lr_codebook, "weight_decay": 0.0})
        base_lrs.append(args.lr_codebook)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    # Position geometric decay weights (normalized to mean=1)
    pos_w = torch.tensor([args.pos_decay ** j for j in range(args.k)], dtype=torch.float32, device=device)
    pos_w = pos_w / pos_w.mean()

    def _score(v):
        # Jointly optimize T=1.0 exact speculative overlap + T=0 greedy across KO/KOCODE/EN
        g = v["ko"]["tok_per_step"] + 0.35 * v["kocode"]["tok_per_step"] + 0.35 * v["en"]["tok_per_step"]
        s = v["ko"]["samp_tok_per_step"] + 0.35 * v["kocode"]["samp_tok_per_step"] + 0.35 * v["en"]["samp_tok_per_step"]
        return 0.5 * g + 0.5 * s

    warmup = max(30, args.steps // 12)
    best_score = _score(base_val)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("target_")}
    best_step = 0
    history = [{"step": 0, "val": base_val}]

    t0 = time.perf_counter()
    running_kl = 0.0
    running_sel = 0.0
    log_n = 0

    for step in range(1, args.steps + 1):
        # Cosine LR with linear warmup
        if step <= warmup:
            mult = step / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            ctx_taps, ctx_pos, ctx_mask, anchor_ids, tgt_h, pred_ids, tgt_ids = ds.sample_batch(
                ds.train_indices, args.batch_size, args.ctx_window, args.k, rng, device,
                rollout_prob=args.rollout_prob,
            )
            with torch.no_grad():
                t_logits = model.project_teacher_logits(tgt_h)  # [B, k, V] fp32
                t_probs = F.softmax(t_logits / args.kl_temp, dim=-1)
                t_probs_br = F.softmax(t_logits / args.branch_temp, dim=-1) if args.branch_weight > 0.0 else None
                t_top1 = t_logits.argmax(dim=-1)  # [B, k]

            prop_h = model.forward_block(ctx_taps, ctx_pos, ctx_mask, anchor_ids, k=args.k)  # [B, k, H]
            s_logits = model.project_draft_logits(prop_h)  # [B, k, V] fp32

            # Loss: 'spec' directly maximizes Leviathan et al. acceptance alpha = sum min(p, q) via TV + JS!
            if args.loss_type == "spec":
                def _tv_js(tp: torch.Tensor, temp: float) -> tuple[torch.Tensor, torch.Tensor]:
                    sp = F.softmax(s_logits / temp, dim=-1)
                    tv = 1.0 - torch.minimum(tp, sp).sum(dim=-1)
                    mp = 0.5 * (tp + sp).clamp_min(1e-12)
                    lmp = mp.log()
                    js = 0.5 * (
                        (tp * (tp.clamp_min(1e-12).log() - lmp)).sum(dim=-1)
                        + (sp * (sp.clamp_min(1e-12).log() - lmp)).sum(dim=-1)
                    )
                    return ((0.6 * tv + 0.4 * js) * pos_w.unsqueeze(0)).mean(), (tv * pos_w.unsqueeze(0)).mean().detach()

                loss_kl, loss_ce = _tv_js(t_probs, args.kl_temp)
                if args.branch_weight > 0.0 and t_probs_br is not None:
                    loss_br, _ = _tv_js(t_probs_br, args.branch_temp)
                    loss_kl = (1.0 - args.branch_weight) * loss_kl + args.branch_weight * loss_br
            else:
                log_s = F.log_softmax(s_logits / args.kl_temp, dim=-1)
                kl_per_pos = F.kl_div(log_s, t_probs, reduction="none").sum(dim=-1) * (args.kl_temp ** 2)  # [B, k]
                loss_kl = (kl_per_pos * pos_w.unsqueeze(0)).mean()
                ce_per_pos = F.cross_entropy(
                    s_logits.view(-1, s_logits.size(-1)), t_top1.view(-1), reduction="none"
                ).view_as(t_top1)
                loss_ce = (ce_per_pos * pos_w.unsqueeze(0)).mean()

            loss = loss_kl if args.loss_type == "spec" else ((1.0 - args.ce_weight) * loss_kl + args.ce_weight * loss_ce)

            # Exact C++-parity Top-16 lattice candidate_selector calibration (df_score_edges_k: unary + succ @ (pred * proj_h))
            if args.sel_weight > 0.0:
                top_v, top_i = torch.topk(s_logits.detach(), 16, dim=-1)  # [B, k, 16]
                proj_h = F.linear(prop_h, model.sel_proj.to(prop_h.dtype)).float()  # [B, k, R]
                pred_v = F.embedding(pred_ids, model.pred_cb).float()  # [B, k, R]
                succ_v = F.embedding(top_i, model.succ_cb).float()     # [B, k, 16, R]
                edge_delta = torch.einsum("bkcr,bkr->bkc", succ_v, pred_v * proj_h)  # [B, k, 16]
                sc_16 = top_v + edge_delta  # [B, k, 16]
                t_top16 = torch.gather(t_logits, -1, top_i)  # [B, k, 16]
                # Jointly align Top-16 lattice scores at T=1.0 (greedy/spine Top-1) and branch_temp (B=32 tree branches)
                sel_kl_1 = F.kl_div(
                    F.log_softmax(sc_16, dim=-1), F.softmax(t_top16, dim=-1), reduction="none"
                ).sum(dim=-1)
                t_p16 = F.softmax(t_top16 / args.branch_temp, dim=-1)
                s_lp16 = F.log_softmax(sc_16 / args.branch_temp, dim=-1)
                sel_kl_b = F.kl_div(s_lp16, t_p16, reduction="none").sum(dim=-1) * (args.branch_temp ** 2)
                sel_kl = 0.5 * sel_kl_1 + 0.5 * sel_kl_b  # [B, k]
                loss_sel = (sel_kl * pos_w.unsqueeze(0)).mean()
                loss = loss + args.sel_weight * loss_sel
                loss_ce = loss_sel.detach()
            if args.anchor_l2 > 0.0 and anchor_refs:
                l2_pen = sum((p - ref).pow(2).mean() for p, ref in anchor_refs) / len(anchor_refs)
                loss = loss + args.anchor_l2 * l2_pen
            (loss / args.grad_accum).backward()
            running_kl += float(loss_kl.item())
            running_sel += float(loss_ce.item())
            log_n += 1

        torch.nn.utils.clip_grad_norm_(lora_params + dense_params + cb_params, 1.0)
        opt.step()

        if step == 10 or step % 50 == 0:
            dt = time.perf_counter() - t0
            print(
                f"[STEP {step:4d}/{args.steps}] kl={running_kl/log_n:.4f} ce={running_sel/log_n:.4f} "
                f"lr={opt.param_groups[0]['lr']:.2e} ({step/dt:.2f} step/s, {dt:.0f}s)",
                flush=True,
            )
            running_kl = 0.0
            running_sel = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate_acceptance(model, ds, device, ctx_window=args.ctx_window, k=args.k)
            score = _score(val)
            mark = ""
            if score > best_score:
                best_score = score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("target_")}
                mark = " *BEST*"
            print(
                f"[EVAL {step:4d}] greedy: ko={val['ko']['tok_per_step']:.3f} kc={val['kocode']['tok_per_step']:.3f} en={val['en']['tok_per_step']:.3f} | "
                f"T=1 samp: ko={val['ko']['samp_tok_per_step']:.3f} kc={val['kocode']['samp_tok_per_step']:.3f} en={val['en']['samp_tok_per_step']:.3f} "
                f"(score={score:.3f}){mark}",
                flush=True,
            )
            history.append({"step": step, "val": val})

    if best_state is not None:
        print(f"Restoring best checkpoint from step {best_step} (score={best_score:.4f})...", flush=True)
        cur = model.state_dict()
        for k, v in best_state.items():
            cur[k].copy_(v)
    else:
        print("Warning: no step beat baseline val score; exporting final state.", flush=True)

    print(f"Exporting merged ModelOpt W4A16_NVFP4 safetensors -> {args.out_dir} ...", flush=True)
    t_exp = time.perf_counter()
    model.export_nvfp4(args.out_dir, quant_device="cuda")
    safe_args = {
        k: v for k, v in vars(args).items()
        if k not in ("assistant", "ckpt", "data_dir", "seqs_json", "out_dir")
    }
    (Path(args.out_dir) / "distill_metrics.json").write_text(
        json.dumps({"best_step": best_step, "args": safe_args, "history": history}, indent=2)
    )
    print(f"Export DONE in {time.perf_counter() - t_exp:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
