#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Stage-2 CandidateSelector distillation for Muse Glimmer 1.5 DFlash-2.

Freezes the 5-layer DFlash-2 transformer and refines `candidate_selector`
(`hidden_projection`, `predecessor_codebook`, `successor_codebook`) exclusively on
exact top-16 candidate transitions where the target token is already inside top-16,
with L2 anchor regularization toward the pretrained weights to prevent any English/code
regression. Runs in ~60 seconds on a single GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import DFlash2DraftModel
from train import CapturedDataset, evaluate_acceptance


@torch.no_grad()
def collect_selector_examples(
    model: DFlash2DraftModel,
    ds: CapturedDataset,
    indices: list[int],
    device: torch.device,
    ctx_window: int = 384,
    k: int = 15,
    anchors_per_seq: int = 14,
    seed: int = 2026,
):
    """Precompute exact (prop_h, cand_ids, unary, pred_id, target_slot, weight) where target in top-16."""
    model.eval()
    rng = random.Random(seed)
    pos_decay = [0.82 ** j for j in range(k)]

    prop_list, cand_list, unary_list, pred_list, slot_list, w_list = [], [], [], [], [], []
    t0 = time.perf_counter()

    # Batch over anchor blocks for fast extraction
    batch_items = []
    for idx in indices:
        s_off, s_len, s_plen = ds.metas[idx]
        is_roll = ds.cats[idx].endswith("_rollout")
        lo = max(16, s_plen) if (is_roll and s_len - s_plen > k + 8) else 16
        hi = s_len - k - 1
        if hi <= lo:
            continue
        n_pick = min(anchors_per_seq if is_roll else max(6, anchors_per_seq // 2), hi - lo + 1)
        for a_pos in sorted(rng.sample(range(lo, hi + 1), n_pick)):
            batch_items.append((idx, s_off, a_pos, is_roll))

    rng.shuffle(batch_items)
    bs = 16
    total_slots = 0
    kept_slots = 0

    for start in range(0, len(batch_items), bs):
        chunk = batch_items[start : start + bs]
        b = len(chunk)
        spans = []
        max_c = 0
        for idx, s_off, a_pos, is_roll in chunk:
            c_start = max(0, a_pos - ctx_window)
            c_len = a_pos - c_start
            max_c = max(max_c, c_len)
            spans.append((s_off, c_start, a_pos, c_len, is_roll))

        taps_np = np.zeros((b, max_c, ds.n_taps * ds.hidden), dtype=np.uint16)
        pos_np = np.zeros((b, max_c), dtype=np.int64)
        mask_np = np.zeros((b, max_c), dtype=np.bool_)
        anchor_np = np.zeros((b,), dtype=np.int64)
        tgt_h_np = np.zeros((b, k, ds.hidden), dtype=np.uint16)
        pred_ids_np = np.zeros((b, k), dtype=np.int64)

        for i, (s_off, c_start, a_pos, c_len, _) in enumerate(spans):
            pad = max_c - c_len
            taps_np[i, pad:] = ds.taps[s_off + c_start : s_off + a_pos]
            pos_np[i, pad:] = np.arange(c_start, a_pos, dtype=np.int64)
            if pad > 0:
                pos_np[i, :pad] = c_start
            mask_np[i, pad:] = True
            anchor_np[i] = int(ds.ids[s_off + a_pos])
            tgt_h_np[i] = ds.final_h[s_off + a_pos : s_off + a_pos + k]
            # Exact ground-truth predecessor token seen by teacher at position a_pos + j
            pred_ids_np[i] = ds.ids[s_off + a_pos : s_off + a_pos + k]

        ctx_taps = torch.from_numpy(taps_np).view(torch.bfloat16).to(device)
        ctx_pos = torch.from_numpy(pos_np).to(device)
        ctx_mask = torch.from_numpy(mask_np).to(device)
        anchor_ids = torch.from_numpy(anchor_np).to(device)
        tgt_h = torch.from_numpy(tgt_h_np).view(torch.bfloat16).to(device)
        pred_ids = torch.from_numpy(pred_ids_np).to(device)

        t_top1 = model.project_teacher_logits(tgt_h).argmax(dim=-1)  # [B, k]
        prop_h = model.forward_block(ctx_taps, ctx_pos, ctx_mask, anchor_ids, k=k)  # [B, k, H]
        s_logits = model.project_draft_logits(prop_h)  # [B, k, V]
        top_v, top_i = torch.topk(s_logits, 16, dim=-1)  # [B, k, 16]

        # Keep ONLY slots where teacher top-1 is already present in top-16 candidates (zero artificial outlier blowup!)
        eq = (top_i == t_top1.unsqueeze(-1))  # [B, k, 16]
        hit = eq.any(dim=-1)  # [B, k]
        slots = eq.float().argmax(dim=-1)  # [B, k]

        pw = torch.tensor(pos_decay, dtype=torch.float32, device=device).unsqueeze(0).expand(b, k)
        # Slightly upweight on-policy rollout transitions
        rw = torch.tensor([1.2 if sp[4] else 0.7 for sp in spans], dtype=torch.float32, device=device).unsqueeze(1)
        weights = pw * rw

        total_slots += b * k
        if hit.any():
            kept_slots += int(hit.sum().item())
            prop_list.append(prop_h[hit].cpu())
            cand_list.append(top_i[hit].to(torch.int32).cpu())
            unary_list.append(top_v[hit].cpu())
            pred_list.append(pred_ids[hit].to(torch.int32).cpu())
            slot_list.append(slots[hit].to(torch.int16).cpu())
            w_list.append(weights[hit].cpu())

        if (start // bs + 1) % 100 == 0:
            print(
                f"  extracted {min(start+bs, len(batch_items))}/{len(batch_items)} blocks "
                f"(kept {kept_slots:,}/{total_slots:,} = {100*kept_slots/max(1,total_slots):.1f}%, {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    data = {
        "prop_h": torch.cat(prop_list, dim=0).to(device),       # [N, H] bf16
        "cand_ids": torch.cat(cand_list, dim=0).to(device),     # [N, 16] int32
        "unary": torch.cat(unary_list, dim=0).to(device),       # [N, 16] fp32
        "pred_ids": torch.cat(pred_list, dim=0).to(device),     # [N] int32
        "target_slot": torch.cat(slot_list, dim=0).to(device),  # [N] int16
        "weight": torch.cat(w_list, dim=0).to(device),          # [N] fp32
    }
    print(
        f"Collected {data['prop_h'].shape[0]:,} valid top-16 transitions "
        f"({data['prop_h'].nbytes / 1048576.0:.1f} MiB VRAM) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant", required=True, help="Stage-1 (or base) DFlash-2 dir")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seqs-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--anchors-per-seq", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr-proj", type=float, default=3e-4)
    ap.add_argument("--lr-cb", type=float, default=8e-4)
    ap.add_argument("--anchor-l2", type=float, default=1e-3, help="L2 pull toward pretrained selector weights")
    ap.add_argument("--ctx-window", type=int, default=384)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    ds = CapturedDataset(args.data_dir, args.seqs_json)
    model = DFlash2DraftModel(args.assistant, args.ckpt, lora_r=0, device="cuda")

    base_val = evaluate_acceptance(model, ds, device, ctx_window=args.ctx_window, k=args.k)
    print(
        f"[SEL BASE] val tok/step: ko={base_val['ko']['tok_per_step']:.3f} (p1={base_val['ko']['pos1_acc']:.3f}), "
        f"kocode={base_val['kocode']['tok_per_step']:.3f}, en={base_val['en']['tok_per_step']:.3f}, "
        f"all={base_val['all']['tok_per_step']:.3f}",
        flush=True,
    )

    tr = collect_selector_examples(
        model, ds, ds.train_indices, device,
        ctx_window=args.ctx_window, k=args.k, anchors_per_seq=args.anchors_per_seq, seed=args.seed,
    )

    # Freeze everything except candidate_selector; promote codebooks to FP32 master weights during optimization
    for p in model.parameters():
        p.requires_grad = False

    sel_proj = model.sel_proj
    sel_proj.requires_grad = True
    pred_cb_f32 = torch.nn.Parameter(model.pred_cb.detach().float().clone())
    succ_cb_f32 = torch.nn.Parameter(model.succ_cb.detach().float().clone())

    # Snapshot pretrained weights for L2 anchor regularization
    orig_proj = sel_proj.detach().clone()
    orig_pred = pred_cb_f32.detach().clone()
    orig_succ = succ_cb_f32.detach().clone()

    opt = torch.optim.AdamW(
        [
            {"params": [sel_proj], "lr": args.lr_proj, "weight_decay": 0.0},
            {"params": [pred_cb_f32, succ_cb_f32], "lr": args.lr_cb, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    n = tr["prop_h"].shape[0]
    best_score = base_val["ko"]["tok_per_step"] + 0.35 * base_val["kocode"]["tok_per_step"] + 0.35 * base_val["en"]["tok_per_step"]
    best_sel = None
    best_ep = 0

    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        tot_loss = 0.0
        tot_acc = 0.0
        nb = 0
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(1, args.epochs)))
        opt.param_groups[0]["lr"] = args.lr_proj * mult
        opt.param_groups[1]["lr"] = args.lr_cb * mult

        for i in range(0, n, args.batch_size):
            idx = perm[i : i + args.batch_size]
            ph_in = tr["prop_h"][idx]
            cands = tr["cand_ids"][idx].long()       # [B, 16]
            unary = tr["unary"][idx]                 # [B, 16]
            preds = tr["pred_ids"][idx].long()       # [B]
            slots = tr["target_slot"][idx].long()    # [B]
            w = tr["weight"][idx]                    # [B]

            proj_h = F.linear(ph_in.float(), sel_proj)           # [B, R]
            pv = F.embedding(preds, pred_cb_f32)                 # [B, R]
            sv = F.embedding(cands, succ_cb_f32)                 # [B, 16, R]
            scores = unary + ((pv * proj_h).unsqueeze(1) * sv).sum(dim=-1)  # [B, 16]

            ce = F.cross_entropy(scores, slots, reduction="none")
            loss_ce = (ce * w).mean()

            # L2 anchor regularization only on active rows + sel_proj
            l2 = (sel_proj - orig_proj).pow(2).mean()
            u_preds = preds.unique()
            u_cands = cands.unique()
            l2 = l2 + (pred_cb_f32[u_preds] - orig_pred[u_preds]).pow(2).mean()
            l2 = l2 + (succ_cb_f32[u_cands] - orig_succ[u_cands]).pow(2).mean()
            loss = loss_ce + args.anchor_l2 * l2

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([sel_proj, pred_cb_f32, succ_cb_f32], 1.0)
            opt.step()

            tot_loss += float(loss_ce.item())
            tot_acc += float((scores.argmax(dim=-1) == slots).float().mean().item())
            nb += 1

        # Sync BF16 codebooks back into model for exact BF16 evaluation
        with torch.no_grad():
            model.pred_cb.copy_(pred_cb_f32.to(torch.bfloat16))
            model.succ_cb.copy_(succ_cb_f32.to(torch.bfloat16))

        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            val = evaluate_acceptance(model, ds, device, ctx_window=args.ctx_window, k=args.k)
            score = val["ko"]["tok_per_step"] + 0.35 * val["kocode"]["tok_per_step"] + 0.35 * val["en"]["tok_per_step"]
            mark = ""
            if score > best_score:
                best_score = score
                best_ep = ep
                best_sel = (
                    sel_proj.detach().cpu().clone(),
                    pred_cb_f32.detach().to(torch.bfloat16).cpu().clone(),
                    succ_cb_f32.detach().to(torch.bfloat16).cpu().clone(),
                )
                mark = " *BEST*"
            print(
                f"[SEL EP {ep:2d}/{args.epochs}] tr_ce={tot_loss/nb:.4f} tr_acc={tot_acc/nb:.3f} | "
                f"val tok/step: ko={val['ko']['tok_per_step']:.3f} (p1={val['ko']['pos1_acc']:.3f}), "
                f"kocode={val['kocode']['tok_per_step']:.3f}, en={val['en']['tok_per_step']:.3f}, "
                f"all={val['all']['tok_per_step']:.3f}{mark}",
                flush=True,
            )

    if best_sel is not None:
        print(f"Restoring best selector from epoch {best_ep} (score={best_score:.4f})...", flush=True)
        with torch.no_grad():
            model.sel_proj.copy_(best_sel[0].to(device))
            model.pred_cb.copy_(best_sel[1].to(device))
            model.succ_cb.copy_(best_sel[2].to(device))
    else:
        print("Warning: selector did not beat base score; restoring base selector.", flush=True)
        with torch.no_grad():
            model.sel_proj.copy_(orig_proj)
            model.pred_cb.copy_(orig_pred.to(torch.bfloat16))
            model.succ_cb.copy_(orig_succ.to(torch.bfloat16))

    print(f"Exporting final Stage-2 NVFP4 safetensors -> {args.out_dir} ...", flush=True)
    # Re-export preserving all NVFP4 weights from Stage-1 verbatim (zero extra re-quantization loss!)
    from safetensors import safe_open
    from safetensors.torch import save_file
    import shutil

    src_dir = Path(args.assistant)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    with safe_open(str(src_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k_name in f.keys():
            tensors[k_name] = f.get_tensor(k_name)
    tensors["candidate_selector.hidden_projection.weight"] = model.sel_proj.detach().to(torch.bfloat16).cpu()
    tensors["candidate_selector.predecessor_codebook"] = model.pred_cb.detach().to(torch.bfloat16).cpu()
    tensors["candidate_selector.successor_codebook"] = model.succ_cb.detach().to(torch.bfloat16).cpu()

    for fn in ("config.json", "hf_quant_config.json", "LICENSE", "USAGE_POLICY.md"):
        s = src_dir / fn
        if s.is_file():
            shutil.copy2(s, out_dir / fn)
    save_file(tensors, str(out_dir / "model.safetensors"))
    print("Stage-2 DONE ->", out_dir, flush=True)


if __name__ == "__main__":
    main()
