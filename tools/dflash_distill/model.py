# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""Exact PyTorch implementation of Muse Glimmer 1.5's 5-layer DFlash-2 drafter.

Bit-level algorithmic match with `engine/src/glimmer/glimmer_dflash2.cu`:
- Target shared NVFP4 `embed_tokens` (unnormalized) & `lm_head` (output_multiplier + softcap)
- Context projection `fc` [6656, 33280] -> `hidden_norm` -> per-layer K/V (k_norm + NeoX RoPE)
- 5 layers of:
    input_layernorm -> attention_conv (phase 0) -> qkv (q_norm, k_norm, NeoX RoPE)
    -> GQA 32/8 bidirectional block attention over [ctx_kv, block_kv] -> o_proj
    -> attention_conv (phase 1) + residual
    -> post_attention_layernorm -> mlp_conv (phase 0) -> SwiGLU -> mlp_conv (phase 1) + residual
- Final `norm` -> `lm_head` unary logits + `candidate_selector` pairwise scoring
- Optional LoRA adapters on all NVFP4 linear projections + exact NVFP4 safetensors export.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from nvfp4 import dequant_nvfp4, quant_nvfp4


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    rs = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (xf * rs).to(x.dtype)
    return (y.float() * weight.float()).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply NeoX half-split RoPE to x [..., T, H, D=128], pos [..., T]."""
    half = x.shape[-1] // 2
    angles = pos.float().unsqueeze(-1) * inv_freq.float()  # [..., T, 64]
    cs = torch.cos(angles).unsqueeze(-2)  # [..., T, 1, 64]
    sn = torch.sin(angles).unsqueeze(-2)
    xf = x.float()
    a = xf[..., :half]
    b = xf[..., half:]
    o0 = a * cs - b * sn
    o1 = b * cs + a * sn
    return torch.cat([o0, o1], dim=-1).to(x.dtype)


class LoRALinear(nn.Module):
    """Frozen BF16 base weight (dequantized from NVFP4) + trainable FP32 LoRA adapter."""

    def __init__(self, weight_bf16: torch.Tensor, rank: int = 64, alpha: float = 64.0):
        super().__init__()
        out_f, in_f = weight_bf16.shape
        self.register_buffer("weight", weight_bf16.contiguous())
        self.rank = rank
        self.scale = (alpha / rank) if rank > 0 else 0.0
        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight)
        if self.lora_a is not None:
            xa = F.linear(x.float(), self.lora_a)
            delta = F.linear(xa, self.lora_b) * self.scale
            out = out + delta.to(out.dtype)
        return out

    @torch.no_grad()
    def merged_weight_f32(self) -> torch.Tensor:
        w = self.weight.float()
        if self.lora_a is not None:
            w = w + (self.lora_b.float() @ self.lora_a.float()) * self.scale
        return w


class DynamicGroupedConv(nn.Module):
    """2-tap grouped dynamic depthwise conv matching `df_grouped_conv_vec_k` / `df_conv_finish_add_rmsnorm_k`.

    Stored natively in BF16 in `model.safetensors` (zero 4-bit quantization loss on export!).
    Optional low-rank LoRA on `kernel_projection` prevents overfitting while merging losslessly into BF16.
    """

    def __init__(self, base_kernel: torch.Tensor, proj_weight: torch.Tensor, group_size: int = 16, conv_lora_r: int = 0, conv_lora_alpha: float = 32.0):
        super().__init__()
        self.group_size = group_size
        self.base_kernel = nn.Parameter(base_kernel.float().clone())  # [2, 2, H]
        self.conv_lora_r = conv_lora_r
        if conv_lora_r > 0:
            self.register_buffer("kernel_projection_base", proj_weight.to(torch.bfloat16).contiguous())
            out_f, in_f = proj_weight.shape
            self.conv_lora_scale = conv_lora_alpha / conv_lora_r
            self.conv_lora_a = nn.Parameter(torch.empty(conv_lora_r, in_f, dtype=torch.float32))
            self.conv_lora_b = nn.Parameter(torch.zeros(out_f, conv_lora_r, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.conv_lora_a, a=math.sqrt(5))
            self.kernel_projection = None
        else:
            self.kernel_projection = nn.Parameter(proj_weight.float().clone())  # [4*num_groups, H]
            self.conv_lora_a = None
            self.conv_lora_b = None

    def project_delta(self, h_norm: torch.Tensor) -> torch.Tensor:
        # h_norm: [B, R, H] -> delta: [B, R, 4, num_groups]
        b, r, h = h_norm.shape
        ng = h // self.group_size
        if self.conv_lora_a is not None:
            d = F.linear(h_norm, self.kernel_projection_base)
            xa = F.linear(h_norm.float(), self.conv_lora_a)
            d = d + (F.linear(xa, self.conv_lora_b) * self.conv_lora_scale).to(d.dtype)
        else:
            d = F.linear(h_norm, self.kernel_projection.to(h_norm.dtype))
        return d.view(b, r, 4, ng)

    @torch.no_grad()
    def merged_proj_bf16(self) -> torch.Tensor:
        if self.conv_lora_a is not None:
            w = self.kernel_projection_base.float() + (self.conv_lora_b.float() @ self.conv_lora_a.float()) * self.conv_lora_scale
            return w.to(torch.bfloat16).cpu()
        return self.kernel_projection.detach().to(torch.bfloat16).cpu()

    def apply_phase(self, x: torch.Tensor, delta: torch.Tensor, phase: int) -> torch.Tensor:
        # x: [B, R, H], delta: [B, R, 4, ng]
        b, r, h = x.shape
        ng = h // self.group_size
        g = self.group_size
        xf = x.float().view(b, r, ng, g)
        bk = self.base_kernel[phase].float().view(2, 1, 1, ng, g)
        k0 = bk[0] + delta[:, :, 2 * phase + 0, :].float().unsqueeze(-1)
        out = k0 * xf
        if r > 1:
            k1 = bk[1] + delta[:, 1:, 2 * phase + 1, :].float().unsqueeze(-1)
            out[:, 1:] = out[:, 1:] + k1 * xf[:, :-1]
        return out.view(b, r, h).to(x.dtype)


class DFlash2Layer(nn.Module):
    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        cfg: dict[str, Any],
        lora_r: int,
        lora_alpha: float,
        conv_lora_r: int = 0,
        conv_lora_alpha: float = 32.0,
    ):
        super().__init__()
        self.heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        gs = int(cfg.get("conv_group_size", 16))

        self.input_layernorm = nn.Parameter(weights["input_layernorm.weight"].float().clone())
        self.post_attention_layernorm = nn.Parameter(weights["post_attention_layernorm.weight"].float().clone())
        self.q_norm = nn.Parameter(weights["self_attn.q_norm.weight"].float().clone())
        self.k_norm = nn.Parameter(weights["self_attn.k_norm.weight"].float().clone())

        self.q_proj = LoRALinear(weights["self_attn.q_proj"], lora_r, lora_alpha)
        self.k_proj = LoRALinear(weights["self_attn.k_proj"], lora_r, lora_alpha)
        self.v_proj = LoRALinear(weights["self_attn.v_proj"], lora_r, lora_alpha)
        self.o_proj = LoRALinear(weights["self_attn.o_proj"], lora_r, lora_alpha)

        self.gate_proj = LoRALinear(weights["mlp.gate_proj"], lora_r, lora_alpha)
        self.up_proj = LoRALinear(weights["mlp.up_proj"], lora_r, lora_alpha)
        self.down_proj = LoRALinear(weights["mlp.down_proj"], lora_r, lora_alpha)

        self.attention_conv = DynamicGroupedConv(
            weights["attention_conv.base_kernel"],
            weights["attention_conv.kernel_projection.weight"],
            gs,
            conv_lora_r=conv_lora_r,
            conv_lora_alpha=conv_lora_alpha,
        )
        self.mlp_conv = DynamicGroupedConv(
            weights["mlp_conv.base_kernel"],
            weights["mlp_conv.kernel_projection.weight"],
            gs,
            conv_lora_r=conv_lora_r,
            conv_lora_alpha=conv_lora_alpha,
        )

    def project_ctx_kv(self, ctx_norm: torch.Tensor, ctx_pos: torch.Tensor, inv_freq: torch.Tensor):
        # ctx_norm: [B, C, H]
        b, c, _ = ctx_norm.shape
        k = self.k_proj(ctx_norm).view(b, c, self.kv_heads, self.head_dim)
        v = self.v_proj(ctx_norm).view(b, c, self.kv_heads, self.head_dim)
        k = rms_norm(k, self.k_norm, self.eps)
        k = apply_neox_rope(k, ctx_pos, inv_freq)
        return k, v

    def forward(
        self,
        h: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        blk_pos: torch.Tensor,
        inv_freq: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, r, _ = h.shape
        h_norm = rms_norm(h, self.input_layernorm, self.eps)
        a_delta = self.attention_conv.project_delta(h_norm)
        x_in = self.attention_conv.apply_phase(h_norm, a_delta, 0)

        q = self.q_proj(x_in).view(b, r, self.heads, self.head_dim)
        kb = self.k_proj(x_in).view(b, r, self.kv_heads, self.head_dim)
        vb = self.v_proj(x_in).view(b, r, self.kv_heads, self.head_dim)

        q = apply_neox_rope(rms_norm(q, self.q_norm, self.eps), blk_pos, inv_freq)
        kb = apply_neox_rope(rms_norm(kb, self.k_norm, self.eps), blk_pos, inv_freq)

        k_all = torch.cat([ctx_k, kb], dim=1)  # [B, C+R, kv_heads, D]
        v_all = torch.cat([ctx_v, vb], dim=1)

        # Transpose to [B, H, T, D] for SDPA (enable_gqa=True on PyTorch >=2.5)
        qt = q.transpose(1, 2)
        kt = k_all.transpose(1, 2)
        vt = v_all.transpose(1, 2)
        if self.heads != self.kv_heads:
            rep = self.heads // self.kv_heads
            kt = kt.repeat_interleave(rep, dim=1)
            vt = vt.repeat_interleave(rep, dim=1)

        attn_out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, r, self.heads * self.head_dim)
        y = self.o_proj(attn_out)
        h = h + self.attention_conv.apply_phase(y, a_delta, 1)

        h_norm2 = rms_norm(h, self.post_attention_layernorm, self.eps)
        m_delta = self.mlp_conv.project_delta(h_norm2)
        m_in = self.mlp_conv.apply_phase(h_norm2, m_delta, 0)
        act = F.silu(self.gate_proj(m_in).float()).to(h.dtype) * self.up_proj(m_in)
        my = self.down_proj(act)
        h = h + self.mlp_conv.apply_phase(my, m_delta, 1)
        return h


class DFlash2DraftModel(nn.Module):
    """Exact Muse Glimmer 1.5 DFlash-2 draft model with LoRA + NVFP4 export."""

    def __init__(
        self,
        assistant_dir: str | Path,
        target_ckpt_dir: str | Path,
        lora_r: int = 64,
        lora_alpha: float = 64.0,
        conv_lora_r: int = 0,
        conv_lora_alpha: float = 32.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.assistant_dir = Path(assistant_dir)
        self.target_ckpt_dir = Path(target_ckpt_dir)
        self.cfg = json.loads((self.assistant_dir / "config.json").read_text())
        tcfg_full = json.loads((self.target_ckpt_dir / "config.json").read_text())
        self.tcfg = tcfg_full.get("text_config", tcfg_full)

        self.hidden = int(self.cfg["hidden_size"])
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-5))
        dfc = self.cfg.get("dflash_config") or {}
        self.block_size = int(dfc.get("block_size", self.cfg.get("block_size", 16)))
        self.mask_token_id = int(dfc.get("mask_token_id", self.cfg.get("mask_token_id", 201818)))
        self.selector_rank = int(dfc.get("selector_rank", self.cfg.get("candidate_selector_rank", 256)))
        self.cfg["conv_group_size"] = int(dfc.get("conv_group_size", self.cfg.get("conv_group_size", 16)))
        self.teacher_output_multiplier = float(self.tcfg.get("output_multiplier", 0.19611613513818404))
        self.teacher_softcap = float(self.tcfg.get("final_logit_softcapping") or 20.0)
        self.draft_output_multiplier = float(dfc.get("output_multiplier", 1.0))
        self.draft_softcap = float(dfc.get("final_logit_softcapping") or 0.0)
        rp = self.cfg.get("rope_parameters") or {}
        rope_theta = float(rp.get("rope_theta", self.cfg.get("rope_theta", 500000.0)))
        hd = int(self.cfg["head_dim"])
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd // 2, dtype=torch.float32) / (hd // 2)))
        self.register_buffer("inv_freq", inv_freq)

        # Load assistant checkpoint tensors (dequantizing NVFP4 -> BF16)
        raw = self._load_safetensors_dir(self.assistant_dir, device)
        self.fc = LoRALinear(self._get_linear(raw, "fc", device), lora_r, lora_alpha)
        self.hidden_norm = nn.Parameter(raw["hidden_norm.weight"].float().clone())
        self.norm = nn.Parameter(raw["norm.weight"].float().clone())

        layers = []
        for l in range(self.n_layers):
            p = f"layers.{l}."
            lw = {
                "input_layernorm.weight": raw[p + "input_layernorm.weight"],
                "post_attention_layernorm.weight": raw[p + "post_attention_layernorm.weight"],
                "self_attn.q_norm.weight": raw[p + "self_attn.q_norm.weight"],
                "self_attn.k_norm.weight": raw[p + "self_attn.k_norm.weight"],
                "self_attn.q_proj": self._get_linear(raw, p + "self_attn.q_proj", device),
                "self_attn.k_proj": self._get_linear(raw, p + "self_attn.k_proj", device),
                "self_attn.v_proj": self._get_linear(raw, p + "self_attn.v_proj", device),
                "self_attn.o_proj": self._get_linear(raw, p + "self_attn.o_proj", device),
                "mlp.gate_proj": self._get_linear(raw, p + "mlp.gate_proj", device),
                "mlp.up_proj": self._get_linear(raw, p + "mlp.up_proj", device),
                "mlp.down_proj": self._get_linear(raw, p + "mlp.down_proj", device),
                "attention_conv.base_kernel": raw[p + "attention_conv.base_kernel"],
                "attention_conv.kernel_projection.weight": raw[p + "attention_conv.kernel_projection.weight"],
                "mlp_conv.base_kernel": raw[p + "mlp_conv.base_kernel"],
                "mlp_conv.kernel_projection.weight": raw[p + "mlp_conv.kernel_projection.weight"],
            }
            layers.append(DFlash2Layer(lw, self.cfg, lora_r, lora_alpha, conv_lora_r=conv_lora_r, conv_lora_alpha=conv_lora_alpha))
        self.layers = nn.ModuleList(layers)

        # Candidate selector (BF16 in checkpoint; keep FP32 master weights so Adam updates never underflow)
        self.sel_proj = nn.Parameter(raw["candidate_selector.hidden_projection.weight"].float().clone())
        self.pred_cb = nn.Parameter(raw["candidate_selector.predecessor_codebook"].float().clone())
        self.succ_cb = nn.Parameter(raw["candidate_selector.successor_codebook"].float().clone())
        del raw

        # Load frozen target embed_tokens & lm_head from 30B base model
        emb_w, lm_w = self._load_target_embed_and_head(self.target_ckpt_dir, device)
        self.register_buffer("target_embed", emb_w)
        self.register_buffer("target_lm_head", lm_w)
        self.to(device)

    @staticmethod
    def _load_safetensors_dir(d: Path, device: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        idx_p = d / "model.safetensors.index.json"
        if idx_p.is_file():
            idx = json.loads(idx_p.read_text())
            files = sorted(set(idx["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        for fn in files:
            with safe_open(str(d / fn), framework="pt", device="cpu") as f:
                for k in f.keys():
                    out[k] = f.get_tensor(k)
        return out

    @staticmethod
    def _get_linear(raw: dict[str, torch.Tensor], pfx: str, device: str) -> torch.Tensor:
        w = raw[pfx + ".weight"]
        if (pfx + ".weight_scale") in raw:
            return dequant_nvfp4(w, raw[pfx + ".weight_scale"], raw[pfx + ".weight_scale_2"], torch.bfloat16, device).cpu()
        return w.to(torch.bfloat16)

    @staticmethod
    def _load_target_embed_and_head(ckpt_dir: Path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())
        wm = idx["weight_map"]
        # Support both `language_model.model.embed_tokens` and `model.embed_tokens` prefixes
        emb_pfx = next(
            k[: -len(".weight")] for k in wm if k.endswith("embed_tokens.weight")
        )
        lm_pfx = next(
            k[: -len(".weight")] for k in wm if k.endswith("lm_head.weight")
        )
        needed = {}
        for pfx in (emb_pfx, lm_pfx):
            for suf in (".weight", ".weight_scale", ".weight_scale_2"):
                name = pfx + suf
                if name in wm:
                    with safe_open(str(ckpt_dir / wm[name]), framework="pt", device="cpu") as f:
                        needed[name] = f.get_tensor(name)
        emb = DFlash2DraftModel._get_linear(needed, emb_pfx, device)
        lm = DFlash2DraftModel._get_linear(needed, lm_pfx, device)
        return emb, lm

    def project_teacher_logits(self, h_norm: torch.Tensor) -> torch.Tensor:
        # Teacher 30B final_norm hidden -> fp32 logits with Glimmer output_multiplier + softcap
        logits = F.linear(h_norm.to(torch.bfloat16), self.target_lm_head).float()
        if self.teacher_output_multiplier != 1.0:
            logits = logits * self.teacher_output_multiplier
        if self.teacher_softcap > 0.0:
            logits = torch.tanh(logits / self.teacher_softcap) * self.teacher_softcap
        return logits

    def project_draft_logits(self, h_norm: torch.Tensor) -> torch.Tensor:
        # DFlash-2 draft hidden -> fp32 logits matching glimmer_dflash2.cu (c.output_multiplier=1.0, c.softcap=0.0)
        logits = F.linear(h_norm.to(torch.bfloat16), self.target_lm_head).float()
        if self.draft_output_multiplier != 1.0:
            logits = logits * self.draft_output_multiplier
        if self.draft_softcap > 0.0:
            logits = torch.tanh(logits / self.draft_softcap) * self.draft_softcap
        return logits

    def forward_block(
        self,
        ctx_taps: torch.Tensor,
        ctx_pos: torch.Tensor,
        ctx_valid_mask: torch.Tensor | None,
        anchor_ids: torch.Tensor,
        k: int = 15,
    ) -> torch.Tensor:
        """Run DFlash-2 over a batch of blocks.

        Args:
            ctx_taps: [B, C, 5*H] bf16 teacher tap hidden states
            ctx_pos:  [B, C] int64 context positions
            ctx_valid_mask: optional [B, C] bool (True = valid context token, False = left-pad)
            anchor_ids: [B] int64 anchor token IDs at position `base_pos = ctx_pos[:, -1] + 1`
            k: number of draft slots (default 15, block_rows = k + 1 = 16)
        Returns:
            prop_h: [B, k, H] bf16 post-final-norm hidden states for draft positions 1..k
        """
        b, c, _ = ctx_taps.shape
        r = k + 1
        dev = ctx_taps.device

        # Build block token ids: [anchor, mask, mask, ..., mask]
        blk_ids = torch.full((b, r), self.mask_token_id, dtype=torch.long, device=dev)
        blk_ids[:, 0] = anchor_ids
        h = F.embedding(blk_ids, self.target_embed)  # [B, R, H] bf16, unnormalized

        base_pos = ctx_pos[:, -1:] + 1  # [B, 1]
        blk_pos = base_pos + torch.arange(r, device=dev, dtype=torch.long).unsqueeze(0)  # [B, R]

        ctx_h = rms_norm(self.fc(ctx_taps), self.hidden_norm, self.eps)  # [B, C, H]

        attn_mask = None
        if ctx_valid_mask is not None:
            # [B, 1, 1, C+R] bool mask for SDPA (True = attend)
            blk_valid = torch.ones((b, r), dtype=torch.bool, device=dev)
            attn_mask = torch.cat([ctx_valid_mask, blk_valid], dim=1)[:, None, None, :]

        for layer in self.layers:
            ck, cv = layer.project_ctx_kv(ctx_h, ctx_pos, self.inv_freq)
            h = layer(h, ck, cv, blk_pos, self.inv_freq, attn_mask)

        h_out = rms_norm(h[:, 1:, :], self.norm, self.eps)  # [B, k, H]
        return h_out

    def score_selector(
        self,
        prop_h: torch.Tensor,
        pred_ids: torch.Tensor,
        cand_ids: torch.Tensor,
        unary: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact candidate_selector transition scores for [B, k, K] candidates.

        Args:
            prop_h:   [B, k, H] bf16
            pred_ids: [B, k] int64 (anchor at e=0, true/selected pred at e>0)
            cand_ids: [B, k, K] int64 candidate token ids
            unary:    [B, k, K] fp32 unary logits
        Returns:
            scores:   [B, k, K] fp32
        """
        proj_h = F.linear(prop_h, self.sel_proj.to(prop_h.dtype)).float()  # [B, k, R]
        pred_v = F.embedding(pred_ids, self.pred_cb).float()  # [B, k, R]
        ph = pred_v * proj_h  # [B, k, R]
        succ_v = F.embedding(cand_ids, self.succ_cb).float()  # [B, k, K, R]
        pair = (ph.unsqueeze(2) * succ_v).sum(dim=-1)  # [B, k, K]
        return unary + pair

    @torch.no_grad()
    def greedy_propose(
        self,
        ctx_taps: torch.Tensor,
        ctx_pos: torch.Tensor,
        anchor_id: int,
        k: int = 15,
    ) -> list[int]:
        """Exact greedy DFlash-2 proposal matching `glimmer_dflash2.cu` sequential argmax chain."""
        dev = ctx_taps.device
        anchor = torch.tensor([anchor_id], dtype=torch.long, device=dev)
        prop_h = self.forward_block(ctx_taps, ctx_pos, None, anchor, k=k)  # [1, k, H]
        logits = self.project_draft_logits(prop_h)[0]  # [k, V]
        top_vals, top_ids = torch.topk(logits, 16, dim=-1)  # [k, 16]
        proj_h = F.linear(prop_h[0], self.sel_proj.to(prop_h.dtype)).float()  # [k, R]

        path = []
        pred_id = anchor_id
        for e in range(k):
            cands = top_ids[e]  # [16]
            succ_v = F.embedding(cands, self.succ_cb).float()  # [16, R]
            pred_v = self.pred_cb[pred_id].float()  # [R]
            ph = pred_v * proj_h[e]  # [R]
            scores = top_vals[e] + (succ_v @ ph)  # [16]
            best_c = int(scores.argmax().item())
            chosen = int(cands[best_c].item())
            path.append(chosen)
            pred_id = chosen
        return path

    @torch.no_grad()
    def export_nvfp4(self, out_dir: str | Path, quant_device: str = "cuda") -> None:
        """Export model.safetensors, copying untouched NVFP4 tensors verbatim (zero quantization drift!)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        orig_raw = self._load_safetensors_dir(self.assistant_dir, "cpu")
        tensors: dict[str, torch.Tensor] = {}

        def save_nvfp4_mod(name: str, mod: LoRALinear):
            # If no LoRA adapter is attached, preserve original NVFP4 bytes & scales bit-for-bit!
            if mod.lora_a is None:
                tensors[f"{name}.weight"] = orig_raw[f"{name}.weight"]
                tensors[f"{name}.weight_scale"] = orig_raw[f"{name}.weight_scale"]
                tensors[f"{name}.weight_scale_2"] = orig_raw[f"{name}.weight_scale_2"]
                return
            w_f32 = mod.merged_weight_f32()
            w_u8, w_s, w_s2 = quant_nvfp4(w_f32, device=quant_device)
            tensors[f"{name}.weight"] = w_u8
            tensors[f"{name}.weight_scale"] = w_s
            tensors[f"{name}.weight_scale_2"] = w_s2

        save_nvfp4_mod("fc", self.fc)
        tensors["hidden_norm.weight"] = self.hidden_norm.detach().to(torch.bfloat16).cpu()
        tensors["norm.weight"] = self.norm.detach().to(torch.bfloat16).cpu()

        for l, ly in enumerate(self.layers):
            p = f"layers.{l}."
            tensors[p + "input_layernorm.weight"] = ly.input_layernorm.detach().to(torch.bfloat16).cpu()
            tensors[p + "post_attention_layernorm.weight"] = ly.post_attention_layernorm.detach().to(torch.bfloat16).cpu()
            tensors[p + "self_attn.q_norm.weight"] = ly.q_norm.detach().to(torch.bfloat16).cpu()
            tensors[p + "self_attn.k_norm.weight"] = ly.k_norm.detach().to(torch.bfloat16).cpu()
            save_nvfp4_mod(p + "self_attn.q_proj", ly.q_proj)
            save_nvfp4_mod(p + "self_attn.k_proj", ly.k_proj)
            save_nvfp4_mod(p + "self_attn.v_proj", ly.v_proj)
            save_nvfp4_mod(p + "self_attn.o_proj", ly.o_proj)
            save_nvfp4_mod(p + "mlp.gate_proj", ly.gate_proj)
            save_nvfp4_mod(p + "mlp.up_proj", ly.up_proj)
            save_nvfp4_mod(p + "mlp.down_proj", ly.down_proj)
            tensors[p + "attention_conv.base_kernel"] = ly.attention_conv.base_kernel.detach().to(torch.bfloat16).cpu()
            tensors[p + "attention_conv.kernel_projection.weight"] = ly.attention_conv.merged_proj_bf16()
            tensors[p + "mlp_conv.base_kernel"] = ly.mlp_conv.base_kernel.detach().to(torch.bfloat16).cpu()
            tensors[p + "mlp_conv.kernel_projection.weight"] = ly.mlp_conv.merged_proj_bf16()

        tensors["candidate_selector.hidden_projection.weight"] = self.sel_proj.detach().to(torch.bfloat16).cpu()
        tensors["candidate_selector.predecessor_codebook"] = self.pred_cb.detach().to(torch.bfloat16).cpu()
        tensors["candidate_selector.successor_codebook"] = self.succ_cb.detach().to(torch.bfloat16).cpu()

        for fn in ("config.json", "hf_quant_config.json", "LICENSE", "USAGE_POLICY.md"):
            src = self.assistant_dir / fn
            if src.is_file():
                shutil.copy2(src, out / fn)
        save_file(tensors, str(out / "model.safetensors"))
