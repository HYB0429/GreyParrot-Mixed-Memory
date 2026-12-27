# -*- coding: utf-8 -*-
"""PAA-L：把 PAA 的读出从 O(T²) 的 softmax attention 换成 O(T) 的「窗口 softmax + 码本槽线性注意力」。

问题：PAA（paa.py / PAALookupFusion）读出时对 全部历史 j 求 q·K̂_j → (B,H,T,T) logits → softmax，
      T=4096 时 16 头 × 4096² = 2.7 亿元素/层，T=64k 时 670 亿 —— 仍是平方复杂度、显存 O(T²)。

线性化思路（利用"key 只来自 basis 码本"）：
  · 窗口内（最后 W 个 token）：保留 精确 causal softmax attention（O(T·W)，与原来逐位一致）；
  · 窗口外/历史：用线性注意力 φ(q)=elu(q)+1，键特征来自码本 slots ψ_s = elu(basis_g[s])+1：
         f_{t,s} = φ(q_t)·ψ_s           (B,T,H,S)            S = basis_slots (e.g. 64)
         score(q_t, K̂_j) ≈ Σ_s f_{t,s} · w_{j,s}              （w_{j,s} = top-k 槽位权重，稀疏 K=2）
    → 历史被折叠成两个 state：A_s = Σ_j w_{j,s} V̂_j  (B,H,S,dh)、Z_s = Σ_j w_{j,s} (B,H,S)
    → 读出 y_lin = Σ_s f_{t,s} A_s / (Σ_s f_{t,s} Z_s)      O(T·S·dh) 时间、O(1)/chunk 状态
  · 总：y = y_win + lin_scale ⊙ y_lin（每头一个可学标量，初值 1）
复杂度：时间 O(T·(W+C+S+C)·dh)，显存 O(T·(S+C)) 而不是 O(T²)。
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .paa import PAALookupFusion, PAATableConfig
from .rkm import _rotate_pairs  # noqa: F401  (not used here; keep import light)


class PAALinearFusion(PAALookupFusion):
    def __init__(self, cfg: PAATableConfig, chunk: int = 64, gate_init: float = 1.0):
        super().__init__(cfg)
        self.rd_chunk = int(chunk)
        self.lin_scale = nn.Parameter(torch.full((self.H,), float(gate_init)))

    # ---------- 精确滑窗 softmax attention（O(T·(C+W))） ----------
    def _win_attn(self, q, k, v, T):
        B, H, dh, W = q.shape[0], self.H, self.dh, self.cfg.window
        C = max(1, self.rd_chunk)
        y = q.new_zeros(B, T, H, dh)
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C)
            s0 = max(0, c0 - W + 1)
            qc = q[:, c0:c1]                      # B,c,H,dh
            ks = k[:, s0:c1]; vs = v[:, s0:c1]    # B,j,H,dh
            logits = torch.einsum('bchd,bjhd->bchj', qc, ks)      # B,c,H,j
            p = torch.arange(c0, c1, device=q.device)[:, None]     # query 绝对位置
            j = torch.arange(s0, c1, device=q.device)[None, :]     # key 绝对位置
            valid = (j <= p) & (j > p - W)
            logits = logits.masked_fill(~valid[None, :, None, :], torch.finfo(q.dtype).min)
            if self.cfg.use_rel_pos:
                dist = (p - j).clamp(0, W - 1)
                logits = logits + self.rel_bias[dist][None, :, None, :].to(logits.dtype)
            att = torch.softmax(logits, dim=-1)
            y[:, c0:c1] = torch.einsum('bchj,bjhd->bchd', att, vs)
        return y

    # ---------- 码本 slots 线性注意力（O(T·S·dh)） ----------
    def _lin_attn(self, q, vst, kidx, kw):
        B, T, H, dh = q.shape
        S = self.cfg.basis_slots
        dev, dt = q.device, q.dtype
        g = torch.arange(H, device=dev) % self.cfg.groups
        psi = F.elu(self.basis[g].float()) + 1.0                     # (H,S,dh)
        phi = F.elu(q.float()) + 1.0                                  # (B,T,H,dh)
        f = torch.einsum('bthd,hsd->bths', phi, psi)                  # (B,T,H,S)
        Wm = torch.zeros(B, T, H, S, device=dev, dtype=torch.float32)
        Wm.scatter_add_(3, kidx.long(), kw.float())                   # (B,T,H,S)  稀疏 K 项
        V = vst.float().permute(0, 2, 1, 3)                           # (B,H,T,dh)
        Wm = Wm.permute(0, 2, 1, 3)                                   # (B,H,T,S)
        f = f.permute(0, 2, 1, 3)                                     # (B,H,T,S)
        C = max(1, self.rd_chunk)
        A = torch.zeros(B, H, S, dh, device=dev, dtype=torch.float32)  # 槽位 value 聚合
        Z = torch.zeros(B, H, S, device=dev, dtype=torch.float32)      # 槽位质量
        out = torch.zeros(B, H, T, dh, device=dev, dtype=torch.float32)
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C)
            fc = f[:, :, c0:c1]                                       # B,H,c,S
            Wc = Wm[:, :, c0:c1]                                      # B,H,c,S
            Vc = V[:, :, c0:c1]                                       # B,H,c,dh
            num = fc @ A                                              # B,H,c,dh  (跨 chunk)
            den = (fc * Z.unsqueeze(2)).sum(-1)                       # B,H,c
            sc = fc @ Wc.transpose(-1, -2)                            # B,H,c,c  (chunk 内)
            cm = torch.arange(c1 - c0, device=dev)
            sc = sc.masked_fill(cm[None, :] > cm[:, None], 0.0)       # 因果
            num = num + sc @ Vc
            den = den + sc.sum(-1)
            out[:, :, c0:c1] = num / den.clamp_min(1e-6).unsqueeze(-1)
            A = A + Wc.transpose(-1, -2) @ Vc                          # B,H,S,dh
            Z = Z + Wc.sum(2)                                          # B,H,S
        return out.permute(0, 2, 1, 3).to(dt)                          # B,T,H,dh

    def forward(self, x, state=None, return_state=False, position_offset=0):
        if return_state:
            raise NotImplementedError("PAA-L 线性读出版本只支持整段 forward（训练/评测），不支持 return_state")
        B, T, d = x.shape
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        y_win = self._win_attn(q, k, v, T)
        y_lin = self._lin_attn(q, vst, kidx, kw)
        y = y_win + self.lin_scale.view(1, 1, H, 1).to(y_win.dtype) * y_lin
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        return out
