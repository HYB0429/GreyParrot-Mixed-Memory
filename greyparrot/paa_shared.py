# -*- coding: utf-8 -*-
"""多层共享 KV 表的 PAA：一个 producer 层算 K/V + 查表码，多个 reader 层共享同一份 KV 表。

- SharedPAAProducer = PAALookupFusion + 在 forward 里把本次序列的 (k, v, kst_n, vst) 存到 self._ctx，
  并提供 attend(q) 供读者用不同的 q 做同一套 PAA 注意力（窗口 + 查表缓存）。
- SharedPAAReader   = 只有 q_proj + out（不存自己的 KV）；forward 时用自己 q_proj(x) 得到 q，
  调用 producer.attend(q) 读共享 KV，再 out 投影。等价于「多层共享同一份 KV cache/表」。
"""
from __future__ import annotations

import torch
from torch import nn

from .paa import PAALookupFusion, PAATableConfig


class SharedPAAProducer(PAALookupFusion):
    def __init__(self, cfg: PAATableConfig):
        super().__init__(cfg)
        self._ctx = None

    def attend(self, q):
        """用 q (B,T,H,dh) 对共享 KV 上下文做 PAA 注意力；返回 y (B,T,H,dh)。"""
        c = self._ctx
        B, T = q.shape[0], q.shape[1]
        H, dh, W = self.H, self.dh, self.cfg.window
        dev, dt = q.device, q.dtype
        jj = torch.arange(T, device=dev).view(1, -1)
        tt = torch.arange(T, device=dev).view(-1, 1)
        mask_c = (jj <= tt - W)
        mask_l = (jj > tt - W) & (jj <= tt)
        Lc = torch.einsum('bthd,bjhd->bhtj', q, c['kst_n'])
        Ll = torch.einsum('bthd,bjhd->bhtj', q, c['k'])
        neg = torch.finfo(dt).min
        logits = torch.where(mask_c, Lc, neg)
        logits = torch.where(mask_l, Ll, logits)
        if self.cfg.use_rel_pos:
            dist = (tt - jj).clamp(0, W - 1)
            logits = logits + torch.where(
                mask_l, self.rel_bias[dist][None, None],
                torch.zeros((), device=dev, dtype=dt))
        att = torch.softmax(logits, dim=-1)
        y = (torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_c, 0.0), c['vst'])
             + torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_l, 0.0), c['v']))
        return y

    def forward(self, x, state=None, return_state=False, position_offset=0):
        B, T, d = x.shape
        H, dh, W = self.H, self.dh, self.cfg.window
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst
        self._ctx = dict(k=k, v=v, kst_n=kst_n, vst=vst,
                         kidx=kidx, kw=kw, vidx=vidx, vw=vw, exact=exact, T=T)
        y = self.attend(q)
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        return out


class SharedPAAReader(nn.Module):
    """共享读取层：只有 q_proj + out；K/V 来自 producer 的共享 KV 表。"""

    def __init__(self, cfg: PAATableConfig):
        super().__init__()
        d, H = cfg.d_model, cfg.n_heads
        assert d % H == 0
        self.cfg = cfg
        self.H = H
        self.dh = d // H
        self.q_proj = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.producers = []          # 普通 list（不注册为 submodule，避免参数重复）
        self.last_aux_loss = None

    def forward(self, x, state=None, return_state=False, position_offset=0):
        B, T, d = x.shape
        p = self.producers[0]
        q = self.q_proj(x).view(B, T, self.H, self.dh)
        y = p.attend(q)
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = None
        return out
