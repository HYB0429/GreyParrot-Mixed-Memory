# -*- coding: utf-8 -*-
"""CSA2-lite：按 DeepSeek-V4.1-Flash 的 Compressed Sparse Attention 2 复现的核心机制（简化版）。

来源（搜索）:
  * arXiv:2609.19969 DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression
    (CSA2 跨层 KV 复用 + FP4 KV → 890 B/token)
  * NVIDIA NeMo AutoModel docs `deepseek_v41.attention`:
      - 局部 sliding-window KV（全精度）
      - 压缩 KV：`_Compressor` = non-overlapping channel-wise softmax pooling（ratio 组）
      - 稀疏选择：`_Indexer`（小 index_dim 的 index keys + 分层 top-k 选块）
      - attention sink（每 head 一个可学 logit）
      - full/reindex/reuse 层之间共享 compressed KV 与 selection（跨层复用）

本实现（单层、无跨层复用 / 无 FP4；bf16 记账）:
  y = Attn( [窗口 W 个精确 KV] ∪ [compressed 组里 indexer 选出的 top-k 组] ∪ [sink] )
  压缩：每 ratio 个 token 一组，逐通道 softmax 池化（learned gate）→ wkv 投影成 group 的 K/V
  稀疏：indexer score(q_idx(x)·k_idx(pooled)) 取 top-k 组（只看窗口外的完整组）
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class CSA2Config:
    d_model: int = 1024
    n_heads: int = 8
    window: int = 64         # 局部 sliding window（与 PAA 的 W=64 对齐）
    ratio: int = 4           # 压缩比（4 个 token → 1 个 compressed 位置）
    topk: int = 16           # 稀疏选组数
    index_dim: int = 32      # indexer 的 key/query 维度


class CSA2Lite(nn.Module):
    def __init__(self, cfg: CSA2Config):
        super().__init__()
        d, H = cfg.d_model, cfg.n_heads
        assert d % H == 0
        self.cfg = cfg
        self.H, self.dh = H, d // H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        # compressor: 逐通道 softmax pooling 的 gate（每组 ratio 个 token 的逐通道 logits）
        self.gate = nn.Linear(d, d, bias=False)
        self.wkv = nn.Linear(d, 2 * d, bias=False)          # pooled → (k_c, v_c)
        # indexer（轻量：共享 key，打分用 index_dim）
        self.q_idx = nn.Linear(d, cfg.index_dim, bias=False)
        self.k_idx = nn.Linear(d, cfg.index_dim, bias=False)
        # attention sink（每 head 一个 logit）
        self.sink = nn.Parameter(torch.zeros(H))
        self.last_aux_loss = None

    def forward(self, x, position_offset=0):
        B, T, D = x.shape
        H, dh = self.H, self.dh
        W, r, K = self.cfg.window, self.cfg.ratio, self.cfg.topk
        dev = x.device
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]          # (B,T,H,dh)
        scale = dh ** -0.5

        idx = torch.arange(T, device=dev)
        # ---- 局部窗口（精确 KV，因果，最近 W 个）
        Lw = torch.einsum('bthd,bshd->bhts', q, k) * scale          # (B,H,T,T)
        jj = idx.view(1, -1)
        tt = idx.view(-1, 1)
        win_mask = (jj <= tt) & (jj > tt - W)                       # (T,T)
        Lw = Lw.masked_fill(~win_mask[None, None], float('-inf'))

        G = T // r
        if G > 0:
            m = G * r
            xg = x[:, :m].reshape(B, G, r, D)
            gl = self.gate(xg)                                      # (B,G,r,D) 逐通道 logits
            w = torch.softmax(gl, dim=2)                            # over ratio 组内 token
            pooled = (w * xg).sum(2)                                # (B,G,D)
            pn = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + 1e-6)
            kvc = self.wkv(pn).view(B, G, 2, H, dh)
            kc, vc = kvc[:, :, 0], kvc[:, :, 1]                     # (B,G,H,dh)
            Lc = torch.einsum('bthd,bghd->bhtg', q, kc) * scale     # (B,H,T,G)
            g_end = (torch.arange(G, device=dev) + 1) * r           # 组结束（exclusive）
            allowed = g_end.view(1, -1) <= (idx.view(-1, 1) - W + 1)  # (T,G)：只允许完全在窗口外的组
            # indexer 打分（所有 head 共享）→ top-k 组
            iq = self.q_idx(x)                                     # (B,T,index_dim)
            ik = self.k_idx(pn)                                    # (B,G,index_dim)
            isc = torch.einsum('btd,bgd->btg', iq, ik)
            isc = isc.masked_fill(~allowed[None], float('-inf'))
            kk = min(K, G)
            topv, topi = torch.topk(isc, kk, dim=-1)               # (B,T,kk)
            sel = torch.zeros(B, T, G, dtype=torch.bool, device=dev)
            sel.scatter_(-1, topi, True)
            sel = sel & allowed[None]
            Lc = Lc.masked_fill(~sel[:, None], float('-inf'))
            # sink logit
            sink = self.sink.view(1, H, 1, 1).expand(B, H, T, 1)
            Lall = torch.cat([Lw, Lc, sink], dim=-1)               # (B,H,T,T+G+1)
            att = torch.softmax(Lall, dim=-1)
            y = (torch.einsum('bhts,bshd->bthd', att[..., :T], v)
                 + torch.einsum('bhtg,bghd->bthd', att[..., T:T + G], vc))
        else:
            sink = self.sink.view(1, H, 1, 1).expand(B, H, T, 1)
            Lall = torch.cat([Lw, sink], dim=-1)
            att = torch.softmax(Lall, dim=-1)
            y = torch.einsum('bhts,bshd->bthd', att[..., :T], v)
        self.last_aux_loss = None
        return self.out(y.reshape(B, T, D))
