# -*- coding: utf-8 -*-
"""AttnEngram-EA —— 「Engram 化」的 AttnEngram：静态 N-gram 记忆 + 动态 KV 码本。

DeepSeek Engram（arXiv:2601.07372）把「静态局部模式」从计算里卸下来，交给
**确定性的 N-gram 哈希查表**（O(1)、可预取、可放到 host 内存的巨大嵌入表），
再用**上下文感知门控**（RMSNorm(h)·RMSNorm(W_K e)/√d → sigmoid）、
**短深度因果卷积** 与 **多分支共享 W_V** 融合进残差流。

本模块把 AttnEngram（PAA 的 KV 压缩码本注意力）和它拼成一个双记忆注意力：

    静态记忆  e_t = EngramNgram(tokens)  ──┐   （DeepSeek Engram，层内/注意力槽）
                                           ├─→ 上下文门控 α_t
    动态记忆  KV 码本（AttnEngram-PQ）  ────┘   （in-context，窗口外压缩码查表）

`static_mode` 两种注入方式（可同时用）：

- ``"residual"``：DeepSeek 原味——Engram 输出走残差流（先加再做注意力）；
- ``"attn"``：把当前 token 的 Engram 记忆向量经 ``mem_k/mem_v`` 投成一条
  **每位置独有的 KV 槽**，与局部窗口、码本 token 一起进同一次 softmax 竞争
  （注意力可以直接读自己的 N-gram 记忆）；
- ``"both"``：两者都开。

配置：
    cfg = PAAEngramConfig(d_model=128, n_heads=4, window=16,
                          static_mode="both", vocab_size=256)
    m = AttnEngramEA(cfg)
    out = m(x, input_ids)                          # 整段
    out, st = m(x, input_ids, return_state=True)
    out_t, st = m.step(x[:, t], input_ids[:, t], st, position=t)   # 流式

流式 forward == step（测试覆盖）；静态表的预取接口见
``EngramBranch.hasher.prefetch(input_ids)``。
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from .engram import CompressedVocab, EngramBranch, EngramConfig
from .paa_pq import AttnEngramPQ, PAAPQConfig


@dataclass
class PAAEngramConfig:
    # —— AttnEngram（动态 KV 码本）——
    d_model: int = 128
    n_heads: int = 4
    window: int = 16
    pq_subspaces: int = 8
    pq_codes: int = 256
    pq_stages: int = 1
    fallback_threshold: float = 0.5
    recon_weight: float = 1.0
    # —— DeepSeek Engram（静态 N-gram 记忆）——
    static_mode: str = "residual"       # residual | attn | both
    residual: bool = True               # 整个注意力块的残差（out + h）
    vocab_size: int = 512
    engram_layer_id: int = 0
    max_ngram_size: int = 3
    n_heads_per_ngram: int = 8
    embed_dim_per_ngram: int = 32
    branches: int = 1
    kernel_size: int = 4
    use_short_conv: bool = True
    gate_norm: str = "signed_sqrt"


class AttnEngramEA(nn.Module):
    """Engram-Augmented AttnEngram（静态 N-gram 查表 + 动态 KV 码本查表）。"""

    def __init__(self, cfg: PAAEngramConfig, vocab: CompressedVocab | None = None):
        super().__init__()
        assert cfg.static_mode in ("residual", "attn", "both"), cfg.static_mode
        self.cfg = cfg
        d, H = cfg.d_model, cfg.n_heads
        assert d % H == 0
        self.H = H
        self.dh = d // H
        self.static_mode = cfg.static_mode

        # 静态记忆：DeepSeek Engram（层内）
        self.engram = EngramBranch(EngramConfig(
            vocab_size=cfg.vocab_size, hidden_size=d, branches=cfg.branches,
            max_ngram_size=cfg.max_ngram_size, n_heads_per_ngram=cfg.n_heads_per_ngram,
            embed_dim_per_ngram=cfg.embed_dim_per_ngram, layer_id=cfg.engram_layer_id,
            kernel_size=cfg.kernel_size, use_short_conv=cfg.use_short_conv,
            gate_norm=cfg.gate_norm), vocab=vocab
        )
        # 动态记忆：AttnEngram-PQ（注意力内窗口 + 码本查表）
        self.attn = AttnEngramPQ(PAAPQConfig(
            d_model=d, n_heads=H, window=cfg.window,
            pq_subspaces=cfg.pq_subspaces, pq_codes=cfg.pq_codes,
            pq_stages=cfg.pq_stages, fallback_threshold=cfg.fallback_threshold,
            recon_weight=cfg.recon_weight))

        # 静态记忆 → 注意力记忆槽 的投影（每头一条）
        if self.static_mode in ("attn", "both"):
            self.mem_k = nn.Linear(d, H * self.dh, bias=False)
            self.mem_v = nn.Linear(d, H * self.dh, bias=False)

    # ---------- 内部：静态记忆 → (h, mem_kv) ----------
    def _static(self, x, input_ids):
        eng_out, mem = self.engram(x, input_ids, return_mem=True)
        # eng_out (B,T,M,D)（branches>1 时取分支均值融入单流残差）
        h = x + eng_out.mean(dim=2) if self.static_mode in ("residual", "both") else x
        mem_kv = None
        if self.static_mode in ("attn", "both"):
            B, T, _ = x.shape
            mk = self.mem_k(mem).view(B, T, self.H, self.dh).transpose(1, 2)
            mv = self.mem_v(mem).view(B, T, self.H, self.dh).transpose(1, 2)
            mem_kv = (mk, mv)
        return h, mem_kv

    # ---------- 整段 ----------
    def forward(self, x, input_ids, state=None, return_state=False):
        """x (B,T,d)；input_ids (B,T) 原始 token id；返回 out (B,T,d)。"""
        h, mem_kv = self._static(x, input_ids)
        if return_state:
            out, st_a = self.attn(h, return_state=True, mem_kv=mem_kv)
            st_e = self.engram.build_state(x, input_ids)
            out = out + h if self.cfg.residual else out
            return out, SimpleNamespace(eng=st_e, attn=st_a)
        out = self.attn(h, mem_kv=mem_kv)
        if self.cfg.residual:
            out = out + h
        return out

    # ---------- 流式单 token ----------
    def step(self, x_t, token_id, state=None, position=0):
        """x_t (B,d) 或 (B,1,d)；token_id (B,)；返回 (out (B,1,d), state)。"""
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        B = x_t.shape[0]
        if state is None:
            state = SimpleNamespace(eng=None, attn=None)
        eng_out, state.eng, mem = self.engram.step(x_t, token_id, state.eng)
        h = x_t + eng_out.mean(dim=2) if self.static_mode in ("residual", "both") else x_t
        mem_kv = None
        if self.static_mode in ("attn", "both"):
            mk = self.mem_k(mem).view(B, self.H, self.dh)
            mv = self.mem_v(mem).view(B, self.H, self.dh)
            mem_kv = (mk, mv)
        out, state.attn = self.attn.step(h, state.attn, position=position, mem_kv=mem_kv)
        if self.cfg.residual:
            out = out + h
        return out, state

    # ---------- 参数量 / 优化器分组 ----------
    def param_count(self) -> dict:
        stat = self.engram.param_count()
        total = sum(p.numel() for p in self.parameters())
        return dict(total_params=int(total),
                    static_table_params=stat["table_params"],
                    static_params=stat["total_params"],
                    dynamic_params=int(total - stat["total_params"]))

    def param_groups(self, lr: float, embedding_lr_mult: float = 5.0):
        """DeepSeek Engram 建议：静态嵌入表 lr×5 且不做 weight decay，其余常规。"""
        emb_ids = {id(p) for p in self.engram.embedding.parameters()}
        emb = [p for p in self.parameters() if id(p) in emb_ids]
        other = [p for p in self.parameters() if id(p) not in emb_ids]
        return [dict(params=emb, lr=lr * embedding_lr_mult, weight_decay=0.0),
                dict(params=other, lr=lr)]
