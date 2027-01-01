# -*- coding: utf-8 -*-
"""AttnEngram-LUT —— 查表式 AttnEngram：Engram 思想（确定性地址 + O(1) 查表）。

## 为什么

以前 AttnEngram 做的是「**编码 → 存码 → 读出时按码本重建**」：
每个离开窗口的 token 用学到的 basis 码本（或 PQ 码本）做最近邻量化，存下
指针码（每 token·每 head 19–27 B），读时再 `K̂ = 码本[idx]` 还原 —— 本质是
**有损向量量化**：误差来自码本容量，编码要算距离、还要存码字。

DeepSeek Engram（arXiv:2601.07372）的思想不是「把向量压小」，而是
**把记忆放进表里，用确定性地址 O(1) 直接查**：

    · 地址 = token / 后缀 n-gram 的哈希（只依赖 token id，可提前算、可预取）
    · 表   = 可学习参数，容量可线性扩展（参数即记忆）
    · 读出 = 一次表查找，不做编码/重建/最近邻搜索

## 本模块

把窗口外历史 token 的 K/V 从「压缩码 + 码本重建」换成 **哈希地址直接查 KV 表**：

    a_j = hash(x_{j-n+1}, …, x_j) mod M          （每层专属奇数乘子、素数行数）
    K_j = E_K[a_j],   V_j = E_V[a_j]             E_K, E_V ∈ R^{M × H × dh}

注意力读出与 PAA 相同（局部窗口 W 用精确 K/V，窗口外用查表的 K/V，同一次
softmax）：

    j ∈ (t−W, t] : q_t·k_j          (精确)
    j ≤ t−W      : q_t·norm(E_K[a_j])   (查表)
    y_t = Σ_j α_{tj} · (v_j or E_V[a_j])

## 与 PQ / 原版的账

| | 原版 basis top-k | AttnEngram-PQ | **AttnEngram-LUT** |
|---|---|---|---|
| 历史 KV 状态 | 27 B/head/token 码 | 19 B/head/token 码 | **0 B KV 码**；只存地址（4 B/token，可重算→0） |
| 误差来源 | 码本容量（重建误差） | 码本容量 | **无重建误差**（表行直接就是 KV） |
| 地址 | 学出来的槽位 | 学出来的 PQ 索引 | **确定性 n-gram 哈希**（可预取） |
| 记忆容量 | 码本固定 | 码本固定 | **M 行可线性扩展**（表参数） |
| 语义 | in-context 压缩 | in-context 压缩 | **静态 n-gram 长期记忆** + 窗口内 in-context |

定位要诚实：查表 KV 是「n-gram 身份 → 典型 KV」的**静态先验**，不编码当前序列的
具体上下文细节（细节仍由窗口 W 覆盖）；换来的是窗口外 **零 KV 状态**、
O(1) 查找、无 reconstruction error、表容量可扩。多头哈希（`n_hash>1`）按 Engram
做法给每个头一张独立素数表，读出取平均以降低哈希碰撞影响。

用法：
    cfg = PAALUTConfig(d_model=1024, n_heads=8, window=64,
                       ngram=2, table_rows=65536, n_hash=1)
    m = AttnEngramLUT(cfg)
    out = m(x, input_ids)                                 # 整段
    out, st = m(x, input_ids, return_state=True)
    out_t, st = m.step(x[:, t], input_ids[:, t], st, position=t)  # 流式
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .engram import _next_unseen_prime


@dataclass
class PAALUTConfig:
    d_model: int = 128
    n_heads: int = 4
    window: int = 16
    ngram: int = 2                # 地址用的后缀 n-gram 阶数（1=token, 2=bigram, 3=trigram）
    table_rows: int = 4096        # 每张表的基准行数（实际取素数；Engram 式可线性扩容量）
    n_hash: int = 1               # 多头哈希：每头一张独立素数表（读出取平均）
    pad_id: int = 0
    vocab_bound: int = 200000     # token id 上界（用来约束乘子不溢出 int64）
    seed: int = 0
    layer_id: int = 0             # 层专属哈希乘子
    use_rel_pos: bool = True
    internal_norm: bool = True    # 查表读出的 K 做 L2 归一化（与 PAA 重建 K 一致）


def lut_table_sizes(table_rows: int = 4096, n_hash: int = 1) -> list[int]:
    """n_hash 张哈希表的素数行数（互不相同，>= table_rows）。"""
    seen: set = set()
    out = []
    cur = max(2, int(table_rows)) - 1
    for _ in range(int(n_hash)):
        p = _next_unseen_prime(cur, seen)
        seen.add(p)
        out.append(p)
        cur = p
    return out


def lut_table_params(table_rows: int = 4096, n_hash: int = 1,
                     H: int = 8, dh: int = 64, layers: int = 1) -> int:
    """KV 表参数量 = Σ_h M_h × 2(K,V) × H × dh（x layers）。"""
    sizes = lut_table_sizes(table_rows, n_hash)
    return int(layers * sum(sizes) * 2 * int(H) * int(dh))


def lut_table_bytes(table_rows: int = 4096, n_hash: int = 1,
                    H: int = 8, dh: int = 64, layers: int = 1,
                    dtype_bytes: int = 4) -> int:
    return lut_table_params(table_rows, n_hash, H, dh, layers) * int(dtype_bytes)


def lut_state_bytes_total(T: int, H: int = 4, dh: int = 32, W: int = 16,
                          n_hash: int = 1, B: int = 1, addr_bytes: int = 4,
                          n_layers: int = 1) -> dict:
    """运行态字节（B=1）：窗口精确 KV + 地址序列；**没有历史 KV/码字**。

    地址序列也可不存（从 token ids 重算），addr_bytes=0 表示这一极端。
    """
    win = n_layers * (2 * B * H * max(W - 1, 0) * dh * 4 + 2 * B * H * dh * 4)
    addr = n_layers * B * max(T - W, 0) * n_hash * addr_bytes
    return dict(window_bytes=win, addr_bytes=addr, total=win + addr,
                per_token=int(n_hash * addr_bytes), kv_bytes=0)


class AttnEngramLUT(nn.Module):
    """PAA：精确局部窗口 + 哈希地址查 KV 表（AttnEngram-LUT）。"""

    def __init__(self, cfg: PAALUTConfig):
        super().__init__()
        d, H = int(cfg.d_model), int(cfg.n_heads)
        assert d % H == 0, "d_model 必须被 n_heads 整除"
        assert int(cfg.ngram) >= 1 and int(cfg.n_hash) >= 1 and int(cfg.table_rows) >= 2
        self.cfg = cfg
        self.H = H
        self.dh = d // H
        self.ngram = int(cfg.ngram)
        self.n_hash = int(cfg.n_hash)

        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        if cfg.use_rel_pos:
            self.rel_bias = nn.Parameter(torch.zeros(cfg.window))

        # ---- 哈希地址 ----
        self.table_sizes = lut_table_sizes(cfg.table_rows, self.n_hash)
        self.register_buffer("sizes", torch.tensor(self.table_sizes, dtype=torch.long))
        max_long = np.iinfo(np.int64).max
        max_mult = max(1, max_long // max(1, int(cfg.vocab_bound)))
        half = max(1, max_mult // 2)
        rng = np.random.default_rng(int(cfg.seed) + 10007 * int(cfg.layer_id))
        r = rng.integers(0, half, size=(self.ngram,), dtype=np.int64)
        mult = (r * 2 + 1).astype(np.int64)
        self.register_buffer("multipliers", torch.from_numpy(mult))
        self.pad_id = int(cfg.pad_id)

        # ---- KV 表：每哈希头两张（K/V），行数 M_h（素数），每行 H×dh ----
        scale = 1.0 / math.sqrt(self.dh)
        self.tables_k = nn.ParameterList([
            nn.Parameter(torch.randn(M, H, self.dh) * scale) for M in self.table_sizes])
        self.tables_v = nn.ParameterList([
            nn.Parameter(torch.randn(M, H, self.dh) * scale) for M in self.table_sizes])

    # ---------- 地址（确定性、只依赖 token id） ----------
    def address(self, input_ids: torch.Tensor) -> torch.Tensor:
        """ids (B,T) → 地址 (B,T,n_hash)，每个元素 ∈ [0, M_h)。"""
        assert input_ids.dim() == 2
        ids = input_ids.to(torch.long)
        B, T = ids.shape
        dev = ids.device
        shifts = [ids]
        for k in range(1, self.ngram):
            pad = torch.full((B, k), self.pad_id, dtype=torch.long, device=dev)
            shifts.append(torch.cat([pad, ids], dim=1)[:, :T])
        mult = self.multipliers
        mix = shifts[0] * mult[0]
        for k in range(1, self.ngram):
            mix = torch.bitwise_xor(mix, shifts[k] * mult[k])
        addrs = [torch.remainder(mix, self.sizes[h]) for h in range(self.n_hash)]
        return torch.stack(addrs, dim=-1)

    def address_step(self, token_id: torch.Tensor, tail: torch.Tensor):
        """单步地址。token_id (B,)；tail (B,ngram-1) 左 pad 的历史 → (B,n_hash)。"""
        ids_t = token_id.to(torch.long)
        B = ids_t.shape[0]
        dev = ids_t.device
        assert tail.dim() == 2 and tail.shape == (B, self.ngram - 1), tail.shape
        mult = self.multipliers
        mix = ids_t * mult[0]
        for k in range(1, self.ngram):
            mix = torch.bitwise_xor(mix, tail[:, -k].to(torch.long) * mult[k])
        addrs = [torch.remainder(mix, self.sizes[h]) for h in range(self.n_hash)]
        return torch.stack(addrs, dim=-1)                      # (B,n_hash)

    def advance_tail(self, token_id: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        if self.ngram - 1 == 0:
            return tail
        return torch.cat([tail[:, 1:], token_id.to(torch.long).unsqueeze(1)], dim=1)

    @torch.no_grad()
    def prefetch(self, input_ids: torch.Tensor):
        """确定性预取：只用 token id 就能算出全部地址并提前把表行查出来。

        返回 (addr, K_mem, V_mem)，形状 (B,T,n_hash) / (B,T,H,dh) —— 可放到
        训练步/前向之前做（Engram 的 host-memory 预取接口）。
        """
        addr = self.address(input_ids)
        return addr, self.lookup_k(addr), self.lookup_v(addr)

    # ---------- 查表 ----------
    def lookup_k(self, addr: torch.Tensor) -> torch.Tensor:
        """addr (B,T,n_hash) → (B,T,H,dh)：各哈希头查表后取平均。"""
        vals = [self.tables_k[h][addr[..., h].long()] for h in range(self.n_hash)]
        return vals[0] if self.n_hash == 1 else torch.stack(vals, dim=0).mean(dim=0)

    def lookup_v(self, addr: torch.Tensor) -> torch.Tensor:
        vals = [self.tables_v[h][addr[..., h].long()] for h in range(self.n_hash)]
        return vals[0] if self.n_hash == 1 else torch.stack(vals, dim=0).mean(dim=0)

    @staticmethod
    def _norm(x):
        return x / (x.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)

    # ---------- state ----------
    @staticmethod
    def _empty_state(B, H, cap, dh, n_hash, ngram, pad_id, dev, dtype):
        return SimpleNamespace(
            kw=torch.zeros(B, H, cap, dh, device=dev, dtype=dtype),
            vw=torch.zeros(B, H, cap, dh, device=dev, dtype=dtype),
            addr=torch.zeros(B, 0, n_hash, device=dev, dtype=torch.long),
            tail=torch.full((B, ngram - 1), pad_id, device=dev, dtype=torch.long),
            naddr=0,
        )

    # ---------- 整段 forward ----------
    def forward(self, x, input_ids, state=None, return_state=False, position_offset=0):
        """x (B,T,d)；input_ids (B,T)（原始 token id，只用来算地址）。"""
        B, T, d = x.shape
        H, dh, W = self.H, self.dh, int(self.cfg.window)
        dev, dt = x.device, x.dtype

        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        # 窗口外：哈希地址 → 直接查 KV 表（无编码、无重建）
        addr = self.address(input_ids)                          # (B,T,n_hash)
        k_mem = self.lookup_k(addr)                             # (B,T,H,dh)
        v_mem = self.lookup_v(addr)
        k_mem_n = self._norm(k_mem) if self.cfg.internal_norm else k_mem

        jj = torch.arange(T, device=dev).view(1, -1)
        tt = torch.arange(T, device=dev).view(-1, 1)
        mask_c = jj <= tt - W                                   # 窗口外（查表）
        mask_l = (jj > tt - W) & (jj <= tt)                     # 窗口内（精确）
        Lc = torch.einsum('bthd,bjhd->bhtj', q, k_mem_n)
        Ll = torch.einsum('bthd,bjhd->bhtj', q, k)
        neg = -1.0e4
        logits = torch.where(mask_c, Lc, neg)
        logits = torch.where(mask_l, Ll, logits)
        if self.cfg.use_rel_pos:
            dist = (tt - jj).clamp(0, W - 1)
            logits = logits + torch.where(
                mask_l, self.rel_bias[dist][None, None],
                torch.zeros((), device=dev, dtype=dt))
        att = torch.softmax(logits, dim=-1)
        y = (torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_c, 0.0), v_mem)
             + torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_l, 0.0), v))
        out = self.out(y.reshape(B, T, d))

        if not return_state:
            return out

        st = self._empty_state(B, H, max(W - 1, 0), dh, self.n_hash, self.ngram,
                               self.pad_id, dev, dt)
        prev = max(0, min(T, W - 1))
        if prev > 0:
            st.kw[:, :, W - 1 - prev:] = k[:, T - prev:].permute(0, 2, 1, 3)
            st.vw[:, :, W - 1 - prev:] = v[:, T - prev:].permute(0, 2, 1, 3)
        st.addr = addr
        st.naddr = T
        if self.ngram > 1 and T > 0:
            qn = min(T, self.ngram - 1)
            st.tail[:, -qn:] = input_ids[:, T - qn:].to(torch.long)
        return out, st

    # ---------- 流式单 token ----------
    def step(self, x_t, token_id, state=None, position=0):
        """x_t (B,1,d) 或 (B,d)；token_id (B,)；返回 (out (B,1,d), state)。"""
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        B = x_t.shape[0]
        H, dh, W = self.H, self.dh, int(self.cfg.window)
        dev, dt = x_t.device, x_t.dtype
        t = int(position)
        cap = max(W - 1, 0)
        st = state if state is not None else self._empty_state(
            B, H, cap, dh, self.n_hash, self.ngram, self.pad_id, dev, dt)

        qkv = self.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # 1) 当前地址并记入地址序列（历史 KV 状态 = 0，只有地址）
        a_t = self.address_step(token_id, st.tail)               # (B,n_hash)
        st.addr = torch.cat([st.addr, a_t.unsqueeze(1)], dim=1)  # (B,t+1,n_hash)
        st.naddr = st.naddr + 1
        st.tail = self.advance_tail(token_id, st.tail)

        # 2) 读出：窗口外查表 + 窗口内精确 + 当前 token
        mem_n = max(0, t - W + 1)                                # j ≤ t-W 的个数
        if mem_n > 0:
            a_mem = st.addr[:, :mem_n]
            km = self.lookup_k(a_mem)                            # (B,mem_n,H,dh)
            vm = self.lookup_v(a_mem)
            if self.cfg.internal_norm:
                km = self._norm(km)
        else:
            km = st.kw.new_zeros(B, 0, H, dh)
            vm = st.kw.new_zeros(B, 0, H, dh)
        Wn = min(t, cap)
        # 窗口缓存 (B,H,cap,dh) → (B,Wn,H,dh)，与查表段/当前 token 对齐到 dim=1
        kw = st.kw[:, :, cap - Wn:].transpose(1, 2) if Wn > 0 else st.kw.new_zeros(B, 0, H, dh)
        vw = st.vw[:, :, cap - Wn:].transpose(1, 2) if Wn > 0 else st.vw.new_zeros(B, 0, H, dh)

        kall = torch.cat([km, kw, k.unsqueeze(1)], dim=1)        # (B,N,H,dh)
        vall = torch.cat([vm, vw, v.unsqueeze(1)], dim=1)
        logits = torch.einsum('bhd,bnhd->bhn', q, kall)          # (B,H,N)
        if self.cfg.use_rel_pos:
            parts = [torch.zeros(B, H, mem_n, device=dev, dtype=dt)]
            if Wn > 0:
                idx = torch.arange(Wn, 0, -1, device=dev)
                parts.append(self.rel_bias[idx].view(1, 1, -1).expand(B, H, -1))
            parts.append(self.rel_bias[0].view(1, 1, 1).expand(B, H, 1))
            logits = logits + torch.cat(parts, dim=2)
        att = torch.softmax(logits, dim=-1)
        y = torch.einsum('bhn,bnhd->bhd', att, vall).unsqueeze(1)
        out = self.out(y.reshape(B, 1, -1))

        # 3) 窗口滚动（cap=W-1）
        if cap > 0:
            st.kw = torch.cat([st.kw[:, :, 1:], k.unsqueeze(2)], dim=2)
            st.vw = torch.cat([st.vw[:, :, 1:], v.unsqueeze(2)], dim=2)
        return out, st

    # ---------- 参数账 ----------
    def param_count(self) -> dict:
        tables = sum(p.numel() for p in self.tables_k) + sum(p.numel() for p in self.tables_v)
        total = sum(p.numel() for p in self.parameters())
        return dict(table_params=int(tables), total_params=int(total),
                    dense_params=int(total - tables))
