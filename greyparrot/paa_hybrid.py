# -*- coding: utf-8 -*-
"""AttnEngram-Hybrid —— 把 LUT（Engram 式查表）与 PQ（乘积量化）结合。
===============================================================================

## 为什么要结合

两个已有模块各有一条记忆通道，且互补：

| | AttnEngram-LUT | AttnEngram-PQ |
|---|---|---|
| 历史 KV 从哪来 | 哈希地址查可学习表（静态 n-gram 先验） | 逐 token 乘积量化码 + 码本重建（动态 in-context） |
| 历史 KV 状态 | 0 B 码（只存地址 4 B/token） | 19 B/token/head（G=8） |
| 强项 | 记住「n-gram → 典型 KV」的长期静态知识，任意距离可召回 | 编码当前序列里任意新出现的 token 的精确 KV |
| 弱项 | 表里没有的（序列内新信息）只能靠碰撞/平均，失效 | 码率有限时有重建误差，低码率（G=4）保真度下降 |

**结合 = LUT 当粗码本（免费、可泛化、容量可扩），PQ 只编它补不上的那部分；再用
一个由注意力输出决定的门控决定「静态记忆」与「动态记忆」各占多少。**

## 三种结合方式（`mix_mode`）

1. `residual_add`（码级残差，需 `code_mode="residual"`）：

       历史 token j：  K̂_j = E_K[a_j] + PQ_k(k_j − E_K[a_j])
                       V̂_j = E_V[a_j] + PQ_v(v_j − E_V[a_j])

   查表值作基底，PQ 只编码「相对静态先验的偏差」。表命中时偏差≈0 → 几乎无损；
   表错了（先验不匹配）时偏差大，但 PQ 码本仍可重建，退化为普通 PQ。
   端到端训练时表学成「n-gram 条件均值」，PQ 学残差 → 同码率下误差应低于纯 PQ。

2. `kv_gate`（KV 空间门控插值，需 `code_mode="absolute"`）：

       历史 token j：  K̃_j = K̂_j^PQ + λ_k ⊙ (E_K[a_j] − K̂_j^PQ)
                       Ṽ_j = V̂_j^PQ + λ_v ⊙ (E_V[a_j] − V̂_j^PQ)

   λ = σ(gate_logit) ∈ (0,1)^{H×dh} 是可学习门控（初始化 0.5），逐 head、逐通道
   决定静态表与动态码的插值比例。

3. `attn_resid`（双分支读出 + **注意力残差门控**，`code_mode` 两种都行）：

   动态分支：窗口精确 KV + 动态码历史（若 `code_mode="residual"` 则历史还含查表基底）
   静态分支：窗口精确 KV + 查表历史
   两个分支各做一次 softmax 读出 y_dyn、y_stat，然后以动态分支的输出作为
   「注意力残差」条件，逐 token·逐 head 计算门控：

        g_t = σ( w_q·q̂_t + w_y·ŷ_dyn_t + b_h )        q̂, ŷ 为 RMS 归一化
        y_t = y_dyn + g_t ⊙ (y_stat − y_dyn)

   g=0 退化为纯动态（PQ）分支，g=1 退化为纯静态（LUT）分支；中间值是两者输出的
   残差混合。这是三种里唯一 **逐 token 自适应** 的混合方式，也最贵（两次 softmax）。

## 字节账（每 token，K/V 合算）

    PQ 码  H·(2·stages·G + 3) B   （K、V 各 S 字节索引 + 1 B exact 标志 + 2 B eidx）
    地址   n_hash·4 B             （查表地址，可从 token ids 重算 → 0）
    窗口   固定 2·H·(W−1)·dh·4 B

    G=8, stages=1, H=2：码 38 B + 地址 4 B = 42 B/token（纯 PQ 是 38 B，纯 LUT 是 4 B）。

用法：
    cfg = PAAHybridConfig(d_model=1024, n_heads=8, window=64,
                          ngram=2, table_rows=65536,
                          pq_subspaces=8, pq_codes=256,
                          code_mode="residual", mix_mode="attn_resid")
    m = AttnEngramHybrid(cfg)
    # 可选：用 k-means 拟合 PQ 码本（residual 模式传 lk/lv = 查表值）
    lk = m.lookup_k(m.address(ids)); lv = m.lookup_v(m.address(ids))
    m.fit_codebook(k, v, lk, lv)
    out = m(x, ids)
    out, st = m(x, ids, return_state=True)
    out_t, st = m.step(x[:, t], ids[:, t], st, position=t)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .engram import _next_unseen_prime
from .paa_pq import AttnEngramPQ


@dataclass
class PAAHybridConfig:
    d_model: int = 128
    n_heads: int = 4
    window: int = 16
    # ---- LUT（Engram 式哈希查表）----
    ngram: int = 2
    table_rows: int = 4096
    n_hash: int = 1
    pad_id: int = 0
    vocab_bound: int = 200000
    seed: int = 0
    layer_id: int = 0
    # ---- PQ（乘积量化码本）----
    pq_subspaces: int = 8
    pq_codes: int = 256
    pq_stages: int = 1
    # ---- 结合方式 ----
    code_mode: str = "residual"        # "absolute" | "residual"（相对查表值的残差）
    mix_mode: str = "residual_add"     # "residual_add" | "kv_gate" | "attn_resid"
    gate_bias: float = 0.0             # attn_resid 门控 bias 初值（0 → g=0.5）
    fallback_threshold: float = 0.5    # err_K + err_V > τ 时回退精确 KV
    recon_weight: float = 1.0          # 重建辅助损失系数
    internal_norm: bool = True         # 历史 K 做 L2 归一化后再算 logits
    use_rel_pos: bool = True


def hybrid_bytes_per_token_head(stages: int = 1, subspaces: int = 8) -> int:
    """每 token·每 head 的 PQ 码字节（K/V 合算），与 PQ 模块一致：2·S + 3。"""
    return 2 * int(stages) * int(subspaces) + 3


def hybrid_state_bytes_total(T: int, H: int = 4, dh: int = 32, W: int = 16,
                             subspaces: int = 8, stages: int = 1,
                             n_hash: int = 1, B: int = 1, addr_bytes: int = 4,
                             n_layers: int = 1) -> dict:
    """B=1 运行态字节（忽略 exact 回退池）：PQ 码 + LUT 地址 + 窗口。"""
    cap = W - 1
    C = max(0, T - W)
    per_head = hybrid_bytes_per_token_head(stages, subspaces)
    codes = n_layers * C * H * per_head
    addr = n_layers * C * B * n_hash * addr_bytes
    win = n_layers * (2 * B * H * cap * dh * 4 + 2 * B * H * dh * 4 + B)
    return dict(code_bytes=codes, addr_bytes=addr, window_bytes=win,
                total=codes + addr + win, per_head=per_head,
                per_token=H * per_head + n_hash * addr_bytes)


class AttnEngramHybrid(nn.Module):
    """PAA：窗口精确 KV + LUT 静态查表 + PQ 动态码 + 门控混合（AttnEngram-Hybrid）。"""

    def __init__(self, cfg: PAAHybridConfig):
        super().__init__()
        d, H = int(cfg.d_model), int(cfg.n_heads)
        assert d % H == 0, "d_model 必须被 n_heads 整除"
        assert int(cfg.ngram) >= 1 and int(cfg.n_hash) >= 1 and int(cfg.table_rows) >= 2
        assert cfg.code_mode in ("absolute", "residual"), cfg.code_mode
        assert cfg.mix_mode in ("residual_add", "kv_gate", "attn_resid"), cfg.mix_mode
        if cfg.mix_mode == "residual_add":
            assert cfg.code_mode == "residual", "residual_add 需要 code_mode='residual'"
        if cfg.mix_mode == "kv_gate":
            assert cfg.code_mode == "absolute", "kv_gate 需要 code_mode='absolute'"

        self.cfg = cfg
        self.H = H
        self.dh = d // H
        self.ngram = int(cfg.ngram)
        self.n_hash = int(cfg.n_hash)
        self.code_mode = cfg.code_mode
        self.mix_mode = cfg.mix_mode

        G, C, S = int(cfg.pq_subspaces), int(cfg.pq_codes), int(cfg.pq_stages)
        assert G >= 1 and S >= 1 and C >= 1
        assert self.dh % G == 0, f"head_dim={self.dh} 必须被 pq_subspaces={G} 整除"
        self.G, self.C, self.stages = G, C, S
        self.subd = self.dh // G
        self.S = G * S
        self.idx_dtype = torch.uint8 if C <= 256 else torch.int16

        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        if cfg.use_rel_pos:
            self.rel_bias = nn.Parameter(torch.zeros(cfg.window))

        # ---- LUT 表（与 AttnEngramLUT 同构）----
        self.table_sizes = self._table_sizes(cfg.table_rows, self.n_hash)
        self.register_buffer("sizes", torch.tensor(self.table_sizes, dtype=torch.long))
        max_long = np.iinfo(np.int64).max
        max_mult = max(1, max_long // max(1, int(cfg.vocab_bound)))
        half = max(1, max_mult // 2)
        rng = np.random.default_rng(int(cfg.seed) + 10007 * int(cfg.layer_id))
        r = rng.integers(0, half, size=(self.ngram,), dtype=np.int64)
        mult = (r * 2 + 1).astype(np.int64)
        self.register_buffer("multipliers", torch.from_numpy(mult))
        self.pad_id = int(cfg.pad_id)
        scale = 1.0 / math.sqrt(self.dh)
        self.tables_k = nn.ParameterList([
            nn.Parameter(torch.randn(M, H, self.dh) * scale) for M in self.table_sizes])
        self.tables_v = nn.ParameterList([
            nn.Parameter(torch.randn(M, H, self.dh) * scale) for M in self.table_sizes])

        # ---- PQ 码本 ----
        self.k_codebook = nn.Parameter(torch.randn(S, G, C, self.subd) / math.sqrt(self.subd))
        self.v_codebook = nn.Parameter(torch.randn(S, G, C, self.subd) / math.sqrt(self.subd))

        # ---- 混合门控 ----
        if self.mix_mode == "kv_gate":
            self.kv_gate_logit = nn.Parameter(torch.zeros(H, 2, self.dh))
        if self.mix_mode == "attn_resid":
            self.gate_w_q = nn.Parameter(torch.zeros(H, self.dh))
            self.gate_w_y = nn.Parameter(torch.zeros(H, self.dh))
            self.gate_b = nn.Parameter(torch.full((H,), float(cfg.gate_bias)))
        self.last_aux_loss = None

    # ================= 地址（确定性、只依赖 token id）=================
    @staticmethod
    def _table_sizes(table_rows: int, n_hash: int) -> list[int]:
        seen: set = set()
        out = []
        cur = max(2, int(table_rows)) - 1
        for _ in range(int(n_hash)):
            p = _next_unseen_prime(cur, seen)
            seen.add(p)
            out.append(p)
            cur = p
        return out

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
        ids_t = token_id.to(torch.long)
        B = ids_t.shape[0]
        assert tail.dim() == 2 and tail.shape == (B, self.ngram - 1), tail.shape
        mult = self.multipliers
        mix = ids_t * mult[0]
        for k in range(1, self.ngram):
            mix = torch.bitwise_xor(mix, tail[:, -k].to(torch.long) * mult[k])
        addrs = [torch.remainder(mix, self.sizes[h]) for h in range(self.n_hash)]
        return torch.stack(addrs, dim=-1)

    def advance_tail(self, token_id: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        if self.ngram - 1 == 0:
            return tail
        return torch.cat([tail[:, 1:], token_id.to(torch.long).unsqueeze(1)], dim=1)

    def lookup_k(self, addr: torch.Tensor) -> torch.Tensor:
        """addr (..., n_hash) → (..., H, dh)：各哈希头查表后取平均。"""
        vals = [self.tables_k[h][addr[..., h].long()] for h in range(self.n_hash)]
        return vals[0] if self.n_hash == 1 else torch.stack(vals, dim=0).mean(dim=0)

    def lookup_v(self, addr: torch.Tensor) -> torch.Tensor:
        vals = [self.tables_v[h][addr[..., h].long()] for h in range(self.n_hash)]
        return vals[0] if self.n_hash == 1 else torch.stack(vals, dim=0).mean(dim=0)

    @staticmethod
    def _norm(x):
        return x / (x.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)

    # ================= 量化 / 反量化（与 AttnEngramPQ 同）=================
    def _quantize(self, x, codebook):
        """x (..., H, dh) → (idx (..., H, S), rec (..., H, dh), err (..., H))。"""
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.H, self.G, self.subd).float()
        cb = codebook.float()
        resid = xf
        rec = torch.zeros_like(xf)
        idxs = []
        G, C = self.G, self.C
        for s in range(self.stages):
            cbs = cb[s]
            x2 = (resid * resid).sum(-1, keepdim=True)
            c2 = (cbs * cbs).sum(-1)
            cross = torch.einsum('nhgd,gcd->nhgc', resid, cbs)
            d = x2 + c2.view(1, 1, G, C) - 2.0 * cross
            ii = d.argmin(-1)
            cb_exp = cbs.unsqueeze(0).unsqueeze(0).expand(xf.shape[0], self.H, -1, -1, -1)
            gathered = torch.gather(
                cb_exp, 3, ii[..., None, None].expand(-1, -1, -1, 1, self.subd)).squeeze(3)
            rec = rec + gathered
            resid = xf - rec
            idxs.append(ii)
        idx = torch.stack(idxs, dim=2).reshape(*lead, self.S)
        rec = rec.reshape(*lead, self.dh).to(x.dtype)
        err = (x.float() - rec.float()).pow(2).mean(-1)
        return idx.to(self.idx_dtype), rec, err

    def _dequantize(self, idx, codebook):
        """idx (..., S) → (..., dh) 由码本重建（可导）。"""
        lead = idx.shape[:-1]
        idx_v = idx.long().reshape(*lead, self.stages, self.G)
        cb = codebook.float()
        gi = torch.arange(self.G, device=idx.device)
        out = None
        for s in range(self.stages):
            ii = idx_v[..., s, :]
            cbs = cb[s]
            gshape = gi.view(*([1] * (ii.dim() - 1)), self.G)
            gathered = cbs[gshape, ii]
            out = gathered if out is None else out + gathered
        return out.reshape(*lead, self.dh).to(codebook.dtype)

    @torch.no_grad()
    def fit_codebook(self, k, v, lk=None, lv=None, iters: int = 20,
                     max_samples: int = 4096, seed: int = 0):
        """k-means 初始化/重拟合 PQ 码本。

        code_mode='residual' 时必须传 lk/lv（与 k/v 同形状的查表 K/V），
        码本拟合的是残差 k−lk、v−lv；'absolute' 直接拟合 k/v。
        """
        if self.code_mode == "residual":
            assert lk is not None and lv is not None, "residual 模式需传 lk/lv"
            k = k - lk.to(k.dtype)
            v = v - lv.to(v.dtype)
        for x, cb in ((k, self.k_codebook), (v, self.v_codebook)):
            xf = x.detach().reshape(-1, self.H, self.dh).float().reshape(-1, self.dh)
            if xf.shape[0] > max_samples:
                g = torch.Generator(device=xf.device).manual_seed(seed)
                sel = torch.randperm(xf.shape[0], generator=g, device=xf.device)[:max_samples]
                xf = xf[sel]
            xf = xf.reshape(-1, self.G, self.subd)
            resid = xf.clone()
            newcb = torch.empty(self.stages, self.G, self.C, self.subd,
                                device=xf.device, dtype=torch.float32)
            for s in range(self.stages):
                for gi in range(self.G):
                    xs = resid[:, gi, :]
                    cents = AttnEngramPQ._kmeans(xs, self.C, iters=iters, seed=seed + 37 * s + gi)
                    newcb[s, gi] = cents
                    d = (xs * xs).sum(-1, keepdim=True) - 2.0 * (xs @ cents.T) + (cents * cents).sum(-1)
                    resid[:, gi, :] = xs - cents[d.argmin(-1)]
            cb.copy_(newcb.to(cb.dtype))
        return self

    # ================= 状态管理（step 流式）=================
    def _empty_state(self, B, dev, dt):
        W = int(self.cfg.window)
        cap = 64
        return SimpleNamespace(
            kw=torch.zeros(B, self.H, W, self.dh, device=dev, dtype=dt),
            vw=torch.zeros(B, self.H, W, self.dh, device=dev, dtype=dt),
            wlen=0,
            addr=torch.zeros(B, 0, self.n_hash, device=dev, dtype=torch.long),
            tail=torch.full((B, self.ngram - 1), self.pad_id, device=dev, dtype=torch.long),
            naddr=0,
            kidx=torch.zeros(B, self.H, cap, self.S, device=dev, dtype=self.idx_dtype),
            vidx=torch.zeros(B, self.H, cap, self.S, device=dev, dtype=self.idx_dtype),
            exact=torch.zeros(B, self.H, cap, device=dev, dtype=torch.uint8),
            eidx=torch.full((B, self.H, cap), -1, device=dev, dtype=torch.int16),
            ek=torch.zeros(B, self.H, 1, self.dh, device=dev, dtype=dt),
            ev=torch.zeros(B, self.H, 1, self.dh, device=dev, dtype=dt),
            eused=0, n=0)

    def _ensure_code_cap(self, st, need):
        C = st.kidx.shape[2]
        if need <= C:
            return st
        newC = max(need, C * 2)
        dev = st.kidx.device
        def grow(t, fill):
            new = torch.full((t.shape[0], t.shape[1], newC - C, *t.shape[3:]),
                             fill, device=dev, dtype=t.dtype)
            return torch.cat([t, new], dim=2)
        st.kidx = grow(st.kidx, 0)
        st.vidx = grow(st.vidx, 0)
        st.exact = grow(st.exact, 0)
        st.eidx = grow(st.eidx, -1)
        return st

    def _ensure_pool(self, st, need):
        have = st.ek.shape[2] - 1
        if need <= have:
            return st
        newE = max(need, have + max(8, have // 2))
        pad = newE - have
        z = torch.zeros(st.ek.shape[0], st.ek.shape[1], pad, st.ek.shape[3],
                        device=st.ek.device, dtype=st.ek.dtype)
        st.ek = torch.cat([st.ek, z], dim=2)
        st.ev = torch.cat([st.ev, z.clone()], dim=2)
        return st

    # ================= 整段 forward =================
    def forward(self, x, input_ids, state=None, return_state=False, position_offset=0):
        """x (B,T,d)；input_ids (B,T)（只用来算 LUT 地址）。"""
        B, T, d = x.shape
        H, dh, W = self.H, self.dh, int(self.cfg.window)
        dev, dt = x.device, x.dtype

        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        # ---- 两条记忆通道：LUT 查表 & PQ 码 ----
        addr = self.address(input_ids)                          # (B,T,n_hash)
        lk = self.lookup_k(addr).to(dt)                         # (B,T,H,dh)
        lv = self.lookup_v(addr).to(dt)
        if self.code_mode == "residual":
            tk, tv = k - lk, v - lv
        else:
            tk, tv = k, v
        kidx, krec, kerr = self._quantize(tk, self.k_codebook)
        vidx, vrec, verr = self._quantize(tv, self.v_codebook)
        err = kerr + verr
        exact = err > self.cfg.fallback_threshold
        exb = exact.unsqueeze(-1)

        if self.code_mode == "residual":
            k_dyn, v_dyn = lk + krec, lv + vrec                 # LUT 基底 + PQ 残差
        else:
            k_dyn, v_dyn = krec, vrec
        k_dyn = torch.where(exb, k, k_dyn)                      # exact 回退：原始 KV
        v_dyn = torch.where(exb, v, v_dyn)
        k_stat = torch.where(exb, k, lk)                       # 静态分支：查表 KV
        v_stat = torch.where(exb, v, lv)

        # ---- 掩码与读出 ----
        jj = torch.arange(T, device=dev).view(1, -1)
        tt = torch.arange(T, device=dev).view(-1, 1)
        mask_c = jj <= tt - W                                   # 窗口外（两条记忆）
        mask_l = (jj > tt - W) & (jj <= tt)                     # 窗口内（精确）
        neg = -1.0e4
        Ll = torch.einsum('bthd,bjhd->bhtj', q, k)
        rel = torch.zeros((), device=dev, dtype=dt)
        if self.cfg.use_rel_pos:
            dist = (tt - jj).clamp(0, W - 1)
            rel = torch.where(mask_l, self.rel_bias[dist][None, None],
                              torch.zeros((), device=dev, dtype=dt))

        def attend(hist_k, hist_v):
            hk = self._norm(hist_k) if self.cfg.internal_norm else hist_k
            Lc = torch.einsum('bthd,bjhd->bhtj', q, hk)
            logits = torch.where(mask_c, Lc, neg)
            logits = torch.where(mask_l, Ll, logits) + rel
            att = torch.softmax(logits, -1)
            return (torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_c, 0.0), hist_v)
                    + torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_l, 0.0), v))

        if self.mix_mode == "attn_resid":
            # 双分支读出 + 以动态分支输出为条件的残差门控
            y_dyn = attend(k_dyn, v_dyn)
            y_stat = attend(k_stat, v_stat)
            g = torch.sigmoid(
                torch.einsum('bthd,hd->bth', self._norm(q), self.gate_w_q)
                + torch.einsum('bthd,hd->bth', self._norm(y_dyn), self.gate_w_y)
                + self.gate_b[None, None, :])                   # (B,T,H)
            y = y_dyn + g.unsqueeze(-1) * (y_stat - y_dyn)
        elif self.mix_mode == "kv_gate":
            lam = torch.sigmoid(self.kv_gate_logit)             # (H,2,dh)，k/v 两套
            k_hist = k_dyn + lam[:, 0][None, None] * (k_stat - k_dyn)
            v_hist = v_dyn + lam[:, 1][None, None] * (v_stat - v_dyn)
            y = attend(k_hist, v_hist)
        else:  # residual_add：k_dyn/v_dyn 已经 = LUT 基底 + PQ 残差
            y = attend(k_dyn, v_dyn)

        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()

        if not return_state:
            return out

        st = self._empty_state(B, dev, dt)
        wlen = min(T, W)
        st.wlen = wlen
        if wlen > 0:
            st.kw[:, :, :wlen] = k[:, T - wlen:].permute(0, 2, 1, 3)
            st.vw[:, :, :wlen] = v[:, T - wlen:].permute(0, 2, 1, 3)
        st.addr = addr
        st.naddr = T
        if self.ngram > 1 and T > 0:
            qn = min(T, self.ngram - 1)
            st.tail[:, -qn:] = input_ids[:, T - qn:].to(torch.long)
        n = max(0, T - W)
        if n > 0:
            st = self._ensure_code_cap(st, n)
            st.kidx[:, :, :n] = kidx[:, :n].permute(0, 2, 1, 3).to(self.idx_dtype)
            st.vidx[:, :, :n] = vidx[:, :n].permute(0, 2, 1, 3).to(self.idx_dtype)
            ex = exact[:, :n].permute(0, 2, 1)                  # (B,H,n)
            st.exact[:, :, :n] = ex.to(torch.uint8)
            if bool(ex.any()):
                cnt = ex.sum(-1)
                Emax = int(cnt.max())
                cs = ex.long().cumsum(-1) - 1
                eidx = torch.where(ex, cs, torch.full_like(cs, -1))
                st.eidx[:, :, :n] = eidx.to(torch.int16)
                st.ek = torch.zeros(B, H, Emax + 1, dh, device=dev, dtype=dt)
                st.ev = torch.zeros(B, H, Emax + 1, dh, device=dev, dtype=dt)
                slot = torch.where(ex, cs, torch.full_like(cs, Emax)).long()
                z = torch.zeros((), device=dev, dtype=dt)
                ksrc = torch.where(ex.unsqueeze(-1), k[:, :n].permute(0, 2, 1, 3), z)
                vsrc = torch.where(ex.unsqueeze(-1), v[:, :n].permute(0, 2, 1, 3), z)
                st.ek.scatter_(2, slot.unsqueeze(-1).expand(-1, -1, -1, dh), ksrc)
                st.ev.scatter_(2, slot.unsqueeze(-1).expand(-1, -1, -1, dh), vsrc)
                st.eused = Emax
            st.n = n
        return out, st

    # ================= 流式单 token step =================
    def step(self, x_t, token_id, state=None, position=0):
        """x_t (B,1,d) 或 (B,d)；token_id (B,)；返回 (out (B,1,d), state)。"""
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        B = x_t.shape[0]
        H, dh, W = self.H, self.dh, int(self.cfg.window)
        dev, dt = x_t.device, x_t.dtype
        t = int(position)
        st = state if state is not None else self._empty_state(B, dev, dt)

        qkv = self.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]               # (B,H,dh)

        # 1) 当前 token 的查表地址 → 记入地址序列
        a_t = self.address_step(token_id, st.tail)
        st.addr = torch.cat([st.addr, a_t.unsqueeze(1)], dim=1)
        st.naddr = st.naddr + 1
        st.tail = self.advance_tail(token_id, st.tail)

        # 2) 窗口满：最旧 token 离开窗口 → 编码进动态码缓存（索引 = 位置 = st.n）
        if st.wlen >= W:
            ko = st.kw[:, :, 0].clone()
            vo = st.vw[:, :, 0].clone()
            a_o = st.addr[:, st.n]
            lk_o = self.lookup_k(a_o).to(dt)
            lv_o = self.lookup_v(a_o).to(dt)
            if self.code_mode == "residual":
                tk, tv = ko - lk_o, vo - lv_o
            else:
                tk, tv = ko, vo
            kidx_o, krec_o, kerr_o = self._quantize(tk, self.k_codebook)
            vidx_o, vrec_o, verr_o = self._quantize(tv, self.v_codebook)
            e_o = (kerr_o + verr_o) > self.cfg.fallback_threshold
            st = self._ensure_code_cap(st, st.n + 1)
            i = st.n
            st.kidx[:, :, i] = kidx_o
            st.vidx[:, :, i] = vidx_o
            st.exact[:, :, i] = e_o.to(torch.uint8)
            if bool(e_o.any()):
                ncol = int(st.eused)
                st = self._ensure_pool(st, ncol + 1)
                z = torch.zeros((), device=dev, dtype=dt)
                st.ek[:, :, ncol] = torch.where(e_o.unsqueeze(-1), ko, z)
                st.ev[:, :, ncol] = torch.where(e_o.unsqueeze(-1), vo, z)
                st.eidx[:, :, i] = torch.where(
                    e_o,
                    torch.tensor(ncol, dtype=torch.int16, device=dev),
                    torch.tensor(-1, dtype=torch.int16, device=dev))
                st.eused = ncol + 1
            else:
                st.eidx[:, :, i] = -1
            st.n = i + 1
            # 窗口左移一格（wlen 变 W-1，随后读入当前 token 再补回 W）
            st.kw = torch.cat([st.kw[:, :, 1:],
                               st.kw.new_zeros(B, H, 1, dh)], dim=2)
            st.vw = torch.cat([st.vw[:, :, 1:],
                               st.vw.new_zeros(B, H, 1, dh)], dim=2)
            st.wlen = W - 1

        # 3) 重建历史（动态码 / 静态查表 / exact 池）
        n = st.n
        if n > 0:
            krec = self._dequantize(st.kidx[:, :, :n], self.k_codebook).to(dt)
            vrec = self._dequantize(st.vidx[:, :, :n], self.v_codebook).to(dt)
            lk_h = self.lookup_k(st.addr[:, :n]).permute(0, 2, 1, 3).to(dt)
            lv_h = self.lookup_v(st.addr[:, :n]).permute(0, 2, 1, 3).to(dt)
            if self.code_mode == "residual":
                kdyn = lk_h + krec
                vdyn = lv_h + vrec
            else:
                kdyn, vdyn = krec, vrec
            kstat, vstat = lk_h, lv_h
            exm = st.exact[:, :, :n].bool()
            if bool(exm.any()):
                slot = st.eidx[:, :, :n].clamp_min(0).long()
                gk = torch.gather(st.ek, 2, slot.unsqueeze(-1).expand(-1, -1, -1, dh)).to(dt)
                gv = torch.gather(st.ev, 2, slot.unsqueeze(-1).expand(-1, -1, -1, dh)).to(dt)
                kdyn = torch.where(exm.unsqueeze(-1), gk, kdyn)
                vdyn = torch.where(exm.unsqueeze(-1), gv, vdyn)
                kstat = torch.where(exm.unsqueeze(-1), gk, kstat)
                vstat = torch.where(exm.unsqueeze(-1), gv, vstat)
        else:
            kdyn = vdyn = kstat = vstat = st.kw.new_zeros(B, H, 0, dh)

        # 4) 读出：历史 + 窗口缓存 + 当前 token
        wlen = st.wlen
        kw_all = torch.cat([st.kw[:, :, :wlen], k.unsqueeze(2)], dim=2)   # (B,H,N,dh)
        vw_all = torch.cat([st.vw[:, :, :wlen], v.unsqueeze(2)], dim=2)
        rel = None
        if self.cfg.use_rel_pos:
            parts = [torch.zeros(B, H, n, device=dev, dtype=dt)]
            if wlen > 0:
                idx = torch.arange(wlen, 0, -1, device=dev)
                parts.append(self.rel_bias[idx].view(1, 1, -1).expand(B, H, -1))
            parts.append(self.rel_bias[0].view(1, 1, 1).expand(B, H, 1))
            rel = torch.cat(parts, dim=2)                     # (B,H,n+wlen+1)

        def attend(hist_k, hist_v):
            hk = self._norm(hist_k) if self.cfg.internal_norm else hist_k
            kn = torch.cat([hk, kw_all], dim=2)
            vall = torch.cat([hist_v, vw_all], dim=2)
            logits = torch.einsum('bhd,bhnd->bhn', q, kn)
            if rel is not None:
                logits = logits + rel
            att = torch.softmax(logits, dim=-1)
            return torch.einsum('bhn,bhnd->bhd', att, vall)   # (B,H,dh)

        if self.mix_mode == "attn_resid":
            y_dyn = attend(kdyn, vdyn)
            y_stat = attend(kstat, vstat)
            g = torch.sigmoid(
                torch.einsum('bhd,hd->bh', self._norm(q), self.gate_w_q)
                + torch.einsum('bhd,hd->bh', self._norm(y_dyn), self.gate_w_y)
                + self.gate_b[None, :])                       # (B,H)
            y = y_dyn + g.unsqueeze(-1) * (y_stat - y_dyn)
        elif self.mix_mode == "kv_gate":
            lam = torch.sigmoid(self.kv_gate_logit)           # (H,2,dh)
            k_hist = kdyn + lam[:, 0][None, :, None, :] * (kstat - kdyn)
            v_hist = vdyn + lam[:, 1][None, :, None, :] * (vstat - vdyn)
            y = attend(k_hist, v_hist)
        else:
            y = attend(kdyn, vdyn)

        out = self.out(y.reshape(B, 1, -1))

        # 5) 当前 token 进入窗口
        if st.wlen < W:
            st.kw[:, :, st.wlen] = k
            st.vw[:, :, st.wlen] = v
            st.wlen = st.wlen + 1
        self.last_aux_loss = None
        return out, st

    # ================= 参数账 =================
    def param_count(self) -> dict:
        tables = sum(p.numel() for p in self.tables_k) + sum(p.numel() for p in self.tables_v)
        total = sum(p.numel() for p in self.parameters())
        return dict(table_params=int(tables), total_params=int(total),
                    dense_params=int(total - tables))
