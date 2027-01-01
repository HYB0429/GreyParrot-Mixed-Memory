# -*- coding: utf-8 -*-
"""AttnEngram-PQ — 乘积量化（Product Quantisation）码本的 AttnEngram。

AttnEngram 是 PAA 的核心组件：把「离开局部窗口的 token 的 K/V」压成查表码，
读出时再通过码本重建。原版 ``paa.PAALookupFusion`` 用一块共享 basis 做 top-k
软量化（每 token·每 head 存 K 个 int16 槽位 + K 个 fp32 权重，K=2 时 27 B）。

本模块把编码器换成 **乘积量化（PQ）**（可选多阶段残差）：

    x ∈ R^dh 切成 G 个子空间 x = [x_0 | … | x_{G-1}],  x_g ∈ R^(dh/G)
    每个子空间一张独立码本 C_g ∈ R^(codes × dh/G)：
        idx_g = argmin_c ‖x_g − C_g[c]‖²,      rec_g = C_g[idx_g]
    残差阶段（stages > 1）对 R = x − Σ_{s'<s} rec 继续量化，重建相加。

码字只存索引（每个子空间 1 B，``codes ≤ 256`` 时 uint8），没有浮点权重。

字节账（每 token·每 head，K/V 合算，无 exact 回退，S = stages·G）：
    K 码 S×1 B + V 码 S×1 B + exact 标志 1 B + eidx 2 B = 2S + 3 B
    vs 原版 K*(2+4)*2 + 1 + 2 = 27 B（K=2，也是 K/V 合算）
    G=8, stages=1 → 19 B（−30%）；G=4, stages=1 → 11 B；G=8, stages=2 → 35 B。

在 Qwen3.5-0.8B 上做的编码诊断（research/qwen35_paa_0_8b/paa_diag3.py）显示
PQ 8×256 的重建相对误差比 64 槽 top-4 softmax 更低（K/V 相对误差再降约 0.05–0.10），
即「更省且更准」；本模块把它做成可端到端训练、可流式推理的正式实现。

用法：
    cfg = PAAPQConfig(d_model=1024, n_heads=8, window=64,
                      pq_subspaces=8, pq_codes=256, pq_stages=1)
    m = AttnEngramPQ(cfg)
    m.fit_codebook(k, v)          # 可选：用 k-means 初始化 K/V 码本（强烈建议）
    out = m(x)                    # 全序列训练 / prefill
    out, st = m(x, return_state=True)
    out_t, st = m.step(x[:, t], st, position=t)   # 单 token 流式解码
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn


@dataclass
class PAAPQConfig:
    d_model: int = 128
    n_heads: int = 4
    window: int = 16
    pq_subspaces: int = 8        # G：子空间个数（须整除 head_dim）
    pq_codes: int = 256          # 每个子空间码本条目数
    pq_stages: int = 1           # 残差量化阶段数（1 = 普通 PQ，>1 = 残差 PQ）
    fallback_threshold: float = 0.5   # err_K + err_V > τ 时回退精确 KV
    recon_weight: float = 1.0    # 重建辅助损失系数
    internal_norm: bool = True
    use_rel_pos: bool = True


def pq_bytes_per_token_head(stages: int = 1, subspaces: int = 8,
                            exact: bool = False, dh: int = 32) -> int:
    """每 token·每 head 的逻辑字节数（K/V 合算）。

    压缩码：K、V 各 stages*G 字节索引 + 1 B exact 标志 + 2 B eidx = 2*stages*G + 3。
    exact 回退：原始 k/v 2*dh*4 B + 标志 1 B + eidx 2 B。
    """
    if exact:
        return 2 * dh * 4 + 3
    return 2 * stages * subspaces + 3


def pq_state_bytes_total(T: int, H: int = 4, dh: int = 32, W: int = 16,
                         subspaces: int = 8, stages: int = 1,
                         n_layers: int = 1, B: int = 1) -> dict:
    """B=1 运行态字节（忽略 exact 回退池）：码 + 窗口 + pending。"""
    cap = W - 1
    C = max(0, T - W)
    per_head = pq_bytes_per_token_head(stages, subspaces)
    codes = n_layers * C * H * per_head
    win = n_layers * (2 * B * H * cap * dh * 4 + 2 * B * H * dh * 4 + B)
    return dict(code_bytes=codes, window_bytes=win, total=codes + win,
                per_token=H * per_head, per_head=per_head)


class AttnEngramPQ(nn.Module):
    """PAA：精确局部窗口 + 乘积量化查表 KV（AttnEngram-PQ）。"""

    def __init__(self, cfg: PAAPQConfig):
        super().__init__()
        d, H = cfg.d_model, cfg.n_heads
        assert d % H == 0, "d_model 必须被 n_heads 整除"
        self.cfg = cfg
        self.H = H
        self.dh = d // H
        G, C, S = int(cfg.pq_subspaces), int(cfg.pq_codes), int(cfg.pq_stages)
        assert G >= 1 and S >= 1 and C >= 1
        assert self.dh % G == 0, f"head_dim={self.dh} 必须被 pq_subspaces={G} 整除"
        self.G, self.C, self.stages = G, C, S
        self.subd = self.dh // G
        self.S = G * S
        self.idx_dtype = torch.uint8 if C <= 256 else torch.int16

        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        # K/V 各自独立的码本：(stages, G, codes, subd)
        self.k_codebook = nn.Parameter(torch.randn(S, G, C, self.subd) / math.sqrt(self.subd))
        self.v_codebook = nn.Parameter(torch.randn(S, G, C, self.subd) / math.sqrt(self.subd))
        if cfg.use_rel_pos:
            self.rel_bias = nn.Parameter(torch.zeros(cfg.window))
        self.last_aux_loss = None

    # ---------- 量化 / 反量化 ----------
    def _quantize(self, x, codebook):
        """x (..., H, dh) → (idx (..., H, S) int, rec (..., H, dh), err (..., H))。

        码本距离在 fp32 下算，重建值 cast 回输入 dtype。
        """
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.H, self.G, self.subd).float()
        cb = codebook.float()
        resid = xf
        rec = torch.zeros_like(xf)
        idxs = []
        G, C = self.G, self.C
        for s in range(self.stages):
            cbs = cb[s]                                        # (G, C, subd)
            x2 = (resid * resid).sum(-1, keepdim=True)         # (N, H, G, 1)
            c2 = (cbs * cbs).sum(-1)                           # (G, C)
            cross = torch.einsum('nhgd,gcd->nhgc', resid, cbs)
            d = x2 + c2.view(1, 1, G, C) - 2.0 * cross
            ii = d.argmin(-1)                                  # (N, H, G)
            cb_exp = cbs.unsqueeze(0).unsqueeze(0).expand(xf.shape[0], self.H, -1, -1, -1)
            gathered = torch.gather(
                cb_exp, 3, ii[..., None, None].expand(-1, -1, -1, 1, self.subd)).squeeze(3)
            rec = rec + gathered
            resid = xf - rec
            idxs.append(ii)
        idx = torch.stack(idxs, dim=2).reshape(*lead, self.S)  # (..., H, stages*G)
        rec = rec.reshape(*lead, self.dh).to(x.dtype)
        err = (x.float() - rec.float()).pow(2).mean(-1)        # (..., H)
        return idx.to(self.idx_dtype), rec, err

    def _dequantize(self, idx, codebook):
        """idx (..., S) → (..., dh) 由码本重建（可导）；前导维度原样保留（如 (B,H,C,S)）。"""
        lead = idx.shape[:-1]
        idx_v = idx.long().reshape(*lead, self.stages, self.G)
        cb = codebook.float()
        gi = torch.arange(self.G, device=idx.device)
        out = None
        for s in range(self.stages):
            ii = idx_v[..., s, :]                              # (..., G)
            cbs = cb[s]                                        # (G, C, subd)
            gshape = gi.view(*([1] * (ii.dim() - 1)), self.G)
            gathered = cbs[gshape, ii]                         # (..., G, subd)
            out = gathered if out is None else out + gathered
        return out.reshape(*lead, self.dh).to(codebook.dtype)

    @staticmethod
    def _norm(x):
        return x / (x.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)

    # ---------- k-means 码本初始化 ----------
    @staticmethod
    def _kmeans(X, C, iters=20, seed=0):
        """X (N, subd) fp32 → 质心 (C, subd)（Lloyd 迭代，空簇重采样）。"""
        g = torch.Generator(device=X.device).manual_seed(seed)
        n = X.shape[0]
        if n >= C:
            perm = torch.randperm(n, generator=g, device=X.device)[:C]
        else:
            perm = torch.randint(0, n, (C,), generator=g, device=X.device)
        cents = X[perm].clone()
        x2 = (X * X).sum(-1, keepdim=True)
        for _ in range(iters):
            d = x2 - 2.0 * (X @ cents.T) + (cents * cents).sum(-1)
            a = d.argmin(-1)
            cnt = torch.zeros(C, device=X.device, dtype=X.dtype).index_add_(
                0, a, torch.ones_like(a, dtype=X.dtype))
            sums = torch.zeros_like(cents).index_add_(0, a, X)
            nonempty = cnt > 0
            cents[nonempty] = sums[nonempty] / cnt[nonempty, None]
            if bool((~nonempty).any()):
                k = int((~nonempty).sum())
                ridx = torch.randint(0, n, (k,), generator=g, device=X.device)
                cents[~nonempty] = X[ridx]
        return cents

    @torch.no_grad()
    def fit_codebook(self, k, v, iters: int = 20, max_samples: int = 4096, seed: int = 0):
        """用 k-means 把 k/v 码本初始化/重拟合到实际激活分布上。

        k, v: (..., H, dh) 或 (B,T,H,dh)；子空间独立做 k-means，残差阶段逐级拟合。
        返回 self（方便链式调用）。
        """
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
                    cents = self._kmeans(xs, self.C, iters=iters, seed=seed + 37 * s + gi)
                    newcb[s, gi] = cents
                    d = (xs * xs).sum(-1, keepdim=True) - 2.0 * (xs @ cents.T) + (cents * cents).sum(-1)
                    resid[:, gi, :] = xs - cents[d.argmin(-1)]
            cb.copy_(newcb.to(cb.dtype))
        return self

    # ---------- 状态管理 ----------
    def _empty_state(self, B, H, cap, C, dh, dev, dtype):
        S = self.S
        return SimpleNamespace(
            kw=torch.zeros(B, H, cap, dh, device=dev, dtype=dtype),
            vw=torch.zeros(B, H, cap, dh, device=dev, dtype=dtype),
            pk=torch.zeros(B, H, dh, device=dev, dtype=dtype),
            pv=torch.zeros(B, H, dh, device=dev, dtype=dtype),
            has_pend=torch.zeros(B, device=dev, dtype=torch.bool),
            ppos=-10**9,
            kidx=torch.zeros(B, H, max(C, 1), S, device=dev, dtype=self.idx_dtype),
            vidx=torch.zeros(B, H, max(C, 1), S, device=dev, dtype=self.idx_dtype),
            exact=torch.zeros(B, H, max(C, 1), device=dev, dtype=torch.uint8),
            eidx=torch.full((B, H, max(C, 1)), -1, device=dev, dtype=torch.int16),
            ek=torch.zeros(B, H, 1, dh, device=dev, dtype=dtype),
            ev=torch.zeros(B, H, 1, dh, device=dev, dtype=dtype),
            eused=0, n=0)

    def _ensure_cache_cap(self, st, need):
        C = st.kidx.shape[2]
        if need <= C:
            return st
        newC = max(need, C * 2)
        dev = st.kidx.device
        S = st.kidx.shape[3]
        def grow(t, fill):
            new = torch.full((t.shape[0], t.shape[1], newC - C, *t.shape[3:]),
                             fill, device=dev, dtype=t.dtype)
            return torch.cat([t, new], dim=2)
        st.kidx = grow(st.kidx, 0)
        st.vidx = grow(st.vidx, 0)
        st.exact = grow(st.exact, 0)
        st.eidx = grow(st.eidx, -1)
        return st

    def _ensure_exact_pool(self, st, need):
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

    def state_logical_bytes(self, st):
        C, dh = st.n, self.dh
        if C == 0:
            return {"cache": 0, "entries": 0, "exact_entries": 0}
        ex = st.exact[:, :, :C].float()
        n_exact = float(ex.sum())
        n_comp = float(ex.numel()) - n_exact
        per_comp = pq_bytes_per_token_head(self.stages, self.G, exact=False)
        per_exact = pq_bytes_per_token_head(self.stages, self.G, exact=True, dh=dh)
        return {"cache": int(n_comp * per_comp + n_exact * per_exact),
                "entries": int(C), "exact_entries": int(n_exact)}

    # ---------- 全序列 forward ----------
    def forward(self, x, state=None, return_state=False, position_offset=0,
                mem_kv=None):
        """x (B,T,d)。mem_kv 可选 (mk, mv) 各 (B,H,T,dh)：每个位置一条
        「静态记忆 KV 槽」，与窗口/码本 token 一起参与同一次 softmax
        （AttnEngram 的 Engram 记忆注入通道；mk 会按 internal_norm 归一化）。"""
        B, T, d = x.shape
        H, dh, W = self.H, self.dh, self.cfg.window
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        kidx, krec, kerr = self._quantize(k, self.k_codebook)
        vidx, vrec, verr = self._quantize(v, self.v_codebook)
        err = kerr + verr
        exact = err > self.cfg.fallback_threshold
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst

        jj = torch.arange(T, device=dev).view(1, -1)
        tt = torch.arange(T, device=dev).view(-1, 1)
        mask_c = jj <= tt - W
        mask_l = (jj > tt - W) & (jj <= tt)
        Lc = torch.einsum('bthd,bjhd->bhtj', q, kst_n)
        Ll = torch.einsum('bthd,bjhd->bhtj', q, k)
        neg = -1.0e4
        logits = torch.where(mask_c, Lc, neg)
        logits = torch.where(mask_l, Ll, logits)
        if self.cfg.use_rel_pos:
            dist = (tt - jj).clamp(0, W - 1)
            logits = logits + torch.where(
                mask_l, self.rel_bias[dist][None, None],
                torch.zeros((), device=dev, dtype=dt))
        att_mem = None
        if mem_kv is not None:
            mk, mv = mem_kv
            mk = self._norm(mk) if self.cfg.internal_norm else mk
            lm = torch.einsum('bthd,bhtd->bht', q, mk).unsqueeze(-1)   # (B,H,T,1)
            att = torch.softmax(torch.cat([logits, lm], dim=-1), dim=-1)
            att_mem = att[..., T]                                      # (B,H,T)
            att = att[..., :T]
        else:
            att = torch.softmax(logits, dim=-1)
        y = (torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_c, 0.0), vst)
             + torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_l, 0.0), v))
        if att_mem is not None:
            y = y + att_mem.transpose(1, 2).unsqueeze(-1) * mv.transpose(1, 2)
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()

        if not return_state:
            return out

        st = self._empty_state(B, H, W - 1, max(1, T - W), dh, dev, dt)
        prev = max(0, min(T, W - 1))
        st.kw[:, :, W - 1 - prev:] = k[:, T - prev:].permute(0, 2, 1, 3)
        st.vw[:, :, W - 1 - prev:] = v[:, T - prev:].permute(0, 2, 1, 3)
        if T >= W:
            st.pk = k[:, T - W].clone()
            st.pv = v[:, T - W].clone()
            st.has_pend[:] = True
            st.ppos = T - W
        n = max(0, T - W)
        if n > 0:
            st = self._ensure_cache_cap(st, n)
            st.kidx[:, :, :n] = kidx[:, :n].permute(0, 2, 1, 3).to(self.idx_dtype)
            st.vidx[:, :, :n] = vidx[:, :n].permute(0, 2, 1, 3).to(self.idx_dtype)
            ex = exact[:, :n].permute(0, 2, 1)
            st.exact[:, :, :n] = ex.to(torch.uint8)
            cnt = ex.sum(-1)
            Emax = int(cnt.max()) if bool(ex.any()) else 0
            st.eidx = torch.full((B, H, st.eidx.shape[2]), -1, device=dev, dtype=torch.int16)
            st.eused = 0
            if Emax > 0:
                st = self._ensure_exact_pool(st, Emax)
                cs = ex.long().cumsum(-1) - 1
                eidx = torch.where(ex, cs, torch.full_like(cs, -1))
                st.eidx[:, :, :n] = eidx.to(torch.int16)
                slot = torch.where(ex, cs, torch.full_like(cs, st.ek.shape[2] - 1)).long()
                zero = torch.zeros((), device=dev, dtype=dt)
                src_k = torch.where(ex.unsqueeze(-1), kst[:, :n].permute(0, 2, 1, 3), zero)
                src_v = torch.where(ex.unsqueeze(-1), vst[:, :n].permute(0, 2, 1, 3), zero)
                st.ek.scatter_(2, slot.unsqueeze(-1).expand(-1, -1, -1, dh), src_k)
                st.ev.scatter_(2, slot.unsqueeze(-1).expand(-1, -1, -1, dh), src_v)
                st.eused = Emax
            st.n = n
        return out, st

    # ---------- 流式单 token step ----------
    def step(self, x_t, state=None, position=0, mem_kv=None):
        """单 token 步进；mem_kv 可选 (mk, mv) 各 (B,H,dh) 为当前位置的记忆槽。"""
        B = x_t.shape[0]
        H, dh, W = self.H, self.dh, self.cfg.window
        dev, dt = x_t.device, x_t.dtype
        t = int(position)
        st = state if state is not None else self._empty_state(B, H, W - 1, 64, dh, dev, dt)
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(1)

        qkv = self.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # 1) pending（刚离开窗口）token 编码入表
        if bool(st.has_pend.any()) and int(getattr(st, 'ppos', -10**9)) == t - W:
            kj, vj = st.pk, st.pv
            kidx, krec, kerr = self._quantize(kj, self.k_codebook)
            vidx, vrec, verr = self._quantize(vj, self.v_codebook)
            err = kerr + verr
            exact = (err > self.cfg.fallback_threshold).to(torch.uint8)
            exb = exact.bool()
            kst = torch.where(exb.unsqueeze(-1), kj, krec)
            vst = torch.where(exb.unsqueeze(-1), vj, vrec)
            if self.cfg.internal_norm:
                kst = self._norm(kst)
            st = self._ensure_cache_cap(st, st.n + 1)
            i = st.n
            st.kidx[:, :, i] = kidx
            st.vidx[:, :, i] = vidx
            st.exact[:, :, i] = exact
            if bool(exb.any()):
                ncol = int(getattr(st, 'eused', 0))
                st = self._ensure_exact_pool(st, ncol + 1)
                zero = torch.zeros((), device=dev, dtype=dt)
                st.ek[:, :, ncol] = torch.where(exb.unsqueeze(-1), kst, zero)
                st.ev[:, :, ncol] = torch.where(exb.unsqueeze(-1), vst, zero)
                st.eidx[:, :, i] = torch.where(
                    exb, torch.tensor(ncol, dtype=torch.int16, device=dev),
                    torch.tensor(-1, dtype=torch.int16, device=dev))
                st.eused = ncol + 1
            else:
                st.eidx[:, :, i] = -1
            st.n = i + 1
            st.has_pend.zero_()

        # 2) 读出：codes → 查表重建；exact 用池里的 raw k/v
        cap = st.kw.shape[2]
        Wn = min(t, cap)
        kwin = st.kw[:, :, cap - Wn:] if Wn > 0 else st.kw[:, :, :0]
        vwin = st.vw[:, :, cap - Wn:] if Wn > 0 else st.vw[:, :, :0]
        if st.n > 0:
            kc = self._dequantize(st.kidx[:, :, :st.n], self.k_codebook).to(dt)
            vc = self._dequantize(st.vidx[:, :, :st.n], self.v_codebook).to(dt)
            exm = st.exact[:, :, :st.n].bool()
            if bool(exm.any()):
                slot = st.eidx[:, :, :st.n].clamp_min(0).long()
                gk = torch.gather(st.ek, 2, slot.unsqueeze(-1).expand(-1, -1, -1, dh))
                gv = torch.gather(st.ev, 2, slot.unsqueeze(-1).expand(-1, -1, -1, dh))
                kc = torch.where(exm.unsqueeze(-1), gk, kc)
                vc = torch.where(exm.unsqueeze(-1), gv, vc)
            if self.cfg.internal_norm:
                kc = self._norm(kc)
        else:
            kc = st.kw.new_zeros(B, H, 0, dh)
            vc = st.kw.new_zeros(B, H, 0, dh)
        kall = torch.cat([kc, kwin, k.unsqueeze(2)], dim=2)
        vall = torch.cat([vc, vwin, v.unsqueeze(2)], dim=2)
        kn = torch.cat([self._norm(kc), kwin, k.unsqueeze(2)], dim=2) \
            if self.cfg.internal_norm else kall
        logits = torch.einsum('bhd,bhnd->bhn', q, kn)
        if self.cfg.use_rel_pos:
            dists = [torch.zeros(B, H, st.n, device=dev, dtype=dt)]
            if Wn > 0:
                idx = torch.arange(Wn, 0, -1, device=dev)
                dists.append(self.rel_bias[idx].view(1, 1, -1).expand(B, H, -1))
            dists.append(self.rel_bias[0].view(1, 1, 1).expand(B, H, 1))
            logits = logits + torch.cat(dists, dim=2)
        if mem_kv is not None:
            mk, mv = mem_kv
            mk = self._norm(mk) if self.cfg.internal_norm else mk
            lm = torch.einsum('bhd,bhd->bh', q, mk).unsqueeze(-1)     # (B,H,1)
            att = torch.softmax(torch.cat([logits, lm], dim=-1), dim=-1)
            y = (torch.einsum('bhn,bhnd->bhd', att[..., :-1], vall)
                 + att[..., -1:] * mv)
        else:
            att = torch.softmax(logits, dim=-1)
            y = torch.einsum('bhn,bhnd->bhd', att, vall)
        y = y.unsqueeze(1)
        out = self.out(y.reshape(B, 1, -1))

        # 3) 当前 token 进窗口，最旧 token 变为 pending
        if cap > 0:
            st.pk = st.kw[:, :, 0].clone()
            st.pv = st.vw[:, :, 0].clone()
            st.has_pend = torch.tensor(t >= W - 1, device=dev, dtype=torch.bool)
            st.ppos = t - W + 1
            st.kw = torch.cat([st.kw[:, :, 1:], k.unsqueeze(2)], dim=2)
            st.vw = torch.cat([st.vw[:, :, 1:], v.unsqueeze(2)], dim=2)
        else:
            st.pk = k.clone()
            st.pv = v.clone()
            st.has_pend = torch.ones(B, device=dev, dtype=torch.bool)
        self.last_aux_loss = None
        return out, st
