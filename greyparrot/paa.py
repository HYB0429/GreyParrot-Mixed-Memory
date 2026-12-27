"""PAA AttnEngram — 存 KV 但只存查表码（"直接查表"）。

与 paa_table_fusion.PAATableFusion 数学完全一致（同一 state_dict / 同一输出），
区别只在**运行时 KV 状态**：

  原版:  每个离开窗口的 token 存 kc,vc (B,H,C,dh) fp32 —— 和精确 KV 一样大
          （kc/vc 只是重建后的 k/v，仍然逐 token 存向量）。
  本版:  只存压缩码：top-k 槽位索引 kidx/vidx (int16) + 权重 kwgt/vwgt (fp32)
          + exact 标志；只有 err > fallback_threshold 的 token 才在稀疏
          exact pool (ek/ev) 里存原始 k/v。
          **K/V 在读出时通过 basis 表查表重建**（q·k 用重建的 k，value 用重建的 v）。

字节账（每 token / 每 head，K=2, dh=32）：
  codes      : K*(2+4)*2 + 1 = 25 B     （原版 kc+vc = 2*dh*4 = 256 B，再加 codes）
  exact 回退 : 2*dh*4 + 1 = 257 B
  → 无回退时 KV cache ≈ 1/10 vs 精确 KV；有 f 比例回退时 = (1-f)*25 + f*257 B。

状态字段（无 dense kc/vc）：
  kw, vw     (B,H,cap,dh) fp32   局部精确窗口
  pk, pv     (B,H,dh) fp32       待入表的 evicted token
  kidx, vidx (B,H,C,K) int16     查表槽位码
  kwgt, vwgt (B,H,C,K) fp32      稀疏权重
  exact      (B,H,C) uint8       是否为 exact 回退
  eidx       (B,H,C) int16       指向 exact pool 的列号（-1 = 压缩码）
  ek, ev     (B,H,E+1,dh) fp32   exact 回退池（末列作为压缩 token 的哑列）
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class PAATableConfig:
    d_model: int = 128
    n_heads: int = 4
    window: int = 16
    basis_slots: int = 32
    top_k: int = 2
    groups: int = 4
    fallback_threshold: float = 0.5
    recon_weight: float = 1.0
    internal_norm: bool = True
    use_rel_pos: bool = True


class PAALookupFusion(nn.Module):
    """PAA：精确局部窗口 + KV 表的查表式压缩缓存（只存 codes，读时查表）。"""

    def __init__(self, cfg: PAATableConfig):
        super().__init__()
        d, H = cfg.d_model, cfg.n_heads
        assert d % H == 0
        self.cfg = cfg
        self.H = H
        self.dh = d // H
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.basis = nn.Parameter(torch.randn(cfg.groups, cfg.basis_slots, self.dh) / math.sqrt(self.dh))
        if cfg.use_rel_pos:
            self.rel_bias = nn.Parameter(torch.zeros(cfg.window))

    # ---------- 编码 / 解码（查表） ----------
    def _encode(self, k, v):
        cfg = self.cfg
        Hn = k.shape[-2]
        g = torch.arange(Hn, device=k.device) % cfg.groups
        basis = self.basis[g]
        outs = []
        for x in (k, v):
            lead = x.shape[:-2]
            xf = x.reshape(-1, Hn, x.shape[-1])
            sc = torch.einsum('nhd,hsd->nhs', xf, basis)
            topv, topi = sc.topk(cfg.top_k, dim=-1)
            w = torch.softmax(topv, dim=-1)
            gathered = torch.gather(
                basis.unsqueeze(0).expand(xf.shape[0], -1, -1, -1), 2,
                topi.unsqueeze(-1).expand(-1, -1, -1, xf.shape[-1]))
            rec = (w.unsqueeze(-1) * gathered).sum(2)
            err = (xf - rec).pow(2).mean(-1)
            outs.append((topi.to(torch.int16).reshape(*lead, Hn, cfg.top_k),
                         w.reshape(*lead, Hn, cfg.top_k),
                         rec.reshape(*lead, Hn, x.shape[-1]),
                         err.reshape(*lead, Hn)))
        (kidx, kw, krec, kerr), (vidx, vw, vrec, verr) = outs
        return kidx, kw, krec, kerr, vidx, vw, vrec, verr

    def _decode(self, idx, w):
        """idx (B,H,C,K) int16, w (B,H,C,K) -> (B,H,C,dh) 由 basis 表重建。"""
        B, H, C, K = idx.shape
        g = torch.arange(H, device=idx.device) % self.cfg.groups
        basis_g = self.basis[g]                                   # (H,S,dh)
        idx_l = idx.clamp_min(0).long()
        be = basis_g.unsqueeze(0).unsqueeze(2).expand(B, H, C, -1, self.dh)
        gathered = torch.gather(be, 3, idx_l.unsqueeze(-1).expand(-1, -1, -1, -1, self.dh))
        return (gathered * w.unsqueeze(-1)).sum(3)                # (B,H,C,dh)

    @staticmethod
    def _norm(x):
        return x / (x.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)

    # ---------- state ----------
    @staticmethod
    def _empty_state(B, H, cap, C, dh, K, dev, dtype):
        return SimpleNamespace(
            kw=torch.zeros(B, H, cap, dh, device=dev, dtype=dtype),
            vw=torch.zeros(B, H, cap, dh, device=dev, dtype=dtype),
            pk=torch.zeros(B, H, dh, device=dev, dtype=dtype),
            pv=torch.zeros(B, H, dh, device=dev, dtype=dtype),
            has_pend=torch.zeros(B, device=dev, dtype=torch.bool),
            ppos=-10**9,
            kidx=torch.zeros(B, H, max(C, 1), K, device=dev, dtype=torch.int16),
            kwgt=torch.zeros(B, H, max(C, 1), K, device=dev, dtype=dtype),
            vidx=torch.zeros(B, H, max(C, 1), K, device=dev, dtype=torch.int16),
            vwgt=torch.zeros(B, H, max(C, 1), K, device=dev, dtype=dtype),
            exact=torch.zeros(B, H, max(C, 1), device=dev, dtype=torch.uint8),
            eidx=torch.full((B, H, max(C, 1)), -1, device=dev, dtype=torch.int16),
            ek=torch.zeros(B, H, 1, dh, device=dev, dtype=dtype),   # col 0 = dummy
            ev=torch.zeros(B, H, 1, dh, device=dev, dtype=dtype),
            eused=0, n=0)

    def _ensure_cache_cap(self, st, need):
        C = st.kidx.shape[2]
        if need <= C:
            return st
        newC = max(need, C * 2)
        dev = st.kidx.device
        for f in ('kidx', 'kwgt', 'vidx', 'vwgt', 'exact', 'eidx'):
            t = getattr(st, f)
            pad = list(t.shape); pad[2] = newC - C
            fill = -1 if f == 'eidx' else 0
            setattr(st, f, torch.cat(
                [t, torch.full(pad, fill, device=dev, dtype=t.dtype)], dim=2))
        return st

    def _ensure_exact_pool(self, st, need):
        """need = number of columns needed (excluding dummy column)."""
        have = st.ek.shape[2] - 1
        if need <= have:
            return st
        newE = max(need, have + max(8, have // 2))
        pad = list(st.ek.shape); pad[2] = newE - have
        st.ek = torch.cat([st.ek, torch.zeros(pad, device=st.ek.device, dtype=st.ek.dtype)], dim=2)
        st.ev = torch.cat([st.ev, torch.zeros(pad, device=st.ev.device, dtype=st.ev.dtype)], dim=2)
        return st

    def state_logical_bytes(self, st):
        C, K, dh = st.n, self.cfg.top_k, self.dh
        if C == 0:
            return {"cache": 0, "entries": 0, "exact_entries": 0}
        ex = st.exact[:, :, :C].float()
        n_exact = float(ex.sum())
        n_comp = float(ex.numel()) - n_exact
        per_comp = K * (2 + 4) * 2 + 1
        per_exact = 2 * dh * 4 + 1
        return {"cache": int(n_comp * per_comp + n_exact * per_exact),
                "entries": int(C), "exact_entries": int(n_exact)}

    # ---------- full forward ----------
    def forward(self, x, state=None, return_state=False, position_offset=0):
        B, T, d = x.shape
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst

        jj = torch.arange(T, device=dev).view(1, -1)
        tt = torch.arange(T, device=dev).view(-1, 1)
        mask_c = (jj <= tt - W)
        mask_l = (jj > tt - W) & (jj <= tt)
        Lc = torch.einsum('bthd,bjhd->bhtj', q, kst_n)
        Ll = torch.einsum('bthd,bjhd->bhtj', q, k)
        neg = -1.0e4   # 掩码 logit（fp32/bf16/fp16 均可表示；原 finfo(dt).min 在 bf16 autocast + torch.compile 下会 overflow）
        logits = torch.where(mask_c, Lc, neg)
        logits = torch.where(mask_l, Ll, logits)
        if self.cfg.use_rel_pos:
            dist = (tt - jj).clamp(0, W - 1)
            logits = logits + torch.where(
                mask_l, self.rel_bias[dist][None, None],
                torch.zeros((), device=dev, dtype=dt))
        att = torch.softmax(logits, dim=-1)
        y = (torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_c, 0.0), vst)
             + torch.einsum('bhtj,bjhd->bthd', att.masked_fill(~mask_l, 0.0), v))
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()

        if not return_state:
            return out

        st = self._empty_state(B, H, W - 1, max(1, T - W), dh, K, dev, dt)
        prev = max(0, min(T, W - 1))
        st.kw[:, :, W - 1 - prev:] = k[:, T - prev:].permute(0, 2, 1, 3)
        st.vw[:, :, W - 1 - prev:] = v[:, T - prev:].permute(0, 2, 1, 3)
        if T >= W:
            st.pk = k[:, T - W].clone(); st.pv = v[:, T - W].clone()
            st.has_pend[:] = True
            st.ppos = T - W
        n = max(0, T - W)          # cached tokens j = 0 .. T-W-1 (codes only)
        if n > 0:
            st = self._ensure_cache_cap(st, n)
            st.kidx[:, :, :n] = kidx[:, :n].permute(0, 2, 1, 3)
            st.kwgt[:, :, :n] = kw[:, :n].permute(0, 2, 1, 3)
            st.vidx[:, :, :n] = vidx[:, :n].permute(0, 2, 1, 3)
            st.vwgt[:, :, :n] = vw[:, :n].permute(0, 2, 1, 3)
            st.exact[:, :, :n] = exact[:, :n].permute(0, 2, 1).to(torch.uint8)
            ex_m = exact[:, :n].permute(0, 2, 1).bool()           # (B,H,n)
            cnt = ex_m.sum(-1)                                     # (B,H)
            Emax = int(cnt.max()) if ex_m.any() else 0
            st.eidx = torch.full((B, H, st.eidx.shape[2]), -1, device=dev, dtype=torch.int16)
            st.eused = 0
            if Emax > 0:
                st = self._ensure_exact_pool(st, Emax)
                cs = ex_m.cumsum(-1) - 1
                eidx = torch.where(ex_m, cs, torch.full_like(cs, -1))
                st.eidx[:, :, :n] = eidx.to(torch.int16)
                slot = torch.where(ex_m, cs, torch.full_like(cs, st.ek.shape[2] - 1)).long()
                zero = torch.zeros((), device=dev, dtype=dt)
                src_k = torch.where(ex_m.unsqueeze(-1), kst[:, :n].permute(0, 2, 1, 3), zero)
                src_v = torch.where(ex_m.unsqueeze(-1), vst[:, :n].permute(0, 2, 1, 3), zero)
                st.ek.scatter_(2, slot.unsqueeze(-1).expand(-1, -1, -1, dh), src_k)
                st.ev.scatter_(2, slot.unsqueeze(-1).expand(-1, -1, -1, dh), src_v)
                st.eused = Emax
            st.n = n
        return out, st

    # ---------- streaming step ----------
    def step(self, x_t, state=None, position=0):
        B = x_t.shape[0]
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        dev, dt = x_t.device, x_t.dtype
        t = int(position)
        st = state if state is not None else self._empty_state(
            B, H, W - 1, 64, dh, K, dev, dt)

        qkv = self.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # 1) 把 pending（刚离开窗口）token 编码成查表码（不存 k/v 向量）
        if bool(st.has_pend.any()) and int(getattr(st, "ppos", -10**9)) == t - W:
            kj, vj = st.pk, st.pv
            kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(kj, vj)
            err = kerr + verr
            exact = (err > self.cfg.fallback_threshold).to(torch.uint8)
            kst = torch.where(exact.unsqueeze(-1).bool(), kj, krec)
            vst = torch.where(exact.unsqueeze(-1).bool(), vj, vrec)
            if self.cfg.internal_norm:
                kst = self._norm(kst)
            st = self._ensure_cache_cap(st, st.n + 1)
            i = st.n
            st.kidx[:, :, i] = kidx; st.kwgt[:, :, i] = kw
            st.vidx[:, :, i] = vidx; st.vwgt[:, :, i] = vw
            st.exact[:, :, i] = exact
            # exact 回退才入 pool（只存 raw k/v），否则 eidx = -1
            exb = exact.bool()
            if bool(exb.any()):
                ncol = int(getattr(st, "eused", 0))       # 当前已用列数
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

        # 2) 读出：cache codes → 查表重建 k/v；exact 用 pool 里的 raw k/v
        cap = st.kw.shape[2]
        Wn = min(t, cap)
        kwin = st.kw[:, :, cap - Wn:] if Wn > 0 else st.kw[:, :, :0]
        vwin = st.vw[:, :, cap - Wn:] if Wn > 0 else st.vw[:, :, :0]
        if st.n > 0:
            kc = self._decode(st.kidx[:, :, :st.n], st.kwgt[:, :, :st.n])
            vc = self._decode(st.vidx[:, :, :st.n], st.vwgt[:, :, :st.n])
            exm = st.exact[:, :, :st.n].bool()
            if bool(exm.any()):
                slot = st.eidx[:, :, :st.n].clamp_min(0).long()
                gk = torch.gather(st.ek, 2, slot.unsqueeze(-1).expand(-1, -1, -1, dh))
                gv = torch.gather(st.ev, 2, slot.unsqueeze(-1).expand(-1, -1, -1, dh))
                kc = torch.where(exm.unsqueeze(-1), gk, kc)
                vc = torch.where(exm.unsqueeze(-1), gv, vc)
            if self.cfg.internal_norm:
                kc = self._norm(kc)        # 与 step 原版 st.kc 存的（norm 过的）一致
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
        att = torch.softmax(logits, dim=-1)
        y = torch.einsum('bhn,bhnd->bhd', att, vall).unsqueeze(1)
        out = self.out(y.reshape(B, 1, -1))

        # 3) 当前 token 进窗口，最旧 token 变为 pending
        if cap > 0:
            st.pk = st.kw[:, :, 0].clone(); st.pv = st.vw[:, :, 0].clone()
            st.has_pend = torch.tensor(t >= W - 1, device=dev, dtype=torch.bool)
            st.ppos = t - W + 1
            st.kw = torch.cat([st.kw[:, :, 1:], k.unsqueeze(2)], dim=2)
            st.vw = torch.cat([st.vw[:, :, 1:], v.unsqueeze(2)], dim=2)
        else:
            st.pk = k.clone(); st.pv = v.clone()
            st.has_pend = torch.ones(B, device=dev, dtype=torch.bool)
        self.last_aux_loss = None
        return out, st
