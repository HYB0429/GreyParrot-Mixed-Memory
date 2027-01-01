# -*- coding: utf-8 -*-
"""RKM 加速版：向量化 chunk 并行扫描（additive 路径）+ 修好的 delta 路径 + v3 单步解码。

用法：
    from greyparrot.rkm_fast import RKMv2Fast, RKMv3Fast, RKM3FastConfig
    m = RKMv3Fast(RKM3FastConfig(d_model=128, n_heads=4, modes=4, rank=16, value_rank=8, chunk=128))

要点：
  1. `chunked_additive_scan`：additive（γ=0）时 chunk 递推 S_{c+1} = a_c S_c + b_c 是标量衰减的
     仿射递推，可用 Hillis-Steele 前缀在 log2(n_chunks) 步内并行求出所有 chunk 起始状态，
     再把 chunk 内计算一次性 batch 化 —— 没有 Python 循环、kernel 启动从 O(T/C*20) 降到 ~20 次。
  2. `RKMv3Fast._delta_scan`：γ>0 时走 chunked delta 扫描（支持 exact 三角求解与 neumann2
     两种 delta_solver，与 `rkm3.py` 对齐）；去掉 KQ concat 的多余拷贝、缓存三角掩码、
     S 全程 fp32、tril 一次生成下三角衰减矩阵。
  3. `RKMv3Fast.step`：在 `RKMv3.step` 之上把 7 个投影（qk/vp/wp/a_lin/beta_lin/mode_lin/
     gate_lin）合并成 1 次 GEMM（`_project_step`）并缓存角度表；γ 用 `_gamma()` 直通，
     在 δ 路径激活（`_delta_active`）时才生效，行为与 `RKMv3.step` 前向一致。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .rkm import RKMv2, RKMConfig, _rotate_pairs
from .rkm3 import RKMv3, RKM3Config


# --------------------------------------------------------------------------- #
# 向量化 additive chunk 扫描
# --------------------------------------------------------------------------- #
def chunked_additive_scan(q, wk, v, log_a, state=None, chunk=128):
    """additive RKM 扫描（向量化、无 Python 循环）。

    q     (B,T,H,R)
    wk    (B,T,H,M,R)   每 (h,m) 的写 key（v2: k*write；v3: normalize(write)）
    v     (B,T,H,M,rv)  已吸收写门 β 后的 value
    log_a (B,T,H,M)     log 衰减（<=0）
    state (B,M,H,R,rv)  初始状态，可为 None
    返回 y (B,T,M,H,rv), S (B,M,H,R,rv)
    """
    B, T, H, R = q.shape
    M = wk.shape[3]
    rv = v.shape[-1]
    dev = q.device
    dt = q.dtype
    C = int(chunk)
    nc = (T + C - 1) // C
    Tp = nc * C

    def pad_t(x, val):
        if Tp == T:
            return x
        shape = list(x.shape); shape[1] = Tp - T
        return torch.cat([x, x.new_full(shape, val)], dim=1)

    q = pad_t(q, 0.0).float()
    wk = pad_t(wk, 0.0).float()
    v = pad_t(v, 0.0).float()
    # pad token 衰减系数取 1（log_a=0）、写入取 0：尾部 padding 保持末态不变，
    # 否则末态会被 pad chunk 的 exp(-1e30)=0 吞掉。
    log_a = pad_t(log_a, 0.0).float()

    # (B,H,M,nc,*,...)
    wk = wk.permute(0, 2, 3, 1, 4).reshape(B, H, M, nc, C, R)
    V = v.permute(0, 2, 3, 1, 4).reshape(B, H, M, nc, C, rv)
    Q = q.permute(0, 2, 1, 3).reshape(B, H, 1, nc, C, R)
    la = log_a.permute(0, 2, 3, 1).reshape(B, H, M, nc, C)

    pref = la.cumsum(-1)                                  # (B,H,M,nc,C) <= 0
    epos = pref.exp()                                     # exp(pref) in (0,1]
    diff = pref.unsqueeze(-1) - pref.unsqueeze(-2)        # (...,C,C), diff[i,j]=pref_i-pref_j
    E = torch.tril(torch.exp(diff.clamp(max=0.0)))        # 含对角线，下三角衰减
    del diff

    QK = Q @ wk.transpose(-1, -2)                         # (B,H,M,nc,C,C)
    within = (E * QK) @ V                                 # (B,H,M,nc,C,rv)
    del E, QK

    a_c = pref[..., -1].exp()                             # (B,H,M,nc)
    e_tail = (pref[..., -1:] - pref).exp()                # (B,H,M,nc,C)
    b_c = (wk * e_tail.unsqueeze(-1)).transpose(-1, -2) @ V   # (B,H,M,nc,R,rv)

    # Hillis-Steele 前缀（标量衰减，数值稳定：乘法系数均 in (0,1]）
    A, Bm = a_c, b_c
    d = 1
    while d < nc:
        A_sh = torch.cat([torch.ones_like(A[..., :d]), A[..., :-d]], dim=-1)
        B_sh = torch.cat([torch.zeros_like(Bm[..., :d, :, :]), Bm[..., :-d, :, :]], dim=-3)
        Bm = A.unsqueeze(-1).unsqueeze(-1) * B_sh + Bm
        A = A * A_sh
        d <<= 1

    if state is None:
        S0 = torch.zeros(B, M, H, R, rv, device=dev, dtype=torch.float32)
    else:
        S0 = state.float()
    S0 = S0.permute(0, 2, 1, 3, 4)                        # (B,H,M,R,rv)
    A_prev = torch.cat([torch.ones_like(A[..., :1]), A[..., :-1]], dim=-1)
    B_prev = torch.cat([torch.zeros_like(Bm[..., :1, :, :]), Bm[..., :-1, :, :]], dim=-3)
    S_start = A_prev.unsqueeze(-1).unsqueeze(-1) * S0.unsqueeze(3) + B_prev   # (B,H,M,nc,R,rv)

    y = epos.unsqueeze(-1) * (Q @ S_start) + within       # (B,H,M,nc,C,rv)
    y = y.reshape(B, H, M, Tp, rv)[:, :, :, :T]
    y = y.permute(0, 3, 2, 1, 4).to(dt).contiguous()       # (B,T,M,H,rv)
    S_last = (A[..., -1].unsqueeze(-1).unsqueeze(-1) * S0 + Bm[..., -1, :, :])
    S_last = S_last.permute(0, 2, 1, 3, 4).contiguous().to(dt)   # (B,M,H,R,rv)
    return y, S_last


# --------------------------------------------------------------------------- #
# v2 fast
# --------------------------------------------------------------------------- #
class RKMv2Fast(RKMv2):
    def _matmul_scan(self, q, k, v, write, log_a, state):
        B, T, H, M, R = write.shape
        wk = k.unsqueeze(3) * write
        vl = v.unsqueeze(3).expand(B, T, H, M, v.shape[-1])
        la = log_a.unsqueeze(-1).expand(B, T, H, M)
        return chunked_additive_scan(q.float(), wk.float(), vl.float(), la.float(),
                                     state.float() if state is not None else None,
                                     chunk=int(self.cfg.chunk))


# --------------------------------------------------------------------------- #
# v3 fast
# --------------------------------------------------------------------------- #
class RKMv3Fast(RKMv3):
    _fused = None

    @staticmethod
    def _masks(c, dev):
        ar = torch.arange(c, device=dev)
        return ar, (ar[:, None] >= ar[None, :]), (ar[:, None] > ar[None, :])

    def _gamma(self):
        """γ = clamp(raw, 0, 1)，前向与 RKMv3 完全一致；反向直通（straight-through）。

        注意：`torch.clamp` 在边界 x=0 处的梯度是 0，RKMv3 的 γ 初值恰为 0，
        直接 clamp 会让 γ 永远卡在 0（学不动）。这里前向取 clamp、反向梯度直通，
        γ 可以从 0 起步真正学起来。
        """
        g = self.delta_gate
        return g + (torch.clamp(g, 0.0, 1.0) - g).detach()

    def _delta_scan(self, P, state):
        if not self._delta_active:
            # ---- 向量化 additive 路径（γ = 0） ----
            q, K, V, log_a, beta = P["q"], P["k"], P["v"], P["log_a"], P["beta"]
            B, T, H, M, R = K.shape
            rv = V.shape[-1]
            wk = F.normalize(K.float(), dim=-1)
            U = beta.unsqueeze(-1).float() * V.float()
            st_in = state.permute(0, 2, 1, 3, 4) if state is not None else None
            y, S = chunked_additive_scan(q, wk, U, log_a, st_in, chunk=int(self.cfg.chunk))
            return y, S.permute(0, 2, 1, 3, 4).contiguous()

        # ---- delta 路径（γ > 0）：逐 chunk 递推（chunk 内已完全 batch 化） ----
        q, K, V, log_a, beta = P["q"], P["k"], P["v"], P["log_a"], P["beta"]
        B, T, H, M, R = K.shape
        rv = V.shape[-1]
        dev = K.device
        C = max(1, int(self.cfg.chunk))
        gamma = self._gamma().view(1, H, M, 1, 1)
        S = state.float() if state is not None else K.new_zeros(B, H, M, R, rv, dtype=torch.float32)
        S = S.float()
        ys = []
        for st in range(0, T, C):
            en = min(T, st + C)
            c = en - st
            _, tri_incl, tri_strict = self._masks(c, dev)
            Kc = F.normalize(K[:, st:en].permute(0, 2, 3, 1, 4).float(), dim=-1)   # B,H,M,c,R
            Vc = V[:, st:en].permute(0, 2, 3, 1, 4).float()                        # B,H,M,c,rv
            Qc = q[:, st:en].transpose(1, 2).float()                               # B,H,c,R
            cl = log_a[:, st:en].permute(0, 2, 3, 1).float().cumsum(-1)            # B,H,M,c
            bc = beta[:, st:en].permute(0, 2, 3, 1).float()                        # B,H,M,c
            epos = cl.exp()
            diff = cl.unsqueeze(-1) - cl.unsqueeze(-2)
            dec = torch.tril(torch.exp(diff.clamp(max=0.0)))                       # incl diag
            dec_strict = dec * tri_strict.to(dec.dtype)
            del diff
            KS = Kc @ S                                                            # B,H,M,c,rv
            U = bc.unsqueeze(-1) * Vc
            KK = Kc @ Kc.transpose(-1, -2)                                         # B,H,M,c,c
            QK = (Qc.unsqueeze(2) @ Kc.transpose(-1, -2))                          # B,H,M,c,c
            L = dec_strict * bc.unsqueeze(-1) * KK
            rhs = U - gamma * bc.unsqueeze(-1) * epos.unsqueeze(-1) * KS
            solver = getattr(self.cfg, "delta_solver", "exact")
            if solver == "exact":
                eye = torch.eye(c, device=dev, dtype=rhs.dtype).view(1, 1, 1, c, c)
                U = torch.linalg.solve_triangular(eye + gamma * L, rhs, upper=False)
            elif solver == "neumann2":
                Lr = L @ rhs
                U = rhs - gamma * Lr + (gamma * gamma) * (L @ Lr)
            else:
                raise ValueError(f"未知 delta_solver={solver!r}，可选 exact / neumann2")
            yc = epos.unsqueeze(-1) * (Qc.unsqueeze(2) @ S) + (dec * QK) @ U
            ys.append(yc)
            S = epos[:, :, :, -1].unsqueeze(-1).unsqueeze(-1) * S \
                + Kc.transpose(-1, -2) @ ((cl[:, :, :, -1:] - cl).exp().unsqueeze(-1) * U)
        y = torch.cat(ys, dim=-2).permute(0, 3, 2, 1, 4)                           # B,T,M,H,rv
        return y.to(K.dtype), S.to(K.dtype)

    # ---------------- v3 单 token 解码 ----------------
    def invalidate_fused(self):
        self._fused = None

    def _build_fused(self, dev):
        mods = [self.qk, self.vp, self.wp, self.a_lin, self.beta_lin, self.mode_lin, self.gate_lin]
        W = torch.cat([m.weight for m in mods], 0).contiguous()
        b = torch.cat([m.bias if m.bias is not None else torch.zeros(m.out_features, device=W.device, dtype=W.dtype)
                       for m in mods], 0)
        P = self.R // 2
        inv = torch.pow(10000.0, torch.arange(P, device=dev, dtype=torch.float32) * -2 / max(P, 1))
        self._fused = (W.to(dev), b.to(dev), [m.out_features for m in mods], inv)

    def _project_step(self, x_t, position):
        """解码专用：7 个投影合并成 1 次 GEMM，角度缓存。"""
        if self._fused is None or self._fused[0].device != x_t.device:
            self._build_fused(x_t.device)
        W, b, sizes, inv = self._fused
        z = F.linear(x_t, W, b)
        qk_, v_, wp_, a_, beta_, mode_l, gate_ = torch.split(z, sizes, dim=-1)
        B = x_t.shape[0]
        M, rv = self.M, self.rv
        qk = qk_.view(B, 1, 2, self.H, self.R)
        q = qk[:, :, 0]
        v = v_.view(B, 1, self.H, M, rv) if getattr(self.cfg, "per_mode_v", True) \
            else v_.view(B, 1, self.H, rv).unsqueeze(3).expand(-1, -1, -1, M, -1)
        write = wp_.view(B, 1, self.H, M, self.R)
        log_a = -F.softplus(a_.view(B, 1, self.H, M) + self.decay_bias)
        beta = torch.sigmoid(beta_.view(B, 1, self.H, M) + self.beta_bias)
        out_gate = torch.sigmoid(gate_)
        ang = float(position) * inv
        phi = ang.view(1, 1, -1).to(x_t.dtype) if (self.cfg.use_rope or self.cfg.use_phase) else None
        if self.log_temp is not None:
            q = q * torch.exp(self.log_temp)
        if self.cfg.use_rope and phi is not None:
            q = _rotate_pairs(q, phi[:, :, None, :])
        return dict(q=q, k=write, v=v, log_a=log_a, beta=beta, mode_logits=mode_l,
                    out_gate=out_gate, phi=phi)

    def step(self, x_t, state=None, position=0):
        """单 token 解码（与 RKMv3.step 前向一致，融合同 7 个投影）。"""
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(1)
        if x_t.ndim != 3 or x_t.shape[1] != 1:
            raise ValueError(f"step 需要 (B,1,D) 或 (B,D)，收到 {tuple(x_t.shape)}")
        if int(getattr(self.cfg, "conv_k", 0) or 0) > 1 or getattr(self.cfg, "swiglu_readout", False):
            P = self._project(x_t, int(position))
        else:
            P = self._project_step(x_t, position)
        q = P["q"][:, 0]                       # B,H,R
        K = P["k"][:, 0]                       # B,H,M,R
        V = P["v"][:, 0]                       # B,H,M,rv
        a = P["log_a"][:, 0].exp()             # B,H,M
        beta = P["beta"][:, 0]                 # B,H,M
        B = x_t.shape[0]
        if self._delta_active:
            gamma = self._gamma().view(1, self.H, self.M, 1).float()
        else:
            gamma = None
        k_t = F.normalize(K.float(), dim=-1)
        S = state.float() if state is not None else x_t.new_zeros(B, self.H, self.M, self.R, self.rv)
        S = S.float()
        p = torch.einsum("bhmr,bhmrv->bhmv", k_t, S)
        u = V.float() - (gamma * a.unsqueeze(-1) * p if gamma is not None else 0.0)
        S = a.unsqueeze(-1).unsqueeze(-1) * S + beta.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bhmr,bhmv->bhmrv", k_t, u)
        y = torch.einsum("bhr,bhmrv->bmhv", q.float(), S).unsqueeze(1)             # B,1,M,H,rv
        if self.cfg.use_phase and P["phi"] is not None:
            y = _rotate_pairs(y, P["phi"][:, :, None, None, :])
        out = self._readout(y, P["mode_logits"][:, :1], P["out_gate"][:, :1])
        self.last_aux_loss = self._aux(P["k"], P["mode_logits"])
        return out, S.to(K.dtype)


class RKM3FastConfig(RKM3Config):
    pass
