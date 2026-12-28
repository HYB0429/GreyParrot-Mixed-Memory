# -*- coding: utf-8 -*-
"""PAA 亚平方地标近似原型：O(T^(1+alpha)) 读出预算，0<=alpha<=1。

m_exp = 1 + alpha。alpha=0 为 O(T) 单地标，alpha=1 为 O(T^2) 精确端点。
这是确定性的分块均值近似，不声称保持 needle／任意精确检索。
"""
from __future__ import annotations

import math
import torch


@torch.no_grad()
def prefill_landmark(mix, x, alpha: float = 0.5, query_chunk: int = 256, return_state: bool = False):
    """推理用分块地标近似。完整模块包含 qkv、编码、读出与 out。"""
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError('alpha 需在 [0,1]；对应 m_exp=1+alpha')
    alpha = float(alpha)
    B, T, d = x.shape
    H, dh, cfg = mix.H, mix.dh, mix.cfg
    W = cfg.window
    qkv = mix.qkv(x).view(B, T, 3, H, dh)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    kidx, kw, krec, kerr, vidx, vw, vrec, verr = mix._encode(k, v)
    err = kerr + verr
    exact = err > cfg.fallback_threshold
    kst = torch.where(exact.unsqueeze(-1), k, krec)
    vst = torch.where(exact.unsqueeze(-1), v, vrec)
    kst_n = mix._norm(kst) if cfg.internal_norm else kst

    n_old = max(0, T - W)
    n_land = min(n_old, max(1, int(round(T ** alpha)))) if n_old > 0 else 0
    khb = kst_n.permute(0, 2, 1, 3).contiguous()   # B,H,T,D
    vhb = vst.permute(0, 2, 1, 3).contiguous()
    kbh = k.permute(0, 2, 1, 3).contiguous()
    vbh = v.permute(0, 2, 1, 3).contiguous()
    qb = q.permute(0, 2, 1, 3).contiguous()

    if n_land > 0:
        idx = torch.arange(n_land + 1, device=x.device, dtype=torch.long)
        edges = (idx * n_old) // n_land
        km, vm, logc, bend = [], [], [], []
        for l in range(n_land):
            b0 = int(edges[l].item()); b1 = int(edges[l + 1].item())
            km.append(khb[:, :, b0:b1].mean(dim=2))
            vm.append(vhb[:, :, b0:b1].mean(dim=2))
            logc.append(math.log(max(1, b1 - b0)))
            bend.append(b1)
        kland = torch.stack(km, dim=2)              # B,H,R,D
        vland = torch.stack(vm, dim=2)
        logc = torch.tensor(logc, device=x.device, dtype=torch.float32)
        block_end = torch.tensor(bend, device=x.device, dtype=torch.long)
    else:
        kland = khb.new_zeros(B, H, 0, dh)
        vland = vhb.new_zeros(B, H, 0, dh)
        logc = torch.zeros(0, device=x.device)
        block_end = torch.zeros(0, device=x.device, dtype=torch.long)

    y = torch.empty_like(qb)
    C = max(1, int(query_chunk))
    offs = torch.arange(W, device=x.device)
    for c0 in range(0, T, C):
        c1 = min(T, c0 + C)
        qc = qb[:, :, c0:c1]
        p = torch.arange(c0, c1, device=x.device)
        # 地标块只有在全部 token 都满足 j<=p-W 时才纳入。
        la = torch.einsum('bhcd,bhrd->bhcr', qc, kland).float()
        la = la + logc.view(1, 1, 1, -1)
        valid_a = block_end.view(1, 1, -1) <= (p - W + 1).view(1, -1, 1)
        la = la.masked_fill(~valid_a, float('-inf'))

        # 精确局部窗口：最近 W 个位置（含当前 token）。
        jw = p[:, None] - W + 1 + offs[None, :]
        relok = jw >= 0
        jw_safe = jw.clamp_min(0)
        kb_loc = kbh[:, :, jw_safe]                # B,H,c,W,D
        ll = torch.einsum('bhcd,bhcwd->bhcw', qc, kb_loc).float()
        if cfg.use_rel_pos:
            dist = (p[:, None] - jw).clamp(0, W - 1)
            ll = ll + mix.rel_bias[dist].view(1, 1, c1 - c0, W).float()
        ll = ll.masked_fill(~relok.view(1, 1, c1 - c0, W), float('-inf'))

        m = torch.maximum(la.amax(-1), ll.amax(-1)) if n_land > 0 else ll.amax(-1)
        pa = torch.exp(la - m.unsqueeze(-1))
        pb = torch.exp(ll - m.unsqueeze(-1))
        den = pa.sum(-1) + pb.sum(-1)
        ya = torch.einsum('bhcr,bhrd->bhcd', pa, vland)
        vl_loc = vbh[:, :, jw_safe]
        yb = torch.einsum('bhcw,bhcwd->bhcd', pb, vl_loc)
        y[:, :, c0:c1] = (ya + yb) / den.clamp_min(1e-20).unsqueeze(-1)

    out = mix.out(y.permute(0, 2, 1, 3).contiguous().view(B, T, d))
    mix.last_aux_loss = cfg.recon_weight * err.mean()
    if not return_state:
        return out
    st = mix._build_prefill_state(k, v, kidx, kw, krec, kerr, vidx, vw, vrec, verr, 0)
    return out, st
