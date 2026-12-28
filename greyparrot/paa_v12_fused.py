# -*- coding: utf-8 -*-
"""PAA 1.2 算子融合 alpha（Triton）：精确 prefill 推理读出 + 固定候选 decode 读出。

- prefill：在线 softmax 融合历史码与精确局部窗口，不物化 T×T logits/att。
  本模块只提供推理前向（no_grad），训练 fwd+bwd 仍用 paa_v12.py 的 C256 路径。
- decode：不改动 top-m 槽位选择、Mx 候选预算或候选索引；只融合候选 K/V 重建与读出，
  因此便于先证明数值等价，再评估 kernel 加速。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .paa_v12 import PAALookupFusionV12, PAA12CandidateGraph


@triton.jit
def _paa12_prefill_exact_kernel(
    q_ptr, kh_ptr, vh_ptr, kl_ptr, vl_ptr, rb_ptr, y_ptr, l_ptr,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
    BDH: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, TF32: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    bh = pid_bh
    h = pid_bh % H
    q0 = pid_m * BM
    q_idx = q0 + tl.arange(0, BM)
    d_idx = tl.arange(0, BDH)
    qmask = q_idx < T
    dmask = d_idx < D

    q_ptrs = q_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :]
    q = tl.load(q_ptrs, mask=qmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)

    m_i = tl.full((BM,), -float('inf'), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BDH), tl.float32)

    # 历史压缩码：j <= q-W，相对位置偏置为 0（与 PAA 1.0/1.1 相同）。
    old_end = tl.maximum(0, tl.minimum(T - W, q0 + BM - W))
    for start in range(0, old_end, BK):
        j = start + tl.arange(0, BK)
        kmask = j < T
        k = tl.load(kh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        logits = tl.dot(q, tl.trans(k), allow_tf32=TF32)
        valid = (j[None, :] <= q_idx[:, None] - W) & qmask[:, None] & kmask[None, :]
        logits = tl.where(valid, logits, -float('inf'))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(logits - m_safe[:, None])
        v = tl.load(vh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=TF32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_safe

    # 精确窗口：j in (q-W, q]，使用原始 K/V 与 rel_bias[dist]。
    local_start = tl.maximum(0, q0 - W + 1)
    local_end = tl.minimum(T, q0 + BM)
    for start in range(local_start, local_end, BK):
        j = start + tl.arange(0, BK)
        kmask = (j >= 0) & (j < T)
        k = tl.load(kl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        logits = tl.dot(q, tl.trans(k), allow_tf32=TF32)
        valid = (j[None, :] <= q_idx[:, None]) & (j[None, :] > q_idx[:, None] - W) & qmask[:, None] & kmask[None, :]
        dist = tl.minimum(tl.maximum(q_idx[:, None] - j[None, :], 0), W - 1)
        rb = tl.load(rb_ptr + dist, mask=valid, other=0.0)
        logits = tl.where(valid, logits + rb, -float('inf'))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(logits - m_safe[:, None])
        v = tl.load(vl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=TF32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_safe

    y = acc / tl.maximum(l_i, 1e-20)[:, None]
    y_ptrs = y_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :]
    tl.store(y_ptrs, y, mask=qmask[:, None] & dmask[None, :])
    tl.store(l_ptr + bh * T + q_idx, m_i + tl.log(tl.maximum(l_i, 1e-20)), mask=qmask)


@torch.no_grad()
def prefill_exact_fused(mix: PAALookupFusionV12, x: torch.Tensor, return_state: bool = False,
                        position_offset: int = 0, BM: int = 32, BK: int = 32, tf32: bool = False):
    """完整模块推理 prefill（qkv + 编码 + 融合读出 + out），与精确模式同数学。"""
    if not x.is_cuda:
        raise ValueError('fused prefill 仅在 CUDA 上运行')
    B, T, d = x.shape
    H, dh, cfg = mix.H, mix.dh, mix.cfg
    qkv = mix.qkv(x).view(B, T, 3, H, dh)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    kidx, kw, krec, kerr, vidx, vw, vrec, verr = mix._encode(k, v)
    err = kerr + verr
    exact = err > cfg.fallback_threshold
    kst = torch.where(exact.unsqueeze(-1), k, krec)
    vst = torch.where(exact.unsqueeze(-1), v, vrec)
    kst_n = mix._norm(kst) if cfg.internal_norm else kst

    # V100 sm70 不支持 Triton 的 bf16 PTX 转换；统一 fp32 指针进 kernel，最后转回 q dtype。
    dt = torch.float32
    qbh = q.to(dt).permute(0, 2, 1, 3).contiguous()
    khbh = kst_n.to(dt).permute(0, 2, 1, 3).contiguous()
    vhbh = vst.to(dt).permute(0, 2, 1, 3).contiguous()
    klbh = k.to(dt).permute(0, 2, 1, 3).contiguous()
    vlbh = v.to(dt).permute(0, 2, 1, 3).contiguous()
    rb = mix.rel_bias if cfg.use_rel_pos else torch.zeros(cfg.window, device=x.device, dtype=torch.float32)
    rb = rb.contiguous()

    BDH = triton.next_power_of_2(dh)
    y = torch.empty_like(qbh, dtype=torch.float32)
    lse = torch.empty((B, H, T), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(T, BM), B * H)
    _paa12_prefill_exact_kernel[grid](qbh, khbh, vhbh, klbh, vlbh, rb, y, lse,
                                     T=T, H=H, D=dh, W=cfg.window, BDH=BDH, BM=BM, BK=BK, TF32=tf32,
                                     num_warps=4, num_stages=2)
    y = y.permute(0, 2, 1, 3).contiguous().view(B, T, d).to(q.dtype)
    out = mix.out(y)
    mix.last_aux_loss = cfg.recon_weight * err.mean()
    if not return_state:
        return out
    st = mix._build_prefill_state(k, v, kidx, kw, krec, kerr, vidx, vw, vrec, verr, position_offset)
    return out, st


@triton.jit
def _paa12_decode_fused_kernel(
    q_ptr, topo_ptr, ok_ptr, kidx_ptr, kw_ptr, vidx_ptr, vw_ptr, basis_ptr,
    win_k_ptr, win_v_ptr, cur_k_ptr, cur_v_ptr, rb_ptr, y_ptr,
    H: tl.constexpr, D: tl.constexpr, S: tl.constexpr, K: tl.constexpr,
    Nmax: tl.constexpr, Mx: tl.constexpr, W: tl.constexpr, BW: tl.constexpr,
    BMc: tl.constexpr, BDH: tl.constexpr, INTERNAL_NORM: tl.constexpr,
):
    pid = tl.program_id(0)  # pid = b*H + h
    h = pid % H
    d_idx = tl.arange(0, BDH)
    dmask = d_idx < D
    q = tl.load(q_ptr + pid * D + d_idx, mask=dmask, other=0.0)

    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros((BDH,), tl.float32)

    for start in range(0, Mx, BMc):
        lane = tl.arange(0, BMc)
        row = start + lane
        rmask = row < Mx
        ok = tl.load(ok_ptr + pid * Mx + row, mask=rmask, other=0) != 0
        topo = tl.load(topo_ptr + pid * Mx + row, mask=rmask, other=0).to(tl.int64)
        krec = tl.zeros((BMc, BDH), tl.float32)
        vrec = tl.zeros((BMc, BDH), tl.float32)
        for l in tl.static_range(K):
            ki = tl.load(kidx_ptr + pid * Nmax * K + topo * K + l, mask=rmask, other=0).to(tl.int64)
            vi = tl.load(vidx_ptr + pid * Nmax * K + topo * K + l, mask=rmask, other=0).to(tl.int64)
            kw = tl.load(kw_ptr + pid * Nmax * K + topo * K + l, mask=rmask, other=0.0)
            vw = tl.load(vw_ptr + pid * Nmax * K + topo * K + l, mask=rmask, other=0.0)
            kb = tl.load(basis_ptr + h * S * D + ki[:, None] * D + d_idx[None, :],
                         mask=ok[:, None] & dmask[None, :], other=0.0)
            vb = tl.load(basis_ptr + h * S * D + vi[:, None] * D + d_idx[None, :],
                         mask=ok[:, None] & dmask[None, :], other=0.0)
            krec += kw[:, None] * kb
            vrec += vw[:, None] * vb
        if INTERNAL_NORM:
            norm = tl.sqrt(tl.sum(krec * krec, axis=1) + 1e-12)
            krec = krec / norm[:, None]
        logits = tl.sum(krec * q[None, :], axis=1)
        logits = tl.where(ok, logits, -float('inf'))
        m_new = tl.maximum(m_i, tl.max(logits, axis=0))
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(logits - m_safe)
        acc = acc * alpha + tl.sum(p[:, None] * vrec, axis=0)
        l_i = l_i * alpha + tl.sum(p)
        m_i = m_safe

    # 精确窗口（W-1 个槽位）。
    bw = tl.arange(0, BW)
    bmask = bw < W - 1
    kw = tl.load(win_k_ptr + pid * (W - 1) * D + bw[:, None] * D + d_idx[None, :],
                 mask=bmask[:, None] & dmask[None, :], other=0.0)
    lw = tl.sum(kw * q[None, :], axis=1)
    rb = tl.load(rb_ptr + (W - 1 - bw), mask=bmask, other=0.0)
    logits_w = tl.where(bmask, lw + rb, -float('inf'))
    m_new = tl.maximum(m_i, tl.max(logits_w, axis=0))
    m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
    alpha = tl.exp(m_i - m_safe)
    p = tl.exp(logits_w - m_safe)
    vw = tl.load(win_v_ptr + pid * (W - 1) * D + bw[:, None] * D + d_idx[None, :],
                 mask=bmask[:, None] & dmask[None, :], other=0.0)
    acc = acc * alpha + tl.sum(p[:, None] * vw, axis=0)
    l_i = l_i * alpha + tl.sum(p)
    m_i = m_safe

    # 当前 token。
    ck = tl.load(cur_k_ptr + pid * D + d_idx, mask=dmask, other=0.0)
    cv = tl.load(cur_v_ptr + pid * D + d_idx, mask=dmask, other=0.0)
    lc = tl.sum(ck * q, axis=0) + tl.load(rb_ptr)
    m_new = tl.maximum(m_i, lc)
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(lc - m_new)
    acc = acc * alpha + p * cv
    l_i = l_i * alpha + p

    y = acc / tl.maximum(l_i, 1e-20)
    tl.store(y_ptr + pid * D + d_idx, y, mask=dmask)


class PAA12FusedCandidateGraph(PAA12CandidateGraph):
    """与 PAA12CandidateGraph 候选预算完全一致，仅把候选重建与读出换成融合 kernel。"""

    def __init__(self, *args, decode_BMc: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        self.decode_BMc = int(decode_BMc)

    def _readout_fused(self, q, k, v):
        mix, H, dh = self.mix, self.mix.H, self.mix.dh
        W, K, S, B, Nmax, Mx = mix.cfg.window, mix.cfg.top_k, mix.cfg.basis_slots, self.B, self.Nmax, self.Mx
        sc = torch.einsum('bhd,hsd->bhs', q.float(), self.basis_h)
        m = min(self.top_m, S)
        topm = sc.topk(m, dim=-1).indices
        B1 = torch.zeros(B, H, S, device=q.device, dtype=torch.float32)
        B1.scatter_(-1, topm, 1.0)
        hit = torch.zeros(B, H, Nmax, dtype=torch.bool, device=q.device)
        for l in range(K):
            hit |= torch.gather(B1, 2, self.kidx[:, :, :, l].long()) > 0
        valid_n = self.arN < (self.n + 1)
        valid = hit & valid_n
        hit_cnt = valid.sum(-1)
        self.last_dropped.copy_((hit_cnt - torch.clamp(hit_cnt, max=Mx)).to(torch.int64))
        topo = torch.topk(valid.to(torch.int32), k=Mx, dim=-1).indices
        ok = torch.gather(valid.to(torch.int32), -1, topo).bool().to(torch.int32)

        qf = q.to(self.basis_h.dtype).contiguous()
        kidx = self.kidx.contiguous(); kwgt = self.kwgt.contiguous()
        vidx = self.vidx.contiguous(); vwgt = self.vwgt.contiguous()
        basis = self.basis_h.contiguous()
        y = torch.empty((B, H, dh), device=q.device, dtype=basis.dtype)
        rb = mix.rel_bias.float().contiguous()
        BDH = triton.next_power_of_2(dh)
        BW = triton.next_power_of_2(max(1, W - 1))
        BMc = triton.next_power_of_2(self.decode_BMc)
        _paa12_decode_fused_kernel[(B * H,)](
            qf, topo.contiguous(), ok, kidx, kwgt, vidx, vwgt, basis,
            self.kw.contiguous(), self.vw.contiguous(), k.contiguous(), v.contiguous(), rb, y,
            H=H, D=dh, S=S, K=K, Nmax=Nmax, Mx=Mx, W=W, BW=BW, BMc=BMc, BDH=BDH,
            INTERNAL_NORM=bool(mix.cfg.internal_norm), num_warps=4, num_stages=2)
        return mix.out(y.to(q.dtype).reshape(B, 1, -1))

    def step(self, x_t):
        mix, H, dh, W = self.mix, self.mix.H, self.mix.dh, self.mix.cfg.window
        B = self.B
        qkv = mix.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = mix._encode(self.pk, self.pv)
        n = self.n
        self.kidx.index_copy_(2, n.view(1), kidx.unsqueeze(2))
        self.kwgt.index_copy_(2, n.view(1), kw.unsqueeze(2))
        self.vidx.index_copy_(2, n.view(1), vidx.unsqueeze(2))
        self.vwgt.index_copy_(2, n.view(1), vw.unsqueeze(2))
        n2 = n + 1
        out = self._readout_fused(q, k, v)

        self.pk.copy_(self.kw[:, :, 0])
        self.pv.copy_(self.vw[:, :, 0])
        if W - 1 > 1:
            self.kw[:, :, :-1].copy_(self.kw[:, :, 1:].clone())
            self.vw[:, :, :-1].copy_(self.vw[:, :, 1:].clone())
        self.kw[:, :, -1].copy_(k)
        self.vw[:, :, -1].copy_(v)
        self.n.copy_(n2)
        self.next_position.add_(1)
        return out


class PAALookupFusionV12Fused(PAALookupFusionV12):
    """为 PAA 1.2 Core 增加显式 prefill_fused 方法；训练路径仍继承 C256 exact。"""

    def prefill_fused(self, x, position_offset: int = 0, return_state: bool = False, **kernel_kwargs):
        return prefill_exact_fused(self, x, position_offset=position_offset,
                                   return_state=return_state, **kernel_kwargs)
