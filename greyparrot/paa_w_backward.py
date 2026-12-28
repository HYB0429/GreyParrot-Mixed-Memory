# -*- coding: utf-8 -*-
"""PAA-W 固定窗口读出的 Triton custom backward（训练版）。

历史码严格限制在最近 C 个位置，局部精确窗口为 W；总复杂度 O(T·(W+C))。
不物化 attention 矩阵：前向保存 logsumexp，反向分 dQ 与 dK/dV 两类 kernel 重算 P。
编码（_encode）、K norm、exact 分支等仍由 PyTorch autograd 处理。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _paa12_prefill_train_lse_kernel(
    q_ptr, kh_ptr, vh_ptr, kl_ptr, vl_ptr, rb_ptr, y_ptr, l_ptr,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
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
    old_begin = tl.maximum(0, q0 - W - C + 1)
    old_end = tl.maximum(0, tl.minimum(T - W, q0 + BM - W))
    for start in range(old_begin, old_end, BK):
        j = start + tl.arange(0, BK)
        kmask = j < T
        k = tl.load(kh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        logits = tl.dot(q, tl.trans(k), allow_tf32=TF32)
        valid = ((j[None, :] <= q_idx[:, None] - W) &
                 (j[None, :] >= q_idx[:, None] - W - C + 1) & qmask[:, None] & kmask[None, :])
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




@triton.jit
def _paa12_dq_kernel(
    q_ptr, kh_ptr, vh_ptr, kl_ptr, vl_ptr, rb_ptr, lse_ptr, do_ptr, delta_ptr, dq_ptr,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    BDH: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    bh = pid_bh
    q0 = pid_m * BM
    q_idx = q0 + tl.arange(0, BM)
    d_idx = tl.arange(0, BDH)
    qmask = q_idx < T
    dmask = d_idx < D
    lse = tl.load(lse_ptr + bh * T + q_idx, mask=qmask, other=0.0)
    delta = tl.load(delta_ptr + bh * T + q_idx, mask=qmask, other=0.0)
    do = tl.load(do_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                 mask=qmask[:, None] & dmask[None, :], other=0.0)
    q = tl.load(q_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                mask=qmask[:, None] & dmask[None, :], other=0.0)
    dq = tl.zeros((BM, BDH), tl.float32)

    old_begin = tl.maximum(0, q0 - W - C + 1)
    old_end = tl.maximum(0, tl.minimum(T - W, q0 + BM - W))
    for start in range(old_begin, old_end, BK):
        j = start + tl.arange(0, BK)
        kmask = j < T
        k = tl.load(kh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0)
        logits = tl.dot(q, tl.trans(k), allow_tf32=False)
        valid = ((j[None, :] <= q_idx[:, None] - W) &
                 (j[None, :] >= q_idx[:, None] - W - C + 1) & qmask[:, None] & kmask[None, :])
        p = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        v = tl.load(vh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0)
        dov = tl.dot(do, tl.trans(v), allow_tf32=False)
        ds = p * (dov - delta[:, None])
        dq += tl.dot(ds, k, allow_tf32=False)

    local_start = tl.maximum(0, q0 - W + 1)
    local_end = tl.minimum(T, q0 + BM)
    for start in range(local_start, local_end, BK):
        j = start + tl.arange(0, BK)
        kmask = (j >= 0) & (j < T)
        k = tl.load(kl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0)
        logits = tl.dot(q, tl.trans(k), allow_tf32=False)
        valid = (j[None, :] <= q_idx[:, None]) & (j[None, :] > q_idx[:, None] - W) & qmask[:, None] & kmask[None, :]
        dist = tl.minimum(tl.maximum(q_idx[:, None] - j[None, :], 0), W - 1)
        rb = tl.load(rb_ptr + dist, mask=valid, other=0.0)
        logits = tl.where(valid, logits + rb, -float('inf'))
        p = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        v = tl.load(vl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0)
        dov = tl.dot(do, tl.trans(v), allow_tf32=False)
        ds = p * (dov - delta[:, None])
        dq += tl.dot(ds, k, allow_tf32=False)

    tl.store(dq_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :], dq,
             mask=qmask[:, None] & dmask[None, :])


@triton.jit
def _paa12_dkh_kernel(
    q_ptr, do_ptr, lse_ptr, delta_ptr, kh_ptr, vh_ptr, dkh_ptr, dvh_ptr,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    BDH: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    j0 = tl.program_id(0) * BK
    bh = tl.program_id(1)
    j = j0 + tl.arange(0, BK)
    d_idx = tl.arange(0, BDH)
    jmask = j < T
    dmask = d_idx < D
    k = tl.load(kh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                mask=jmask[:, None] & dmask[None, :], other=0.0)
    v = tl.load(vh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                mask=jmask[:, None] & dmask[None, :], other=0.0)
    dk = tl.zeros((BK, BDH), tl.float32)
    dv = tl.zeros((BK, BDH), tl.float32)

    qs = tl.maximum(0, j0 + W) // BM * BM
    qe = tl.minimum(T, j0 + BK + W + C)
    for q0 in range(qs, qe, BM):
        q_idx = q0 + tl.arange(0, BM)
        qmask = q_idx < T
        lse = tl.load(lse_ptr + bh * T + q_idx, mask=qmask, other=0.0)
        delta = tl.load(delta_ptr + bh * T + q_idx, mask=qmask, other=0.0)
        q = tl.load(q_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                    mask=qmask[:, None] & dmask[None, :], other=0.0)
        do = tl.load(do_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                     mask=qmask[:, None] & dmask[None, :], other=0.0)
        logits = tl.dot(q, tl.trans(k), allow_tf32=False)
        valid = ((j[None, :] <= q_idx[:, None] - W) &
                 (j[None, :] >= q_idx[:, None] - W - C + 1) & qmask[:, None] & jmask[None, :])
        p = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        dov = tl.dot(do, tl.trans(v), allow_tf32=False)
        ds = p * (dov - delta[:, None])
        dk += tl.dot(tl.trans(ds), q, allow_tf32=False)
        dv += tl.dot(tl.trans(p), do, allow_tf32=False)

    tl.store(dkh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :], dk,
             mask=jmask[:, None] & dmask[None, :])
    tl.store(dvh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :], dv,
             mask=jmask[:, None] & dmask[None, :])


@triton.jit
def _paa12_dkl_kernel(
    q_ptr, do_ptr, lse_ptr, delta_ptr, kl_ptr, vl_ptr, rb_ptr, dkl_ptr, dvl_ptr, drb_ptr,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    BDH: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    j0 = tl.program_id(0) * BK
    bh = tl.program_id(1)
    j = j0 + tl.arange(0, BK)
    d_idx = tl.arange(0, BDH)
    jmask = j < T
    dmask = d_idx < D
    k = tl.load(kl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                mask=jmask[:, None] & dmask[None, :], other=0.0)
    v = tl.load(vl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                mask=jmask[:, None] & dmask[None, :], other=0.0)
    dk = tl.zeros((BK, BDH), tl.float32)
    dv = tl.zeros((BK, BDH), tl.float32)

    qs = (j0 // BM) * BM
    qe = tl.minimum(T, j0 + BK + W)
    for q0 in range(qs, qe, BM):
        q_idx = q0 + tl.arange(0, BM)
        qmask = q_idx < T
        lse = tl.load(lse_ptr + bh * T + q_idx, mask=qmask, other=0.0)
        delta = tl.load(delta_ptr + bh * T + q_idx, mask=qmask, other=0.0)
        q = tl.load(q_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                    mask=qmask[:, None] & dmask[None, :], other=0.0)
        do = tl.load(do_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                     mask=qmask[:, None] & dmask[None, :], other=0.0)
        logits = tl.dot(q, tl.trans(k), allow_tf32=False)
        valid = (j[None, :] <= q_idx[:, None]) & (j[None, :] > q_idx[:, None] - W) & qmask[:, None] & jmask[None, :]
        dist = tl.minimum(tl.maximum(q_idx[:, None] - j[None, :], 0), W - 1)
        rb = tl.load(rb_ptr + dist, mask=valid, other=0.0)
        logits = tl.where(valid, logits + rb, -float('inf'))
        p = tl.where(valid, tl.exp(logits - lse[:, None]), 0.0)
        dov = tl.dot(do, tl.trans(v), allow_tf32=False)
        ds = p * (dov - delta[:, None])
        dk += tl.dot(tl.trans(ds), q, allow_tf32=False)
        dv += tl.dot(tl.trans(p), do, allow_tf32=False)
        tl.atomic_add(drb_ptr + dist, ds, mask=valid)

    tl.store(dkl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :], dk,
             mask=jmask[:, None] & dmask[None, :])
    tl.store(dvl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :], dv,
             mask=jmask[:, None] & dmask[None, :])


class _ExactPrefillReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kh, vh, kl, vl, rb, C, BM, BK):
        B, H, T, D = q.shape
        y = torch.empty_like(q)
        lse = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        grid = (triton.cdiv(T, BM), B * H)
        _paa12_prefill_train_lse_kernel[grid](q, kh, vh, kl, vl, rb, y, lse,
            T=T, H=H, D=D, W=rb.numel(), C=C, BDH=triton.next_power_of_2(D), BM=BM, BK=BK, TF32=False,
            num_warps=4, num_stages=2)
        ctx.save_for_backward(q, kh, vh, kl, vl, rb, y, lse)
        ctx.C, ctx.BM, ctx.BK = C, BM, BK
        return y

    @staticmethod
    def backward(ctx, grad_y):
        q, kh, vh, kl, vl, rb, y, lse = ctx.saved_tensors
        B, H, T, D = q.shape
        C, BM, BK = ctx.C, ctx.BM, ctx.BK
        BDH = triton.next_power_of_2(D)
        do = grad_y.contiguous()
        delta = (do * y).sum(-1).contiguous()
        dq = torch.zeros_like(q)
        dkh = torch.zeros_like(kh); dvh = torch.zeros_like(vh)
        dkl = torch.zeros_like(kl); dvl = torch.zeros_like(vl)
        drb = torch.zeros_like(rb)

        grid_q = (triton.cdiv(T, BM), B * H)
        _paa12_dq_kernel[grid_q](q, kh, vh, kl, vl, rb, lse, do, delta, dq,
            T=T, H=H, D=D, W=rb.numel(), C=C, BDH=BDH, BM=BM, BK=BK, num_warps=4, num_stages=2)

        grid_k = (triton.cdiv(T, BK), B * H)
        _paa12_dkh_kernel[grid_k](q, do, lse, delta, kh, vh, dkh, dvh,
            T=T, H=H, D=D, W=rb.numel(), C=C, BDH=BDH, BM=BM, BK=BK, num_warps=4, num_stages=2)
        _paa12_dkl_kernel[grid_k](q, do, lse, delta, kl, vl, rb, dkl, dvl, drb,
            T=T, H=H, D=D, W=rb.numel(), C=C, BDH=BDH, BM=BM, BK=BK, num_warps=4, num_stages=2)
        return dq, dkh, dvh, dkl, dvl, drb, None, None, None


def prefill_paa_w_fused_train(mix, x, BM: int = 32, BK: int = 32, return_state: bool = False,
                              position_offset: int = 0):
    """PAA-W O(T*(W+C)) 训练前向/custom backward；readout 不物化 T×T。"""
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
    rb = mix.rel_bias if cfg.use_rel_pos else torch.zeros(cfg.window, device=x.device, dtype=torch.float32)

    # 全部转换到 fp32 连续布局再进 custom Function，autograd 会自动把梯度传回原 dtype。
    y = _ExactPrefillReadoutFn.apply(
        q.float().permute(0, 2, 1, 3).contiguous(),
        kst_n.float().permute(0, 2, 1, 3).contiguous(),
        vst.float().permute(0, 2, 1, 3).contiguous(),
        k.float().permute(0, 2, 1, 3).contiguous(),
        v.float().permute(0, 2, 1, 3).contiguous(),
        rb.float().contiguous(), mix.C, BM, BK)
    out = mix.out(y.permute(0, 2, 1, 3).contiguous().view(B, T, d).to(q.dtype))
    mix.last_aux_loss = cfg.recon_weight * err.mean()
    if not return_state:
        return out
    st = mix._state_from_prefill(k, v, kidx, kw, vidx, vw, exact, position_offset)
    return out, st


from .paa_w import PAAW


class PAAWTrainFused(PAAW):
    """默认 forward 保留参考路径；forward_fused_train 显式启用融合训练。"""

    def forward_fused_train(self, x, BM: int = 32, BK: int = 32, return_state: bool = False,
                            position_offset: int = 0):
        return prefill_paa_w_fused_train(self, x, BM=BM, BK=BK, return_state=return_state,
                                        position_offset=position_offset)
