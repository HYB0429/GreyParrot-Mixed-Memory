# -*- coding: utf-8 -*-
"""PAA-W Triton 融合 prefill（推理）：固定 C 码窗口 + 固定 W 精确局部窗口。"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paa_w_fused_kernel(
    q_ptr, kh_ptr, vh_ptr, kl_ptr, vl_ptr, rb_ptr, y_ptr,
    T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    BDH: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    q0 = pid_m * BM
    q_idx = q0 + tl.arange(0, BM)
    d_idx = tl.arange(0, BDH)
    qmask = q_idx < T
    dmask = d_idx < D
    q = tl.load(q_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :],
                mask=qmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)

    m_i = tl.full((BM,), -float('inf'), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BDH), tl.float32)

    # 码窗口覆盖本 query block 可能用到的码位置：[p-W-C+1, p-W]。
    c_start = tl.maximum(0, q0 - W - C + 1)
    c_end = tl.minimum(T, q0 + BM - W)
    for start in range(c_start, c_end, BK):
        j = start + tl.arange(0, BK)
        kmask = (j >= 0) & (j < T)
        k = tl.load(kh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        logits = tl.dot(q, tl.trans(k), allow_tf32=False)
        valid = (j[None, :] >= q_idx[:, None] - W - C + 1) & (j[None, :] <= q_idx[:, None] - W) & qmask[:, None] & kmask[None, :]
        logits = tl.where(valid, logits, -float('inf'))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(logits - m_safe[:, None])
        v = tl.load(vh_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=False)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_safe

    # 精确局部窗口 [p-W+1, p]。
    local_start = tl.maximum(0, q0 - W + 1)
    local_end = tl.minimum(T, q0 + BM)
    for start in range(local_start, local_end, BK):
        j = start + tl.arange(0, BK)
        kmask = (j >= 0) & (j < T)
        k = tl.load(kl_ptr + bh * T * D + j[:, None] * D + d_idx[None, :],
                    mask=kmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        logits = tl.dot(q, tl.trans(k), allow_tf32=False)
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
        acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=False)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_safe

    y = acc / tl.maximum(l_i, 1e-20)[:, None]
    tl.store(y_ptr + bh * T * D + q_idx[:, None] * D + d_idx[None, :], y,
             mask=qmask[:, None] & dmask[None, :])


@torch.no_grad()
def prefill_paa_w_fused(mix, x, return_state: bool = False, position_offset: int = 0,
                        BM: int = 32, BK: int = 32):
    B, T, d = x.shape
    H, dh, cfg = mix.H, mix.dh, mix.cfg
    qkv = mix.qkv(x).view(B, T, 3, H, dh)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    kidx, kw, vidx, vw, kst_n, vst, exact, err = mix._encode_all(k, v)
    # sm70 的 Triton bf16 指令限制：kernel 指针统一 fp32，输出再转回 q dtype。
    qbh = q.float().permute(0, 2, 1, 3).contiguous()
    khb = kst_n.float().permute(0, 2, 1, 3).contiguous()
    vhb = vst.float().permute(0, 2, 1, 3).contiguous()
    klb = k.float().permute(0, 2, 1, 3).contiguous()
    vlb = v.float().permute(0, 2, 1, 3).contiguous()
    rb = (mix.rel_bias.float() if cfg.use_rel_pos else torch.zeros(cfg.window, device=x.device, dtype=torch.float32)).contiguous()
    y = torch.empty((B, H, T, dh), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(T, BM), B * H)
    _paa_w_fused_kernel[grid](qbh, khb, vhb, klb, vlb, rb, y,
        T=T, H=H, D=dh, W=cfg.window, C=mix.C, BDH=triton.next_power_of_2(dh), BM=BM, BK=BK,
        num_warps=4, num_stages=2)
    y = y.permute(0, 2, 1, 3).contiguous().view(B, T, d).to(q.dtype)
    out = mix.out(y)
    mix.last_aux_loss = cfg.recon_weight * err.mean()
    if not return_state:
        return out
    st = mix._state_from_prefill(k, v, kidx, kw, vidx, vw, exact, position_offset)
    return out, st


@torch.no_grad()
def prefill_paa_w_stream(mix, x, position_offset: int = 0, segment_len: int = 16384,
                         return_state: bool = False, BM: int = 32, BK: int = 32):
    """重叠窗口流式 prefill：数学与整段 forward 一致，内存只随 segment_len 增长。"""
    B, T, d = x.shape
    ctx = mix.C + mix.cfg.window
    out = None
    last_s0 = 0
    for new0 in range(0, T, segment_len):
        new1 = min(T, new0 + segment_len)
        s0 = max(0, new0 - ctx)
        last_s0 = s0
        y_seg = prefill_paa_w_fused(mix, x[:, s0:new1], BM=BM, BK=BK)
        part = y_seg[:, new0 - s0:new1 - s0]
        if out is None:
            out = torch.empty(B, T, d, device=x.device, dtype=part.dtype)
        out[:, new0:new1] = part
        del y_seg, part
    if not return_state:
        return out
    # 用最后一个覆盖窗口重建固定 ring state（只多算最后一小段）。
    s1 = T
    s0 = max(0, T - ctx - segment_len) if T > segment_len else 0
    # 取最后 segment_len 个新位置及其前 ctx 上下文即可
    new0_last = max(0, T - segment_len)
    s0 = max(0, new0_last - ctx)
    _, st = prefill_paa_w_fused(mix, x[:, s0:s1], position_offset=position_offset + s0,
                                return_state=True, BM=BM, BK=BK)
    st.next_position = torch.tensor(position_offset + T, device=x.device, dtype=torch.int64)
    return out, st
