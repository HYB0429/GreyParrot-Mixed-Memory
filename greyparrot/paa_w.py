# -*- coding: utf-8 -*-
"""PAA-W（Windowed PAA）：固定精确局部窗口 + 固定压缩码窗口。

跨度 S=W+C：每个 query 只读最近 C 个压缩码 K/V 和最近 W 个原始精确 K/V。
更早历史交给 RKM 或其他背景层；C 覆盖全部历史时与 PAA 精确分支一致。
环形码状态容量固定，不随总上下文 T 增长。
"""
from __future__ import annotations

from types import SimpleNamespace
import torch

from .paa import PAALookupFusion, PAATableConfig


class PAAW(PAALookupFusion):
    """PAA-W。cfg.window 是局部精确窗口 W，code_window 是压缩码窗口 C。"""

    def __init__(self, cfg: PAATableConfig, code_window: int = 512, chunk: int = 256):
        super().__init__(cfg)
        self.C = max(0, int(code_window))
        self.chunk = max(1, int(chunk))
        W = self.cfg.window
        self.Wcap = max(1, W - 1)
        # Ccap >= C 且大于一次转移的原始槽数，保证环形码索引不碰撞。
        self.Ccap = max(1, self.C, self.Wcap)

    def _encode_all(self, k, v):
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = err > self.cfg.fallback_threshold
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst
        return kidx, kw, vidx, vw, kst_n, vst, exact, err

    def forward(self, x, state=None, return_state=False, position_offset: int = 0):
        if state is not None:
            outs, st = [], state
            for t in range(x.shape[1]):
                o, st = self.step(x[:, t:t + 1], st)
                outs.append(o)
            out = torch.cat(outs, 1) if outs else x.new_zeros(x.shape[0], 0, x.shape[2])
            return (out, st) if return_state else out

        B, T, d = x.shape
        H, W, C = self.H, self.cfg.window, self.C
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, -1)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, vidx, vw, kst_n, vst, exact, err = self._encode_all(k, v)
        kc_all = kst_n.permute(0, 2, 1, 3).contiguous()
        vc_all = vst.permute(0, 2, 1, 3).contiguous()
        kb_all = k.permute(0, 2, 1, 3).contiguous()
        vb_all = v.permute(0, 2, 1, 3).contiguous()
        qb = q.permute(0, 2, 1, 3).contiguous()

        y = torch.empty_like(qb)
        offs_c = torch.arange(C, device=dev) if C > 0 else torch.zeros(0, device=dev, dtype=torch.long)
        offs_w = torch.arange(W, device=dev)
        for c0 in range(0, T, self.chunk):
            c1 = min(T, c0 + self.chunk)
            c = c1 - c0
            qc = qb[:, :, c0:c1]
            p = torch.arange(c0, c1, device=dev)
            logits, vals = [], []
            if C > 0:
                # 码窗口区间 [p-W-C+1, p-W]
                jc = p[:, None] - W - C + 1 + offs_c[None, :]
                jcs = jc.clamp(0, max(0, T - 1))
                lc = torch.einsum('bhcd,bhcnd->bhcn', qc, kc_all[:, :, jcs]).float()
                lc = lc.masked_fill((jc < 0).view(1, 1, c, C), -1.0e4)
                logits.append(lc)
                vals.append(vc_all[:, :, jcs])
            # 精确局部窗口区间 [p-W+1, p]
            jl = p[:, None] - W + 1 + offs_w[None, :]
            jls = jl.clamp(0, max(0, T - 1))
            ll = torch.einsum('bhcd,bhcwd->bhcw', qc, kb_all[:, :, jls]).float()
            if self.cfg.use_rel_pos:
                dist = (p[:, None] - jl).clamp(0, W - 1)
                ll = ll + self.rel_bias[dist].view(1, 1, c, W).float()
            ll = ll.masked_fill((jl < 0).view(1, 1, c, W), -1.0e4)
            logits.append(ll)
            vals.append(vb_all[:, :, jls])
            att = torch.softmax(torch.cat(logits, -1), -1).to(dt)
            nC = C if C > 0 else 0
            yc = torch.einsum('bhcw,bhcwd->bhcd', att[..., nC:], vals[-1])
            if nC > 0:
                yc = yc + torch.einsum('bhcr,bhcrd->bhcd', att[..., :nC], vals[0])
            y[:, :, c0:c1] = yc

        out = self.out(y.permute(0, 2, 1, 3).contiguous().view(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        if not return_state:
            return out
        st = self._state_from_prefill(k, v, kidx, kw, vidx, vw, exact, position_offset)
        return out, st

    def _empty_state_w(self, B, dh, dt, dev, position_offset, T):
        H, Wc, Cc, K = self.H, self.Wcap, self.Ccap, self.cfg.top_k
        return SimpleNamespace(
            rk=torch.zeros(B, H, Wc, dh, device=dev, dtype=dt),
            rv=torch.zeros(B, H, Wc, dh, device=dev, dtype=dt),
            rpos=torch.full((B, H, Wc), -1, dtype=torch.int64, device=dev),
            kidx=torch.zeros(B, H, Cc, K, device=dev, dtype=torch.int16),
            vidx=torch.zeros(B, H, Cc, K, device=dev, dtype=torch.int16),
            kw=torch.zeros(B, H, Cc, K, device=dev, dtype=dt),
            vw=torch.zeros(B, H, Cc, K, device=dev, dtype=dt),
            ce=torch.zeros(B, H, Cc, device=dev, dtype=torch.bool),
            ek=torch.zeros(B, H, Cc, dh, device=dev, dtype=dt),
            ev=torch.zeros(B, H, Cc, dh, device=dev, dtype=dt),
            cpos=torch.full((B, H, Cc), -1, dtype=torch.int64, device=dev),
            next_position=torch.tensor(position_offset + T, device=dev, dtype=torch.int64),
        )

    def _state_from_prefill(self, k, v, kidx, kw, vidx, vw, exact, position_offset):
        B, T, H, dh = k.shape
        W, dev, dt = self.cfg.window, k.device, k.dtype
        st = self._empty_state_w(B, dh, dt, dev, position_offset, T)
        rmin = max(0, T - W + 1)
        js = torch.arange(rmin, T, device=dev, dtype=torch.long)
        if js.numel():
            r = (position_offset + js) % self.Wcap
            st.rpos.index_copy_(2, r, (position_offset + js).view(1, 1, -1).expand(B, H, -1))
            st.rk.index_copy_(2, r, k[:, js].permute(0, 2, 1, 3).contiguous())
            st.rv.index_copy_(2, r, v[:, js].permute(0, 2, 1, 3).contiguous())

        cmin = max(0, T - W - self.C + 1)
        cmax = min(T - 1, T - W)
        js = torch.arange(cmin, cmax + 1, device=dev, dtype=torch.long) if cmax >= cmin else torch.zeros(0, device=dev, dtype=torch.long)
        if js.numel():
            pos = position_offset + js
            r = pos % self.Ccap
            n = js.numel()
            kcb = kidx.permute(0, 2, 1, 3).contiguous()
            vcb = vidx.permute(0, 2, 1, 3).contiguous()
            kwb = kw.permute(0, 2, 1, 3).contiguous()
            vwb = vw.permute(0, 2, 1, 3).contiguous()
            st.cpos.index_copy_(2, r, pos.view(1, 1, -1).expand(B, H, -1))
            st.kidx.index_copy_(2, r, kcb[:, :, js])
            st.vidx.index_copy_(2, r, vcb[:, :, js])
            # autocast 下 _encode 的 softmax 可能保持 fp32；ring  dtype 统一跟随 K/V。
            st.kw.index_copy_(2, r, kwb[:, :, js].to(dt))
            st.vw.index_copy_(2, r, vwb[:, :, js].to(dt))
            st.ce.index_copy_(2, r, exact[:, js].permute(0, 2, 1).bool().contiguous())
            st.ek.index_copy_(2, r, k[:, js].permute(0, 2, 1, 3).contiguous())
            st.ev.index_copy_(2, r, v[:, js].permute(0, 2, 1, 3).contiguous())
        return st

    def step(self, x_t, state=None):
        B = x_t.shape[0]
        H, W, C, dh, K = self.H, self.cfg.window, self.C, self.dh, self.cfg.top_k
        dt = x_t.dtype
        dev = x_t.device
        st = state if state is not None else self._empty_state_w(B, dh, dt, dev, 0, 0)
        # 位置留在 GPU：避免 .item() 同步，并允许 CUDA Graph capture。
        t = st.next_position
        x = x_t.reshape(B, 1, -1)
        qkv = self.qkv(x).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # 读压缩码窗口（ring 内有效位置通过 cpos 精确筛选）
        kc = self._decode(st.kidx, st.kw)
        vc = self._decode(st.vidx, st.vw)
        kc = torch.where(st.ce.unsqueeze(-1), st.ek, kc)
        vc = torch.where(st.ce.unsqueeze(-1), st.ev, vc)
        if self.cfg.internal_norm:
            kc = self._norm(kc)
        lc = torch.einsum('bhd,bhnd->bhn', q, kc).float()
        cmin = t - W - C + 1
        cmax = t - W
        cmask = (st.cpos >= 0) & (st.cpos >= cmin) & (st.cpos <= cmax) & (C > 0)
        lc = lc.masked_fill(~cmask, -1.0e4)

        # 读原始 ring 中属于当前局部窗口的位置（不含即将读的当前 token）
        lr = torch.einsum('bhd,bhnd->bhn', q, st.rk).float()
        raw_min = t - W + 1
        raw_max = t - 1
        rmask = (st.rpos >= 0) & (st.rpos >= raw_min) & (st.rpos <= raw_max)
        if self.cfg.use_rel_pos:
            dist = (t - st.rpos).clamp(0, W - 1)
            lr = lr + self.rel_bias[dist]
        lr = lr.masked_fill(~rmask, -1.0e4)

        lcur = torch.einsum('bhd,bhd->bh', q, k).float()
        if self.cfg.use_rel_pos:
            lcur = lcur + self.rel_bias[0]
        lcur = lcur.unsqueeze(-1)
        logits = torch.cat([lc, lr, lcur], -1)
        att = torch.softmax(logits, -1).to(dt)
        vals = torch.cat([vc, st.rv, v.unsqueeze(2)], 2)
        y = (att.unsqueeze(-1) * vals).sum(2).unsqueeze(1)
        out = self.out(y.reshape(B, 1, -1))

        # 每步只有一个逐出位置 t-W+1；它与当前写入位置在 raw ring 中同槽。
        # 只编码该槽，不再扫描/编码整个 W 窗口，也不做 host 侧 bool(evict.any()) 同步。
        ri = (t % self.Wcap).reshape(1)
        evict_pos = t - W + 1
        if C > 0:
            k_old = st.rk.index_select(2, ri).squeeze(2)
            v_old = st.rv.index_select(2, ri).squeeze(2)
            ki_n, kw_n, vi_n, vw_n, _, _, ce_n, _ = self._encode_all(k_old, v_old)
            ci = (evict_pos.clamp_min(0) % self.Ccap).reshape(1)
            valid = (st.rpos.index_select(2, ri) == evict_pos) & (evict_pos >= 0)

            def update_code(name, newv):
                field = getattr(st, name)
                newv = newv.to(field.dtype)
                old = field.index_select(2, ci)
                mask = valid.view(B, H, 1, *([1] * (newv.ndim - 3)))
                field.index_copy_(2, ci, torch.where(mask, newv, old))

            update_code('cpos', st.rpos.index_select(2, ri))
            update_code('kidx', ki_n.unsqueeze(2))
            update_code('vidx', vi_n.unsqueeze(2))
            update_code('kw', kw_n.unsqueeze(2))
            update_code('vw', vw_n.unsqueeze(2))
            update_code('ce', ce_n.bool().unsqueeze(2))
            update_code('ek', k_old.unsqueeze(2))
            update_code('ev', v_old.unsqueeze(2))

        # 当前 token 覆盖已逐出的 raw 槽；前期无效 eviction 不会写入 code ring。
        st.rk.index_copy_(2, ri, k.unsqueeze(2))
        st.rv.index_copy_(2, ri, v.unsqueeze(2))
        st.rpos.index_copy_(2, ri, t.view(1, 1, 1).expand(B, H, 1))
        # 原地推进，保证 CUDA Graph replay 读取同一张量并逐步累加。
        st.next_position.add_(1)
        self.last_aux_loss = None
        return out, st


    def prefill_fused(self, x, position_offset: int = 0, return_state: bool = False, **kw):
        """Triton 融合 prefill（整段推理接口）。"""
        from .paa_w_fused import prefill_paa_w_fused
        return prefill_paa_w_fused(self, x, position_offset=position_offset, return_state=return_state, **kw)

    def prefill_stream(self, x, position_offset: int = 0, segment_len: int = 16384, return_state: bool = False, **kw):
        """重叠窗口流式 prefill；内存不随全长膨胀，数学与整段一致。"""
        from .paa_w_fused import prefill_paa_w_stream
        return prefill_paa_w_stream(self, x, position_offset=position_offset, segment_len=segment_len,
                                    return_state=return_state, **kw)


def state_tensor_bytes(st) -> int:
    """state 当前物理 tensor 总字节（含 ring 预分配，不含 Python 对象开销）。"""
    total = 0
    for v in vars(st).values():
        if torch.is_tensor(v):
            total += v.numel() * v.element_size()
    return total


PAALookupFusionW = PAAW
