# -*- coding: utf-8 -*-
"""PAA 1.2 Core alpha（2026-12-28）。

范围：
- 不改变 PAA 1.1 默认数学；训练默认 chunk=256，推理 prefill 默认 chunk=512。
- 精确 prefill 支持 return_state，正式支持 prefill -> step 连续解码。
- state 记录绝对位置元数据；跨段 prefill 在非连续/变长形状下走 reference step 路径，保证正确。
- 保留继承来的 step_sparse 作为显式稀疏路径；sparse prefill 不在本 Core alpha 冒充生产加速。
- PAA12CandidateGraph 是显式候选预算的静态图 decode，记录候选丢弃数，支持从正式 prefill state 初始化。
"""
from __future__ import annotations

import torch

from .paa import PAALookupFusion, PAATableConfig
from .paa_v11 import PAALookupFusionV11Decode


class PAALookupFusionV12(PAALookupFusionV11Decode):
    """PAA 1.2 Core alpha。加载 PAA 1.1 state_dict 完全兼容。"""

    def __init__(self, cfg: PAATableConfig, train_chunk: int = 256,
                 prefill_chunk: int = 512, top_m: int = 16):
        super().__init__(cfg, chunk=train_chunk, top_m=top_m)
        self.train_chunk = int(train_chunk)
        self.prefill_chunk = int(prefill_chunk)
        # 兼容继承类里读取该字段的代码；forward 每次按 training/mode 显式选择。
        self.v11_chunk = self.prefill_chunk

    def current_chunk(self) -> int:
        return self.train_chunk if self.training else self.prefill_chunk

    def _build_prefill_state(self, k, v, kidx, kw, krec, kerr,
                             vidx, vw, vrec, verr, position_offset):
        """与 PAA 1.0 return_state 的窗口/pending 语义一致，另附位置元数据。"""
        B, T, H, dh = k.shape
        W, K = self.cfg.window, self.cfg.top_k
        dev, dt = k.device, k.dtype
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)

        st = self._empty_state(B, H, W - 1, max(1, T - W), dh, K, dev, dt)
        prev = max(0, min(T, W - 1))
        if prev > 0:
            st.kw[:, :, W - 1 - prev:] = k[:, T - prev:].permute(0, 2, 1, 3)
            st.vw[:, :, W - 1 - prev:] = v[:, T - prev:].permute(0, 2, 1, 3)
        if T >= W:
            st.pk = k[:, T - W].clone()
            st.pv = v[:, T - W].clone()
            st.has_pend[:] = True
            st.ppos = T - W  # 内部相对位置；绝对位置由 origin/next_position 元数据维护

        n = max(0, T - W)
        if n > 0:
            st = self._ensure_cache_cap(st, n)
            st.kidx[:, :, :n] = kidx[:, :n].permute(0, 2, 1, 3)
            st.kwgt[:, :, :n] = kw[:, :n].permute(0, 2, 1, 3)
            st.vidx[:, :, :n] = vidx[:, :n].permute(0, 2, 1, 3)
            st.vwgt[:, :, :n] = vw[:, :n].permute(0, 2, 1, 3)
            ex_m = exact[:, :n].permute(0, 2, 1).bool()
            st.exact[:, :, :n] = ex_m.to(torch.uint8)
            cnt = ex_m.sum(-1)
            Emax = int(cnt.max()) if bool(ex_m.any()) else 0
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

        st.origin_position = int(position_offset)
        st.next_position = torch.tensor(int(position_offset) + T, dtype=torch.int64, device=dev)
        st.code_pos = torch.arange(n, device=dev, dtype=torch.int64) + int(position_offset)
        return st

    @staticmethod
    def _sync_state_positions(st):
        st.next_position = st.next_position + 1
        origin = int(st.origin_position)
        st.code_pos = torch.arange(st.n, device=st.kw.device, dtype=torch.int64) + origin
        return st

    def forward(self, x, state=None, return_state=False, position_offset=0, chunk=None):
        """精确 PAA 读法；state 非 None 时执行 reference 连续 step，确保跨段 prefill 一致。"""
        if state is not None:
            start = int(state.next_position.item())
            # position_offset 默认 0 时自动接续；显式传入其他不一致值则报错，避免静默错位。
            if int(position_offset) not in (0, start):
                raise ValueError(f"position_offset={position_offset} 与 state.next_position={start} 不一致")
            outs = []
            st = state
            for t in range(x.shape[1]):
                o, st = self.step(x[:, t:t + 1], st, position=start + t)
                outs.append(o)
            out = torch.cat(outs, dim=1) if outs else x.new_zeros(x.shape[0], 0, x.shape[2])
            return (out, st) if return_state else out

        cfg = self.cfg
        B, T, d = x.shape
        H, dh, W = self.H, self.dh, cfg.window
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if cfg.internal_norm else kst

        C = int(chunk) if chunk is not None else self.current_chunk()
        C = max(1, C)
        y = q.new_zeros(B, T, H, dh)
        neg = -1.0e4
        kst_bh = kst_n.permute(0, 2, 1, 3)
        vst_bh = vst.permute(0, 2, 1, 3)
        kb_bh = k.permute(0, 2, 1, 3)
        vb_bh = v.permute(0, 2, 1, 3)
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C)
            c = c1 - c0
            qc = q[:, c0:c1]
            p_ = torch.arange(c0, c1, device=dev)[:, None]
            nA = max(0, c1 - W)
            s0 = max(0, c0 - W + 1)
            kcat = torch.cat([kst_bh[:, :, :nA], kb_bh[:, :, s0:c1]], dim=2) if nA > 0 else kb_bh[:, :, s0:c1]
            vcat = torch.cat([vst_bh[:, :, :nA], vb_bh[:, :, s0:c1]], dim=2) if nA > 0 else vb_bh[:, :, s0:c1]
            logits = torch.einsum('bchd,bhnd->bchn', qc, kcat)
            jB = torch.arange(s0, c1, device=dev)[None, :]
            mB = (jB <= p_) & (jB > (p_ - W))
            LB = logits[:, :, :, nA:].masked_fill(~mB[None, :, None, :], neg)
            if cfg.use_rel_pos:
                dist = (p_ - jB).clamp(0, W - 1)
                LB = LB + self.rel_bias[dist][None, :, None, :].to(LB.dtype)
            if nA > 0:
                jA = torch.arange(nA, device=dev)[None, :]
                mA = jA <= (p_ - W)
                LA = logits[:, :, :, :nA].masked_fill(~mA[None, :, None, :], neg)
                logits = torch.cat([LA, LB], dim=-1)
            else:
                logits = LB
            att = torch.softmax(logits, dim=-1) if logits.dtype in (torch.float16, torch.bfloat16) else torch.softmax(logits.float(), dim=-1).to(dt)
            y[:, c0:c1] = torch.einsum('bchj,bhjd->bchd', att, vcat)
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = cfg.recon_weight * err.mean()
        if not return_state:
            return out
        st = self._build_prefill_state(k, v, kidx, kw, krec, kerr, vidx, vw, vrec, verr, position_offset)
        return out, st

    def prefill(self, x, position_offset: int = 0):
        return self.forward(x, return_state=True, position_offset=position_offset)

    def step(self, x_t, state=None, position=None):
        """精确 reference step；position 默认取 state.next_position。"""
        if position is None:
            position = int(state.next_position.item()) if state is not None and hasattr(state, "next_position") else 0
        position = int(position)
        origin = int(getattr(state, "origin_position", position)) if state is not None else position
        # 1.0 内部 step 的 position 是局部窗口计数；全局 offset 只作为元数据。
        local_position = position - origin
        out, st = PAALookupFusion.step(self, x_t, state=state, position=local_position)
        st.origin_position = origin
        st = self._sync_state_positions(st)
        return out, st

    def step_sparse(self, x_t, state=None, position=None, top_m=None):
        """显式稀疏 step（继承 V11Decode 语义），与精确 step 分开命名。"""
        if position is None:
            position = int(state.next_position.item()) if state is not None and hasattr(state, "next_position") else 0
        position = int(position)
        origin = int(getattr(state, "origin_position", position)) if state is not None else position
        local_position = position - origin
        old_top_m = self.top_m
        if top_m is not None:
            self.top_m = int(top_m)
        try:
            out, st = PAALookupFusionV11Decode.step(self, x_t, state=state, position=local_position)
        finally:
            self.top_m = old_top_m
        st.origin_position = origin
        st = self._sync_state_positions(st)
        return out, st


class PAA12CandidateGraph:
    """固定 shape 候选预算图 decode（参考 paa_v11_graphdec，但加入 state 装载与预算审计）。

    不默认关闭 exact：构造时若模型可能启用 exact fallback，直接拒绝构造，避免静默省略。
    要 benchmark 无回退模型，请显式把 fallback_threshold 设大。
    """

    def __init__(self, mix: PAALookupFusionV12, B: int, Nmax: int = 2048,
                 Mx: int = 256, top_m: int = 16, allow_exact_off: bool = False):
        if not allow_exact_off and mix.cfg.fallback_threshold < 1e8:
            raise ValueError("CandidateGraph 尚不支持动态 exact pool；显式允许 exact_off 或提高 threshold")
        if not (1 <= int(Mx) <= int(Nmax)):
            raise ValueError("要求 1 <= Mx <= Nmax")
        self.mix, self.B, self.Nmax, self.Mx, self.top_m = mix, int(B), int(Nmax), int(Mx), int(top_m)
        H, dh, W, K = mix.H, mix.dh, mix.cfg.window, mix.cfg.top_k
        S = mix.cfg.basis_slots
        dev = next(mix.parameters()).device
        self.kw = torch.zeros(B, H, W - 1, dh, device=dev)
        self.vw = torch.zeros_like(self.kw)
        self.pk = torch.zeros(B, H, dh, device=dev)
        self.pv = torch.zeros_like(self.pk)
        self.kidx = torch.zeros(B, H, self.Nmax, K, dtype=torch.int16, device=dev)
        self.kwgt = torch.zeros(B, H, self.Nmax, K, device=dev)
        self.vidx = torch.zeros_like(self.kidx)
        self.vwgt = torch.zeros_like(self.kwgt)
        self.n = torch.zeros((), dtype=torch.int64, device=dev)
        self.next_position = torch.zeros((), dtype=torch.int64, device=dev)
        self.arN = torch.arange(self.Nmax, device=dev).view(1, 1, self.Nmax)
        g = torch.arange(H, device=dev) % mix.cfg.groups
        self.basis_h = mix.basis[g].detach().float()
        self.bflat = self.basis_h.reshape(H * S, dh)
        self.hbase = (torch.arange(H, device=dev) * S).view(1, H, 1, 1)
        self.rel_w = mix.rel_bias[torch.arange(W - 1, 0, -1, device=dev)].view(1, 1, -1) if mix.cfg.use_rel_pos else None
        self.rel_0 = mix.rel_bias[0].view(1, 1, 1) if mix.cfg.use_rel_pos else None
        self.last_dropped = torch.zeros(B, H, dtype=torch.int64, device=dev)

    @torch.no_grad()
    def load_prefill_state(self, st):
        B = self.B
        n = int(st.n)
        if n >= self.Nmax:
            raise ValueError(f"prefill state 的 n={n} 必须小于 Nmax={self.Nmax}，以留出下一步写入空间")
        self.kw.copy_(st.kw.to(self.kw.dtype))
        self.vw.copy_(st.vw.to(self.vw.dtype))
        self.pk.copy_(st.pk.to(self.pk.dtype))
        self.pv.copy_(st.pv.to(self.pv.dtype))
        self.kidx.zero_(); self.kwgt.zero_(); self.vidx.zero_(); self.vwgt.zero_()
        if n > 0:
            self.kidx[:, :, :n].copy_(st.kidx[:, :, :n])
            self.kwgt[:, :, :n].copy_(st.kwgt[:, :, :n].to(self.kwgt.dtype))
            self.vidx[:, :, :n].copy_(st.vidx[:, :, :n])
            self.vwgt[:, :, :n].copy_(st.vwgt[:, :, :n].to(self.vwgt.dtype))
        self.n.fill_(n)
        self.next_position.copy_(st.next_position.to(self.next_position.device))
        self.last_dropped.zero_()

    def step(self, x_t):
        mix, H, dh = self.mix, self.mix.H, self.mix.dh
        W, K, S, B, Nmax, Mx = mix.cfg.window, mix.cfg.top_k, mix.cfg.basis_slots, self.B, self.Nmax, self.Mx
        qkv = mix.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = mix._encode(self.pk, self.pv)
        n = self.n
        self.kidx.index_copy_(2, n.view(1), kidx.unsqueeze(2))
        self.kwgt.index_copy_(2, n.view(1), kw.unsqueeze(2))
        self.vidx.index_copy_(2, n.view(1), vidx.unsqueeze(2))
        self.vwgt.index_copy_(2, n.view(1), vw.unsqueeze(2))
        n2 = n + 1
        valid_n = self.arN < n2

        sc = torch.einsum('bhd,hsd->bhs', q.float(), self.basis_h)
        m = min(self.top_m, S)
        topm = sc.topk(m, dim=-1).indices
        B1 = torch.zeros(B, H, S, device=q.device, dtype=torch.float32)
        B1.scatter_(-1, topm, 1.0)
        hit = torch.zeros(B, H, Nmax, dtype=torch.bool, device=q.device)
        for l in range(K):
            hit |= torch.gather(B1, 2, self.kidx[:, :, :, l].long()) > 0
        valid = hit & valid_n
        hit_cnt = valid.sum(-1)
        self.last_dropped.copy_((hit_cnt - torch.clamp(hit_cnt, max=Mx)).to(torch.int64))
        topo = torch.topk(valid.to(torch.int32), k=Mx, dim=-1).indices
        ok = torch.gather(valid.to(torch.int32), -1, topo).bool()
        oi = topo.unsqueeze(-1).expand(-1, -1, -1, K)
        kic = torch.gather(self.kidx.long(), 2, oi)
        kwc = torch.gather(self.kwgt, 2, oi)
        vic = torch.gather(self.vidx.long(), 2, oi)
        vwc = torch.gather(self.vwgt, 2, oi)
        bk = self.bflat[(self.hbase + kic).reshape(-1)].view(B, H, Mx, K, dh)
        bv = self.bflat[(self.hbase + vic).reshape(-1)].view(B, H, Mx, K, dh)
        kc = (kwc.unsqueeze(-1) * bk).sum(3)
        vc = (vwc.unsqueeze(-1) * bv).sum(3)
        if mix.cfg.internal_norm:
            kc = mix._norm(kc)
        logits_c = torch.einsum('bhd,bhmd->bhm', q, kc.to(q.dtype)).masked_fill(~ok, -1.0e4)
        lw = torch.einsum('bhd,bhwd->bhw', q, self.kw)
        if self.rel_w is not None:
            lw = lw + self.rel_w.to(lw.dtype)
        lc = torch.einsum('bhd,bhd->bh', q, k).unsqueeze(-1)
        if self.rel_0 is not None:
            lc = lc + self.rel_0.to(lc.dtype)
        logits = torch.cat([logits_c, lw, lc], dim=-1)
        att = torch.softmax(logits, dim=-1)
        vals = torch.cat([vc.to(q.dtype), self.vw.to(q.dtype), v.unsqueeze(2)], dim=2)
        y = (att.unsqueeze(-1) * vals).sum(2).unsqueeze(1)
        out = mix.out(y.reshape(B, 1, -1))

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

    def step_checked(self, x_t):
        # host 侧边界检查只放在非 capture wrapper；CUDA Graph capture/replay 内部不调用它。
        if int(self.n.item()) >= self.Nmax:
            raise RuntimeError(f"Nmax={self.Nmax} 已耗尽，请迁移到更大的 Nmax bucket，禁止越界写入")
        return self.step(x_t)
