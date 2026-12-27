# -*- coding: utf-8 -*-
"""PAA 1.1（代际小更新，不改数学）：把 forward 的读出改成「分块精确 softmax（flash 式）」。
  · 与 PAA 1.0 同一 logits/同一 mask/同一 softmax → 输出逐位等价（≤1e-5），无需重训；
  · 显存：不再物化 (B,H,T,T) 的 logits/att，只留一个 chunk（O(B·H·C·T)）→ 4096/8192 时省几十倍；
  · 窗口分支只算带内（O(T·W) 的窗口部分）；旧码分支仍是精确稠密 softmax（时间仍 O(T²/2)，
    真正近线性要等 PAA 2.0 的稀疏候选读）。另含 bf16-safe 的负掩码（-1e4）。
"""
from __future__ import annotations

import torch
from .paa import PAALookupFusion, PAATableConfig


class PAALookupFusionV11(PAALookupFusion):
    def __init__(self, cfg: PAATableConfig, chunk: int = 512):   # 实测 C=512 最快（4096: 0.013s/624MiB；8192: 0.038s/1143MiB）
        super().__init__(cfg)
        self.v11_chunk = int(chunk)

    def forward(self, x, state=None, return_state=False, position_offset=0):
        if return_state:
            raise NotImplementedError("PAA 1.1 只支持整段 forward（训练/评测）；streaming step 仍是 1.0 的逐 token 路径")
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

        C = max(1, self.v11_chunk)
        y = q.new_zeros(B, T, H, dh)
        neg = -1.0e4
        kst_bh = kst_n.permute(0, 2, 1, 3)          # B,H,T,dh
        vst_bh = vst.permute(0, 2, 1, 3)
        kb_bh = k.permute(0, 2, 1, 3)
        vb_bh = v.permute(0, 2, 1, 3)
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C); c = c1 - c0
            qc = q[:, c0:c1]                                    # B,c,H,dh
            p_ = torch.arange(c0, c1, device=dev)[:, None]       # (c,1)
            nA = max(0, c1 - W)
            s0 = max(0, c0 - W + 1)
            nB = c1 - s0
            # 一次 matmul：旧码键 [0,nA) 与 窗口键 [s0,c1) 拼在一起（省一次 kernel / 更宽的 GEMM）
            kcat = torch.cat([kst_bh[:, :, :nA], kb_bh[:, :, s0:c1]], dim=2) if nA > 0 else kb_bh[:, :, s0:c1]
            vcat = torch.cat([vst_bh[:, :, :nA], vb_bh[:, :, s0:c1]], dim=2) if nA > 0 else vb_bh[:, :, s0:c1]
            logits = torch.einsum('bchd,bhnd->bchn', qc, kcat)   # B,c,H,nA+nB
            jB = torch.arange(s0, c1, device=dev)[None, :]        # (1,nB)
            mB = (jB <= p_) & (jB > (p_ - W))                      # (c,nB)
            LB = logits[:, :, :, nA:].masked_fill(~mB[None, :, None, :], neg)
            if self.cfg.use_rel_pos:
                dist = (p_ - jB).clamp(0, W - 1)                   # (c,nB)
                LB = LB + self.rel_bias[dist][None, :, None, :].to(LB.dtype)
            if nA > 0:
                jA = torch.arange(nA, device=dev)[None, :]         # (1,nA)
                mA = jA <= (p_ - W)                                # (c,nA)
                LA = logits[:, :, :, :nA].masked_fill(~mA[None, :, None, :], neg)
                logits = torch.cat([LA, LB], dim=-1)
            else:
                logits = LB
            att = torch.softmax(logits, dim=-1) if logits.dtype in (torch.float16, torch.bfloat16) else torch.softmax(logits.float(), dim=-1).to(dt)   # 半精度时不再 upcast fp32（省一半带宽）
            y[:, c0:c1] = torch.einsum('bchj,bhjd->bchd', att, vcat)
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        return out


class PAALookupFusionV11Sparse(PAALookupFusionV11):
    """PAA 1.1 + 槽位倒排稀疏读（B2）：旧码分支不再对全部历史做稠密 softmax，而是
       1) query 对 basis 的 S 个槽位打分（q·b_s，O(T·S·dh)）→ 取 top-m 槽位；
       2) 槽位倒排：旧 token 的 top-k 码 (kidx) 若命中这 m 个槽位 → 进候选（gather 命中表，无 S 倍开销）；
       3) 只对 候选 ∪ 窗口 做精确 softmax（logits 用重构键 kst_n、值用 vst，与 1.0/1.1 完全同一公式）。
       复杂度：候选数 ≈ n_old·[1-(1-m/S)^K] → 相对稠密降 ~S/m 倍（m=S 时严格等于 PAA 1.1 稠密读）。
    """

    def __init__(self, cfg: PAATableConfig, chunk: int = 64, top_m: int = 8):   # 倒排版 chunk 要小（NNZ 随 c 线性涨），默认 64
        super().__init__(cfg, chunk=chunk)
        self.top_m = int(top_m)

    def forward(self, x, state=None, return_state=False, position_offset=0):
        if return_state:
            raise NotImplementedError
        B, T, d = x.shape
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        S = self.cfg.basis_slots
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst
        g = torch.arange(H, device=dev) % self.cfg.groups
        basis_k = self.basis[g]                                   # (H,S,dh)
        m = min(self.top_m, S)
        C = max(1, self.v11_chunk)
        neg = -1.0e4
        y = q.new_zeros(B, T, H, dh)
        kst_bh = kst_n.permute(0, 2, 1, 3)                        # B,H,T,dh
        vst_bh = vst.permute(0, 2, 1, 3)
        kidx_bhtk = kidx.permute(0, 2, 1, 3).long()               # B,H,T,K (int64 for gather)
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C); c = c1 - c0
            qc = q[:, c0:c1]                                       # B,c,H,dh
            p = torch.arange(c0, c1, device=dev)[:, None]           # (c,1)
            logits_list, value_list = [], []
            nA = max(0, c1 - W)
            if nA > 0:
                # 1) slot scores → top-m
                sc = torch.einsum('bchd,hsd->bchs', qc, basis_k)    # B,c,H,S
                topm = sc.topk(m, dim=-1).indices                    # B,c,H,m
                B1 = torch.zeros(B, c, H, S, dtype=torch.float32, device=dev)
                B1.scatter_(-1, topm, 1.0)
                # 2) 倒排：旧 token 的 top-k 码是否命中 top-m 槽位
                hit = torch.zeros(B, c, H, nA, dtype=torch.bool, device=dev)
                for l in range(K):
                    idx_s = kidx_bhtk[:, :, :nA, l].unsqueeze(1).expand(-1, c, -1, -1)   # B,c,H,nA
                    hit |= torch.gather(B1, 3, idx_s) > 0
                jA = torch.arange(nA, device=dev)[None, None, None, :]                     # 1,1,1,nA
                valid = hit & (jA <= (p - W)[None, :, None, :])                             # B,c,H,nA
                cnt = valid.sum(-1).amax().clamp_min(1)                                      # 块内最大候选数
                Mx = int(cnt)
                order = torch.argsort((~valid).to(torch.int32), dim=-1, stable=True)[..., :Mx]   # B,c,H,Mx
                ok = torch.gather(valid.to(torch.int32), -1, order).bool()                  # B,c,H,Mx
                # gather keys / values（用 reshape+gather 避免 CUDA 上 expanded self 的 gather 越界断言）
                idx_f = order.permute(0, 2, 1, 3).reshape(B * H, c * Mx).contiguous()          # B*H, c*Mx
                kf = kst_bh.reshape(B * H, T, dh)
                vf = vst_bh.reshape(B * H, T, dh)
                kc = torch.gather(kf, 1, idx_f.unsqueeze(-1).expand(-1, -1, dh)).reshape(B, H, c, Mx, dh)
                vc = torch.gather(vf, 1, idx_f.unsqueeze(-1).expand(-1, -1, dh)).reshape(B, H, c, Mx, dh)
                LA = torch.einsum('bchd,bhcmd->bchm', qc, kc)                                 # B,c,H,Mx
                LA = LA.masked_fill(~ok, neg)
                logits_list.append(LA)
                value_list.append(vc.permute(0, 2, 1, 3, 4))                                 # B,c,H,Mx,dh -> handled below
            s0 = max(0, c0 - W + 1)
            LB = torch.einsum('bchd,bjhd->bchj', qc, k[:, s0:c1])
            jB = torch.arange(s0, c1, device=dev)[None, :]
            mB = (jB <= p) & (jB > p - W)
            LB = LB.masked_fill(~mB[None, :, None, :], neg)
            if self.cfg.use_rel_pos:
                dist = (p - jB).clamp(0, W - 1)
                LB = LB + self.rel_bias[dist][None, :, None, :].to(LB.dtype)
            logits_list.append(LB)
            logits = torch.cat(logits_list, dim=-1)
            att = torch.softmax(logits, dim=-1) if logits.dtype in (torch.float16, torch.bfloat16) else torch.softmax(logits.float(), dim=-1).to(dt)   # 半精度时不再 upcast fp32（省一半带宽）
            yc = torch.einsum('bchj,bjhd->bchd', att[..., -LB.shape[-1]:], v[:, s0:c1])
            if nA > 0:
                n_cand = logits.shape[-1] - LB.shape[-1]
                yc = yc + torch.einsum('bchm,bchmd->bchd', att[..., :n_cand], value_list[0])
            y[:, c0:c1] = yc
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        return out


class PAALookupFusionV11SparseFast(PAALookupFusionV11):
    """PAA 1.1 + 槽位倒排稀疏读的**纯 PyTorch GPU 加速版**（不依赖 Triton/自定义 kernel）。
       相对 V11Sparse（argsort+补齐 gather）：
         · 候选集用 `nonzero` 直接取 (b,q,h,j) 四元组 → 无排序、无补齐到 Mx；
         · 窗口分支按固定 W 索引 gather（无逐 query mask 构造），rel_bias 直接加；
         · 候选 + 窗口的 softmax 用 `scatter_reduce_('amax') / scatter_add_` 做「分段 softmax」；
         · 候选 value 加权和用 `index_add_`。
       所有操作都是 PyTorch 原生（nonzero/gather/scatter_reduce_/index_add_/bmm）。
    """

    def __init__(self, cfg: PAATableConfig, chunk: int = 64, top_m: int = 16):   # 同 Sparse：chunk 保持 64 省显存
        super().__init__(cfg, chunk=chunk)
        self.top_m = int(top_m)

    def forward(self, x, state=None, return_state=False, position_offset=0):
        if return_state:
            raise NotImplementedError
        B, T, d = x.shape
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        S = self.cfg.basis_slots
        dev, dt = x.device, x.dtype
        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst
        g = torch.arange(H, device=dev) % self.cfg.groups
        basis_k = self.basis[g].float()                           # (H,S,dh)
        m = min(self.top_m, S)
        C = max(1, self.v11_chunk)
        neg = -1.0e4
        y = q.new_zeros(B, T, H, dh)
        kidx_l = kidx.long().permute(0, 2, 1, 3)                 # B,H,T,K
        offs = torch.arange(W, device=dev)                        # 0..W-1
        bias_w = self.rel_bias.flip(0)[None, None, None, :] if self.cfg.use_rel_pos else None   # dist=W-1-i
        NH = B * C * H
        for c0 in range(0, T, C):
            c1 = min(T, c0 + C); c = c1 - c0
            qc = q[:, c0:c1]                                       # B,c,H,dh
            p = torch.arange(c0, c1, device=dev)[:, None]           # (c,1)
            nA = max(0, c1 - W)
            # ---------- window: 固定 W 索引 gather ----------
            raw = p - W + 1 + offs[None, :]                        # (c,W)
            relok = raw >= 0
            jw = raw.clamp_min(0)
            kw_ = k[:, jw]                                         # B,c,W,H,dh
            vw_ = v[:, jw]
            LW = torch.einsum('bchd,bcwhd->bchw', qc, kw_)         # B,c,H,W
            if bias_w is not None:
                LW = LW + bias_w.to(LW.dtype)
            LW = LW.masked_fill(~relok[None, :, None, :], neg)
            # ---------- 候选（槽位倒排） ----------
            nnz = 0
            if nA > 0:
                sc = torch.einsum('bchd,hsd->bchs', qc.float(), basis_k)     # B,c,H,S
                topm = sc.topk(m, dim=-1).indices
                B1 = torch.zeros(B, c, H, S, dtype=torch.float32, device=dev)
                B1.scatter_(-1, topm, 1.0)
                hit = torch.zeros(B, c, H, nA, dtype=torch.bool, device=dev)
                for l in range(K):
                    idx_s = kidx_l[:, :, :nA, l].unsqueeze(1).expand(-1, c, -1, -1)
                    hit |= torch.gather(B1, 3, idx_s) > 0
                jA = torch.arange(nA, device=dev)[None, None, None, :]
                valid = hit & (jA <= (p - W)[None, :, None, :])
                nzi = valid.nonzero(as_tuple=False)                # (NNZ,4)
                nnz = nzi.shape[0]
                if nnz > 0:
                    bi, qi, hi, ji = nzi[:, 0], nzi[:, 1], nzi[:, 2], nzi[:, 3]
                    qr = qc[bi, qi, hi].float()                    # (NNZ,dh)
                    kr = kst_n[bi, ji, hi].float()
                    lg = (qr * kr).sum(-1)                          # (NNZ,)
                    vr = vst[bi, ji, hi].float()                    # (NNZ,dh)
                    seg = (bi * c + qi) * H + hi                    # 段 id (0..B*c*H)
            # ---------- 分段 softmax（窗口 + 候选） ----------
            nh = B * c * H
            LWf = LW.reshape(nh, W).float()
            mx = LWf.max(-1).values
            if nnz > 0:
                mx = torch.scatter_reduce(mx, 0, seg, lg, reduce="amax", include_self=True)
                pw = torch.exp(LWf - mx[:, None])
                pc = torch.exp(lg - mx[seg])
                den = torch.scatter_reduce(pw.sum(-1), 0, seg, pc, reduce="sum", include_self=True)
                aw = (pw / den[:, None]).to(dt)                    # (nh,W)
                ac = pc / den[seg]
            else:
                pw = torch.exp(LWf - mx[:, None])
                den = pw.sum(-1)
                aw = (pw / den[:, None]).to(dt)
            # 窗口输出
            vw_f = vw_.permute(0, 1, 3, 2, 4).reshape(nh, W, dh)   # nh,W,dh
            o = torch.bmm(aw[:, None, :], vw_f.to(dt)).squeeze(1)   # nh,dh
            if nnz > 0:
                o = o.index_add(0, seg, (ac.unsqueeze(-1) * vr).to(dt))
            y[:, c0:c1] = o.reshape(B, c, H, dh)
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        return out


class PAALookupFusionV11Decode(PAALookupFusionV11SparseFast):
    """PAA 1.1 + 槽位倒排的**快速 decode（step）**：不再每步重建全部历史码。
       每个解码步：
         1) q 对 basis 的 S 槽打分 → top-m 槽位（O(S·dh)）；
         2) 槽位倒排命中：旧码 kidx 是否引用这 m 个槽位（只做 bool gather，O(n·K)）；
         3) 只对命中的候选 token（padded gather 码）现场查 basis 解码（O(NNZ·K·dh)）；
         4) 候选 ∪ 窗口 ∪ 当前 做精确 softmax（rel_bias 同 1.0）。
       单 token 成本：O(n·K 的 bool 命中 + NNZ·(K+1)·dh + (NNZ+W)·dh) —— 不再是 O(n·S·dh)（原 step 全量 _decode）。
    """

    def __init__(self, cfg: PAATableConfig, chunk: int = 64, top_m: int = 16):
        super().__init__(cfg, chunk=chunk, top_m=top_m)

    def step(self, x_t, state=None, position=0):
        B = x_t.shape[0]
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        S = self.cfg.basis_slots
        dev, dt = x_t.device, x_t.dtype
        t = int(position)
        st = state if state is not None else self._empty_state(B, H, W - 1, 64, dh, K, dev, dt)

        qkv = self.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]        # (B,H,dh)

        # 1) pending（刚离开窗口）→ 码（与原 step 相同）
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
            exb = exact.bool()
            if bool(exb.any()):
                ncol = int(getattr(st, "eused", 0))
                st = self._ensure_exact_pool(st, ncol + 1)
                zero = torch.zeros((), device=dev, dtype=dt)
                st.ek[:, :, ncol] = torch.where(exb.unsqueeze(-1), kst, zero)
                st.ev[:, :, ncol] = torch.where(exb.unsqueeze(-1), vst, zero)
                st.eidx[:, :, i] = torch.where(exb, torch.tensor(ncol, dtype=torch.int16, device=dev),
                                               torch.tensor(-1, dtype=torch.int16, device=dev))
                st.eused = ncol + 1
            else:
                st.eidx[:, :, i] = -1
            st.n = i + 1
            st.has_pend.zero_()

        # 2) 读出（稀疏候选）
        cap = st.kw.shape[2]
        Wn = min(t, cap)
        kwin = st.kw[:, :, cap - Wn:] if Wn > 0 else st.kw[:, :, :0]
        vwin = st.vw[:, :, cap - Wn:] if Wn > 0 else st.kw[:, :, :0]
        logits_all, vals_all = [], []
        if st.n > 0:
            g = torch.arange(H, device=dev) % self.cfg.groups
            basis_h = self.basis[g].float()                       # (H,S,dh)
            sc = torch.einsum('bhd,hsd->bhs', q.float(), basis_h)  # (B,H,S)
            m = min(self.top_m, S)
            topm = sc.topk(m, dim=-1).indices
            B1 = torch.zeros(B, H, S, dtype=torch.float32, device=dev)
            B1.scatter_(-1, topm, 1.0)
            kidx_n = st.kidx[:, :, :st.n].long()
            hit = torch.zeros(B, H, st.n, dtype=torch.bool, device=dev)
            for l in range(K):
                hit |= torch.gather(B1, 2, kidx_n[:, :, :, l]) > 0
            cnt = hit.sum(-1)
            Mx = int(cnt.max().clamp_min(1))
            order = torch.argsort((~hit).to(torch.int32), dim=-1, stable=True)[..., :Mx]
            ok = torch.gather(hit.to(torch.int32), -1, order).bool()
            oidx = order.unsqueeze(-1).expand(-1, -1, -1, K)
            kic = torch.gather(kidx_n, 2, oidx)                   # (B,H,Mx,K)
            kwc = torch.gather(st.kwgt[:, :, :st.n].float(), 2, oidx)
            vic = torch.gather(st.vidx[:, :, :st.n].long(), 2, oidx)
            vwc = torch.gather(st.vwgt[:, :, :st.n].float(), 2, oidx)
            bflat = basis_h.reshape(H * S, dh)
            hbase = (torch.arange(H, device=dev) * S).view(1, H, 1, 1)
            bk = bflat[(hbase + kic).reshape(-1)].reshape(B, H, Mx, K, dh)
            bv = bflat[(hbase + vic).reshape(-1)].reshape(B, H, Mx, K, dh)
            kc = (kwc.unsqueeze(-1) * bk).sum(3)                  # (B,H,Mx,dh)
            vc = (vwc.unsqueeze(-1) * bv).sum(3)
            exc = torch.gather(st.exact[:, :, :st.n].bool(), 2, order)
            if bool(exc.any()):
                eidc = torch.gather(st.eidx[:, :, :st.n].long(), 2, order).clamp_min(0)
                gk = torch.gather(st.ek, 2, eidc.unsqueeze(-1).expand(-1, -1, -1, dh))
                gv = torch.gather(st.ev, 2, eidc.unsqueeze(-1).expand(-1, -1, -1, dh))
                kc = torch.where(exc.unsqueeze(-1), gk, kc)
                vc = torch.where(exc.unsqueeze(-1), gv, vc)
            if self.cfg.internal_norm:
                kc = self._norm(kc)
            logits_c = torch.einsum('bhd,bhmd->bhm', q.to(dt), kc.to(dt)).masked_fill(~ok, -1.0e4)
            logits_all.append(logits_c); vals_all.append(vc.to(dt))
        if Wn > 0:
            lw = torch.einsum('bhd,bhwd->bhw', q, kwin)
            if self.cfg.use_rel_pos:
                lw = lw + self.rel_bias[torch.arange(Wn, 0, -1, device=dev)].view(1, 1, -1)
            logits_all.append(lw); vals_all.append(vwin)
        lc = torch.einsum('bhd,bhd->bh', q, k).unsqueeze(-1)     # 当前 token
        if self.cfg.use_rel_pos:
            lc = lc + self.rel_bias[0].view(1, 1, 1)
        logits_all.append(lc); vals_all.append(v.unsqueeze(2))
        logits = torch.cat(logits_all, dim=-1)
        att = torch.softmax(logits, dim=-1)
        y = (att.unsqueeze(-1) * torch.cat(vals_all, dim=2)).sum(2).unsqueeze(1)   # (B,1,H,dh)
        out = self.out(y.reshape(B, 1, -1))
        self.last_aux_loss = None

        # 3) 当前 token 进窗口，最旧 token 变为 pending（与原 step 一致）
        if cap > 0:
            st.pk = st.kw[:, :, 0].clone(); st.pv = st.vw[:, :, 0].clone()
            st.has_pend = torch.tensor(t >= W - 1, device=dev, dtype=torch.bool)
            st.ppos = t - W + 1
            st.kw = torch.cat([st.kw[:, :, 1:], k.unsqueeze(2)], dim=2)
            st.vw = torch.cat([st.vw[:, :, 1:], v.unsqueeze(2)], dim=2)
        else:
            st.pk = k.clone(); st.pv = v.clone()
            st.has_pend = torch.ones(B, device=dev, dtype=torch.bool)
        return out, st


class PAALookupFusionV11DecodeList(PAALookupFusionV11Decode):
    """在 PAALookupFusionV11Decode 之上再加 **每槽位倒排表**（state.inv / state.icnt）：
       push 时 O(1) 把新码的 top-1 槽位登记进倒排表 → decode 时不再扫描全部 n 条码、不做 argsort，
       直接 gather top-m 槽位的列表（候选 token 数 ≈ n·m/S），只解码这些候选。
       单 token：O(S·dh + (n·m/S)·(K·dh) + (cand+W)·dh) —— 相对原 step 的全量 _decode（n·S·dh）省 ~S/m 倍。
    """

    def step(self, x_t, state=None, position=0):
        B = x_t.shape[0]
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        S = self.cfg.basis_slots
        dev, dt = x_t.device, x_t.dtype
        t = int(position)
        st = state if state is not None else self._empty_state(B, H, W - 1, 64, dh, K, dev, dt)
        if not hasattr(st, "inv"):
            st.inv = torch.full((B, H, S, 64), -1, dtype=torch.int32, device=dev)
            st.icnt = torch.zeros(B, H, S, dtype=torch.int32, device=dev)

        qkv = self.qkv(x_t).view(B, 3, H, dh)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # 1) pending → 码（并登记进倒排表：top-1 槽位）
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
            exb = exact.bool()
            if bool(exb.any()):
                ncol = int(getattr(st, "eused", 0))
                st = self._ensure_exact_pool(st, ncol + 1)
                zero = torch.zeros((), device=dev, dtype=dt)
                st.ek[:, :, ncol] = torch.where(exb.unsqueeze(-1), kst, zero)
                st.ev[:, :, ncol] = torch.where(exb.unsqueeze(-1), vst, zero)
                st.eidx[:, :, i] = torch.where(exb, torch.tensor(ncol, dtype=torch.int16, device=dev),
                                               torch.tensor(-1, dtype=torch.int16, device=dev))
                st.eused = ncol + 1
            else:
                st.eidx[:, :, i] = -1
            st.n = i + 1
            st.has_pend.zero_()
            # 倒排表登记（top-1 槽位 kidx[...,0]）
            slot = kidx[:, :, 0].long()                                  # (B,H)
            pos = st.icnt.gather(2, slot.unsqueeze(-1)).squeeze(-1)       # (B,H)
            need = int(pos.max()) + 1
            if need > st.inv.shape[3]:
                newL = max(need, st.inv.shape[3] * 2)
                st.inv = torch.cat([st.inv, torch.full((B, H, S, newL - st.inv.shape[3]), -1, dtype=torch.int32, device=dev)], dim=3)
            bidx = torch.arange(B, device=dev)[:, None]; hidx = torch.arange(H, device=dev)[None, :]
            st.inv[bidx, hidx, slot, pos] = i
            st.icnt = st.icnt.scatter_add(2, slot.unsqueeze(-1), torch.ones_like(slot.unsqueeze(-1), dtype=st.icnt.dtype))

        # 2) 读出：候选 = top-m 槽位的倒排表（gather 列表 → 只解码候选）
        cap = st.kw.shape[2]
        Wn = min(t, cap)
        kwin = st.kw[:, :, cap - Wn:] if Wn > 0 else st.kw[:, :, :0]
        vwin = st.vw[:, :, cap - Wn:] if Wn > 0 else st.kw[:, :, :0]
        logits_all, vals_all = [], []
        if st.n > 0:
            g = torch.arange(H, device=dev) % self.cfg.groups
            basis_h = self.basis[g].float()                           # (H,S,dh)
            sc = torch.einsum('bhd,hsd->bhs', q.float(), basis_h)     # (B,H,S)
            m = min(self.top_m, S)
            topm = sc.topk(m, dim=-1).indices                          # (B,H,m)
            lens = st.icnt.gather(2, topm)                             # (B,H,m)
            Lmax = int(lens.max().clamp_min(1))
            Lmax = min(Lmax, st.inv.shape[3])
            tok = torch.gather(st.inv, 2, topm.unsqueeze(-1).expand(-1, -1, -1, Lmax))   # (B,H,m,Lmax)
            valid = torch.arange(Lmax, device=dev).view(1, 1, 1, Lmax) < lens.unsqueeze(-1)
            tokf = tok.masked_fill(~valid, 0).reshape(B, H, -1).long()
            okf = valid.reshape(B, H, -1)
            oidx = tokf.unsqueeze(-1).expand(-1, -1, -1, K)
            kic = torch.gather(st.kidx[:, :, :st.n].long(), 2, oidx)   # (B,H,M,K)
            kwc = torch.gather(st.kwgt[:, :, :st.n].float(), 2, oidx)
            vic = torch.gather(st.vidx[:, :, :st.n].long(), 2, oidx)
            vwc = torch.gather(st.vwgt[:, :, :st.n].float(), 2, oidx)
            bflat = basis_h.reshape(H * S, dh)
            hbase = (torch.arange(H, device=dev) * S).view(1, H, 1, 1)
            bk = bflat[(hbase + kic).reshape(-1)].reshape(B, H, okf.shape[-1], K, dh)
            bv = bflat[(hbase + vic).reshape(-1)].reshape(B, H, okf.shape[-1], K, dh)
            kc = (kwc.unsqueeze(-1) * bk).sum(3)
            vc = (vwc.unsqueeze(-1) * bv).sum(3)
            exc = torch.gather(st.exact[:, :, :st.n].bool(), 2, tokf)
            if bool(exc.any()):
                eidc = torch.gather(st.eidx[:, :, :st.n].long(), 2, tokf).clamp_min(0)
                gk = torch.gather(st.ek, 2, eidc.unsqueeze(-1).expand(-1, -1, -1, dh))
                gv = torch.gather(st.ev, 2, eidc.unsqueeze(-1).expand(-1, -1, -1, dh))
                kc = torch.where(exc.unsqueeze(-1), gk, kc)
                vc = torch.where(exc.unsqueeze(-1), gv, vc)
            if self.cfg.internal_norm:
                kc = self._norm(kc)
            logits_c = torch.einsum('bhd,bhmd->bhm', q.to(dt), kc.to(dt)).masked_fill(~okf, -1.0e4)
            logits_all.append(logits_c); vals_all.append(vc.to(dt))
        if Wn > 0:
            lw = torch.einsum('bhd,bhwd->bhw', q, kwin)
            if self.cfg.use_rel_pos:
                lw = lw + self.rel_bias[torch.arange(Wn, 0, -1, device=dev)].view(1, 1, -1)
            logits_all.append(lw); vals_all.append(vwin)
        lc = torch.einsum('bhd,bhd->bh', q, k).unsqueeze(-1)
        if self.cfg.use_rel_pos:
            lc = lc + self.rel_bias[0].view(1, 1, 1)
        logits_all.append(lc); vals_all.append(v.unsqueeze(2))
        logits = torch.cat(logits_all, dim=-1)
        att = torch.softmax(logits, dim=-1)
        y = (att.unsqueeze(-1) * torch.cat(vals_all, dim=2)).sum(2).unsqueeze(1)
        out = self.out(y.reshape(B, 1, -1))
        self.last_aux_loss = None

        if cap > 0:
            st.pk = st.kw[:, :, 0].clone(); st.pv = st.vw[:, :, 0].clone()
            st.has_pend = torch.tensor(t >= W - 1, device=dev, dtype=torch.bool)
            st.ppos = t - W + 1
            st.kw = torch.cat([st.kw[:, :, 1:], k.unsqueeze(2)], dim=2)
            st.vw = torch.cat([st.vw[:, :, 1:], v.unsqueeze(2)], dim=2)
        else:
            st.pk = k.clone(); st.pv = v.clone()
            st.has_pend = torch.ones(B, device=dev, dtype=torch.bool)
        return out, st
