# -*- coding: utf-8 -*-
"""KeyBridge alpha：PAA 与 RKM 共享 Key 接口的参考级实验模块。

原则：
- 不共享 RKM 循环状态 S，也不改 PAA 的 KV code state；两者在独立子模块内维护各自状态。
- PAA -> RKM：把 PAA 有效重建 Key 经适配器变成 RKM 写键残差，按 (h,m) 零初始化门控。
- RKM -> PAA：把 RKM 已计算的上下文/值摘要映射成 PAA 槽位路由 prior，零初始化门控。
- 计算图无环：x -> PAA 码 -> RKM 写键与读摘要 -> PAA slot prior -> PAA 读出。
- 本文件用于正确性、梯度与训练协议验证；稀疏 PAA 读法是参考实现，未做 fused kernel。
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn

from .paa import PAATableConfig
from .paa_v11 import PAALookupFusionV11Sparse
from .rkm3 import RKMv3, RKM3Config


class _KeyBridgePAA(PAALookupFusionV11Sparse):
    """V11Sparse 参考读出，额外接受外部 slot_prior（B,T,H,S）。"""

    def forward(self, x, slot_prior=None, state=None, return_state=False, position_offset=0):
        if state is not None or return_state:
            raise NotImplementedError("KeyBridge alpha 的 PAA 分支先做整段参考训练；状态式 decode 后续独立验收")
        B, T, d = x.shape
        H, dh, W, K = self.H, self.dh, self.cfg.window, self.cfg.top_k
        S = self.cfg.basis_slots
        dev, dt = x.device, x.dtype
        if slot_prior is not None and tuple(slot_prior.shape) != (B, T, H, S):
            raise ValueError(f"slot_prior 形状应为 {(B,T,H,S)}，收到 {tuple(slot_prior.shape)}")

        qkv = self.qkv(x).view(B, T, 3, H, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self._encode(k, v)
        err = kerr + verr
        exact = (err > self.cfg.fallback_threshold)
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        vst = torch.where(exact.unsqueeze(-1), v, vrec)
        kst_n = self._norm(kst) if self.cfg.internal_norm else kst
        g = torch.arange(H, device=dev) % self.cfg.groups
        basis_k = self.basis[g]
        m = min(self.top_m, S)
        C = max(1, self.v11_chunk)
        neg = -1.0e4
        y = q.new_zeros(B, T, H, dh)
        kst_bh = kst_n.permute(0, 2, 1, 3)
        vst_bh = vst.permute(0, 2, 1, 3)
        kidx_bhtk = kidx.permute(0, 2, 1, 3).long()

        for c0 in range(0, T, C):
            c1 = min(T, c0 + C)
            c = c1 - c0
            qc = q[:, c0:c1]
            p = torch.arange(c0, c1, device=dev)[:, None]
            logits_list, value_list = [], []
            nA = max(0, c1 - W)
            if nA > 0:
                sc = torch.einsum('bchd,hsd->bchs', qc, basis_k)
                if slot_prior is not None:
                    sc = sc + slot_prior[:, c0:c1].to(sc.dtype)
                topm = sc.topk(m, dim=-1).indices
                B1 = torch.zeros(B, c, H, S, dtype=torch.float32, device=dev)
                B1.scatter_(-1, topm, 1.0)
                hit = torch.zeros(B, c, H, nA, dtype=torch.bool, device=dev)
                for l in range(K):
                    idx_s = kidx_bhtk[:, :, :nA, l].unsqueeze(1).expand(-1, c, -1, -1)
                    hit |= torch.gather(B1, 3, idx_s) > 0
                jA = torch.arange(nA, device=dev)[None, None, None, :]
                valid = hit & (jA <= (p - W)[None, :, None, :])
                cnt = int(valid.sum(-1).amax().clamp_min(1).item())
                order = torch.argsort((~valid).to(torch.int32), dim=-1, stable=True)[..., :cnt]
                ok = torch.gather(valid.to(torch.int32), -1, order).bool()
                idx_f = order.permute(0, 2, 1, 3).reshape(B * H, c * cnt).contiguous()
                kf = kst_bh.reshape(B * H, T, dh)
                vf = vst_bh.reshape(B * H, T, dh)
                kc = torch.gather(kf, 1, idx_f.unsqueeze(-1).expand(-1, -1, dh)).reshape(B, H, c, cnt, dh)
                vc = torch.gather(vf, 1, idx_f.unsqueeze(-1).expand(-1, -1, dh)).reshape(B, H, c, cnt, dh)
                LA = torch.einsum('bchd,bhcmd->bchm', qc, kc)
                if slot_prior is not None:
                    # 连续梯度路径：topk 只决定候选，不能让先验训练门控一直零梯度。
                    # 候选 token 的 prior bias = sum_l w_code[l] * slot_prior[kidx[l]]。
                    sph = slot_prior[:, c0:c1].permute(0, 2, 1, 3).contiguous()  # B,H,c,S
                    order_bh = order.permute(0, 2, 1, 3).contiguous().reshape(B * H, c * cnt)
                    kif = kidx_bhtk.reshape(B * H, kidx_bhtk.shape[2], K)
                    kwf = kw.permute(0, 2, 1, 3).reshape(B * H, T, K)
                    oidx = order_bh.unsqueeze(-1).expand(-1, -1, K)
                    kic = torch.gather(kif, 1, oidx).reshape(B, H, c, cnt, K)
                    kwc = torch.gather(kwf, 1, oidx).reshape(B, H, c, cnt, K)
                    pc = torch.zeros(B, H, c, cnt, device=dev, dtype=torch.float32)
                    for l in range(K):
                        pc = pc + kwc[..., l].float() * torch.gather(sph.float(), 3, kic[..., l])
                    LA = LA + pc.permute(0, 2, 1, 3).to(LA.dtype)
                LA = LA.masked_fill(~ok, neg)
                logits_list.append(LA)
                value_list.append(vc.permute(0, 2, 1, 3, 4))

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
            # 参考实现统一 fp32 softmax，避免候选大小改变时 bf16 归一化噪声掩盖门控效果。
            att = torch.softmax(logits.float(), dim=-1).to(dt)
            yc = torch.einsum('bchj,bjhd->bchd', att[..., -LB.shape[-1]:], v[:, s0:c1])
            if nA > 0:
                n_cand = logits.shape[-1] - LB.shape[-1]
                yc = yc + torch.einsum('bchm,bchmd->bchd', att[..., :n_cand], value_list[0])
            y[:, c0:c1] = yc
        out = self.out(y.reshape(B, T, d))
        self.last_aux_loss = self.cfg.recon_weight * err.mean()
        return out


class _BridgeRKM(RKMv3):
    """仅增加外部 key_delta 写键入口；其余投影、扫描与读出沿用 RKMv3。"""

    def forward(self, x, state=None, return_state=False, position_offset=0, key_delta=None):
        P = self._project(x, position_offset)
        if key_delta is not None:
            P['k'] = P['k'] + key_delta.to(dtype=P['k'].dtype)
        y, S = self._delta_scan(P, state)
        if self.cfg.use_phase and P['phi'] is not None:
            from .rkm import _rotate_pairs
            y = _rotate_pairs(y, P['phi'][:, :, None, None, :])
        out = self._readout(y, P['mode_logits'], P['out_gate'])
        self.last_aux_loss = self._aux(P['k'], P['mode_logits'])
        return (out, S) if return_state else out


@dataclass
class KeyBridgeConfig:
    top_m: int = 16
    paa_chunk: int = 64
    prior_rank: int = 32
    gate_init: float = 0.0
    detach_paa_key: bool = True
    detach_rkm_summary: bool = True


class PAAKeyBridge(nn.Module):
    """同输入配对 PAA 与 RKM 的可训练 KeyBridge alpha。

    输出为 y_rkm + y_paa。两个门控均为 0 时，严格等于相同权重的
    RKMv3(x) + V11Sparse(top_m 固定)(x)，这是所有后续消融的零点。
    """

    def __init__(self, paa_cfg: PAATableConfig, rkm_cfg: RKM3Config, bc: KeyBridgeConfig | None = None):
        super().__init__()
        bc = bc or KeyBridgeConfig()
        if paa_cfg.d_model != rkm_cfg.d_model:
            raise ValueError('alpha 版本要求 PAA 与 RKM d_model 相同')
        if paa_cfg.n_heads != rkm_cfg.n_heads:
            raise ValueError('alpha 版本要求 head 数相同（write_adapter 跨 head 共享，g 按 head/mode）')
        self.bc = bc
        self.paa = _KeyBridgePAA(paa_cfg, chunk=bc.paa_chunk, top_m=bc.top_m)
        self.rkm = _BridgeRKM(rkm_cfg)
        self.Hp, self.Hr = paa_cfg.n_heads, rkm_cfg.n_heads
        self.M = rkm_cfg.modes
        self.S = paa_cfg.basis_slots

        # k̃ (B,T,H,dhP) -> 每 (h,m) 的 R 维写键残差。
        self.write_adapter = nn.Linear(paa_cfg.d_model // paa_cfg.n_heads,
                                       rkm_cfg.modes * rkm_cfg.rank, bias=False)
        self.g_p2r = nn.Parameter(torch.full((self.Hr, self.M), float(bc.gate_init)))
        # RKM 输出摘要 -> PAA 槽位 prior。prior_out 正常初始化，唯一零门控保证首步有非零 g 梯度。
        prior_in = nn.Linear(paa_cfg.d_model, bc.prior_rank)
        prior_out = nn.Linear(bc.prior_rank, self.Hp * self.S)
        nn.init.zeros_(prior_out.bias)
        self.prior_net = nn.Sequential(prior_in, nn.GELU(), prior_out)
        self.g_r2p = nn.Parameter(torch.full((self.Hp,), float(bc.gate_init)))
        self.last_aux_loss = None

    def effective_paa_keys(self, x):
        qkv = self.paa.qkv(x).view(x.shape[0], x.shape[1], 3, self.paa.H, self.paa.dh)
        k, v = qkv[:, :, 1], qkv[:, :, 2]
        kidx, kw, krec, kerr, vidx, vw, vrec, verr = self.paa._encode(k, v)
        err = kerr + verr
        exact = err > self.paa.cfg.fallback_threshold
        kst = torch.where(exact.unsqueeze(-1), k, krec)
        # 与 PAA 实际旧码读出使用同一种有效 Key 表示。
        return self.paa._norm(kst) if self.paa.cfg.internal_norm else kst

    def forward(self, x, position_offset: int = 0, return_parts: bool = False):
        k_eff = self.effective_paa_keys(x)
        k_src = k_eff.detach() if self.bc.detach_paa_key else k_eff
        raw_delta = self.write_adapter(k_src).view(x.shape[0], x.shape[1], self.Hr, self.M, self.rkm.R)
        key_delta = self.g_p2r.view(1, 1, self.Hr, self.M, 1) * raw_delta

        r_out, r_state = self.rkm(x, position_offset=position_offset, key_delta=key_delta, return_state=True)
        r_src = r_out.detach() if self.bc.detach_rkm_summary else r_out
        prior = self.prior_net(r_src).view(x.shape[0], x.shape[1], self.Hp, self.S)
        slot_prior = self.g_r2p.view(1, 1, self.Hp, 1) * prior
        p_out = self.paa(x, slot_prior=slot_prior)
        out = r_out + p_out
        self.last_aux_loss = self.paa.last_aux_loss
        if self.rkm.last_aux_loss is not None:
            self.last_aux_loss = self.last_aux_loss + self.rkm.last_aux_loss
        if return_parts:
            return out, dict(rkm_out=r_out, paa_out=p_out, key_delta=key_delta,
                             slot_prior=slot_prior, rkm_state=r_state)
        return out
