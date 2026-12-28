# -*- coding: utf-8 -*-
"""RKMv3 — 真正多时间尺度 + delta 纠错写入（含可开关的惊讶门控），仍是 O(1) 状态、chunk 并行。

相对 RKMv2（发布版）的改动：
  1. **修掉多时间尺度的 bug**：v2 里 `a_lin` 只产出 H 个 decay，M 个模式共享；v3 每个 (head, mode) 独立
     `a_{h,m,t} = exp(-softplus(a_lin(x) + bias_{h,m}))`，bias 按 log 间隔铺开（decay_lo..decay_hi）→ 快库/慢库真正分离。
  2. **per-(h,m) 写入门控 β**（sigmoid，bias 初始 +4 ≈ 1，初始化等价加性写）。
  3. **Delta 纠错写入**：每个库先读预测 `p = S^T k`，再写残差 `v − γ·a·p`：
        S_t = a_t S_{t-1} + β_t k_t (v_t − γ a_t S_{t-1}^T k_t)^T
     γ 为 per-(h,m) 可学标量，**初始 0** → 初始化时严格退化为加性写（= v2 的行为）；γ=1 时就是 gated delta rule（GDN 是它的单模式特例）。
     chunk 并行用 WY/三角求解（(I+γL)U = RHS，C×C 上三角/下三角 solve，O(C^2) per chunk）。
  4. **惊讶门控（可开关）**：β̃ = β · 2σ(s_m (‖v − γ p‖ − τ_m))，s 初始 0（→ 门=1，不改变初始化），输入与"预测误差"共同决定写入强度。
  5. per-(h,m) 的 value 投影 v_m（v2 是所有库共享一个 v）。
  6. 其余保留：q 的 RoPE / 输出相位旋转、mode softmax 加权读出、out_gate、(可选) 短卷积 / SwiGLU 读出默认关。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .rkm import RKMv2, RKMConfig, _rotate_pairs


@dataclass
class RKM3Config(RKMConfig):
    modes: int = 4
    rank: int = 16
    conv_k: int = 0               # 0 = off（默认只开 Δ 相关改动，便于消融）
    swiglu_readout: bool = False
    delta: bool = True            # 是否启用 Δ 纠错（γ 可学，初始 0）
    # True: 始终走 delta 扫描（gamma=0 时输出退化为加性写，且 gamma 可收梯度）；
    # False: 始终加性写；None: 保留旧版兼容行为，按 gamma>0 自动选择路径。
    # 将“走哪条计算路径”与“gamma 当前数值”解耦，避免 gamma=0 时梯度无法把门推开。
    delta_path: bool | None = None
    # exact：下三角方程精确求解；neumann2：仅用于旧版兼容/性能消融。
    delta_solver: str = "exact"
    per_mode_v: bool = True
    decay_lo: float = 0.5
    decay_hi: float = 0.99
    beta_bias: float = 4.0        # sigmoid(4)≈0.982 ≈ 1


class RKMv3(RKMv2):
    def __init__(self, cfg: RKM3Config):
        super().__init__(cfg)                    # 建 qk / wp / a_lin / mode_lin / gate_lin / out / log_temp
        d, H, M, R, rv = cfg.d_model, cfg.n_heads, cfg.modes, cfg.rank, cfg.value_rank
        self.a_lin = nn.Linear(d, H * M)         # (修 bug) per-(h,m) decay
        self.beta_lin = nn.Linear(d, H * M)      # per-(h,m) 写入强度
        nn.init.zeros_(self.beta_lin.bias)
        self.beta_bias = nn.Parameter(torch.full((H, M), float(cfg.beta_bias)))
        dts = torch.exp(torch.linspace(math.log(cfg.decay_lo), math.log(cfg.decay_hi), M))
        bias = torch.log(1.0 / dts - 1.0)        # softplus(b)= -log(dt) → dt
        self.decay_bias = nn.Parameter(bias.view(1, M).expand(H, M).clone().contiguous())
        # per-(h,m) value
        if cfg.per_mode_v:
            self.vp = nn.Linear(d, H * M * rv)
        # Δ gate γ (init 0)  per (h,m)
        self.delta_gate = nn.Parameter(torch.zeros(H, M))   # γ = clamp(raw, 0, 1)：init=0（加性写），clamp 内梯度直通
        self._delta_active = False
        self.refresh_delta_active()
        # optional short conv
        if cfg.conv_k and cfg.conv_k > 1:
            k = int(cfg.conv_k)
            self.conv_q = nn.Conv1d(H * R, H * R, k, groups=H * R, bias=False)
            self.conv_k = nn.Conv1d(H * R, H * R, k, groups=H * R, bias=False)
            self.conv_v = nn.Conv1d(H * rv, H * rv, k, groups=H * rv, bias=False)
            for cv in (self.conv_q, self.conv_k, self.conv_v):
                nn.init.zeros_(cv.weight); cv.weight.data[..., -1] = 1.0
        if getattr(cfg, "swiglu_readout", False):
            self.r_gate = nn.Linear(H * rv, H * rv); self.r_up = nn.Linear(H * rv, H * rv)

    def refresh_delta_active(self):
        """刷新是否走 delta 计算路径。

        delta_path=True/False 显式指定路径；delta_path=None 时保留 1.1 的按 gamma 自动选择。
        注意：训练若希望 gamma 从 0 开始学习，应显式设 delta_path=True，否则加性路径里 gamma 无有效梯度。
        """
        enabled = bool(getattr(self.cfg, "delta", True))
        mode = getattr(self.cfg, "delta_path", None)
        if mode is True:
            self._delta_active = enabled
        elif mode is False:
            self._delta_active = False
        else:
            gmax = float(torch.clamp(self.delta_gate.detach(), 0.0, 1.0).max())
            self._delta_active = enabled and gmax > 0.0
        return self._delta_active

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # 旧实现加载 checkpoint 后可能保留旧的 False，导致 gamma>0 却静默走加性路径。
        ret = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.refresh_delta_active()
        return ret

    # ---------------- projections ----------------
    def _conv(self, z, cv):
        k = cv.kernel_size[0]
        return cv(F.pad(z.transpose(1, 2), (k - 1, 0)))[..., :z.shape[1]].transpose(1, 2)

    def _project(self, x, position):
        B, T, d = x.shape
        dev = x.device
        qk = self.qk(x).reshape(B, T, 2, self.H, self.R)
        q, k = qk[:, :, 0], qk[:, :, 1]
        if getattr(self.cfg, "conv_k", 0) > 1:
            q = self._conv(q.reshape(B, T, -1), self.conv_q).reshape(B, T, self.H, self.R)
            k = self._conv(k.reshape(B, T, -1), self.conv_k).reshape(B, T, self.H, self.R)
        M, rv = self.M, self.rv
        if getattr(self.cfg, "per_mode_v", True):
            v = self.vp(x).view(B, T, self.H, M, rv)
        else:
            v = self.vp(x).view(B, T, self.H, rv).unsqueeze(3).expand(-1, -1, -1, M, -1)
        if getattr(self.cfg, "conv_k", 0) > 1:
            v0 = v[:, :, :, 0].reshape(B, T, -1)
            v0 = self._conv(v0, self.conv_v).reshape(B, T, self.H, rv)
            v = v0.unsqueeze(3).expand(-1, -1, -1, M, -1).contiguous()
        write = self.wp(x).view(B, T, self.H, M, self.R)        # per-mode key (B,T,H,M,R)
        log_a = -F.softplus(self.a_lin(x).view(B, T, self.H, M) + self.decay_bias)          # (B,T,H,M)
        beta = torch.sigmoid(self.beta_lin(x).view(B, T, self.H, M) + self.beta_bias)       # (B,T,H,M)
        mode_logits = self.mode_lin(x)
        out_gate = torch.sigmoid(self.gate_lin(x))
        pos = torch.arange(T, device=dev) + position  # position 可为图内更新的 GPU 标量
        phi = self._angles(pos, dev, x.dtype) if (self.cfg.use_rope or self.cfg.use_phase) else None
        if self.log_temp is not None:
            q = q * torch.exp(self.log_temp)
        if self.cfg.use_rope and phi is not None:
            q = _rotate_pairs(q, phi[:, :, None, :])
        return dict(q=q, k=write, v=v, log_a=log_a, beta=beta, mode_logits=mode_logits,
                    out_gate=out_gate, phi=phi)

    # ---------------- chunked gated-delta scan ----------------
    def _delta_scan(self, P, state):
        q, K, V, log_a, beta = P["q"], P["k"], P["v"], P["log_a"], P["beta"]
        B, T, H, M, R = K.shape; rv = V.shape[-1]; dev = K.device
        C = max(1, int(self.cfg.chunk))
        gamma = torch.clamp(self.delta_gate, 0.0, 1.0).view(1, H, M, 1, 1)
        delta_on = self._delta_active
        S = state if state is not None else K.new_zeros(B, H, M, R, rv)
        ys = []
        for st in range(0, T, C):
            en = min(T, st + C); c = en - st
            Kc = F.normalize(K[:, st:en].permute(0, 2, 3, 1, 4).float(), dim=-1)   # B,H,M,c,R
            Vc = V[:, st:en].permute(0, 2, 3, 1, 4).float()                        # B,H,M,c,rv
            Qc = q[:, st:en].transpose(1, 2).unsqueeze(2).float()                  # B,H,1,c,R (broadcast over M)
            cl = log_a[:, st:en].permute(0, 2, 3, 1).float().cumsum(-1)            # B,H,M,c
            bc = beta[:, st:en].permute(0, 2, 3, 1).float()                        # B,H,M,c
            ar = torch.arange(c, device=dev)
            tri = ar[:, None] >= ar[None, :]
            epos = torch.exp(cl)
            # 只在下三角做 exp：上三角差分 >0、可 >88 → exp=inf，再 ×tri(0) 变 NaN（1B NaN 根因；chunk=128 更易触发）
            dec_full = torch.exp((cl.unsqueeze(-1) - cl.unsqueeze(-2)).masked_fill(~tri, float("-inf")))
            KS = Kc @ S.float()                                                    # B,H,M,c,rv
            U = bc.unsqueeze(-1) * Vc                                              # 加性写（γ=0 → 最终 U）
            if delta_on:
                KQ = torch.cat([Kc, Qc.expand(-1, -1, M, -1, -1)], dim=-2)        # B,H,M,2c,R：KK 与 QK 合并成一次 matmul
                KKQ = KQ @ Kc.transpose(-1, -2)                                    # B,H,M,2c,c
                KK, QK = KKQ[:, :, :, :c], KKQ[:, :, :, c:]
                L = bc.unsqueeze(-1) * (dec_full * (ar[:, None] > ar[None, :])) * KK
                rhs = U - gamma * bc.unsqueeze(-1) * epos.unsqueeze(-1) * KS
                solver = getattr(self.cfg, "delta_solver", "exact")
                if solver == "exact":
                    # (I + γL)U = rhs。L 严格下三角，精确解对任意 γ∈[0,1] 成立。
                    eye = torch.eye(c, device=dev, dtype=rhs.dtype).view(1, 1, 1, c, c)
                    U = torch.linalg.solve_triangular(eye + gamma * L, rhs, upper=False)
                elif solver == "neumann2":
                    Lr = L @ rhs
                    U = rhs - gamma * Lr + (gamma * gamma) * (L @ Lr)  # 仅小 γ 近似
                else:
                    raise ValueError(f"未知 delta_solver={solver!r}，可选 exact / neumann2")
            else:
                QK = Qc @ Kc.transpose(-1, -2)                                     # B,H,M,c,c
            yc = epos.unsqueeze(-1) * (Qc @ S.float()) + (dec_full * QK) @ U       # B,H,M,c,rv
            ys.append(yc)
            S = (torch.exp(cl[:, :, :, -1]).unsqueeze(-1).unsqueeze(-1) * S.float()
                 + Kc.transpose(-1, -2) @ (torch.exp(cl[:, :, :, -1:] - cl).unsqueeze(-1) * U))
            S = S.to(K.dtype)
        y = torch.cat(ys, dim=-2).permute(0, 3, 2, 1, 4)                           # B,T,M,H,rv
        return y, S

    # ---------------- sequential reference (for tests) ----------------
    def forward_seq(self, x, state=None, position_offset=0, return_state=False):
        B, T, d = x.shape
        P = self._project(x, position_offset)
        q, K, V, a, beta = P["q"], P["k"], P["v"], P["log_a"].exp(), P["beta"]
        H, M = self.H, self.M
        gamma = torch.clamp(self.delta_gate, 0.0, 1.0).view(1, H, M) if self._delta_active else torch.zeros(1, H, M, device=x.device)
        S = state if state is not None else K.new_zeros(B, H, M, self.R, self.rv)
        outs = []
        for t in range(T):
            k_t = F.normalize(K[:, t].float(), dim=-1).to(K.dtype)   # B,H,M,R
            v_t = V[:, t]                                  # B,H,M,rv
            a_t = a[:, t].unsqueeze(-1).unsqueeze(-1)      # B,H,M,1,1
            p_t = torch.einsum('bhmr,bhmrv->bhmv', k_t, S)  # B,H,M,rv
            u_t = v_t - gamma.unsqueeze(-1) * a_t.squeeze(-1) * p_t
            S = a_t * S + beta[:, t].unsqueeze(-1).unsqueeze(-1) * torch.einsum('bhmr,bhmv->bhmrv', k_t, u_t)
            y_t = torch.einsum('bhr,bhmrv->bmhv', q[:, t], S)
            outs.append(y_t)
        y = torch.stack(outs, dim=1)
        if self.cfg.use_phase and P["phi"] is not None:
            y = _rotate_pairs(y, P["phi"][:, :, None, None, :])
        out = self._readout(y, P["mode_logits"], P["out_gate"])
        self.last_aux_loss = self._aux(P["k"], P["mode_logits"])
        return (out, S) if return_state else out

    @torch.no_grad()
    def step(self, x_t, state=None, position=0):
        """RKMv3 单 token decode；状态布局与 chunk forward 同为 (B,H,M,R,rv)。"""
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(1)
        if x_t.ndim != 3 or x_t.shape[1] != 1:
            raise ValueError(f"step 需要 (B,1,D) 或 (B,D)，收到 {tuple(x_t.shape)}")
        B = x_t.shape[0]
        P = self._project(x_t, position)
        K, V = P["k"][:, 0], P["v"][:, 0]
        S = state if state is not None else K.new_zeros(B, self.H, self.M, self.R, self.rv)
        Sf = S.float()
        k_t = F.normalize(K.float(), dim=-1)
        a_t = P["log_a"][:, 0].float().exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = P["beta"][:, 0].float().unsqueeze(-1).unsqueeze(-1)
        gamma = (torch.clamp(self.delta_gate, 0.0, 1.0).float().view(1, self.H, self.M, 1)
                 if self._delta_active else K.new_zeros(1, self.H, self.M, 1).float())
        pred = torch.einsum("bhmr,bhmrv->bhmv", k_t, Sf)
        u_t = V.float() - gamma * a_t.squeeze(-1) * pred
        S = (a_t * Sf + beta_t * torch.einsum("bhmr,bhmv->bhmrv", k_t, u_t)).to(K.dtype)
        y = torch.einsum("bhr,bhmrv->bmhv", P["q"][:, 0].float(), S.float()).unsqueeze(1)
        if self.cfg.use_phase and P["phi"] is not None:
            y = _rotate_pairs(y, P["phi"][:, :, None, None, :])
        out = self._readout(y, P["mode_logits"], P["out_gate"])
        self.last_aux_loss = self._aux(P["k"], P["mode_logits"])
        return out, S

    def forward(self, x, state=None, return_state=False, position_offset=0):
        P = self._project(x, position_offset)
        y, S = self._delta_scan(P, state)
        if self.cfg.use_phase and P["phi"] is not None:
            y = _rotate_pairs(y, P["phi"][:, :, None, None, :])
        out = self._readout(y, P["mode_logits"], P["out_gate"])
        self.last_aux_loss = self._aux(P["k"], P["mode_logits"])
        return (out, S) if return_state else out
