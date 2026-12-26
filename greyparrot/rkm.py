"""Self-contained RKMv2: rank-modulated key-value memory with O(1) state.

State: S (B, M, H, R, rv). Per token: decay per head, rank-R outer write into
M mode slices, read via mode-softmax-weighted sum + gated projection.
RoPE on q/k rank pairs; phase rotation on the read at the same angle.
aux losses: reg_orth (write orthogonality) + mode_band (mode collapse penalty).
"""
from __future__ import annotations
import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class RKMConfig:
    d_model: int = 128
    n_heads: int = 4
    modes: int = 4
    rank: int = 16
    chunk: int = 64
    use_rope: bool = True
    use_phase: bool = True
    value_rank: int = 8
    reg_orth: float = 0.0
    mode_band: float = 0.0
    use_qk_temp: bool = True
    scan_impl: str = "matmul"


def _rotate_pairs(y: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent pairs of the LAST dim of y by angles phi (broadcastable).

    y: (..., 2P); phi: (..., P) with phi dims broadcast against y's lead dims.
    """
    lead = y.shape[:-1]
    P = min(phi.shape[-1], y.shape[-1] // 2)
    phi = phi[..., :P]
    yv = y.reshape(*lead, P, 2)
    c = torch.cos(phi)[..., :, None]
    s = torch.sin(phi)[..., :, None]
    x0 = yv[..., 0:1]
    x1 = yv[..., 1:2]
    out = torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
    return out.reshape(*lead, 2 * P)


class RKMv2(nn.Module):
    def __init__(self, cfg: RKMConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        d, H, M, R, rv = cfg.d_model, cfg.n_heads, cfg.modes, cfg.rank, cfg.value_rank
        self.cfg = cfg
        self.H, self.M, self.R, self.rv, self.dh = H, M, R, rv, d // H
        self.qk = nn.Linear(d, 2 * H * R)
        self.vp = nn.Linear(d, H * rv)
        self.wp = nn.Linear(d, H * M * R)
        self.a_lin = nn.Linear(d, H)
        self.mode_lin = nn.Linear(d, M)
        self.gate_lin = nn.Linear(d, H)
        self.out = nn.Linear(H * rv, d)
        self.log_temp = nn.Parameter(torch.zeros(1)) if cfg.use_qk_temp else None
        self.last_aux_loss = None

    def _angles(self, pos, device, dtype):
        # pos: LongTensor (T,) or int
        P = self.R // 2
        if isinstance(pos, int):
            pos = torch.tensor([pos], device=device)
        inv = torch.pow(10000.0, torch.arange(P, device=device, dtype=torch.float32) * -2 / max(P, 1))
        ang = pos.float()[:, None] * inv[None, :]     # (T, P)
        return ang.unsqueeze(0).to(dtype)             # (1, T, P), broadcasts over batch

    def _project(self, x: torch.Tensor, position: int):
        """x: (B, T, d). Returns q,k (B,T,H,R) [rope'd], v (B,T,H,rv),
        write (B,T,H,M,R), log_a (B,T,H), mode_logits (B,T,M),
        out_gate (B,T,H), phi (B,T,P) or None."""
        B, T, d = x.shape
        dev = x.device
        qk = self.qk(x).view(B, T, 2, self.H, self.R)
        q, k = qk[:, :, 0], qk[:, :, 1]
        v = self.vp(x).view(B, T, self.H, self.rv)
        write = self.wp(x).view(B, T, self.H, self.M, self.R)
        log_a = -F.softplus(self.a_lin(x))              # (B,T,H) in (-inf, 0)
        mode_logits = self.mode_lin(x)                   # (B,T,M)
        out_gate = torch.sigmoid(self.gate_lin(x))       # (B,T,H)
        phi = self._angles(
            torch.arange(T, device=dev) + int(position), dev, x.dtype) \
            if (self.cfg.use_rope or self.cfg.use_phase) else None
        if self.log_temp is not None:
            q = q * torch.exp(self.log_temp)
        if self.cfg.use_rope and phi is not None:
            q = _rotate_pairs(q, phi[:, :, None, :])
            k = _rotate_pairs(k, phi[:, :, None, :])
        return q, k, v, write, log_a, mode_logits, out_gate, phi

    def _readout(self, y: torch.Tensor, mode_logits: torch.Tensor,
                 out_gate: torch.Tensor) -> torch.Tensor:
        """y: (B,T,M,H,rv); mode_logits: (B,T,M); out_gate: (B,T,H) -> (B,T,d)."""
        w = torch.softmax(mode_logits, dim=-1)                       # (B,T,M)
        y = (y * w[:, :, :, None, None]).sum(dim=2)                  # (B,T,H,rv)
        y = y * out_gate[..., None]
        B, T = y.shape[0], y.shape[1]
        return self.out(y.reshape(B, T, self.H * self.rv))

    def _delta(self, k, v, write):
        # k (B,H,R); write (B,H,M,R); v (B,H,rv) -> (B,M,H,R,rv)
        return torch.einsum('bhr,bhmr,bhv->bmhrv', k, write, v)

    def _matmul_scan(self, q, k, v, write, log_a, state):
        """Chunkwise dual of the affine scan; no per-token rank×value state."""
        T = q.size(1)
        outputs = []
        for start in range(0, T, max(1, int(self.cfg.chunk))):
            end = min(T, start + max(1, int(self.cfg.chunk)))
            # (B,H,M,C,R) and (B,H,C,rv); broadcast values across modes.
            keys = (k[:, start:end, :, None, :] * write[:, start:end]).permute(0, 2, 3, 1, 4)
            queries = q[:, start:end].transpose(1, 2).unsqueeze(2)
            values = v[:, start:end].transpose(1, 2).unsqueeze(2)
            pref = log_a[:, start:end].float().transpose(1, 2).cumsum(-1)
            p = torch.arange(end - start, device=q.device)
            log_decay = (pref.unsqueeze(-1) - pref.unsqueeze(-2)).masked_fill(p[:, None] < p[None, :], float('-inf'))
            decay = log_decay.exp().to(keys.dtype).unsqueeze(2)
            carry = state.transpose(1, 2).to(keys.dtype)
            prefix_scale = pref.exp().to(keys.dtype)[:, :, None, :, None]
            within = ((queries @ keys.transpose(-1, -2)) * decay) @ values
            outputs.append((within + (queries @ carry) * prefix_scale).permute(0, 3, 2, 1, 4))
            tail = decay[..., -1, :, None]
            state = ((keys * tail).transpose(-1, -2) @ values + carry * prefix_scale[..., -1:, :]).transpose(1, 2)
        return torch.cat(outputs, dim=1), state.contiguous()

    def forward(self, x, state=None, return_state=False, position_offset=0):
        B, T, d = x.shape
        q, k, v, write, log_a, mode_logits, out_gate, phi = self._project(x, position_offset)
        a = torch.exp(log_a)                                          # (B,T,H)
        S = state if state is not None else x.new_zeros(B, self.M, self.H, self.R, self.rv)
        if self.cfg.scan_impl == 'matmul':
            y, S = self._matmul_scan(q, k, v, write, log_a, S)
        else:
            y, S = self._affine_scan(q, k, v, write, a, S)
        if self.cfg.use_phase and phi is not None:
            y = _rotate_pairs(y, phi[:, :, None, None, :])
        out = self._readout(y, mode_logits, out_gate)
        self.last_aux_loss = self._aux(write, mode_logits)
        return (out, S) if return_state else out

    def _affine_scan(self, q, k, v, write, a, S):
        T = q.size(1)
        # Chunked associative scan over affine transitions S_t = a_t*S_{t-1}+D_t.
        # Within each chunk, Hillis-Steele prefix composition takes log2(C)
        # vectorized stages; chunks are then chained through their boundary state.
        chunk = max(1, int(self.cfg.chunk))
        ys = []
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            ac = a[:, start:end]                                      # (B,C,H)
            dc = torch.einsum('bthr,bthmr,bthv->btmhrv',
                              k[:, start:end], write[:, start:end], v[:, start:end])
            C = end - start
            offset = 1
            while offset < C:
                prev_a = torch.cat([torch.ones_like(ac[:, :offset]), ac[:, :-offset]], dim=1)
                prev_d = torch.cat([torch.zeros_like(dc[:, :offset]), dc[:, :-offset]], dim=1)
                dc = dc + ac[:, :, None, :, None, None] * prev_d
                ac = ac * prev_a
                offset <<= 1
            states = dc + ac[:, :, None, :, None, None] * S[:, None]
            S = states[:, -1]
            ys.append(torch.einsum('bthr,btmhrv->btmhv', q[:, start:end], states))
        return torch.cat(ys, dim=1), S.contiguous()

    def step(self, x_t, state=None, position=0):
        with torch.no_grad():
            q, k, v, write, log_a, mode_logits, out_gate, phi = self._project(x_t, int(position))
            a = torch.exp(log_a)                                       # (B,1,H)
            B = x_t.shape[0]
            S = state if state is not None else x_t.new_zeros(B, self.M, self.H, self.R, self.rv)
            S = S * a[:, 0].view(B, 1, self.H, 1, 1)
            S = S + self._delta(k[:, 0], v[:, 0], write[:, 0])
            y = torch.einsum('bhr,bmhrd->bmhd', q[:, 0], S).unsqueeze(1)
            if self.cfg.use_phase and phi is not None:
                y = _rotate_pairs(y, phi[:, :1, None, None, :])
            out = self._readout(y, mode_logits[:, :1], out_gate[:, :1])
        return out, S

    def _aux(self, write: torch.Tensor, mode_logits: torch.Tensor):
        loss = x = None
        cfg = self.cfg
        if cfg.reg_orth > 0:
            w = write / (write.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
            g = torch.einsum('bthmr,bthnr->bthmn', w, w)               # (B,T,H,M,M)
            eye = torch.eye(self.M, device=g.device).expand(g.shape)
            orth = ((g - eye) ** 2).mean()
            loss = cfg.reg_orth * orth
        if cfg.mode_band > 0:
            p = torch.softmax(mode_logits, -1)
            band = ((p - 1.0 / self.M) ** 2).sum(-1).mean()
            loss = band if loss is None else loss + cfg.mode_band * band
        return loss
