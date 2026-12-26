"""PAA AttnEngram — quantised / compact pointer-code format (PAA-Q).

中文说明见 docs/PAA_Q.md。

与 paa_lookup.PAALookupFusion 同一数学，只改「存进 KV cache 的码」的精度：
  * 槽位索引 int16 → int8（basis_slots ≤ 128 时无损）           : 4 B → 2 B / (K=2)
  * top-k 权重 fp32 → fp16 或 fp8(e4m3)                        : 8 B → 4 B / 2 B
  * K=2 的 softmax 权重和为 1 → 只存 1 个权重，另一个 = 1 - w0  : 再省一半
  * exact 标志并入 kidx 哨兵（-1 = exact），eidx 池按需稀疏存储
  * K=1（top-1）时权重恒为 1 → 不存权重

每 token·每 head 字节：
  v1 原始  : K*(2+4)*2 + 1 + 2 = 27 B
  v2 q16   : K*1*2 + 1*2*2 = 8 B   (idx int8 + 单权重 fp16)
  v3 q8    : K*1*2 + 1*1*2 = 6 B   (idx int8 + 单权重 fp8)
  v4 top1  : 1*1*2         = 2 B   (K=1 无权重)
"""
from __future__ import annotations
import torch
from .paa import PAALookupFusion, PAATableConfig


class PAALookupFusionQ(PAALookupFusion):
    def __init__(self, cfg: PAATableConfig, q_w: str = "fp16", q_single: bool = True):
        super().__init__(cfg)
        self.q_w = q_w            # "fp16" | "fp8" | "none"
        self.q_single = q_single  # K=2 时只存一个权重

    def _wq(self, w):
        if self.q_w == "fp16":
            return w.half().float()
        if self.q_w == "fp8":
            return w.to(torch.float8_e4m3fn).float()
        return w

    def _encode(self, k, v):
        cfg = self.cfg
        Hn = k.shape[-2]
        g = torch.arange(Hn, device=k.device) % cfg.groups
        basis = self.basis[g]
        outs = []
        for x in (k, v):
            lead = x.shape[:-2]
            xf = x.reshape(-1, Hn, x.shape[-1])
            sc = torch.einsum('nhd,hsd->nhs', xf, basis)
            topv, topi = sc.topk(cfg.top_k, dim=-1)
            w = torch.softmax(topv, dim=-1)
            if cfg.top_k == 2 and self.q_single:
                w0 = self._wq(w[..., 0])
                w = torch.stack([w0, 1.0 - w0], dim=-1)
            else:
                w = self._wq(w)
            gathered = torch.gather(
                basis.unsqueeze(0).expand(xf.shape[0], -1, -1, -1), 2,
                topi.unsqueeze(-1).expand(-1, -1, -1, xf.shape[-1]))
            rec = (w.unsqueeze(-1) * gathered).sum(2)
            err = (xf - rec).pow(2).mean(-1)
            outs.append((topi.to(torch.int16).reshape(*lead, Hn, cfg.top_k),
                         w.reshape(*lead, Hn, cfg.top_k),
                         rec.reshape(*lead, Hn, x.shape[-1]),
                         err.reshape(*lead, Hn)))
        (kidx, kw, krec, kerr), (vidx, vw, vrec, verr) = outs
        return kidx, kw, krec, kerr, vidx, vw, vrec, verr


def q_bytes_per_token_head(top_k=2, slots=64, q_w="fp16", q_single=True,
                           idx_bits=8, legacy=False):
    """稳态（无 exact 回退）每 token·每 head 字节。

    legacy=True 表示 v1 原始格式：idx int16 + 权重 fp32（K 个全存）+ exact flag 1B + eidx 2B = 27B。
    """
    if legacy or (q_w == "fp32" and not q_single and top_k == 2):
        return top_k * (2 + 4) * 2 + 1 + 2
    idx_b = 1 if (idx_bits == 8) else 2
    if top_k == 1:
        w_b = 0
    else:
        w_b = {"fp16": 2, "fp8": 1, "none": 4, "fp32": 4}[q_w]
        if not q_single and top_k == 2:
            w_b *= 2
    return idx_b * top_k * 2 + w_b * 2


def q_state_bytes_total(T, H=4, dh=32, W=16, top_k=2, slots=64, q_w="fp16",
                        q_single=True, n_layers=6, B=1, legacy=False):
    """整模型 B=1 运行态字节（PAA-Q）：码 + 窗口 + pending；忽略 exact 池（训练后为 0）。"""
    cap = W - 1
    C = max(0, T - W)
    per_head = q_bytes_per_token_head(top_k, slots, q_w, q_single, legacy=legacy)
    codes = n_layers * C * H * per_head
    win = n_layers * (2 * B * H * cap * dh * 4 + 2 * B * H * dh * 4 + B)
    return dict(code_bytes=codes, window_bytes=win, total=codes + win,
                per_token=H * per_head, per_head=per_head)


if __name__ == "__main__":
    for name, cfg in [("v1 27B", dict(top_k=2, q_w="none", q_single=False, legacy=True)),
                      ("v2 q16 8B", dict(top_k=2, q_w="fp16", q_single=True)),
                      ("v3 q8 6B", dict(top_k=2, q_w="fp8", q_single=True)),
                      ("v4 top1 2B", dict(top_k=1, q_w="fp16", q_single=True))]:
        for T in (4096, 16384):
            r = q_state_bytes_total(T, **cfg)
            print(f"{name:12s} T={T:5d}: per_tok={r['per_token']:4d} B  total={r['total']/2**20:8.3f} MiB  (code {r['code_bytes']/2**20:.3f} + win {r['window_bytes']/1024:.1f} KiB)")
