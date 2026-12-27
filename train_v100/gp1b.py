# -*- coding: utf-8 -*-
"""GreyParrot-1B（GreyWhale 放大版）：d=2048 · H=16 · ff=6144 · 18×RKMv3 + 1×PAA 1.1 · tied embedding(102400)"""
from __future__ import annotations
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

if "/root/work" not in sys.path:
    sys.path.insert(0, "/root/work")
from greyparrot.rkm3 import RKMv3, RKM3Config      # noqa: E402
from greyparrot.paa_v11 import PAALookupFusionV11  # noqa: E402
from greyparrot.paa import PAATableConfig          # noqa: E402


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False); self.up = nn.Linear(d, ff, bias=False); self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, kind, d, ff, rkm_kw, paa_kw, mixer_fp32=False):
        super().__init__()
        self.kind = kind
        self.mixer_fp32 = mixer_fp32
        self.norm1 = RMSNorm(d)
        self.mix = RKMv3(RKM3Config(**rkm_kw)) if kind == "rkm3" else PAALookupFusionV11(PAATableConfig(**paa_kw), chunk=512)
        self.norm2 = RMSNorm(d)
        self.mlp = SwiGLU(d, ff)

    def forward(self, x):
        h = self.norm1(x)
        if self.mixer_fp32:
            with torch.autocast(x.device.type, enabled=False):
                m = self.mix(h.float()).to(x.dtype)
        else:
            m = self.mix(h)
        x = x + m
        x = x + self.mlp(self.norm2(x))
        return x


class GreyParrot1B(nn.Module):
    def __init__(self, vocab=102400, d=2048, n_heads=16, ff=6144, layers=None, rkm_kw=None, paa_kw=None, mixer_fp32=False):
        super().__init__()
        layers = tuple(layers or (("rkm3",) * 18 + ("paa",)))
        self.cfg = dict(vocab=vocab, d=d, n_heads=n_heads, ff=ff, layers=list(layers))
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(k, d, ff, rkm_kw, paa_kw, mixer_fp32=mixer_fp32) for k in layers])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward_hidden(self, ids):
        x = self.emb(ids)
        aux = 0.0
        for b in self.blocks:
            x = b(x)
            a = getattr(b.mix, "last_aux_loss", None)
            if a is not None:
                aux = aux + a
        return self.norm(x), aux / len(self.blocks)

    def forward(self, ids):
        h, aux = self.forward_hidden(ids)
        return self.head(h), aux

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(vocab=102400, d=2048, n_heads=16, ff=6144, n_rkm=18, paa_slots=128, chunk=64, mixer_fp32=False):
    rkm_kw = dict(d_model=d, n_heads=n_heads, modes=4, rank=16, chunk=chunk, use_rope=True, use_phase=True, value_rank=16, use_qk_temp=True)
    paa_kw = dict(d_model=d, n_heads=n_heads, window=64, basis_slots=paa_slots, top_k=2, groups=4,
                  fallback_threshold=0.5, recon_weight=1.0, internal_norm=True, use_rel_pos=True)
    layers = tuple(["rkm3"] * n_rkm + ["paa"])
    return GreyParrot1B(vocab=vocab, d=d, n_heads=n_heads, ff=ff, layers=layers, rkm_kw=rkm_kw, paa_kw=paa_kw, mixer_fp32=mixer_fp32)


if __name__ == "__main__":
    m = build()
    print("params(M):", round(m.n_params() / 1e6, 2))
    print("block0:", round(sum(p.numel() for p in m.blocks[0].parameters()) / 1e6, 3), "M; paa block:", round(sum(p.numel() for p in m.blocks[-1].parameters()) / 1e6, 3), "M")
