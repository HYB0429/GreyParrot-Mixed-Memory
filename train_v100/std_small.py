# -*- coding: utf-8 -*-
"""锚点：同参数量标准 Transformer（Llama 式：pre-RMSNorm + RoPE + full causal attention + SwiGLU）"""
import torch, torch.nn as nn, torch.nn.functional as F
from csa2_v100 import RMSNorm, SwiGLU


def rope(x, cos, sin):
    # x: (B,H,T,D), rotate half-split pairs (Llama style)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class StdBlock(nn.Module):
    def __init__(self, d, H, ff, max_len=4096, theta=10000.0):
        super().__init__()
        self.H = H; self.dh = d // H
        self.n1 = RMSNorm(d); self.n2 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False); self.wk = nn.Linear(d, d, bias=False); self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False); self.mlp = SwiGLU(d, ff)
        inv = 1.0 / (theta ** (torch.arange(0, self.dh, 2, dtype=torch.float32) / self.dh))
        t = torch.arange(max_len, dtype=torch.float32)
        ang = torch.outer(t, inv)
        self.register_buffer("cos", ang.cos().unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer("sin", ang.sin().unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.wk(h).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.wv(h).view(B, T, self.H, self.dh).transpose(1, 2)
        q = rope(q, self.cos[:, :, :T], self.sin[:, :, :T]); k = rope(k, self.cos[:, :, :T], self.sin[:, :, :T])
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # (B,H,T,dh)
        o = o.transpose(1, 2).reshape(B, T, D)
        x = x + self.wo(o)
        x = x + self.mlp(self.n2(x))
        return x


class StdTransformer(nn.Module):
    def __init__(self, vocab=102400, d=512, n_heads=8, ff=1280, n_layers=9, max_len=4096):
        super().__init__()
        self.cfg = dict(arch="std", vocab=vocab, d=d, n_heads=n_heads, ff=ff, n_layers=n_layers)
        self.emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([StdBlock(d, n_heads, ff, max_len) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False); self.head.weight = self.emb.weight
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward_hidden(self, ids):
        x = self.emb(ids)
        for l in self.layers: x = l(x)
        return self.norm(x), 0.0

    def forward(self, ids):
        h, aux = self.forward_hidden(ids)
        return self.head(h), aux

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(**kw):
    return StdTransformer(**kw)


if __name__ == "__main__":
    for nl in (9, 10):
        m = build(n_layers=nl); print(f"std n_layers={nl}: {m.n_params()/1e6:.2f}M")
