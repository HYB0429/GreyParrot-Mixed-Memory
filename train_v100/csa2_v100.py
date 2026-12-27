# -*- coding: utf-8 -*-
"""CSA2（DeepSeek-V4.1-Flash 的 Compressed Sparse Attention 2）的 V100 可训练复现。
   逐行照 deepseek-ai/DeepSeek-V4.1-Flash `inference/model.py` 的 Compressor / Indexer / Attention：
   - 每层：自己的 Q（q_lora→H×head_dim，RoPE 末 rope_head_dim 维）+ 自己的 SWA KV（window 个原始 token）
   - 全局压缩分支（compress_ratio=2）：Compressor（per-channel 学习 softmax 门把 ratio 个 token 池化成 1 条 latent，RMSNorm）
     → RoPE（位置 j*ratio）→ 共享 main KV；Indexer（q 来自 qr，K=RMSNorm(wk(latent))，score=Σ_h relu(q·k)·w_h，top-k）
   - 模式：full（自己算 compressor+indexer+top-k）、reuse（复用上一 full 层的 main KV 与 top-k；自己只有 Q 和 SWA）
   - 注意力：Q 对「SWA 窗口 ∪ top-k 压缩位置」做 softmax（+ 学习到的 per-head attn_sink 逻辑值）
   - V100 适配：纯 PyTorch；不用 FP4/FP8/tilelang/DeepGEMM；大矩阵走 fp16 autocast，softmax/score/RoPE 在 fp32；
     训练用 dense mask 实现 top-k 选择；indexer 用 DSA 式 KL 蒸馏损失（主注意力在压缩位置上的分布 → indexer softmax）
"""
from __future__ import annotations
import math, sys, time
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CSA2Config:
    vocab: int = 102400
    d: int = 2048
    n_heads: int = 16
    head_dim: int = 128
    rope_head_dim: int = 32
    q_lora: int = 512
    o_groups: int = 8
    o_lora: int = 256
    window: int = 128
    compress_ratio: int = 2
    index_n_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    index_loss_weight: float = 0.1
    n_swa_layers: int = 2
    groups: int = 3
    group_size: int = 6          # 每组 6 层 = 1 Full + 5 Reuse（官方编码器配方）
    ff: int = 5376
    swiglu_limit: float = 10.0
    norm_eps: float = 1e-6
    swa_theta: float = 10000.0
    comp_theta: float = 160000.0
    rope_factor: float = 16.0
    original_seq_len: int = 65536
    max_len: int = 8192


def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast=32, beta_slow=1):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False):
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    f = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        f = f.view(1, xc.size(1), xc.size(-1))
    else:
        f = f.view(1, xc.size(1), 1, xc.size(-1))
    out = torch.view_as_real(xc * f).flatten(-2)
    return out.to(x.dtype)


def rope_full(x, freqs, inverse=False):
    """对最后 2*len(freqs) 维做 RoPE，其余维原样保留（官方是原地 copy，这里返回全张量）。"""
    rd = 2 * freqs.shape[-1]
    return torch.cat([x[..., :-rd], apply_rotary_emb(x[..., -rd:], freqs, inverse)], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim)); self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d, ff, limit=0.0):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False); self.up = nn.Linear(d, ff, bias=False); self.down = nn.Linear(ff, d, bias=False)
        self.limit = limit

    def forward(self, x):
        g = self.gate(x); u = self.up(x)
        if self.limit and self.limit > 0:
            u = u.clamp(-self.limit, self.limit); g = g.clamp(max=self.limit)
        return self.down(F.silu(g) * u)


class Compressor(nn.Module):
    """ratio 个相邻 token → 1 条 head_dim latent，per-channel 学习 softmax 门（fp32），RMSNorm。"""
    def __init__(self, cfg: CSA2Config):
        super().__init__()
        self.ratio = cfg.compress_ratio
        self.wkv = nn.Linear(cfg.d, cfg.head_dim, bias=False)
        self.wgate = nn.Linear(cfg.d, cfg.head_dim, bias=False)
        self.norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, x):                      # x: (B,T,d) fp32; T % ratio == 0
        B, T, _ = x.shape
        kv = self.wkv(x).float().unflatten(1, (-1, self.ratio))       # B,nc,r,hd
        sc = self.wgate(x).float().unflatten(1, (-1, self.ratio))     # B,nc,r,hd
        pooled = (kv * sc.softmax(dim=2)).sum(dim=2)                  # B,nc,hd
        return self.norm(pooled.float())


class Indexer(nn.Module):
    def __init__(self, cfg: CSA2Config):
        super().__init__()
        self.cfg = cfg
        self.n_heads, self.head_dim = cfg.index_n_heads, cfg.index_head_dim
        self.wq_b = nn.Linear(cfg.q_lora, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.head_dim, self.head_dim, bias=False)
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps)
        self.weights_proj = nn.Linear(cfg.d, self.n_heads, bias=False)
        self.scale = self.head_dim ** -0.5 * self.n_heads ** -0.5

    def forward(self, x, qr, latent, freqs_q, freqs_k):
        """返回 (B, T, nc) fp32 indexer 分数（未 mask），以及 indexer K（给 reuse/reindex 用）。"""
        B, T, _ = x.shape; rd = self.cfg.rope_head_dim
        q = self.wq_b(qr).float().view(B, T, self.n_heads, self.head_dim)
        k = self.k_norm(self.wk(latent).float())
        w = self.weights_proj(x.float()) * self.scale      # B,T,H
        with torch.autocast("cuda", enabled=False):        # 数值段强制 fp32（einsum 不被 autocast 成 fp16）
            q = rope_full(q, freqs_q); k = rope_full(k, freqs_k)
            s = torch.einsum("bthd,bnd->bhtn", q, k)       # B,H,T,nc (fp32)
            score = (F.relu(s) * w.permute(0, 2, 1).unsqueeze(-1)).sum(1)   # B,T,nc
        return score, k


class CSA2Layer(nn.Module):
    def __init__(self, cfg: CSA2Config, mode: str, layer_id: int):
        super().__init__()
        self.cfg = cfg; self.mode = mode; self.layer_id = layer_id
        H, hd = cfg.n_heads, cfg.head_dim
        self.wq_a = nn.Linear(cfg.d, cfg.q_lora, bias=False)
        self.q_norm = RMSNorm(cfg.q_lora, cfg.norm_eps)
        self.wq_b = nn.Linear(cfg.q_lora, H * hd, bias=False)
        self.wkv = nn.Linear(cfg.d, hd, bias=False)            # 本层 SWA KV
        self.kv_norm = RMSNorm(hd, cfg.norm_eps)
        self.wo_a = nn.Parameter(torch.randn(cfg.o_groups, cfg.o_lora, H * hd // cfg.o_groups) * 0.02)
        self.wo_b = nn.Linear(cfg.o_groups * cfg.o_lora, cfg.d, bias=False)
        self.attn_sink = nn.Parameter(torch.zeros(H))
        self.mlp_norm = RMSNorm(cfg.d, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d, cfg.ff, cfg.swiglu_limit)
        if mode == "full":
            self.compressor = Compressor(cfg); self.indexer = Indexer(cfg)

    def forward(self, x, freqs, freqs_comp, shared, cfg):
        B, T, _ = x.shape; H, hd, rd = cfg.n_heads, cfg.head_dim, cfg.rope_head_dim
        W = cfg.window
        xf = x.float()
        # ---- 投影（fp16 autocast 由外层训练循环提供；线性层自动走 fp16）----
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).float().view(B, T, H, hd)
        kvw = self.kv_norm(self.wkv(x).float())
        aux = None
        kv_comp = None; topk_mask = None; valid = None; score = None
        if self.mode == "full":
            nc = T // cfg.compress_ratio
            fcomp = freqs_comp[::cfg.compress_ratio][:nc]                 # 位置 0, r, 2r, ...
            latent = self.compressor(x)                                   # B,nc,hd (pre-rope)
            score, k_idx = self.indexer(x, qr, latent, freqs[:T], fcomp)
            clen = (torch.arange(1, T + 1, device=x.device) // cfg.compress_ratio)
            valid = torch.arange(nc, device=x.device).unsqueeze(0) < clen.unsqueeze(1)   # T,nc
            s_masked = score.masked_fill(~valid.unsqueeze(0), float("-inf"))
            k = min(cfg.index_topk, nc)
            idxs = s_masked.topk(k, dim=-1).indices
            topk_mask = torch.zeros(B, T, nc, dtype=torch.bool, device=x.device)
            topk_mask.scatter_(2, idxs, True); topk_mask &= valid.unsqueeze(0)
            shared["kv_comp"] = rope_full(latent, fcomp); shared["topk"] = topk_mask
            shared["score"] = score; shared["valid"] = valid
        elif self.mode == "reuse":
            kv_comp = shared["kv_comp"]; topk_mask = shared["topk"]; valid = shared["valid"]; score = shared["score"]
        # ---- 数值段：全部 fp32（关掉 autocast）----
        with torch.autocast("cuda", enabled=False):
            q = rope_full(q, freqs[:T])
            kvw = rope_full(kvw, freqs[:T])
            if self.mode == "full":
                kv_comp = shared["kv_comp"]
            scale = hd ** -0.5
            sw = torch.einsum("bthd,bsd->bhts", q, kvw) * scale
            it = torch.arange(T, device=x.device)
            m_w = (it.unsqueeze(1) >= it.unsqueeze(0)) & ((it.unsqueeze(1) - it.unsqueeze(0)) < W)
            sw = sw.masked_fill(~m_w.unsqueeze(0).unsqueeze(0), float("-inf"))
            parts = [sw]; vals = [kvw]
            if kv_comp is not None:
                sc = torch.einsum("bthd,bnd->bhtn", q, kv_comp) * scale
                sc = sc.masked_fill(~topk_mask.unsqueeze(1), float("-inf"))
                parts.append(sc); vals.append(kv_comp)
            all_s = torch.cat(parts, dim=-1)
            sink = self.attn_sink.view(1, H, 1, 1).expand(B, -1, T, 1)
            p = torch.softmax(torch.cat([all_s, sink], dim=-1), dim=-1)[..., :-1]
            V = torch.cat(vals, dim=1)
            o = torch.einsum("bhtk,bkd->bthd", p, V)
            o = rope_full(o, freqs[:T], inverse=True)
            G = cfg.o_groups
            og = torch.einsum("btgi,gri->btgr", o.reshape(B, T, G, -1), self.wo_a.float())
            if self.mode == "full":
                pc = p[..., T:].sum(1)                                     # B,T,nc
                tot = pc.sum(-1, keepdim=True).clamp_min(1e-12)
                tgt = torch.where(valid.unsqueeze(0), pc / tot, torch.zeros_like(pc))
                with torch.no_grad():
                    logq = torch.log_softmax(score.masked_fill(~valid.unsqueeze(0), float("-inf")), dim=-1)
                    kl = -(tgt * torch.where(tgt > 0, logq, torch.zeros_like(logq))).sum(-1)
                    has = valid.any(-1).unsqueeze(0) & (tot.squeeze(-1) > 0)
                    aux = (kl * has).sum() / has.sum().clamp_min(1)
        out = self.wo_b(og.reshape(B, T, -1).to(x.dtype))
        x = xf + out.float()
        x = x + self.mlp(self.mlp_norm(x)).float()
        return x, aux


class GreyCSA2(nn.Module):
    def __init__(self, cfg: CSA2Config):
        super().__init__()
        self.cfg = cfg
        modes = ["swa"] * cfg.n_swa_layers
        for _ in range(cfg.groups):
            modes += ["full"] + ["reuse"] * (cfg.group_size - 1)
        self.modes = modes; self.n_layers = len(modes)
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.layers = nn.ModuleList([CSA2Layer(cfg, m, i) for i, m in enumerate(modes)])
        self.norm = RMSNorm(cfg.d, cfg.norm_eps)
        self.head = nn.Linear(cfg.d, cfg.vocab, bias=False); self.head.weight = self.emb.weight
        for m in self.modules():
            if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.register_buffer("freqs_swa", precompute_freqs_cis(cfg.rope_head_dim, cfg.max_len, 0, cfg.swa_theta, 1.0), persistent=False)
        # 官方：压缩 latent 的位置是 j*ratio → 用同一张频率表的 [::ratio] 行
        self.register_buffer("freqs_comp", precompute_freqs_cis(cfg.rope_head_dim, cfg.max_len,
                                                                cfg.original_seq_len, cfg.comp_theta, cfg.rope_factor), persistent=False)

    def forward_hidden(self, ids):
        x = self.emb(ids).float()
        shared = {}
        aux_tot = 0.0; n_full = 0
        for layer in self.layers:
            x, aux = layer(x, self.freqs_swa, self.freqs_comp, shared, self.cfg)
            if aux is not None: aux_tot = aux_tot + aux; n_full += 1
        return self.norm(x), (aux_tot / max(1, n_full)) * self.cfg.index_loss_weight

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(**kw):
    cfg = CSA2Config(**kw)
    return GreyCSA2(cfg)


if __name__ == "__main__":
    for ff in (5376, 5120, 5504):
        m = build(ff=ff)
        print(f"ff={ff}: params {m.n_params()/1e6:.2f}M  layers={m.n_layers} modes={''.join(x[0] for x in m.modes)}  "
              f"layer0={sum(p.numel() for p in m.layers[0].parameters())/1e6:.2f}M full={sum(p.numel() for p in m.layers[2].parameters())/1e6:.2f}M reuse={sum(p.numel() for p in m.layers[3].parameters())/1e6:.2f}M")
    m = build().cuda().eval()
    ids = torch.randint(0, 102400, (1, 64), device="cuda")
    with torch.no_grad():
        h, aux = m.forward_hidden(ids)
    print("forward ok", h.shape, "aux", float(aux))
    # 因果性：改最后一个 token，前面的 hidden 不变
    ids2 = ids.clone(); ids2[0, -1] = (ids2[0, -1] + 1) % 102400
    with torch.no_grad():
        h2, _ = m.forward_hidden(ids2)
    print("causal diff (should be 0 on t<63):", float((h[0, :-1] - h2[0, :-1]).abs().max()), "last token diff:", float((h[0, -1] - h2[0, -1]).abs().max()))

