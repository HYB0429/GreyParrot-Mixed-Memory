# -*- coding: utf-8 -*-
"""GreyParrot-1B + Block AttnRes（Kimi "Attention Residuals" arXiv:2603.15031 的 Block 版）
   4 层块 = 3×RKMv3 + 1×PAA 1.1，5 个块堆叠（20 层）；残差改为 block 级 softmax 深度注意力：
   h_l = Σ_i softmax_i(w_l · RMSNorm(v_i)) v_i，v_i ∈ {嵌入 b0, 已完成块 b1..bn-1, 块内部分和}。
"""
from __future__ import annotations
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

if "/root/work" not in sys.path:
    sys.path.insert(0, "/root/work")
from greyparrot.rkm3 import RKMv3, RKM3Config      # noqa: E402
from greyparrot.rkm import RKMv2, RKMConfig        # noqa: E402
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


def block_attn_res(blocks, partial, q, key_norm):
    """blocks: list/tuple of (B,T,d) 已完成的块表示（含 b0=嵌入）；partial: (B,T,d) 或 None；q: (d,) 伪查询"""
    if isinstance(blocks, list):
        blocks = tuple(blocks)
    V = torch.stack(blocks if partial is None else list(blocks) + [partial], 0)   # (n,B,T,d)
    K = key_norm(V)
    logits = torch.einsum('d,nbtd->nbt', q, K)
    w = torch.softmax(logits, dim=0)
    return torch.einsum('nbt,nbtd->btd', w, V)


class ARLayer(nn.Module):
    """一层 = mixer + mlp（不含残差；残差由 Block AttnRes 负责）"""
    def __init__(self, kind, d, ff, rkm_kw, paa_kw, mixer_fp32=False, rkm_kind="rkm3"):
        super().__init__()
        self.kind = kind; self.mixer_fp32 = mixer_fp32
        if kind == "paa":
            self.mix = PAALookupFusionV11(PAATableConfig(**paa_kw), chunk=512)
        elif rkm_kind == "rkm2":
            self.mix = RKMv2(RKMConfig(**rkm_kw))
        else:
            self.mix = RKMv3(RKM3Config(**rkm_kw))
        self.mix_norm = RMSNorm(d); self.mlp_norm = RMSNorm(d); self.mlp = SwiGLU(d, ff)

    def mix_out(self, h):
        hh = self.mix_norm(h)
        if self.mixer_fp32:
            with torch.autocast(h.device.type, enabled=False):
                return self.mix(hh.float()).to(hh.dtype)
        return self.mix(hh)


class GreyParrot1BAR(nn.Module):
    def __init__(self, vocab=102400, d=2048, n_heads=16, ff=5120, n_blocks=5, block=("rkm3", "rkm3", "rkm3", "paa"),
                 rkm_kw=None, paa_kw=None, mixer_fp32=True, rkm_kind="rkm3"):
        super().__init__()
        self.block_kinds = tuple(block); self.layers_per_block = len(block); self.n_blocks = n_blocks
        self.cfg = dict(arch="gp1b_attnres", vocab=vocab, d=d, n_heads=n_heads, ff=ff, n_blocks=n_blocks, block=list(block), rkm_kind=rkm_kind)
        self.emb = nn.Embedding(vocab, d)
        kinds = list(block) * n_blocks
        self.layers = nn.ModuleList([ARLayer(k, d, ff, rkm_kw, paa_kw, mixer_fp32=mixer_fp32, rkm_kind=rkm_kind) for k in kinds])
        L = len(kinds)
        self.mix_q = nn.Parameter(torch.randn(L, d) * 0.02)     # 每个子层的伪查询 w_l ∈ R^d
        self.mlp_q = nn.Parameter(torch.randn(L, d) * 0.02)
        self.mix_key_norm = nn.ModuleList([RMSNorm(d) for _ in range(L)])
        self.mlp_key_norm = nn.ModuleList([RMSNorm(d) for _ in range(L)])
        self.final_q = nn.Parameter(torch.randn(d) * 0.02)
        self.final_key_norm = RMSNorm(d)
        self.norm = RMSNorm(d)
        self.ar_ckpt = False                                    # True: 对 attn_res 做梯度检查点（省 ~3.4GB 显存）
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward_hidden(self, ids):
        x = self.emb(ids)
        if torch.is_autocast_enabled():                      # 嵌入输出转 fp16，AttnRes 的 stack/norm 少占一半显存
            try:
                x = x.to(torch.get_autocast_dtype("cuda"))
            except Exception:
                x = x.to(torch.get_autocast_gpu_dtype())
        blocks = [x]; partial = None; aux = 0.0
        for li, layer in enumerate(self.layers):
            if li % self.layers_per_block == 0 and partial is not None:
                blocks.append(partial); partial = None
            h = self._ar(blocks, partial, self.mix_q[li], self.mix_key_norm[li])
            out = layer.mix_out(h)
            a = getattr(layer.mix, "last_aux_loss", None)
            if a is not None: aux = aux + a
            partial = out if partial is None else partial + out
            h = self._ar(blocks, partial, self.mlp_q[li], self.mlp_key_norm[li])
            out = layer.mlp(layer.mlp_norm(h))
            partial = partial + out
        h = block_attn_res(blocks, partial, self.final_q, self.final_key_norm)
        return self.norm(h), aux / len(self.layers)

    def _ar(self, blocks, partial, q, kn):
        if self.ar_ckpt and torch.is_grad_enabled():
            return _ckpt(block_attn_res, tuple(blocks), partial, q, kn, use_reentrant=False)
        return block_attn_res(blocks, partial, q, kn)

    def forward(self, ids):
        h, aux = self.forward_hidden(ids)
        return self.head(h), aux

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def build(vocab=102400, d=2048, n_heads=16, ff=5120, n_blocks=5, block=("rkm3", "rkm3", "rkm3", "paa"), paa_slots=128, chunk=128,
          mixer_fp32=True, rkm_kind="rkm3"):
    rkm_kw = dict(d_model=d, n_heads=n_heads, modes=4, rank=16, chunk=chunk, use_rope=True, use_phase=True, value_rank=16, use_qk_temp=True)
    paa_kw = dict(d_model=d, n_heads=n_heads, window=64, basis_slots=paa_slots, top_k=2, groups=4,
                  fallback_threshold=0.5, recon_weight=1.0, internal_norm=True, use_rel_pos=True)
    return GreyParrot1BAR(vocab=vocab, d=d, n_heads=n_heads, ff=ff, n_blocks=n_blocks, block=tuple(block), rkm_kw=rkm_kw, paa_kw=paa_kw,
                          mixer_fp32=mixer_fp32, rkm_kind=rkm_kind)


if __name__ == "__main__":
    for ff, nb in ((5120, 5), (6144, 4), (6144, 5)):
        m = build(ff=ff, n_blocks=nb)
        print(f"ff={ff} blocks={nb} layers={nb*4}: params {m.n_params()/1e6:.2f}M  (emb {102400*2048/1e6:.1f}M, layer0 {sum(p.numel() for p in m.layers[0].parameters())/1e6:.2f}M, paa layer {sum(p.numel() for p in m.layers[3].parameters())/1e6:.2f}M)")
