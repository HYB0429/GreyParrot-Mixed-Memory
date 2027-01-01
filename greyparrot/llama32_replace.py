# -*- coding: utf-8 -*-
"""Llama-3.2-1B 部分层注意力替换（扩充实验）：把选中的 self-attn 层换成 RKMv2 / PAA 查表 KV / 共享表。

Llama-3.2-1B：16 层，hidden 2048，32 q-head，8 kv-head（GQA），head_dim 64，vocab 128256，tied emb。
全部 16 层都是标准 full attention → 任选层替换即可（没有 GDN 那种线性层）。
复用原 LlamaModel.forward（RoPE / causal mask 由原模型处理），只把选中的 layer 换成 ReplacedLayer。
"""
from __future__ import annotations

import os

import torch
from torch import nn

from .paa import PAALookupFusion, PAATableConfig
from .rkm import RKMv2, RKMConfig
from .paa_shared import SharedPAAProducer, SharedPAAReader
from .paa_pq import AttnEngramPQ, PAAPQConfig

LLAMA_PATH = os.environ.get("GREYLLAMA_BASE", "meta-llama/Llama-3.2-1B")
N_LAYERS = 16

RKM_KW = dict(d_model=2048, n_heads=8, modes=4, rank=16, chunk=128,
              use_rope=True, use_phase=True, value_rank=16,
              reg_orth=1.0, mode_band=1.0, use_qk_temp=True)
PAA_KW = dict(d_model=2048, n_heads=8, window=64, basis_slots=64, top_k=2,
              groups=4, fallback_threshold=0.5, recon_weight=1.0,
              internal_norm=True, use_rel_pos=True)
# AttnEngram-PQ：head_dim=256，8 子空间 × 256 码（子维 32），每 token·head 19 B
PAA_PQ_KW = dict(d_model=2048, n_heads=8, window=64, pq_subspaces=8, pq_codes=256,
                 pq_stages=1, fallback_threshold=0.5, recon_weight=1.0,
                 internal_norm=True, use_rel_pos=True)

SPECS = {
    "paa1": {15: "paa"},                                  # 最后 1 层 → PAA 查表
    "paa2": {14: "paa", 15: "paa"},                        # 最后 2 层 → PAA
    "paa3": {13: "paa", 14: "paa", 15: "paa"},             # 最后 3 层 → PAA
    "paa1pq": {15: "paapq"},                               # AttnEngram-PQ：最后 1 层
    "rkmpq": {13: "rkm", 14: "rkm", 15: "paapq"},          # RKMv2×2 + AttnEngram-PQ
    "rkm2": {14: "rkm", 15: "rkm"},                        # 最后 2 层 → RKMv2
    "rkm3": {13: "rkm", 14: "rkm", 15: "rkm"},             # 最后 3 层 → RKMv2
    "mix3": {13: "rkm", 14: "rkm", 15: "paa"},             # RKM2 + PAA1（3 层）
    "paa3s": {13: "paa_prod", 14: "paa_read", 15: "paa_read"},   # 3 层共享 1 张 PAA KV 表
}


def parse_spec(spec):
    if isinstance(spec, str) and spec in SPECS:
        return dict(SPECS[spec])
    if isinstance(spec, dict):
        return dict(spec)
    out = {}
    for tok in str(spec).split(","):
        tok = tok.strip()
        if ":" in tok:
            i, k = tok.split(":")
            out[int(i)] = k.strip()
    return out


def _init_small(m):
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    if hasattr(m, "out") and isinstance(m.out, nn.Linear):
        nn.init.zeros_(m.out.weight)
        if m.out.bias is not None:
            nn.init.zeros_(m.out.bias)


class ReplacedLayer(nn.Module):
    """与 LlamaDecoderLayer 相同调用签名；token mixer 换成 RKMv2 / PAA / 共享表 reader。"""

    def __init__(self, kind, old_layer, mixer):
        super().__init__()
        self.kind = kind
        self.input_layernorm = old_layer.input_layernorm
        self.post_attention_layernorm = old_layer.post_attention_layernorm
        self.mlp = old_layer.mlp
        self.mixer = mixer
        self.last_aux = None

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                cache=None, use_cache=None, position_embeddings=None, **kwargs):
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        if self.kind == "rkm":
            y = self.mixer(x, position_offset=0)
        else:
            y = self.mixer(x)
        self.last_aux = getattr(self.mixer, "last_aux_loss", None)
        h = residual + y
        residual = h
        h = self.post_attention_layernorm(h)
        h = self.mlp(h)
        return residual + h


class PartialModel(nn.Module):
    def __init__(self, src, spec, rkm_kw=None, paa_kw=None, paa_pq_kw=None,
                 dtype=torch.bfloat16):
        super().__init__()
        self.lm = src.model                # LlamaModel
        self.lm_head = src.lm_head
        self.spec = parse_spec(spec)
        for i, kind in sorted(self.spec.items()):
            old = self.lm.layers[i]
            if kind == "rkm":
                mixer = RKMv2(RKMConfig(**dict(rkm_kw or RKM_KW)))
            elif kind == "paa":
                mixer = PAALookupFusion(PAATableConfig(**dict(paa_kw or PAA_KW)))
            elif kind == "paapq":
                mixer = AttnEngramPQ(PAAPQConfig(**dict(paa_pq_kw or PAA_PQ_KW)))
            elif kind in ("paa_prod", "paa_read"):
                cfg_p = PAATableConfig(**dict(paa_kw or PAA_KW))
                mixer = SharedPAAProducer(cfg_p) if kind == "paa_prod" else SharedPAAReader(cfg_p)
            else:
                raise ValueError(kind)
            _init_small(mixer)
            self.lm.layers[i] = ReplacedLayer(kind, old, mixer).to(dtype)
        self.replaced_idx = sorted(self.spec)
        prods = [i for i, k in sorted(self.spec.items()) if k == "paa_prod"]
        for i, k in sorted(self.spec.items()):
            if k == "paa_read":
                cand = [q for q in prods if q < i]
                if not cand:
                    raise ValueError(f"paa_read layer {i} has no preceding paa_prod")
                self.lm.layers[i].mixer.producers.append(self.lm.layers[max(cand)].mixer)
        self.lm_head.weight = self.lm.embed_tokens.weight   # tied

    def mixer_named_params(self):
        for i in self.replaced_idx:
            for n, p in self.lm.layers[i].mixer.named_parameters():
                yield f"layers.{i}.mixer.{n}", p

    def freeze_all_but_mixers(self):
        for p in self.lm.parameters():
            p.requires_grad_(False)
        for _, p in self.mixer_named_params():
            p.requires_grad_(True)

    def forward(self, ids):
        out = self.lm(input_ids=ids, use_cache=False)
        h = out.last_hidden_state
        aux = [self.lm.layers[i].last_aux for i in self.replaced_idx
               if self.lm.layers[i].last_aux is not None]
        return h, aux

    def mixers_state_dict(self):
        return {str(i): self.lm.layers[i].mixer.state_dict() for i in self.replaced_idx}

    def load_mixers_state_dict(self, sd):
        for i in self.replaced_idx:
            self.lm.layers[i].mixer.load_state_dict(sd[str(i)])


def load_partial(spec, path=LLAMA_PATH, dtype=torch.bfloat16):
    from transformers import LlamaForCausalLM
    src = LlamaForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    src.eval()
    model = PartialModel(src, spec, dtype=dtype)
    del src
    return model


def count_params(model: PartialModel):
    lm = model.lm
    tot = sum(p.numel() for p in lm.parameters())
    mix = sum(p.numel() for _, p in model.mixer_named_params())
    return dict(text_total=tot, mixer=mix)


def state_bytes_analytic(spec, T: int, B: int = 1):
    """B=1 运行态：未替换层 GQA KV（2048 B/token/层）+ 每张 PAA 表（216 B/token + 1 MiB 窗口）+ RKMv2 32 KiB/层。"""
    spec = parse_spec(spec) if not isinstance(spec, dict) else dict(spec)
    kinds = list(spec.values())
    n_paa = sum(1 for k in kinds if k in ("paa", "paa_prod"))
    n_paapq = sum(1 for k in kinds if k == "paapq")
    n_rkm = sum(1 for k in kinds if k == "rkm")
    n_orig = N_LAYERS - sum(1 for k in kinds if k in ("paa", "paa_prod", "paa_read", "paapq", "rkm"))
    kv = n_orig * T * 2048
    codes = n_paa * max(0, T - 64) * 8 * 27
    win = n_paa * (2 * 8 * 63 * 256 * 4 + 2 * 8 * 256 * 4)
    pq_per_head = 2 * PAA_PQ_KW["pq_stages"] * PAA_PQ_KW["pq_subspaces"] + 3
    codes += n_paapq * max(0, T - 64) * 8 * pq_per_head
    win += n_paapq * (2 * 8 * 63 * 256 * 4 + 2 * 8 * 256 * 4)
    rkm = n_rkm * 32768
    return dict(kv=kv, paa_codes=codes, paa_window=win, rkm=rkm,
                total=kv + codes + win + rkm, n_paa=n_paa, n_paapq=n_paapq,
                n_rkm=n_rkm, n_orig=n_orig)


if __name__ == "__main__":
    m = load_partial("paa1")
    print(count_params(m))
    ids = torch.randint(0, 1000, (1, 16))
    m = m.cuda()
    h, aux = m(ids.cuda())
    print("h", tuple(h.shape), "aux", [float(a) for a in aux])
    for T in (4096, 16384):
        print("T", T, "paa1", state_bytes_analytic("paa1", T), "base", state_bytes_analytic({}, T))
